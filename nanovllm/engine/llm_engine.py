import atexit                                  # 注册进程退出时的清理回调
from dataclasses import fields                 # 用于在 __init__ 中反射 Config 的字段
from time import perf_counter                  # 高精度计时器，用于统计吞吐量
from tqdm.auto import tqdm                     # 进度条库，用于显示生成进度
from transformers import AutoTokenizer         # 加载分词器，负责文本 <-> token 转换
import torch.multiprocessing as mp             # 多进程支持，用于张量并行

from nanovllm.config import Config                     # 全局配置
from nanovllm.sampling_params import SamplingParams     # 采样参数
from nanovllm.engine.sequence import Sequence           # 单个请求序列
from nanovllm.engine.scheduler import Scheduler         # 调度器，负责批处理调度
from nanovllm.engine.model_runner import ModelRunner    # 模型执行器，运行推理


class LLMEngine:
    """LLM 推理引擎的顶层编排类。

    负责管理配置、模型执行器、分词器与调度器，
    对外提供请求添加和批量生成两个主要接口。
    """

    def __init__(self, model, **kwargs):
        # 从 kwargs 中过滤出属于 Config 的字段，其余参数被忽略
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        # KV cache 块大小作为全局属性写入 Sequence，供所有序列共享
        Sequence.block_size = config.kvcache_block_size

        # 创建张量并行所需的子进程。
        # 注意：进程 0 由当前进程运行，其他 rank 用 spawn 方式启动新进程
        self.ps = []        # 保存所有子进程句柄
        self.events = []    # 保存用于同步的事件对象
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # rank 0 的模型执行器在当前进程内运行，传 event 列表供跨进程同步
        self.model_runner = ModelRunner(config, 0, self.events)
        # 加载分词器并回填 eos_token_id 到配置
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        # 初始化调度器
        self.scheduler = Scheduler(config)
        # 进程退出时自动清理子进程
        atexit.register(self.exit)

    def exit(self):
        """关闭引擎：通知执行器退出并回收所有子进程。"""
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """将一条请求加入调度队列。

        文本会被先编码为 token 序列，再包装成 Sequence 交给调度器。
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        """执行一轮调度 + 推理 + 后处理的完整步骤。

        返回:
            outputs: 本轮已完成的序列 (seq_id, 生成的 token 列表)。
            num_tokens: 本轮处理的 token 数；prefill 阶段为正，
                        decode 阶段用负数表示步数以便区分。
        """
        # 调度器选出当前可运行的序列及其阶段（prefill 或 decode）
        seqs, is_prefill = self.scheduler.schedule()
        # 计算本轮处理量：prefill 为实际 token 数，decode 用负数步数标记
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # 调用执行器完成推理，返回各序列的新增 token
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 根据推理结果更新序列状态并进行后处理
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 收集本轮已生成完毕的序列
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        """是否所有请求都已处理完毕。"""
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """批量生成：接收多条 prompt，逐轮推进直到全部完成。

        返回:
            与输入顺序对应的结果列表，每项含解码文本和 token 列表。
        """
        # 初始化进度条，总数等于请求数
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        # 若只传了一份采样参数，则复制为每请求各一份
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 将所有请求加入队列
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs = {}  # 存放 seq_id -> token 的结果
        prefill_throughput = decode_throughput = 0.  # prefill/decode 吞吐统计
        # 循环执行 step 直到所有请求结束
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            # 依据本轮 token 数正负区分是 prefill 还是 decode，并计算吞吐
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            # 在进度条上展示两种吞吐量
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            # 收集完成的序列并推进进度条
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()

        # 按 seq_id 排序恢复与输入一致的结果顺序
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 将 token 序列解码为文本，并一并返回 token_ids
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs