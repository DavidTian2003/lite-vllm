import pickle                              # 进程间通信时对命令参数做序列化
import torch
import torch.distributed as dist           # 分布式通信（NCCL），支持张量并行
from multiprocessing.synchronize import Event                       # 进程间同步事件
from multiprocessing.shared_memory import SharedMemory              # 进程间共享内存（命令收发）

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    """负责模型加载、KV cache 分配与单次前向推理执行。

    在多卡(张量并行)场景下，每个 rank 各持有一个 ModelRunner：
    - rank 0 运行在主进程内，既执行本地模型，也通过共享内存向其他 rank 广播命令。
    - rank > 0 运行在子进程内，进入 loop() 循环，被动等待并执行来自 rank 0 的命令。
    单卡(world_size==1)时则只在当前进程运行，不启用 IPC。
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # 记录配置和 rank 信息
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager          # 是否禁用 CUDA Graph
        self.world_size = config.tensor_parallel_size       # 总进程数（张量并行度）
        self.rank = rank
        self.event = event                                  # 仅 rank 0 使用（列表）；r>0 为单个 Event

        # 初始化分布式进程组，并让每个 rank 使用各自的 GPU 设备
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        # 保存并临时覆盖默认 dtype / 设备，使模型默认在对应 GPU 上以目标精度创建
        model_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None) or torch.bfloat16
        self.model_dtype = model_dtype
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_dtype)
        torch.set_default_device("cuda")                   # 新张量默认落在当前 CUDA 设备
        # 构建模型、加载权重、创建采样器
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        # 预热 + 分配 KV cache +（可选）捕获 CUDA Graph
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        # 恢复默认 dtype 与设备，避免影响后续主进程代码
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                # rank 0 创建共享内存并广播就绪；r>0 加入并进入消息循环
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")   # 挂接到 rank 0 创建的共享内存
                self.loop()                                # 子进程阻塞在此，等待命令

    def exit(self):
        """回收资源并退出：关闭共享内存、释放 graph、销毁进程组。"""
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()            # 等待所有 rank 同步完成清理
            if self.rank == 0:
                self.shm.unlink()     # 仅创建者销毁共享内存
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        """子进程（r>0）的主循环：持续读取并执行来自 rank 0 的命令。"""
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":     # 收到退出命令后结束循环，子进程随之退出
                break

    def read_shm(self):
        """从共享内存读取命令（仅 r>0 子进程使用）。

        格式：前 4 字节为负载长度 n，随后 n 字节为 pickle 序列化的 [方法名, 参数...]。
        """
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()                              # 等待 rank 0 置位事件
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()                             # 复位，准备接收下一条
        return method_name, args

    def write_shm(self, method_name, *args):
        """向共享内存写入命令并通知所有 r>0 子进程（仅 rank 0 使用）。"""
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:                       # 唤醒每个子进程
            event.set()

    def call(self, method_name, *args):
        """统一下发并执行命令：rank 0 广播到所有子进程，同时本地执行。"""
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        """用最大规模的虚拟输入跑一次前向，完成算子与内存布局热身。"""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        # 构造满批次的序列用于热身
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        """根据剩余显存与配置计算 KV cache 块数，并分配整块显存。

        块数为 (可用显存预算) / (单个块字节数)，随后创建维度为
        [2, layers, num_blocks, block_size, kv_heads, head_dim] 的缓存
        并逐层注入模型的 k_cache / v_cache 属性。
        """
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()          # 空闲 / 总显存
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]     # 历史峰值
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 每卡分到的 KV 头数（张量并行切分）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 单个物理块对应 K/V 两部分的字节数
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * self.model_dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        # 把对应层的缓存视图注入 attention 模块
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        """把每个序列的 block_table 对齐到最长宽度，并转为 GPU tensor。"""
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """为 prefill 阶段打包输入：拼接 token、位置、变长序列长度与 slot 映射。"""
        input_ids = []
        positions = []
        cu_seqlens_q = [0]      # query 序列长度前缀和
        cu_seqlens_k = [0]      # key 序列长度前缀和（含缓存前缀）
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []       # token -> KV cache 物理槽位
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens          # 本轮待预填充的 token 数
            end = start + seqlen_q
            seqlen_k = end                               # Key 侧长度包含此前已缓存前缀
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # 热身阶段无块表，跳过 slot 计算
                continue
            # 计算本轮涉及的块范围及每个 token 在物理 KV 缓存中的槽位
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        # 存在前缀复用（某些 token 的 key 已缓存）时，需要块表供 attention 做直访
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        # 转为 CUDA tensor（使用 page-locked 内存 + 非阻塞拷贝加速）
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将运行时元数据写入全局上下文，供注意力算子读取
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """为 decode 阶段打包输入：每序列取最后一个 token 并计算其目标槽位。"""
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)                               # 新生成的 token
            positions.append(len(seq) - 1)                                 # 绝对位置
            context_lens.append(len(seq))                                  # 现有上下文长度
            # 最后一个 token 落于最后一块的末尾
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """收集各序列的温度参数并转为 GPU tensor（仅 rank 0 在采样时需要）。"""
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """执行模型前向并返回 logits。

        prefill、enforce_eager 或批大小超过 512 时走普通 eager 前向；
        否则走预先捕获的 CUDA Graph 回放以降低调度开销。
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # 找到不小于当前批大小的已捕获 graph，回放前先把输入填充到缓冲
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)                        # 重置并填充有效部分
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """一次完整推理入口：打包输入 -> 前向 -> 采样（rank 0）-> 返回 token。"""
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        # 张量并行下仅 rank 0 负责采样（各 rank 已通过 all_reduce 得到一致 logits）
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()                       # 清空全局上下文以备下一轮
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        """为各批大小捕获 CUDA Graph，供 decode 阶段回放以降低 kernel 开销。"""
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # 分配固定缓冲，供 graph 与运行时共享
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 支持的批大小档位
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):               # 捕获阶段
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
            if self.graph_pool is None:
                self.graph_pool = graph.pool()                           # 复用内存池以支持后续捕获
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )