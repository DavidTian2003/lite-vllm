from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """序列所处的生命周期状态。"""
    WAITING = auto()    # 等待中：已入队，尚未开始分配块/执行 prefill
    RUNNING = auto()    # 运行中：处于 decode 生成阶段（或 prefill 处理中）
    FINISHED = auto()   # 已完成：达到 eos 或最大生成长度，等待回收


class Sequence:
    """表示单个请求（一条 prompt）从入队到生成的完整状态。

    维护该请求的 token 序列、当前进度（已缓存 token 数）、KV cache 块表
    以及采样参数，供调度器和模型执行器协同处理。
    """

    block_size = 256                 # 每个 KV cache 块的 token 数（可被引擎全局覆盖）
    counter = count()                # 全局自增计数器，用于分配唯一 seq_id

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)      # 全局唯一 id
        self.status = SequenceStatus.WAITING       # 初始为等待状态
        self.token_ids = copy(token_ids)           # 深拷贝一份，避免与外部输入共享
        self.last_token = token_ids[-1]            # 当前最后一个 token
        self.num_tokens = len(self.token_ids)      # 现有 token 总数（prompt + 已生成）
        self.num_prompt_tokens = len(token_ids)    # 其中 prompt 部分的 token 数
        self.num_cached_tokens = 0                 # 已写入 KV cache 的 token 数
        self.num_scheduled_tokens = 0              # 本轮计划调度的 token 数
        self.is_prefill = True                     # 当前是否处于 prefill 阶段
        self.block_table = []                      # 该序列的 KV cache 块 id 表（虚拟页映射）
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        # 使 len(seq) == 当前 token 总数
        return self.num_tokens

    def __getitem__(self, key):
        # 支持 seq[i] / seq[start:end] 直接索引 token_ids
        return self.token_ids[key]

    @property
    def is_finished(self):
        """序列是否已生成完毕。"""
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        """已生成的（prompt 之外）token 数量。"""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        """仅返回 prompt 部分的 token。"""
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        """仅返回模型生成部分的 token。"""
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        """当前 token 总数所需占用的块数（向上取整）。"""
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        """最后一个不完整块内的 token 数量。"""
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """返回第 i 个逻辑块对应的 token 切片。"""
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """decode 阶段追加一个生成出来的 token，并更新长度与最后 token。"""
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        """序列化（进程间传递）时只保留必要字段。

        注意：为减小跨进程传输体积，非 prefill 状态不传输完整 token_ids，
        而退化为只传 last_token；prefill 阶段才传完整 token 列表。
        """
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        """反序列化恢复序列（与 __getstate__ 对称）。"""
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            # prefill 阶段：直接还原完整 token 列表
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            # decode 阶段：仅还原 last_token，完整序列不保留
            self.token_ids = []
            self.last_token = last_state