from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    """LLM 批处理调度器。

    维护 waiting（等待中）与 running（运行中）两个序列队列，
    负责在每轮推理中选择可执行的序列并确定其处于 prefill 或 decode 阶段，
    同时管理 KV cache 块的分配、释放与抢占。
    """

    def __init__(self, config: Config):
        # 单轮最多调度的序列数与 token 数
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # 结束符 token，用于判断序列是否生成结束
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        # 块管理器负责 KV cache 块的分配/释放与前缀复用
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # waiting：尚未完成 prefill 的序列（新请求或已被抢占、需重填的序列），按序排队等待分配 KV 块
        # running：已完成 prefill、进入逐 token 自回归生成（decode）的序列
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        """所有请求是否都已处理完毕（两个队列均为空）。"""
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        """将新到达的序列加入等待队列尾部。

        序列入队后处于 WAITING 状态，等待调度器在后续的
        schedule() 中为其分配 KV cache 块并执行 prefill。
        """
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """从队列中选择本轮要执行的序列及其阶段。

        返回:
            scheduled_seqs: 本轮选中的序列列表。
            bool: True 表示 prefill 阶段，False 表示 decode 阶段。
        """
        scheduled_seqs = []
        num_batched_tokens = 0

        # ---- prefill 阶段：优先处理所有等待中的新请求 ----
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            # 本轮可用的剩余 token 预算
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:      # 预算耗尽，停止本轮调度
                break
            if not seq.block_table:
                # 首次调度：尝试复用前缀缓存，返回可缓存的块数（-1 表示无足够空闲块）
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break           # KV cache 不足，等后续轮次
                # 需要预填充的 token 数 = 全部 token - 已缓存块覆盖的 token
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 被抢占后重新调度的序列：剩余未填充的 token 数
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 若剩余 token 放不下该序列，且已有其他被选中的序列，则停止
            # （chunked prefill 只允许作用于第一个序列）
            if remaining < num_tokens and scheduled_seqs:
                break
            # 首次调度时分配 KV cache 块
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            # 本轮实际调度的 token 数取 num_tokens 与剩余预算的较小值
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            # 若全部 prompt token 都将在本轮填充完毕，则将序列转入 running
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        # 只要本轮选中了序列，就按 prefill 阶段执行
        if scheduled_seqs:
            return scheduled_seqs, True

        # ---- decode 阶段：为 running 序列每轮生成一个 token ----
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # 若无空闲块可用于追加新 token，则先尝试抢占其他序列腾出空间
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())    # 抢占队尾优先
                else:
                    self.preempt(seq)                   # 无其他序列可抢，抢占自身
                    break
            else:
                # 成功确保有空间：本轮为该序列生成 1 个 token
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)      # 若需要则分配新块
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        # 按原顺序将序列归还 running 队列
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        """抢占（驱逐）一个序列：释放其 KV cache 并退回 waiting 队列以便后续重填。"""
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        """推理完成后更新各序列状态。

        更新缓存计数、追加新 token，并判断序列是否已生成结束。
        """
        for seq, token_id in zip(seqs, token_ids):
            # 更新本轮新增 token 对应块的哈希（用于后续前缀复用）
            self.block_manager.hash_blocks(seq)
            # 前移缓存水位，重置本轮调度计数
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # prefill 阶段若尚未填充完 prompt，则本轮不追加生成 token，等待下一轮
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            # 否则进入生成阶段，追加新生成的 token
            seq.append_token(token_id)
            # 命中结束符（且未忽略 eos）或达到最大生成长度则标记完成并释放 KV cache
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)