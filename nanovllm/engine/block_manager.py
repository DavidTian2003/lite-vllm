from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """KV cache 的一个物理块。

    一个 block 可被多个序列共享（ref_count 计数），并保存其内容的哈希
    以支持前缀缓存（prefix caching）复用。
    """

    def __init__(self, block_id):
        self.block_id = block_id    # 物理块 id
        self.ref_count = 0          # 被引用的次数；0 表示空闲
        self.hash = -1              # 内容哈希，-1 表示未计算
        self.token_ids = []         # 块内实际存储的 token（用于哈希一致性校验）

    def update(self, hash: int, token_ids: list[int]):
        """写入该块的哈希与内容（在 hash_blocks 中调用）。"""
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """块被重新分配时的重置；ref_count 置 1 表示从空闲变为被占。"""
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """管理所有 KV cache 块的分配、释放与前缀缓存复用。

    维护 4 个数据结构：
    - blocks: 全部物理块。
    - hash_to_block_id: 内容哈希 -> 块 id，用于查找可复用的前缀。
    - free_block_ids: 空闲块队列。
    - used_block_ids: 正在使用（含被缓存但无引用）的块集合。
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()          # 哈希索引
        self.free_block_ids: deque[int] = deque(range(num_blocks))   # 空闲块队列
        self.used_block_ids: set[int] = set()                   # 已占用块集合

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """计算一组 token 的 xxhash 哈希。

        prefix 用于把前序块的哈希作为前缀参与计算，从而获得
        跨块可继承的内容哈希（构成前缀缓存链）。
        """
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        """从空闲队列取出一个块并标记为已用，返回其 block_id。"""
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0                            # 必须是空闲块
        # 若该块之前存有哈希且哈希索引仍指向它，需先移除旧索引
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        """回收一个引用计数已归零的块：移出使用集合，归还空闲队列。"""
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        """检查能否为序列分配 KV 块，并计算可复用的前缀块数。

        返回:
            可复用（缓存命中）的块数；若空闲块不足则返回 -1。
        """
        h = -1
        num_cached_blocks = 0                                  # 可复用的前缀块数
        num_new_blocks = seq.num_blocks                        # 需要占用的总块数
        # 从前向后校验当前已存在的块哈希能否从缓存中复用
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            # 无对应缓存，或缓存内容不一致则中断前缀匹配
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            # 若该缓存块已被占用（引用），则它计入"需新增"的块
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        # 空闲块不足以容纳所需新块时无法分配
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        """为序列建立块表。

        前 num_cached_blocks 个块复用缓存（增加引用），其余块新分配。
        """
        assert not seq.block_table
        h = -1
        # 阶段一：复用缓存前缀
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]                # 必命中
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1                           # 已有引用则 +=1
            else:
                # 缓存命中但处于空闲：占用并移出空闲队列
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        # 阶段二：为剩余不匹配的块新分配
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size   # 记录已缓存水位

    def deallocate(self, seq: Sequence):
        """释放序列占用的所有块（ref_count 递减，归零则回收），并清空块表。"""
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """decode 追加一个 token 前，检查是否有空闲块（若需新块）。"""
        # 仅当追加后跨越块边界（len % block_size == 1）时才需要新空闲块
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """若追加 token 落在新块上，则分配一个新块加入块表。"""
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        """对本次新写入的 token 所在的各块计算并更新哈希，注册到哈希索引。

        这是前缀缓存生效的关键：计算出的块哈希携带前序块哈希，
        使后续相同前缀的请求可直接复用。
        """
        start = seq.num_cached_tokens // self.block_size            # 起始块（本次新增）
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size  # 终止块
        if start == end:
            return
        # 以前序块哈希作为前缀起点（无前序则用 -1）
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id               # 更新哈希索引