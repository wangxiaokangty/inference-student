"""学生实现：缓存身份、共享、回收与真实 K/V 续算。"""

import hashlib
import json
from collections import Counter, OrderedDict

from .inference_lab_tools import qwen_forward


class BlockPool:
    """教师提供物理 ID 和载荷容器，生命周期由学生的索引管理。"""

    def __init__(self, capacity):
        self.free = set(range(capacity))
        self.payloads = {}

    def take(self, payload):
        if not self.free:
            raise MemoryError("物理块池已满")
        block = min(self.free)
        self.free.remove(block)
        self.payloads[block] = payload
        return block

    def read(self, block):
        return self.payloads[block]

    def put(self, block):
        del self.payloads[block]
        self.free.add(block)


class PrefixCache:
    def __init__(self, capacity, block_size):
        if block_size <= 0:
            raise ValueError("块大小必须为正")
        self.pool = BlockPool(capacity)
        self.block_size = block_size
        self.index = OrderedDict()  # 按最近一次持有的时间排序，身份 → 物理 ID
        self.refs = Counter()
        self.requests = {}  # 请求 → (已持有的身份, 待登记的身份)

    def block_hash(self, parent, tokens, salt):
        """返回可复现的摘要。根块无前驱；可选 salt 用于隔离。"""
        data = json.dumps([parent, list(map(int, tokens)), salt], separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def _hold(self, key):
        self.refs[key] += 1
        self.index.move_to_end(key)

    def lookup(self, request, token_ids, salt=None):
        """打开请求，持有连续命中的完整块，返回物理 ID 元组。"""
        if request in self.requests:
            raise ValueError("请求尚未释放")
        size = self.block_size
        parent = None
        held, missing = [], []
        for end in range(size, len(token_ids) + 1, size):
            parent = self.block_hash(parent, token_ids[end - size:end], salt)
            if missing or parent not in self.index:
                missing.append(parent)
            else:
                held.append(parent)
        for key in held:
            self._hold(key)
        self.requests[request] = held, missing
        return tuple(self.index[key] for key in held)

    def insert(self, request, payloads):
        """按逻辑顺序登记 lookup 未命中的完整块，每块一个载荷。

        返回全部完整块 ID。若别的请求已经登记同一个块，则持有其载荷。
        空闲块不足时自动淘汰无引用块；仍不足时抛出 MemoryError，且不部分提交。
        """
        held, missing = self.requests[request]
        payloads = list(payloads)
        if len(payloads) != len(missing):
            raise ValueError("载荷数量与缺块数不符")

        # 先预留交错登记的块，再检查容量。失败时还没有改动任何状态。
        required = set(missing)
        need = len(required - self.index.keys()) - len(self.pool.free)
        if need > 0:
            victims = [k for k in self.index if not self.refs[k] and k not in required]
            if len(victims) < need:
                raise MemoryError("没有足够的可回收块")
            for key in victims[:need]:
                self._discard(key)

        for key, payload in zip(missing, payloads):
            if key not in self.index:
                self.index[key] = self.pool.take(payload)
            self._hold(key)
        held.extend(missing)
        missing.clear()
        return tuple(self.index[key] for key in held)

    def release(self, request):
        """释放请求对所有块的引用。零引用块仍可命中，也可淘汰。"""
        held, _ = self.requests.pop(request)
        for key in held:
            self.refs[key] -= 1

    def _discard(self, key):
        block = self.index.pop(key)
        del self.refs[key]
        self.pool.put(block)
        return block

    def evict(self):
        """只淘汰无引用块。先移除旧索引，再归还物理 ID。"""
        for key in self.index:
            if not self.refs[key]:
                return self._discard(key)
        return None


def prefill(model, cache, request, input_ids, salt=None, *, logits_to_keep=0):
    """返回 (logits, reused_tokens)。新请求只把后缀送入目标模型。

    用 input_ids[:-1] 查询，也只登记 input_ids[:-1] 中未命中的完整块。
    透传 logits_to_keep（为 0 时返回后缀各位置 Logits；对齐完整前向时传入不超过后缀长度的正整数）。
    """
    import torch
    from transformers import DynamicCache

    size = cache.block_size
    blocks = cache.lookup(request, input_ids[:-1], salt)
    try:
        reused = len(blocks) * size
        past = DynamicCache(config=model.config)
        if blocks:
            # 各块按层交替存 K、V，沿序列轴拼入本请求的独立缓存。
            kv = torch.cat([cache.pool.read(b) for b in blocks], dim=-2)
            for i, (keys, values) in enumerate(kv.unflatten(0, (-1, 2))):
                past.update(keys, values, i)

        out = qwen_forward(model, input_ids[reused:], past, logits_to_keep=logits_to_keep)
        end = (len(input_ids) - 1) // size * size
        if end > reused:
            kv = torch.stack([t for layer in past.layers for t in (layer.keys, layer.values)])
            cache.insert(request, (kv[..., i:i + size, :].clone() for i in range(reused, end, size)))
        return out.logits, reused
    finally:
        cache.release(request)
