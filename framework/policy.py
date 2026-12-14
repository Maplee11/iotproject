"""请保留这里的基线，在 solution/impl.py 的 Policy 中重写策略方法。"""
from collections import OrderedDict


class Baseline:
    """逐轮处理，同一前缀完全匹配时复用，按字节上限执行 LRU。"""

    def __init__(self, budget, threads):
        self.budget = budget
        self.threads = threads
        self.sizes = OrderedDict()    # 前缀 token 元组 -> 真实快照字节数
        self.used = 0
        self.missing_tokens = 0    # 基线已分词、查表，本轮尚需计算的输入长度

    def admit(self, req, key, size):
        """新条目是否值得保存？超大条目已由框架过滤。"""
        return True

    def victim(self, req, key, size):
        """一次选一个待移除的键。容量仍然不够时，框架会再次调用。"""
        return next(iter(self.sizes))

    def hit(self, req, key):
        self.sizes.move_to_end(key)

    def after(self, req, key, timings):
        """在这里记录历史数据，供后续决策使用。"""

    def thread_counts(self, req):
        """依次返回解码、预填充的线程数。请遵守本次实验的线程上限。"""
        return self.threads, self.threads
