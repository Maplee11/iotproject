"""学生从这里开始。on 选用 Policy，off 始终使用 Baseline。"""
from collections import OrderedDict


class Baseline:
    """按输入顺序处理，同一前缀完全匹配时复用，按字节上限执行 LRU。"""

    def __init__(self, budget, threads):
        self.budget = budget
        self.threads = threads
        self.sizes = OrderedDict()    # 前缀 token 元组 -> 真实快照字节数
        self.used = 0

    def order(self, batch):
        """返回这一批请求的执行顺序。可读字段见 runtime.Request。"""
        return batch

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
        """依次返回解码、预填充的线程数。不能超过教师分配的线程上限。"""
        return self.threads, self.threads


class Policy(Baseline):
    # 在这里覆盖一个或多个方法。不改时，on 与 off 行为相同。
    # 只有排序、缓存等决策用 Python，推理本身仍由本机的 llama.cpp 完成。
    pass
