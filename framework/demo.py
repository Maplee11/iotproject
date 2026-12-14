"""用 UTF-8 字节代替 token，核对 Python 实现的状态和输出。无需模型。"""
import json
from zlib import crc32
from pathlib import Path

from policy import Baseline
from runtime import Request, Session, run_turn


class ToyCPU:
    def __init__(self):
        self.clear()

    def threads(self, gen, pre):
        if not (1 <= gen <= 8 and 1 <= pre <= 8):
            raise ValueError("线程数应在 1 到 8 之间")

    def encode(self, text, bos):
        return tuple(text.encode())

    def feed(self, ids, pos):
        if not ids or pos != len(self.state):
            raise ValueError("预填充长度或位置错误")
        self.state.extend(ids)
        # 依赖完整历史，便于发现错误恢复、漏算或重复追加。
        return crc32(self.state) % 251 + 1

    def predict_many(self, ids, pos):
        return tuple(self.feed((x,), pos+i) for i, x in enumerate(ids))

    def size(self):
        return len(self.state)

    def save_into(self, block):
        if len(block) != self.size():
            raise ValueError("快照缓冲区长度错误")
        block[:] = self.state

    def save(self, length):
        block = bytearray(length)
        self.save_into(block)
        return block

    def restore(self, block, pos):
        if len(block) != pos:
            raise ValueError("快照长度错误")
        self.state = bytearray(block)

    def clear(self):
        self.state = bytearray()

    def eog(self, token):
        return False


def demo(session, requests, reference=None):
    answers, reused = {}, {}

    def record(kind, q, v):
        if kind == 'T':
            answers.setdefault(q, []).append(v)
        if kind == 'D':
            reused[q] = v

    for req in requests:
        run_turn(session, req, record)
        if reference is not None and answers[req.id] != reference[req.id]:
            raise ValueError(f"请求 {req.id} 的模拟输出与无缓存结果不一致")
        if session.cpu.state:
            raise ValueError(f"请求 {req.id} 结束后仍有未清除的模型状态")
    print(type(session).__name__, "模拟容量", session.budget, "峰值", session.peak,
          "命中", sum(n > 0 for n in reused.values()), "任务 1 各轮",
          " ".join("命中" if reused[q.id] else "重算" for q in requests if q.task == 1))
    return answers


def main():
    root = Path(__file__).resolve().parents[1]
    if (root / 'solution/native.hpp').exists():
        raise SystemExit("C++ 路线请用 python3 framework --quick 编译并试跑。")
    from solution.impl import Implementation, Policy
    print("模拟 Python 各阶段。字节代替 token，不能用来判断实际分词、输出或性能。")
    with (root / 'framework/dev.jsonl').open(encoding='utf-8') as f:
        requests = [Request(**{k: row[k] for k in Request.__annotations__}) for row in map(json.loads, f)]
    size = max(len(q.prefix.encode()) for q in requests)
    reference = demo(Session(ToyCPU(), Baseline(0, 8)), requests)
    for budget in (2*size, 4*size):
        demo(Session(ToyCPU(), Baseline(budget, 8)), requests, reference)
        demo(Implementation(ToyCPU(), Policy(budget, 8)), requests, reference)
    print(f"模拟输出核对通过，共 {len(requests)} 轮。请用真实模型复测。")
