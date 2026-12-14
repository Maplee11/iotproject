"""只检验 Python 策略的调试示例。没有语言模型，不提供性能成绩。"""
from pathlib import Path
import json
from policy import Baseline
from solution.impl import Policy
from runtime import Request, Session, run_turn


class ToyCPU:
    """用 UTF-8 长度模拟快照容量，输出固定占位值。"""
    def __init__(self):
        self.clear()

    def threads(self, gen, pre):
        if not (1 <= gen <= 8 and 1 <= pre <= 8):
            raise ValueError("线程数应在 1 到 8 之间")

    def encode(self, text, bos):
        return tuple(text.encode())

    def feed(self, ids, pos):
        if pos != len(self.state):
            raise ValueError("位置错误")
        self.state.extend(ids)
        return 1

    def size(self):
        return len(self.state)

    def save(self, length):
        return bytearray(self.state)

    def restore(self, block, pos):
        if len(block) != pos:
            raise ValueError("快照长度错误")
        self.state = bytearray(block)

    def clear(self):
        self.state = bytearray()

    def eog(self, token):
        return False


def demo(policy):
    path = Path(__file__).with_name("dev.jsonl")
    rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    s = max(len(r['prefix'].encode()) for r in rows)
    for budget in (0, 2*s, 4*s):
        session = Session(ToyCPU(), policy(budget, 8))
        reused = {}

        def record(kind, q, v):
            if kind == 'D':
                reused[q] = v

        for row in rows:
            req = Request(**{k: row[k] for k in Request.__annotations__})
            run_turn(session, req, record)
            if session.peak > budget or session.used != sum(map(len, session.blocks.values())):
                raise AssertionError("容量或账目不一致")
        print(policy.__name__, "模拟容量", budget, "峰值", session.peak, "命中", session.hits,
              "任务 1 各轮", " ".join("命中" if reused[i] else "重算" for i in range(6)))


if __name__ == '__main__':
    print("仅演示 Policy 在模拟输入上的决策，不执行自定义 infer 或 C++。真实推理请运行 experiment.py --quick。")
    demo(Baseline)
    demo(Policy)
