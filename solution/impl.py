"""只在本目录实现本组方法。接口及默认行为见 framework/runtime.py 的 Session。"""
from policy import Baseline
from runtime import Session


class Policy(Baseline):
    # 选择准入和淘汰策略时，可重写 admit、victim、hit 或 after。
    pass


class Implementation(Session):
    # 只留下你要改的阶段，未重写的方法由框架执行。
    # 分词 tokenize，匹配 lookup_cache，恢复 restore_cache，选点 checkpoints，
    # 写入 save_cache，预填充 prefill，生成 decode。通常无需重写 infer。
    def prefill(self, req, ids, pos):
        return super().prefill(req, ids, pos)
