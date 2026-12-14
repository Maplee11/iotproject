"""Python 组只须在这里写实现。辅助模块也放在 solution/ 下。"""
from policy import Baseline
from runtime import Session


class Policy(Baseline):
    # 策略题从这里开始。只覆盖所需的方法，保留参数与返回值约定。
    def admit(self, req, key, size):
        return super().admit(req, key, size)


class Implementation(Session):
    # 需要改变分词、快照、预填充或解码过程时，在此实现一轮推理。
    # 每个确定的 token 立即调用一次 emit_token(token_id)，返回实际复用的前缀长度。
    def infer(self, req, emit_token):
        return super().infer(req, emit_token)
