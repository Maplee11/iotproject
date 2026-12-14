"""在一台 CPU 服务器上逐轮推理。Python 部分只用标准库。"""
import ctypes as ct
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from policy import Baseline


@dataclass(frozen=True)
class Request:
    id: int
    task: int
    turn: int
    limit: int
    prefix: str
    suffix: str


class CPU:
    def __init__(self, model, threads):
        self.lib = ct.CDLL(str(Path(__file__).with_name("cpu_backend.so").resolve()))
        self.lib.cpu_error.restype = ct.c_char_p
        self.lib.cpu_close.restype = None
        i, p, n = ct.c_int, ct.c_void_p, ct.c_size_t
        signatures = dict(start=[ct.c_char_p, i], encode=[ct.c_char_p, i, p],
                          feed=[p,i,i], predict_many=[p,i,i,p], eog=[i], size=[], save=[p,n],
                          restore=[p,n,i], clear=[], threads=[i,i])
        for name, args in signatures.items():
            f = getattr(self.lib, "cpu_" + name)
            f.argtypes, f.restype, f.errcheck = args, ct.c_int64, self.checked
        self.lib.cpu_start(str(model).encode(), threads)
        self.setting = (threads, threads)

    def checked(self, value, function, args):
        if value < 0:
            raise RuntimeError(self.lib.cpu_error().decode())
        return value

    def threads(self, gen, pre):
        if (gen, pre) != self.setting:
            self.lib.cpu_threads(gen, pre)
            self.setting = gen, pre

    def encode(self, text, bos):
        buf = (ct.c_int32 * 4096)()
        length = self.lib.cpu_encode(text.encode(), bos, buf)
        return tuple(buf[:length])

    def feed(self, ids, pos):
        """追加输入 token，返回下一贪心 token。"""
        data = (ct.c_int32 * len(ids))(*ids)
        return self.lib.cpu_feed(data, len(ids), pos)

    def predict_many(self, ids, pos):
        """输入候选串，返回每个位置之后的贪心预测。会推进模型状态。"""
        buf = (ct.c_int32 * len(ids))(*ids)
        dst = (ct.c_int32 * len(ids))()
        self.lib.cpu_predict_many(buf, len(ids), pos, dst)
        return tuple(dst)

    def size(self):
        return self.lib.cpu_size()

    def save(self, length):
        block = bytearray(length)
        self.save_into(block)
        return block

    @staticmethod
    def _buffer(block):
        view = memoryview(block).cast("B")
        return (ct.c_uint8 * len(view)).from_buffer(view)

    def save_into(self, block):
        """请提供恰好 size() 字节的可写连续缓冲区。"""
        buf = self._buffer(block)
        self.lib.cpu_save(buf, len(buf))

    def restore(self, block, pos):
        buf = self._buffer(block)
        self.lib.cpu_restore(buf, len(buf), pos)

    def eog(self, token):
        return self.lib.cpu_eog(token)

    def clear(self):
        self.lib.cpu_clear()

    def close(self):
        self.lib.cpu_close()


class Session:
    """请在 Implementation 子类中重写需要改动的方法，保留这里的基线。"""
    def __init__(self, cpu, policy, probe=False, profile=None):
        self.cpu, self.policy, self.probe = cpu, policy, probe
        self.blocks = {}
        self.peak = self.largest = self.hits = self.used = 0
        self.budget = policy.budget
        self.profile = profile

    def reserve(self, n):
        """保留 n 字节前调用。自定义缓冲区和默认快照共用这一份账目。"""
        if type(n) is not int or not 0 <= n <= self.budget - self.used:
            raise ValueError("cache budget exceeded")
        self.used += n
        self.policy.used = self.used
        self.peak = max(self.peak, self.used)

    def release(self, n):
        if type(n) is not int or not 0 <= n <= self.used:
            raise ValueError("invalid cache release")
        self.used -= n
        self.policy.used = self.used

    def evict(self, key):
        n = len(self.blocks.pop(key))
        del self.policy.sizes[key]
        self.release(n)

    def save_prefix(self, req, key):
        p = self.policy
        size = self.cpu.size()
        if size <= 0:
            raise ValueError("invalid snapshot")
        self.largest = max(self.largest, size)
        if self.probe or size > self.budget or not p.admit(req, key, size):
            return
        while self.used + size > self.budget:
            if not self.blocks:
                return
            self.evict(p.victim(req, key, size))
        self.reserve(size)
        self.blocks[key] = self.cpu.save(size)
        p.sizes[key] = size

    # 每一处都有可运行的默认实现。在 solution/impl.py 里只重写本题涉及的方法。
    def tokenize(self, req):
        """按原来的两段边界分词，返回两个 token 元组。"""
        return self.cpu.encode(req.prefix, True), self.cpu.encode(req.suffix, False)

    def lookup_cache(self, req, key, tail):
        """仅查找。返回能完整恢复的 token 前缀，未命中返回空元组。"""
        return key if key in self.blocks else ()

    def restore_cache(self, req, matched):
        """将模型恢复到 matched 末尾。"""
        self.cpu.restore(self.blocks[matched], len(matched))
        self.policy.hit(req, matched)

    def checkpoints(self, req, key, tail):
        """要保存的绝对 token 位置，按递增顺序给出。至少留一个输入用于预测。"""
        return (len(key),)

    def save_cache(self, req, key):
        """此时模型恰好算完 key。默认使用带容量检查的快照和淘汰策略。"""
        if key not in self.blocks:
            self.save_prefix(req, key)

    def prefill(self, req, ids, pos):
        """从绝对位置 pos 追加一段非空输入，返回紧随其后的贪心预测。"""
        return self.cpu.feed(ids, pos)

    def decode(self, req, token, pos, emit_token):
        """首个预测已经在 token 中，pos 为输入总长度。"""
        for j in range(req.limit):
            emit_token(token)
            if self.cpu.eog(token) or j + 1 == req.limit:
                break
            token = self.cpu.feed([token], pos)
            pos += 1

    def infer(self, req, emit_token):
        """框架调度一轮。除非需要改变阶段顺序，否则请直接继承。"""
        clock = time.perf_counter_ns
        self.metrics = {}
        start = clock()
        key, tail = self.tokenize(req)
        if not isinstance(key, tuple) or not isinstance(tail, tuple) or not key or not tail:
            raise ValueError("tokenize must return two nonempty tuples")
        tokens = key + tail
        end = len(tokens)
        if end + req.limit > 4096:
            raise ValueError("invalid sequence length")
        encoded = clock()
        matched = self.lookup_cache(req, key, tail) if self.budget else ()
        if (not isinstance(matched, tuple) or len(matched) >= end or
                tokens[:len(matched)] != matched):
            raise ValueError("lookup_cache must return a proper prefix of the input tokens")
        reused = len(matched)
        p = self.policy
        p.missing_tokens = end - reused
        self.cpu.threads(*p.thread_counts(req))
        ready = clock()
        if matched:
            self.restore_cache(req, matched)
            self.hits += 1
        restored = clock()
        pos = reused
        prefill_ns = save_ns = prefix_ns = 0
        previous = 0
        for stop in self.checkpoints(req, key, tail):
            if type(stop) is not int or not previous < stop < end:
                raise ValueError("checkpoints must increase strictly within the input")
            previous = stop
            if stop <= reused:
                continue
            tick = clock()
            self.prefill(req, tokens[pos:stop], pos)
            prefill_ns += clock() - tick
            pos = stop
            if stop <= len(key):
                prefix_ns = prefill_ns
            if self.budget or self.probe:
                tick = clock()
                self.save_cache(req, tokens[:stop])
                save_ns += clock() - tick

        tick = clock()
        token = self.prefill(req, tokens[pos:], pos)
        first = clock()
        prefill_ns += first - tick
        output_ns = 0

        def send(token_id):
            nonlocal output_ns
            tick = clock()
            emit_token(token_id)
            output_ns += clock() - tick

        # 候选被拒时可用本轮 token 重放，不需要再次分词或跨轮保存。
        self.input_tokens = tokens
        try:
            self.decode(req, token, end, send)
        finally:
            self.input_tokens = ()
        generated = clock()
        self.cpu.clear()
        cleared = clock()
        restore_ns = restored - ready if matched else 0
        timings = dict(hit=bool(matched), reused=reused, tokenize_ns=encoded-start,
                       lookup_ns=ready-encoded, restore_ns=restore_ns, save_ns=save_ns,
                       prefill_ns=prefill_ns, decode_ns=generated-first-output_ns,
                       clear_ns=cleared-generated, prefix_ns=restore_ns or prefix_ns,
                       rest_ns=cleared-restored-save_ns-prefix_ns)
        p.after(req, key, timings)
        if self.profile is not None:
            self.profile.append(dict(id=req.id, task=req.task, turn=req.turn,
                                     metrics=self.metrics, **timings))
        return reused


def run_turn(session, req, emit):
    """框架独占输入输出协议。实现只返回复用量，并逐个交回确定的 token。"""
    count = 0
    ended = False

    def emit_token(token):
        nonlocal count, ended
        if ended or count >= req.limit or type(token) is not int or not 0 <= token < 2**31:
            raise ValueError("invalid token, token after EOG, or too many tokens")
        count += 1
        emit("T", req.id, token)
        ended = bool(session.cpu.eog(token))

    previous = session.peak
    reused = session.infer(req, emit_token)
    if count != req.limit and not ended:
        raise ValueError("incomplete output")
    if type(reused) is not int or not 0 <= reused <= 4096:
        raise ValueError("invalid reuse count")
    if not (0 <= session.used <= session.peak <= session.budget and previous <= session.peak):
        raise ValueError("invalid cache accounting")
    emit("D", req.id, reused)
    emit("END", session.peak, session.largest)


def output(*args):
    print(*args, flush=True)


def main(model, threads, budget, mode):
    threads, budget = int(threads), int(budget)
    if mode not in ("on", "off", "probe") or budget < 0:
        raise ValueError("mode or budget")
    cpu = CPU(model, threads)
    try:
        # 我们只在 on 模式下加载各组的实现。
        if mode == "on":
            from solution.impl import Policy, Implementation
        else:
            Policy, Implementation = Baseline, Session
        policy = Policy(budget, threads)
        profile_path = os.environ.get("AIOT_PROFILE")
        profile = [] if profile_path else None
        session = Implementation(cpu, policy, mode == "probe", profile)
        output("READY")
        for line in sys.stdin:
            if int(line) != 1:
                raise ValueError("batch size must be 1")
            row = sys.stdin.readline().rstrip("\n").split("\t")
            req = Request(*map(int, row[:4]), *row[4:])
            run_turn(session, req, output)
        # 全部请求结束后再写盘，避免将文件读写计入单轮推理。
        if profile_path:
            Path(profile_path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
    finally:
        cpu.close()
