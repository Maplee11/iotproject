"""Single-server CPU inference. No third-party Python packages required."""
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

    def save_into(self, block):
        """将当前快照直接写入恰好 size() 字节的可写连续缓冲区。"""
        view = memoryview(block).cast("B")
        self.lib.cpu_save((ct.c_uint8 * len(view)).from_buffer(view), len(view))

    def restore(self, block, pos):
        self.lib.cpu_restore((ct.c_uint8 * len(block)).from_buffer(block), len(block), pos)

    def eog(self, token):
        return self.lib.cpu_eog(token)

    def clear(self):
        self.lib.cpu_clear()

    def close(self):
        self.lib.cpu_close()


class Session:
    """固定的默认推理过程。子类可以重写 infer、save_prefix 等实现。"""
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

    def infer(self, req, emit_token):
        cpu, p = self.cpu, self.policy
        key = cpu.encode(req.prefix, True)
        tail = cpu.encode(req.suffix, False)
        pos = len(key) + len(tail)
        if not tail or pos + req.limit > 4096:
            raise ValueError("invalid sequence length")
        hit = key in self.blocks
        p.missing_tokens = len(tail) if hit else pos
        cpu.threads(*p.thread_counts(req))
        start = time.perf_counter_ns()
        if hit:
            cpu.restore(self.blocks[key], len(key))
            p.hit(req, key)
            self.hits += 1
        else:
            cpu.feed(key, 0)
        ready = time.perf_counter_ns()
        if not hit and (self.budget or self.probe):
            self.save_prefix(req, key)
        saved = time.perf_counter_ns()
        token = cpu.feed(tail, len(key))
        first = time.perf_counter_ns()
        decode_ns = 0
        for j in range(req.limit):
            emit_token(token)
            if cpu.eog(token) or j + 1 == req.limit:
                break
            step = time.perf_counter_ns()
            token = cpu.feed([token], pos)
            decode_ns += time.perf_counter_ns() - step
            pos += 1
        generated = time.perf_counter_ns()
        cpu.clear()
        cleared = time.perf_counter_ns()
        # The first prediction comes from the last input token. A restored
        # prefix is charged to restore_ns, never to prefill_ns as well.
        prefix_ns = ready - start
        timings = dict(hit=hit, prefix_ns=prefix_ns, save_ns=saved-ready,
                       rest_ns=cleared-saved, restore_ns=prefix_ns if hit else 0,
                       prefill_ns=(0 if hit else prefix_ns) + first-saved,
                       decode_ns=decode_ns, clear_ns=cleared-generated)
        if self.profile is not None:
            self.profile.append(dict(id=req.id, task=req.task, turn=req.turn, **timings))
        p.after(req, key, timings)
        return len(key) if hit else 0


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
    if mode not in ("on", "off", "probe") or int(budget) < 0:
        raise ValueError("mode or budget")
    cpu = CPU(model, int(threads))
    try:
        # off/probe 从不导入学生模块。
        if mode == "on":
            from solution.impl import Policy, Implementation
        else:
            Policy, Implementation = Baseline, Session
        policy = Policy(int(budget), int(threads))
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
        # Write only after EOF so disk I/O does not enter the timed turns.
        if profile_path:
            Path(profile_path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
    finally:
        cpu.close()
