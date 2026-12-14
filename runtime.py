"""Single-server CPU inference. No third-party Python packages required."""
import ctypes as ct
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from policy import Baseline, Policy


@dataclass(frozen=True)
class Request:
    id: int
    tenant: int
    urgent: int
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
        self.lib.cpu_save((ct.c_uint8 * length).from_buffer(block), length)
        return block

    def restore(self, block, pos):
        self.lib.cpu_restore((ct.c_uint8 * len(block)).from_buffer(block), len(block), pos)

    def eog(self, token):
        return self.lib.cpu_eog(token)

    def clear(self):
        self.lib.cpu_clear()

    def close(self):
        self.lib.cpu_close()


class Session:
    """Students working on snapshots or decoding may also edit this Python class."""
    def __init__(self, cpu, policy, probe=False, profile=None):
        self.cpu, self.policy, self.probe = cpu, policy, probe
        self.blocks = {}
        self.peak = self.largest = self.hits = self.used = 0
        self.budget = policy.budget
        self.profile = profile

    def save_prefix(self, req, key):
        p = self.policy
        size = self.cpu.size()
        if size <= 0:
            raise ValueError("invalid snapshot")
        self.largest = max(self.largest, size)
        if self.probe or size > self.budget or not p.admit(req, key, size):
            return
        while self.used + size > self.budget:
            old = p.victim(req, key, size)
            self.used -= len(self.blocks.pop(old))
            del p.sizes[old]
            p.used = self.used
        self.peak = max(self.peak, self.used + size)
        self.blocks[key] = self.cpu.save(size)
        self.used += size
        p.used = self.used
        p.sizes[key] = size

    def serve(self, req, emit):
        cpu, p = self.cpu, self.policy
        cpu.threads(*p.thread_counts(req))
        key = cpu.encode(req.prefix, True)
        tail = cpu.encode(req.suffix, False)
        pos = len(key) + len(tail)
        if not tail or pos + req.limit > 4096:
            raise ValueError("invalid sequence length")
        hit = key in self.blocks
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
            emit("T", req.id, token)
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
            self.profile.append(dict(id=req.id, **timings))
        p.after(req, key, timings)
        emit("D", req.id, len(key) if hit else 0)

    def run(self, batch, emit):
        ordered = list(self.policy.order(batch[:]))
        if sorted(ordered, key=lambda r:r.id) != sorted(batch, key=lambda r:r.id):
            raise ValueError("a policy may reorder requests but cannot change or omit them")
        for req in ordered:
            self.serve(req, emit)
        emit("END", self.peak, self.largest)


def output(*args):
    print(*args, flush=True)


def main(model, threads, budget, mode):
    if mode not in ("on", "off", "probe") or int(budget) < 0:
        raise ValueError("mode or budget")
    cpu = CPU(model, int(threads))
    try:
        policy = (Policy if mode == "on" else Baseline)(int(budget), int(threads))
        profile_path = os.environ.get("AIOT_PROFILE")
        profile = [] if profile_path else None
        session = Session(cpu, policy, mode == "probe", profile)
        output("READY")
        for line in sys.stdin:
            n = int(line)
            if not 1 <= n <= 4:
                raise ValueError("batch size")
            batch = []
            for _ in range(n):
                row = sys.stdin.readline().rstrip("\n").split("\t")
                batch.append(Request(*map(int, row[:4]), *row[4:]))
            session.run(batch, output)
        # Write only after EOF so disk I/O does not enter the timed waves.
        if profile_path:
            Path(profile_path).write_text(json.dumps(profile, indent=2), encoding="utf-8")
    finally:
        cpu.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
