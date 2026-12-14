"""仅用于无权重自检。用标准库生成单层、随机初始化的 GGUF，不能回答巡检问题。"""
import math
import random
from struct import pack


def make_model(path):
    # GGUF v3，小端，32 字节对齐。用逐字节词表覆盖任意 UTF-8 输入。
    def string(text):
        data = text.encode("utf-8")
        return pack("<Q", len(data)) + data

    vocab = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"]
    n = len(vocab)
    metadata = {
        "general.architecture": (8, string("llama")),
        "general.name": (8, string("AIoT offline smoke test (untrained)")),
        "tokenizer.ggml.model": (8, string("llama")),
        "tokenizer.ggml.tokens": (9, pack("<IQ", 8, n) + b"".join(map(string, vocab))),
        "tokenizer.ggml.scores": (9, pack("<IQ", 6, n) + bytes(4*n)),
        "tokenizer.ggml.token_type": (9, pack("<IQ", 5, n) + pack(f"<{n}i", 2, 3, 3, *([6]*256), 1)),
        "llama.attention.layer_norm_rms_epsilon": (6, pack("<f", 1e-5)),
    }
    for key, value in {
        "tokenizer.ggml.unknown_token_id": 0, "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2, "llama.context_length": 4096,
        "llama.embedding_length": 32, "llama.block_count": 1,
        "llama.feed_forward_length": 64, "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 2, "llama.rope.dimension_count": 8,
    }.items():
        metadata[key] = (4, pack("<I", value))

    shapes = {
        "token_embd": (32, n), "output_norm": (32,), "output": (32, n),
        "blk.0.attn_norm": (32,), "blk.0.attn_q": (32, 32),
        "blk.0.attn_k": (32, 16), "blk.0.attn_v": (32, 16),
        "blk.0.attn_output": (32, 32), "blk.0.ffn_norm": (32,),
        "blk.0.ffn_gate": (32, 64), "blk.0.ffn_up": (32, 64), "blk.0.ffn_down": (64, 32),
    }
    rng = random.Random(1222)
    data = bytearray()
    with path.open("wb") as file:
        file.write(pack("<4sIQQ", b"GGUF", 3, len(shapes), len(metadata)))
        for key, (kind, payload) in metadata.items():
            file.write(string(key) + pack("<I", kind) + payload)
        for name, shape in shapes.items():
            file.write(string(name + ".weight") + pack("<I", len(shape)))
            file.write(pack(f"<{len(shape)}QIQ", *shape, 0, len(data)))
            size = math.prod(shape)
            values = [1.0] * size if len(shape) == 1 else [rng.uniform(-0.15, 0.15) for _ in range(size)]
            data.extend(pack(f"<{size}f", *values))
        file.write(bytes(-file.tell() % 32))
        file.write(data)
