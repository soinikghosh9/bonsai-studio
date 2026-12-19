"""Will a GGUF model fit in the GPU's free memory? Simplified from the check Bonsai Studio runs before every load.

Why it exists: on Windows an over-full GPU does not fail. The driver moves the overflow to system RAM and the model keeps
answering, only far slower. So the need is worked out first, from the file's own header, and the plan is changed if needed.

    python vram_check.py model.gguf --ctx 32768
    python vram_check.py --self-test
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path

MIB = 2 ** 20
MARGIN_MIB = 512            # compute buffers and driver; an allowance, not a measurement
MIN_CTX, CTX_STEP = 8192, 8192
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _string(f) -> str:
    return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")


def _value(f, kind: int):
    if kind in SCALARS:
        fmt = "<" + SCALARS[kind]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if kind == 8:
        return _string(f)
    if kind == 9:
        item, count = struct.unpack("<IQ", f.read(12))
        return [_value(f, item) for _ in range(count)]
    raise ValueError(f"unknown GGUF value type {kind}")


def read_header(path: Path) -> tuple[dict, list[tuple[str, int]]]:
    """Metadata, and (tensor name, bytes). A tensor's size is the gap to the next offset, so new quant types still work."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _version, n_tensors, n_meta = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(n_meta):
            key = _string(f)
            meta[key] = _value(f, struct.unpack("<I", f.read(4))[0])
        infos = []
        for _ in range(n_tensors):
            name = _string(f)
            f.seek(8 * struct.unpack("<I", f.read(4))[0], 1)        # skip the dimensions
            _kind, offset = struct.unpack("<IQ", f.read(12))
            infos.append((offset, name))
        align = int(meta.get("general.alignment", 32))
        end = path.stat().st_size - math.ceil(f.tell() / align) * align
    infos.sort()
    ends = [offset for offset, _ in infos[1:]] + [end]
    return meta, [(name, stop - start) for (start, name), stop in zip(infos, ends)]


def need_mib(path: Path, ctx: int) -> dict:
    """Weights, attention cache (16-bit) and margin, with every layer on the GPU. Assumes full attention in all layers."""
    meta, tensors = read_header(path)
    arch = meta["general.architecture"]

    def get(key, default=None):
        value = meta.get(f"{arch}.{key}", default)
        return max(value) if isinstance(value, list) else value

    layers = get("block_count") or len({m[1] for name, _ in tensors if (m := re.match(r"blk\.(\d+)\.", name))})
    heads = get("attention.head_count")
    kv_heads = get("attention.head_count_kv", heads)
    key_len = get("attention.key_length", get("embedding_length") // heads)
    value_len = get("attention.value_length", key_len)
    weights = sum(size for _, size in tensors) / MIB
    cache = layers * kv_heads * (key_len + value_len) * 2 * ctx / MIB
    return {"weights": round(weights), "cache": round(cache), "margin": MARGIN_MIB,
            "total": math.ceil(weights + cache + MARGIN_MIB)}


def free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def plan(path: Path, ctx: int, free: int) -> dict:
    """Keep the model whole and shorten the context until it fits; refuse when even the shortest does not."""
    asked = ctx
    need = need_mib(path, ctx)
    while need["total"] > free and ctx - CTX_STEP >= MIN_CTX:
        ctx -= CTX_STEP
        need = need_mib(path, ctx)
    return {"fits": need["total"] <= free, "ctx": ctx, "asked_ctx": asked, "free": free, "need": need}


def self_test() -> None:
    """A tiny made-up GGUF file: 2 layers, 4 heads of 256, one 1 MiB tensor per layer. No download, no GPU."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    meta = text("general.architecture") + struct.pack("<I", 8) + text("toy")
    for key, value in {"block_count": 2, "embedding_length": 1024, "attention.head_count": 4}.items():
        meta += text(f"toy.{key}") + struct.pack("<II", 4, value)
    tensors = b"".join(text(f"blk.{i}.w") + struct.pack("<IQIQ", 1, MIB, 24, i * MIB) for i in range(2))
    head = b"GGUF" + struct.pack("<IQQ", 3, 2, 4) + meta + tensors
    head += b"\0" * (-len(head) % 32)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "toy.gguf"
        model.write_bytes(head + b"\0" * (2 * MIB))
        need = need_mib(model, 32768)
        assert need["weights"] == 2 and need["cache"] == 256, need      # 2 * 4 * (256 + 256) * 2 bytes * 32768
        assert plan(model, 32768, 800)["ctx"] == 32768
        short = plan(model, 32768, 650)
        assert short["fits"] and short["ctx"] == 16384, short
        assert not plan(model, 32768, 100)["fits"]
    print("checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--free", type=int, help="free GPU memory in MiB (default: ask nvidia-smi)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.model:
        free = args.free if args.free is not None else free_mib()
        print(need_mib(args.model, args.ctx) if free is None else plan(args.model, args.ctx, free))
    else:
        parser.print_help()
