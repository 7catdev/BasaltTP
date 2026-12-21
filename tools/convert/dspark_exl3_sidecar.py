#!/usr/bin/env python3
"""Pack Mia's adaptive 1.50 bpw EXL3 mul1 DSpark routed experts into a DSPXEXL3 v1 sidecar.

Reads `mtp-adaptive{0,1,2}.safetensors` (3 stages x 128 routed experts, n_embd=5120, n_ff=2304),
verifies `mul1 == 0x83DCD12D` on every projection (`w1`, `w3`, `w2`), transposes each trellis from
`[k/16, n/16, words]` to Basalt's output-major `[n/16, k/16, words]` layout, aligns each expert
blob to 256 bytes, and writes a sidecar consumed via `BASALT_DSPARK_EXL3=<path>`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time

import numpy as np

N_STAGES = 3
N_EXP = 128
N_EMBD = 5120
N_FF = 2304
MUL1_MAGIC = 0x83DCD12D
K2_VALID = {2, 3, 4, 5}
DIMS = {"w1": (N_EMBD, N_FF), "w3": (N_EMBD, N_FF), "w2": (N_FF, N_EMBD)}
VEC_BYTES = 6 * (N_EMBD + N_FF)


def pack_sidecar(input_dir: pathlib.Path, output: pathlib.Path) -> None:
    t0 = time.time()
    entries: list[tuple[int, int, int, int, int, int, int]] = []
    payload = bytearray()
    hist: dict[tuple[str, int], int] = {}

    for stage in range(N_STAGES):
        shard = input_dir / f"mtp-adaptive{stage}.safetensors"
        if not shard.is_file():
            raise FileNotFoundError(f"missing shard: {shard}")
        with shard.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            base = 8 + hlen
            for exp in range(N_EXP):
                k2s: dict[str, int] = {}
                mats: dict[str, bytes] = {}
                vecs: dict[tuple[str, str], bytes] = {}
                for proj, (k, n) in DIMS.items():
                    prefix = f"mtp.{stage}.ffn.experts.{exp}.{proj}."
                    mi = hdr[prefix + "mul1"]
                    f.seek(base + mi["data_offsets"][0])
                    mv = struct.unpack("<I", f.read(4))[0]
                    if mv != MUL1_MAGIC:
                        raise ValueError(f"{shard.name} {prefix}mul1 = 0x{mv:08x} != 0x{MUL1_MAGIC:08x}")
                    ti = hdr[prefix + "trellis"]
                    sh = ti["shape"]
                    if ti["dtype"] != "I16" or sh[0] != k // 16 or sh[1] != n // 16 or sh[2] % 8 != 0:
                        raise ValueError(f"{shard.name} {prefix}trellis unexpected dtype/shape: {ti['dtype']} {sh}")
                    k2 = sh[2] // 8
                    if k2 not in K2_VALID:
                        raise ValueError(f"{shard.name} {prefix}trellis unsupported k2={k2}")
                    k2s[proj] = k2
                    hist[(proj, k2)] = hist.get((proj, k2), 0) + 1
                    f.seek(base + ti["data_offsets"][0])
                    raw = f.read(ti["data_offsets"][1] - ti["data_offsets"][0])
                    arr = np.frombuffer(raw, dtype=np.uint16).reshape(k // 16, n // 16, sh[2])
                    mats[proj] = np.ascontiguousarray(arr.transpose(1, 0, 2)).tobytes()
                    for vp, nv in (("suh", k), ("svh", n)):
                        vi = hdr[prefix + vp]
                        if vi["dtype"] != "F16" or vi["shape"] != [nv]:
                            raise ValueError(f"{shard.name} {prefix}{vp} unexpected dtype/shape: {vi['dtype']} {vi['shape']}")
                        f.seek(base + vi["data_offsets"][0])
                        vecs[(proj, vp)] = f.read(nv * 2)
                if k2s["w1"] != k2s["w3"]:
                    raise ValueError(f"stage {stage} exp {exp}: w1 k2={k2s['w1']} != w3 k2={k2s['w3']}")
                pad = (-len(payload)) & 255
                if pad:
                    payload.extend(b"\x00" * pad)
                off = len(payload)
                up_off = len(mats["w1"])
                down_off = up_off + len(mats["w3"])
                vec_off = down_off + len(mats["w2"])
                payload.extend(mats["w1"])
                payload.extend(mats["w3"])
                payload.extend(mats["w2"])
                for proj in ("w1", "w3", "w2"):
                    payload.extend(vecs[(proj, "suh")])
                    payload.extend(vecs[(proj, "svh")])
                b_bytes = len(payload) - off
                if b_bytes != vec_off + VEC_BYTES:
                    raise ValueError(f"stage {stage} exp {exp}: byte mismatch {b_bytes} != {vec_off + VEC_BYTES}")
                entries.append((off, b_bytes, up_off, down_off, vec_off, k2s["w1"], k2s["w2"]))

    header_size = 32 + len(entries) * 32
    data_off = (header_size + 255) & ~255
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as out:
        out.write(struct.pack("<8sIIIIII", b"DSPXEXL3", 1, N_STAGES, N_EXP, N_EMBD, N_FF, data_off))
        for off, bb, uo, do, vo, gk, dk in entries:
            out.write(struct.pack("<QQIIIHH", off, bb, uo, do, vo, gk, dk))
        out.write(b"\x00" * (data_off - header_size))
        out.write(payload)

    print(f"Wrote {output} ({(data_off + len(payload)) / 1024**3:.4f} GiB) in {time.time() - t0:.1f}s")
    print(f"Verified all {N_STAGES * N_EXP * len(DIMS)} mul1 tensors == 0x{MUL1_MAGIC:08X}")
    print("Bitrate histogram:", dict(sorted(hist.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=pathlib.Path, required=True, help="Directory with mtp-adaptive{0,1,2}.safetensors")
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Output path for dspark_exl3.bin")
    args = parser.parse_args()
    pack_sidecar(args.input_dir, args.output)


if __name__ == "__main__":
    main()
