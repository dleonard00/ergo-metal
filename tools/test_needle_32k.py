#!/usr/bin/env python3
"""Long-context (>32,768 tokens) needle-in-a-haystack qualification gate for ergo-metal.

Embeds three unique random secrets at depths 0.10, 0.50, and 0.90 of a >33K-token
document (exceeding both Ergo's 512-token local SWA window and Ergo-dspark's 32,768
sliding window), verifies verbatim recovery of all three needles, measures cold >32K
prefill throughput, and verifies cluster memory stays within cap (<420 GiB/Mac, <1 GiB swap).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

FILLER = (
    "log_entry: node=studio-cluster subsystem=storage_wal epoch={idx} "
    "crc32=0x{idx:08x} page_offset={off} latency_us=142 status=COMMITTED "
    "note=routine_background_compaction_checkpoint_verified_without_errors.\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8092/v1")
    ap.add_argument("--model", default="Ergo")
    ap.add_argument("--lines", type=int, default=860, help="Filler lines (~34,000 tokens)")
    args = ap.parse_args()

    n10 = f"AMBER-FALCON-{uuid.uuid4().hex[:6].upper()}"
    n50 = f"COBALT-ORCHID-{uuid.uuid4().hex[:6].upper()}"
    n90 = f"QUARTZ-NEBULA-{uuid.uuid4().hex[:6].upper()}"

    i10 = int(args.lines * 0.10)
    i50 = int(args.lines * 0.50)
    i90 = int(args.lines * 0.90)

    parts = [f"Run tag {uuid.uuid4().hex[:8]}. Carefully read the telemetry log below:\n\n"]
    for i in range(args.lines):
        if i == i10:
            parts.append(f"\n[CRITICAL ARCHIVE KEY ALPHA (depth 10%): {n10}]\n\n")
        elif i == i50:
            parts.append(f"\n[CRITICAL ARCHIVE KEY BETA (depth 50%): {n50}]\n\n")
        elif i == i90:
            parts.append(f"\n[CRITICAL ARCHIVE KEY GAMMA (depth 90%): {n90}]\n\n")
        parts.append(FILLER.format(idx=i, off=i * 4096))

    parts.append(
        "\nList the exact values of CRITICAL ARCHIVE KEY ALPHA, BETA, and GAMMA "
        "from the log above, one per line, verbatim."
    )
    prompt = "".join(parts)

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.perf_counter()
    t_first = None
    usage = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
    t_end = time.perf_counter()

    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = (t_end - t_first) if t_first is not None else 0.0
    p_tok = int(usage.get("prompt_tokens", 0))
    c_tok = int(usage.get("completion_tokens", 0))
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    ok10 = n10 in content
    ok50 = n50 in content
    ok90 = n90 in content
    ok_len = p_tok >= 32768

    mem_raw = subprocess.check_output(
        ["./tools/mem_macos.sh", "--proc", "ergo-metal", "--json"],
        text=True,
        timeout=15,
    )
    mem = json.loads(mem_raw)
    peak_gib = mem.get("max_node_bytes", 0) / (1024**3)
    swap_mib = mem.get("max_swap_used_bytes", 0) / (1024**2)
    ok_mem = peak_gib < 420.0 and swap_mib < 1024.0

    prefill_tps = p_tok / ttft if ttft > 0 else 0.0
    decode_tps = max(c_tok - 1, 0) / gen_s if gen_s > 0 and c_tok > 1 else 0.0

    print(f"prompt_tokens={p_tok} (need >= 32768: {'PASS' if ok_len else 'FAIL'})")
    print(f"completion_tokens={c_tok}  TTFT={ttft:.2f}s ({prefill_tps:.1f} tok/s)  decode={decode_tps:.2f} tok/s")
    print(f"needle@0.10 ({n10}): {'PASS' if ok10 else 'FAIL'}")
    print(f"needle@0.50 ({n50}): {'PASS' if ok50 else 'FAIL'}")
    print(f"needle@0.90 ({n90}): {'PASS' if ok90 else 'FAIL'}")
    print(f"memory: peak={peak_gib:.2f} GiB (<420)  swap={swap_mib:.1f} MiB (<1024) -> {'PASS' if ok_mem else 'FAIL'}")
    print(f"content:\n{content.strip()}")
    if not (ok10 and ok50 and ok90):
        print(f"reasoning_tail:\n{reasoning[-400:]}")

    passed = ok_len and ok10 and ok50 and ok90 and ok_mem
    print(f"\n32K NEEDLE QUALIFICATION: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
