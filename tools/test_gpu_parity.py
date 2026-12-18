#!/usr/bin/env python3
"""Verify native Metal 4.1 ergo-metal GPU forward pass against MLX & NumPy naive reference."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, "$HOME/ai/ergo")
from ergo_model import load_ergo_shard
from test_parity import _make_tiny_checkpoint, _naive_ref_forward


def main() -> None:
    cfg = {
        "model_type": "ergo",
        "hidden_size": 256,
        "num_hidden_layers": 4,  # 0: dense+local, 1: moe+local, 2: moe+local, 3: moe+global
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,         # Matches real Ergo D=128!
        "vocab_size": 256,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 1024,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "local_attention_window": 6,  # Tests SWA wrap-around!
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 256,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 128,
        "shared_intermediate_size": 256,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_load_balance_strategy": "deepseek",
        "moe_expert_output_rms_norm": True,
        "tie_word_embeddings": False,
    }

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td)
        weights = _make_tiny_checkpoint(ckpt, cfg)
        toks = list(range(1, 21))  # B=20 -> exercises NAX prefill (>=16), cached decode past SWA=6!

        # 1. MLX reference
        mlx_model, _ = load_ergo_shard(ckpt, group=None)
        mlx_logits = np.array(mlx_model(mx.array([toks], dtype=mx.int32))[0].astype(mx.float32))

        # 2. Naive NumPy reference
        ref_logits = _naive_ref_forward(cfg, weights, toks)

        # 3. Native Metal 4.1 engine:
        #   - B=20 verify-MoE (mpm=100)
        #   - B=20 NAX-MoE BM=32 path (mpm=16)
        #   - B=192 NAX-MoE BM=64 + BF16 MoE RDMA path (mpm=16)
        for label, seq_len, mpm, chunk in (
            ("verify-B10", 10, 100, 64),
            ("verify-MoE", 20, 100, 64),
            ("NAX-BM32",   20,  16, 64),
            ("NAX-BM64",  192,  16, 256),
        ):
            t_seq = [((i % 200) + 1) for i in range(seq_len)]
            tail = min(seq_len, 64)
            mlx_l = np.array(mlx_model(mx.array([t_seq], dtype=mx.int32))[0, -tail:].astype(mx.float32))
            cmd = [
                "./build/ergo-metal",
                "test-dir",
                "--model", str(ckpt),
                "--metallib", "./build/ergo.metallib",
                "--ctx", "256",
                "--chunk", str(chunk),
                "--prompt-len", str(seq_len),
                "--moe-prefill-min", str(mpm),
            ]
            subprocess.run(cmd, check=True)
            metal_logits = np.fromfile(ckpt / "metal_logits.bin", dtype=np.float32).reshape(tail, cfg["vocab_size"])

            diff_mlx = float(np.max(np.abs(metal_logits - mlx_l)))
            cos_mlx = float(np.sum(metal_logits * mlx_l) / (np.linalg.norm(metal_logits) * np.linalg.norm(mlx_l)))
            top1 = float(np.mean(np.argmax(metal_logits, axis=-1) == np.argmax(mlx_l, axis=-1)))

            extra = ""
            if seq_len == 20:
                diff_ref = float(np.max(np.abs(metal_logits - ref_logits)))
                cos_ref = float(np.sum(metal_logits * ref_logits) / (np.linalg.norm(metal_logits) * np.linalg.norm(ref_logits)))
                extra = f" | vs Ref: max_diff={diff_ref:.5f}, cos={cos_ref:.6f}"
            print(
                f"[{label:10s}] vs MLX: max_diff={diff_mlx:.5f}, cos={cos_mlx:.6f}, top1={top1*100:.1f}%{extra}"
            )
            min_cos = 0.999 if seq_len == 20 else 0.998
            assert cos_mlx > min_cos and top1 >= 0.95, f"Parity failed ({label}): cos={cos_mlx}, top1={top1}"

        # 4. Tree-masked attention + non-spine KV compaction parity test!
        subprocess.run([
            "./build/ergo-metal",
            "test-tree", "--model", str(ckpt),
            "--metallib", "./build/ergo.metallib",
            "--ctx", "256", "--chunk", "64",
        ], check=True)

        # 5. Move 2 hot-expert replication + zero-RDMA dynamic EP load-balancing parity test!
        subprocess.run([
            "./build/ergo-metal",
            "test-ep-rep", "--model", str(ckpt),
            "--metallib", "./build/ergo.metallib",
            "--ctx", "256", "--chunk", "64",
        ], check=True)

    # Also test B=192 with topk=num_experts (zero random router tie flips) -> asserts cos > 0.9999 on BM=64 + BF16 MoE!
    cfg_all = dict(cfg, num_experts=4, num_experts_per_tok=4)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td)
        _make_tiny_checkpoint(ckpt, cfg_all)
        mlx_model, _ = load_ergo_shard(ckpt, group=None)
        t_seq = [((i % 200) + 1) for i in range(192)]
        mlx_l = np.array(mlx_model(mx.array([t_seq], dtype=mx.int32))[0, -64:].astype(mx.float32))
        subprocess.run([
            "./build/ergo-metal",
            "test-dir", "--model", str(ckpt),
            "--metallib", "./build/ergo.metallib",
            "--ctx", "256", "--chunk", "256", "--prompt-len", "192", "--moe-prefill-min", "16",
        ], check=True)
        ml = np.fromfile(ckpt / "metal_logits.bin", dtype=np.float32).reshape(64, cfg_all["vocab_size"])
        diff = float(np.max(np.abs(ml - mlx_l)))
        cos = float(np.sum(ml * mlx_l) / (np.linalg.norm(ml) * np.linalg.norm(mlx_l)))
        print(f"[BM64-EXACT] vs MLX: max_diff={diff:.5f}, cos={cos:.6f}")
        assert cos > 0.9999 and diff < 0.06, f"BM64-EXACT failed: cos={cos}, diff={diff}"

    print("ALL METAL 4.1 GPU PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
