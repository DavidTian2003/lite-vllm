"""Cloud GPU environment verification & hardware roofline micro-probe.

Run this first on the cloud GPU machine after pulling the repository:
    python scripts/check_env.py
"""

import importlib.metadata
import platform
import sys
import time
from typing import Optional


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_transformers_qwen3(version_str: Optional[str]) -> str:
    if not version_str:
        return "MISSING (need >=4.51.0 for Qwen3)"
    parts = []
    for p in version_str.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    if tuple(parts) >= (4, 51):
        return f"{version_str} (OK for Qwen3)"
    return f"{version_str} (TOO OLD: Qwen3 requires transformers>=4.51.0)"


def run_hardware_probe(device: str = "cuda:0") -> None:
    import torch

    print("\n=== Hardware Micro-Probe (BF16 Compute & HBM Bandwidth) ===")
    # 1. HBM memory copy bandwidth probe (256 MB tensor copy)
    numel = 64 * 1024 * 1024  # 64M fp32 elements = 256 MB
    src = torch.empty(numel, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters
    # Read 256 MB + Write 256 MB = 512 MB moved
    bw_gbps = (2 * src.numel() * src.element_size()) / elapsed / 1e9
    print(f"Empirical HBM Bandwidth : {bw_gbps:.1f} GB/s")
    del src, dst

    # 2. BF16 GEMM TFLOPS probe (4096 x 4096 x 4096)
    if torch.cuda.is_bf16_supported():
        m = n = k = 4096
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=device)
        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize()

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / iters
        tflops = (2 * m * n * k) / elapsed / 1e12
        print(f"Empirical BF16 GEMM     : {tflops:.1f} TFLOPS")
        print(
            f"Ridge Point (approx)    : {tflops * 1e3 / max(bw_gbps, 1e-6):.1f} FLOPs/Byte"
        )
        del a, b
    else:
        print("BF16 GEMM Probe         : SKIPPED (GPU does not support native BF16)")

    torch.cuda.empty_cache()


def main() -> None:
    print("=== System & Python ===")
    print(f"OS                      : {platform.platform()}")
    print(f"Python                  : {sys.version.split()[0]}")

    print("\n=== PyTorch & CUDA ===")
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed.")
        sys.exit(1)

    print(f"PyTorch                 : {torch.__version__}")
    print(f"CUDA available          : {torch.cuda.is_available()}")
    print(f"CUDA build version      : {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Please run this on a GPU machine.")
        sys.exit(1)

    num_gpus = torch.cuda.device_count()
    print(f"GPU count               : {num_gpus}")
    for idx in range(num_gpus):
        props = torch.cuda.get_device_properties(idx)
        cc = f"SM{props.major}{props.minor}"
        vram_gb = props.total_memory / (1024 ** 3)
        print(
            f"  GPU[{idx}]                : {props.name} | {vram_gb:.2f} GB | {cc} | "
            f"BF16={'Yes' if props.major >= 8 else 'No'}"
        )
        if props.major < 8:
            print(
                f"  WARNING: GPU[{idx}] ({cc}) is older than Ampere (SM80). "
                "Native BF16 and FlashAttention-2 are not supported."
            )

    print("\n=== Key Dependencies ===")
    deps = [
        ("transformers", _check_transformers_qwen3(_pkg_version("transformers"))),
        ("safetensors", _pkg_version("safetensors") or "MISSING"),
        ("xxhash", _pkg_version("xxhash") or "MISSING (needed by Prefix Caching)"),
        ("triton", _pkg_version("triton") or "MISSING"),
        ("flash-attn", _pkg_version("flash-attn") or "MISSING (required by nano-vllm Attention)"),
        ("datasets", _pkg_version("datasets") or "MISSING"),
        ("pyzmq", _pkg_version("pyzmq") or "MISSING (needed in Stage 3 PD Disagg)"),
        ("pytest", _pkg_version("pytest") or "MISSING"),
        ("nano-vllm-opt", _pkg_version("nano-vllm-opt") or "Not installed (run: pip install -e . --no-deps)"),
    ]
    for pkg, status in deps:
        print(f"  {pkg:<20s}: {status}")

    run_hardware_probe("cuda:0")
    print("\nEnvironment check complete.")


if __name__ == "__main__":
    main()
