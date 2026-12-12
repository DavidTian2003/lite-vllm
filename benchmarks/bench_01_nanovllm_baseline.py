"""Stage 0 Baseline Benchmark: Unmodified upstream nano-vLLM on Qwen3.

Runs two complementary suites without modifying core LLMEngine internals:
1. `grid`: Same (batch_size, prompt_len, gen_len) matrix as bench_00_hf_baseline.py
   for direct apples-to-apples comparison against HuggingFace Transformers.
2. `mixed`: Stratified mixed short/long + 20% shared-prefix serving workload
   measuring Avg/P99 TTFT, Avg/P99 TPOT, Avg/P99 ITL, Avg E2E, and Throughput.
   This serves as the "before optimization" baseline for Stage 1 (LRU Prefix
   Caching), Stage 2 (Chunked Prefill + P/D Mixed Batching), and Stage 3 (PD Disagg).

Example usage on cloud GPU:
    python benchmarks/bench_01_nanovllm_baseline.py \
        --model-path /path/to/Qwen3-0.6B \
        --prompt-lens 128,512,1024 \
        --gen-len 128 \
        --batch-sizes 1,4 \
        --mixed-requests 40
"""

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from nanovllm import LLM, SamplingParams


BASE_PROMPT_TEXT = (
    "Large language model inference systems optimize both prefill and decode "
    "phases by managing key-value cache memory efficiently with paging, "
    "prefix caching, continuous batching, and chunked prefill scheduling. "
)


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def build_distinct_prompts(
    tokenizer,
    prompt_len: int,
    batch_size: int,
    seed_offset: int = 0,
) -> List[List[int]]:
    """Create distinct fixed-length prompts that avoid unintended cross-run prefix hits."""
    unit_ids = tokenizer.encode(BASE_PROMPT_TEXT, add_special_tokens=False)
    repeats = (prompt_len // len(unit_ids)) + 2
    base = (unit_ids * repeats)[:prompt_len]
    vocab_size = getattr(tokenizer, "vocab_size", 32000)

    prompts = []
    for b in range(batch_size):
        row = list(base)
        # Mutate token 0 so every row & iteration hashes to a fresh block_0
        row[0] = (100 + seed_offset * 131 + b * 17) % vocab_size
        prompts.append(row)
    return prompts


def run_instrumented_batch(
    llm: LLM,
    prompts: List[List[int]],
    sampling_params: List[SamplingParams],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute a batch via llm.step() and record per-request TTFT, TPOT, ITL, E2E."""
    torch.cuda.synchronize()
    t_batch_start = time.perf_counter()

    arrival_times: Dict[int, float] = {}
    first_token_times: Dict[int, float] = {}
    last_token_times: Dict[int, float] = {}
    finish_times: Dict[int, float] = {}
    completion_lens: Dict[int, int] = {}
    prompt_lens: Dict[int, int] = {}
    all_itls_ms: List[float] = []

    for prompt, sp in zip(prompts, sampling_params):
        llm.add_request(prompt, sp)
        seq = llm.scheduler.waiting[-1]
        arrival_times[seq.seq_id] = t_batch_start
        prompt_lens[seq.seq_id] = seq.num_prompt_tokens

    prefill_steps = 0
    decode_steps = 0

    while not llm.is_finished():
        outputs, num_tokens = llm.step()
        torch.cuda.synchronize()
        now = time.perf_counter()

        if num_tokens > 0:
            prefill_steps += 1
        else:
            decode_steps += 1

        # Track active sequences that produced a new token in this step
        for seq in llm.scheduler.running:
            sid = seq.seq_id
            comp_len = seq.num_completion_tokens
            if comp_len >= 1:
                if sid not in first_token_times:
                    first_token_times[sid] = now
                    last_token_times[sid] = now
                    completion_lens[sid] = comp_len
                elif comp_len > completion_lens.get(sid, 0):
                    all_itls_ms.append((now - last_token_times[sid]) * 1000.0)
                    last_token_times[sid] = now
                    completion_lens[sid] = comp_len

        # Track sequences that finished in this step
        for sid, comp_token_ids in outputs:
            comp_len = len(comp_token_ids)
            if sid not in first_token_times:
                first_token_times[sid] = now
                last_token_times[sid] = now
            elif comp_len > completion_lens.get(sid, 0):
                all_itls_ms.append((now - last_token_times[sid]) * 1000.0)
                last_token_times[sid] = now
            completion_lens[sid] = comp_len
            finish_times[sid] = now

    t_batch_end = time.perf_counter()
    wall_s = max(t_batch_end - t_batch_start, 1e-9)

    per_req = []
    ttfts_ms = []
    tpots_ms = []
    e2es_ms = []
    total_prompt_tokens = 0
    total_output_tokens = 0

    for sid in sorted(arrival_times.keys()):
        ttft_ms = (first_token_times[sid] - arrival_times[sid]) * 1000.0
        e2e_ms = (finish_times[sid] - arrival_times[sid]) * 1000.0
        out_len = completion_lens[sid]
        decode_tokens = max(out_len - 1, 0)
        tpot_ms = (
            (finish_times[sid] - first_token_times[sid]) * 1000.0 / decode_tokens
            if decode_tokens > 0
            else 0.0
        )
        ttfts_ms.append(ttft_ms)
        tpots_ms.append(tpot_ms)
        e2es_ms.append(e2e_ms)
        total_prompt_tokens += prompt_lens[sid]
        total_output_tokens += out_len
        per_req.append(
            {
                "seq_id": sid,
                "prompt_len": prompt_lens[sid],
                "output_len": out_len,
                "ttft_ms": round(ttft_ms, 2),
                "tpot_ms": round(tpot_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
            }
        )

    decode_phase_s = max(
        (max(finish_times.values()) - min(first_token_times.values())), 1e-9
    )
    decode_tokens_total = sum(max(c - 1, 0) for c in completion_lens.values())

    summary = {
        "num_requests": len(prompts),
        "wall_time_s": round(wall_s, 3),
        "prefill_steps": prefill_steps,
        "decode_steps": decode_steps,
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "avg_ttft_ms": round(float(np.mean(ttfts_ms)), 2),
        "p99_ttft_ms": round(percentile(ttfts_ms, 99), 2),
        "avg_tpot_ms": round(float(np.mean(tpots_ms)), 2),
        "p99_tpot_ms": round(percentile(tpots_ms, 99), 2),
        "avg_itl_ms": round(float(np.mean(all_itls_ms)) if all_itls_ms else 0.0, 2),
        "p99_itl_ms": round(percentile(all_itls_ms, 99), 2),
        "avg_e2e_ms": round(float(np.mean(e2es_ms)), 2),
        "p99_e2e_ms": round(percentile(e2es_ms, 99), 2),
        "decode_tok_s": round(decode_tokens_total / decode_phase_s, 1),
        "output_tok_s": round(total_output_tokens / wall_s, 1),
        "total_tok_s": round((total_prompt_tokens + total_output_tokens) / wall_s, 1),
    }
    return summary, per_req


def run_grid_suite(
    llm: LLM,
    batch_sizes: List[int],
    prompt_lens: List[int],
    gen_len: int,
    temperature: float,
    iters: int,
) -> List[Dict[str, Any]]:
    print("\n=== Suite A: Grid Benchmark (Apples-to-Apples vs HF Baseline) ===")
    print("(Each run uses unique leading tokens to avoid unintended cross-iter prefix hits)")
    header = (
        f"{'BS':>4} | {'Prompt':>6} | {'Gen':>4} | {'TTFT(ms)':>9} | "
        f"{'TPOT(ms)':>9} | {'Dec(tok/s)':>10} | {'Out(tok/s)':>10} | {'E2E(ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    records: List[Dict[str, Any]] = []
    seed_counter = 1
    for bs in batch_sizes:
        for plen in prompt_lens:
            runs = []
            for _ in range(iters):
                prompts = build_distinct_prompts(
                    llm.tokenizer, plen, bs, seed_offset=seed_counter
                )
                seed_counter += 1
                sps = [
                    SamplingParams(
                        temperature=temperature,
                        max_tokens=gen_len,
                        ignore_eos=True,
                    )
                    for _ in range(bs)
                ]
                summary, _ = run_instrumented_batch(llm, prompts, sps)
                runs.append(summary)

            rec = {
                "batch_size": bs,
                "prompt_len": plen,
                "gen_len": gen_len,
                "avg_ttft_ms": round(float(np.mean([r["avg_ttft_ms"] for r in runs])), 2),
                "avg_tpot_ms": round(float(np.mean([r["avg_tpot_ms"] for r in runs])), 2),
                "avg_e2e_ms": round(float(np.mean([r["avg_e2e_ms"] for r in runs])), 2),
                "decode_tok_s": round(float(np.mean([r["decode_tok_s"] for r in runs])), 1),
                "output_tok_s": round(float(np.mean([r["output_tok_s"] for r in runs])), 1),
            }
            records.append(rec)
            print(
                f"{rec['batch_size']:>4} | {rec['prompt_len']:>6} | {rec['gen_len']:>4} | "
                f"{rec['avg_ttft_ms']:>9.2f} | {rec['avg_tpot_ms']:>9.2f} | "
                f"{rec['decode_tok_s']:>10.1f} | {rec['output_tok_s']:>10.1f} | "
                f"{rec['avg_e2e_ms']:>9.2f}"
            )
    return records


def build_mixed_workload(
    tokenizer,
    num_requests: int,
    short_prompt: int = 128,
    long_prompt: int = 1024,
    short_gen: int = 64,
    long_gen: int = 128,
    shared_prefix_ratio: float = 0.2,
    shared_prefix_len: int = 512,
    seed: int = 42,
) -> Tuple[List[List[int]], List[int]]:
    """Build stratified workload: 50% short, 50% long, 20% with a shared prefix."""
    rng = random.Random(seed)
    unit_ids = tokenizer.encode(BASE_PROMPT_TEXT, add_special_tokens=False)
    vocab_size = getattr(tokenizer, "vocab_size", 32000)

    def _make_seq(length: int, tag: int) -> List[int]:
        rep = (length // len(unit_ids)) + 2
        seq = (unit_ids * rep)[:length]
        seq[0] = (500 + tag * 97) % vocab_size
        seq[-1] = (900 + tag * 53) % vocab_size
        return seq

    shared_prefix = _make_seq(shared_prefix_len, tag=9999)
    num_shared = int(round(num_requests * shared_prefix_ratio))
    num_short = num_requests // 2
    num_long = num_requests - num_short

    # Build long requests (first `num_shared` share the common 512-token prefix)
    items = []
    for i in range(num_long):
        if i < num_shared and long_prompt > shared_prefix_len:
            tail = _make_seq(long_prompt - shared_prefix_len, tag=1000 + i)
            prompt = shared_prefix + tail
        else:
            prompt = _make_seq(long_prompt, tag=2000 + i)
        items.append((prompt, long_gen))

    for i in range(num_short):
        prompt = _make_seq(short_prompt, tag=3000 + i)
        items.append((prompt, short_gen))

    rng.shuffle(items)
    prompts = [p for p, _ in items]
    gen_lens = [g for _, g in items]
    return prompts, gen_lens


def run_mixed_suite(
    llm: LLM,
    num_requests: int,
    temperature: float,
    seed: int = 42,
) -> Dict[str, Any]:
    print(
        f"\n=== Suite B: Mixed Serving Workload ({num_requests} reqs: "
        "50% short / 50% long, 20% shared 512-tok prefix) ==="
    )
    prompts, gen_lens = build_mixed_workload(
        llm.tokenizer, num_requests=num_requests, seed=seed
    )
    sps = [
        SamplingParams(temperature=temperature, max_tokens=g, ignore_eos=True)
        for g in gen_lens
    ]
    summary, _ = run_instrumented_batch(llm, prompts, sps)
    print(
        f"Wall Time      : {summary['wall_time_s']:.3f}s "
        f"(prefill_steps={summary['prefill_steps']}, decode_steps={summary['decode_steps']})"
    )
    print(
        f"TTFT (ms)      : Avg = {summary['avg_ttft_ms']:.2f} | P99 = {summary['p99_ttft_ms']:.2f}"
    )
    print(
        f"TPOT (ms)      : Avg = {summary['avg_tpot_ms']:.2f} | P99 = {summary['p99_tpot_ms']:.2f}"
    )
    print(
        f"ITL  (ms)      : Avg = {summary['avg_itl_ms']:.2f} | P99 = {summary['p99_itl_ms']:.2f}"
    )
    print(
        f"E2E  (ms)      : Avg = {summary['avg_e2e_ms']:.2f} | P99 = {summary['p99_e2e_ms']:.2f}"
    )
    print(
        f"Throughput     : Output = {summary['output_tok_s']:.1f} tok/s | "
        f"Total = {summary['total_tok_s']:.1f} tok/s"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 0 Baseline Benchmark for unmodified nano-vLLM."
    )
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "grid", "mixed"],
    )
    parser.add_argument("--prompt-lens", type=str, default="128,512,1024")
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--batch-sizes", type=str, default="1,4")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--mixed-requests", type=int, default=40)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--temperature", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Initializing nano-vLLM from: {args.model_path}")
    print(
        f"GPU: {gpu_name} ({total_vram_gb:.2f} GB) | "
        f"enforce_eager={args.enforce_eager} | "
        f"max_num_batched_tokens={args.max_num_batched_tokens}"
    )

    t0 = time.perf_counter()
    llm = LLM(
        args.model_path,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    init_time_s = time.perf_counter() - t0
    num_kv_blocks = len(llm.scheduler.block_manager.blocks)
    block_size = llm.scheduler.block_size
    print(
        f"Engine ready in {init_time_s:.2f}s | "
        f"KV Cache: {num_kv_blocks} blocks x {block_size} tokens = {num_kv_blocks * block_size} slots"
    )

    # Sanity check + warmup
    sanity = llm.generate(
        ["Explain PagedAttention in one sentence:"],
        SamplingParams(temperature=args.temperature, max_tokens=32),
        use_tqdm=False,
    )[0]["text"].strip()
    print(f"\n[Sanity Check Output]: {sanity}")

    grid_results = []
    mixed_results = {}

    if args.mode in ("all", "grid"):
        grid_results = run_grid_suite(
            llm=llm,
            batch_sizes=parse_int_list(args.batch_sizes),
            prompt_lens=parse_int_list(args.prompt_lens),
            gen_len=args.gen_len,
            temperature=args.temperature,
            iters=args.iters,
        )

    if args.mode in ("all", "mixed"):
        mixed_results = run_mixed_suite(
            llm=llm,
            num_requests=args.mixed_requests,
            temperature=args.temperature,
        )

    model_tag = os.path.basename(os.path.normpath(args.model_path)).replace("/", "_")
    gpu_tag = gpu_name.replace(" ", "_").replace("/", "_")
    out_path = Path(
        args.output or f"results/bench_01_nanovllm_baseline_{model_tag}_{gpu_tag}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "stage": "stage_0_nanovllm_baseline",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": args.model_path,
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "enforce_eager": args.enforce_eager,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "kv_block_size": block_size,
        "num_kv_blocks": num_kv_blocks,
        "init_time_s": round(init_time_s, 2),
        "sanity_output": sanity,
        "grid_results": grid_results,
        "mixed_results": mixed_results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
