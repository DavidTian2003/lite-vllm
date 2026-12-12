"""Stage 0 Benchmark: Native HuggingFace Transformers baseline on Qwen3.

Measures exact TTFT, TPOT, Decode throughput, End-to-End throughput,
model weight VRAM, and peak VRAM across different (batch_size, prompt_len)
configurations using a clean greedy decode loop with KV cache.

Example usage on cloud GPU:
    python benchmarks/bench_00_hf_baseline.py \
        --model-path /root/autodl-tmp/models/Qwen3-0.6B \
        --prompt-lens 128,512,1024 \
        --gen-len 128 \
        --batch-sizes 1,4
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

BASE_PROMPT_TEXT = (
    "Large language model inference systems optimize both prefill and decode "
    "phases by managing key-value cache memory efficiently with paging, "
    "prefix caching, continuous batching, and chunked prefill scheduling. "
)


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def build_exact_prompt_ids(
    tokenizer: AutoTokenizer, prompt_len: int, batch_size: int, device: torch.device
) -> torch.Tensor:
    """Create a deterministic [batch_size, prompt_len] token tensor without padding."""
    unit_ids = tokenizer.encode(BASE_PROMPT_TEXT, add_special_tokens=False)
    if not unit_ids:
        raise ValueError("Failed to tokenize base prompt text.")
    repeats = (prompt_len // len(unit_ids)) + 2
    seq = (unit_ids * repeats)[:prompt_len]
    # Add tiny variation across batch rows so rows are distinct prompts
    rows = []
    vocab_size = getattr(tokenizer, "vocab_size", 32000)
    for b in range(batch_size):
        row = list(seq)
        row[0] = (row[0] + b) % vocab_size
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.inference_mode()
def run_single_config(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    gen_len: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Run greedy prefill + decode loop and measure exact timings & peak VRAM."""
    batch_size, prompt_len = input_ids.shape
    device = input_ids.device

    def _run_once() -> Dict[str, float]:
        torch.cuda.synchronize(device)
        t_prefill_start = time.perf_counter()

        outputs = model(input_ids=input_ids, use_cache=True)
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values

        torch.cuda.synchronize(device)
        t_prefill_end = time.perf_counter()

        decode_steps = max(gen_len - 1, 0)
        for _ in range(decode_steps):
            outputs = model(
                input_ids=next_tokens,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past_key_values = outputs.past_key_values

        torch.cuda.synchronize(device)
        t_decode_end = time.perf_counter()

        ttft_s = t_prefill_end - t_prefill_start
        decode_s = t_decode_end - t_prefill_end
        total_s = t_decode_end - t_prefill_start
        return {
            "ttft_ms": ttft_s * 1000.0,
            "decode_ms": decode_s * 1000.0,
            "tpot_ms": (decode_s * 1000.0 / decode_steps) if decode_steps > 0 else 0.0,
            "e2e_ms": total_s * 1000.0,
            "prefill_tok_s": (batch_size * prompt_len) / max(ttft_s, 1e-9),
            "decode_tok_s": (batch_size * decode_steps) / max(decode_s, 1e-9)
            if decode_steps > 0
            else 0.0,
            "e2e_out_tok_s": (batch_size * gen_len) / max(total_s, 1e-9),
        }

    # Warmup
    for _ in range(warmup):
        _run_once()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    runs = [_run_once() for _ in range(iters)]
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    avg = {
        key: sum(r[key] for r in runs) / len(runs)
        for key in runs[0].keys()
    }
    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "ttft_ms": round(avg["ttft_ms"], 2),
        "tpot_ms": round(avg["tpot_ms"], 2),
        "e2e_ms": round(avg["e2e_ms"], 2),
        "prefill_tok_s": round(avg["prefill_tok_s"], 1),
        "decode_tok_s": round(avg["decode_tok_s"], 1),
        "e2e_out_tok_s": round(avg["e2e_out_tok_s"], 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


@torch.inference_mode()
def run_sanity_generation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_new_tokens: int = 32,
) -> str:
    """Run a short deterministic prompt to verify model weights & tokenizer."""
    prompt = "Explain PagedAttention in one sentence:"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    outputs = model(input_ids=input_ids, use_cache=True)
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past = outputs.past_key_values
    generated = [next_token.item()]

    for _ in range(max_new_tokens - 1):
        outputs = model(input_ids=next_token, past_key_values=past, use_cache=True)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past = outputs.past_key_values
        tok_id = next_token.item()
        generated.append(tok_id)
        if tok_id == tokenizer.eos_token_id:
            break

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 0 HuggingFace Transformers baseline benchmark."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Local path (or HF repo id) to Qwen3 model, e.g. /root/models/Qwen3-0.6B",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=list(DTYPE_MAP.keys()),
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Transformers attention backend (default: sdpa).",
    )
    parser.add_argument(
        "--prompt-lens",
        type=str,
        default="128,512,1024",
        help="Comma-separated prompt lengths.",
    )
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,4",
        help="Comma-separated batch sizes.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output JSON path (defaults to results/bench_00_hf_<model>_<gpu>.json).",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run this benchmark.")

    device = torch.device("cuda:0")
    dtype = DTYPE_MAP[args.dtype]
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)

    print(f"Loading model from: {args.model_path}")
    print(f"GPU: {gpu_name} ({total_vram_gb:.2f} GB) | dtype={args.dtype} | attn={args.attn_impl}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_load0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        attn_implementation=args.attn_impl,
    ).to(device)
    model.eval()
    torch.cuda.synchronize(device)

    load_time_s = time.perf_counter() - t_load0
    weight_vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"Model loaded in {load_time_s:.2f}s | Weight VRAM: {weight_vram_gb:.3f} GB")

    sample_text = run_sanity_generation(model, tokenizer, device)
    print(f"\n[Sanity Check Output]: {sample_text}\n")

    prompt_lens = parse_int_list(args.prompt_lens)
    batch_sizes = parse_int_list(args.batch_sizes)

    header = (
        f"{'BS':>4} | {'Prompt':>6} | {'Gen':>4} | {'TTFT(ms)':>9} | "
        f"{'TPOT(ms)':>9} | {'Dec(tok/s)':>10} | {'E2E(tok/s)':>10} | {'Peak(GB)':>8}"
    )
    print(header)
    print("-" * len(header))

    records: List[Dict[str, Any]] = []
    for bs in batch_sizes:
        for plen in prompt_lens:
            input_ids = build_exact_prompt_ids(tokenizer, plen, bs, device)
            try:
                res = run_single_config(
                    model=model,
                    input_ids=input_ids,
                    gen_len=args.gen_len,
                    warmup=args.warmup,
                    iters=args.iters,
                )
                records.append(res)
                print(
                    f"{res['batch_size']:>4} | {res['prompt_len']:>6} | {res['gen_len']:>4} | "
                    f"{res['ttft_ms']:>9.2f} | {res['tpot_ms']:>9.2f} | "
                    f"{res['decode_tok_s']:>10.1f} | {res['e2e_out_tok_s']:>10.1f} | "
                    f"{res['peak_vram_gb']:>8.3f}"
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"{bs:>4} | {plen:>6} | {args.gen_len:>4} | OOM")
                records.append(
                    {
                        "batch_size": bs,
                        "prompt_len": plen,
                        "gen_len": args.gen_len,
                        "error": "OOM",
                    }
                )

    model_tag = os.path.basename(os.path.normpath(args.model_path)).replace("/", "_")
    gpu_tag = gpu_name.replace(" ", "_").replace("/", "_")
    out_path = Path(
        args.output or f"results/bench_00_hf_{model_tag}_{gpu_tag}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "stage": "stage_0_hf_baseline",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": args.model_path,
        "model_type": getattr(model.config, "model_type", "unknown"),
        "dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "load_time_s": round(load_time_s, 2),
        "weight_vram_gb": round(weight_vram_gb, 3),
        "sanity_output": sample_text,
        "results": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
