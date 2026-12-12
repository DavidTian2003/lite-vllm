# lite-vllm (基于 nano-vLLM 扩展优化)

基于 `nano-vLLM`（Qwen3 架构）分阶段扩展与系统调优的轻量化大模型推理框架，聚焦 **Paged KV Cache、Prefix Caching (LRU)、Chunked Prefill + P/D 混合连续批处理、PD 分离与投机解码**，每阶段均配有可复现 Benchmark。

## 复现与优化路线图

- [x] **Stage 0**：引入 `nano-vllm` 基线 + 云端硬件探针 + HF 基线 & 原版 `nano-vllm` 基线评测
- [ ] **Stage 1**：Prefix Caching 升级（真实 $O(1)$ LRU 驱逐 + 命中率统计 + 单元测试）+ 前缀命中率 Benchmark
- [ ] **Stage 2**：调度系统重构 —— **Chunked Prefill + P/D 混合连续批处理** + ShareGPT 100 请求压测
- [ ] **Stage 3**：**PD 分离原型**（Router + Prefill/Decode 双实例 + NCCL 传输 Paged KV Cache）+ 双卡混部 vs 分离对比
- [ ] **Stage 4（扩展）**：**投机解码**（Draft-Model 无损拒绝采样 + BlockManager KV 回滚）

## 云端 GPU 快速开始（Stage 0）

```bash
# 1. 拉取代码并安装基础依赖（不覆盖云端预装的 CUDA PyTorch / Triton）
pip install -r requirements.txt
pip install -e . --no-deps

# 2. 若云端未预装 flash-attn，先查 Python/PyTorch/CUDA 版本并装对应预编译包（避免源码编译耗时）
python -c "import sys, torch; print(f'py{sys.version_info.major}{sys.version_info.minor}', torch.__version__, torch.version.cuda)"
# 示例（若环境已有 flash-attn 可跳过）：
# pip install flash-attn --no-build-isolation

# 3. 检查 GPU、依赖与实测带宽/算力
python scripts/check_env.py

# 4. 跑基线 A：原生 HuggingFace Transformers
python benchmarks/bench_00_hf_baseline.py \
    --model-path /你的路径/Qwen3-0.6B \
    --prompt-lens 128,512,1024 \
    --gen-len 128 \
    --batch-sizes 1,4

# 5. 跑基线 B：原版 nano-vLLM（同口径 Grid + 混合长短请求压力测试）
python benchmarks/bench_01_nanovllm_baseline.py \
    --model-path /你的路径/Qwen3-0.6B \
    --prompt-lens 128,512,1024 \
    --gen-len 128 \
    --batch-sizes 1,4 \
    --mixed-requests 40
```
