# vLLM Scheduler Benchmark

A small benchmark suite to evaluate how vLLM scheduler parameters affect inference performance under different workloads.

![vLLM Scheduler Benchmark](results/vllm_scheduler.png)
## Motivation

vLLM provides scheduler defaults, but are they always optimal?

This repository benchmarks different values of:

- `max_num_batched_tokens`
- `max_num_seqs`

for long-context RAG workloads and compares them against the vLLM default scheduler.

The experiments show that scheduler tuning can significantly improve:

- End-to-end latency
- Time To First Token (TTFT)
- A combined score balancing both metrics (score = latency + TTFT)

depending on the model and workload characteristics.

---

## Models

The benchmark currently supports:

- Qwen2.5 0.5B
- Llama 3.2 1B
- Gemma 3 1B

---

## Workload

The default workload is a synthetic long-context RAG scenario:

- Prompt length: 4k – 24k tokens
- Output length: 32 – 512 tokens
- Poisson request arrivals
- 10 s trace duration

Example:

```python
prompt_tokens = random.choice([4096, 8192, 12288, 16384, 24576])
output_tokens = random.choice([32, 64, 128, 256, 512])
```

---

## Installation

Create a conda environment:

```bash
conda create -n vllm-bench python=3.12
conda activate vllm-bench
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

You also need:

- A CUDA-capable GPU
- vLLM installed
- Access to the benchmarked HuggingFace models



## Usage

Start the benchmark for a specific model:

```bash
python benchmark_vllm.py --model qwen_0.5b

python benchmark_vllm.py --model llama_1b

python benchmark_vllm.py --model gemma_1b
```

Results are written to model-specific CSV files.

---

## Example Findings

For long-context RAG on an RTX 5090:

| Model | Latency ↓ | TTFT ↓ | Score (Latency + TTFT) ↓ |
|-------|----------:|-------:|--------:|
| Llama 3.2 1B | 17% | 40% | 21% |
| Gemma 3 1B | 21% | 53% | 28% |
| Qwen2.5 0.5B | 43% | 75% | 50% |

Compared to the vLLM default scheduler.

---

## Takeaway

vLLM scheduler defaults are not always optimal.

It depends on:

- Model and size
- Workload characteristics
- Optimization target (Latency vs TTFT)

This motivates adaptive scheduler tuning or cost models that select scheduler parameters dynamically.
