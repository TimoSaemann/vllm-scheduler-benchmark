import argparse
import asyncio
import csv
import os
import random
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from openai import AsyncOpenAI

MODELS = {
    "qwen_0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen_3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen_7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama_1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama_3b": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma_1b": "google/gemma-3-1b-it",
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS.keys(), default="qwen_0.5b")
args = parser.parse_args()

MODEL_NAME = args.model
MODEL = MODELS[MODEL_NAME]

BASE_URL = "http://localhost:8000/v1"
RESULTS_CSV = "results.csv"

TRACE_DURATION_S = 10.0
SERVER_SHUTDOWN_SLEEP_S = 3.0

CONFIGS = [
    ("default", None, None),

    ("mbt_1024_s64", 1024, 64),
    ("mbt_1024_s128", 1024, 128),

    ("mbt_2048_s96", 2048, 96),
    ("mbt_2048_s128", 2048, 128),

    ("mbt_4096_s64", 4096, 64),
    ("mbt_4096_s96", 4096, 96),
    ("mbt_4096_s128", 4096, 128),

    ("mbt_8192_s96", 8192, 96),
    ("mbt_8192_s128", 8192, 128),

    ("mbt_16384_s64", 16384, 64),
    ("mbt_16384_s96", 16384, 96),
    ("mbt_16384_s128", 16384, 128),

    ("mbt_32768_s64", 32768, 64),
    ("mbt_32768_s96", 32768, 96),
    ("mbt_32768_s128", 32768, 128),
]

WORKLOAD_TYPES = [
    "rag",
]

@dataclass
class RequestSpec:
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    request_id: int


def percentile(xs, p):
    if not xs:
        return float("nan")
    return float(np.percentile(xs, p))


def make_prompt(prompt_tokens: int, trace_id: int, request_id: int) -> str:
    nonce = f"trace={trace_id} request={request_id} random={random.randint(0, 1_000_000_000)}"
    filler = ("hello " * prompt_tokens).strip()
    return f"{nonce}\nSummarize this text:\n{filler}\nSummary:"


def sample_trace(
    trace_id: int,
    duration_s: float,
    workload_type: str,
) -> tuple[str, list[RequestSpec]]:

    requests = []

    if workload_type == "rag":
        rate = random.uniform(1.0, 10.0)
        t = 0.0
        i = 0
        while t < duration_s:
            t += random.expovariate(rate)
            if t >= duration_s:
                break

            prompt_tokens = random.choice([4096, 8192, 12288, 16384, 24576])
            output_tokens = random.choice([32, 64, 128, 256, 512])
            requests.append(RequestSpec(t, prompt_tokens, output_tokens, i))
            i += 1

    else:
        raise ValueError(f"Unknown workload_type: {workload_type}")

    return workload_type, requests


def trace_features(workload_type: str, requests: list[RequestSpec], duration_s: float) -> dict:
    prompt_tokens = [r.prompt_tokens for r in requests]
    output_tokens = [r.output_tokens for r in requests]

    # approximate peak concurrency based only on requested output length is hard;
    # for v1 use arrival density proxy: max arrivals in any 1s window
    arrivals = [r.arrival_s for r in requests]
    peak_arrivals_1s = 0
    for t in arrivals:
        peak_arrivals_1s = max(peak_arrivals_1s, sum(1 for a in arrivals if t <= a < t + 1.0))

    return {
        "workload_type": workload_type,
        "num_requests": len(requests),
        "request_rate": len(requests) / duration_s,
        "prompt_mean": mean(prompt_tokens) if prompt_tokens else 0,
        "prompt_p50": percentile(prompt_tokens, 50),
        "prompt_p95": percentile(prompt_tokens, 95),
        "prompt_max": max(prompt_tokens) if prompt_tokens else 0,
        "output_mean": mean(output_tokens) if output_tokens else 0,
        "output_p50": percentile(output_tokens, 50),
        "output_p95": percentile(output_tokens, 95),
        "output_max": max(output_tokens) if output_tokens else 0,
        "peak_arrivals_1s": peak_arrivals_1s,
    }


def start_vllm(
    max_num_batched_tokens: int | None,
    max_num_seqs: int | None,
) -> subprocess.Popen:
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--no-enable-log-requests",
    ]

    if max_num_batched_tokens is not None:
        cmd += ["--max-num-batched-tokens", str(max_num_batched_tokens)]

    if max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(max_num_seqs)]

    print("START SERVER:", " ".join(cmd))

    return subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

def stop_vllm(proc: subprocess.Popen) -> None:
    print("STOP SERVER")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(SERVER_SHUTDOWN_SLEEP_S)


async def one_request(client, spec: RequestSpec, trace_id: int) -> dict:
    prompt = make_prompt(spec.prompt_tokens, trace_id, spec.request_id)
    t0 = time.perf_counter()

    first_token_time = None
    last_token_time = None
    usage = None
    chunks = 0

    stream = await client.completions.create(
        model=MODEL,
        prompt=prompt,
        max_tokens=spec.output_tokens,
        temperature=0.0,
        stream=True,
        extra_body={
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
        },
    )

    async for chunk in stream:
        now = time.perf_counter()

        if chunk.choices:
            text = chunk.choices[0].text
            if text:
                if first_token_time is None:
                    first_token_time = now
                last_token_time = now
                chunks += 1

        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage

    t1 = time.perf_counter()

    completion_tokens = usage.completion_tokens if usage else spec.output_tokens
    prompt_tokens = usage.prompt_tokens if usage else None

    ttft = None if first_token_time is None else first_token_time - t0
    tpot = None
    if first_token_time is not None:
        tpot = (t1 - first_token_time) / max(completion_tokens - 1, 1)

    return {
        "request_id": spec.request_id,
        "latency": t1 - t0,
        "ttft": ttft,
        "tpot": tpot,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunks": chunks,
    }


async def replay_trace(trace_id: int, requests: list[RequestSpec]) -> list[dict]:
    client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")
    t_start = time.perf_counter()
    tasks = []

    async def schedule_request(spec: RequestSpec):
        now = time.perf_counter()
        sleep_s = t_start + spec.arrival_s - now
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)
        return await one_request(client, spec, trace_id)

    for spec in requests:
        tasks.append(asyncio.create_task(schedule_request(spec)))

    if not tasks:
        return []

    return await asyncio.gather(*tasks)


def summarize_run(results: list[dict], wall_time: float) -> dict:
    if not results:
        return {
            "avg_latency": float("nan"),
            "p95_latency": float("nan"),
            "avg_ttft": float("nan"),
            "p95_ttft": float("nan"),
            "avg_tpot": float("nan"),
            "p95_tpot": float("nan"),
        }

    latencies = [r["latency"] for r in results]
    ttfts = [r["ttft"] for r in results if r["ttft"] is not None]
    tpots = [r["tpot"] for r in results if r["tpot"] is not None]
    completion_tokens = [r["completion_tokens"] for r in results]

    return {
        "avg_latency": mean(latencies),
        "p95_latency": percentile(latencies, 95),
        "avg_ttft": mean(ttfts),
        "p95_ttft": percentile(ttfts, 95),
        "avg_tpot": mean(tpots),
        "p95_tpot": percentile(tpots, 95),
    }


def append_row(row: dict) -> None:
    path = Path(RESULTS_CSV)
    write_header = not path.exists()

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)



def wait_for_server(proc, timeout_s=600):
    import time
    import requests

    start = time.time()
    last_error = None

    while time.time() - start < timeout_s:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise RuntimeError(
                "vLLM process exited during startup\n\n"
                f"STDOUT:\n{stdout.decode(errors='replace')}\n\n"
                f"STDERR:\n{stderr.decode(errors='replace')}"
            )

        try:
            r = requests.get("http://localhost:8000/v1/models", timeout=2)
            if r.status_code == 200:
                return
            last_error = f"status={r.status_code}, body={r.text[:500]}"
        except Exception as e:
            last_error = repr(e)

        time.sleep(2)

    proc.terminate()
    try:
        stdout, stderr = proc.communicate(timeout=10)
    except Exception:
        proc.kill()
        stdout, stderr = proc.communicate()

    raise RuntimeError(
        f"vLLM did not start after {timeout_s}s. Last error: {last_error}\n\n"
        f"STDOUT:\n{stdout.decode(errors='replace')}\n\n"
        f"STDERR:\n{stderr.decode(errors='replace')}"
    )


async def warmup_server() -> None:
    client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")

    for i in range(3):
        await client.completions.create(
            model=MODEL,
            prompt=("hello " * 128).strip(),
            max_tokens=32,
            temperature=0.0,
            extra_body={"ignore_eos": True},
        )

async def run_one(trace_id: int, workload_type: str, requests: list[RequestSpec],
                  config_name: str, max_num_batched_tokens: int | None, max_num_seqs: int | None) -> None:
    features = trace_features(workload_type, requests, TRACE_DURATION_S)

    proc = start_vllm(max_num_batched_tokens, max_num_seqs)
    print("Waiting for vLLM startup...")
    wait_for_server(proc, timeout_s=600)

    await warmup_server()

    failed = 0
    error = ""

    try:
        wall_t0 = time.perf_counter()
        results = await replay_trace(trace_id, requests)
        wall_t1 = time.perf_counter()
        metrics = summarize_run(results, wall_t1 - wall_t0)
    except Exception as e:
        failed = 1
        error = repr(e)
        metrics = {
            "avg_latency": float("nan"),
            "p95_latency": float("nan"),
            "avg_ttft": float("nan"),
            "p95_ttft": float("nan"),
            "avg_tpot": float("nan"),
            "p95_tpot": float("nan"),
        }
    finally:
        stop_vllm(proc)


    row = {
        "trace_id": trace_id,
        **features,
        "config_name": config_name,
        "max_num_batched_tokens": (
            max_num_batched_tokens
            if max_num_batched_tokens is not None
            else "default"
        ),
        "max_num_seqs": (
            max_num_seqs
            if max_num_seqs is not None
            else "default"
        ),
        **metrics,
        "failed": failed,
        "error": error,
    }

    print(row)
    append_row(row)


async def main():
    num_traces_per_type = 10

    workload_types = []
    for wt in WORKLOAD_TYPES:
        workload_types.extend([wt] * num_traces_per_type)

    traces = []
    for trace_id, workload_type in enumerate(workload_types):
        workload_type, requests = sample_trace(
            trace_id,
            TRACE_DURATION_S,
            workload_type,
        )
        traces.append((trace_id, workload_type, requests))

    for trace_id, workload_type, requests in traces:
        print("=" * 80)
        print(f"TRACE {trace_id}: {workload_type}, requests={len(requests)}")
        for config_name, mbt, max_seqs in CONFIGS:
            await run_one(
                trace_id,
                workload_type,
                requests,
                config_name,
                mbt,
                max_seqs,
            )


if __name__ == "__main__":
    asyncio.run(main())
