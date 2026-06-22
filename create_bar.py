import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = [
    {
        "model": "Llama 3.2 1B",
        "latency": 17.0,
        "ttft": 39.9,
        "score": 21.0,
    },
    {
        "model": "Gemma 3 1B",
        "latency": 21.3,
        "ttft": 52.7,
        "score": 27.7,
    },
    {
        "model": "Qwen2.5 0.5B",
        "latency": 43.2,
        "ttft": 75.3,
        "score": 50.1,
    },
]

df = pd.DataFrame(data)

metrics = ["latency", "ttft", "score"]
labels = ["Latency", "TTFT", "Score"]

x = np.arange(len(df["model"]))
width = 0.24

fig, ax = plt.subplots(figsize=(10, 5.5))

colors = ["#4E79A7", "#F28E2B", "#59A14F"]


for i, metric in enumerate(metrics):
    values = df[metric].values
    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=labels[i],
        color=colors[i]
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

ax.set_title(
    "vLLM Scheduler Tuning for Long-Context RAG",
    fontsize=20,
    pad=25,
)

fig.text(
    0.5,
    0.88,
    "4k–24k input • 32–512 output • Poisson arrivals • RTX 5090",
    ha="center",
    fontsize=12,
    color="dimgray"
)

ax.set_ylabel("Improvement over vLLM default (%)")
ax.set_xticks(x)
ax.set_xticklabels(df["model"])
ax.set_ylim(0, 85)
ax.legend(title="Metric", loc="upper left")
ax.grid(axis="y", alpha=0.25)


plt.tight_layout()
plt.savefig("vllm_scheduler_small_models.png", dpi=300, bbox_inches="tight")
plt.savefig("vllm_scheduler_small_models.pdf", bbox_inches="tight")
plt.show()
