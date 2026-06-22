import argparse
import pandas as pd


def pct_improvement(default_value: float, value: float) -> float:
    """Positive means improvement over default."""
    return 100.0 * (default_value - value) / default_value


def normalize_config(row: pd.Series) -> str:
    if row["config_name"] == "default":
        return "default"
    return f"{int(row['max_num_batched_tokens'])}_s{int(row['max_num_seqs'])}"


def analyze_results(path: str, score_mode: str = "latency_plus_ttft") -> None:
    df = pd.read_csv(path)

    df = df[df["failed"].fillna(0).astype(int) == 0].copy()

    for col in ["avg_latency", "avg_ttft", "p95_latency", "p95_ttft"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["config"] = df.apply(normalize_config, axis=1)

    if score_mode == "latency_plus_ttft":
        df["score"] = df["avg_latency"] + df["avg_ttft"]
    elif score_mode == "latency_plus_p95_ttft":
        df["score"] = df["avg_latency"] + df["p95_ttft"]
    elif score_mode == "latency_plus_2x_ttft":
        df["score"] = df["avg_latency"] + 2.0 * df["avg_ttft"]
    else:
        raise ValueError(f"Unknown score mode: {score_mode}")

    metrics = {
        "latency": "avg_latency",
        "ttft": "avg_ttft",
        "score": "score",
    }

    print("\n=== Per-trace winners ===\n")

    per_trace_rows = []

    for trace_id, g in df.groupby("trace_id"):
        default = g[g["config"] == "default"]

        if default.empty:
            print(f"Trace {trace_id}: missing default, skipping")
            continue

        default = default.iloc[0]

        for metric_name, col in metrics.items():
            winner = g.loc[g[col].idxmin()]
            improvement = pct_improvement(default[col], winner[col])

            per_trace_rows.append({
                "trace_id": trace_id,
                "metric": metric_name,
                "winner": winner["config"],
                "winner_value": winner[col],
                "default_value": default[col],
                "improvement_%": improvement,
            })

    per_trace = pd.DataFrame(per_trace_rows)
    print(per_trace.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Winner distribution ===\n")

    for metric_name in metrics:
        counts = (
            per_trace[per_trace["metric"] == metric_name]["winner"]
            .value_counts()
            .reset_index()
        )
        counts.columns = ["config", "wins"]
        print(f"\n{metric_name}:")
        print(counts.to_string(index=False))

    print("\n=== Overall averaged results ===\n")

    avg = (
        df.groupby("config", as_index=False)
        .agg(
            avg_latency=("avg_latency", "mean"),
            std_latency=("avg_latency", "std"),
            avg_ttft=("avg_ttft", "mean"),
            std_ttft=("avg_ttft", "std"),
            avg_score=("score", "mean"),
            std_score=("score", "std"),
            traces=("trace_id", "nunique"),
        )
    )

    default_avg = avg[avg["config"] == "default"].iloc[0]

    avg["latency_improvement_%"] = avg["avg_latency"].apply(
        lambda x: pct_improvement(default_avg["avg_latency"], x)
    )
    avg["ttft_improvement_%"] = avg["avg_ttft"].apply(
        lambda x: pct_improvement(default_avg["avg_ttft"], x)
    )
    avg["score_improvement_%"] = avg["avg_score"].apply(
        lambda x: pct_improvement(default_avg["avg_score"], x)
    )

    avg = avg.sort_values("avg_score")

    print(avg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Overall winners ===\n")

    for metric_name, avg_col in [
        ("latency", "avg_latency"),
        ("ttft", "avg_ttft"),
        ("score", "avg_score"),
    ]:
        winner = avg.loc[avg[avg_col].idxmin()]
        default_value = default_avg[avg_col]
        improvement = pct_improvement(default_value, winner[avg_col])

        print(
            f"{metric_name:8s}: {winner['config']:12s} "
            f"{winner[avg_col]:.3f} vs default {default_value:.3f} "
            f"({improvement:.1f}% improvement)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Path to results.csv")
    parser.add_argument(
        "--score",
        default="latency_plus_ttft",
        choices=[
            "latency_plus_ttft",
            "latency_plus_p95_ttft",
            "latency_plus_2x_ttft",
        ],
    )
    args = parser.parse_args()

    analyze_results(args.csv, args.score)


if __name__ == "__main__":
    main()
