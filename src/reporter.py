# src/reporter.py
import json
import os
from typing import List, Dict, Any
import pandas as pd
import matplotlib.pyplot as plt
from .utils import ensure_dir, logger

def save_results_json(results: List[Dict[str, Any]], path: str):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved JSON results to {path}")

def save_results_csv(results: List[Dict[str, Any]], path: str):
    ensure_dir(os.path.dirname(path) or ".")
    # flatten nested 'quality' column
    rows = []
    for rec in results:
        flat = {k: v for k, v in rec.items() if k != "quality"}
        q = rec.get("quality", {})
        for qk, qv in q.items():
            flat[f"quality_{qk}"] = qv
        rows.append(flat)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    logger.info(f"Saved CSV results to {path}")

def plot_comparisons(results: List[Dict[str, Any]], out_dir: str):
    ensure_dir(out_dir)
    # convert to DataFrame for simple plotting
    rows = []
    for r in results:
        base = {
            "model": r.get("model_name"),
            "prompt_id": r.get("prompt_id"),
            "elapsed_sec": r.get("elapsed_sec"),
            "tokens_per_sec": r.get("tokens_per_sec"),
            "peak_rss": r.get("peak_rss"),
            "peak_gpu_bytes": r.get("peak_gpu_bytes"),
            "error": r.get("error")
        }
        q = r.get("quality", {})
        base.update(q)
        rows.append(base)
    df = pd.DataFrame(rows)
    # some basic aggregation: average latency and peak memory per model
    agg = df.groupby("model").agg(
        avg_latency=("elapsed_sec", "mean"),
        median_latency=("elapsed_sec", "median"),
        avg_tps=("tokens_per_sec", "mean"),
        peak_rss=("peak_rss", "max"),
        peak_gpu=("peak_gpu_bytes", "max")
    ).reset_index()

    # Plot average latency bar chart
    plt.figure(figsize=(8,4))
    plt.bar(agg['model'], agg['avg_latency'])
    plt.ylabel("Average Latency (s)")
    plt.title("Average Latency per Model")
    plt.xticks(rotation=30, ha='right')
    lat_path = os.path.join(out_dir, "avg_latency.png")
    plt.tight_layout()
    plt.savefig(lat_path)
    plt.close()
    logger.info(f"Saved avg latency plot to {lat_path}")

    # Plot peak memory usage (RSS) bar chart
    plt.figure(figsize=(8,4))
    # convert bytes to MB for RSS and MiB for GPU
    rss_mb = agg['peak_rss'] / (1024**2)
    plt.bar(agg['model'], rss_mb)
    plt.ylabel("Peak RSS (MB)")
    plt.title("Peak RAM Usage per Model")
    plt.xticks(rotation=30, ha='right')
    mem_path = os.path.join(out_dir, "peak_ram.png")
    plt.tight_layout()
    plt.savefig(mem_path)
    plt.close()
    logger.info(f"Saved peak RAM plot to {mem_path}")

    # GPU memory (if present) plot
    if agg['peak_gpu'].notnull().any():
        plt.figure(figsize=(8,4))
        g_mb = (agg['peak_gpu'] / (1024**2)).fillna(0)
        plt.bar(agg['model'], g_mb)
        plt.ylabel("Peak GPU Memory (MB)")
        plt.title("Peak GPU Memory per Model")
        plt.xticks(rotation=30, ha='right')
        gpu_path = os.path.join(out_dir, "peak_gpu.png")
        plt.tight_layout()
        plt.savefig(gpu_path)
        plt.close()
        logger.info(f"Saved peak GPU plot to {gpu_path}")

    # Save aggregated CSV
    agg_path = os.path.join(out_dir, "aggregated_metrics.csv")
    agg.to_csv(agg_path, index=False)
    logger.info(f"Saved aggregated metrics to {agg_path}")

    return {"avg_latency_plot": lat_path, "peak_ram_plot": mem_path, "aggregated_csv": agg_path}
