# src/cli.py
import os
import sys
import json
import traceback
import click
from tqdm import tqdm
from .config_loader import load_config
from .data_loader import load_prompts
from .model_runner import ModelRunner
from .reporter import save_results_json, save_results_csv, plot_comparisons
from .utils import ensure_dir, logger

@click.command()
@click.option("--config", "-c", required=True, type=str, help="Path to YAML or JSON config file.")
def main(config):
    try:
        cfg = load_config(config)
        models_cfg = cfg.get("models", [])
        dataset_cfg = cfg.get("dataset", {})
        bench_cfg = cfg.get("benchmark", {})
        out_cfg = cfg.get("output", {})
        results_dir = out_cfg.get("results_dir", "results")
        ensure_dir(results_dir)

        prompts = load_prompts(dataset_cfg["path"], input_key=dataset_cfg.get("input_key", "prompt"))

        # device selection
        use_gpu = bench_cfg.get("use_gpu_if_available", True)
        device = "cuda" if torch.cuda.is_available() and use_gpu else "cpu"
        logger.info(f"Running benchmarks on device: {device}")

        all_results = []
        for m_cfg in models_cfg:
            model_name = m_cfg.get("name")
            hf_id = m_cfg.get("hf_id")
            max_new_tokens = m_cfg.get("max_new_tokens", 64)
            logger.info(f"Preparing model {model_name} ({hf_id})")
            try:
                runner = ModelRunner(hf_id=hf_id, device=device, max_new_tokens=max_new_tokens)
            except Exception as e:
                logger.error(f"Skipping model {model_name} due to load error: {e}")
                # record failure for each prompt
                for p in prompts:
                    all_results.append({
                        "model_name": model_name,
                        "model_hf_id": hf_id,
                        "prompt_id": p["id"],
                        "prompt": p[dataset_cfg.get("input_key", "prompt")],
                        "elapsed_sec": None,
                        "tokens_per_sec": 0.0,
                        "peak_rss": None,
                        "peak_gpu_bytes": 0,
                        "quality": {"output_length_tokens": 0, "vocab_diversity": 0.0},
                        "error": str(e)
                    })
                continue

            # run prompts with progress bar
            for p in tqdm(prompts, desc=f"Model {model_name}", unit="prompt"):
                prompt_text = p[dataset_cfg.get("input_key", "prompt")]
                try:
                    res_list = runner.infer(prompt_text, runs_per_prompt=bench_cfg.get("runs_per_prompt", 1))
                    # append metadata and flatten
                    for res in res_list:
                        all_results.append({
                            "model_name": model_name,
                            "model_hf_id": hf_id,
                            "prompt_id": p["id"],
                            "prompt": prompt_text,
                            "elapsed_sec": res.get("elapsed_sec"),
                            "tokens_per_sec": res.get("tokens_per_sec"),
                            "peak_rss": res.get("peak_rss"),
                            "peak_gpu_bytes": res.get("peak_gpu_bytes"),
                            "quality": res.get("quality"),
                            "generated_text": res.get("generated_text"),
                            "error": res.get("error")
                        })
                except Exception as e:
                    logger.error(f"Failed running prompt {p['id']} on {model_name}: {e}\n{traceback.format_exc()}")
                    all_results.append({
                        "model_name": model_name,
                        "model_hf_id": hf_id,
                        "prompt_id": p["id"],
                        "prompt": prompt_text,
                        "elapsed_sec": None,
                        "tokens_per_sec": 0.0,
                        "peak_rss": None,
                        "peak_gpu_bytes": 0,
                        "quality": {"output_length_tokens": 0, "vocab_diversity": 0.0},
                        "generated_text": "",
                        "error": str(e)
                    })

        # Save results
        json_path = os.path.join(results_dir, "raw_results.json")
        csv_path = os.path.join(results_dir, "raw_results.csv")
        save_results_json(all_results, json_path)
        save_results_csv(all_results, csv_path)

        # Generate plots and summary
        plots = plot_comparisons(all_results, results_dir)
        logger.info("Benchmarking completed. Summary:")
        # print a tiny summary to console
        import pandas as pd
        df = pd.DataFrame(all_results)
        agg = df.groupby("model_name").agg(avg_latency=("elapsed_sec", "mean"), avg_tps=("tokens_per_sec", "mean"))
        print(agg.fillna("N/A"))
        logger.info(f"Saved plots and files to {results_dir}. Files: {', '.join(os.listdir(results_dir))}")

    except Exception as e:
        logger.error(f"Fatal error in benchmark CLI: {e}")
        raise

if __name__ == "__main__":
    import torch
    main(prog_name="llm-bench")
