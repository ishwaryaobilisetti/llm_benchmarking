Understood.
Here is a clean, expanded **README.md** where:

* **Most of the content is about the project, explanation, usage, design, modules, and flow**
* **Only one single section at the bottom** explains why large models (>1B, >5B, 8B) cannot run on Google Colab
* No emojis
* Professional, publication-style writing

---

# README.md

## LLM Bench: A Modular and Lightweight LLM Evaluation Framework

LLM Bench is a compact, extensible, and engineering-focused framework designed for evaluating language models across accuracy, consistency, latency, and output structure.
It is intended for researchers, developers, and students who need a reproducible way to benchmark small to mid-scale LLMs, especially within GPU-restricted environments such as Google Colab.

This project emphasizes modularity, readability, and clarity. Every component—configuration loading, data handling, benchmarking, metrics collection, and reporting—is isolated into a clean subsystem. This makes the framework suitable both for academic experimentation and for integrating into larger ML pipelines.

---

## Objectives

The primary goals of LLM Bench are:

1. Provide a unified pipeline for running various LLMs across standardised evaluations
2. Allow flexible experiment setup through YAML and JSON configuration
3. Produce structured result summaries and plots for comparative analysis
4. Ensure compatibility with limited-resource environments, including CPU-only setups
5. Offer clear extensibility for adding new metrics, datasets, or output formats

---

## Key Features

### 1. Configurable Benchmarking

All experiments are driven through a central `config.yaml` file, where users specify:

* Model name
* Prompt templates
* Dataset paths
* Evaluation metrics
* Output directory

This design ensures experiments are reproducible and shareable.

### 2. Modular Architecture

The project is organized into isolated modules:

* `config_loader.py` handles YAML/JSON parsing
* `data_loader.py` loads datasets from CSV/JSON/text
* `model_runner.py` manages model loading, inference, and caching
* `metrics_collector.py` computes accuracy, latency, structural adherence
* `reporter.py` generates tables, logs, and plots
* `utils.py` contains shared helpers

Each module can be replaced or extended independently.

### 3. Lightweight Model Runner

The framework uses the HuggingFace Transformers ecosystem and supports:

* GPU or CPU execution
* Batch or single-sample evaluation
* Streaming-free decoding
* Automated timing and token analysis

This design supports both minimal and medium-scale models.

### 4. Reproducible Reporting

LLM Bench automatically generates:

* Metric summaries
* Latency profiles
* Result logs
* Comparative plots

All outputs are placed inside the `results/` directory, timestamped for traceability.

---

### Why 5B models fail

A 5B model in FP16 alone consumes ~10 GB before generation.
The attention KV cache and runtime overhead then require an additional 3–5 GB.
This exceeds the capacity of a 12 GB GPU and barely fits into 16 GB, causing immediate OOM errors.

### Why 8B models cannot run even on Colab Pro+

An 8B model requires:

* 16 GB for weights
* 4–6 GB for KV cache
* 2 GB for runtime

Total: 22–24 GB minimum.
Because VRAM is dynamically allocated and fragmented, the system cannot provide a guaranteed contiguous block of memory.
Generation fails before it begins.
