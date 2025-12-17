# src/model_runner.py
import time
from typing import Dict, Any, Optional
import traceback
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from tqdm import tqdm
from .metrics_collector import MetricCollector
from .utils import logger, Timer

class ModelRunner:
    def __init__(self, hf_id: str, device: str = "cpu", max_new_tokens: int = 64):
        self.hf_id = hf_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            logger.info(f"Loading tokenizer for {self.hf_id} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id, use_fast=True)
            # for models without pad token, set eos as pad
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            logger.info(f"Loading model for {self.hf_id} ... (this may take time)")
            # Use AutoModelForCausalLM if available
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.hf_id, torch_dtype=torch.float16 if self.device.startswith("cuda") else None)
            except Exception:
                # fallback: try generic from_pretrained
                self.model = AutoModelForCausalLM.from_pretrained(self.hf_id)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model {self.hf_id} loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load model {self.hf_id}: {e}")
            raise

    def infer(self, prompt: str, runs_per_prompt: int = 1) -> Dict[str, Any]:
        results = []
        for r in range(runs_per_prompt):
            mc = MetricCollector()
            input_ids = self.tokenizer(prompt, return_tensors="pt", truncation=True).input_ids.to(self.device)
            timer = Timer()
            try:
                mc.start_monitor()
                timer.start()
                # Generation
                with torch.no_grad():
                    out = self.model.generate(
                        input_ids,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                elapsed = timer.stop()
                mc.stop_monitor()

                # decode only the newly generated portion if possible
                generated_text = self.tokenizer.decode(out[0], skip_special_tokens=True)
                # throughput: tokens / sec (use generated token count)
                num_tokens = len(self.tokenizer.encode(generated_text, add_special_tokens=False))
                tps = num_tokens / elapsed if elapsed and elapsed > 0 else 0.0

                quality = MetricCollector.quality_metrics(generated_text, tokenizer=self.tokenizer)

                results.append({
                    "prompt": prompt,
                    "generated_text": generated_text,
                    "elapsed_sec": elapsed,
                    "tokens": num_tokens,
                    "tokens_per_sec": tps,
                    "peak_rss": getattr(mc, "peak_rss", None),
                    "peak_gpu_bytes": getattr(mc, "peak_gpu", 0),
                    "quality": quality,
                    "error": None
                })
            except Exception as e:
                # catch OOM and other failures
                mc.stop_monitor()
                logger.error(f"Error during inference for model {self.hf_id}: {e}\n{traceback.format_exc()}")
                results.append({
                    "prompt": prompt,
                    "generated_text": "",
                    "elapsed_sec": None,
                    "tokens": 0,
                    "tokens_per_sec": 0.0,
                    "peak_rss": getattr(mc, "peak_rss", None),
                    "peak_gpu_bytes": getattr(mc, "peak_gpu", 0),
                    "quality": {"output_length_tokens": 0, "vocab_diversity": 0.0},
                    "error": str(e)
                })
        return results
