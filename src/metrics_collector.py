# src/metrics_collector.py
import time
import threading
from typing import Dict, Any, List
import psutil
from .utils import logger
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False

class GPUMonitor:
    def __init__(self, sample_interval: float = 0.05):
        self.sample_interval = sample_interval
        self._stop = threading.Event()
        self._thread = None
        self.peak_gpu_mem = 0  # in bytes

    def _poll(self):
        while not self._stop.is_set():
            try:
                # read total used across GPUs, track max
                total_used = 0
                if NVML_AVAILABLE:
                    device_count = pynvml.nvmlDeviceGetCount()
                    for i in range(device_count):
                        h = pynvml.nvmlDeviceGetHandleByIndex(i)
                        info = pynvml.nvmlDeviceGetMemoryInfo(h)
                        total_used += info.used
                    if total_used > self.peak_gpu_mem:
                        self.peak_gpu_mem = total_used
            except Exception:
                pass
            time.sleep(self.sample_interval)

    def start(self):
        if not NVML_AVAILABLE:
            logger.debug("NVML not available; GPU monitoring disabled.")
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        if not NVML_AVAILABLE:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

class MetricCollector:
    def __init__(self):
        self.process = psutil.Process()
        self.gpu_monitor = GPUMonitor()

    def start_monitor(self):
        self.before_mem = self.process.memory_info().rss
        self.gpu_monitor.start()

    def stop_monitor(self):
        self.after_mem = self.process.memory_info().rss
        self.peak_rss = max(self.before_mem, self.after_mem)  # conservative baseline
        self.gpu_monitor.stop()
        self.peak_gpu = getattr(self.gpu_monitor, "peak_gpu_mem", 0)

    def snapshot_mem(self) -> Dict[str,int]:
        mi = self.process.memory_info()
        return {"rss": mi.rss, "vms": mi.vms}

    @staticmethod
    def quality_metrics(text: str, tokenizer=None) -> Dict[str, Any]:
        tokens = []
        try:
            if tokenizer:
                tokens = tokenizer.encode(text, add_special_tokens=False)
            else:
                tokens = text.split()
        except Exception:
            tokens = text.split()
        total = len(tokens)
        unique = len(set(tokens))
        diversity = unique / total if total > 0 else 0.0
        return {"output_length_tokens": total, "vocab_diversity": diversity}
