# src/config_loader.py
import yaml
import json
from typing import Dict, Any
from pathlib import Path
from .utils import logger

def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if p.suffix.lower() in (".yml", ".yaml"):
        with p.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    elif p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        raise ValueError("Config must be a .yaml/.yml or .json file.")
    logger.info(f"Loaded config from {path}")
    return cfg
