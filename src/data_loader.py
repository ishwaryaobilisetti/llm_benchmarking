# src/data_loader.py
import json
import csv
from pathlib import Path
from typing import List, Dict, Any
from .utils import logger

def load_prompts(path: str, input_key: str = "prompt") -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")
    data = []
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    elif p.suffix.lower() in (".csv", ".tsv"):
        sep = "," if p.suffix.lower() == ".csv" else "\t"
        with p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=sep)
            for row in reader:
                data.append(row)
    else:
        raise ValueError("Prompts file must be .json or .csv/.tsv")
    # ensure each item has 'id' and the input_key
    for i, item in enumerate(data):
        if "id" not in item:
            item["id"] = f"p{i}"
        if input_key not in item:
            raise KeyError(f"Input key '{input_key}' not found in prompt item: {item}")
    logger.info(f"Loaded {len(data)} prompts from {path}")
    return data
