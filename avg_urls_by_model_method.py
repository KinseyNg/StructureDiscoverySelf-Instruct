#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute average URLs generated per (model, method) from url_statistics.csv.

Output is suitable for filling the "UUC" (or "avg URLs generated") column in
Table 5: Performance Comparison of Fine-Tuned Models.

Table 5 structure:
- Models: GPT-2, DistilGPT, Qwen3-4B, Qwen3-0.6B, TinyLlama, Microsoft Phi-2
- Methods: Base Line Model, Seed Dialog trained, Self-Instruction trained

Usage:
  python avg_urls_by_model_method.py [url_statistics.csv]
  python avg_urls_by_model_method.py --csv url_statistics.csv --out avg_urls_by_model_method.csv
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# Table 5 model order and display names
TABLE_MODELS_ORDER = [
    "GPT-2",
    "DistilGPT",
    "Qwen3-4B",
    "Qwen3-0.6B",
    "TinyLlama",
    "Microsoft Phi-2",
]

TABLE_METHODS_ORDER = [
    "Base Line Model",
    "Seed Dialog trained",
    "Self-Instruction trained",
]


def normalize_table_model(model_name: str) -> Optional[str]:
    """Map CSV model_name to Table 5 model label, or None if not one of the six."""
    if not model_name or not isinstance(model_name, str):
        return None
    name = model_name.strip().lower()
    # Order matters: check distilgpt2 before gpt2
    if "distilgpt2" in name or "distilgpt" in name:
        return "DistilGPT"
    if "gpt2" in name:
        return "GPT-2"
    if "qwen3-4b" in name or "qwen3-4b" in name:
        return "Qwen3-4B"
    if "qwen3-0.6b" in name or "qwen3-0.6b" in name:
        return "Qwen3-0.6B"
    if "tinyllama" in name:
        return "TinyLlama"
    if "phi-2" in name or "microsoft_phi" in name:
        return "Microsoft Phi-2"
    return None


def normalize_table_method(model_type: str, model_name: str) -> Optional[str]:
    """Map CSV model_type (and optionally model_name) to Table 5 method label."""
    if not model_type or not isinstance(model_type, str):
        model_type = ""
    if not model_name or not isinstance(model_name, str):
        model_name = ""
    type_lower = model_type.strip().lower()
    name_lower = model_name.strip().lower()
    if type_lower == "raw" or (not type_lower and ("raw_" in name_lower or name_lower.startswith("raw"))):
        return "Base Line Model"
    if type_lower == "seeddialog" or "seeddialog" in name_lower:
        return "Seed Dialog trained"
    if type_lower == "fine-tuned" or "fixed" in name_lower or "distributed" in name_lower or "finetuned" in name_lower:
        return "Self-Instruction trained"
    # Fallback by name
    if "raw_" in name_lower:
        return "Base Line Model"
    if "seeddialog" in name_lower:
        return "Seed Dialog trained"
    if "fixed" in name_lower or "distributed" in name_lower:
        return "Self-Instruction trained"
    return None


def load_and_aggregate(csv_path: Path) -> Tuple[List[dict], Dict]:
    """
    Load url_statistics.csv, add table_model/table_method, aggregate by (model, method).
    Returns (list of rows for summary CSV, dict (table_model, table_method) -> {avg_urls, n_tests, total_urls}).
    """
    rows_by_key = defaultdict(lambda: {"total_urls": [], "n": 0})
    summary_rows = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "total_urls" not in (reader.fieldnames or []):
            raise SystemExit("CSV must contain a 'total_urls' column.")
        for row in reader:
            try:
                total_urls = int(float(row.get("total_urls", 0)))
            except (TypeError, ValueError):
                total_urls = 0
            model_name = row.get("model_name", "")
            model_type = row.get("model_type", "")
            table_model = normalize_table_model(model_name)
            table_method = normalize_table_method(model_type, model_name)
            if table_model is None or table_method is None:
                continue
            key = (table_model, table_method)
            rows_by_key[key]["total_urls"].append(total_urls)
            rows_by_key[key]["n"] += 1

    # Build aggregates
    result = {}
    for (table_model, table_method), data in rows_by_key.items():
        urls = data["total_urls"]
        n = len(urls)
        avg = sum(urls) / n if n else 0
        result[(table_model, table_method)] = {
            "avg_urls_generated": round(avg, 2),
            "n_tests": n,
            "total_urls": sum(urls),
        }
        summary_rows.append({
            "table_model": table_model,
            "table_method": table_method,
            "avg_urls_generated": round(avg, 2),
            "n_tests": n,
            "total_urls": sum(urls),
        })

    return summary_rows, result


def print_table(aggregates: Dict) -> None:
    """Print a text table matching Table 5 layout (model / method / avg URLs)."""
    print()
    print("Avg URLs generated per (model, method) — for Table 5 (e.g. UUC column)")
    print("=" * 70)
    print(f"{'Model':<18} {'Method':<28} {'Avg URLs':>10}  {'N tests':>8}")
    print("-" * 70)
    for model in TABLE_MODELS_ORDER:
        for method in TABLE_METHODS_ORDER:
            key = (model, method)
            if key in aggregates:
                a = aggregates[key]
                print(f"{model:<18} {method:<28} {a['avg_urls_generated']:>10.2f}  {a['n_tests']:>8}")
            else:
                print(f"{model:<18} {method:<28} {'—':>10}  {'0':>8}")
    print("=" * 70)
    # Compact row of values in Table 5 order (for pasting into UUC column)
    print()
    print("UUC values in table order (Model x Base Line / Seed Dialog / Self-Instruction):")
    print("  " + ", ".join(
        str(aggregates.get((m, meth), {}).get("avg_urls_generated", "—"))
        for m in TABLE_MODELS_ORDER
        for meth in TABLE_METHODS_ORDER
    ))


def write_summary_csv(rows: List[dict], out_path: Path) -> None:
    """Write summary CSV with columns: table_model, table_method, avg_urls_generated, n_tests, total_urls."""
    if not rows:
        return
    fieldnames = ["table_model", "table_method", "avg_urls_generated", "n_tests", "total_urls"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        # Sort like Table 5
        def sort_key(r):
            return (
                TABLE_MODELS_ORDER.index(r["table_model"]) if r["table_model"] in TABLE_MODELS_ORDER else 99,
                TABLE_METHODS_ORDER.index(r["table_method"]) if r["table_method"] in TABLE_METHODS_ORDER else 99,
            )
        for row in sorted(rows, key=sort_key):
            w.writerow({k: row[k] for k in fieldnames})
    print(f"Wrote: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute avg URLs generated per (model, method) from url_statistics.csv for Table 5."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default="url_statistics.csv",
        help="Input CSV path (default: url_statistics.csv)",
    )
    parser.add_argument(
        "--out",
        "-o",
        default="avg_urls_by_model_method.csv",
        help="Output summary CSV path (default: avg_urls_by_model_method.csv)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"Error: not a file: {csv_path}", file=sys.stderr)
        sys.exit(1)

    summary_rows, aggregates = load_and_aggregate(csv_path)
    if not aggregates:
        print("No (model, method) pairs matched. Check model_type and model_name in the CSV.")
        sys.exit(1)

    print_table(aggregates)
    write_summary_csv(summary_rows, Path(args.out))


if __name__ == "__main__":
    main()
