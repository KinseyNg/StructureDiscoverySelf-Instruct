#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge UUC values (from Table 5) with avg_urls_generated from avg_urls_by_model_method.csv,
compute UUC/avg_url for each model/method, and write a new CSV.

UUC values are from the paper table (Performance Comparison of Fine-Tuned Models).
"""

import csv
from pathlib import Path

# UUC from Table 5 (image): (table_model, table_method) -> UUC value
TABLE_UUC = {
    ("GPT-2", "Base Line Model"): 51.78,
    ("GPT-2", "Seed Dialog trained"): 19.09,
    ("GPT-2", "Self-Instruction trained"): 33.49,
    ("DistilGPT", "Base Line Model"): 49.05,
    ("DistilGPT", "Seed Dialog trained"): 4.08,
    ("DistilGPT", "Self-Instruction trained"): 62.31,
    ("Qwen3-4B", "Base Line Model"): 10.59,
    ("Qwen3-4B", "Seed Dialog trained"): 399.23,
    ("Qwen3-4B", "Self-Instruction trained"): 130.72,
    ("Qwen3-0.6B", "Base Line Model"): 17.87,
    ("Qwen3-0.6B", "Seed Dialog trained"): 480.96,
    ("Qwen3-0.6B", "Self-Instruction trained"): 156.92,
    ("TinyLlama", "Base Line Model"): 15.59,
    ("TinyLlama", "Seed Dialog trained"): 346.22,
    ("TinyLlama", "Self-Instruction trained"): 372.16,
    ("Microsoft Phi-2", "Base Line Model"): 36.21,
    ("Microsoft Phi-2", "Seed Dialog trained"): 269.72,
    ("Microsoft Phi-2", "Self-Instruction trained"): 270.28,
}

MODEL_ORDER = ["GPT-2", "DistilGPT", "Qwen3-4B", "Qwen3-0.6B", "TinyLlama", "Microsoft Phi-2"]
METHOD_ORDER = ["Base Line Model", "Seed Dialog trained", "Self-Instruction trained"]


def main():
    csv_path = Path("avg_urls_by_model_method.csv")
    out_path = Path("uuc_over_avg_url.csv")
    if not csv_path.is_file():
        print(f"Error: {csv_path} not found")
        return 1

    # Load avg URL CSV by (model, method)
    avg_rows = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["table_model"], row["table_method"])
            avg_rows[key] = row

    # Build one row per (model, method) where both UUC and avg_url exist; skip if avg_url lacking
    rows = []
    for model in MODEL_ORDER:
        for method in METHOD_ORDER:
            uuc = TABLE_UUC.get((model, method))
            if uuc is None:
                continue
            key = (model, method)
            info = avg_rows.get(key, {})
            try:
                avg_url = float(info.get("avg_urls_generated", 0) or 0)
            except (TypeError, ValueError):
                avg_url = 0
            if avg_url <= 0:
                continue  # skip when avg URL is lacking
            ratio = round(uuc / avg_url, 6)
            rows.append({
                "table_model": model,
                "table_method": method,
                "UUC": uuc,
                "avg_urls_generated": info.get("avg_urls_generated", ""),
                "n_tests": info.get("n_tests", ""),
                "UUC_over_avg_url": ratio,
            })

    fieldnames = ["table_model", "table_method", "UUC", "avg_urls_generated", "n_tests", "UUC_over_avg_url"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote: {out_path}")
    print("\nUUC / avg_urls_generated:")
    for r in rows:
        print(f"  {r['table_model']:16} {r['table_method']:28} UUC={r['UUC']:7}  avg_url={r['avg_urls_generated']:8}  UUC/avg_url={r['UUC_over_avg_url']}")
    return 0


if __name__ == "__main__":
    exit(main())
