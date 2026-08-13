#!/usr/bin/env python3
"""
Compute ablation metrics from validation JSON files.

Scans validation output directories, aggregates total_method1_matches and
total_urls_extracted per model/condition, and produces results.json,
results.csv, and a LaTeX table snippet for the paper.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


# Expected condition order matching the paper table
CONDITION_ORDER = [
    "topk_01_tau_070",
    "topk_03_tau_070",
    "topk_05_tau_070",
    "topk_10_tau_070",
    "rouge_050_k_05",
    "rouge_060_k_05",
    "rouge_070_k_05",
    "rouge_080_k_05",
]

MODEL_ORDER = ["microsoft-phi2", "tinyllama"]


def load_manifest(manifest_path: Path) -> List[Dict]:
    """Load the run manifest produced by run_ablation.py."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_manifest_from_validation_dir(val_root: Path) -> List[Dict]:
    """
    If no manifest exists, infer condition/model from folder names.
    Folder names are expected to be: {condition}_{model_key}.
    """
    manifest = []
    for entry in val_root.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        for model_key in MODEL_ORDER:
            if name.endswith(f"_{model_key}"):
                condition = name[: -len(model_key) - 1]
                manifest.append(
                    {
                        "condition": condition,
                        "model_key": model_key,
                        "val_dir": str(entry),
                    }
                )
                break
    return manifest


def aggregate_validation_jsons(val_dir: Path) -> Tuple[int, int]:
    """Sum method1 matches and extracted URLs across all JSON files in val_dir."""
    json_dir = val_dir / "json_results"
    if not json_dir.exists():
        return 0, 0

    total_matches = 0
    total_extracted = 0
    files = list(json_dir.rglob("*.json"))

    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        matches = data.get("matching_results", {}).get("total_method1_matches", 0)
        extracted = data.get("performance_metrics", {}).get("total_urls_extracted", 0)
        total_matches += int(matches)
        total_extracted += int(extracted)

    return total_matches, total_extracted


def compute_metrics(manifest: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Return nested dict: condition -> model_key -> precision (%)."""
    results: Dict[str, Dict[str, float]] = {}

    for entry in manifest:
        condition = entry.get("condition")
        model_key = entry.get("model_key")
        val_dir = Path(entry.get("val_dir"))

        if not condition or not model_key or not val_dir.exists():
            continue

        matches, extracted = aggregate_validation_jsons(val_dir)
        precision = (matches / extracted * 100.0) if extracted > 0 else 0.0

        results.setdefault(condition, {})[model_key] = precision

    return results


def format_latex_table(results: Dict[str, Dict[str, float]]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation-Study Results}",
        r"\label{tab:ablation-results}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"\textbf{Ablation setting} & \textbf{Phi-2 (\%)} & \textbf{TinyLlama (\%)} \\",
        r"\midrule",
    ]

    row_labels = {
        "topk_01_tau_070": r"Top-$k=1$ ($\tau=0.7$)",
        "topk_03_tau_070": r"Top-$k=3$ ($\tau=0.7$)",
        "topk_05_tau_070": r"Top-$k=5$ ($\tau=0.7$)",
        "topk_10_tau_070": r"Top-$k=10$ ($\tau=0.7$)",
        "rouge_050_k_05": r"ROUGE-L $\tau=0.5$ ($k=5$)",
        "rouge_060_k_05": r"ROUGE-L $\tau=0.6$ ($k=5$)",
        "rouge_070_k_05": r"ROUGE-L $\tau=0.7$ ($k=5$)",
        "rouge_080_k_05": r"ROUGE-L $\tau=0.8$ ($k=5$)",
    }

    for condition in CONDITION_ORDER:
        if condition not in results:
            continue
        label = row_labels.get(condition, condition)
        phi = results[condition].get("microsoft-phi2", 0.0)
        tiny = results[condition].get("tinyllama", 0.0)
        lines.append(f"{label} & {phi:.2f} & {tiny:.2f} \\\\")
        if condition == "topk_10_tau_070":
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate ablation validation metrics."
    )
    parser.add_argument(
        "--validation-dir",
        type=str,
        default="validation_output",
        help="Root directory containing per-model validation outputs.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="run_manifest.json",
        help="Path to the ablation run manifest (optional).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results.json",
        help="Output JSON file for results.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="results.csv",
        help="Output CSV file for results.",
    )
    args = parser.parse_args()

    val_root = Path(args.validation_dir)
    manifest_path = Path(args.manifest)

    if manifest_path.exists():
        print(f"📂 Using manifest: {manifest_path.resolve()}")
        manifest = load_manifest(manifest_path)
    else:
        print(f"📂 No manifest found; scanning {val_root.resolve()}")
        manifest = infer_manifest_from_validation_dir(val_root)

    if not manifest:
        print("❌ No validation outputs found.")
        sys.exit(1)

    results = compute_metrics(manifest)

    # Write JSON (preserve condition order)
    ordered_results = {c: results.get(c, {}) for c in CONDITION_ORDER if c in results}
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(ordered_results, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved JSON results to {args.output_json}")

    # Write CSV
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "phi2_precision", "tinyllama_precision"])
        for condition in CONDITION_ORDER:
            if condition not in results:
                continue
            writer.writerow(
                [
                    condition,
                    f"{results[condition].get('microsoft-phi2', 0.0):.2f}",
                    f"{results[condition].get('tinyllama', 0.0):.2f}",
                ]
            )
    print(f"💾 Saved CSV results to {args.output_csv}")

    # Print LaTeX snippet
    print("\n📋 LaTeX table snippet:\n")
    print(format_latex_table(results))


if __name__ == "__main__":
    main()
