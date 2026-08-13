#!/usr/bin/env python3
"""
Update the paper with ablation results, recompile the PDF, and regenerate
the source bundle zip.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


# Same order as in the paper table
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


def load_results(results_json: str) -> Dict[str, Dict[str, float]]:
    with open(results_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def update_table(tex_path: Path, results: Dict[str, Dict[str, float]]) -> str:
    """Replace xx.xx placeholders in tab:ablation-results with result values."""
    text = tex_path.read_text(encoding="utf-8")

    # Match either placeholder xx.xx or an already-filled numeric value so the
    # script can be re-run safely.
    cell = r"(?:xx\.xx|\d+\.\d+)"
    row_patterns = [
        (rf"(Top-\$k=1\$ \(\$\\tau=0\.7\$\)) & {cell} & {cell} \\\\", "topk_01_tau_070"),
        (rf"(Top-\$k=3\$ \(\$\\tau=0\.7\$\)) & {cell} & {cell} \\\\", "topk_03_tau_070"),
        (rf"(Top-\$k=5\$ \(\$\\tau=0\.7\$\)) & {cell} & {cell} \\\\", "topk_05_tau_070"),
        (rf"(Top-\$k=10\$ \(\$\\tau=0\.7\$\)) & {cell} & {cell} \\\\", "topk_10_tau_070"),
        (rf"(ROUGE-L \$\\tau=0\.5\$ \(\$k=5\$\)) & {cell} & {cell} \\\\", "rouge_050_k_05"),
        (rf"(ROUGE-L \$\\tau=0\.6\$ \(\$k=5\$\)) & {cell} & {cell} \\\\", "rouge_060_k_05"),
        (rf"(ROUGE-L \$\\tau=0\.7\$ \(\$k=5\$\)) & {cell} & {cell} \\\\", "rouge_070_k_05"),
        (rf"(ROUGE-L \$\\tau=0\.8\$ \(\$k=5\$\)) & {cell} & {cell} \\\\", "rouge_080_k_05"),
    ]

    for pattern, condition in row_patterns:
        if condition not in results:
            continue
        phi = results[condition].get("microsoft-phi2", 0.0)
        tiny = results[condition].get("tinyllama", 0.0)

        def replacer(match):
            prefix = match.group(1)
            return f"{prefix} & {phi:.2f} & {tiny:.2f} \\\\"

        text, count = re.subn(pattern, replacer, text, count=1)
        if count == 0:
            print(f"  ⚠️  Could not find row for {condition}; leaving placeholder.")

    # Safety: if any xx.xx remain in the ablation table, warn.
    ablation_start = text.find(r"\label{tab:ablation-results}")
    if ablation_start != -1:
        table_end = text.find(r"\bottomrule", ablation_start)
        segment = text[ablation_start:table_end]
        if "xx.xx" in segment:
            print("  ⚠️  Some xx.xx placeholders remain in the ablation table.")

    return text


def compile_pdf(tex_path: Path):
    """Run pdflatex twice in the paper directory."""
    if shutil.which("pdflatex") is None:
        print("⚠️  pdflatex not found in PATH; skipping PDF compilation.")
        return

    paper_dir = tex_path.parent
    tex_name = tex_path.name
    print(f"🔄 Compiling {tex_name} in {paper_dir} ...")

    for i in range(1, 3):
        print(f"   pdflatex pass {i}/2")
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex_name],
            cwd=paper_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout[-2000:])
            raise RuntimeError(f"pdflatex pass {i} failed with code {result.returncode}")

    print("✅ PDF compiled")


def build_bundle(tex_path: Path, bundle_name: str = None):
    """Create a zip with .tex, .pdf, .bbl, references.bib, and figures/."""
    paper_dir = tex_path.parent
    stem = tex_path.stem
    if bundle_name is None:
        bundle_name = f"{stem}_bundle.zip"
    bundle_path = paper_dir / bundle_name

    files_to_include = [
        tex_path,
        paper_dir / f"{stem}.pdf",
        paper_dir / f"{stem}.bbl",
        paper_dir / "references.bib",
    ]

    figures_dir = paper_dir / "figures"

    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_include:
            if file_path.exists():
                zf.write(file_path, arcname=file_path.name)
            else:
                print(f"  ⚠️  Bundle missing optional file: {file_path}")

        if figures_dir.exists():
            for fig_path in figures_dir.rglob("*"):
                if fig_path.is_file():
                    arcname = fig_path.relative_to(paper_dir)
                    zf.write(fig_path, arcname=str(arcname))
        else:
            print(f"  ⚠️  No figures directory found at {figures_dir}")

    print(f"💾 Source bundle saved to {bundle_path}")
    return bundle_path


def main():
    parser = argparse.ArgumentParser(
        description="Update the paper ablation table and rebuild the PDF/zip bundle."
    )
    parser.add_argument(
        "--results-json",
        type=str,
        required=True,
        help="Path to results.json produced by metrics.py.",
    )
    parser.add_argument(
        "--tex",
        type=str,
        default="/raid/MPhilPaperFineTuningPart/MajorRevisionReply_Output/PaperRaw/ACM Journal Paper 1/ACM Journal Paper 1/Draftv12.2_mock.tex",
        help="Path to the LaTeX source file.",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Update the .tex file without compiling the PDF.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the replacements that would be made but do not modify files.",
    )
    args = parser.parse_args()

    tex_path = Path(args.tex)
    if not tex_path.exists():
        print(f"❌ TeX file not found: {tex_path}")
        sys.exit(1)

    results = load_results(args.results_json)

    print("📝 Updating ablation table placeholders...")
    updated_text = update_table(tex_path, results)

    if args.dry_run:
        print("🏃 DRY RUN: would write the following replacements:")
        for condition in CONDITION_ORDER:
            if condition in results:
                phi = results[condition].get("microsoft-phi2", 0.0)
                tiny = results[condition].get("tinyllama", 0.0)
                print(f"   {condition}: Phi-2={phi:.2f}%, TinyLlama={tiny:.2f}%")
        return

    tex_path.write_text(updated_text, encoding="utf-8")
    print(f"✅ Updated {tex_path}")

    if not args.skip_compile:
        compile_pdf(tex_path)
        build_bundle(tex_path)
    else:
        print("⏭️  PDF compilation skipped.")


if __name__ == "__main__":
    main()
