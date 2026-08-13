#!/usr/bin/env python3
"""
Compute live HTTP 200 rates from existing validation outputs and update the paper table.

This script loads the Spring route files into the Flask emulator, then replays the
generated URLs produced by the original validation/fuzzing scripts against that
emulator.  It reports both the offline exact-match precision (from the JSON files)
and the live HTTP 200 rate for the same repositories.

Usage example:
    python3 compute_live_http_rates.py \
        --spring-data-dir /raid/MPhilPaperFineTuningPart/SpringVaildationSet/spring \
        --paper /raid/MPhilPaperFineTuningPart/MajorRevisionReply_Output/PaperRaw/ACM\ Journal\ Paper\ 1/ACM\ Journal\ Paper\ 1/Draftv12.3.tex \
        --output-dir /raid/MPhilPaperFineTuningPart/live_http_testing/results
"""

import argparse
import json
import logging
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure the emulator module is importable
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from spring_boot_emulator import SpringBootEmulator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def normalize_path(path: str) -> str:
    """Return a clean URL path that starts with '/'."""
    if not path:
        return "/"
    path = path.strip()
    if not path.startswith("/"):
        path = "/" + path
    # collapse repeated slashes, but keep leading '/'
    path = re.sub(r"/+", "/", path)
    return path


def discover_fuzz_runs(fuzz_results_dir: Path) -> List[Path]:
    """Find per-repo fuzz run JSON files (e.g. <repo>_run1.json)."""
    return sorted(fuzz_results_dir.glob("*_run*.json"))


def discover_slm_jsons(slm_results_dir: Path) -> List[Path]:
    """Find validation JSON files under a json_results directory."""
    json_dir = slm_results_dir / "json_results"
    if not json_dir.exists():
        json_dir = slm_results_dir
    return sorted(json_dir.glob("*.json"))


def extract_repo_from_slm_file(json_path: Path) -> str:
    """Extract repository name from an SLM validation JSON file name or metadata."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    repo = data.get("metadata", {}).get("website")
    if repo:
        return repo
    # Fallback: strip model prefix and .json suffix from the file name.
    stem = json_path.stem
    # Heuristic: the repo name is everything after the second underscore-delimited
    # timestamp/model token.  We do not have a perfect parser, so try a few splits.
    parts = stem.split("_")
    # If the first token contains a model name with dashes, and the second token
    # is a numeric timestamp, the repo starts at token 2.
    if len(parts) > 2 and parts[1].isdigit():
        return "_".join(parts[2:])
    return stem


def extract_repo_from_fuzz_file(json_path: Path) -> str:
    """Extract repository name from a fuzz run JSON file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    repo = data.get("metadata", {}).get("validation_data_source", {}).get("repository")
    if repo:
        return repo
    # Fallback: strip _runN.json suffix
    stem = json_path.stem
    m = re.match(r"(.+?)_run\d+$", stem)
    return m.group(1) if m else stem


def replay_urls(client, repo: str, urls: List[str]) -> Tuple[int, int]:
    """
    Replay a list of URL paths against the emulator's repo-scoped catch-all.
    Returns (matched_count, total_requests).
    """
    total = 0
    matched = 0
    for raw_url in urls:
        path = normalize_path(raw_url)
        # Use the repo-scoped route so the emulator only matches within the target repository.
        response = client.get(f"/repo/{repo}{path}")
        total += 1
        if response.status_code == 200:
            matched += 1
    return matched, total


def evaluate_fuzz(fuzz_results_dir: Path, client) -> Dict:
    """Evaluate fuzz baseline live HTTP rate from saved fuzz run files."""
    files = discover_fuzz_runs(fuzz_results_dir)
    repo_results: List[Dict] = []
    total_generated = 0
    total_matched_live = 0
    total_matched_offline = 0

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Skipping %s: %s", f, exc)
            continue

        repo = extract_repo_from_fuzz_file(f)
        urls = data.get("generated_urls", [])
        if not urls:
            continue

        source_urls = data.get("source_urls", [])
        source_set = set(source_urls)
        # Offline exact-match is recomputed over the same URLs we will replay,
        # so the live and offline columns are directly comparable.
        offline_matches = sum(1 for u in urls if u in source_set)
        offline_generated = len(urls)

        live_matched, live_total = replay_urls(client, repo, urls)

        repo_results.append({
            "repository": repo,
            "generated": live_total,
            "offline_matches": offline_matches,
            "offline_rate": (offline_matches / offline_generated * 100.0) if offline_generated else 0.0,
            "live_matches": live_matched,
            "live_rate": (live_matched / live_total * 100.0) if live_total else 0.0,
        })

        total_generated += live_total
        total_matched_live += live_matched
        total_matched_offline += offline_matches

    live_rate = (total_matched_live / total_generated * 100.0) if total_generated else 0.0
    offline_rate = (total_matched_offline / total_generated * 100.0) if total_generated else 0.0
    per_repo_live_rates = [r["live_rate"] for r in repo_results]
    per_repo_offline_rates = [r["offline_rate"] for r in repo_results]

    return {
        "label": "Standard fuzzing static wordlist",
        "repos": len(repo_results),
        "total_generated": total_generated,
        "total_matched_live": total_matched_live,
        "total_matched_offline": total_matched_offline,
        "live_rate": live_rate,
        "offline_rate": offline_rate,
        "per_repo_live_rate": statistics.mean(per_repo_live_rates) if per_repo_live_rates else 0.0,
        "per_repo_offline_rate": statistics.mean(per_repo_offline_rates) if per_repo_offline_rates else 0.0,
        "repo_results": repo_results,
    }


def evaluate_slm(input_path: Path, client, label: str, file_list: List[Path] = None) -> Dict:
    """Evaluate an SLM validation output directory (or explicit file list) live HTTP rate."""
    if file_list is not None:
        files = file_list
    else:
        files = discover_slm_jsons(input_path)
    repo_results: List[Dict] = []
    total_generated = 0
    total_matched_live = 0
    total_matched_offline = 0

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Skipping %s: %s", f, exc)
            continue

        repo = extract_repo_from_slm_file(f)
        urls = data.get("generated_data", {}).get("extracted_urls", [])
        if not urls:
            continue

        mr = data.get("matching_results", {})
        offline_matches = mr.get("total_method1_matches", 0)
        offline_generated = data.get("performance_metrics", {}).get("total_urls_extracted", len(urls))

        live_matched, live_total = replay_urls(client, repo, urls)

        repo_results.append({
            "repository": repo,
            "generated": live_total,
            "offline_matches": offline_matches,
            "offline_rate": (offline_matches / offline_generated * 100.0) if offline_generated else 0.0,
            "live_matches": live_matched,
            "live_rate": (live_matched / live_total * 100.0) if live_total else 0.0,
        })

        total_generated += live_total
        total_matched_live += live_matched
        total_matched_offline += offline_matches

    live_rate = (total_matched_live / total_generated * 100.0) if total_generated else 0.0
    offline_rate = (total_matched_offline / total_generated * 100.0) if total_generated else 0.0
    per_repo_live_rates = [r["live_rate"] for r in repo_results]
    per_repo_offline_rates = [r["offline_rate"] for r in repo_results]

    return {
        "label": label,
        "repos": len(repo_results),
        "total_generated": total_generated,
        "total_matched_live": total_matched_live,
        "total_matched_offline": total_matched_offline,
        "live_rate": live_rate,
        "offline_rate": offline_rate,
        "per_repo_live_rate": statistics.mean(per_repo_live_rates) if per_repo_live_rates else 0.0,
        "per_repo_offline_rate": statistics.mean(per_repo_offline_rates) if per_repo_offline_rates else 0.0,
        "repo_results": repo_results,
    }


def build_latex_snippet(rows: List[Dict]) -> str:
    """Build a LaTeX table snippet for the computed rows."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{[R2C7][R3C2] Live HTTP Emulation Results}",
        r"\label{tab:live-http-results}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Live 200 rate (\%)} & \textbf{Offline exact-match (\%)} \\",
        r"\midrule",
    ]
    for row in rows:
        label = row["label"]
        live = row["per_repo_live_rate"]
        offline = row["per_repo_offline_rate"]
        lines.append(f"{label} & {live:.2f} & {offline:.2f} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\\[0.25em]",
        r"\footnotesize\textit{Note:} Live rates were obtained by replaying the generated candidates from the original validation scripts against the local Spring Boot emulator (repo-scoped HTTP matching). Offline exact-match is the precision recorded in the same validation JSONs (method~1 for SLMs, exact string match for fuzzing).",
        r"\end{table}",
    ])
    return "\n".join(lines)


def update_paper_table(paper_path: Path, rows: List[Dict]) -> None:
    """Replace the live HTTP results table block in Draftv12.3.tex with the computed values."""
    text = paper_path.read_text(encoding="utf-8")

    # Build the new table block in red (matching the surrounding subsection colour).
    new_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textcolor{red}{[R2C7][R3C2] Live HTTP Emulation Results}}",
        r"\label{tab:live-http-results}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Live 200 rate (\%)} & \textbf{Offline exact-match (\%)} \\",
        r"\midrule",
    ]
    for row in rows:
        label = row["label"]
        live = row["per_repo_live_rate"]
        offline = row["per_repo_offline_rate"]
        new_lines.append(f"{label} & {live:.2f} & {offline:.2f} \\\\")
    new_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\\[0.25em]",
        r"\footnotesize\textit{Note:} Live rates were obtained by replaying the generated candidates from the original validation scripts against the local Spring Boot emulator (repo-scoped HTTP matching). Offline exact-match is the precision recorded in the same validation JSONs (method~1 for SLMs, exact string match for fuzzing).",
        r"\end{table}",
    ])
    new_block = "\n".join(new_lines)

    # Regex to replace the entire live-results table block.  The paper currently
    # uses a \begin{table} environment with a single-column table; we replace it
    # with a two-column (live + offline) table.
    pattern = re.compile(
        r"\\begin\{table\}\[t\]\s*"
        r"\\centering\s*"
        r"\\caption\{\\textcolor\{red\}\{[^}]*?Live HTTP Emulation Results[^}]*?\}\}\s*"
        r"\\label\{tab:live-http-results\}\s*"
        r".*?"
        r"\\end\{table\}",
        re.DOTALL,
    )
    if not pattern.search(text):
        logger.warning("Could not locate live HTTP results table block in %s; writing snippet to file instead.", paper_path)
        return
    text = pattern.sub(lambda _m: new_block, text)
    paper_path.write_text(text, encoding="utf-8")
    logger.info("Updated live HTTP results table in %s", paper_path)


def main():
    parser = argparse.ArgumentParser(description="Compute live HTTP emulation rates from validation outputs")
    parser.add_argument("--spring-data-dir", type=str, required=True, help="SpringVaildationSet/spring directory")
    parser.add_argument("--fuzz-results-dir", type=str, default=None,
                        help="Directory containing fuzz run JSON files (defaults to newest timestamp under live_http_testing/fuzz_results)")
    parser.add_argument("--phi2-seeddialog-dir", type=str,
                        default="/raid/MPhilPaperFineTuningPart/seeddialog_validatio",
                        help="Root of Seed Dialog Phi-2 validation outputs")
    parser.add_argument("--tinyllama-selfinstruct-dir", type=str,
                        default="/raid/MPhilPaperFineTuningPart/ablation/validation_output_full_v2/topk_05_tau_070_full_tinyllama",
                        help="Directory of TinyLlama Self-Instruct validation JSONs")
    parser.add_argument("--paper", type=str, default=None, help="Path to Draftv12.3.tex")
    parser.add_argument("--output-dir", type=str, default=str(SCRIPT_DIR / "results"), help="Where to save JSON/latex outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Spring routes from %s", args.spring_data_dir)
    emulator = SpringBootEmulator(args.spring_data_dir)
    # Silence the emulator's per-request match logging to avoid huge logs and slowdowns.
    emulator.flask_app.logger.setLevel(logging.WARNING)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logging.getLogger().setLevel(logging.INFO)
    client = emulator.flask_app.test_client()
    logger.info("Emulator ready: %d repositories", len(emulator.routes))

    rows: List[Dict] = []

    # 1. Seed Dialog Phi-2 (from seeddialog_validatio JSONs)
    phi2_files = []
    phi2_root = Path(args.phi2_seeddialog_dir)
    for root, _dirs, files in os.walk(phi2_root):
        for f in files:
            if f.endswith(".json") and "seeddialog_microsoft-phi2_fixed" in f and "accuracy_calc" not in root:
                phi2_files.append(Path(root) / f)
    phi2_files = [p for p in phi2_files if "seeddialog_microsoft-phi2_fixed" in p.name]
    if phi2_files:
        logger.info("Evaluating %d Seed Dialog Phi-2 validation files", len(phi2_files))
        # Evaluate these files as a synthetic SLM run.
        row = evaluate_slm(phi2_root, client, "Microsoft Phi-2 (Seed Dialog)", file_list=phi2_files)
        rows.append(row)
    else:
        logger.warning("No Seed Dialog Phi-2 validation files found under %s", phi2_root)

    # 2. Self-Instruct TinyLlama (full ablation validation output)
    tiny_dir = Path(args.tinyllama_selfinstruct_dir)
    if tiny_dir.exists():
        logger.info("Evaluating TinyLlama Self-Instruct validation output: %s", tiny_dir)
        rows.append(evaluate_slm(tiny_dir, client, "TinyLlama (Self-Instruct)"))
    else:
        logger.warning("TinyLlama Self-Instruct directory not found: %s", tiny_dir)

    # 3. Fuzz baseline
    fuzz_dir: Path
    if args.fuzz_results_dir:
        fuzz_dir = Path(args.fuzz_results_dir)
    else:
        fuzz_root = SCRIPT_DIR / "fuzz_results"
        candidates = sorted(
            [d for d in fuzz_root.iterdir() if d.is_dir() and re.match(r"\d{8}_\d{6}$", d.name)],
            key=lambda d: d.name,
        )
        if not candidates:
            logger.warning("No fuzz result directories found under %s", fuzz_root)
            fuzz_dir = fuzz_root / "20260809_182232"
        else:
            fuzz_dir = candidates[-1]
    if fuzz_dir.exists():
        logger.info("Evaluating fuzz baseline from %s", fuzz_dir)
        rows.append(evaluate_fuzz(fuzz_dir, client))
    else:
        logger.warning("Fuzz results directory not found: %s", fuzz_dir)

    # Summary JSON
    summary = {
        "rows": rows,
        "latex_table": build_latex_snippet(rows),
    }
    summary_file = output_dir / "live_http_rates_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Summary saved to %s", summary_file)

    latex_file = output_dir / "table_9_live.tex"
    latex_file.write_text(summary["latex_table"], encoding="utf-8")
    logger.info("LaTeX snippet saved to %s", latex_file)

    # Print a concise table
    print("\n" + "=" * 80)
    print("Live HTTP Emulation Results")
    print("=" * 80)
    for row in rows:
        print(f"{row['label']:<45}  repos={row['repos']:<4}  "
              f"live={row['per_repo_live_rate']:.2f}%  offline={row['per_repo_offline_rate']:.2f}%  "
              f"avg_req/repo={row['total_generated'] / row['repos']:.0f}")
    print("=" * 80)

    # Update the paper if requested
    if args.paper:
        update_paper_table(Path(args.paper), rows)


if __name__ == "__main__":
    main()
