#!/usr/bin/env python3
"""
Master orchestrator for the ablation study.

Stages:
  1. generate  -- build all 8 Self-Instruct datasets
  2. train     -- fine-tune Phi-2 and TinyLlama on each dataset (16 runs)
  3. validate  -- run Spring validation for each trained model
  4. metrics   -- aggregate exact-match precision
  5. paper     -- update the LaTeX table, compile PDF, regenerate zip

Supports --dry-run, --quick-test, and --resume.
"""

import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Load API credentials from the local .env file so generator.py can find them.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass


ABLATON_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ABLATON_DIR.parent

DEFAULT_SEED_DIR = str(
    PROJECT_ROOT
    / "ConvertSeedDialogsToInstustorEmbedding"
    / "BreadthFirst_without_Description"
)
DEFAULT_DATASET_DIR = str(ABLATON_DIR / "datasets")
DEFAULT_OUTPUT_DIR = str(ABLATON_DIR / "output")
DEFAULT_VAL_DIR = str(ABLATON_DIR / "validation_output")

PAPER_TEX = str(
    PROJECT_ROOT
    / "MajorRevisionReply_Output"
    / "PaperRaw"
    / "ACM Journal Paper 1"
    / "ACM Journal Paper 1"
    / "Draftv12.2_mock.tex"
)

CONDITIONS = [
    {"name": "topk_01_tau_070", "top_k": 1, "tau": 0.7},
    {"name": "topk_03_tau_070", "top_k": 3, "tau": 0.7},
    {"name": "topk_05_tau_070", "top_k": 5, "tau": 0.7},
    {"name": "topk_10_tau_070", "top_k": 10, "tau": 0.7},
    {"name": "rouge_050_k_05", "top_k": 5, "tau": 0.5},
    {"name": "rouge_060_k_05", "top_k": 5, "tau": 0.6},
    {"name": "rouge_070_k_05", "top_k": 5, "tau": 0.7},
    {"name": "rouge_080_k_05", "top_k": 5, "tau": 0.8},
]

MODELS = [
    {"key": "microsoft-phi2", "gpu": 0},
    {"key": "tinyllama", "gpu": 0},
]

STATUS_FILE = "status.json"
MANIFEST_FILE = "run_manifest.json"
LOG_FILE = "run_ablation.log"


# ---------------------------------------------------------------------------
# Logging / status helpers
# ---------------------------------------------------------------------------
def setup_logging(log_path: Path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_status() -> Dict:
    path = Path(STATUS_FILE)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "completed_stages": [],
        "conditions": {},  # condition -> {train: ..., validate: ...}
        "models": {},
    }


def save_status(status: Dict):
    Path(STATUS_FILE).write_text(json.dumps(status, indent=2, ensure_ascii=False))


def stage_done(status: Dict, stage: str) -> bool:
    return stage in status.get("completed_stages", [])


def mark_stage_done(status: Dict, stage: str):
    if stage not in status["completed_stages"]:
        status["completed_stages"].append(stage)
    save_status(status)


def load_manifest() -> List[Dict]:
    path = Path(MANIFEST_FILE)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def append_manifest(entry: Dict):
    manifest = load_manifest()
    manifest.append(entry)
    Path(MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------
def run_command(cmd: List[str], dry_run: bool, check: bool = True):
    logging.info("$ %s", " ".join(cmd))
    if dry_run:
        return
    result = subprocess.run(
        cmd,
        cwd=ABLATON_DIR,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.stdout:
        # Log last part of output for debugging
        for line in result.stdout.splitlines()[-200:]:
            logging.info("  %s", line)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: {' '.join(cmd)}"
        )


def find_trained_model_dir(model_key: str, timestamp: str) -> Optional[str]:
    """Look for the output directory created by train.py."""
    output_root = Path(DEFAULT_OUTPUT_DIR)
    candidate = output_root / f"{model_key}_fixed_{timestamp}"
    if candidate.exists():
        return str(candidate)
    # Fallback: newest matching directory
    matches = sorted(
        output_root.glob(f"{model_key}_fixed_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return str(matches[0])
    return None


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def stage_generate(
    conditions: List[Dict],
    seed_dir: str,
    dataset_dir: str,
    num_samples: Optional[int],
    dry_run: bool,
):
    logging.info("=" * 70)
    logging.info("STAGE: generate")
    logging.info("=" * 70)

    for cond in conditions:
        out_dir = Path(dataset_dir) / cond["name"]
        cmd = [
            sys.executable,
            "generator.py",
            "--seed-dir",
            seed_dir,
            "--output-dir",
            str(out_dir),
            "--top-k",
            str(cond["top_k"]),
            "--rouge-l-threshold",
            str(cond["tau"]),
        ]
        if num_samples is not None:
            cmd += ["--num-samples", str(num_samples)]

        logging.info("Generating dataset for %s (top_k=%s, tau=%s)",
                     cond["name"], cond["top_k"], cond["tau"])
        run_command(cmd, dry_run=dry_run)

    mark_stage_done(load_status(), "generate")


def stage_train(
    conditions: List[Dict],
    dataset_dir: str,
    output_dir: str,
    dry_run: bool,
):
    logging.info("=" * 70)
    logging.info("STAGE: train")
    logging.info("=" * 70)

    status = load_status()
    status.setdefault("conditions", {})

    for cond in conditions:
        data_dir = Path(dataset_dir) / cond["name"]
        for model in MODELS:
            model_key = model["key"]
            cond_state = status["conditions"].setdefault(cond["name"], {})
            train_state = cond_state.setdefault("train", {})

            if train_state.get(model_key, {}).get("done"):
                logging.info(
                    "Skipping training %s / %s (already completed)",
                    cond["name"], model_key,
                )
                continue

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            train_out_dir = Path(output_dir) / f"{model_key}_fixed_{timestamp}"

            cmd = [
                sys.executable,
                "train.py",
                "--model",
                model_key,
                "--data-dir",
                str(data_dir),
                "--output-dir",
                str(train_out_dir),
                "--gpu-id",
                str(model["gpu"]),
            ]

            logging.info(
                "Training %s on %s -> %s", model_key, cond["name"], train_out_dir
            )
            run_command(cmd, dry_run=dry_run)

            if not dry_run:
                train_state[model_key] = {
                    "done": True,
                    "output_dir": str(train_out_dir),
                    "timestamp": timestamp,
                }
                save_status(status)
                append_manifest(
                    {
                        "condition": cond["name"],
                        "model_key": model_key,
                        "train_dir": str(train_out_dir),
                    }
                )

    mark_stage_done(load_status(), "train")


def stage_validate(
    conditions: List[Dict],
    val_dir: str,
    dry_run: bool,
    num_runs: int,
    max_websites: int,
    max_generations_per_website: int,
):
    logging.info("=" * 70)
    logging.info("STAGE: validate")
    logging.info("=" * 70)

    status = load_status()
    manifest = load_manifest()

    for entry in manifest:
        condition = entry.get("condition")
        model_key = entry.get("model_key")
        train_dir = entry.get("train_dir")

        if not train_dir or not Path(train_dir).exists():
            logging.warning(
                "Skipping validation for %s / %s (missing train dir)",
                condition, model_key,
            )
            continue

        cond_state = status["conditions"].setdefault(condition, {})
        val_state = cond_state.setdefault("validate", {})
        if val_state.get(model_key, {}).get("done"):
            logging.info(
                "Skipping validation %s / %s (already completed)", condition, model_key
            )
            continue

        val_out = Path(val_dir) / f"{condition}_{model_key}"
        cmd = [
            sys.executable,
            "validate.py",
            "--model-dir",
            train_dir,
            "--output-dir",
            str(val_out),
            "--num-runs",
            str(num_runs),
            "--gpu-id",
            str(next(m["gpu"] for m in MODELS if m["key"] == model_key)),
        ]
        if max_websites > 0:
            cmd += ["--max-websites", str(max_websites)]
        if max_generations_per_website > 0:
            cmd += [
                "--max-generations-per-website",
                str(max_generations_per_website),
            ]

        logging.info(
            "Validating %s / %s -> %s", model_key, condition, val_out
        )
        run_command(cmd, dry_run=dry_run)

        if not dry_run:
            val_state[model_key] = {"done": True, "val_dir": str(val_out)}
            entry["val_dir"] = str(val_out)
            save_status(status)
            Path(MANIFEST_FILE).write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False)
            )

    mark_stage_done(load_status(), "validate")


def stage_metrics(dry_run: bool):
    logging.info("=" * 70)
    logging.info("STAGE: metrics")
    logging.info("=" * 70)

    cmd = [
        sys.executable,
        "metrics.py",
        "--validation-dir",
        DEFAULT_VAL_DIR,
        "--manifest",
        MANIFEST_FILE,
        "--output-json",
        "results.json",
        "--output-csv",
        "results.csv",
    ]
    run_command(cmd, dry_run=dry_run)
    mark_stage_done(load_status(), "metrics")


def stage_paper(dry_run: bool, skip_compile: bool):
    logging.info("=" * 70)
    logging.info("STAGE: paper")
    logging.info("=" * 70)

    cmd = [
        sys.executable,
        "update_paper.py",
        "--results-json",
        "results.json",
        "--tex",
        PAPER_TEX,
    ]
    if skip_compile:
        cmd.append("--skip-compile")
    if dry_run:
        cmd.append("--dry-run")

    run_command(cmd, dry_run=dry_run)
    mark_stage_done(load_status(), "paper")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run the full ablation pipeline or a single stage."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "generate", "train", "validate", "metrics", "paper"],
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--seed-dir",
        type=str,
        default=DEFAULT_SEED_DIR,
        help="Root directory with seed dialogs.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DEFAULT_DATASET_DIR,
        help="Directory where generated datasets are written.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where trained models are written.",
    )
    parser.add_argument(
        "--validation-dir",
        type=str,
        default=DEFAULT_VAL_DIR,
        help="Directory where validation outputs are written.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Limit dataset generation to N seed dialogs (testing only).",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of validation runs per website.",
    )
    parser.add_argument(
        "--max-websites",
        type=int,
        default=0,
        help="Limit validation to N websites (0 = all).",
    )
    parser.add_argument(
        "--max-generations-per-website",
        type=int,
        default=0,
        help="Cap dynamic generations per website (0 = no cap).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the saved status file, skipping completed steps.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pipeline plan without executing expensive steps.",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run only top-k=1/tau=0.7 on a small sample.",
    )
    parser.add_argument(
        "--skip-pdf-compile",
        action="store_true",
        help="Update the .tex file but skip pdflatex in the paper stage.",
    )
    args = parser.parse_args()

    setup_logging(ABLATON_DIR / LOG_FILE)

    conditions = CONDITIONS
    num_samples = args.num_samples
    max_websites = args.max_websites

    if args.quick_test:
        logging.info("🔹 Quick-test mode: only top-k=1, tau=0.7")
        conditions = [c for c in CONDITIONS if c["name"] == "topk_01_tau_070"]
        if num_samples is None:
            num_samples = 10
        if max_websites == 0:
            max_websites = 2

    status = load_status()
    if not args.resume:
        # Start fresh: clear status/manifest unless dry-run.
        # Only wipe the manifest when (re)starting the full pipeline or the
        # generate stage, so that running a later stage in isolation does not
        # erase the manifest produced by earlier stages.
        if not args.dry_run:
            status = {
                "completed_stages": [],
                "conditions": {},
                "models": {},
            }
            save_status(status)
            if args.stage in ("all", "generate") and Path(MANIFEST_FILE).exists():
                Path(MANIFEST_FILE).unlink()

    logging.info("Starting ablation pipeline")
    logging.info("Stage: %s", args.stage)
    logging.info("Conditions: %s", [c["name"] for c in conditions])
    logging.info("Dry run: %s", args.dry_run)

    stages = {
        "generate": lambda: stage_generate(
            conditions, args.seed_dir, args.dataset_dir, num_samples, args.dry_run
        ),
        "train": lambda: stage_train(
            conditions, args.dataset_dir, args.output_dir, args.dry_run
        ),
        "validate": lambda: stage_validate(
            conditions,
            args.validation_dir,
            args.dry_run,
            args.num_runs,
            max_websites,
            args.max_generations_per_website,
        ),
        "metrics": lambda: stage_metrics(args.dry_run),
        "paper": lambda: stage_paper(args.dry_run, args.skip_pdf_compile),
    }

    if args.stage == "all":
        for name in ["generate", "train", "validate", "metrics", "paper"]:
            if args.resume and stage_done(status, name):
                logging.info("Skipping completed stage: %s", name)
                continue
            stages[name]()
    else:
        if args.resume and stage_done(status, args.stage):
            logging.info("Stage '%s' already completed; use fresh run if needed.", args.stage)
            return
        stages[args.stage]()

    logging.info("🏁 Ablation pipeline finished.")


if __name__ == "__main__":
    main()
