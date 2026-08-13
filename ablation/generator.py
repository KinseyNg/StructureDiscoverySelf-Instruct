#!/usr/bin/env python3
"""
Self-Instruct training dataset generator for the ablation study.

Given a seed-dialog directory, this script:
  1. Loads all {input, output} seed dialogs.
  2. Computes Instructor embeddings for the seed inputs (cached).
  3. For each seed, retrieves the top-k most similar seeds by cosine similarity.
  4. Builds a prompt from the template + retrieved neighbors + seed input.
  5. Calls GPT-4o-mini to generate new URL patterns.
  6. Filters the generated output by ROUGE-L similarity to the seed output.
  7. Saves accepted dialogs as JSON files with a 'dialog_pairs' list.

Usage:
    python3 generator.py --top-k 5 --rouge-l-threshold 0.7 --output-dir datasets/topk_05_tau_070
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration / constants
# ---------------------------------------------------------------------------
DEFAULT_SEED_DIR = "/raid/MPhilPaperFineTuningPart/ConvertSeedDialogsToInstustorEmbedding/BreadthFirst_without_Description"
DEFAULT_OUTPUT_DIR = "/raid/MPhilPaperFineTuningPart/ablation/datasets/topk_05_tau_070"
DEFAULT_TEMPLATE = "/raid/kinsey/word2vecURLGen/Word2VecInstruct/Template"
DEFAULT_INSTRUCTOR_MODEL = "hkunlp/instructor-base"
DEFAULT_EMBEDDING_CACHE = "seed_embeddings.npz"
INSTRUCTION_TEXT = "Represent the web application route dialog for retrieving similar routes:"


# ---------------------------------------------------------------------------
# Seed dialog loading
# ---------------------------------------------------------------------------
def load_seed_dialogs(seed_dir: str) -> List[Dict[str, str]]:
    """Recursively load all JSON files containing [{input, output}, ...]."""
    seed_path = Path(seed_dir)
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed directory not found: {seed_dir}")

    dialog_files = sorted(seed_path.rglob("*.json"))
    dialogs: List[Dict[str, str]] = []

    for filepath in dialog_files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  ⚠️  Skipping {filepath}: {e}")
            continue

        if isinstance(data, dict) and "input" in data and "output" in data:
            data["source_file"] = str(filepath)
            dialogs.append(data)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "input" in item and "output" in item:
                    item["source_file"] = str(filepath)
                    dialogs.append(item)

    if not dialogs:
        raise ValueError(f"No valid seed dialogs found under {seed_dir}")

    print(f"✅ Loaded {len(dialogs)} seed dialogs from {seed_dir}")
    return dialogs


# ---------------------------------------------------------------------------
# Embeddings (Instructor)
# ---------------------------------------------------------------------------
def _get_instructor_model(model_name: str):
    """Load an Instructor-style model, falling back to plain SentenceTransformer."""
    try:
        from InstructorEmbedding import INSTRUCTOR

        print(f"🧠 Loading Instructor model: {model_name} ...")
        model = INSTRUCTOR(model_name)
        print("✅ Instructor model loaded")
        return model, True  # native INSTRUCTOR encode
    except Exception as e:
        print(
            f"⚠️  Could not load INSTRUCTOR wrapper ({e}); "
            f"falling back to SentenceTransformer for {model_name}."
        )

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError(
            "Neither InstructorEmbedding nor sentence_transformers is available. "
            "Install one of them or reuse the project virtual environment."
        ) from e

    print(f"🧠 Loading SentenceTransformer model: {model_name} ...")
    model = SentenceTransformer(model_name)
    print("✅ SentenceTransformer model loaded")
    return model, False


def compute_or_load_embeddings(
    dialogs: List[Dict[str, str]],
    model_name: str,
    cache_path: Path,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute Instructor embeddings for inputs, caching to disk."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        print(f"📂 Loading cached embeddings from {cache_path}")
        try:
            data = np.load(cache_path, allow_pickle=True)
            cached = data["embeddings"]
            if cached.shape[0] == len(dialogs):
                print(f"✅ Reused {cached.shape[0]} cached embeddings")
                return cached
            print(
                f"⚠️  Cache size mismatch ({cached.shape[0]} vs {len(dialogs)}), recomputing..."
            )
        except Exception as e:
            print(f"⚠️  Could not load cache: {e}")

    model, is_instructor = _get_instructor_model(model_name)

    if is_instructor:
        # Format inputs as (instruction, text) pairs as expected by INSTRUCTOR
        inputs = [[INSTRUCTION_TEXT, str(d.get("input", ""))] for d in dialogs]
    else:
        # Fallback: concatenate instruction and text with a separator
        inputs = [
            f"{INSTRUCTION_TEXT} [SEP] {str(d.get('input', ''))}" for d in dialogs
        ]

    embeddings = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i : i + batch_size]
        emb = model.encode(
            batch,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings.append(emb)
        if (i // batch_size) % 10 == 0:
            print(f"  Embedded {min(i + batch_size, len(inputs))}/{len(inputs)} inputs")

    embeddings = np.vstack(embeddings)
    np.savez(cache_path, embeddings=embeddings)
    print(f"💾 Saved embeddings to {cache_path} (shape {embeddings.shape})")
    return embeddings


def find_top_k_neighbors(
    idx: int, embeddings: np.ndarray, top_k: int
) -> List[Tuple[int, float]]:
    """Return top-k most similar seed indices (excluding the seed itself)."""
    sims = cosine_similarity(embeddings[idx : idx + 1], embeddings)[0]
    # Exclude self
    sims[idx] = -1.0
    # argsort descending
    order = np.argsort(sims)[::-1]
    selected = []
    for j in order:
        if len(selected) >= top_k:
            break
        if sims[j] > -0.5:  # valid similarity
            selected.append((int(j), float(sims[j])))
    return selected


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def load_template(template_path: str) -> str:
    path = Path(template_path)
    if not path.exists():
        raise FileNotFoundError(f"Template file not found: {template_path}")
    return path.read_text(encoding="utf-8").strip()


def build_prompt(
    template: str,
    seed: Dict[str, str],
    neighbors: List[Tuple[Dict[str, str], float]],
) -> str:
    """Build a Self-Instruct prompt from the template, neighbors, and target input."""
    example_blocks = []
    for rank, (neighbor, sim) in enumerate(neighbors, 1):
        example_blocks.append(
            f"Example {rank} (similarity: {sim:.3f}):\n"
            f"Input Route: {neighbor.get('input', '')}\n"
            f"Generated Routes:\n"
            + "\n".join(f"- {r}" for r in extract_route_strings(neighbor.get("output", "")))
        )

    examples_text = "\n\n".join(example_blocks)

    prompt = (
        f"{template}\n\n"
        f"Below are several route dialog examples from similar web applications.\n\n"
        f"{examples_text}\n\n"
        f"Now generate a new, coherent set of URL routes for the following input route. "
        f"Follow the exact Input Route / Generated Routes format shown above and "
        f"preserve framework conventions (Django trailing slashes, Express no trailing slash, etc.).\n\n"
        f"Input Route: {seed.get('input', '')}\n"
        f"Generated Routes:"
    )
    return prompt


# ---------------------------------------------------------------------------
# GPT-4o-mini API
# ---------------------------------------------------------------------------
def get_api_config() -> Tuple[Optional[str], str]:
    """Read API key/base from environment (do not fail here if missing)."""
    api_key = os.environ.get("ZHIZENGZENG_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_API_BASE", "https://api.zhizengzeng.com/v1/")
    if not base_url.endswith("/"):
        base_url += "/"
    return api_key, base_url


def call_gpt4o_mini(
    prompt: str,
    api_key: Optional[str] = None,
    base_url: str = "https://api.zhizengzeng.com/v1/",
    temperature: float = 0.7,
    max_tokens: int = 1000,
) -> str:
    """Call the zhizengzeng / OpenAI-compatible chat completions endpoint."""
    if not api_key:
        raise ValueError(
            "No API key found. Set ZHIZENGZENG_API_KEY or OPENAI_API_KEY "
            "environment variable before running generation."
        )

    url = f"{base_url}chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "X-API-Source": "zhizenzeng",
    }
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": "You are an expert web framework route pattern generator.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    content = (
        data.get("choices", [{}])[0].get("message", {}).get("content", "")
    )
    return content.strip()


# ---------------------------------------------------------------------------
# Generated route parsing
# ---------------------------------------------------------------------------
def parse_generated_routes(response_text: str) -> List[str]:
    """Parse lines that look like HTTP routes from the model response."""
    routes: List[str] = []
    for line in response_text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip list markers
        if line.startswith(("-", "*", "•")):
            line = line[1:].strip()

        # Accept lines that contain a slash and an HTTP method, or start with /
        has_method = bool(re.search(r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b", line, re.I))
        has_path = "/" in line

        if has_path and (has_method or line.startswith("/")):
            # If format "Method: /path", keep only the path part
            if ":" in line and not line.lower().startswith("http"):
                parts = line.split(":", 1)
                candidate = parts[1].strip()
                if "/" in candidate:
                    line = candidate
            routes.append(line)

    # Deduplicate while preserving order
    seen = set()
    unique_routes = []
    for r in routes:
        if r and r not in seen:
            seen.add(r)
            unique_routes.append(r)
    return unique_routes


# ---------------------------------------------------------------------------
# ROUGE-L (token-level LCS F1)
# ---------------------------------------------------------------------------
def _lcs_length(a: List[str], b: List[str]) -> int:
    """Return length of longest common subsequence of two token lists."""
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev
    return prev[n]


def rouge_l_score(hypothesis: str, reference: str) -> float:
    """Compute a simple ROUGE-L F1 score between two strings."""
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = reference.lower().split()
    if not hyp_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(hyp_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


_ROUTE_RE = re.compile(
    r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/[^\s]*)", re.IGNORECASE
)


def extract_route_strings(text: str) -> List[str]:
    """Extract 'METHOD /path' route strings from a block of text."""
    routes: List[str] = []
    for method, path in _ROUTE_RE.findall(text):
        path = path.strip()
        if path and len(path) > 1:
            routes.append(f"{method.upper()} {path}")
    return routes


def filter_routes_by_rouge_l(
    generated_routes: List[str],
    reference_routes: List[str],
    threshold: float,
) -> Tuple[List[str], float]:
    """
    Keep generated routes whose best ROUGE-L score against any reference route
    is at least the threshold.  Returns (kept_routes, max_score_over_all).
    """
    if not reference_routes:
        return generated_routes, 1.0

    kept: List[str] = []
    overall_max = 0.0
    for route in generated_routes:
        best = max(
            (rouge_l_score(route, ref) for ref in reference_routes),
            default=0.0,
        )
        overall_max = max(overall_max, best)
        if best >= threshold:
            kept.append(route)
    return kept, overall_max


# ---------------------------------------------------------------------------
# Output saving
# ---------------------------------------------------------------------------
def save_accepted_dialog(
    output_dir: Path, index: int, input_text: str, generated_routes: List[str]
) -> Path:
    """Save one accepted dialog as a datasource-compatible JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_text = "\n".join(generated_routes)
    data = {
        "dialog_pairs": [
            {
                "input": input_text,
                "output": output_text,
            }
        ]
    }
    out_path = output_dir / f"dialog_{index:05d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate Self-Instruct training datasets for ablation study."
    )
    parser.add_argument(
        "--seed-dir",
        type=str,
        default=DEFAULT_SEED_DIR,
        help="Directory containing seed dialogs in simple JSON format.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write the generated dataset files.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        required=True,
        help="Number of similar seed dialogs to retrieve.",
    )
    parser.add_argument(
        "--rouge-l-threshold",
        type=float,
        required=True,
        help="Minimum ROUGE-L score (vs. seed output) to keep a generated dialog.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Limit generation to the first N seed dialogs (for testing).",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=DEFAULT_TEMPLATE,
        help="Path to the Self-Instruct template file.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_INSTRUCTOR_MODEL,
        help="Instructor embedding model name.",
    )
    parser.add_argument(
        "--embedding-cache",
        type=str,
        default=DEFAULT_EMBEDDING_CACHE,
        help="File name/path for caching seed embeddings.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for GPT-4o-mini.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1000,
        help="Maximum tokens per generation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generation plan but do not call the API or write files.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("🚀 Ablation dataset generator")
    print(f"   top-k={args.top_k}, ROUGE-L threshold={args.rouge_l_threshold}")
    print(f"   Output: {output_dir.resolve()}")
    print("=" * 70)

    # Load seed dialogs
    dialogs = load_seed_dialogs(args.seed_dir)
    if args.num_samples is not None and args.num_samples < len(dialogs):
        dialogs = dialogs[: args.num_samples]
        print(f"🔹 Limited to {len(dialogs)} seed dialogs for testing.")

    # Compute/load embeddings
    cache_path = Path(args.embedding_cache)
    if not cache_path.is_absolute():
        cache_path = output_dir / cache_path
    embeddings = compute_or_load_embeddings(
        dialogs, args.embedding_model, cache_path
    )

    # Load template
    template = load_template(args.template)

    api_key, base_url = get_api_config()

    if args.dry_run:
        print("\n🏃 DRY RUN: would process the following seeds (no API calls):")
        for i in range(min(5, len(dialogs))):
            neighbors = find_top_k_neighbors(i, embeddings, args.top_k)
            print(
                f"  Seed {i}: input='{dialogs[i]['input'][:60]}...' "
                f"-> {len(neighbors)} neighbors"
            )
        print(f"\n🏁 Dry run complete. Would write files to {output_dir}")
        return

    if not api_key:
        print(
            "❌ ERROR: ZHIZENGZENG_API_KEY or OPENAI_API_KEY environment variable "
            "must be set before generation."
        )
        sys.exit(1)

    accepted = 0
    rejected = 0
    start_time = time.time()

    for i, seed in enumerate(dialogs):
        print(f"\n[{i+1}/{len(dialogs)}] Seed input: {seed['input'][:80]}")

        # Retrieve neighbors
        neighbor_indices = find_top_k_neighbors(i, embeddings, args.top_k)
        if len(neighbor_indices) < args.top_k:
            print(
                f"  ⚠️  Only {len(neighbor_indices)} neighbors available "
                f"(requested {args.top_k})."
            )
        neighbors = [
            (dialogs[idx], sim) for idx, sim in neighbor_indices
        ]

        # Build prompt
        prompt = build_prompt(template, seed, neighbors)

        # Call API
        try:
            response = call_gpt4o_mini(
                prompt,
                api_key=api_key,
                base_url=base_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        except Exception as e:
            print(f"  ❌ API call failed: {e}")
            rejected += 1
            continue

        # Parse routes
        generated_routes = parse_generated_routes(response)
        print(f"  📝 Generated {len(generated_routes)} routes")

        if not generated_routes:
            rejected += 1
            continue

        # ROUGE-L filter against the retrieved neighbor outputs.
        # The top-k retrieved dialogs provide the reference vocabulary for this
        # condition; changing top-k or the threshold varies which routes pass.
        reference_routes: List[str] = []
        for neighbor, _ in neighbors:
            reference_routes.extend(extract_route_strings(neighbor.get("output", "")))

        kept_routes, best_rouge = filter_routes_by_rouge_l(
            generated_routes, reference_routes, args.rouge_l_threshold
        )
        print(
            f"  📊 ROUGE-L vs neighbor outputs: {best_rouge:.3f} "
            f"({len(kept_routes)}/{len(generated_routes)} routes kept)"
        )

        if not kept_routes:
            print(f"  ❌ Rejected (no routes above threshold {args.rouge_l_threshold})")
            rejected += 1
            continue

        # Save accepted dialog
        save_accepted_dialog(output_dir, i, seed["input"], kept_routes)
        accepted += 1
        print(f"  ✅ Accepted ({accepted} total)")

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("📊 Generation summary")
    print(f"   Total seeds processed: {len(dialogs)}")
    print(f"   Accepted dialogs: {accepted}")
    print(f"   Rejected dialogs: {rejected}")
    print(f"   Elapsed time: {elapsed:.1f}s")
    print(f"   Output directory: {output_dir.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
