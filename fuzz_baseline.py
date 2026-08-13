#!/usr/bin/env python3
"""
Traditional wordlist-based URL fuzzing baseline (non-ML).

Features:
- BFS or DFS expansion from base paths using a wordlist
- Stop when reaching a target number of exact matches or budget cap
- Computes metrics aligned with existing validators (Method 10, Method 2 via SLM calculator, Exact Match)
- Saves per-repo results under validation_results/fuzzing/<timestamp>
- Aggregates per-repo averages and overall averages matching LSTM/K-Means structure
"""

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Ensure repository root is on sys.path for imports
REPO_ROOT = Path(__file__).resolve().parent
sys.path.append(str(REPO_ROOT))



def normalize_url_path(path: str) -> str:
    if not isinstance(path, str):
        return path
    url = path.strip()
    if not url:
        return url
    if not url.startswith('/'):
        url = '/' + url
    url = re.sub(r'/+', '/', url)
    return url


def validate_url_structure(url_path: str) -> bool:
    if not url_path or not isinstance(url_path, str):
        return False
    url = url_path.strip()
    if not url:
        return False
    if not url.startswith('/'):
        return False
    if url == '/':
        return False
    if ' ' in url:
        return False
    if '//' in url[1:]:
        return False
    return True


def load_repositories(spring_root: Path) -> List[str]:
    repos: Set[str] = set()
    if not spring_root.exists():
        return []
    for json_path in spring_root.rglob("*.json"):
        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            repo = data.get("repository")
            if not (isinstance(repo, str) and repo.strip()):
                continue
            total_routes = int(data.get("totalRoutes", 0))
            if total_routes <= 0:
                continue
            extracted_paths = []
            for rf in data.get("routeFiles", []):
                for r in rf.get("routes", []):
                    path = r.get("path")
                    if isinstance(path, str):
                        norm = normalize_url_path(path)
                        if norm and norm.startswith("/"):
                            extracted_paths.append(norm)
            if extracted_paths:
                repos.add(repo.strip())
        except Exception:
            continue
    return sorted(repos)


def load_source_urls_for_repo(spring_root: Path, repository: str) -> Tuple[List[str], str]:
    for json_path in spring_root.rglob("*.json"):
        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("repository") == repository:
                extracted_paths = []
                for rf in data.get("routeFiles", []):
                    for r in rf.get("routes", []):
                        path = r.get("path")
                        if isinstance(path, str):
                            norm = normalize_url_path(path)
                            if norm and norm.startswith("/"):
                                extracted_paths.append(norm)
                source_urls = sorted(set(extracted_paths))
                if source_urls and data.get("totalRoutes", 0) > 0:
                    return source_urls, str(json_path)
        except Exception:
            continue
    raise FileNotFoundError(f"Repository not found or empty: {repository}")


def bfs_generate(bases: List[str], words: List[str], max_depth: int, budget: int) -> List[str]:
    """Breadth-first expansion generating candidates up to max_depth and budget."""
    generated: List[str] = []
    visited: Set[str] = set()
    queue = deque([(normalize_url_path(b), 0) for b in bases])
    while queue and len(generated) < budget:
        base, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for w in words:
            cand = normalize_url_path(f"{base}/{w}")
            if not validate_url_structure(cand):
                continue
            if cand in visited:
                continue
            visited.add(cand)
            generated.append(cand)
            if len(generated) >= budget:
                break
            queue.append((cand, depth + 1))
    return generated


def dfs_generate(bases: List[str], words: List[str], max_depth: int, budget: int) -> List[str]:
    """Depth-first expansion generating candidates up to max_depth and budget."""
    generated: List[str] = []
    visited: Set[str] = set()
    stack: List[Tuple[str, int, int]] = [(normalize_url_path(b), 0, 0) for b in bases]  # (path, depth, next_word_idx)
    while stack and len(generated) < budget:
        path, depth, idx = stack.pop()
        if depth >= max_depth:
            continue
        if idx < len(words):
            # push state for next word
            stack.append((path, depth, idx + 1))
            cand = normalize_url_path(f"{path}/{words[idx]}")
            if validate_url_structure(cand) and cand not in visited:
                visited.add(cand)
                generated.append(cand)
                if len(generated) >= budget:
                    break
                # explore deeper from this candidate
                stack.append((cand, depth + 1, 0))
    return generated


def compute_method10(generated_urls: List[str]) -> Dict:
    total = len(generated_urls)
    valid_urls = [u for u in generated_urls if validate_url_structure(u)]
    valid_count = len(valid_urls)
    invalid_urls = [u for u in generated_urls if not validate_url_structure(u)]
    valid_percentage = (valid_count / total * 100) if total > 0 else 0.0
    return {
        "total_generated": total,
        "valid_urls_count": valid_count,
        "invalid_urls_count": total - valid_count,
        "valid_urls_percentage": round(valid_percentage, 2),
        "invalid_urls_percentage": round(100 - valid_percentage, 2),
        "sample_records": {
            "valid_samples": valid_urls[:2],
            "invalid_samples": invalid_urls[:2],
        },
    }


def compute_exact(generated_urls: List[str], source_urls: List[str]) -> Dict:
    gen_list = [str(u) for u in generated_urls]
    source_set = {str(u) for u in source_urls}
    matched = [u for u in gen_list if u in source_set]
    unmatched = [u for u in gen_list if u not in source_set]
    total = len(gen_list)
    match_count = len(matched)
    match_percentage = (match_count / total * 100) if total > 0 else 0.0
    return {
        "total_generated": total,
        "total_source": len(source_set),
        "exact_matches": match_count,
        "match_percentage": round(match_percentage, 2),
        "sample_records": {
            "matched_samples": matched[:5],
            "unmatched_samples": unmatched[:5],
        },
    }


def fuzz_one_repo(repository: str, spring_root: Path, wordlist: Path, bases: List[str], strategy: str,
                  max_depth: int, target_matches: int, gen_budget: int) -> Dict:
    source_urls, source_file = load_source_urls_for_repo(spring_root, repository)
    source_set = set(source_urls)

    # Load words
    words: List[str] = []
    with wordlist.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)

    # Generation loop with stopping criteria
    generated_urls: List[str] = []
    exact_matches_found = 0
    iterations = 0

    while exact_matches_found < target_matches and len(generated_urls) < gen_budget:
        needed = max(0, min(1000, gen_budget - len(generated_urls)))  # batch size
        if needed == 0:
            break
        if strategy == "dfs":
            batch = dfs_generate(bases, words, max_depth=max_depth, budget=needed)
        else:
            batch = bfs_generate(bases, words, max_depth=max_depth, budget=needed)
        # De-duplicate across batches
        new_candidates = [u for u in batch if u not in generated_urls]
        generated_urls.extend(new_candidates)
        exact_matches_found = sum(1 for u in generated_urls if u in source_set)
        iterations += 1
        if not new_candidates:
            break  # no progress

    # Metrics
    method10 = compute_method10(generated_urls)
    exact = compute_exact(generated_urls, source_urls)
    # Lightweight placeholder for method-2 metrics (not used for the live HTTP table).
    method2 = {
        "total_generated": len(generated_urls),
        "total_source": len(source_urls),
        "matched_urls": 0,
        "method2_accuracy": 0.0,
        "word_overlap_details": [],
        "word_statistics": {
            "total_unique_generated_words": 0,
            "total_unique_source_words": 0,
            "common_words": 0,
            "generated_coverage": 0.0,
            "source_coverage": 0.0,
            "overall_coverage": 0.0,
        },
    }

    return {
        "metadata": {
            "model_type": "Fuzzing",
            "strategy": strategy,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "bases": bases,
            "max_depth": max_depth,
            "target_matches": target_matches,
            "generation_budget": gen_budget,
            "validation_data_source": {
                "source_type": "spring_validation_set",
                "source_description": f"Source URLs from SpringVaildationSet repository \"{repository}\"",
                "source_file": source_file,
                "repository": repository,
            },
            "wordlist_file": str(wordlist),
            "iterations": iterations,
        },
        "method10_analysis": method10,
        "method2_analysis": method2,
        "exact_match_analysis": exact,
        "generated_urls": generated_urls,
        "source_urls": source_urls,
    }


def aggregate_repo_runs(run_files: List[Path]) -> Dict:
    m10_vals: List[float] = []
    m2_vals: List[float] = []
    em_vals: List[float] = []
    # SLM paper metrics (micro-aggregate using sums)
    slm_tp_sum = 0
    slm_fp_sum = 0
    slm_fn_sum = 0
    for p in run_files:
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            m10 = float(data.get("method10_analysis", {}).get("valid_urls_percentage", 0.0) or 0.0)
            m2 = float(data.get("method2_analysis", {}).get("method2_accuracy", 0.0) or 0.0)
            em = float(data.get("exact_match_analysis", {}).get("match_percentage", 0.0) or 0.0)
            m10_vals.append(m10)
            m2_vals.append(m2)
            em_vals.append(em)
            # Extract SLM per-run paper metrics if present
            slm_pm = data.get("slm_validation", {}).get("generation_metrics", {}).get("paper_metrics", {})
            slm_tp_sum += int(slm_pm.get("tp", 0) or 0)
            slm_fp_sum += int(slm_pm.get("fp", 0) or 0)
            slm_fn_sum += int(slm_pm.get("fn", 0) or 0)
        except Exception:
            continue
    def avg(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    # Compute micro-averaged precision/recall/F1 using sums
    def safe_div(n: float, d: float) -> float:
        return (n / d) if d > 0 else 0.0
    slm_precision = safe_div(slm_tp_sum, (slm_tp_sum + slm_fp_sum))
    slm_recall = safe_div(slm_tp_sum, (slm_tp_sum + slm_fn_sum))
    slm_f1 = (2 * slm_precision * slm_recall / (slm_precision + slm_recall)) if (slm_precision + slm_recall) > 0 else 0.0
    return {
        "method10_avg": avg(m10_vals),
        "method2_avg": avg(m2_vals),
        "exact_match_avg": avg(em_vals),
        "runs": len(m10_vals) or len(m2_vals) or len(em_vals),
        # Persist SLM micro-aggregated paper metrics at repo level
        "slm_tp": slm_tp_sum,
        "slm_fp": slm_fp_sum,
        "slm_fn": slm_fn_sum,
        "slm_precision": round(slm_precision, 6),
        "slm_recall": round(slm_recall, 6),
        "slm_f1": round(slm_f1, 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Traditional wordlist-based directory fuzzing baseline (BFS/DFS)")
    parser.add_argument("--spring_root", type=str, default=str(REPO_ROOT / "SpringVaildationSet"))
    parser.add_argument("--wordlist", type=str, required=True, help="Path to wordlist file")
    parser.add_argument("--strategy", type=str, choices=["bfs", "dfs"], default="bfs")
    parser.add_argument("--bases", type=str, nargs="+", default=["/", "/api", "/admin", "/user", "/login", "/dashboard"])
    parser.add_argument("--max_depth", type=int, default=1)
    parser.add_argument("--target_matches", type=int, default=1000, help="Stop when this many exact matches found")
    parser.add_argument("--runs", type=int, default=1, help="Runs per repository")
    parser.add_argument("--gen_multiplier", type=float, default=10.0, help="Budget multiplier * |V|")
    parser.add_argument("--output_root", type=str, default=str(REPO_ROOT / "validation_results" / "fuzzing"))
    parser.add_argument("--filter_repos", type=str, nargs="*", default=None)
    args = parser.parse_args()

    spring_root = Path(args.spring_root).resolve()
    wordlist = Path(args.wordlist).resolve()
    out_root = Path(args.output_root).resolve()

    if not wordlist.exists():
        print(f"Error: wordlist not found: {wordlist}")
        return 1
    repos = load_repositories(spring_root)
    if args.filter_repos:
        filt = set(args.filter_repos)
        repos = [r for r in repos if r in filt]
    if not repos:
        print("No repositories discovered.")
        return 0

    ts_str = time.strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / ts_str
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Discovered {len(repos)} repositories.")
    print(f"Output dir: {out_dir}")

    # Per-repo runs
    for repo in repos:
        safe_repo = repo.replace("/", "_")
        try:
            source_urls, _ = load_source_urls_for_repo(spring_root, repo)
        except Exception:
            continue
        gen_budget = max(int(args.gen_multiplier * len(source_urls)), 1)
        for run_idx in range(1, args.runs + 1):
            try:
                result = fuzz_one_repo(
                    repository=repo,
                    spring_root=spring_root,
                    wordlist=wordlist,
                    bases=args.bases,
                    strategy=args.strategy,
                    max_depth=args.max_depth,
                    target_matches=args.target_matches,
                    gen_budget=gen_budget,
                )
                out_file = out_dir / f"{safe_repo}_run{run_idx}.json"
                with out_file.open("w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"OK {repo} -> {out_file}")
            except Exception as e:
                print(f"FAIL {repo} ({e})")
                continue

    # Aggregation per repo
    print("Aggregating per-repo averages...")
    repo_avgs: List[Dict] = []
    for repo in repos:
        safe_repo = repo.replace("/", "_")
        run_files = sorted(out_dir.glob(f"{safe_repo}_run*.json"))
        if not run_files:
            continue
        avg = aggregate_repo_runs(run_files)
        avg.update({"repository": repo, "model_type": "Fuzzing"})
        with (out_dir / f"{safe_repo}_avg.json").open("w", encoding="utf-8") as f:
            json.dump(avg, f, indent=2, ensure_ascii=False)
        repo_avgs.append(avg)

    # Overall averages
    def avg(vals: List[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    m10 = [float(r.get("method10_avg", 0.0)) for r in repo_avgs]
    m2 = [float(r.get("method2_avg", 0.0)) for r in repo_avgs]
    em = [float(r.get("exact_match_avg", 0.0)) for r in repo_avgs]
    # Micro-aggregate SLM paper metrics across repos by summing TP/FP/FN
    slm_tp_total = sum(int(r.get("slm_tp", 0) or 0) for r in repo_avgs)
    slm_fp_total = sum(int(r.get("slm_fp", 0) or 0) for r in repo_avgs)
    slm_fn_total = sum(int(r.get("slm_fn", 0) or 0) for r in repo_avgs)
    def safe_div(n: float, d: float) -> float:
        return (n / d) if d > 0 else 0.0
    slm_precision = safe_div(slm_tp_total, (slm_tp_total + slm_fp_total))
    slm_recall = safe_div(slm_tp_total, (slm_tp_total + slm_fn_total))
    slm_f1 = (2 * slm_precision * slm_recall / (slm_precision + slm_recall)) if (slm_precision + slm_recall) > 0 else 0.0
    overall = {
        "repos": len(repo_avgs),
        "method10_overall_avg": avg(m10),
        "method2_overall_avg": avg(m2),
        "exact_match_overall_avg": avg(em),
        # Persist SLM micro-aggregated paper metrics at overall level
        "slm_tp": slm_tp_total,
        "slm_fp": slm_fp_total,
        "slm_fn": slm_fn_total,
        "slm_precision": round(slm_precision, 6),
        "slm_recall": round(slm_recall, 6),
        "slm_f1": round(slm_f1, 6),
    }
    with (out_dir / "overall_avg.json").open("w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)
    print(f"Overall saved: {out_dir / 'overall_avg.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


