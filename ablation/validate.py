#!/usr/bin/env python3
"""
Self-contained Spring validation script for the ablation study.

Loads one fine-tuned model and evaluates it on the Spring validation set.
For each website, it selects random seed routes, generates candidate URLs,
counts exact (method-1) matches against the website's reference routes, and
writes per-website JSON files compatible with the project's accuracy pipeline.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRING_DIR = str(PROJECT_ROOT / "SpringVaildationSet" / "spring")


# ---------------------------------------------------------------------------
# URL extraction helpers (adapted from the project validation scripts)
# ---------------------------------------------------------------------------
def _normalize_url(url: str) -> str:
    url = url.strip().lower()
    if url.startswith("/"):
        url = url[1:]
    if url.endswith("/"):
        url = url[:-1]
    return url


def _split_url_path_and_query(url: str) -> Tuple[str, str]:
    if "?" in url:
        path, query = url.split("?", 1)
        return path, query
    return url, ""


def _extract_urls_and_methods(response_text: Optional[str]) -> Tuple[List[str], List[str]]:
    if not response_text:
        return [], []

    urls = []
    methods = []

    # Pattern: METHOD /path (excluding <> which are HTML tags, not URLs)
    method_url_pattern = re.compile(
        r"(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/(?:[a-zA-Z0-9\-_{}]+/?)*(?:\.[a-zA-Z0-9]+)?)",
        re.IGNORECASE,
    )
    for method, url in method_url_pattern.findall(response_text):
        url = url.strip()
        if url and len(url) > 1:
            urls.append(url)
            methods.append(method.upper())

    # Fallback: plain paths (excluding <> which are HTML tags, not URLs)
    if not urls:
        url_pattern = re.compile(r"/(?:[a-zA-Z0-9\-_{}]+/?)*(?:\.[a-zA-Z0-9]+)?")
        for url in url_pattern.findall(response_text):
            url = url.strip()
            if url and len(url) > 1:
                urls.append(url)
                methods.append("UNKNOWN")

    # Deduplicate while preserving order
    seen = set()
    unique_urls, unique_methods = [], []
    for i, url in enumerate(urls):
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)
            unique_methods.append(methods[i] if i < len(methods) else "UNKNOWN")

    return unique_urls, unique_methods


def method1_match(generated_url: str, source_url: str) -> bool:
    """Exact or parameterized URL match (same logic as generation_based_accuracy.py)."""
    if generated_url == source_url:
        return True

    gen_path, _ = _split_url_path_and_query(generated_url)
    source_path, _ = _split_url_path_and_query(source_url)

    gen_norm = gen_path.strip("/").lower()
    source_norm = source_path.strip("/").lower()

    if gen_norm == source_norm:
        return True

    gen_parts = gen_norm.split("/")
    source_parts = source_norm.split("/")

    def is_variable(part: str) -> bool:
        return part.startswith("<") and part.endswith(">")

    # Same depth
    if len(gen_parts) == len(source_parts):
        for gp, sp in zip(gen_parts, source_parts):
            if gp == sp or is_variable(gp) or is_variable(sp):
                continue
            return False
        return True

    # Generated is shorter: only match if remaining source parts are variables
    if len(gen_parts) < len(source_parts):
        for gp, sp in zip(gen_parts, source_parts):
            if gp == sp or is_variable(gp) or is_variable(sp):
                continue
            return False
        for sp in source_parts[len(gen_parts) :]:
            if not is_variable(sp):
                return False
        return True

    # Generated is longer: only match if remaining generated parts are variables
    for gp, sp in zip(gen_parts, source_parts):
        if gp == sp or is_variable(gp) or is_variable(sp):
            continue
        return False
    for gp in gen_parts[len(source_parts) :]:
        if not is_variable(gp):
            return False
    return True


# ---------------------------------------------------------------------------
# Spring data loading
# ---------------------------------------------------------------------------
def load_spring_websites(spring_data_dir: str) -> List[Dict]:
    path = Path(spring_data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Spring data directory not found: {spring_data_dir}")

    websites = []
    for json_file in sorted(path.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  ⚠️  Skipping {json_file}: {e}")
            continue

        routes = []
        for route_file in data.get("routeFiles", []):
            file_path = route_file.get("filePath", "")
            for route_data in route_file.get("routes", []):
                routes.append(
                    {
                        "method": route_data.get("method", ""),
                        "path": route_data.get("path", ""),
                        "file_path": file_path,
                    }
                )

        if routes:
            websites.append(
                {
                    "repository": data.get("repository", json_file.stem),
                    "routes": routes,
                }
            )

    print(f"✅ Loaded {len(websites)} Spring websites from {spring_data_dir}")
    return websites


# ---------------------------------------------------------------------------
# Model loading and generation
# ---------------------------------------------------------------------------
def load_model(model_dir: str, gpu_id: int):
    print(f"🧠 Loading model from {model_dir}...")
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    model_dir_path = Path(model_dir)

    is_adapter = (model_dir_path / "adapter_config.json").exists()
    if is_adapter:
        import json
        with open(model_dir_path / "adapter_config.json", "r", encoding="utf-8") as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get("base_model_name_or_path", model_dir)
        print(f"   Detected LoRA adapter; loading base model {base_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map={"": device},
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        )
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base_model, model_dir)
        except Exception as e:
            print(f"   ⚠️  Could not load adapter with PEFT ({e}); trying direct load.")
            model = base_model
        model.eval()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            device_map={"": device},
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        )
        model.eval()

    print("✅ Model loaded")
    return model, tokenizer, device


def generate_urls(
    model,
    tokenizer,
    device,
    prompt: str,
    num_generations: int,
    batch_size: int = 8,
) -> List[str]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    responses = []
    for i in range(0, num_generations, batch_size):
        current_batch = min(batch_size, num_generations - i)
        prompts = [prompt] * current_batch
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True,
                repetition_penalty=1.1,
                early_stopping=True,
            )

        for j, output in enumerate(outputs):
            text = tokenizer.decode(output, skip_special_tokens=True)
            # Remove the prompt prefix
            generated = text[len(prompts[j]) :].strip()
            responses.append(generated)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return responses


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def run_validation(
    model_dir: str,
    output_dir: str,
    spring_data_dir: str,
    gpu_id: int = 0,
    num_runs: int = 5,
    num_generations: int = 50,
    dynamic: bool = True,
    max_websites: int = 0,
    max_generations_per_website: int = 0,
):
    model_dir_path = Path(model_dir)
    if not model_dir_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    output_path = Path(output_dir)
    json_dir = output_path / "json_results"
    json_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, device = load_model(model_dir, gpu_id)
    websites = load_spring_websites(spring_data_dir)
    if max_websites > 0 and max_websites < len(websites):
        websites = websites[:max_websites]

    model_name = model_dir_path.name

    for w_idx, website in enumerate(websites):
        repo = website["repository"]
        routes = website["routes"]
        source_paths = [r["path"] for r in routes]
        print(
            f"\n🌐 Website {w_idx + 1}/{len(websites)}: {repo} ({len(routes)} routes)"
        )

        if dynamic:
            gens_per_run = max(50, len(routes) * 10)
            if max_generations_per_website > 0:
                gens_per_run = min(gens_per_run, max_generations_per_website)
        else:
            gens_per_run = num_generations

        total_extracted = 0
        total_matches = 0
        all_extracted_urls: List[str] = []
        all_methods: List[str] = []
        selected_routes: List[Dict] = []
        start_time = time.time()
        last_prompt = "N/A"
        
        # Track per-run precision for averaging (matches Algorithm 1 in paper)
        per_run_precisions: List[float] = []

        for run in range(1, num_runs + 1):
            route = random.choice(routes)
            selected_routes.append(route)
            prompt = f"Input:\n{route['method']} {route['path']}\nOutput:"
            last_prompt = prompt

            responses = generate_urls(
                model, tokenizer, device, prompt, gens_per_run
            )

            run_matches = 0
            run_extracted = 0
            for response in responses:
                urls, methods = _extract_urls_and_methods(response)
                all_extracted_urls.extend(urls)
                all_methods.extend(methods)
                run_extracted += len(urls)
                total_extracted += len(urls)
                for url in urls:
                    if any(method1_match(url, sp) for sp in source_paths):
                        run_matches += 1
                        total_matches += 1
            
            # Compute per-run precision (Algorithm 1: A_{G,r} = TP / (TP + FP))
            run_precision = (run_matches / run_extracted * 100.0) if run_extracted > 0 else 0.0
            per_run_precisions.append(run_precision)

        generation_time = time.time() - start_time
        urls_per_second = total_extracted / generation_time if generation_time > 0 else 0.0
        
        # Average per-run precisions (Algorithm 1: A_G = mean(A_{G,r}))
        precision = sum(per_run_precisions) / len(per_run_precisions) if per_run_precisions else 0.0

        result = {
            "metadata": {
                "timestamp": time.strftime("%Y%m%d_%H%M%S"),
                "model": model_name,
                "website": repo,
                "input_route": selected_routes[0]["method"] + " " + selected_routes[0]["path"]
                if selected_routes
                else "N/A",
            },
            "performance_metrics": {
                "generation_time": generation_time,
                "urls_per_second": urls_per_second,
                "total_urls_extracted": total_extracted,
                "total_generations": num_runs * gens_per_run,
            },
            "matching_results": {
                "advanced_matching": True,
                "total_method1_matches": total_matches,
                "total_method2_matches": 0,
                "total_matches": total_matches,
                "match_rate": precision,
                "overall_accuracy": precision,
                "overall_method1_accuracy": precision,
                "overall_method2_accuracy": 0.0,
            },
            "generated_data": {
                "extracted_urls": all_extracted_urls,
                "extracted_methods": all_methods,
                "raw_responses": [],
                "prompt": last_prompt,
            },
            "source_data": {
                "existing_routes": source_paths,
                "total_source_routes": len(source_paths),
            },
        }

        safe_repo = repo.replace("/", "_")
        out_file = json_dir / f"{model_name}_{safe_repo}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(
            f"   ✅ Extracted={total_extracted}, Method1 matches={total_matches}, "
            f"precision={precision:.2f}% -> {out_file.name}"
        )

    print(f"\n🏁 Validation complete. Results written to {output_path.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run Spring validation for a single fine-tuned model."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Path to the fine-tuned model directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where validation JSON files will be written.",
    )
    parser.add_argument(
        "--spring-data-dir",
        type=str,
        default=DEFAULT_SPRING_DIR,
        help="Directory containing Spring validation JSON files.",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU device ID to use.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of random-route runs per website.",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=50,
        help="Fixed number of generations per run (used when --no-dynamic).",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        default=True,
        help="Use dynamic generation budget (max(50, 10 * route_count)).",
    )
    parser.add_argument(
        "--no-dynamic",
        action="store_true",
        help="Disable dynamic generation budget and use --num-generations.",
    )
    parser.add_argument(
        "--max-websites",
        type=int,
        default=0,
        help="Limit the number of websites validated (0 = all).",
    )
    parser.add_argument(
        "--max-generations-per-website",
        type=int,
        default=0,
        help="Cap dynamic generations per website (0 = no cap).",
    )
    args = parser.parse_args()

    dynamic = args.dynamic and not args.no_dynamic

    run_validation(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        spring_data_dir=args.spring_data_dir,
        gpu_id=args.gpu_id,
        num_runs=args.num_runs,
        num_generations=args.num_generations,
        dynamic=dynamic,
        max_websites=args.max_websites,
        max_generations_per_website=args.max_generations_per_website,
    )


if __name__ == "__main__":
    main()
