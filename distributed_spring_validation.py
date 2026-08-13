#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distributed Spring Framework URL Validation Program

This version uses:
1. Multiple GPUs for parallel model loading
2. Multithreading for concurrent generation
3. Distributed processing across different GPUs
4. Batch processing for maximum efficiency
"""

import json
import os
import random
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from datetime import datetime
import gc
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
import multiprocessing as mp
from dataclasses import dataclass
import sys
import difflib
import itertools

# Progress bar imports
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("⚠️  tqdm not available. Install with: pip install tqdm")
    print("   Progress bars will be disabled.")

# Create output directory for logs
import os
from datetime import datetime

# Create timestamped output directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
output_dir = f"validation_output_{timestamp}"
os.makedirs(output_dir, exist_ok=True)

# Get absolute path for better visibility
abs_output_dir = os.path.abspath(output_dir)
log_file_path = os.path.join(abs_output_dir, 'distributed_spring_validation.log')

# Configure logging to both console and file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path, mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Log file location information prominently
print("=" * 80)
print("📁 LOG FILE LOCATION")
print("=" * 80)
print(f"📂 Output Directory: {abs_output_dir}")
print(f"📄 Main Log File: {log_file_path}")
print(f"🔍 To monitor logs in real-time: tail -f {log_file_path}")
print("=" * 80)

logger.info(f"🚀 Starting distributed Spring validation")
logger.info(f"📂 Output directory: {abs_output_dir}")
logger.info(f"📄 Main log file: {log_file_path}")
logger.info(f"🔍 Monitor logs: tail -f {log_file_path}")

def check_docker_environment():
    """Check if running inside Docker and provide helpful guidance if not"""
    
    # Check if running inside Docker
    is_docker = False
    
    # Method 1: Check for .dockerenv file
    if os.path.exists('/.dockerenv'):
        is_docker = True
    
    # Method 2: Check cgroup for docker
    try:
        with open('/proc/1/cgroup', 'r') as f:
            if 'docker' in f.read():
                is_docker = True
    except:
        pass
    
    # Method 3: Check environment variables
    if 'DOCKER_CONTAINER' in os.environ or 'KUBERNETES_SERVICE_HOST' in os.environ:
        is_docker = True
    
    if not is_docker:
        logger.error("❌ This script must be run inside Docker with GPU support!")
        logger.error("")
        logger.error("🚀 To run this script, use one of these commands:")
        logger.error("")
        logger.error("   # Your preferred Docker command:")
        logger.error("   sudo docker run --gpus all -it --rm -v $(pwd):/workspace my-ml-env python3 distributed_spring_validation.py")
        logger.error("")
        logger.error("   # Or, for an interactive shell:")
        logger.error("   sudo docker run --gpus all -it --rm -v $(pwd):/workspace my-ml-env bash")
        logger.error("   # Then inside the container:")
        logger.error("   python3 distributed_spring_validation.py")
        logger.error("")
        logger.error("   # For continuous validation:")
        logger.error("   ./run_distributed_validation_forever.sh")
        logger.error("")
        logger.error("   # For monitoring GPU usage:")
        logger.error("   ./monitor_gpu_usage.sh")
        logger.error("")
        logger.error("🧪 For testing:")
        logger.error("   python3 test_distributed_validation.py")
        logger.error("")
        sys.exit(1)
    
    logger.info("✅ Running inside Docker environment")
    return True

@dataclass
class ValidationTask:
    """Represents a validation task"""
    website: Dict
    route: Dict
    model_info: Dict
    prompt: str
    num_generations: int
    gpu_id: int

@dataclass
class ValidationResult:
    """Represents a validation result"""
    website: str
    route_method: str
    route_path: str
    route_file: str
    model_name: str
    model_type: str
    base_model: str
    prompt: str
    generated_urls: List[str]
    generated_methods: List[str]  # HTTP methods for each generated URL
    generation_time: float
    urls_per_second: float
    gpu_id: int
    timestamp: str

class ProgressTracker:
    """Track progress for different levels of validation"""
    
    def __init__(self, total_tasks: int, total_websites: int, total_models: int):
        self.total_tasks = total_tasks
        self.total_websites = total_websites
        self.total_models = total_models
        self.completed_tasks = 0
        self.completed_websites = set()
        self.completed_models = set()
        self.start_time = time.time()
        
        # Progress bars
        self.main_progress = None
        self.website_progress = None
        self.model_progress = None
        self.task_progress = None
        
        if TQDM_AVAILABLE:
            self._init_progress_bars()
    
    def _init_progress_bars(self):
        """Initialize progress bars"""
        self.main_progress = tqdm(
            total=self.total_tasks,
            desc="🎯 Overall Progress",
            unit="tasks",
            position=0,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        self.website_progress = tqdm(
            total=self.total_websites,
            desc="🌐 Websites",
            unit="website",
            position=1,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        self.model_progress = tqdm(
            total=self.total_models,
            desc="🤖 Models",
            unit="model",
            position=2,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        self.task_progress = tqdm(
            total=0,
            desc="⚡ Current Task",
            unit="gen",
            position=3,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
    
    def update_task_progress(self, current_generations: int, total_generations: int, model_name: str, website: str):
        """Update current task progress"""
        if TQDM_AVAILABLE and self.task_progress:
            self.task_progress.total = total_generations
            self.task_progress.n = current_generations
            self.task_progress.set_description(f"⚡ {model_name[:15]} on {website[:20]}")
            self.task_progress.refresh()
    
    def complete_task(self, result: ValidationResult):
        """Mark a task as completed"""
        self.completed_tasks += 1
        self.completed_websites.add(result.website)
        self.completed_models.add(result.model_name)
        
        if TQDM_AVAILABLE:
            if self.main_progress:
                self.main_progress.update(1)
                self.main_progress.set_postfix({
                    'Completed': f"{self.completed_tasks}/{self.total_tasks}",
                    'Rate': f"{result.urls_per_second:.1f} URLs/s"
                })
            
            if self.website_progress:
                self.website_progress.n = len(self.completed_websites)
                self.website_progress.refresh()
            
            if self.model_progress:
                self.model_progress.n = len(self.completed_models)
                self.model_progress.refresh()
    
    def close(self):
        """Close all progress bars"""
        if TQDM_AVAILABLE:
            if self.main_progress:
                self.main_progress.close()
            if self.website_progress:
                self.website_progress.close()
            if self.model_progress:
                self.model_progress.close()
            if self.task_progress:
                self.task_progress.close()

def _extract_urls_and_methods_from_response(response_text):
    """Extract individual URLs and their HTTP methods from a response that may contain multiple URLs."""
    if not response_text:
        return [], []
    
    # Split by common delimiters that might separate multiple URLs
    # Look for patterns like "GET /url1 GET /url2" or "/url1 /url2" or "url1 url2"
    urls = []
    methods = []
    
    # Remove HTTP methods and extract just the URL paths
    import re
    
    # Pattern to match HTTP method + URL path (including file extensions)
    method_url_pattern = r'(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/(?:[a-zA-Z0-9\-_<>:{}]+/?)*(?:\.[a-zA-Z0-9]+)?)'
    
    # Find all method + URL patterns in the response
    method_url_matches = re.findall(method_url_pattern, response_text, re.IGNORECASE)
    
    for method, url in method_url_matches:
        # Clean up the URL
        url = url.strip()
        if url and len(url) > 1:  # Must be more than just "/"
            urls.append(url)
            methods.append(method.upper())
    
    # If no method+URL patterns found, try just URL patterns
    if not urls:
        # Pattern to match URL paths (starting with / and containing alphanumeric, -, _, <, >, :, etc., including file extensions)
        url_pattern = r'/(?:[a-zA-Z0-9\-_<>:{}]+/?)*(?:\.[a-zA-Z0-9]+)?'
        
        # Find all URL patterns in the response
        found_urls = re.findall(url_pattern, response_text)
        
        for url in found_urls:
            # Clean up the URL
            url = url.strip()
            if url and len(url) > 1:  # Must be more than just "/"
                urls.append(url)
                methods.append("UNKNOWN")  # No method found
    
    # If still no URLs found, try splitting by spaces and filtering
    if not urls:
        parts = response_text.split()
        for part in parts:
            part = part.strip()
            if part.startswith('/') and len(part) > 1:
                urls.append(part)
                methods.append("UNKNOWN")  # No method found
    
    # Remove duplicates while preserving order and method pairing
    seen = set()
    unique_urls = []
    unique_methods = []
    for i, url in enumerate(urls):
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)
            # Ensure method is properly paired with URL
            if i < len(methods):
                unique_methods.append(methods[i])
            else:
                unique_methods.append("UNKNOWN")
    
    # Verify that URLs and methods have the same length
    if len(unique_urls) != len(unique_methods):
        # Pad methods if needed
        while len(unique_methods) < len(unique_urls):
            unique_methods.append("UNKNOWN")
        # Truncate methods if too many
        unique_methods = unique_methods[:len(unique_urls)]
    
    return unique_urls, unique_methods

def _extract_urls_from_response(response_text):
    """Extract individual URLs from a response that may contain multiple URLs or HTTP methods."""
    urls, _ = _extract_urls_and_methods_from_response(response_text)
    return urls

def _normalize_url(url):
    """Normalize a URL for comparison: remove leading/trailing slashes, lowercase, etc."""
    url = url.strip().lower()
    if url.startswith("/"):
        url = url[1:]
    if url.endswith("/"):
        url = url[:-1]
    return url

def _split_url_parts(url):
    """Split a URL into parts, treating variables as placeholders."""
    url = _normalize_url(url)
    return [p if not (p.startswith("<") and p.endswith(">")) and not (p.startswith("{") and p.endswith("}")) else "<VAR>" for p in url.split("/")]

def _is_variable_part(part):
    return (part.startswith("<") and part.endswith(">")) or (part.startswith("{") and part.endswith("}"))

def _url_exact_match(gen_url, ref_url):
    """Check if two URLs match exactly, ignoring variable names but matching structure and variable positions."""
    gen_parts = _split_url_parts(gen_url)
    ref_parts = _split_url_parts(ref_url)
    if len(gen_parts) != len(ref_parts):
        return False
    for g, r in zip(gen_parts, ref_parts):
        if g == r:
            continue
        if _is_variable_part(g) and _is_variable_part(r):
            continue
        return False
    return True

def _url_partial_match(gen_url, ref_url):
    """Check if any part of the generated URL matches the reference URL (substring or partial path)."""
    gen_url_norm = _normalize_url(gen_url)
    ref_url_norm = _normalize_url(ref_url)
    return gen_url_norm in ref_url_norm or ref_url_norm in gen_url_norm or bool(set(gen_url_norm.split("/")) & set(ref_url_norm.split("/")))

class DistributedSpringValidator:
    def __init__(self, output_dir: str = "output", spring_data_dir: str = "SpringVaildationSet/spring"):
        # Check Docker environment first
        check_docker_environment()
        
        self.output_dir = Path(output_dir)
        self.spring_data_dir = Path(spring_data_dir)
        
        # Use the same directory as logs for results (output_dir is the log directory)
        self.results_dir = self.output_dir
        self.results_dir.mkdir(exist_ok=True)
        
        # Log results directory location
        abs_results_dir = os.path.abspath(self.results_dir)
        logger.info(f"📊 Results directory: {abs_results_dir}")
        logger.info(f"📈 Results will be saved to: {abs_results_dir}")
        logger.info(f"📄 Logs and JSON files will be in the same folder: {abs_results_dir}")
        
        # GPU setup
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        logger.info(f"Available GPUs: {self.num_gpus}")
        
        if self.num_gpus > 0:
            for i in range(self.num_gpus):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                logger.info(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
            
            # Log current GPU memory usage
            logger.info("Current GPU memory usage:")
            for i in range(self.num_gpus):
                torch.cuda.set_device(i)
                allocated = torch.cuda.memory_allocated(i) / 1e9
                cached = torch.cuda.memory_reserved(i) / 1e9
                logger.info(f"  GPU {i}: {allocated:.1f} GB allocated, {cached:.1f} GB cached")
        else:
            logger.error("❌ No GPUs detected! Make sure Docker has GPU access.")
            logger.error("   Use: docker run --gpus all ...")
            sys.exit(1)
        
        # Load all models
        self.models = self._load_all_models()
        logger.info(f"Loaded {len(self.models)} models")
        
        # Load Spring websites
        self.websites = self._load_spring_websites()
        logger.info(f"Loaded {len(self.websites)} Spring websites")
        
        # Model cache per GPU
        self.model_cache = {}
        self.gpu_locks = {i: threading.Lock() for i in range(self.num_gpus)}
        
    def _load_all_models(self) -> List[Dict]:
        """Load only the latest model from each model type"""
        import re
        from datetime import datetime
        
        # Success files to check for valid models
        SUCCESS_FILES = [
            "adapter_model.safetensors",
            "pytorch_model.bin", 
            "adapter_model.bin",
            "model.safetensors"
        ]
        
        # Map (base_model, model_type) -> (timestamp, model_info)
        latest_models = {}
        
        # Find all model directories
        for model_dir in self.output_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            model_name = model_dir.name
            
            # Check if model has success files
            has_success_file = False
            for success_file in SUCCESS_FILES:
                if (model_dir / success_file).exists():
                    has_success_file = True
                    break
            
            if not has_success_file:
                continue
            
            # Determine model type and base model
            if "seeddialog" in model_name:
                model_type = "seeddialog"
                parts = model_name.split("_")
                base_model = parts[1] if len(parts) >= 2 else "unknown"
            else:
                model_type = "normal"
                parts = model_name.split("_")
                base_model = parts[0] if len(parts) >= 1 else "unknown"
            
            # Extract timestamp
            timestamp = ""
            m = re.search(r'_(fixed|distributed)_(\d{8}_\d{6})', model_name)
            if m:
                timestamp = m.group(2)
            
            # Only keep the latest timestamp for each (base_model, model_type)
            key = (base_model, model_type)
            if key not in latest_models or timestamp > latest_models[key][0]:
                latest_models[key] = (timestamp, {
                    'name': model_name,
                    'path': str(model_dir),
                    'type': model_type,
                    'base_model': base_model,
                    'timestamp': timestamp
                })
        
        # Convert to list and sort by base model
        models = []
        for key, (timestamp, model_info) in latest_models.items():
            models.append(model_info)
            logger.info(f"Latest model for {key[0]} ({key[1]}): {model_info['name']} (timestamp: {timestamp})")
        
        # Sort by base model name for consistent ordering
        models.sort(key=lambda x: x['base_model'])
        
        return models
    
    def _load_spring_websites(self) -> List[Dict]:
        """Load Spring framework websites from JSON files"""
        websites = []
        
        for json_file in self.spring_data_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                routes = []
                for route_file in data.get("routeFiles", []):
                    file_path = route_file.get("filePath", "")
                    for route_data in route_file.get("routes", []):
                        routes.append({
                            'method': route_data.get("method", ""),
                            'path': route_data.get("path", ""),
                            'file_path': file_path
                        })
                
                if routes:  # Only include websites with routes
                    websites.append({
                        'repository': data.get("repository", ""),
                        'routes': routes
                    })
                    
            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")
                continue
        
        return websites
    
    def _load_model_on_gpu(self, model_info: Dict, gpu_id: int):
        """Load a model on a specific GPU"""
        try:
            with self.gpu_locks[gpu_id]:
                logger.info(f"Loading model {model_info['name']} on GPU {gpu_id}")
                
                # Set CUDA device
                torch.cuda.set_device(gpu_id)
                device = torch.device(f"cuda:{gpu_id}")
                
                # Load tokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_info['path'])
                
                # Load model with GPU-specific settings
                model = AutoModelForCausalLM.from_pretrained(
                    model_info['path'],
                    torch_dtype=torch.float16,
                    device_map={"": gpu_id},
                    trust_remote_code=True,
                    ignore_mismatched_sizes=True
                )
                
                # Set to evaluation mode
                model.eval()
                
                # Enable optimizations
                if hasattr(model, 'half'):
                    model = model.half()
                
                # Compile model for faster inference
                try:
                    model = torch.compile(model, mode="reduce-overhead")
                    logger.info(f"Model {model_info['name']} compiled on GPU {gpu_id}")
                except Exception as e:
                    logger.warning(f"Could not compile model {model_info['name']} on GPU {gpu_id}: {e}")
                
                return model, tokenizer
                
        except Exception as e:
            logger.error(f"Error loading model {model_info['name']} on GPU {gpu_id}: {e}")
            return None, None
    
    def _generate_urls_on_gpu(self, model, tokenizer, prompt: str, num_generations: int, 
                             batch_size: int = 8, gpu_id: int = 0, progress_tracker=None, 
                             model_name: str = "", website: str = "") -> List[str]:
        """Generate URLs on a specific GPU with batching and progress tracking"""
        try:
            with self.gpu_locks[gpu_id]:
                torch.cuda.set_device(gpu_id)
                device = torch.device(f"cuda:{gpu_id}")
                
                all_generated_urls = []
                completed_generations = 0
                
                # Process in batches
                for i in range(0, num_generations, batch_size):
                    batch_size_actual = min(batch_size, num_generations - i)
                    batch_prompts = [prompt] * batch_size_actual
                    
                    # Update progress
                    if progress_tracker:
                        progress_tracker.update_task_progress(completed_generations, num_generations, model_name, website)
                    
                    # Tokenize batch
                    inputs = tokenizer(
                        batch_prompts, 
                        return_tensors="pt", 
                        truncation=True, 
                        max_length=256,
                        padding=True
                    )
                    
                    # Move to GPU
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    # Generate
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=50,
                            temperature=0.7,
                            do_sample=True,
                            pad_token_id=tokenizer.eos_token_id,
                            use_cache=True,
                            repetition_penalty=1.1,
                            early_stopping=True
                        )
                    
                    # Decode batch
                    for j, output in enumerate(outputs):
                        response = tokenizer.decode(output, skip_special_tokens=True)
                        prompt_length = len(batch_prompts[j])
                        generated_text = response[prompt_length:].strip()
                        all_generated_urls.append(generated_text)
                        completed_generations += 1
                    
                    # Clear cache after each batch
                    torch.cuda.empty_cache()
                
                # Final progress update
                if progress_tracker:
                    progress_tracker.update_task_progress(num_generations, num_generations, model_name, website)
                
                return all_generated_urls
                
        except Exception as e:
            logger.error(f"Error generating URLs on GPU {gpu_id}: {e}")
            return [""] * num_generations
    
    def _generate_prompt(self, route: Dict) -> str:
        """Generate a prompt for URL generation"""
        return f"""Input:
{route['method']} {route['path']}

Output:"""
    
    def _process_validation_task(self, task: ValidationTask, progress_tracker=None) -> Optional[ValidationResult]:
        """Process a single validation task on a specific GPU"""
        try:
            # Load model on GPU if not cached
            cache_key = f"{task.model_info['name']}_gpu_{task.gpu_id}"
            if cache_key not in self.model_cache:
                model, tokenizer = self._load_model_on_gpu(task.model_info, task.gpu_id)
                if model is None or tokenizer is None:
                    return None
                self.model_cache[cache_key] = (model, tokenizer)
            else:
                model, tokenizer = self.model_cache[cache_key]
            
            # Log task details for debugging
            logger.info(f"🚀 GPU {task.gpu_id}: Starting task for model {task.model_info['name']}")
            logger.info(f"   📝 Input route: {task.route['method']} {task.route['path']}")
            logger.info(f"   📄 Source file: {task.route['file_path']}")
            logger.info(f"   🎯 Target generations: {task.num_generations}")
            
            # Generate URLs with progress tracking
            start_time = time.time()
            generated_responses = self._generate_urls_on_gpu(
                model, tokenizer, task.prompt, task.num_generations, 
                batch_size=8, gpu_id=task.gpu_id, progress_tracker=progress_tracker,
                model_name=task.model_info['name'], website=task.website['repository']
            )
            generation_time = time.time() - start_time
            
            # Log raw responses for debugging (first few)
            logger.info(f"   📤 Raw responses (first 3):")
            for i, response in enumerate(generated_responses[:3]):
                logger.info(f"      Response {i+1}: '{response[:200]}{'...' if len(response) > 200 else ''}'")
            
            # Extract individual URLs and methods from responses
            generated_urls = []
            generated_methods = []
            for response_idx, response in enumerate(generated_responses):
                extracted_urls, extracted_methods = _extract_urls_and_methods_from_response(response)
                generated_urls.extend(extracted_urls)
                generated_methods.extend(extracted_methods)
                
                # Log extraction details for first few responses
                if response_idx < 3:
                    logger.info(f"      Extraction {response_idx+1}: {len(extracted_urls)} URLs, {len(extracted_methods)} methods")
                    for url, method in zip(extracted_urls, extracted_methods):
                        logger.info(f"         → {method} {url}")
            
            urls_per_second = len(generated_urls) / generation_time if generation_time > 0 else 0
            
            logger.info(f"✅ GPU {task.gpu_id}: Generated {len(generated_responses)} responses, extracted {len(generated_urls)} URLs in {generation_time:.2f}s ({urls_per_second:.1f} URLs/s)")
            
            # Log summary of all extracted URLs with methods
            if generated_urls:
                logger.info(f"   📊 All extracted URL-method pairs:")
                for i, (url, method) in enumerate(zip(generated_urls, generated_methods)):
                    logger.info(f"      {i+1:2d}. {method} {url}")
            else:
                logger.warning(f"   ⚠️  No URLs extracted from any response!")
            
            return ValidationResult(
                website=task.website['repository'],
                route_method=task.route['method'],
                route_path=task.route['path'],
                route_file=task.route['file_path'],
                model_name=task.model_info['name'],
                model_type=task.model_info['type'],
                base_model=task.model_info['base_model'],
                prompt=task.prompt,
                generated_urls=generated_urls,
                generated_methods=generated_methods,
                generation_time=generation_time,
                urls_per_second=urls_per_second,
                gpu_id=task.gpu_id,
                timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            
        except Exception as e:
            logger.error(f"Error processing task on GPU {task.gpu_id}: {e}")
            return None
    
    def run_distributed_validation(self, num_websites: int = 10, num_routes_per_website: int = 1,
                                 num_generations: int = 50, max_models: int = 0,
                                 max_workers: int = 0, dynamic_generations: bool = True):
        """Run distributed validation across multiple GPUs"""
        
        if self.num_gpus == 0:
            logger.error("No GPUs available for distributed validation")
            return []
        
        # Limit models if specified
        if max_models > 0 and len(self.models) > max_models:
            self.models = self.models[:max_models]
            logger.info(f"Limited to {max_models} models for faster testing")
        else:
            logger.info(f"Using ALL {len(self.models)} models for comprehensive validation")
        
        # Set number of workers - ensure we have enough workers to utilize all GPUs
        if max_workers == 0:
            # Use more workers per GPU to ensure all GPUs are busy
            max_workers = min(self.num_gpus * 4, len(self.models) * 2)  # 4 workers per GPU, or 2 per model
        
        logger.info(f"Starting distributed validation:")
        logger.info(f"  Websites: {num_websites} (ALL websites)")
        logger.info(f"  Runs per website: 5 (each with random route selection)")
        logger.info(f"  Total runs: {num_websites * 5}")
        if dynamic_generations:
            logger.info(f"  Generations per route: Dynamic (website route count × 10)")
        else:
            logger.info(f"  Generations per route: Fixed ({num_generations})")
        logger.info(f"  Models: {len(self.models)}")
        logger.info(f"  GPUs: {self.num_gpus}")
        logger.info(f"  Max workers: {max_workers}")
        
        # Use ALL websites (not random sample)
        selected_websites = self.websites  # Use all websites
        
        # Create validation tasks with better GPU distribution
        tasks = []
        
        # Create a balanced distribution of models across GPUs
        models_per_gpu = len(self.models) // self.num_gpus
        remaining_models = len(self.models) % self.num_gpus
        
        # Distribute models evenly across GPUs
        gpu_model_assignments = {}
        model_index = 0
        
        for gpu_id in range(self.num_gpus):
            num_models_for_gpu = models_per_gpu + (1 if gpu_id < remaining_models else 0)
            gpu_model_assignments[gpu_id] = self.models[model_index:model_index + num_models_for_gpu]
            model_index += num_models_for_gpu
        
        # Log GPU distribution
        print("=" * 80)
        print("🖥️  GPU MODEL ASSIGNMENT")
        print("=" * 80)
        for gpu_id, models_for_gpu in gpu_model_assignments.items():
            print(f"GPU {gpu_id}: {len(models_for_gpu)} models")
            for model in models_for_gpu:
                print(f"  └─ {model['name']}")
        print("=" * 80)
        
        # Create tasks with balanced GPU distribution
        total_expected_generations = 0
        
        # Number of runs per website (5 runs as requested)
        runs_per_website = 5
        
        for website_idx, website in enumerate(selected_websites):
            print(f"\n🌐 PROCESSING WEBSITE {website_idx + 1}/{len(selected_websites)}: {website['repository']}")
            print(f"   📊 Total routes in website: {len(website['routes'])}")
            print(f"   🔄 Number of runs per website: {runs_per_website}")
            
            # Calculate dynamic generations based on website route count
            if dynamic_generations:
                website_generations = len(website['routes']) * 10  # Route count × 10
                print(f"   🎲 Dynamic generations per model: {website_generations} (route count × 10)")
            else:
                website_generations = num_generations
                print(f"   🎲 Fixed generations per model: {website_generations}")
            
            # Track selected routes for this website
            selected_routes_for_website = []
            
            # Run this website multiple times, each time selecting a different random route
            for run_num in range(runs_per_website):
                print(f"\n   🔄 RUN {run_num + 1}/{runs_per_website} for {website['repository']}")
                
                # Select a random route for this run
                if len(website['routes']) == 1:
                    selected_route = website['routes'][0]  # Only one route available
                    print(f"      🎯 Using the only available route: {selected_route['method']} {selected_route['path']}")
                else:
                    # Select a random route, ensuring it's different from previous runs if possible
                    available_routes = website['routes'].copy()
                    selected_route = random.choice(available_routes)
                    print(f"      🎲 Randomly selected route: {selected_route['method']} {selected_route['path']}")
                    print(f"      📄 File: {selected_route['file_path']}")
                
                # Track the selected route
                selected_routes_for_website.append({
                    'run': run_num + 1,
                    'method': selected_route['method'],
                    'path': selected_route['path'],
                    'file': selected_route['file_path']
                })
                
                prompt = self._generate_prompt(selected_route)
                
                # Log route details for debugging
                print(f"      🎲 Generations per model: {website_generations}")
                print(f"      🤖 Total models testing this route: {len(self.models)}")
                print(f"      📊 Total generations for this route: {website_generations * len(self.models):,}")
                print(f"      📝 Prompt: '{prompt[:100]}...'")  # Show first 100 chars of prompt
                
                # Distribute models across GPUs using the balanced assignment
                for gpu_id, models_for_gpu in gpu_model_assignments.items():
                    for model_info in models_for_gpu:
                        task = ValidationTask(
                            website=website,
                            route=selected_route,
                            model_info=model_info,
                            prompt=prompt,
                            num_generations=website_generations,
                            gpu_id=gpu_id
                        )
                        tasks.append(task)
                
                # Calculate website-specific totals for this run
                total_generations_for_website_run = website_generations * len(self.models)
                total_expected_generations += total_generations_for_website_run
                print(f"      📈 Generations for this run: {total_generations_for_website_run:,}")
            
            # Show website summary with selected routes
            total_generations_for_website = runs_per_website * website_generations * len(self.models)
            print(f"   📊 Total generations for this website ({runs_per_website} runs): {total_generations_for_website:,}")
            print(f"   🤖 Models testing this website: {len(self.models)}")
            
            # Log the 5 selected routes for this website
            print(f"\n   📋 SELECTED ROUTES FOR {website['repository']}:")
            print(f"   {'='*60}")
            for route_info in selected_routes_for_website:
                print(f"   Run {route_info['run']}: {route_info['method']} {route_info['path']} ({route_info['file']})")
            
            # Calculate route diversity
            unique_routes = set()
            route_counts = {}
            for route_info in selected_routes_for_website:
                route_key = f"{route_info['method']} {route_info['path']}"
                unique_routes.add(route_key)
                route_counts[route_key] = route_counts.get(route_key, 0) + 1
            
            print(f"   📈 Route diversity: {len(unique_routes)}/{runs_per_website} unique routes ({len(unique_routes)/runs_per_website*100:.1f}%)")
            if len(unique_routes) < runs_per_website:
                print(f"   🔄 Repeated routes:")
                for route_key, count in route_counts.items():
                    if count > 1:
                        print(f"      {route_key}: {count} times")
            print(f"   {'='*60}")
            
            # Log to file as well
            logger.info(f"🌐 Website {website_idx + 1}/{len(selected_websites)}: {website['repository']}")
            logger.info(f"   📊 Total routes available: {len(website['routes'])}")
            logger.info(f"   🔄 Runs per website: {runs_per_website}")
            logger.info(f"   📋 Selected routes:")
            for route_info in selected_routes_for_website:
                logger.info(f"      Run {route_info['run']}: {route_info['method']} {route_info['path']} ({route_info['file']})")
            logger.info(f"   📈 Route diversity: {len(unique_routes)}/{runs_per_website} unique routes ({len(unique_routes)/runs_per_website*100:.1f}%)")
            logger.info(f"   📊 Total generations: {total_generations_for_website:,}")
        
        logger.info(f"  Total expected generations: {total_expected_generations:,}")
        
        logger.info(f"Created {len(tasks)} validation tasks")
        
        # Log summary of all routes being processed
        logger.info("📋 Summary of routes being processed:")
        route_summary = {}
        website_summary = {}  # Track per-website totals
        
        # Create a comprehensive summary of all selected routes
        print(f"\n{'='*80}")
        print("📋 COMPREHENSIVE ROUTE SELECTION SUMMARY")
        print("=" * 80)
        logger.info("📋 COMPREHENSIVE ROUTE SELECTION SUMMARY")
        logger.info("=" * 80)
        
        for task in tasks:
            route_key = f"{task.route['method']} {task.route['path']}"
            website_name = task.website['repository']
            
            # Track route-level summary
            if route_key not in route_summary:
                route_summary[route_key] = {
                    'file': task.route['file_path'],
                    'website': website_name,
                    'models': set(),
                    'generations': 0
                }
            route_summary[route_key]['models'].add(task.model_info['name'])
            route_summary[route_key]['generations'] += task.num_generations
            
            # Track website-level summary
            if website_name not in website_summary:
                website_summary[website_name] = {
                    'total_routes': len([t for t in tasks if t.website['repository'] == website_name]),
                    'unique_routes': set(),
                    'models': set(),
                    'total_generations': 0
                }
            website_summary[website_name]['unique_routes'].add(route_key)
            website_summary[website_name]['models'].add(task.model_info['name'])
            website_summary[website_name]['total_generations'] += task.num_generations
        
        # Show route-level summary
        for i, (route, info) in enumerate(route_summary.items(), 1):
            logger.info(f"   {i}. {route}")
            logger.info(f"      File: {info['file']}")
            logger.info(f"      Website: {info['website']}")
            logger.info(f"      Models: {len(info['models'])} models")
            logger.info(f"      Generations per route: {info['generations']:,}")
        
        logger.info("")
        
        # Show website-level summary
        logger.info("🌐 Website-level summary:")
        for website_name, info in website_summary.items():
            total_routes_in_website = len([w for w in self.websites if w['repository'] == website_name][0]['routes'])
            routes_being_tested = len(info['unique_routes'])
            runs_per_website = 5
            logger.info(f"   🌐 {website_name}:")
            logger.info(f"      📊 Total routes in website: {total_routes_in_website}")
            logger.info(f"      🔄 Runs per website: {runs_per_website}")
            logger.info(f"      🎯 Unique routes tested: {routes_being_tested}")
            logger.info(f"      🤖 Models: {len(info['models'])} models")
            logger.info(f"      📈 Total generations: {info['total_generations']:,}")
            logger.info(f"      📊 Generations per run: {info['total_generations'] // (runs_per_website * len(info['models'])):,}")
            logger.info(f"      🎲 Generations per model per run: {info['total_generations'] // (runs_per_website * len(info['models'])):,}")
        
        logger.info("")
        
        # Final route selection summary
        print(f"\n{'='*80}")
        print("🎯 FINAL ROUTE SELECTION SUMMARY")
        print("=" * 80)
        logger.info("🎯 FINAL ROUTE SELECTION SUMMARY")
        logger.info("=" * 80)
        
        # Group tasks by website to show route selection summary
        website_route_summary = {}
        for task in tasks:
            website_name = task.website['repository']
            route_key = f"{task.route['method']} {task.route['path']}"
            
            if website_name not in website_route_summary:
                website_route_summary[website_name] = {
                    'routes': set(),
                    'route_details': [],
                    'total_runs': 0
                }
            
            website_route_summary[website_name]['routes'].add(route_key)
            website_route_summary[website_name]['route_details'].append({
                'method': task.route['method'],
                'path': task.route['path'],
                'file': task.route['file_path']
            })
            website_route_summary[website_name]['total_runs'] += 1
        
        # Display final summary
        for website_name, summary in website_route_summary.items():
            print(f"\n🌐 {website_name}:")
            logger.info(f"🌐 {website_name}:")
            
            # Count unique routes
            unique_routes = len(summary['routes'])
            total_runs = summary['total_runs'] // len(self.models)  # Divide by number of models
            
            print(f"   📊 Total runs: {total_runs}")
            print(f"   🎯 Unique routes selected: {unique_routes}")
            print(f"   📈 Route diversity: {unique_routes}/{total_runs} ({unique_routes/total_runs*100:.1f}%)")
            
            logger.info(f"   📊 Total runs: {total_runs}")
            logger.info(f"   🎯 Unique routes selected: {unique_routes}")
            logger.info(f"   📈 Route diversity: {unique_routes}/{total_runs} ({unique_routes/total_runs*100:.1f}%)")
            
            # Show selected routes
            print(f"   📋 Selected routes:")
            logger.info(f"   📋 Selected routes:")
            
            # Count route occurrences
            route_counts = {}
            for route_detail in summary['route_details']:
                route_key = f"{route_detail['method']} {route_detail['path']}"
                route_counts[route_key] = route_counts.get(route_key, 0) + 1
            
            for route_key, count in sorted(route_counts.items()):
                runs_for_route = count // len(self.models)  # Divide by number of models
                print(f"      {route_key}: {runs_for_route} runs")
                logger.info(f"      {route_key}: {runs_for_route} runs")
        
        print(f"\n{'='*80}")
        logger.info("=" * 80)
        
        # Initialize progress tracker
        total_tasks = len(tasks)
        total_websites = len(selected_websites)
        total_models = len(self.models)
        
        print(f"📊 PROGRESS TRACKING INITIALIZED")
        print(f"   🎯 Total tasks: {total_tasks}")
        print(f"   🌐 Total websites: {total_websites}")
        print(f"   🤖 Total models: {total_models}")
        print(f"   🖥️  GPUs: {self.num_gpus}")
        print(f"   ⚡ Progress bars: {'Enabled' if TQDM_AVAILABLE else 'Disabled'}")
        print("=" * 80)
        
        progress_tracker = ProgressTracker(total_tasks, total_websites, total_models)
        
        # Process tasks in parallel
        results = []
        gpu_utilization = {i: 0 for i in range(self.num_gpus)}
        website_progress = {website['repository']: 0 for website in selected_websites}
        model_website_progress = {}  # Track model-website combinations
        
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks with progress tracker
                future_to_task = {executor.submit(self._process_validation_task, task, progress_tracker): task for task in tasks}
            
            # Collect results as they complete
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                    if result is not None:
                        results.append(result)
                        gpu_utilization[result.gpu_id] += 1
                        website_progress[result.website] += 1
                        
                        # Track model-website progress
                        model_website_key = f"{result.model_name}_{result.website}"
                        if model_website_key not in model_website_progress:
                            model_website_progress[model_website_key] = 0
                        model_website_progress[model_website_key] += 1
                        
                        # Calculate website-specific progress
                        website_tasks = sum(1 for t in tasks if t.website['repository'] == result.website)
                        website_completed = website_progress[result.website]
                        website_percentage = (website_completed / website_tasks) * 100
                        
                        # Show detailed completion info
                        print(f"\n🎉 TASK COMPLETED:")
                        print(f"   🤖 Model: {result.model_name}")
                        print(f"   🌐 Website: {result.website}")
                        print(f"   🎯 Route: {result.route_method} {result.route_path}")
                        print(f"   🖥️  GPU: {result.gpu_id}")
                        print(f"   📊 Generated URLs: {len(result.generated_urls)}")
                        print(f"   ⚡ Performance: {result.urls_per_second:.1f} URLs/s")
                        print(f"   📈 Website Progress: {website_completed}/{website_tasks} tasks ({website_percentage:.1f}%)")
                        print(f"   🔄 Model-Website Runs: {model_website_progress[model_website_key]}")
                        
                        # Show sample generated URLs
                        if result.generated_urls:
                            print(f"   📝 Sample Generated URLs:")
                            for i, (url, method) in enumerate(zip(result.generated_urls[:5], result.generated_methods[:5])):
                                print(f"      {i+1}. {method} {url}")
                            if len(result.generated_urls) > 5:
                                print(f"      ... and {len(result.generated_urls) - 5} more")
                        
                        # Update progress tracker
                        progress_tracker.complete_task(result)
                        
                        logger.info(f"🎉 Completed task: {result.model_name} on GPU {result.gpu_id}")
                        logger.info(f"   📈 GPU {result.gpu_id} total tasks: {gpu_utilization[result.gpu_id]}")
                        logger.info(f"   📊 Results: {len(result.generated_urls)} URLs, {result.urls_per_second:.1f} URLs/s")
                        logger.info(f"   🎯 Route: {result.route_method} {result.route_path}")
                        logger.info(f"   🌐 Website: {result.website} ({website_completed}/{website_tasks} tasks, {website_percentage:.1f}%)")
                        
                        self._save_run_progress(result, len(results), len(tasks)) # Save progress immediately
                        
                        # Log where files are saved (same folder as logs)
                        website_model_folder = self.results_dir / f"{result.website.replace('/', '_')}_{result.model_name}"
                        print(f"   💾 Complete run data saved to: {os.path.abspath(website_model_folder)}")
                        logger.info(f"   💾 Complete run data saved to: {os.path.abspath(website_model_folder)}")
                        logger.info(f"   📄 Same folder as logs: {os.path.abspath(self.results_dir)}")
                except Exception as e:
                    logger.error(f"Task failed: {e}")
        except Exception as e:
            logger.error(f"Error in task processing: {e}")
        finally:
            # Close progress tracker
            progress_tracker.close()
        
        # Log final GPU utilization
        print("\n" + "=" * 80)
        print("🖥️  FINAL GPU UTILIZATION")
        print("=" * 80)
        for gpu_id, task_count in gpu_utilization.items():
            print(f"GPU {gpu_id}: {task_count} tasks completed")
        print("=" * 80)
        
        # Log website completion summary
        print("\n" + "=" * 80)
        print("🌐 WEBSITE COMPLETION SUMMARY")
        print("=" * 80)
        for website_name, completed_tasks in website_progress.items():
            total_website_tasks = sum(1 for t in tasks if t.website['repository'] == website_name)
            percentage = (completed_tasks / total_website_tasks) * 100
            print(f"{website_name}: {completed_tasks}/{total_website_tasks} tasks ({percentage:.1f}%)")
        print("=" * 80)
        
        # Log model-website completion summary
        print("\n" + "=" * 80)
        print("🤖 MODEL-WEBSITE COMPLETION SUMMARY")
        print("=" * 80)
        for model_name in set(task.model_info['name'] for task in tasks):
            print(f"\n{model_name}:")
            for website_name in set(task.website['repository'] for task in tasks):
                model_website_key = f"{model_name}_{website_name}"
                runs = model_website_progress.get(model_website_key, 0)
                total_routes = len([t for t in tasks if t.model_info['name'] == model_name and t.website['repository'] == website_name])
                print(f"  {website_name}: {runs}/{total_routes} routes completed")
        print("=" * 80)
        
        # Calculate and log comprehensive statistics
        self._log_comprehensive_statistics(results)
        
        # Save results
        self._save_distributed_results(results)
        logger.info(f"Distributed validation completed with {len(results)} results")
        
        return results
    
    def _save_distributed_results(self, results: List[ValidationResult]):
        """Save distributed validation results"""
        if not results:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        
        # Convert to dict format for JSON serialization
        results_dict = []
        for result in results:
            results_dict.append({
                'website': result.website,
                'route_method': result.route_method,
                'route_path': result.route_path,
                'route_file': result.route_file,
                'model_name': result.model_name,
                'model_type': result.model_type,
                'base_model': result.base_model,
                'prompt': result.prompt,
                'generated_urls': result.generated_urls,
                'generated_methods': result.generated_methods,
                'generation_time': result.generation_time,
                'urls_per_second': result.urls_per_second,
                'gpu_id': result.gpu_id,
                'timestamp': result.timestamp
            })
        
        # Save detailed results
        detailed_file = self.results_dir / f"distributed_spring_validation_{timestamp}.json"
        detailed_file_abs = os.path.abspath(detailed_file)
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        # Create summary
        summary_data = []
        for result in results:
            summary_data.append({
                'website': result.website,
                'route_method': result.route_method,
                'route_path': result.route_path,
                'model_name': result.model_name,
                'model_type': result.model_type,
                'base_model': result.base_model,
                'gpu_id': result.gpu_id,
                'num_generations': len(result.generated_urls),
                'unique_urls': len(set(result.generated_urls)),
                'empty_responses': sum(1 for url in result.generated_urls if not url.strip()),
                'avg_url_length': sum(len(url) for url in result.generated_urls) / len(result.generated_urls) if result.generated_urls else 0,
                'generation_time': result.generation_time,
                'urls_per_second': result.urls_per_second
            })
        
        df = pd.DataFrame(summary_data)
        summary_file = self.results_dir / f"distributed_spring_validation_summary_{timestamp}.csv"
        summary_file_abs = os.path.abspath(summary_file)
        df.to_csv(summary_file, index=False)
        
        # Performance summary
        if summary_data:
            avg_urls_per_second = df['urls_per_second'].mean()
            total_time = df['generation_time'].sum()
            total_gpus_used = df['gpu_id'].nunique()
            
            logger.info(f"Distributed Performance Summary:")
            logger.info(f"  GPUs used: {total_gpus_used}")
            logger.info(f"  Average generation speed: {avg_urls_per_second:.1f} URLs/second")
            logger.info(f"  Total generation time: {total_time:.2f} seconds")
            logger.info(f"  Total URLs generated: {len(results) * len(results[0].generated_urls)}")
        
        # Log file locations prominently
        print("=" * 80)
        print("📁 RESULTS FILES SAVED")
        print("=" * 80)
        print(f"📄 Detailed Results: {detailed_file_abs}")
        print(f"📊 Summary Results: {summary_file_abs}")
        print(f"📂 Results Directory: {os.path.abspath(self.results_dir)}")
        print("=" * 80)
        
        logger.info(f"💾 Results saved:")
        logger.info(f"  📄 Detailed: {detailed_file_abs}")
        logger.info(f"  📊 Summary: {summary_file_abs}")
        logger.info(f"  📂 Directory: {os.path.abspath(self.results_dir)}")

    def _save_run_progress(self, result: ValidationResult, run_number: int, total_runs: int):
        """Save individual run progress immediately for real-time monitoring"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        
        # Create website-model subfolder for organized storage (same folder as logs)
        website_model_folder = self.results_dir / f"{result.website.replace('/', '_')}_{result.model_name}"
        website_model_folder.mkdir(exist_ok=True)
        
        # Create progress directory for summary files
        progress_dir = self.results_dir / "progress"
        progress_dir.mkdir(exist_ok=True)
        
        # Enhanced run data with complete information
        enhanced_run_data = {
            # Basic run information
            'run_number': run_number,
            'total_runs': total_runs,
            'progress_percentage': (run_number / total_runs) * 100,
            'timestamp': timestamp,
            'website': result.website,
            'route_method': result.route_method,
            'route_path': result.route_path,
            'route_file': result.route_file,
            'model_name': result.model_name,
            'model_type': result.model_type,
            'base_model': result.base_model,
            'gpu_id': result.gpu_id,
            
            # Timing information
            'generation_time': result.generation_time,
            'urls_per_second': result.urls_per_second,
            
            # Complete results (not just preview)
            'num_generations': len(result.generated_urls),
            'unique_urls': len(set(result.generated_urls)),
            'generated_urls': result.generated_urls,  # All URLs
            'generated_methods': result.generated_methods,  # All methods
            'prompt': result.prompt,  # The actual prompt used
            
            # File metadata
            'file_path': str(website_model_folder / f"run_{run_number:06d}_{timestamp}.json")
        }
        
        # Save complete run data to website-model subfolder
        run_file = website_model_folder / f"run_{run_number:06d}_{timestamp}.json"
        with open(run_file, 'w', encoding='utf-8') as f:
            json.dump(enhanced_run_data, f, indent=2, ensure_ascii=False)
        
        # Also save simplified version for progress tracking
        simple_run_data = {
            'run_number': run_number,
            'total_runs': total_runs,
            'progress_percentage': (run_number / total_runs) * 100,
            'timestamp': timestamp,
            'website': result.website,
            'route_method': result.route_method,
            'route_path': result.route_path,
            'model_name': result.model_name,
            'model_type': result.model_type,
            'base_model': result.base_model,
            'gpu_id': result.gpu_id,
            'num_generations': len(result.generated_urls),
            'unique_urls': len(set(result.generated_urls)),
            'generation_time': result.generation_time,
            'urls_per_second': result.urls_per_second,
            'generated_urls': result.generated_urls[:10],  # First 10 URLs for preview
            'generated_methods': result.generated_methods[:10]  # First 10 methods for preview
        }
        
        # Save to progress file
        progress_file = progress_dir / f"run_{run_number:06d}_{result.model_name}_{timestamp}.json"
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(simple_run_data, f, indent=2, ensure_ascii=False)
        
        # Update progress summary
        progress_summary_file = progress_dir / "progress_summary.json"
        try:
            with open(progress_summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
        except FileNotFoundError:
            summary = {
                'start_time': datetime.now().isoformat(),
                'total_runs': total_runs,
                'completed_runs': 0,
                'runs': [],
                'model_stats': {},
                'gpu_stats': {},
                'website_stats': {}
            }
        
        # Update summary
        summary['completed_runs'] = run_number
        summary['last_update'] = timestamp
        summary['runs'].append({
            'run_number': run_number,
            'model_name': result.model_name,
            'website': result.website,
            'route': f"{result.route_method} {result.route_path}",
            'gpu_id': result.gpu_id,
            'urls_per_second': result.urls_per_second,
            'generations': len(result.generated_urls),
            'timestamp': timestamp
        })
        
        # Update model statistics
        if result.model_name not in summary['model_stats']:
            summary['model_stats'][result.model_name] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'websites': set(),
                'routes': set()
            }
        
        model_stats = summary['model_stats'][result.model_name]
        model_stats['runs'] += 1
        model_stats['total_urls'] += len(result.generated_urls)
        model_stats['total_time'] += result.generation_time
        model_stats['avg_urls_per_second'] = model_stats['total_urls'] / model_stats['total_time']
        model_stats['websites'].add(result.website)
        model_stats['routes'].add(f"{result.route_method} {result.route_path}")
        
        # Update GPU statistics
        gpu_key = f"gpu_{result.gpu_id}"
        if gpu_key not in summary['gpu_stats']:
            summary['gpu_stats'][gpu_key] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'models': set(),
                'websites': set()
            }
        
        gpu_stats = summary['gpu_stats'][gpu_key]
        gpu_stats['runs'] += 1
        gpu_stats['total_urls'] += len(result.generated_urls)
        gpu_stats['total_time'] += result.generation_time
        gpu_stats['avg_urls_per_second'] = gpu_stats['total_urls'] / gpu_stats['total_time']
        gpu_stats['models'].add(result.model_name)
        gpu_stats['websites'].add(result.website)
        
        # Update website statistics
        if result.website not in summary['website_stats']:
            summary['website_stats'][result.website] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'models': set(),
                'routes': set(),
                'total_generations': 0
            }
        
        website_stats = summary['website_stats'][result.website]
        website_stats['runs'] += 1
        website_stats['total_urls'] += len(result.generated_urls)
        website_stats['total_time'] += result.generation_time
        website_stats['avg_urls_per_second'] = website_stats['total_urls'] / website_stats['total_time']
        website_stats['models'].add(result.model_name)
        website_stats['routes'].add(f"{result.route_method} {result.route_path}")
        website_stats['total_generations'] += len(result.generated_urls)
        
        # Save updated summary
        with open(progress_summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        # Log progress
        logger.info(f"✅ Run {run_number}/{total_runs} ({run_number/total_runs*100:.1f}%) completed:")
        logger.info(f"   🤖 Model: {result.model_name}")
        logger.info(f"   🌐 Website: {result.website}")
        logger.info(f"   🎯 Route: {result.route_method} {result.route_path}")
        logger.info(f"   🖥️  GPU: {result.gpu_id}")
        logger.info(f"   📊 Performance: {result.urls_per_second:.1f} URLs/s")
        logger.info(f"   💾 Complete JSON saved: {os.path.abspath(run_file)}")
        logger.info(f"   📄 Progress summary: {os.path.abspath(progress_file)}")
        
        # Print progress to console
        print(f"🎯 Progress: {run_number}/{total_runs} ({run_number/total_runs*100:.1f}%) - {result.model_name} on {result.website} - {result.urls_per_second:.1f} URLs/s")
        print(f"   💾 JSON saved: {os.path.basename(run_file)}")

    def _log_comprehensive_statistics(self, results: List[ValidationResult]):
        """Log comprehensive statistics after validation completion"""
        if not results:
            logger.warning("No results to analyze")
            return
        
        # Calculate overall statistics
        total_results = len(results)
        total_urls_generated = sum(len(r.generated_urls) for r in results)
        total_generation_time = sum(r.generation_time for r in results)
        avg_urls_per_second = sum(r.urls_per_second for r in results) / total_results if total_results > 0 else 0
        
        # Statistics by model
        model_stats = {}
        for result in results:
            model_name = result.model_name
            if model_name not in model_stats:
                model_stats[model_name] = {
                    'count': 0,
                    'total_urls': 0,
                    'total_time': 0,
                    'avg_urls_per_second': 0,
                    'gpu_usage': set(),
                    'websites': set(),
                    'routes': set()
                }
            
            model_stats[model_name]['count'] += 1
            model_stats[model_name]['total_urls'] += len(result.generated_urls)
            model_stats[model_name]['total_time'] += result.generation_time
            model_stats[model_name]['gpu_usage'].add(result.gpu_id)
            model_stats[model_name]['websites'].add(result.website)
            model_stats[model_name]['routes'].add(f"{result.route_method} {result.route_path}")
        
        # Calculate averages for each model
        for model_name, stats in model_stats.items():
            stats['avg_urls_per_second'] = stats['total_urls'] / stats['total_time'] if stats['total_time'] > 0 else 0
        
        # Statistics by GPU
        gpu_stats = {}
        for result in results:
            gpu_id = result.gpu_id
            if gpu_id not in gpu_stats:
                gpu_stats[gpu_id] = {
                    'count': 0,
                    'total_urls': 0,
                    'total_time': 0,
                    'models': set(),
                    'avg_urls_per_second': 0
                }
            
            gpu_stats[gpu_id]['count'] += 1
            gpu_stats[gpu_id]['total_urls'] += len(result.generated_urls)
            gpu_stats[gpu_id]['total_time'] += result.generation_time
            gpu_stats[gpu_id]['models'].add(result.model_name)
        
        # Calculate averages for each GPU
        for gpu_id, stats in gpu_stats.items():
            stats['avg_urls_per_second'] = stats['total_urls'] / stats['total_time'] if stats['total_time'] > 0 else 0
        
        # Statistics by website
        website_stats = {}
        for result in results:
            website = result.website
            if website not in website_stats:
                website_stats[website] = {
                    'count': 0,
                    'total_urls': 0,
                    'total_time': 0,
                    'models': set(),
                    'routes': set(),
                    'avg_urls_per_second': 0
                }
            
            website_stats[website]['count'] += 1
            website_stats[website]['total_urls'] += len(result.generated_urls)
            website_stats[website]['total_time'] += result.generation_time
            website_stats[website]['models'].add(result.model_name)
            website_stats[website]['routes'].add(f"{result.route_method} {result.route_path}")
        
        # Calculate averages for each website
        for website, stats in website_stats.items():
            stats['avg_urls_per_second'] = stats['total_urls'] / stats['total_time'] if stats['total_time'] > 0 else 0
        
        # Log comprehensive statistics
        print("=" * 80)
        print("📊 COMPREHENSIVE VALIDATION STATISTICS")
        print("=" * 80)
        
        # Overall statistics
        print(f"🎯 OVERALL STATISTICS:")
        print(f"   Total Results: {total_results}")
        print(f"   Total URLs Generated: {total_urls_generated}")
        print(f"   Total Generation Time: {total_generation_time:.2f} seconds")
        print(f"   Average URLs/Second: {avg_urls_per_second:.2f}")
        print(f"   Unique Models: {len(model_stats)}")
        print(f"   Unique Websites: {len(website_stats)}")
        print(f"   GPUs Used: {len(gpu_stats)}")
        
        # Model statistics
        print(f"\n🤖 MODEL STATISTICS:")
        for model_name, stats in sorted(model_stats.items()):
            print(f"   {model_name}:")
            print(f"     Results: {stats['count']}")
            print(f"     URLs Generated: {stats['total_urls']}")
            print(f"     Generation Time: {stats['total_time']:.2f}s")
            print(f"     URLs/Second: {stats['avg_urls_per_second']:.2f}")
            print(f"     GPUs Used: {len(stats['gpu_usage'])} ({', '.join(map(str, stats['gpu_usage']))})")
            print(f"     Websites: {len(stats['websites'])}")
            print(f"     Routes: {len(stats['routes'])}")
        
        # GPU statistics
        print(f"\n🖥️  GPU STATISTICS:")
        for gpu_id, stats in sorted(gpu_stats.items()):
            print(f"   GPU {gpu_id}:")
            print(f"     Results: {stats['count']}")
            print(f"     URLs Generated: {stats['total_urls']}")
            print(f"     Generation Time: {stats['total_time']:.2f}s")
            print(f"     URLs/Second: {stats['avg_urls_per_second']:.2f}")
            print(f"     Models: {len(stats['models'])} ({', '.join(sorted(stats['models']))})")
        
        # Website statistics
        print(f"\n🌐 WEBSITE STATISTICS:")
        for website, stats in sorted(website_stats.items()):
            print(f"   {website}:")
            print(f"     Results: {stats['count']}")
            print(f"     URLs Generated: {stats['total_urls']}")
            print(f"     Generation Time: {stats['total_time']:.2f}s")
            print(f"     URLs/Second: {stats['avg_urls_per_second']:.2f}")
            print(f"     Models: {len(stats['models'])}")
            print(f"     Routes: {len(stats['routes'])}")
        
        print("=" * 80)
        
        # Log to file as well
        logger.info("📊 COMPREHENSIVE VALIDATION STATISTICS")
        logger.info(f"🎯 OVERALL: {total_results} results, {total_urls_generated} URLs, {total_generation_time:.2f}s, {avg_urls_per_second:.2f} URLs/s")
        logger.info(f"🤖 MODELS: {len(model_stats)} unique models processed")
        logger.info(f"🌐 WEBSITES: {len(website_stats)} unique websites processed")
        logger.info(f"🖥️  GPUS: {len(gpu_stats)} GPUs utilized")
        
        # Save statistics to file
        stats_data = {
            'timestamp': datetime.now().isoformat(),
            'overall': {
                'total_results': total_results,
                'total_urls_generated': total_urls_generated,
                'total_generation_time': total_generation_time,
                'avg_urls_per_second': avg_urls_per_second,
                'unique_models': len(model_stats),
                'unique_websites': len(website_stats),
                'gpus_used': len(gpu_stats)
            },
            'models': {
                model_name: {
                    'count': stats['count'],
                    'total_urls': stats['total_urls'],
                    'total_time': stats['total_time'],
                    'avg_urls_per_second': stats['avg_urls_per_second'],
                    'gpus_used': list(stats['gpu_usage']),
                    'websites': list(stats['websites']),
                    'routes': list(stats['routes'])
                }
                for model_name, stats in model_stats.items()
            },
            'gpus': {
                f"gpu_{gpu_id}": {
                    'count': stats['count'],
                    'total_urls': stats['total_urls'],
                    'total_time': stats['total_time'],
                    'avg_urls_per_second': stats['avg_urls_per_second'],
                    'models': list(stats['models'])
                }
                for gpu_id, stats in gpu_stats.items()
            },
            'websites': {
                website: {
                    'count': stats['count'],
                    'total_urls': stats['total_urls'],
                    'total_time': stats['total_time'],
                    'avg_urls_per_second': stats['avg_urls_per_second'],
                    'models': list(stats['models']),
                    'routes': list(stats['routes'])
                }
                for website, stats in website_stats.items()
            }
        }
        
        # Save statistics to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stats_file = self.results_dir / f"validation_statistics_{timestamp}.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📈 Statistics saved to: {os.path.abspath(stats_file)}")

    def _log_generative_coverage_statistics(self, results: List[Dict], execution_folder: Path):
        """Log comprehensive statistics for generative coverage validation"""
        if not results:
            logger.warning("[Coverage] No results to analyze")
            return
        
        # Calculate overall statistics
        total_runs = len(results)
        total_websites = len(set(r['website'] for r in results))
        total_models = len(set(r['model_name'] for r in results))
        
        # Coverage statistics
        avg_coverage = sum(r['coverage'] for r in results) / total_runs
        runs_with_full_coverage = sum(1 for r in results if r['reached_full_coverage'])
        success_rate = runs_with_full_coverage / total_runs
        
        # Performance statistics
        total_generated = sum(r['total_generated'] for r in results)
        total_loops = sum(r['loops'] for r in results)
        avg_loops = total_loops / total_runs
        avg_generated = total_generated / total_runs
        
        # Match statistics
        total_exact_matches = sum(len(r['matched_urls']) for r in results)
        total_partial_matches = sum(len(r['partial_matched_urls']) for r in results)
        total_false_urls = sum(len(r['false_urls']) for r in results)
        
        exact_match_ratio = total_exact_matches / total_generated if total_generated > 0 else 0
        partial_match_ratio = total_partial_matches / total_generated if total_generated > 0 else 0
        false_url_ratio = total_false_urls / total_generated if total_generated > 0 else 0
        
        # Statistics by model
        model_stats = {}
        for result in results:
            model_name = result['model_name']
            if model_name not in model_stats:
                model_stats[model_name] = {
                    'runs': 0,
                    'total_coverage': 0,
                    'full_coverage_runs': 0,
                    'total_generated': 0,
                    'total_loops': 0,
                    'total_exact_matches': 0,
                    'total_partial_matches': 0,
                    'total_false_urls': 0,
                    'websites': set()
                }
            
            model_stats[model_name]['runs'] += 1
            model_stats[model_name]['total_coverage'] += result['coverage']
            model_stats[model_name]['full_coverage_runs'] += 1 if result['reached_full_coverage'] else 0
            model_stats[model_name]['total_generated'] += result['total_generated']
            model_stats[model_name]['total_loops'] += result['loops']
            model_stats[model_name]['total_exact_matches'] += len(result['matched_urls'])
            model_stats[model_name]['total_partial_matches'] += len(result['partial_matched_urls'])
            model_stats[model_name]['total_false_urls'] += len(result['false_urls'])
            model_stats[model_name]['websites'].add(result['website'])
        
        # Calculate averages for each model
        for model_name, stats in model_stats.items():
            stats['avg_coverage'] = stats['total_coverage'] / stats['runs']
            stats['success_rate'] = stats['full_coverage_runs'] / stats['runs']
            stats['avg_loops'] = stats['total_loops'] / stats['runs']
            stats['avg_generated'] = stats['total_generated'] / stats['runs']
            stats['exact_match_ratio'] = stats['total_exact_matches'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
            stats['partial_match_ratio'] = stats['total_partial_matches'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
            stats['false_url_ratio'] = stats['total_false_urls'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
        
        # Statistics by website
        website_stats = {}
        for result in results:
            website = result['website']
            if website not in website_stats:
                website_stats[website] = {
                    'runs': 0,
                    'total_coverage': 0,
                    'full_coverage_runs': 0,
                    'total_generated': 0,
                    'total_loops': 0,
                    'total_exact_matches': 0,
                    'total_partial_matches': 0,
                    'total_false_urls': 0,
                    'models': set()
                }
            
            website_stats[website]['runs'] += 1
            website_stats[website]['total_coverage'] += result['coverage']
            website_stats[website]['full_coverage_runs'] += 1 if result['reached_full_coverage'] else 0
            website_stats[website]['total_generated'] += result['total_generated']
            website_stats[website]['total_loops'] += result['loops']
            website_stats[website]['total_exact_matches'] += len(result['matched_urls'])
            website_stats[website]['total_partial_matches'] += len(result['partial_matched_urls'])
            website_stats[website]['total_false_urls'] += len(result['false_urls'])
            website_stats[website]['models'].add(result['model_name'])
        
        # Calculate averages for each website
        for website, stats in website_stats.items():
            stats['avg_coverage'] = stats['total_coverage'] / stats['runs']
            stats['success_rate'] = stats['full_coverage_runs'] / stats['runs']
            stats['avg_loops'] = stats['total_loops'] / stats['runs']
            stats['avg_generated'] = stats['total_generated'] / stats['runs']
            stats['exact_match_ratio'] = stats['total_exact_matches'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
            stats['partial_match_ratio'] = stats['total_partial_matches'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
            stats['false_url_ratio'] = stats['total_false_urls'] / stats['total_generated'] if stats['total_generated'] > 0 else 0
        
        # Log comprehensive statistics
        print("=" * 80)
        print("📊 GENERATIVE COVERAGE VALIDATION STATISTICS")
        print("=" * 80)
        
        # Overall statistics
        print(f"🎯 OVERALL STATISTICS:")
        print(f"   Total Runs: {total_runs}")
        print(f"   Total Websites: {total_websites}")
        print(f"   Total Models: {total_models}")
        print(f"   Average Coverage: {avg_coverage:.2%}")
        print(f"   Full Coverage Runs: {runs_with_full_coverage}/{total_runs} ({success_rate:.2%})")
        print(f"   Total URLs Generated: {total_generated}")
        print(f"   Total Loops: {total_loops}")
        print(f"   Average Loops per Run: {avg_loops:.1f}")
        print(f"   Average URLs per Run: {avg_generated:.1f}")
        print(f"   Exact Match Ratio: {exact_match_ratio:.2%}")
        print(f"   Partial Match Ratio: {partial_match_ratio:.2%}")
        print(f"   False URL Ratio: {false_url_ratio:.2%}")
        
        # Model statistics
        print(f"\n🤖 MODEL STATISTICS:")
        for model_name, stats in sorted(model_stats.items()):
            print(f"   {model_name}:")
            print(f"     Runs: {stats['runs']}")
            print(f"     Average Coverage: {stats['avg_coverage']:.2%}")
            print(f"     Success Rate: {stats['success_rate']:.2%}")
            print(f"     Average Loops: {stats['avg_loops']:.1f}")
            print(f"     Average Generated: {stats['avg_generated']:.1f}")
            print(f"     Exact Match Ratio: {stats['exact_match_ratio']:.2%}")
            print(f"     Partial Match Ratio: {stats['partial_match_ratio']:.2%}")
            print(f"     False URL Ratio: {stats['false_url_ratio']:.2%}")
            print(f"     Websites: {len(stats['websites'])}")
        
        # Website statistics
        print(f"\n🌐 WEBSITE STATISTICS:")
        for website, stats in sorted(website_stats.items()):
            print(f"   {website}:")
            print(f"     Runs: {stats['runs']}")
            print(f"     Average Coverage: {stats['avg_coverage']:.2%}")
            print(f"     Success Rate: {stats['success_rate']:.2%}")
            print(f"     Average Loops: {stats['avg_loops']:.1f}")
            print(f"     Average Generated: {stats['avg_generated']:.1f}")
            print(f"     Exact Match Ratio: {stats['exact_match_ratio']:.2%}")
            print(f"     Partial Match Ratio: {stats['partial_match_ratio']:.2%}")
            print(f"     False URL Ratio: {stats['false_url_ratio']:.2%}")
            print(f"     Models: {len(stats['models'])}")
        
        print("=" * 80)
        
        # Log to file as well
        logger.info("[Coverage] 📊 GENERATIVE COVERAGE VALIDATION STATISTICS")
        logger.info(f"[Coverage] 🎯 OVERALL: {total_runs} runs, {avg_coverage:.2%} avg coverage, {success_rate:.2%} success rate")
        logger.info(f"[Coverage] 🤖 MODELS: {total_models} unique models evaluated")
        logger.info(f"[Coverage] 🌐 WEBSITES: {total_websites} unique websites evaluated")
        
        # Save statistics to file
        coverage_stats_data = {
            'timestamp': datetime.now().isoformat(),
            'overall': {
                'total_runs': total_runs,
                'total_websites': total_websites,
                'total_models': total_models,
                'average_coverage': avg_coverage,
                'full_coverage_runs': runs_with_full_coverage,
                'success_rate': success_rate,
                'total_generated': total_generated,
                'total_loops': total_loops,
                'average_loops': avg_loops,
                'average_generated': avg_generated,
                'exact_match_ratio': exact_match_ratio,
                'partial_match_ratio': partial_match_ratio,
                'false_url_ratio': false_url_ratio
            },
            'models': {
                model_name: {
                    'runs': stats['runs'],
                    'average_coverage': stats['avg_coverage'],
                    'success_rate': stats['success_rate'],
                    'average_loops': stats['avg_loops'],
                    'average_generated': stats['avg_generated'],
                    'exact_match_ratio': stats['exact_match_ratio'],
                    'partial_match_ratio': stats['partial_match_ratio'],
                    'false_url_ratio': stats['false_url_ratio'],
                    'websites': list(stats['websites'])
                }
                for model_name, stats in model_stats.items()
            },
            'websites': {
                website: {
                    'runs': stats['runs'],
                    'average_coverage': stats['avg_coverage'],
                    'success_rate': stats['success_rate'],
                    'average_loops': stats['avg_loops'],
                    'average_generated': stats['avg_generated'],
                    'exact_match_ratio': stats['exact_match_ratio'],
                    'partial_match_ratio': stats['partial_match_ratio'],
                    'false_url_ratio': stats['false_url_ratio'],
                    'models': list(stats['models'])
                }
                for website, stats in website_stats.items()
            }
        }
        
        # Save statistics to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        coverage_stats_file = execution_folder / f"coverage_statistics_{timestamp}.json"
        with open(coverage_stats_file, 'w', encoding='utf-8') as f:
            json.dump(coverage_stats_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"[Coverage] 📈 Statistics saved to: {os.path.abspath(coverage_stats_file)}")

    def run_generative_coverage_validation(self, num_generations_per_loop=10, max_loops_per_website=10, num_runs_per_model=5):
        """For each model and website, run the generative coverage evaluation 5 times with detailed logging."""
        
        # Create timestamped subfolder for this execution
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        execution_folder = self.results_dir / f"generative_coverage_{timestamp}"
        execution_folder.mkdir(exist_ok=True)
        
        # Create subfolders for different types of output
        logs_folder = execution_folder / "logs"
        results_folder = execution_folder / "results"
        summaries_folder = execution_folder / "summaries"
        progress_folder = execution_folder / "progress"  # Real-time progress tracking
        
        logs_folder.mkdir(exist_ok=True)
        results_folder.mkdir(exist_ok=True)
        summaries_folder.mkdir(exist_ok=True)
        progress_folder.mkdir(exist_ok=True)
        
        # Log execution folder location prominently
        abs_execution_folder = os.path.abspath(execution_folder)
        print("=" * 80)
        print("📁 GENERATIVE COVERAGE EXECUTION FOLDER")
        print("=" * 80)
        print(f"📂 Execution Folder: {abs_execution_folder}")
        print(f"📄 Logs Folder: {os.path.abspath(logs_folder)}")
        print(f"📊 Results Folder: {os.path.abspath(results_folder)}")
        print(f"📈 Summaries Folder: {os.path.abspath(summaries_folder)}")
        print(f"🎯 Progress Folder: {os.path.abspath(progress_folder)}")
        print("=" * 80)
        
        logger.info(f"[Coverage] Starting generative coverage validation")
        logger.info(f"📂 Execution folder: {abs_execution_folder}")
        logger.info(f"📄 Logs folder: {os.path.abspath(logs_folder)}")
        logger.info(f"📊 Results folder: {os.path.abspath(results_folder)}")
        logger.info(f"📈 Summaries folder: {os.path.abspath(summaries_folder)}")
        logger.info(f"🎯 Progress folder: {os.path.abspath(progress_folder)}")
        
        # Create execution metadata
        execution_metadata = {
            'timestamp': timestamp,
            'num_generations_per_loop': num_generations_per_loop,
            'max_loops_per_website': max_loops_per_website,
            'num_runs_per_model': num_runs_per_model,
            'total_websites': len(self.websites),
            'total_models': len(self.models),
            'total_runs': len(self.websites) * len(self.models) * num_runs_per_model
        }
        
        with open(execution_folder / "execution_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(execution_metadata, f, indent=2, ensure_ascii=False)
        
        # Initialize progress tracking
        total_runs = len(self.websites) * len(self.models) * num_runs_per_model
        progress_summary = {
            'start_time': datetime.now().isoformat(),
            'total_runs': total_runs,
            'completed_runs': 0,
            'websites_completed': 0,
            'models_completed': 0,
            'runs': [],
            'model_stats': {},
            'website_stats': {}
        }
        
        # Save initial progress
        with open(progress_folder / "coverage_progress_summary.json", 'w', encoding='utf-8') as f:
            json.dump(progress_summary, f, indent=2, ensure_ascii=False)
        
        all_results = []
        run_counter = 0
        
        # GPU distribution for coverage validation
        models_per_gpu = len(self.models) // self.num_gpus
        remaining_models = len(self.models) % self.num_gpus
        
        gpu_model_assignments = {}
        model_index = 0
        
        for gpu_id in range(self.num_gpus):
            num_models_for_gpu = models_per_gpu + (1 if gpu_id < remaining_models else 0)
            gpu_model_assignments[gpu_id] = self.models[model_index:model_index + num_models_for_gpu]
            model_index += num_models_for_gpu
        
        print("=" * 80)
        print("🖥️  COVERAGE VALIDATION GPU ASSIGNMENT")
        print("=" * 80)
        for gpu_id, models_for_gpu in gpu_model_assignments.items():
            print(f"GPU {gpu_id}: {len(models_for_gpu)} models")
            for model in models_for_gpu:
                print(f"  └─ {model['name']}")
        print("=" * 80)
        
        for website_idx, website in enumerate(self.websites):
            ref_routes = [r['path'] for r in website['routes']]
            ref_routes_set = set(_normalize_url(r) for r in ref_routes)
            num_routes = len(ref_routes)
            
            print(f"\n🌐 COVERAGE VALIDATION - WEBSITE {website_idx + 1}/{len(self.websites)}: {website['repository']}")
            print(f"   📊 Total routes: {num_routes}")
            print(f"   🎯 Reference routes: {ref_routes[:5]}{'...' if len(ref_routes) > 5 else ''}")
            
            logger.info(f"[Coverage] Website {website_idx + 1}/{len(self.websites)}: {website['repository']} with {num_routes} routes")
            
            # Create website-specific log file
            website_log_file = logs_folder / f"{website['repository'].replace('/', '_')}.log"
            website_log_file_abs = os.path.abspath(website_log_file)
            website_logger = logging.getLogger(f"website_{website['repository']}")
            website_logger.setLevel(logging.INFO)
            
            # Create file handler for this website
            file_handler = logging.FileHandler(website_log_file, mode='w', encoding='utf-8')
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            website_logger.addHandler(file_handler)
            
            logger.info(f"[Coverage] Website log file: {website_log_file_abs}")
            website_logger.info(f"Starting evaluation for website: {website['repository']}")
            website_logger.info(f"Reference routes: {ref_routes}")
            
            for model_idx, model_info in enumerate(self.models):
                # Determine which GPU to use for this model
                gpu_id = 0  # Default to GPU 0
                for gpu, models_for_gpu in gpu_model_assignments.items():
                    if model_info in models_for_gpu:
                        gpu_id = gpu
                        break
                
                print(f"\n🤖 COVERAGE VALIDATION - MODEL {model_idx + 1}/{len(self.models)}: {model_info['name']}")
                print(f"   🖥️  Assigned to GPU: {gpu_id}")
                print(f"   🔄 Runs per website: {num_runs_per_model}")
                
                logger.info(f"[Coverage] Model {model_idx + 1}/{len(self.models)}: {model_info['name']}")
                website_logger.info(f"Starting evaluation for model: {model_info['name']}")
                
                # Load model/tokenizer once per model
                model, tokenizer = self._load_model_on_gpu(model_info, gpu_id)
                
                model_results = []
                
                for run_num in range(1, num_runs_per_model + 1):
                    run_counter += 1
                    print(f"\n🔄 COVERAGE RUN {run_num}/{num_runs_per_model} for {model_info['name']} on {website['repository']}")
                    print(f"   🎯 Run {run_counter}/{total_runs} ({run_counter/total_runs*100:.1f}%)")
                    
                    logger.info(f"[Coverage] Run {run_num}/{num_runs_per_model} for {model_info['name']} on {website['repository']}")
                    website_logger.info(f"=== RUN {run_num}/{num_runs_per_model} for model {model_info['name']} ===")
                    
                    # Initialize tracking for this run
                    matched_urls = set()
                    partial_matched_urls = set()
                    false_urls = set()
                    seen_urls = set()
                    step_logs = []
                    loop_count = 0
                    all_generated = set()
                    
                    # Create run-specific log
                    run_log = {
                        'run_number': run_num,
                        'model_name': model_info['name'],
                        'website': website['repository'],
                        'start_time': datetime.now().isoformat(),
                        'steps': []
                    }
                    
                    while loop_count < max_loops_per_website * num_routes and len(matched_urls) < num_routes:
                        loop_count += 1
                        
                        # Smart input URL selection for next loop
                        if loop_count == 1:
                            # First loop: use random reference route
                            input_url = _normalize_url(random.choice(ref_routes))
                            print(f"   🎲 Loop {loop_count}: Initial input URL = '{input_url}'")
                        else:
                            # Subsequent loops: prioritize successful discoveries
                            available_inputs = []
                            
                            # Priority 1: Exact matches (highest priority)
                            if matched_urls:
                                available_inputs.extend(list(matched_urls))
                                print(f"   🎯 Loop {loop_count}: Found {len(matched_urls)} exact matches available for input")
                            
                            # Priority 2: Partial matches (medium priority)
                            if partial_matched_urls:
                                available_inputs.extend(list(partial_matched_urls))
                                print(f"   🔶 Loop {loop_count}: Found {len(partial_matched_urls)} partial matches available for input")
                            
                            # Priority 3: Random reference routes (fallback)
                            if not available_inputs:
                                available_inputs = [_normalize_url(r) for r in ref_routes]
                                print(f"   🎲 Loop {loop_count}: No matches found, using random reference routes")
                            
                            # Select input URL with weighted preference for exact matches
                            if matched_urls and partial_matched_urls:
                                # 70% chance for exact match, 30% chance for partial match
                                if random.random() < 0.7:
                                    input_url = random.choice(list(matched_urls))
                                    print(f"   🎯 Loop {loop_count}: Using exact match as input = '{input_url}'")
                                else:
                                    input_url = random.choice(list(partial_matched_urls))
                                    print(f"   🔶 Loop {loop_count}: Using partial match as input = '{input_url}'")
                            elif matched_urls:
                                input_url = random.choice(list(matched_urls))
                                print(f"   🎯 Loop {loop_count}: Using exact match as input = '{input_url}'")
                            elif partial_matched_urls:
                                input_url = random.choice(list(partial_matched_urls))
                                print(f"   🔶 Loop {loop_count}: Using partial match as input = '{input_url}'")
                            else:
                                input_url = random.choice(available_inputs)
                                print(f"   🎲 Loop {loop_count}: Using random reference URL as input = '{input_url}'")
                        
                        prompt = f"Input:\n{input_url}\n\nOutput:"
                        
                        # Generate new routes
                        print(f"   🤖 Generating {num_generations_per_loop} responses...")
                        generated_responses = self._generate_urls_on_gpu(model, tokenizer, prompt, num_generations_per_loop, batch_size=8, gpu_id=gpu_id)
                        generated_responses = [g.strip() for g in generated_responses if g.strip()]
                        
                        # Extract individual URLs and methods from each response
                        generated = []
                        generated_methods = []
                        for response in generated_responses:
                            extracted_urls, extracted_methods = _extract_urls_and_methods_from_response(response)
                            generated.extend(extracted_urls)
                            generated_methods.extend(extracted_methods)
                        
                        # Show sample generated responses
                        print(f"   📝 Sample generated responses:")
                        for i, response in enumerate(generated_responses[:3]):
                            print(f"      Response {i+1}: '{response[:100]}{'...' if len(response) > 100 else ''}'")
                        
                        # Show extracted URLs
                        print(f"   🔗 Extracted URLs ({len(generated)} total):")
                        for i, (url, method) in enumerate(zip(generated[:5], generated_methods[:5])):
                            print(f"      {i+1}. {method} {url}")
                        if len(generated) > 5:
                            print(f"      ... and {len(generated) - 5} more")
                        
                        # Create detailed step log
                        step_log = {
                            'loop': loop_count,
                            'input_url': input_url,
                            'input_url_type': 'exact_match' if input_url in matched_urls else 'partial_match' if input_url in partial_matched_urls else 'reference_route',
                            'prompt': prompt,
                            'raw_generated': generated_responses,  # Keep original responses for debugging
                            'extracted_urls': generated,  # The extracted URLs
                            'extracted_methods': generated_methods,  # The extracted HTTP methods
                            'matches': [],
                            'partial_matches': [],
                            'false_urls': [],
                            'seen_before': [],
                            'coverage': len(matched_urls) / num_routes,
                            'timestamp': datetime.now().isoformat()
                        }
                        
                        website_logger.info(f"Loop {loop_count}: Input='{input_url}', Raw responses={len(generated_responses)}, Extracted URLs={len(generated)}")
                        
                        # Log extracted URLs with their methods
                        website_logger.info(f"  Extracted URL-Method pairs:")
                        for i, (gen_url, gen_method) in enumerate(zip(generated, generated_methods)):
                            website_logger.info(f"    {i+1}. {gen_method} {gen_url}")
                        
                        for gen_url in generated:
                            norm_gen_url = _normalize_url(gen_url)
                            
                            if norm_gen_url in seen_urls:
                                step_log['seen_before'].append(gen_url)
                                website_logger.info(f"  Seen before: {gen_url}")
                                continue
                            
                            seen_urls.add(norm_gen_url)
                            all_generated.add(norm_gen_url)
                            
                            # Check for exact match
                            found_exact = False
                            for ref_url in ref_routes_set:
                                if _url_exact_match(norm_gen_url, ref_url):
                                    matched_urls.add(ref_url)
                                    step_log['matches'].append(gen_url)
                                    found_exact = True
                                    print(f"   ✅ EXACT MATCH: {gen_url} -> {ref_url}")
                                    website_logger.info(f"  EXACT MATCH: {gen_url} -> {ref_url}")
                                    break
                            
                            if found_exact:
                                continue
                            
                            # Check for partial match
                            found_partial = False
                            for ref_url in ref_routes_set:
                                if _url_partial_match(norm_gen_url, ref_url):
                                    partial_matched_urls.add(norm_gen_url)
                                    step_log['partial_matches'].append(gen_url)
                                    found_partial = True
                                    print(f"   🔶 PARTIAL MATCH: {gen_url} -> {ref_url}")
                                    website_logger.info(f"  PARTIAL MATCH: {gen_url} -> {ref_url}")
                                    break
                            
                            if found_partial:
                                continue
                            
                            # Otherwise, false URL
                            false_urls.add(norm_gen_url)
                            step_log['false_urls'].append(gen_url)
                            website_logger.info(f"  FALSE URL: {gen_url}")
                        
                        step_logs.append(step_log)
                        run_log['steps'].append(step_log)
                        
                        current_coverage = len(matched_urls) / num_routes
                        print(f"   📊 Loop {loop_count} complete: {len(step_log['matches'])} exact, {len(step_log['partial_matches'])} partial, {len(step_log['false_urls'])} false")
                        print(f"   🎯 Current coverage: {current_coverage:.2%} ({len(matched_urls)}/{num_routes} routes)")
                        
                        # Log input effectiveness
                        if step_log['input_url_type'] != 'reference_route':
                            print(f"   🎯 Input URL '{input_url}' (type: {step_log['input_url_type']}) led to {len(step_log['matches'])} new exact matches")
                        
                        website_logger.info(f"Loop {loop_count} complete: {len(step_log['matches'])} exact, {len(step_log['partial_matches'])} partial, {len(step_log['false_urls'])} false, coverage: {step_log['coverage']:.2%}")
                        website_logger.info(f"Input URL type: {step_log['input_url_type']}, Input: '{input_url}'")
                        
                        # Stop if all reference URLs are matched
                        if len(matched_urls) == num_routes:
                            print(f"   🎉 100% coverage reached in {loop_count} loops!")
                            website_logger.info(f"100% coverage reached in {loop_count} loops!")
                            break
                    
                    # Calculate input effectiveness statistics
                    input_effectiveness = {
                        'exact_match_inputs': 0,
                        'partial_match_inputs': 0,
                        'reference_route_inputs': 0,
                        'exact_matches_from_exact_inputs': 0,
                        'exact_matches_from_partial_inputs': 0,
                        'exact_matches_from_reference_inputs': 0
                    }
                    
                    for step in step_logs:
                        input_type = step.get('input_url_type', 'reference_route')
                        new_matches = len(step['matches'])
                        
                        if input_type == 'exact_match':
                            input_effectiveness['exact_match_inputs'] += 1
                            input_effectiveness['exact_matches_from_exact_inputs'] += new_matches
                        elif input_type == 'partial_match':
                            input_effectiveness['partial_match_inputs'] += 1
                            input_effectiveness['exact_matches_from_partial_inputs'] += new_matches
                        else:  # reference_route
                            input_effectiveness['reference_route_inputs'] += 1
                            input_effectiveness['exact_matches_from_reference_inputs'] += new_matches
                    
                    # Record results for this run
                    run_result = {
                        'run_number': run_num,
                        'website': website['repository'],
                        'model_name': model_info['name'],
                        'matched_urls': list(matched_urls),
                        'partial_matched_urls': list(partial_matched_urls),
                        'false_urls': list(false_urls),
                        'all_generated': list(all_generated),
                        'steps': step_logs,
                        'coverage': len(matched_urls) / num_routes,
                        'num_routes': num_routes,
                        'loops': loop_count,
                        'reached_full_coverage': len(matched_urls) == num_routes,
                        'end_time': datetime.now().isoformat(),
                        'total_generated': len(all_generated),
                        'total_raw_responses': sum(len(step['raw_generated']) for step in step_logs),
                        'exact_match_ratio': len(matched_urls) / len(all_generated) if all_generated else 0,
                        'partial_match_ratio': len(partial_matched_urls) / len(all_generated) if all_generated else 0,
                        'false_url_ratio': len(false_urls) / len(all_generated) if all_generated else 0,
                        'input_effectiveness': input_effectiveness
                    }
                    
                    model_results.append(run_result)
                    all_results.append(run_result)
                    
                    # Create website-model subfolder for organized storage
                    website_model_folder = results_folder / f"{website['repository'].replace('/', '_')}_{model_info['name']}"
                    website_model_folder.mkdir(exist_ok=True)
                    
                    # Generate timestamp for file naming
                    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
                    
                    # Enhanced run result with additional metadata
                    enhanced_run_result = {
                        # Basic run information
                        'run_number': run_num,
                        'website': website['repository'],
                        'model_name': model_info['name'],
                        'model_type': model_info['type'],
                        'base_model': model_info['base_model'],
                        'gpu_id': gpu_id,
                        
                        # Timing information
                        'start_time': run_log['start_time'],
                        'end_time': datetime.now().isoformat(),
                        'total_duration_seconds': (datetime.now() - datetime.fromisoformat(run_log['start_time'])).total_seconds(),
                        
                        # Coverage and stopping criteria
                        'max_routes_to_stop': num_routes,
                        'max_loops_per_website': max_loops_per_website,
                        'num_generations_per_loop': num_generations_per_loop,
                        'coverage': len(matched_urls) / num_routes,
                        'num_routes': num_routes,
                        'loops': loop_count,
                        'reached_full_coverage': len(matched_urls) == num_routes,
                        'stopped_early': len(matched_urls) == num_routes and loop_count < max_loops_per_website * num_routes,
                        
                        # Results
                        'matched_urls': list(matched_urls),
                        'partial_matched_urls': list(partial_matched_urls),
                        'false_urls': list(false_urls),
                        'all_generated': list(all_generated),
                        
                        # Statistics
                        'total_generated': len(all_generated),
                        'total_raw_responses': sum(len(step['raw_generated']) for step in step_logs),
                        'exact_match_ratio': len(matched_urls) / len(all_generated) if all_generated else 0,
                        'partial_match_ratio': len(partial_matched_urls) / len(all_generated) if all_generated else 0,
                        'false_url_ratio': len(false_urls) / len(all_generated) if all_generated else 0,
                        'input_effectiveness': input_effectiveness,
                        
                        # Detailed step-by-step data with prompt pairs
                        'steps': step_logs,
                        
                        # File metadata
                        'file_path': str(website_model_folder / f"run_{run_num:03d}_{run_timestamp}.json"),
                        'timestamp': run_timestamp
                    }
                    
                    # Save individual run result immediately
                    run_file = website_model_folder / f"run_{run_num:03d}_{run_timestamp}.json"
                    with open(run_file, 'w', encoding='utf-8') as f:
                        json.dump(enhanced_run_result, f, indent=2, ensure_ascii=False)
                    
                    # Also save a simplified version for backward compatibility
                    simple_run_file = website_model_folder / f"run_{run_num:03d}_simple_{run_timestamp}.json"
                    with open(simple_run_file, 'w', encoding='utf-8') as f:
                        json.dump(run_result, f, indent=2, ensure_ascii=False)
                    
                    # Update progress immediately
                    self._save_coverage_run_progress(run_result, run_counter, total_runs, progress_folder, progress_summary)
                    
                    # Log input effectiveness summary
                    eff = input_effectiveness
                    print(f"   ✅ Run {run_num} complete: Coverage={run_result['coverage']:.2%}, Loops={loop_count}, Generated={len(all_generated)}")
                    print(f"   📊 Input Effectiveness:")
                    print(f"      🎯 Exact match inputs: {eff['exact_match_inputs']} loops → {eff['exact_matches_from_exact_inputs']} new matches")
                    print(f"      🔶 Partial match inputs: {eff['partial_match_inputs']} loops → {eff['exact_matches_from_partial_inputs']} new matches")
                    print(f"      🎲 Reference inputs: {eff['reference_route_inputs']} loops → {eff['exact_matches_from_reference_inputs']} new matches")
                    print(f"   💾 Results saved to: {os.path.abspath(website_model_folder)}")
                    
                    website_logger.info(f"Run {run_num} complete: Coverage={run_result['coverage']:.2%}, Loops={loop_count}, Generated={len(all_generated)}")
                    website_logger.info(f"Input effectiveness: Exact={eff['exact_match_inputs']}→{eff['exact_matches_from_exact_inputs']}, Partial={eff['partial_match_inputs']}→{eff['exact_matches_from_partial_inputs']}, Reference={eff['reference_route_inputs']}→{eff['exact_matches_from_reference_inputs']}")
                    logger.info(f"[Coverage] ✅ Run {run_counter}/{total_runs} ({run_counter/total_runs*100:.1f}%) completed: {model_info['name']} on {website['repository']} - Coverage: {run_result['coverage']:.2%}")
                
                # Save model summary for this website in the website-model subfolder
                model_summary = {
                    'website': website['repository'],
                    'model_name': model_info['name'],
                    'model_type': model_info['type'],
                    'base_model': model_info['base_model'],
                    'total_runs': len(model_results),
                    'runs': model_results,
                    'average_coverage': sum(r['coverage'] for r in model_results) / len(model_results),
                    'average_loops': sum(r['loops'] for r in model_results) / len(model_results),
                    'average_generated': sum(r['total_generated'] for r in model_results) / len(model_results),
                    'runs_reached_full_coverage': sum(1 for r in model_results if r['reached_full_coverage']),
                    'best_coverage': max(r['coverage'] for r in model_results),
                    'best_run': max(model_results, key=lambda x: x['coverage'])['run_number'],
                    'total_duration_seconds': sum(r.get('total_duration_seconds', 0) for r in model_results),
                    'summary_timestamp': datetime.now().isoformat()
                }
                
                summary_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
                
                # Create website-model folder path again for summary
                website_model_folder_path = results_folder / f"{website['repository'].replace('/', '_')}_{model_info['name']}"
                
                # Save in website-model subfolder
                website_model_summary_file = website_model_folder_path / f"model_summary_{summary_timestamp}.json"
                with open(website_model_summary_file, 'w', encoding='utf-8') as f:
                    json.dump(model_summary, f, indent=2, ensure_ascii=False)
                
                # Also save in summaries folder for backward compatibility
                summary_file = summaries_folder / f"{website['repository'].replace('/', '_')}_{model_info['name']}_summary_{summary_timestamp}.json"
                with open(summary_file, 'w', encoding='utf-8') as f:
                    json.dump(model_summary, f, indent=2, ensure_ascii=False)
                
                print(f"   📊 Model {model_info['name']} summary: Avg coverage={model_summary['average_coverage']:.2%}, Best={model_summary['best_coverage']:.2%}")
                website_logger.info(f"Model {model_info['name']} summary: Avg coverage={model_summary['average_coverage']:.2%}, Best={model_summary['best_coverage']:.2%}")
                logger.info(f"[Coverage] 📊 Model {model_info['name']} completed for {website['repository']}: Avg coverage={model_summary['average_coverage']:.2%}")
            
            # Remove file handler to avoid memory leaks
            for handler in website_logger.handlers[:]:
                website_logger.removeHandler(handler)
        
        # Save overall results
        overall_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        overall_file = execution_folder / f"all_results_{overall_timestamp}.json"
        with open(overall_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        # Create execution summary
        execution_summary = {
            'execution_metadata': execution_metadata,
            'total_runs_completed': run_counter,
            'websites_evaluated': len(self.websites),
            'models_evaluated': len(self.models),
            'runs_per_model_website': num_runs_per_model,
            'execution_folder': str(execution_folder),
            'completion_time': datetime.now().isoformat()
        }
        
        summary_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        summary_file = execution_folder / f"execution_summary_{summary_timestamp}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(execution_summary, f, indent=2, ensure_ascii=False)
        
        # Calculate and log generative coverage statistics
        self._log_generative_coverage_statistics(all_results, execution_folder)
        
        print(f"\n🎉 Coverage validation completed!")
        print(f"📊 Total runs: {run_counter}")
        print(f"🌐 Websites: {len(self.websites)}")
        print(f"🤖 Models: {len(self.models)}")
        print(f"🔄 Runs per model-website: {num_runs_per_model}")
        
        logger.info(f"[Coverage] Generative coverage validation completed!")
        logger.info(f"[Coverage] Results saved to: {execution_folder}")
        logger.info(f"[Coverage] Total runs completed: {run_counter}")
        
        return all_results

    def _save_coverage_run_progress(self, run_result: Dict, run_counter: int, total_runs: int, progress_folder: Path, progress_summary: Dict):
        """Save individual coverage run progress immediately for real-time monitoring"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        
        # Save individual run progress
        run_progress = {
            'run_number': run_counter,
            'total_runs': total_runs,
            'progress_percentage': (run_counter / total_runs) * 100,
            'timestamp': timestamp,
            'website': run_result['website'],
            'model_name': run_result['model_name'],
            'coverage': run_result['coverage'],
            'loops': run_result['loops'],
            'total_generated': run_result['total_generated'],
            'reached_full_coverage': run_result['reached_full_coverage'],
            'exact_match_ratio': run_result['exact_match_ratio'],
            'partial_match_ratio': run_result['partial_match_ratio'],
            'false_url_ratio': run_result['false_url_ratio']
        }
        
        # Save to progress file
        progress_file = progress_folder / f"coverage_run_{run_counter:06d}_{run_result['model_name']}_{timestamp}.json"
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(run_progress, f, indent=2, ensure_ascii=False)
        
        # Update progress summary
        progress_summary['completed_runs'] = run_counter
        progress_summary['last_update'] = timestamp
        progress_summary['runs'].append({
            'run_number': run_counter,
            'model_name': run_result['model_name'],
            'website': run_result['website'],
            'coverage': run_result['coverage'],
            'reached_full_coverage': run_result['reached_full_coverage'],
            'timestamp': timestamp
        })
        
        # Update model statistics
        if run_result['model_name'] not in progress_summary['model_stats']:
            progress_summary['model_stats'][run_result['model_name']] = {
                'runs': 0,
                'total_coverage': 0,
                'full_coverage_runs': 0,
                'avg_coverage': 0
            }
        
        model_stats = progress_summary['model_stats'][run_result['model_name']]
        model_stats['runs'] += 1
        model_stats['total_coverage'] += run_result['coverage']
        model_stats['full_coverage_runs'] += 1 if run_result['reached_full_coverage'] else 0
        model_stats['avg_coverage'] = model_stats['total_coverage'] / model_stats['runs']
        
        # Update website statistics
        if run_result['website'] not in progress_summary['website_stats']:
            progress_summary['website_stats'][run_result['website']] = {
                'runs': 0,
                'total_coverage': 0,
                'full_coverage_runs': 0,
                'avg_coverage': 0
            }
        
        website_stats = progress_summary['website_stats'][run_result['website']]
        website_stats['runs'] += 1
        website_stats['total_coverage'] += run_result['coverage']
        website_stats['full_coverage_runs'] += 1 if run_result['reached_full_coverage'] else 0
        website_stats['avg_coverage'] = website_stats['total_coverage'] / website_stats['runs']
        
        # Save updated summary
        with open(progress_folder / "coverage_progress_summary.json", 'w', encoding='utf-8') as f:
            json.dump(progress_summary, f, indent=2, ensure_ascii=False)
        
        # Log progress
        logger.info(f"[Coverage] ✅ Run {run_counter}/{total_runs} ({run_counter/total_runs*100:.1f}%) completed:")
        logger.info(f"   🤖 Model: {run_result['model_name']}")
        logger.info(f"   🌐 Website: {run_result['website']}")
        logger.info(f"   📊 Coverage: {run_result['coverage']:.2%}")
        logger.info(f"   🎯 Full Coverage: {'Yes' if run_result['reached_full_coverage'] else 'No'}")
        logger.info(f"   📄 Progress saved: {os.path.abspath(progress_file)}")
        
        # Print progress to console
        print(f"🎯 Coverage Progress: {run_counter}/{total_runs} ({run_counter/total_runs*100:.1f}%) - {run_result['model_name']} on {run_result['website']} - Coverage: {run_result['coverage']:.2%}")

def main():
    # Initialize distributed validator
    validator = DistributedSpringValidator()
    
    # Calculate total websites and routes
    total_websites = len(validator.websites)
    total_routes = sum(len(website['routes']) for website in validator.websites)
    
    logger.info(f"📊 Total websites found: {total_websites}")
    logger.info(f"📊 Total routes across all websites: {total_routes}")
    
    # Log website details
    logger.info("🌐 Website details:")
    for i, website in enumerate(validator.websites):
        route_count = len(website['routes'])
        logger.info(f"   {i+1:3d}. {website['repository']}: {route_count} routes")
    
    # Run distributed validation for ALL websites
    logger.info("🚀 Starting distributed validation for ALL websites...")
    results = validator.run_distributed_validation(
        num_websites=total_websites,  # Process ALL websites
        num_routes_per_website=1,     # 1 route per website (can be adjusted)
        num_generations=50,           # Base generations per route (used if dynamic_generations=False)
        max_models=0,                 # Use ALL models (0 means no limit)
        max_workers=0,                # Auto-detect based on GPUs (0 means auto-detect)
        dynamic_generations=True      # Use dynamic generations based on website route count
    )
    
    logger.info(f"✅ Distributed validation completed with {len(results)} test cases")
    
    # Run generative coverage validation for ALL websites
    logger.info("🚀 Starting generative coverage validation for ALL websites...")
    coverage_results = validator.run_generative_coverage_validation(
        num_generations_per_loop=10,
        max_loops_per_website=10,
        num_runs_per_model=5
    )
    
    logger.info(f"✅ Generative coverage validation completed with {len(coverage_results)} runs")
    
    # Calculate final statistics with dynamic generations
    total_dynamic_generations = sum(len(website['routes']) * 10 for website in validator.websites)  # Route count × 10 per website
    total_coverage_runs = total_websites * len(validator.models) * 5  # 5 runs per model per website
    
    logger.info(f"📈 Final Statistics:")
    logger.info(f"   🌐 Websites processed: {total_websites}")
    logger.info(f"   📊 Total routes: {total_routes}")
    logger.info(f"   🤖 Models used: {len(validator.models)}")
    logger.info(f"   🎯 Distributed generations (dynamic): {total_dynamic_generations:,}")
    logger.info(f"   📊 Coverage runs: {total_coverage_runs}")
    
    # Final summary of all log locations
    final_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
    print("=" * 80)
    print("📁 FINAL LOG FILE SUMMARY")
    print("=" * 80)
    print(f"📂 Main Output Directory: {os.path.abspath('validation_output_' + final_timestamp)}")
    print(f"📄 Main Log File: {os.path.abspath('validation_output_' + final_timestamp + '/distributed_spring_validation.log')}")
    print(f"📊 Results Directory: {os.path.abspath('validation_results')}")
    print(f"📁 Website-Model Subfolders: {os.path.abspath('validation_results')}/*/")
    print(f"🔍 To monitor main logs: tail -f validation_output_*/distributed_spring_validation.log")
    print(f"📈 To check results: ls -la validation_results/")
    print(f"📁 To check website-model folders: ls -la validation_results/*/")
    print(f"🎯 To check progress: ls -la validation_results/progress/")
    print(f"📊 To check coverage progress: ls -la validation_results/generative_coverage_*/progress/")
    print(f"💾 Each run saves complete JSON data immediately to website-model subfolders")
    print("=" * 80)

if __name__ == "__main__":
    main() 