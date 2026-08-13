#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug Test Program

This is a simple test program for step-by-step debugging:
- Uses only ONE model
- Uses only ONE website
- Generates URLs from random routes
- Shows detailed input/output in console
- No complex distributed processing
- Saves all output as text logs in validation output folder structure
"""

import sys
import random
import time
import io
import signal
import os
import multiprocessing
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
from contextlib import redirect_stdout, redirect_stderr
import torch
import torch.multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import psutil
import shutil
from typing import Optional

# Use workspace path for Docker container compatibility
PROJECT_ROOT = Path("/workspace")  # Use /workspace for Docker container
MODELS_DIR = PROJECT_ROOT / "output"
SPRING_DATA_DIR = PROJECT_ROOT / "SpringVaildationSet/spring"

# GPU Optimization Configuration for 80GB VRAM A100
GPU_CONFIG = {
    'max_vram_gb': 80,
    'safety_margin_gb': 5,  # Keep 5GB free for safety
    'available_vram_gb': 75,  # 80 - 5 = 75GB usable
    'batch_size_multiplier': 4,  # Increase batch size for better GPU utilization
    'num_workers': 4,  # Number of data loading workers
    'prefetch_factor': 2,  # Number of batches to prefetch
    'max_concurrent_models': 2,  # Max models per GPU (for large models)
    'max_concurrent_websites': 8,  # Max websites per batch
}

def get_utc8_timestamp():
    """Get current timestamp in UTC+8 timezone"""
    utc8 = timezone(timedelta(hours=8))
    return datetime.now(utc8).strftime("%Y%m%d_%H%M%S")

def get_utc8_datetime():
    """Get current datetime in UTC+8 timezone"""
    utc8 = timezone(timedelta(hours=8))
    return datetime.now(utc8)

# Add current directory to path for imports (since we're running from validation_modules/)
sys.path.insert(0, str(Path(__file__).parent))

from config import ValidationConfig, check_gpu_availability
from progress_bar_manager import ProgressBarManager, HierarchicalProgressBarManager, MultiRunProgressBarManager

# Global variables for signal handling
current_debug_logger = None
interrupted = False

def signal_handler(signum, frame):
    """Handle Ctrl+C and print log locations with immediate exit"""
    global current_debug_logger, interrupted
    interrupted = True
    print(f"\n\n🛑 INTERRUPTED BY USER (Ctrl+C)")
    print("=" * 60)
    
    # Force exit immediately to avoid blocking by progress bars
    print("🔄 Exiting program immediately...")
    print("=" * 60)
    
    if current_debug_logger:
        try:
            log_paths = current_debug_logger.get_log_paths()
            print(f"📁 CURRENT LOG FILES:")
            print(f"   📄 Console Output: {log_paths['console_log']}")
            print(f"   📄 Detailed Results: {log_paths['detailed_log']}")
            print(f"   📄 Summary: {log_paths['summary_log']}")
            print(f"   📄 Run Records: {log_paths['run_records']}")
            print(f"   📂 Debug Directory: {log_paths['debug_dir']}")
            print(f"   📊 JSON Results: {log_paths['json_dir']}")
            if current_debug_logger and hasattr(current_debug_logger, 'validation_output_dir'):
                print(f"   📂 Validation Output Directory: {current_debug_logger.validation_output_dir}")
                
                # Check if there are any subdirectories (for batch processing)
                validation_dir = Path(current_debug_logger.validation_output_dir)
                if validation_dir.exists():
                    subdirs = [d for d in validation_dir.iterdir() if d.is_dir()]
                    if subdirs:
                        print(f"\n📂 SUBDIRECTORIES (Test Results):")
                        for subdir in subdirs:
                            print(f"   📂 {subdir.name}")
                            # Check for log files in subdirectory
                            log_files = list(subdir.glob("*.txt"))
                            if log_files:
                                for log_file in log_files:
                                    print(f"       {log_file.name}")
        except Exception as e:
            print(f"⚠️ Error getting log paths: {e}")
    else:
        print("⚠️ No debug logger available")
    
    print(f"\n💡 You can check these files for partial results")
    print(f"🔄 To resume, run the program again")
    print("=" * 60)
    sys.exit(1)

# Register the signal handler
signal.signal(signal.SIGINT, signal_handler)

def get_gpu_info():
    """Get GPU information and available VRAM"""
    if not torch.cuda.is_available():
        return None
    
    gpu_info = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_memory = props.total_memory / (1024**3)  # Convert to GB
        allocated_memory = torch.cuda.memory_allocated(i) / (1024**3)
        free_memory = total_memory - allocated_memory
        
        gpu_info.append({
            'id': i,
            'name': props.name,
            'total_memory_gb': total_memory,
            'allocated_memory_gb': allocated_memory,
            'free_memory_gb': free_memory,
            'compute_capability': f"{props.major}.{props.minor}"
        })
    
    return gpu_info

def estimate_model_memory_usage(model_name):
    """Estimate memory usage for different model types"""
    # Rough estimates based on model size and type
    if 'qwen3-32b' in model_name:
        return 65  # GB - very large model
    elif 'qwen3-4b' in model_name:
        return 8   # GB - medium model
    elif 'qwen3-0.6b' in model_name:
        return 2   # GB - small model
    elif 'gpt2' in model_name or 'distilgpt2' in model_name:
        return 1   # GB - small model
    elif 'tinyllama' in model_name:
        return 3   # GB - small model
    elif 'phi3-mini' in model_name:
        return 4   # GB - small model
    elif 'microsoft-phi2' in model_name:
        return 3   # GB - small model
    else:
        return 5   # GB - default estimate

def calculate_optimal_batch_size(model_name, available_vram_gb):
    """Calculate optimal batch size based on model size and available VRAM"""
    model_memory = estimate_model_memory_usage(model_name)
    base_batch_size = max(1, int(available_vram_gb / model_memory))
    
    # Apply batch size multiplier for better GPU utilization
    optimal_batch_size = base_batch_size * GPU_CONFIG['batch_size_multiplier']
    
    # Cap at maximum concurrent websites
    optimal_batch_size = min(optimal_batch_size, GPU_CONFIG['max_concurrent_websites'])
    
    return max(1, optimal_batch_size)

def split_workload_for_gpus(models, websites, gpu_info):
    """Split workload across available GPUs, packing small models more densely per GPU for rawall."""
    if not gpu_info:
        return [{'gpu_id': 0, 'models': models, 'websites': websites, 'group_name': 'fallback'}]  # Single GPU fallback

    num_gpus = len(gpu_info)
    # Check if all models are raw
    all_raw = all(m.get('type') == 'raw' for m in models)

    if all_raw:
        # Heuristic model size lookup (in GB)
        model_size_lookup = {
            'gpt2': 1,
            'distilgpt2': 1,
            'Qwen/Qwen3-0.6B': 2,
            'Qwen/Qwen3-4B': 8,
            'Qwen/Qwen3-32B': 65,
            'TinyLlama/TinyLlama-1.1B-Chat-v1.0': 3,
            'microsoft/phi-2': 3,
            'tiiuae/falcon-7b': 16,
            'microsoft/Phi-3-mini-4k-instruct': 4,
        }
        max_gpu_mem = 70  # GB, conservative for A100 80GB
        models_per_gpu = [[] for _ in range(num_gpus)]
        mem_per_gpu = [0 for _ in range(num_gpus)]
        for model in models:
            # Estimate model size
            base = model.get('base_model') or model.get('path')
            size = None
            for k in model_size_lookup:
                if k in base:
                    size = model_size_lookup[k]
                    break
            if size is None:
                size = 5  # Default for unknown models
            # Find the GPU with the most free space
            best_gpu = None
            best_free = -1
            for i in range(num_gpus):
                free = max_gpu_mem - mem_per_gpu[i]
                if free >= size and free > best_free:
                    best_gpu = i
                    best_free = free
            if best_gpu is None:
                # All GPUs full, assign to the one with the most free space
                best_gpu = mem_per_gpu.index(min(mem_per_gpu))
            models_per_gpu[best_gpu].append(model)
            mem_per_gpu[best_gpu] += size
        # Build workload distribution
        workload_distribution = []
        for gpu_id, model_list in enumerate(models_per_gpu):
            if not model_list:
                continue
            print(f"[Workload] GPU {gpu_id}: {len(model_list)} models, est. {mem_per_gpu[gpu_id]}GB: {[m['base_model'] for m in model_list]}")
            workload_distribution.append({
                'gpu_id': gpu_id,
                'models': model_list,
                'websites': websites,
                'group_name': 'multi-model-per-gpu-packed'
            })
        return workload_distribution
    else:
        # Original round-robin for non-rawall
        models_per_gpu = [[] for _ in range(num_gpus)]
        for i, model in enumerate(models):
            gpu_id = i % num_gpus
            models_per_gpu[gpu_id].append(model)
        workload_distribution = []
        for gpu_id, model_list in enumerate(models_per_gpu):
            if not model_list:
                continue
            # For non-rawall, keep one model per process
            for model in model_list:
                workload_distribution.append({
                    'gpu_id': gpu_id,
                    'model': model,
                    'websites': websites,
                    'group_name': 'single-model-per-gpu'
                })
        return workload_distribution

def create_data_batches(websites, batch_size):
    """Create batches of websites for processing"""
    batches = []
    for i in range(0, len(websites), batch_size):
        batch = websites[i:i + batch_size]
        batches.append(batch)
    return batches

from data_structures import _extract_urls_and_methods_from_response, _normalize_url
from model_manager import ModelManager
from data_loader import SpringDataLoader

def check_and_clean_output_directory(custom_output_dir=None):
    """Check if validation_output directory has files and ask user whether to erase them"""
    # Use custom output directory if provided, otherwise use default
    if custom_output_dir:
        validation_output_dir = custom_output_dir
    else:
        # Use absolute path to project root for Docker container compatibility
        validation_output_dir = Path("/workspace/validation_output")
    
    if not validation_output_dir.exists():
        return  # Directory doesn't exist, nothing to clean
    
    # Check for any files or subdirectories
    existing_items = list(validation_output_dir.iterdir())
    
    if not existing_items:
        return  # Directory is empty, nothing to clean
    
    print(f"\n📁 Found existing files in validation_output directory:")
    print(f"   Directory: {validation_output_dir.absolute()}")
    print(f"   Items found: {len(existing_items)}")
    
    # Show some examples of what's in the directory
    print(f"\n📋 Examples of existing items:")
    for i, item in enumerate(existing_items[:5]):  # Show first 5 items
        if item.is_dir():
            print(f"   📂 {item.name}/")
        else:
            print(f"   📄 {item.name}")
    
    if len(existing_items) > 5:
        print(f"   ... and {len(existing_items) - 5} more items")
    
    print(f"\n❓ What would you like to do?")
    print(f"   1. Erase all existing files and continue")
    print(f"   2. Keep existing files and continue")
    print(f"   3. Exit program")
    
    while True:
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == "1":
            print(f"🗑️ Erasing all existing files...")
            import shutil
            try:
                shutil.rmtree(validation_output_dir)
                validation_output_dir.mkdir(exist_ok=True)
                print(f"✅ Successfully erased all existing files")
                return
            except Exception as e:
                print(f"❌ Error erasing files: {e}")
                print(f"⚠️ Continuing with existing files...")
                return
        
        elif choice == "2":
            print(f"✅ Keeping existing files and continuing...")
            return
        
        elif choice == "3":
            print(f"👋 Exiting program...")
            sys.exit(0)
        
        else:
            print(f"❌ Invalid choice. Please enter 1, 2, or 3.")

class DebugLogger:
    """Custom logger that captures all output and saves to files"""
    
    def __init__(self, output_dir: Path, model_name=None, website_name=None, custom_output_dir=None, use_timestamp=True):
        # Create timestamp for this debug session (UTC+8)
        self.timestamp = get_utc8_timestamp()
        
        # Create ONE fixed validation output folder (reused across runs)
        # Use custom output directory if provided, otherwise use default
        if custom_output_dir:
            self.validation_output_dir = Path(custom_output_dir)
        else:
            # Use absolute path to project root for Docker container compatibility
            self.validation_output_dir = Path("/workspace/validation_output")
        self.validation_output_dir.mkdir(exist_ok=True)
        
        # Set output_dir to the validation output directory (ignore the passed parameter)
        self.output_dir = self.validation_output_dir
        
        # Determine the appropriate folder structure
        if model_name and website_name:
            # Use existing model-website folder structure
            safe_model_name = model_name.replace('/', '_').replace(' ', '_')
            safe_website_name = website_name.replace('/', '_').replace(' ', '_')
            
            if use_timestamp:
                # Format: test_{model_name}_{timestamp}_{website_name} (for single runs)
                folder_name = f"test_{safe_model_name}_{self.timestamp}_{safe_website_name}"
            else:
                # Format: test_{model_name}_{website_name} (for multiple runs - no timestamp)
                folder_name = f"test_{safe_model_name}_{safe_website_name}"
            
            self.debug_dir = self.validation_output_dir / folder_name
        else:
            # For initialization, create a temporary folder that will be replaced
            self.debug_dir = self.validation_output_dir / f"temp_init_{self.timestamp}"
        
        self.debug_dir.mkdir(exist_ok=True)
        
        # Setup log files (without "debug_" prefix when using model-website structure)
        if model_name and website_name:
            self.console_log_file = self.debug_dir / "console_output.txt"
            self.detailed_log_file = self.debug_dir / "detailed_results.txt"
            self.summary_log_file = self.debug_dir / "summary.txt"
            self.run_records_file = self.debug_dir / "run_records.txt"
        else:
            self.console_log_file = self.debug_dir / "debug_console_output.txt"
            self.detailed_log_file = self.debug_dir / "debug_detailed_results.txt"
            self.summary_log_file = self.debug_dir / "debug_summary.txt"
            self.run_records_file = self.debug_dir / "debug_run_records.txt"
        
        # Setup JSON output directory
        self.json_dir = self.debug_dir / "json_results"
        self.json_dir.mkdir(exist_ok=True)
        
        # Initialize log files
        self._init_log_files()
        
        # Initialize run number tracking
        self.current_run_number: Optional[int] = None
        
        print(f"📁 Debug logs will be saved to: {self.debug_dir}")
        print(f"   📄 Console output: {self.console_log_file}")
        print(f"   📄 Detailed results: {self.detailed_log_file}")
        print(f"   📄 Summary: {self.summary_log_file}")
        print(f"   📄 Run records: {self.run_records_file}")
        print(f"   📊 JSON results: {self.json_dir}/")
    
    def _init_log_files(self):
        """Initialize log files with headers"""
        header = f"""Debug Test Session Log
Generated: {get_utc8_datetime().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8)
Session Timestamp: {self.timestamp}
Output Directory: {self.output_dir}
Validation Output Directory: {self.validation_output_dir}
Debug Directory: {self.debug_dir}
JSON Results Directory: {self.json_dir}
{'='*80}

"""
        
        # Initialize console log
        with open(self.console_log_file, 'w', encoding='utf-8') as f:
            f.write(header)
        
        # Initialize detailed log
        with open(self.detailed_log_file, 'w', encoding='utf-8') as f:
            f.write(header + "DETAILED RESULTS LOG\n" + "="*80 + "\n\n")
        
        # Initialize summary log
        with open(self.summary_log_file, 'w', encoding='utf-8') as f:
            f.write(header + "SUMMARY LOG\n" + "="*80 + "\n\n")
        
        # Initialize run records log
        with open(self.run_records_file, 'w', encoding='utf-8') as f:
            f.write(header + "DETAILED RUN RECORDS\n" + "="*80 + "\n\n")
    
    def log_console_output(self, output: str):
        """Log console output to file"""
        with open(self.console_log_file, 'a', encoding='utf-8') as f:
            f.write(output)
    
    def log_detailed_result(self, result_data: dict):
        """Log detailed test results"""
        with open(self.detailed_log_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"TEST RESULT - {get_utc8_datetime().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8)\n")
            f.write(f"{'='*60}\n")
            
            # Log basic info
            f.write(f"Model: {result_data.get('model', 'N/A')}\n")
            f.write(f"Website: {result_data.get('website', 'N/A')}\n")
            f.write(f"Input Route: {result_data.get('input_route', 'N/A')}\n")
            f.write(f"Generation Time: {result_data.get('generation_time', 0):.2f} seconds\n")
            f.write(f"URLs per Second: {result_data.get('urls_per_second', 0):.1f}\n")
            f.write(f"Total URLs Extracted: {len(result_data.get('extracted_urls', []))}\n")
            
            # Log advanced matching results if available
            if result_data.get('advanced_matching', False):
                f.write(f"\nADVANCED MATCHING RESULTS:\n")
                f.write(f"Total Method 1 (100%) Matches: {result_data.get('total_method1_matches', 0)}\n")
                f.write(f"Total Method 2 (Partial) Matches: {result_data.get('total_method2_matches', 0)}\n")
                f.write(f"Total Matches: {result_data.get('total_matches', 0)}\n")
                f.write(f"Overall Match Rate: {result_data.get('match_rate', 0):.1f}%\n")
                
                # Log accuracy metrics
                if 'overall_accuracy' in result_data:
                    f.write(f"\nACCURACY METRICS:\n")
                    f.write(f"Overall Accuracy: {result_data.get('overall_accuracy', 0):.1f}%\n")
                    f.write(f"Method 1 Accuracy: {result_data.get('overall_method1_accuracy', 0):.1f}%\n")
                    f.write(f"Method 2 Accuracy: {result_data.get('overall_method2_accuracy', 0):.1f}%\n")
                
                # Log generation-by-generation accuracy
                if 'accuracy_history' in result_data:
                    f.write(f"\nGENERATION-BY-GENERATION ACCURACY:\n")
                    f.write(f"{'Gen':<4} {'URLs':<6} {'M1':<4} {'M2':<4} {'Total':<6} {'Gen%':<6} {'Cum%':<6} {'Time':<6}\n")
                    f.write("-" * 80 + "\n")
                    for acc_data in result_data['accuracy_history']:
                        f.write(f"{acc_data['generation']:<4} {acc_data['urls_generated']:<6} "
                               f"{acc_data['method1_matches']:<4} {acc_data['method2_matches']:<4} "
                               f"{acc_data['total_matches']:<6} {acc_data['generation_accuracy']:<6.1f} "
                               f"{acc_data['cumulative_accuracy']:<6.1f} {acc_data['generation_time']:<6.2f}\n")
            
            # Log prompt
            f.write(f"\nPROMPT:\n{result_data.get('prompt', 'N/A')}\n")
            
            # Log raw responses
            f.write(f"\nRAW RESPONSES:\n")
            for i, response in enumerate(result_data.get('raw_responses', [])):
                f.write(f"Response {i+1}: '{response}'\n")
            
            # Log extracted URLs
            f.write(f"\nEXTRACTED URL-METHOD PAIRS:\n")
            urls = result_data.get('extracted_urls', [])
            methods = result_data.get('extracted_methods', [])
            for i, (url, method) in enumerate(zip(urls, methods)):
                f.write(f"{i+1:2d}. {method} {url}\n")
            
            if not urls:
                f.write("⚠️  No URLs were extracted from any response!\n")
            
            # Log existing routes for reference
            if 'existing_routes' in result_data:
                f.write(f"\nEXISTING ROUTES FROM SOURCE FILE:\n")
                for i, route in enumerate(result_data['existing_routes']):
                    f.write(f"{i+1:2d}. {route['method']} {route['path']} (File: {route['file_path']})\n")
            
            # Log detailed run records for each generation
            if 'generation_records' in result_data:
                f.write(f"\n{'='*80}\n")
                f.write(f"DETAILED RUN RECORDS FOR EACH GENERATION\n")
                f.write(f"{'='*80}\n")
                
                for record in result_data['generation_records']:
                    f.write(f"\n🔄 GENERATION {record['generation_number']}:\n")
                    f.write(f"{'-'*60}\n")
                    
                    # Input prompt
                    f.write(f"📝 INPUT PROMPT:\n")
                    f.write(f"{record['prompt_used']}\n")
                    
                    # Raw response
                    f.write(f"📤 RAW RESPONSE:\n")
                    f.write(f"'{record['raw_response']}'\n")
                    
                    # Extracted URLs
                    f.write(f"🔗 EXTRACTED URLS:\n")
                    for j, (url, method) in enumerate(zip(record['extracted_urls'], record['extracted_methods'])):
                        f.write(f"  {j+1:2d}. {method} {url}\n")
                    
                    # Method 1 matches (100% matches)
                    if record['method1_matches']:
                        f.write(f"✅ METHOD 1 MATCHES (100%):\n")
                        for match in record['method1_matches']:
                            f.write(f"  {match['generated_url']} -> {match['source_route']}\n")
                    else:
                        f.write(f"❌ METHOD 1 MATCHES: None\n")
                    
                    # Method 2 matches (partial matches)
                    if record['method2_matches']:
                        f.write(f"🔶 METHOD 2 MATCHES (Partial):\n")
                        for match in record['method2_matches']:
                            f.write(f"  {match['generated_url']} -> {match['source_route']} ({match['match_percentage']:.1f}%)\n")
                            if 'match_breakdown' in match:
                                breakdown = match['match_breakdown']
                                f.write(f"    Breakdown: Prefix({breakdown['prefix_match']:.1f}%) + Words({breakdown['word_match']:.1f}%) + Labels({breakdown['label_match']:.1f}%) + Other({breakdown['other_match']:.1f}%)\n")
                    else:
                        f.write(f"❌ METHOD 2 MATCHES: None\n")
                    
                    # Accuracy metrics
                    acc = record['accuracy_metrics']
                    f.write(f"📊 ACCURACY METRICS:\n")
                    f.write(f"  URLs Generated: {acc['urls_generated']}\n")
                    f.write(f"  Method 1 Matches: {acc['method1_matches']} ({acc['method1_accuracy']:.1f}%)\n")
                    f.write(f"  Method 2 Matches: {acc['method2_matches']} ({acc['method2_accuracy']:.1f}%)\n")
                    f.write(f"  Total Matches: {acc['total_matches']} ({acc['generation_accuracy']:.1f}%)\n")
                    f.write(f"  Generation Time: {acc['generation_time']:.2f}s\n")
                    f.write(f"  Cumulative Accuracy: {acc['cumulative_accuracy']:.1f}%\n")
                    
                    f.write(f"\n{'-'*60}\n")
            
            f.write(f"\n{'='*60}\n\n")
    
    def save_detailed_result_json(self, result_data: dict, run_number=None):
        """Save detailed test results as JSON file"""
        import json
        
        # Create a clean JSON structure
        json_data = {
            "metadata": {
                "timestamp": get_utc8_datetime().isoformat(),
                "session_timestamp": self.timestamp,
                "run_number": run_number,
                "model": result_data.get('model', 'N/A'),
                "website": result_data.get('website', 'N/A'),
                "input_route": result_data.get('input_route', 'N/A'),
                "test_type": result_data.get('test_type', 'N/A')
            },
            "performance_metrics": {
                "generation_time": result_data.get('generation_time', 0),
                "urls_per_second": result_data.get('urls_per_second', 0),
                "total_urls_extracted": len(result_data.get('extracted_urls', [])),
                "total_generations": len(result_data.get('generation_records', []))
            },
            "matching_results": {
                "advanced_matching": result_data.get('advanced_matching', False),
                "total_method1_matches": result_data.get('total_method1_matches', 0),
                "total_method2_matches": result_data.get('total_method2_matches', 0),
                "total_matches": result_data.get('total_matches', 0),
                "match_rate": result_data.get('match_rate', 0),
                "overall_accuracy": result_data.get('overall_accuracy', 0),
                "overall_method1_accuracy": result_data.get('overall_method1_accuracy', 0),
                "overall_method2_accuracy": result_data.get('overall_method2_accuracy', 0)
            },
            "generated_data": {
                "extracted_urls": result_data.get('extracted_urls', []),
                "extracted_methods": result_data.get('extracted_methods', []),
                "raw_responses": result_data.get('raw_responses', []),
                "prompt": result_data.get('prompt', 'N/A')
            },
            "source_data": {
                "existing_routes": result_data.get('existing_routes', []),
                "total_source_routes": len(result_data.get('existing_routes', []))
            },
            "generation_history": {
                "accuracy_history": result_data.get('accuracy_history', []),
                "generation_records": result_data.get('generation_records', [])
            }
        }
        
        # Create filename based on model and website
        model_name = result_data.get('model', 'unknown_model').replace('/', '_').replace(' ', '_')
        website_name = result_data.get('website', 'unknown_website').replace('/', '_').replace(' ', '_')
        timestamp = get_utc8_timestamp()
        
        # Include run number in filename if provided
        if run_number is not None:
            json_filename = f"run_{run_number}_{model_name}_{website_name}_{timestamp}.json"
        else:
            json_filename = f"{model_name}_{website_name}_{timestamp}.json"
        json_file_path = self.json_dir / json_filename
        
        # Save JSON file
        with open(json_file_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"📄 JSON results saved to: {json_file_path}")
        print(f"   📊 Contains: {len(result_data.get('extracted_urls', []))} URLs, {len(result_data.get('raw_responses', []))} responses")
        print(f"   📁 File size: {json_file_path.stat().st_size / 1024:.1f} KB")
        return json_file_path
    
    def log_summary(self, summary_data: dict):
        """Log test summary"""
        with open(self.summary_log_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"TEST SUMMARY - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n")
            
            f.write(f"Model: {summary_data.get('model', 'N/A')}\n")
            f.write(f"Website: {summary_data.get('website', 'N/A')}\n")
            f.write(f"Routes Tested: {summary_data.get('routes_tested', 0)}\n")
            f.write(f"Total URLs Generated: {summary_data.get('total_urls_generated', 0)}\n")
            f.write(f"Total Generation Time: {summary_data.get('total_generation_time', 0):.2f} seconds\n")
            f.write(f"Average URLs/Second: {summary_data.get('avg_urls_per_second', 0):.1f}\n")
            
            # Log test configuration
            f.write(f"\nTEST CONFIGURATION:\n")
            f.write(f"  GPUs Available: {summary_data.get('num_gpus', 0)}\n")
            f.write(f"  Models Directory: {summary_data.get('models_dir', 'N/A')}\n")
            f.write(f"  Spring Data Directory: {summary_data.get('spring_data_dir', 'N/A')}\n")
            
            f.write(f"\n{'='*60}\n\n")
    
    def log_run_records(self, result_data: dict):
        """Log detailed run records for each generation"""
        if 'generation_records' not in result_data:
            return
            
        with open(self.run_records_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"ITERATIVE GENERATION RUN RECORDS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n")
            
            f.write(f"Model: {result_data.get('model', 'N/A')}\n")
            f.write(f"Website: {result_data.get('website', 'N/A')}\n")
            f.write(f"Input Route: {result_data.get('input_route', 'N/A')}\n")
            f.write(f"Total Generations: {len(result_data['generation_records'])}\n")
            f.write(f"Total URLs Generated: {len(result_data.get('extracted_urls', []))}\n")
            f.write(f"Total Generation Time: {result_data.get('generation_time', 0):.2f} seconds\n")
            
            # Log each generation in detail
            for record in result_data['generation_records']:
                f.write(f"\n🔄 GENERATION {record['generation_number']}:\n")
                f.write(f"{'='*60}\n")
                
                # Input prompt
                f.write(f"📝 INPUT PROMPT:\n")
                f.write(f"{record['prompt_used']}\n")
                
                # Raw response
                f.write(f"📤 RAW RESPONSE:\n")
                f.write(f"'{record['raw_response']}'\n")
                
                # Extracted URLs
                f.write(f"🔗 EXTRACTED URLS:\n")
                for j, (url, method) in enumerate(zip(record['extracted_urls'], record['extracted_methods'])):
                    f.write(f"  {j+1:2d}. {method} {url}\n")
                
                # Method 1 matches (100% matches)
                if record['method1_matches']:
                    f.write(f"✅ METHOD 1 MATCHES (100%):\n")
                    for match in record['method1_matches']:
                        f.write(f"  {match['generated_url']} -> {match['source_route']}\n")
                else:
                    f.write(f"❌ METHOD 1 MATCHES: None\n")
                
                # Method 2 matches (partial matches)
                if record['method2_matches']:
                    f.write(f"🔶 METHOD 2 MATCHES (Partial):\n")
                    for match in record['method2_matches']:
                        f.write(f"  {match['generated_url']} -> {match['source_route']} ({match['match_percentage']:.1f}%)\n")
                        if 'match_breakdown' in match:
                            breakdown = match['match_breakdown']
                            f.write(f"    Breakdown: Prefix({breakdown['prefix_match']:.1f}%) + Words({breakdown['word_match']:.1f}%) + Labels({breakdown['label_match']:.1f}%) + Other({breakdown['other_match']:.1f}%)\n")
                else:
                    f.write(f"❌ METHOD 2 MATCHES: None\n")
                
                # Accuracy metrics
                acc = record['accuracy_metrics']
                f.write(f"📊 ACCURACY METRICS:\n")
                f.write(f"  URLs Generated: {acc['urls_generated']}\n")
                f.write(f"  Method 1 Matches: {acc['method1_matches']} ({acc['method1_accuracy']:.1f}%)\n")
                f.write(f"  Method 2 Matches: {acc['method2_matches']} ({acc['method2_accuracy']:.1f}%)\n")
                f.write(f"  Total Matches: {acc['total_matches']} ({acc['generation_accuracy']:.1f}%)\n")
                f.write(f"  Generation Time: {acc['generation_time']:.2f}s\n")
                f.write(f"  Cumulative Accuracy: {acc['cumulative_accuracy']:.1f}%\n")
                
                f.write(f"\n{'-'*60}\n")
            
            f.write(f"\n{'='*80}\n\n")
    
    def get_log_paths(self):
        """Return paths to all log files"""
        return {
            'console_log': str(self.console_log_file),
            'detailed_log': str(self.detailed_log_file),
            'summary_log': str(self.summary_log_file),
            'run_records': str(self.run_records_file),
            'debug_dir': str(self.debug_dir),
            'json_dir': str(self.json_dir)
        }
    
    def capture_output(self):
        """Context manager to capture all console output"""
        class OutputCapture:
            def __init__(self, logger, console_log_file):
                self.logger = logger
                self.console_log_file = console_log_file
                self.original_stdout = sys.stdout
                self.original_stderr = sys.stderr
                self.stdout_buffer = io.StringIO()
                self.stderr_buffer = io.StringIO()
            
            def __enter__(self):
                # Redirect stdout and stderr to buffers
                sys.stdout = self.stdout_buffer
                sys.stderr = self.stderr_buffer
                return self
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                # Restore original stdout and stderr
                sys.stdout = self.original_stdout
                sys.stderr = self.original_stderr
                
                # Get captured output
                stdout_content = self.stdout_buffer.getvalue()
                stderr_content = self.stderr_buffer.getvalue()
                
                # Write to console log file
                with open(self.console_log_file, 'a', encoding='utf-8') as f:
                    if stdout_content:
                        f.write(stdout_content)
                    if stderr_content:
                        f.write(f"\n[STDERR]\n{stderr_content}\n")
                
                # Also write to console (so user still sees output)
                if stdout_content:
                    self.original_stdout.write(stdout_content)
                if stderr_content:
                    self.original_stderr.write(stderr_content)
                
                # Close buffers
                self.stdout_buffer.close()
                self.stderr_buffer.close()
            
            def flush_and_log(self):
                """Flush current buffer content and log it, then restore for input"""
                # Get current content
                stdout_content = self.stdout_buffer.getvalue()
                stderr_content = self.stderr_buffer.getvalue()
                
                if stdout_content or stderr_content:
                    # Write to console log file
                    with open(self.console_log_file, 'a', encoding='utf-8') as f:
                        if stdout_content:
                            f.write(stdout_content)
                        if stderr_content:
                            f.write(f"\n[STDERR]\n{stderr_content}\n")
                    
                    # Write to console
                    if stdout_content:
                        self.original_stdout.write(stdout_content)
                    if stderr_content:
                        self.original_stderr.write(stderr_content)
                    
                    # Clear buffers
                    self.stdout_buffer = io.StringIO()
                    self.stderr_buffer = io.StringIO()
                
                # Temporarily restore original stdout for input
                sys.stdout = self.original_stdout
                sys.stderr = self.original_stderr
            
            def resume_capture(self):
                """Resume output capture after input"""
                sys.stdout = self.stdout_buffer
                sys.stderr = self.stderr_buffer
        
        return OutputCapture(self, self.console_log_file)

class DebugTest:
    """Simple debug test class for step-by-step validation with logging"""
    
    def __init__(self, custom_output_dir=None):
        print("🔧 Initializing Debug Test...")
        print("=" * 60)
        
        # Store custom output directory
        self.custom_output_dir = custom_output_dir
        
        # Use absolute paths for config - but keep models_dir separate from validation output
        self.models_dir = MODELS_DIR  # This is the real models directory
        self.spring_data_dir = SPRING_DATA_DIR
        
        # Create a temporary config just for logging
        temp_config = ValidationConfig(output_dir=str(MODELS_DIR), spring_data_dir=str(SPRING_DATA_DIR))
        self.logger = temp_config.logger
        
        # Initialize debug logger (will be recreated with proper model/website names later)
        self.debug_logger = None
        
        # Set global reference for Ctrl+C handling
        global current_debug_logger
        current_debug_logger = None
        
        # Initialize stacking strategy (default to option 2 - use matched URLs as next input)
        self.stacking_strategy = 2
        
        # Check GPU availability
        try:
            self.num_gpus = check_gpu_availability()
            print(f"✅ Found {self.num_gpus} GPUs")
        except SystemExit:
            print("⚠️  No GPUs available, using CPU (may be slow)")
            self.num_gpus = 0
        
        # Initialize components with correct paths
        print("\n📂 Loading components...")
        print(f"   🤖 Models directory: {self.models_dir}")
        print(f"   🌐 Spring data directory: {self.spring_data_dir}")
        
        self.model_manager = ModelManager(self.models_dir, max(1, self.num_gpus))
        self.data_loader = SpringDataLoader(self.spring_data_dir)
        
        # Validate data
        if not self.data_loader.validate_data():
            raise ValueError("❌ Data validation failed")
        
        print("✅ Debug test initialized successfully")
        print(f"   🤖 Models available: {self.model_manager.get_model_count()}")
        print(f"   🌐 Websites available: {self.data_loader.get_website_count()}")
        print(f"   🖥️  GPUs: {self.num_gpus}")
        
        # Show output folder paths
        print(f"\n📁 OUTPUT FOLDER PATHS:")
        print(f"   📂 Will be shown after test starts.")
        
        # Log initialization summary only if logger exists
        if self.debug_logger is not None:
            self.debug_logger.log_summary({
                'model': 'N/A',
                'website': 'N/A',
                'routes_tested': 0,
                'total_urls_generated': 0,
                'total_generation_time': 0,
                'avg_urls_per_second': 0,
                'num_gpus': self.num_gpus,
                'models_dir': str(self.models_dir),
                'spring_data_dir': str(self.spring_data_dir)
            })
    
    def _create_sub_logger(self, subfolder_name, model_name=None, website_name=None, use_timestamp=True):
        """Create a sub-logger within the main validation output directory"""
        # Create a new DebugLogger instance with model and website names if provided
        # For run_X folders, don't use timestamp to avoid random numbers
        if subfolder_name.startswith("run_"):
            use_timestamp_for_logger = False
        else:
            use_timestamp_for_logger = use_timestamp
            
        sub_logger = DebugLogger(Path.cwd(), model_name, website_name, self.custom_output_dir, use_timestamp_for_logger)
        
        # Set the validation output directory to the main one (don't create a new one)
        # Use custom output directory if provided, otherwise use default
        if self.custom_output_dir:
            sub_logger.validation_output_dir = Path(self.custom_output_dir)
        else:
            # Use absolute path to project root for Docker container compatibility
            sub_logger.validation_output_dir = Path("/workspace/validation_output")
        sub_logger.output_dir = sub_logger.validation_output_dir
        
        # Create proper folder structure: model-website specific folder first, then subfolder
        if model_name and website_name:
            # Sanitize names for valid folder names (replace invalid characters)
            safe_model_name = model_name.replace('/', '_').replace('\\', '_').replace(':', '_')
            safe_website_name = website_name.replace('/', '_').replace('\\', '_').replace(':', '_')
            
            # Create model-website specific folder
            model_website_folder = sub_logger.validation_output_dir / f"test_{safe_model_name}_{safe_website_name}"
            model_website_folder.mkdir(exist_ok=True)
            
            # Create subfolder inside the model-website folder
            # For run_X folders, create them directly in the model-website folder
            if subfolder_name.startswith("run_"):
                sub_logger.debug_dir = model_website_folder / subfolder_name
            else:
                # For other subfolders, create them as before
                sub_logger.debug_dir = model_website_folder / subfolder_name
        else:
            # Fallback: create subfolder directly in validation output directory
            sub_logger.debug_dir = sub_logger.validation_output_dir / subfolder_name
        
        sub_logger.debug_dir.mkdir(exist_ok=True)
        
        # Set up log file paths (use standard names for sub-loggers)
        sub_logger.console_log_file = sub_logger.debug_dir / "console_output.txt"
        sub_logger.detailed_log_file = sub_logger.debug_dir / "detailed_results.txt"
        sub_logger.summary_log_file = sub_logger.debug_dir / "summary.txt"
        sub_logger.run_records_file = sub_logger.debug_dir / "run_records.txt"
        
        # Initialize log files
        sub_logger._init_log_files()
        
        # Print detailed information about where files are being saved
        print(f"\n📁 OUTPUT FILES CREATED:")
        print(f"   📂 Main Output Directory: {sub_logger.validation_output_dir}")
        if model_name and website_name:
            print(f"   📂 Model-Website Folder: {sub_logger.debug_dir.parent}")
        print(f"   📂 Run Directory: {sub_logger.debug_dir}")
        print(f"   📄 Console Output: {sub_logger.console_log_file}")
        print(f"   📄 Detailed Results: {sub_logger.detailed_log_file}")
        print(f"   📄 Summary: {sub_logger.summary_log_file}")
        print(f"   📄 Run Records: {sub_logger.run_records_file}")
        print(f"   📂 JSON Directory: {sub_logger.json_dir}")
        if model_name and website_name:
            print(f"   📄 JSON files will be saved as: {model_name}_{website_name}_*.json")
        
        return sub_logger
    
    def select_test_model(self):
        """Select one model for testing, with interactive model selection"""
        models = self.model_manager.get_models()
        
        # Extra debug: show all candidate model folders in output dir
        print(f"\n🔍 Scanning model folders in: {self.models_dir}")
        
        # Categorize all folders
        normal_models = []
        seeddialog_models = []
        distributed_models = []
        other_models = []
        
        for folder in sorted(Path(self.models_dir).iterdir()):
            if folder.is_dir() and folder.name != "progress":
                name = folder.name
                if name.startswith("seeddialog_"):
                    seeddialog_models.append(folder)
                elif "_distributed_" in name:
                    distributed_models.append(folder)
                elif "_fixed_" in name:
                    normal_models.append(folder)
                else:
                    other_models.append(folder)
        
        print(f"\n📊 MODEL FOLDER ANALYSIS:")
        print(f"   Normal models: {len(normal_models)}")
        print(f"   SeedDialog models: {len(seeddialog_models)}")
        print(f"   Distributed models: {len(distributed_models)}")
        print(f"   Other models: {len(other_models)}")
        
        # Create a list of all available models with their info
        all_models = []
        
        def filter_complete_models(models, model_type):
            """Filter models to show only complete ones, keeping latest timestamp for same names"""
            complete_models = []
            name_to_latest = {}  # Track latest model for each base name
            
            for model in models:
                has_adapter = (model / "adapter_model.safetensors").exists()
                has_config = (model / "adapter_config.json").exists()
                has_tokenizer = (model / "tokenizer.json").exists()
                
                if all([has_adapter, has_config, has_tokenizer]):
                    # Extract base name (without timestamp) for comparison
                    base_name = model.name
                    if '_' in model.name:
                        # Try to extract base name by removing timestamp suffix
                        parts = model.name.split('_')
                        if len(parts) >= 2:
                            # Check if the last two parts form a timestamp (YYYYMMDD_HHMMSS)
                            if len(parts) >= 2 and len(parts[-2]) == 8 and parts[-2].isdigit() and len(parts[-1]) == 6 and parts[-1].isdigit():
                                base_name = '_'.join(parts[:-2])
                            # Check if the last part is a simple timestamp
                            elif len(parts[-1]) == 6 and parts[-1].isdigit():
                                base_name = '_'.join(parts[:-1])
                            # Check if the last part is a simple number
                            elif parts[-1].isdigit():
                                base_name = '_'.join(parts[:-1])
                    
                    # Keep only the latest model for each base name
                    if base_name not in name_to_latest or model.name > name_to_latest[base_name].name:
                        name_to_latest[base_name] = model
            
            return list(name_to_latest.values())
        
        # Add normal models (only complete ones, latest timestamp for same names)
        if normal_models:
            complete_normal_models = filter_complete_models(normal_models, 'normal')
            complete_normal_models.sort(key=lambda x: x.name, reverse=True)
            print(f"\n✅ Normal Models (Complete only, latest timestamp):")
            for i, model in enumerate(complete_normal_models):
                print(f"   {len(all_models)+1:2d}. {model.name}")
                all_models.append({
                    'name': model.name,
                    'path': str(model),
                    'type': 'normal',
                    'status': "✅ Complete",
                    'folder': model
                })
        
        # Add seeddialog models (only complete ones, latest timestamp for same names)
        if seeddialog_models:
            complete_seeddialog_models = filter_complete_models(seeddialog_models, 'seeddialog')
            complete_seeddialog_models.sort(key=lambda x: x.name, reverse=True)
            print(f"\n✅ SeedDialog Models (Complete only, latest timestamp):")
            for i, model in enumerate(complete_seeddialog_models):
                print(f"   {len(all_models)+1:2d}. {model.name}")
                all_models.append({
                    'name': model.name,
                    'path': str(model),
                    'type': 'seeddialog',
                    'status': "✅ Complete",
                    'folder': model
                })
        
        # Add distributed models (only complete ones, latest timestamp for same names)
        if distributed_models:
            complete_distributed_models = filter_complete_models(distributed_models, 'distributed')
            complete_distributed_models.sort(key=lambda x: x.name, reverse=True)
            print(f"\n✅ Distributed Models (Complete only, latest timestamp):")
            for i, model in enumerate(complete_distributed_models):
                print(f"   {len(all_models)+1:2d}. {model.name}")
                all_models.append({
                    'name': model.name,
                    'path': str(model),
                    'type': 'distributed',
                    'status': "✅ Complete",
                    'folder': model
                })
        
        if not all_models:
            raise ValueError("❌ No models found in output directory")
        
        # Interactive model selection
        print(f"\n🎯 MODEL SELECTION:")
        print(f"   Available models: {len(all_models)}")
        print(f"   Enter a number (1-{len(all_models)}) to select a model")
        print(f"   Or enter 'auto' to automatically select the first complete model")
        print(f"   Or enter 'all' to run all {len(all_models)} models")
        print(f"   Or enter 'list' to see all models")
        print(f"   Or enter 'raw' to use a pure non-fine-tuned (raw) HuggingFace model")
        print(f"   Or enter 'rawall' to use ALL specified raw HuggingFace models")
        print(f"   Or enter a comma-separated list of numbers to select multiple models")
        
        # Get the output capture instance if we're in a capture context
        output_capture = getattr(self, '_output_capture', None)
        
        while True:
            # Flush and log current output before input
            if output_capture:
                output_capture.flush_and_log()
            
            choice = input(f"\nEnter your choice (1-{len(all_models)}/auto/list/raw/rawall): ").strip().lower()
            
            # Resume capture after input
            if output_capture:
                output_capture.resume_capture()
            
            if choice == 'auto':
                # All models are complete now, select the first one
                if all_models:
                    selected_model_info = all_models[0]
                    break
                else:
                    print("❌ No complete models found!")
                    continue
                
            elif choice == 'all':
                # Return all models for batch processing
                return all_models
                
            elif choice == 'list':
                print(f"\n📋 ALL AVAILABLE MODELS:")
                for i, model in enumerate(all_models):
                    print(f"   {i+1:2d}. {model['name']} ({model['type']}) - {model['status']}")
                continue
            
            elif choice == 'raw':
                print("\n🧪 Raw Model Selection: Enter the HuggingFace model name (e.g., 'gpt2', 'distilgpt2', 'qwen3-0.6b', etc.)")
                base_model = input("Enter base model name: ").strip()
                if not base_model:
                    print("❌ Model name cannot be empty.")
                    continue
                timestamp = get_utc8_timestamp()
                # Set output directory for raw model results - use custom output directory if provided
                if self.custom_output_dir:
                    raw_output_dir = self.custom_output_dir / f"raw_{base_model}_{timestamp}"
                else:
                    raw_output_dir = Path("/workspace/validation_output") / f"raw_{base_model}_{timestamp}"
                raw_output_dir.mkdir(parents=True, exist_ok=True)
                # Set up a DebugLogger for this raw model
                self.debug_logger = DebugLogger(raw_output_dir, base_model, None)
                global current_debug_logger
                current_debug_logger = self.debug_logger
                selected_model = {
                    'name': f'raw_{base_model}_{timestamp}',
                    'path': base_model,  # For raw models, path is the HuggingFace model name
                    'type': 'raw',
                    'base_model': base_model,
                    'timestamp': timestamp
                }
                print(f"\n🎯 Selected Raw Model: {selected_model['name']}")
                print(f"   Type: {selected_model['type']}")
                print(f"   Base: {selected_model['base_model']}")
                print(f"   Path: {selected_model['path']}")
                print(f"   Status: Raw (non-fine-tuned)")
                return selected_model
            
            elif choice == 'rawall':
                print("\n🧪 RawAll Model Selection: Enter comma-separated HuggingFace model names (e.g., 'gpt2,distilgpt2,qwen3-0.6b') or type 'all' for the default set.")
                base_models = input("Enter base model names (comma-separated, or 'all'): ").strip()
                if not base_models or base_models.lower() == 'all':
                    # Use default set with correct HuggingFace identifiers
                    base_model_list = [
                        'gpt2',
                        'distilgpt2',
                        'Qwen/Qwen3-0.6B',
                        'Qwen/Qwen3-4B',
                        'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
                        'microsoft/phi-2',
                        'tiiuae/falcon-7b'
                    ]
                    print(f"\nUsing default raw models: {', '.join(base_model_list)}")
                else:
                    base_model_list = [m.strip() for m in base_models.split(',') if m.strip()]
                if not base_model_list:
                    print("❌ No valid model names entered.")
                    continue
                raw_models = []
                for base_model in base_model_list:
                    timestamp = get_utc8_timestamp()
                    # Use custom output directory if provided
                    if self.custom_output_dir:
                        raw_output_dir = self.custom_output_dir / f"raw_{base_model.replace('/', '_')}_{timestamp}"
                    else:
                        raw_output_dir = Path("/workspace/validation_output") / f"raw_{base_model.replace('/', '_')}_{timestamp}"
                    raw_output_dir.mkdir(parents=True, exist_ok=True)
                    # No need to set self.debug_logger here; will be set per test
                    raw_models.append({
                        "name": f"raw_{base_model.replace('/', '_')}_{timestamp}",
                        "path": base_model,
                        "type": 'raw',
                        "base_model": base_model,
                        "timestamp": timestamp
                    })
                print(f"\n🎯 Selected Raw Models:")
                for m in raw_models:
                    print(f"   {m['name']} (raw)")
                return raw_models
            
            elif ',' in choice:
                # Handle multiple model selection
                indices = choice.split(',')
                selected_models = []
                for index in indices:
                    index = index.strip()
                    if index.isdigit():
                        idx = int(index) - 1
                        if 0 <= idx < len(all_models):
                            selected_models.append(all_models[idx])
                        else:
                            print(f"❌ Invalid number: {index}. Please enter a valid model number.")
                            return None
                    else:
                        print(f"❌ Invalid input: {index}. Please enter numbers only.")
                        return None
                return selected_models
            
            elif choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(all_models):
                    selected_model_info = all_models[idx]
                    break
                else:
                    print(f"❌ Invalid number. Please enter 1-{len(all_models)}")
                    continue
            else:
                print("❌ Invalid input. Please enter a number, 'auto', 'list', 'raw', or 'rawall'")
                continue
        
        # Convert to ModelManager format
        selected_model = {
            'name': selected_model_info['name'],
            'path': selected_model_info['path'],
            'type': selected_model_info['type'],
            'base_model': selected_model_info['name'].split('_')[0] if selected_model_info['type'] == 'normal' else selected_model_info['name'].split('_')[1],
            'timestamp': selected_model_info['name'].split('_')[-1] if '_' in selected_model_info['name'] else ''
        }
        
        print(f"\n🎯 Selected Model: {selected_model['name']}")
        print(f"   Type: {selected_model['type']}")
        print(f"   Base: {selected_model['base_model']}")
        print(f"   Path: {selected_model['path']}")
        print(f"   Status: {selected_model_info['status']}")
        
        return selected_model
    
    def select_test_website(self):
        """Select one website for testing with interactive selection"""
        websites = self.data_loader.get_websites()
        
        if not websites:
            raise ValueError("❌ No websites found in Spring data")
        
        print(f"\n🌐 WEBSITE SELECTION:")
        print(f"   Available websites: {len(websites)}")
        print(f"   Enter a number (1-{len(websites)}) to select a website")
        print(f"   Or enter 'auto' to automatically select the first website")
        print(f"   Or enter 'all' to run all {len(websites)} websites")
        print(f"   Or enter 'list' to see all websites")
        print(f"   Or enter 'top100' to select the top 100 websites with the most routes")
        
        # Show first 10 websites as examples
        print(f"\n📋 Sample Websites:")
        for i, website in enumerate(websites[:10]):
            route_count = len(website['routes'])
            print(f"   {i+1:2d}. {website['repository']} ({route_count} routes)")
        if len(websites) > 10:
            print(f"   ... and {len(websites) - 10} more websites")
        
        # Get the output capture instance if we're in a capture context
        output_capture = getattr(self, '_output_capture', None)
        
        while True:
            # Flush and log current output before input
            if output_capture:
                output_capture.flush_and_log()
            
            choice = input(f"\nEnter your choice (1-{len(websites)}/auto/list/top100): ").strip().lower()
            
            # Resume capture after input
            if output_capture:
                output_capture.resume_capture()
            
            if choice == 'auto':
                selected_website = websites[0]
                break
                
            elif choice == 'all':
                # Return all websites for batch processing
                return websites
                
            elif choice == 'list':
                print(f"\n📋 ALL AVAILABLE WEBSITES:")
                for i, website in enumerate(websites):
                    route_count = len(website['routes'])
                    print(f"   {i+1:3d}. {website['repository']} ({route_count} routes)")
                continue
                
            elif choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(websites):
                    selected_website = websites[idx]
                    break
                else:
                    print(f"❌ Invalid number. Please enter 1-{len(websites)}")
                    continue
            elif choice == 'top100':
                # Sort websites by the number of routes in descending order
                sorted_websites = sorted(websites, key=lambda w: len(w['routes']), reverse=True)
                # Select the top 100 websites
                top_100_websites = sorted_websites[:100]
                return top_100_websites
            else:
                print("❌ Invalid input. Please enter a number, 'auto', 'list', 'top100'")
                continue
        
        print(f"\n🎯 Selected Website: {selected_website['repository']}")
        print(f"   Routes: {len(selected_website['routes'])}")
        
        # Show some sample routes
        print(f"   Sample routes:")
        for i, route in enumerate(selected_website['routes'][:5]):
            print(f"     {i+1}. {route['method']} {route['path']}")
        if len(selected_website['routes']) > 5:
            print(f"     ... and {len(selected_website['routes']) - 5} more")
        
        return selected_website
    
    def generate_prompt(self, route, matched_urls_with_methods=None, include_initial_url=True):
        """Generate a prompt for URL generation"""
        if matched_urls_with_methods:
            # Enhanced prompt with matched URLs and their HTTP methods
            matched_urls_text = "\n".join([f"{method} {url}" for method, url in matched_urls_with_methods])
            
            if include_initial_url:
                # Include initial route
                return f"""Input:
{route['method']} {route['path']}
{matched_urls_text}

Output:"""
            else:
                # Only include matched URLs (for strategy 2)
                return f"""Input:
{matched_urls_text}

Output:"""
        else:
            # Basic prompt
            if include_initial_url:
                return f"""Input:
{route['method']} {route['path']}

Output:"""
            else:
                # No initial URL and no matched URLs (fallback for strategy 2)
                return f"""Input:
{route['method']} {route['path']}

Output:"""
    
    def compare_urls_advanced(self, generated_urls, website_routes):
        """Advanced URL comparison with two methods"""
        method1_matches = []  # 100% exact or label matches
        method2_matches = []  # Partial matches with percentage
        
        for gen_url in generated_urls:
            best_match = None
            best_percentage = 0
            
            for route in website_routes:
                source_path = route['path']
                
                # Method 1: Exact match or label substitution match
                if self._is_exact_or_label_match(gen_url, source_path):
                    method1_matches.append({
                        'generated_url': gen_url,
                        'source_route': f"{route['method']} {source_path}",
                        'match_type': 'exact_or_label'
                    })
                    break
                
                # Method 2: Partial match with percentage
                match_percentage, match_breakdown = self._calculate_partial_match_percentage(gen_url, source_path)
                if match_percentage > best_percentage and match_percentage >= 30:  # Minimum 30% threshold
                    best_percentage = match_percentage
                    best_match = route
                    best_breakdown = match_breakdown
            
            # Add best partial match if found
            if best_match and best_percentage >= 30:
                method2_matches.append({
                    'generated_url': gen_url,
                    'source_route': f"{best_match['method']} {best_match['path']}",
                    'match_percentage': best_percentage,
                    'match_type': 'partial',
                    'match_breakdown': best_breakdown
                })
        
        return method1_matches, method2_matches
    
    def _is_exact_or_label_match(self, gen_url, source_path):
        """Check for exact match or label substitution match"""
        # Direct exact match
        if gen_url == source_path:
            return True
        
        # Label substitution match (e.g., /users/123 vs /users/<PARAM>)
        gen_parts = gen_url.split('/')
        source_parts = source_path.split('/')
        
        if len(gen_parts) != len(source_parts):
            return False
        
        for gen_part, source_part in zip(gen_parts, source_parts):
            if source_part.startswith('<') and source_part.endswith('>'):
                # This is a parameter label, accept any value
                continue
            elif gen_part != source_part:
                return False
        
        return True
    
    def _calculate_partial_match_percentage(self, gen_url, source_path):
        """Calculate partial match percentage between two URLs with detailed breakdown"""
        # Normalize URLs
        gen_path = gen_url.strip('/')
        source_path = source_path.strip('/')
        
        if not gen_path or not source_path:
            return 0, {
                'prefix_match': 0,
                'word_match': 0,
                'label_match': 0,
                'other_match': 0,
                'total_score': 0
            }
        
        # Split into segments
        gen_segments = gen_path.split('/')
        source_segments = source_path.split('/')
        
        # 1. Calculate prefix match (correct sequence)
        min_len = min(len(gen_segments), len(source_segments))
        prefix_match = 0
        
        for i in range(min_len):
            if gen_segments[i] == source_segments[i]:
                prefix_match += 1
            else:
                break
        
        # Calculate prefix match score
        max_depth = max(len(gen_segments), len(source_segments))
        prefix_score = (prefix_match / max_depth) * 100 if max_depth > 0 else 0
        
        # 2. Calculate word overlap (any order)
        gen_words = set(gen_path.replace('/', ' ').split())
        source_words = set(source_path.replace('/', ' ').split())
        
        # Remove common words that might be noise
        noise_words = {'api', 'get', 'post', 'put', 'delete', 'patch'}
        gen_words = gen_words - noise_words
        source_words = source_words - noise_words
        
        word_overlap_score = 0
        if gen_words and source_words:
            word_overlap = len(gen_words.intersection(source_words))
            word_overlap_score = (word_overlap / max(len(gen_words), len(source_words))) * 100
        
        # 3. Calculate label substitution match
        label_match_score = 0
        if len(gen_segments) == len(source_segments):
            label_matches = 0
            for gen_part, source_part in zip(gen_segments, source_segments):
                if source_part.startswith('<') and source_part.endswith('>'):
                    # This is a parameter label, count as match
                    label_matches += 1
                elif gen_part == source_part:
                    # Exact match
                    label_matches += 1
            
            label_match_score = (label_matches / len(gen_segments)) * 100 if gen_segments else 0
        
        # 4. Other matching factors (length similarity, common patterns, etc.)
        other_match_score = 0
        
        # Length similarity
        length_diff = abs(len(gen_segments) - len(source_segments))
        max_len = max(len(gen_segments), len(source_segments))
        if max_len > 0:
            length_similarity = (1 - length_diff / max_len) * 100
            other_match_score += length_similarity * 0.3
        
        # Common pattern matching (e.g., both have numbers, both have specific words)
        gen_has_numbers = any(any(c.isdigit() for c in part) for part in gen_segments)
        source_has_numbers = any(any(c.isdigit() for c in part) for part in source_segments)
        if gen_has_numbers == source_has_numbers:
            other_match_score += 10
        
        # Both have same HTTP method patterns
        gen_has_http_methods = any(method in gen_path.lower() for method in ['get', 'post', 'put', 'delete'])
        source_has_http_methods = any(method in source_path.lower() for method in ['get', 'post', 'put', 'delete'])
        if gen_has_http_methods == source_has_http_methods:
            other_match_score += 5
        
        # Cap other match score
        other_match_score = min(other_match_score, 20)
        
        # Combine scores with weights
        # Prefix matching is most important (correct sequence)
        # Word overlap is second (semantic similarity)
        # Label matching is third (parameter substitution)
        # Other factors are least important (general patterns)
        combined_score = (
            prefix_score * 0.5 +      # 50% weight
            word_overlap_score * 0.3 + # 30% weight
            label_match_score * 0.15 + # 15% weight
            other_match_score * 0.05   # 5% weight
        )
        
        # Create detailed breakdown
        breakdown = {
            'prefix_match': prefix_score,
            'word_match': word_overlap_score,
            'label_match': label_match_score,
            'other_match': other_match_score,
            'total_score': combined_score
        }
        
        return combined_score, breakdown
    
    def test_single_generation(self, model_info, website, num_generations=5):
        """Test single generation with detailed output and logging"""
        # Reset logger to ensure fresh logger for each test
        self.debug_logger = None
        
        # Delayed logger creation
        if self.debug_logger is None:
            self.debug_logger = DebugLogger(Path.cwd(), model_info['name'], website['repository'])
            global current_debug_logger
            current_debug_logger = self.debug_logger
        
        # Use output capture to log all console output
        with self.debug_logger.capture_output():
            print(f"\n🧪 Testing Single Generation")
            print("=" * 60)
        
        # Select a random route from the website
        selected_route = random.choice(website['routes'])
        print(f"🎲 Randomly selected route:")
        print(f"   Method: {selected_route['method']}")
        print(f"   Path: {selected_route['path']}")
        print(f"   File: {selected_route['file_path']}")
        
        # Generate prompt
        prompt = self.generate_prompt(selected_route)
        print(f"\n📝 Generated Prompt:")
        print(f"   '{prompt}'")
        
        # Load model on target GPU (or CPU if no GPU)
        gpu_id = getattr(self, 'target_gpu_id', 0) if self.num_gpus > 0 else 0
        print(f"\n🤖 Loading model on GPU {gpu_id}...")
        
        try:
            model, tokenizer = self.model_manager.get_model(model_info, gpu_id)
            if model is None or tokenizer is None:
                raise ValueError("Failed to load model")
            print("✅ Model loaded successfully")
            
            # Generate URLs
            print(f"\n🚀 Generating {num_generations} responses...")
            start_time = time.time()
            
            generated_responses = self.model_manager.generate_urls(
                model_info, prompt, num_generations, gpu_id, 
                batch_size=1,  # Use batch size 1 for detailed debugging
                model_name=model_info['name'], 
                website=website['repository']
            )
            
            generation_time = time.time() - start_time
            print(f"✅ Generation completed in {generation_time:.2f} seconds")
            
            # Display raw responses
            print(f"\n📤 Raw Generated Responses:")
            print("-" * 40)
            for i, response in enumerate(generated_responses):
                print(f"Response {i+1}: '{response}'")
            
            # Extract URLs and methods
            print(f"\n🔗 URL Extraction Results:")
            print("-" * 40)
            all_urls = []
            all_methods = []
            generation_records = []  # Add detailed generation records
            
            for i, response in enumerate(generated_responses):
                print(f"\nProcessing Response {i+1}:")
                print(f"   Raw: '{response}'")
                
                urls, methods = _extract_urls_and_methods_from_response(response)
                all_urls.extend(urls)
                all_methods.extend(methods)
                
                print(f"   Extracted URLs: {len(urls)}")
                print(f"   Extracted Methods: {len(methods)}")
                
                for j, (url, method) in enumerate(zip(urls, methods)):
                    print(f"     {j+1}. {method} {url}")
                
                if not urls:
                    print(f"     ⚠️  No URLs extracted from this response")
                
                # Create detailed generation record
                generation_record = {
                    'generation_number': i + 1,
                    'prompt_used': prompt,
                    'raw_response': response,
                    'extracted_urls': urls,
                    'extracted_methods': methods,
                    'generation_time': generation_time / len(generated_responses),  # Approximate time per generation
                    'accuracy_metrics': {
                        'urls_generated': len(urls),
                        'method1_matches': 0,  # Single generation doesn't do matching
                        'method2_matches': 0,
                        'total_matches': 0,
                        'generation_accuracy': 0,
                        'method1_accuracy': 0,
                        'method2_accuracy': 0,
                        'cumulative_accuracy': 0
                    }
                }
                generation_records.append(generation_record)
            
            # Summary
            print(f"\n📊 Generation Summary:")
            print("-" * 40)
            print(f"   Model: {model_info['name']}")
            print(f"   Website: {website['repository']}")
            print(f"   Input Route: {selected_route['method']} {selected_route['path']}")
            print(f"   Total Responses: {len(generated_responses)}")
            print(f"   Total URLs Extracted: {len(all_urls)}")
            print(f"   Generation Time: {generation_time:.2f} seconds")
            print(f"   URLs per Second: {len(all_urls)/generation_time:.1f}")
            
            if all_urls:
                print(f"\n🎯 All Extracted URL-Method Pairs:")
                for i, (url, method) in enumerate(zip(all_urls, all_methods)):
                    print(f"   {i+1:2d}. {method} {url}")
            else:
                print(f"\n⚠️  No URLs were extracted from any response!")
            
            # Create result data for logging with detailed generation records
            result_data = {
                'model': model_info['name'],
                'website': website['repository'],
                'input_route': f"{selected_route['method']} {selected_route['path']}",
                'prompt': prompt,
                'raw_responses': generated_responses,
                'extracted_urls': all_urls,
                'extracted_methods': all_methods,
                'generation_time': generation_time,
                'urls_per_second': len(all_urls)/generation_time if generation_time > 0 else 0,
                'existing_routes': website['routes'],  # Add existing routes for reference
                'advanced_matching': False,  # Single generation doesn't do matching
                'total_matches': 0,
                'match_rate': 0,
                'overall_accuracy': 0,
                'overall_method1_accuracy': 0,
                'overall_method2_accuracy': 0,
                'generation_records': generation_records  # Add detailed generation records
            }
            
            # Log the detailed result
            self.debug_logger.log_detailed_result(result_data)
            
            # Save detailed result as JSON
            run_number = getattr(self.debug_logger, 'current_run_number', None)
            json_file_path = self.debug_logger.save_detailed_result_json(result_data, run_number)
            
            # Log run records separately
            self.debug_logger.log_run_records(result_data)
            
            return result_data
            
        except Exception as e:
            print(f"❌ Error during generation: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def test_multiple_routes(self, model_info, website, num_routes=3, generations_per_route=3):
        """Test generation with multiple random routes"""
        # Reset logger to ensure fresh logger for each test
        self.debug_logger = None
        
        # Delayed logger creation
        if self.debug_logger is None:
            self.debug_logger = DebugLogger(Path.cwd(), model_info['name'], website['repository'], self.custom_output_dir)
            global current_debug_logger
            current_debug_logger = self.debug_logger
            
        # Use output capture to log all console output
        with self.debug_logger.capture_output():
            print(f"\n🧪 Testing Multiple Routes ({num_routes} routes, {generations_per_route} generations each)")
            print("=" * 80)
        
        results = []
        all_generation_records = []  # Collect all generation records
        
        for route_num in range(num_routes):
            print(f"\n🔄 Route Test {route_num + 1}/{num_routes}")
            print("-" * 60)
            
            result = self.test_single_generation(model_info, website, generations_per_route)
            if result:
                results.append(result)
                # Add generation records from this route test
                if 'generation_records' in result:
                    all_generation_records.extend(result['generation_records'])
            
            print(f"\n{'='*60}")
        
        # Final summary
        print(f"\n📈 Final Test Summary:")
        print("=" * 60)
        print(f"   Model: {model_info['name']}")
        print(f"   Website: {website['repository']}")
        print(f"   Routes Tested: {len(results)}")
        print(f"   Total URLs Generated: {sum(len(r['extracted_urls']) for r in results)}")
        print(f"   Total Generation Time: {sum(r['generation_time'] for r in results):.2f} seconds")
        
        avg_urls_per_second = sum(r['urls_per_second'] for r in results) / len(results) if results else 0
        print(f"   Average URLs/Second: {avg_urls_per_second:.1f}")
        
        # Create comprehensive result with all generation records
        comprehensive_result = {
            'model': model_info['name'],
            'website': website['repository'],
            'test_type': 'multiple_routes',
            'num_routes': num_routes,
            'generations_per_route': generations_per_route,
            'routes_tested': len(results),
            'total_urls_generated': sum(len(r['extracted_urls']) for r in results),
            'total_generation_time': sum(r['generation_time'] for r in results),
            'avg_urls_per_second': avg_urls_per_second,
            'existing_routes': website['routes'],
            'advanced_matching': False,
            'total_matches': 0,
            'match_rate': 0,
            'overall_accuracy': 0,
            'overall_method1_accuracy': 0,
            'overall_method2_accuracy': 0,
            'generation_records': all_generation_records,  # All generation records from all routes
            'route_results': results  # Individual route results
        }
        
        # Log final summary
        summary_data = {
            'model': model_info['name'],
            'website': website['repository'],
            'routes_tested': len(results),
            'total_urls_generated': sum(len(r['extracted_urls']) for r in results),
            'total_generation_time': sum(r['generation_time'] for r in results),
            'avg_urls_per_second': avg_urls_per_second
        }
        self.debug_logger.log_summary(summary_data)
        
        # Log detailed result with all generation records
        self.debug_logger.log_detailed_result(comprehensive_result)
        
        # Save detailed result as JSON
        run_number = getattr(self.debug_logger, 'current_run_number', None)
        json_file_path = self.debug_logger.save_detailed_result_json(comprehensive_result, run_number)
        
        return comprehensive_result

    def test_iterative_generation(self, model_info, website, max_generations=100, resume_matched_urls=None):
        """Test iterative generation with route matching until URL target is reached"""
        # Only reset logger if none is provided (for standalone testing)
        if self.debug_logger is None:
            self.debug_logger = DebugLogger(Path.cwd(), model_info['name'], website['repository'], self.custom_output_dir)
            global current_debug_logger
            current_debug_logger = self.debug_logger
            
        # Use output capture to log all console output
        with self.debug_logger.capture_output():
            print(f"\n🧪 Testing Iterative Generation with Route Matching")
            if resume_matched_urls:
                print(f"🔄 RESUMING with {len(resume_matched_urls)} matched URLs from previous run")
            print("=" * 80)
        
        # Show stacking strategy
        stacking_names = {
            1: "Stack to next input (combine initial URL with previous generation matched URLs)",
            2: "Use generated matched URLs as next input (no initial URL, backtrack on no matches)",
            3: "Hybrid approach (use initial URL + matched URLs, backtrack on no matches)"
        }
        print(f"🔄 Stacking Strategy: {self.stacking_strategy} - {stacking_names[self.stacking_strategy]}")
        
        # Select a random route from the website
        selected_route = random.choice(website['routes'])
        print(f"🎲 Randomly selected route:")
        print(f"   Method: {selected_route['method']}")
        print(f"   Path: {selected_route['path']}")
        print(f"   File: {selected_route['file_path']}")
        
        # Calculate target number of URLs (10x source routes)
        target_urls = len(website['routes']) * 10
        print(f"\n🎯 GENERATION TARGET:")
        print(f"   Source Routes: {len(website['routes'])}")
        print(f"   Target URLs: {target_urls} (10x source routes)")
        print(f"   Max Generations: {max_generations}")
        
        # Show all existing routes from the source file for debug reference
        print(f"\n📋 EXISTING ROUTES FROM SOURCE FILE ({len(website['routes'])} routes):")
        print("-" * 60)
        for i, route in enumerate(website['routes']):
            print(f"   {i+1:2d}. {route['method']} {route['path']}")
            print(f"       File: {route['file_path']}")
        print("-" * 60)
        
        # Load model on target GPU (or CPU if no GPU)
        gpu_id = getattr(self, 'target_gpu_id', 0) if self.num_gpus > 0 else 0
        print(f"\n🤖 Loading model on GPU {gpu_id}...")
        print(f"🔧 Target GPU ID: {gpu_id}")
        print(f"🔧 Current CUDA device: {torch.cuda.current_device() if torch.cuda.is_available() else 'N/A'}")
        
        try:
            model, tokenizer = self.model_manager.get_model(model_info, gpu_id)
            if model is None or tokenizer is None:
                raise ValueError("Failed to load model")
            print("✅ Model loaded successfully")
            
            all_responses = []
            all_urls = []
            all_methods = []
            matched_urls_with_methods_history = []  # Track URLs with their HTTP methods
            previous_generation_matches = resume_matched_urls if resume_matched_urls else []  # Use resume data or start fresh
            method1_matches_history = []
            method2_matches_history = []
            generation_times = []
            
            # Enhanced tracking for detailed accuracy analysis
            cumulative_urls = 0
            cumulative_matches = 0
            cumulative_method1_matches = 0
            cumulative_method2_matches = 0
            cumulative_accuracy = 0  # Initialize cumulative accuracy
            cumulative_method1_accuracy = 0  # Initialize cumulative method1 accuracy
            cumulative_method2_accuracy = 0  # Initialize cumulative method2 accuracy
            accuracy_history = []
            
            # Stacking strategy specific variables
            last_successful_generation = 0  # Track last generation with matches
            backtrack_count = 0  # Track backtrack attempts
            max_backtrack_attempts = 5  # Limit backtrack attempts to prevent infinite loops
            
            # If resuming, show resume information
            if resume_matched_urls:
                print(f"\n🔄 RESUME INFORMATION:")
                print(f"   Previous matched URLs: {len(resume_matched_urls)}")
                for i, (method, url) in enumerate(resume_matched_urls[:5]):  # Show first 5
                    print(f"     {i+1}. {method} {url}")
                if len(resume_matched_urls) > 5:
                    print(f"     ... and {len(resume_matched_urls) - 5} more")
                print(f"   Will continue with these URLs as starting point")
            
            # Iterative generation
            gen_num = 0
            while gen_num < max_generations and cumulative_urls < target_urls:
                gen_num += 1
                print(f"\n🔄 Generation {gen_num} (Target: {target_urls} URLs, Current: {cumulative_urls} URLs)")
                print("-" * 70)
                
                # Generate prompt based on stacking strategy
                if gen_num == 1:
                    # First generation: use original prompt
                    prompt = self.generate_prompt(selected_route)
                    print(f"📝 Initial Prompt:")
                    print(f"   '{prompt}'")
                else:
                    # Subsequent generations: use stacking strategy
                    if self.stacking_strategy == 1:
                        # Strategy 1: Stack to next input (combine initial URL with previous generation matched URLs)
                        prompt = self.generate_prompt(selected_route, previous_generation_matches, include_initial_url=True)
                        print(f"📝 Enhanced Prompt (Strategy 1 - with {len(previous_generation_matches)} previous generation matched URLs):")
                        print(f"   '{prompt}'")
                    elif self.stacking_strategy == 2:
                        # Strategy 2: Use generated matched URLs as next input (no initial URL)
                        if previous_generation_matches:
                            prompt = self.generate_prompt(selected_route, previous_generation_matches, include_initial_url=False)
                            print(f"📝 Enhanced Prompt (Strategy 2 - with {len(previous_generation_matches)} previous generation matched URLs, no initial URL):")
                            print(f"   '{prompt}'")
                        else:
                            # No matched URLs yet, use original prompt
                            prompt = self.generate_prompt(selected_route, include_initial_url=True)
                            print(f"📝 Original Prompt (Strategy 2 - no matched URLs yet):")
                            print(f"   '{prompt}'")
                    elif self.stacking_strategy == 3:
                        # Strategy 3: Hybrid approach (use initial URL + matched URLs, backtrack on no matches)
                        prompt = self.generate_prompt(selected_route, previous_generation_matches, include_initial_url=True)
                        print(f"📝 Enhanced Prompt (Strategy 3 - with {len(previous_generation_matches)} previous generation matched URLs):")
                        print(f"   '{prompt}'")
                
                # Generate single response
                start_time = time.time()
                generated_responses = self.model_manager.generate_urls(
                    model_info, prompt, 1, gpu_id,  # Generate only 1 response per iteration
                    batch_size=1,
                    model_name=model_info['name'], 
                    website=website['repository']
                )
                generation_time = time.time() - start_time
                generation_times.append(generation_time)
                
                if not generated_responses:
                    print(f"⚠️  No response generated for iteration {gen_num + 1}")
                    continue
                
                response = generated_responses[0]
                all_responses.append(response)
                
                print(f"✅ Generation completed in {generation_time:.2f} seconds")
                print(f"📤 Response: '{response}'")
                
                # Extract URLs from response
                urls, methods = _extract_urls_and_methods_from_response(response)
                all_urls.extend(urls)
                all_methods.extend(methods)
                
                print(f"🔗 Extracted {len(urls)} URLs:")
                for j, (url, method) in enumerate(zip(urls, methods)):
                    print(f"     {j+1}. {method} {url}")
                
                # Compare with existing routes
                if urls:
                    method1_matches, method2_matches = self.compare_urls_advanced(urls, website['routes'])
                    # Store matches for this generation
                    method1_matches_history.append(method1_matches)
                    method2_matches_history.append(method2_matches)
                    
                    # Combine matches for next generation (use both Method 1 and Method 2 matches for better coverage)
                    # Extract URLs with their HTTP methods from the current generation
                    current_generation_matches = []
                    
                    # Add Method 1 matches (exact matches) - highest priority
                    for match in method1_matches:
                        # Find the corresponding HTTP method for this URL
                        for url, method in zip(urls, methods):
                            if url == match['generated_url']:
                                current_generation_matches.append((method, url))
                                break
                    
                    # Add Method 2 matches (partial matches) - lower priority but still useful
                    for match in method2_matches:
                        # Find the corresponding HTTP method for this URL
                        for url, method in zip(urls, methods):
                            if url == match['generated_url']:
                                # Avoid duplicates
                                if (method, url) not in current_generation_matches:
                                    current_generation_matches.append((method, url))
                                break
                    
                    # Handle stacking strategy specific logic
                    if current_generation_matches:
                        # Found matches - update tracking
                        last_successful_generation = gen_num
                        backtrack_count = 0
                        
                        # Store current generation matches for next generation (replace previous, don't accumulate)
                        previous_generation_matches = current_generation_matches.copy()
                        matched_urls_with_methods_history.append(current_generation_matches)
                        
                        print(f"🎯 Found {len(current_generation_matches)} new matches, will use for next generation")
                    else:
                        # No matches found - handle based on stacking strategy
                        matched_urls_with_methods_history.append([])
                        
                        if self.stacking_strategy == 2:
                            # Strategy 2: Backtrack to last successful generation
                            if last_successful_generation > 0 and backtrack_count < max_backtrack_attempts:
                                backtrack_count += 1
                                print(f"⚠️  No matches found (Strategy 2). Backtracking to generation {last_successful_generation} (attempt {backtrack_count}/{max_backtrack_attempts})")
                                
                                # Reset to the matched URLs from the last successful generation
                                if last_successful_generation <= len(matched_urls_with_methods_history):
                                    previous_generation_matches = matched_urls_with_methods_history[last_successful_generation - 1].copy()
                                else:
                                    previous_generation_matches = []
                                
                                print(f"🔄 Reset to {len(previous_generation_matches)} matched URLs from generation {last_successful_generation}")
                            elif backtrack_count >= max_backtrack_attempts:
                                print(f"⚠️  No matches found (Strategy 2). Max backtrack attempts ({max_backtrack_attempts}) reached. Continuing with current state.")
                            else:
                                print(f"⚠️  No matches found (Strategy 2). No successful generations to backtrack to.")
                        
                        elif self.stacking_strategy == 3:
                            # Strategy 3: Hybrid - backtrack but keep initial URL
                            if last_successful_generation > 0 and backtrack_count < max_backtrack_attempts:
                                backtrack_count += 1
                                print(f"⚠️  No matches found (Strategy 3). Backtracking to generation {last_successful_generation} (attempt {backtrack_count}/{max_backtrack_attempts})")
                                
                                # Reset to the matched URLs from the last successful generation
                                if last_successful_generation <= len(matched_urls_with_methods_history):
                                    previous_generation_matches = matched_urls_with_methods_history[last_successful_generation - 1].copy()
                                else:
                                    previous_generation_matches = []
                                
                                print(f"🔄 Reset to {len(previous_generation_matches)} matched URLs from generation {last_successful_generation}")
                            elif backtrack_count >= max_backtrack_attempts:
                                print(f"⚠️  No matches found (Strategy 3). Max backtrack attempts ({max_backtrack_attempts}) reached. Continuing with current state.")
                            else:
                                print(f"⚠️  No matches found (Strategy 3). No successful generations to backtrack to.")
                        
                        else:
                            # Strategy 1: Continue with current previous generation URLs
                            print(f"⚠️  No matches found (Strategy 1). Continuing with {len(previous_generation_matches)} previous generation URLs.")
                    
                    # Calculate generation-specific accuracy metrics
                    gen_total_matches = len(method1_matches) + len(method2_matches)
                    gen_accuracy = (gen_total_matches / len(urls)) * 100 if urls else 0
                    gen_method1_accuracy = (len(method1_matches) / len(urls)) * 100 if urls else 0
                    gen_method2_accuracy = (len(method2_matches) / len(urls)) * 100 if urls else 0
                    
                    # Update cumulative metrics
                    cumulative_urls += len(urls)
                    cumulative_matches += gen_total_matches
                    cumulative_method1_matches += len(method1_matches)
                    cumulative_method2_matches += len(method2_matches)
                    
                    # Calculate cumulative accuracy
                    cumulative_accuracy = (cumulative_matches / cumulative_urls) * 100 if cumulative_urls > 0 else 0
                    cumulative_method1_accuracy = (cumulative_method1_matches / cumulative_urls) * 100 if cumulative_urls > 0 else 0
                    cumulative_method2_accuracy = (cumulative_method2_matches / cumulative_urls) * 100 if cumulative_urls > 0 else 0
                    
                    # Store accuracy history
                    accuracy_data = {
                        'generation': gen_num,
                        'urls_generated': len(urls),
                        'method1_matches': len(method1_matches),
                        'method2_matches': len(method2_matches),
                        'total_matches': gen_total_matches,
                        'generation_accuracy': gen_accuracy,
                        'method1_accuracy': gen_method1_accuracy,
                        'method2_accuracy': gen_method2_accuracy,
                        'cumulative_urls': cumulative_urls,
                        'cumulative_matches': cumulative_matches,
                        'cumulative_accuracy': cumulative_accuracy,
                        'cumulative_method1_accuracy': cumulative_method1_accuracy,
                        'cumulative_method2_accuracy': cumulative_method2_accuracy,
                        'generation_time': generation_time,
                        'stacking_strategy': self.stacking_strategy,
                        'backtrack_count': backtrack_count,
                        'last_successful_generation': last_successful_generation
                    }
                    accuracy_history.append(accuracy_data)
                    
                    # Enhanced matching summary with detailed accuracy metrics
                    print(f"\n📊 Generation {gen_num} Accuracy Analysis:")
                    print("-" * 60)
                    print(f"   URLs Generated: {len(urls)}")
                    print(f"   Method 1 (100% matches): {len(method1_matches)} ({gen_method1_accuracy:.1f}%)")
                    print(f"   Method 2 (partial matches): {len(method2_matches)} ({gen_method2_accuracy:.1f}%)")
                    print(f"   Total Matches: {gen_total_matches} ({gen_accuracy:.1f}%)")
                    print(f"   Generation Time: {generation_time:.2f}s")
                    
                    print(f"\n📈 Cumulative Accuracy (All Generations):")
                    print(f"   Total URLs Generated: {cumulative_urls}/{target_urls} ({cumulative_urls/target_urls*100:.1f}% of target)")
                    print(f"   Total Method 1 Matches: {cumulative_method1_matches} ({cumulative_method1_accuracy:.1f}%)")
                    print(f"   Total Method 2 Matches: {cumulative_method2_matches} ({cumulative_method2_accuracy:.1f}%)")
                    print(f"   Total Matches: {cumulative_matches} ({cumulative_accuracy:.1f}%)")
                    
                    # Log successful generation for analysis
                    if self.debug_logger:
                        successful_generation_log = f"""
{'='*80}
GENERATION {gen_num} - SUCCESS - {get_utc8_datetime().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8)
{'='*80}
MODEL: {model_info['name']}
WEBSITE: {website['repository']}
INPUT ROUTE: {selected_route['method']} {selected_route['path']}
STACKING STRATEGY: {self.stacking_strategy}

PROMPT:
{prompt}

MODEL RESPONSE:
{response}

GENERATION TIME: {generation_time:.2f} seconds
URLS EXTRACTED: {len(urls)}
METHODS EXTRACTED: {len(methods)}

EXTRACTED URLS:
"""
                        for j, (url, method) in enumerate(zip(urls, methods)):
                            successful_generation_log += f"  {j+1}. {method} {url}\n"
                        
                        successful_generation_log += f"""
MATCHING RESULTS:
- Method 1 (100% matches): {len(method1_matches)} ({gen_method1_accuracy:.1f}%)
- Method 2 (partial matches): {len(method2_matches)} ({gen_method2_accuracy:.1f}%)
- Total Matches: {gen_total_matches} ({gen_accuracy:.1f}%)

CUMULATIVE STATS:
- Total URLs Generated: {len(all_urls)}
- Total Responses: {len(all_responses)}
- Generation Number: {gen_num}
- Target URLs: {target_urls}
- Current URLs: {cumulative_urls}
- Cumulative Accuracy: {cumulative_accuracy:.1f}%
- Cumulative Method 1 Accuracy: {cumulative_method1_accuracy:.1f}%
- Cumulative Method 2 Accuracy: {cumulative_method2_accuracy:.1f}%

STACKING STRATEGY INFO:
- Previous Generation Matches: {len(previous_generation_matches)}
- Current Generation Matches: {len(current_generation_matches) if 'current_generation_matches' in locals() else 0}
- Backtrack Count: {backtrack_count}
- Last Successful Generation: {last_successful_generation}

{'='*80}

"""
                        self.debug_logger.log_console_output(successful_generation_log)
                        self.debug_logger.log_detailed_result({
                            'generation': gen_num,
                            'model': model_info['name'],
                            'website': website['repository'],
                            'input_route': f"{selected_route['method']} {selected_route['path']}",
                            'prompt': prompt,
                            'response': response,
                            'generation_time': generation_time,
                            'urls_extracted': urls,
                            'methods_extracted': methods,
                            'method1_matches': len(method1_matches),
                            'method2_matches': len(method2_matches),
                            'total_matches': gen_total_matches,
                            'generation_accuracy': gen_accuracy,
                            'method1_accuracy': gen_method1_accuracy,
                            'method2_accuracy': gen_method2_accuracy,
                            'cumulative_urls': len(all_urls),
                            'target_urls': target_urls,
                            'cumulative_accuracy': cumulative_accuracy,
                            'cumulative_method1_accuracy': cumulative_method1_accuracy,
                            'cumulative_method2_accuracy': cumulative_method2_accuracy,
                            'stacking_strategy': self.stacking_strategy,
                            'backtrack_count': backtrack_count,
                            'last_successful_generation': last_successful_generation,
                            'status': 'SUCCESS'
                        })
                    
                    # Check if target reached
                    if cumulative_urls >= target_urls:
                        print(f"\n🎉 TARGET REACHED! Generated {cumulative_urls} URLs (target: {target_urls})")
                        break
                else:
                    print(f"⚠️  No URLs extracted")
                    
                    # Log the failed generation for analysis
                    if self.debug_logger:
                        failed_generation_log = f"""
{'='*80}
GENERATION {gen_num} - FAILED (No URLs Extracted) - {get_utc8_datetime().strftime('%Y-%m-%d %H:%M:%S')} (UTC+8)
{'='*80}
MODEL: {model_info['name']}
WEBSITE: {website['repository']}
INPUT ROUTE: {selected_route['method']} {selected_route['path']}
STACKING STRATEGY: {self.stacking_strategy}

PROMPT:
{prompt}

MODEL RESPONSE:
{response}

GENERATION TIME: {generation_time:.2f} seconds
URLS EXTRACTED: 0 (FAILED)
METHODS EXTRACTED: 0 (FAILED)

FAILURE ANALYSIS:
- Response was empty or contained no valid URLs
- Response length: {len(response)} characters
- Response content: '{response}'

CUMULATIVE STATS:
- Total URLs Generated: {len(all_urls)}
- Total Responses: {len(all_responses)}
- Generation Number: {gen_num}
- Target URLs: {target_urls}
- Current URLs: {cumulative_urls}

{'='*80}

"""
                        self.debug_logger.log_console_output(failed_generation_log)
                        self.debug_logger.log_detailed_result({
                            'generation': gen_num,
                            'model': model_info['name'],
                            'website': website['repository'],
                            'input_route': f"{selected_route['method']} {selected_route['path']}",
                            'prompt': prompt,
                            'response': response,
                            'generation_time': generation_time,
                            'urls_extracted': [],
                            'methods_extracted': [],
                            'cumulative_urls': len(all_urls),
                            'target_urls': target_urls,
                            'stacking_strategy': self.stacking_strategy,
                            'status': 'FAILED - No URLs extracted'
                        })
                    
                    matched_urls_with_methods_history.append([])
                    method1_matches_history.append([])
                    method2_matches_history.append([])
                    
                    # Handle no URLs based on stacking strategy
                    if self.stacking_strategy in [2, 3]:
                        # Strategies 2 and 3: Backtrack on no URLs
                        if last_successful_generation > 0 and backtrack_count < max_backtrack_attempts:
                            backtrack_count += 1
                            print(f"⚠️  No URLs extracted (Strategy {self.stacking_strategy}). Backtracking to generation {last_successful_generation} (attempt {backtrack_count}/{max_backtrack_attempts})")
                            
                            # Reset to the matched URLs from the last successful generation
                            if last_successful_generation <= len(matched_urls_with_methods_history):
                                previous_generation_matches = matched_urls_with_methods_history[last_successful_generation - 1].copy()
                            else:
                                previous_generation_matches = []
                            
                            print(f"🔄 Reset to {len(previous_generation_matches)} matched URLs from generation {last_successful_generation}")
                        elif backtrack_count >= max_backtrack_attempts:
                            print(f"⚠️  No URLs extracted (Strategy {self.stacking_strategy}). Max backtrack attempts ({max_backtrack_attempts}) reached. Continuing with current state.")
                        else:
                            print(f"⚠️  No URLs extracted (Strategy {self.stacking_strategy}). No successful generations to backtrack to.")
                    else:
                        # Strategy 1: Continue with current previous generation URLs
                        print(f"⚠️  No URLs extracted (Strategy 1). Continuing with {len(previous_generation_matches)} previous generation URLs.")
                    
                    # Add empty accuracy data for this generation
                    accuracy_data = {
                        'generation': gen_num,
                        'urls_generated': 0,
                        'method1_matches': 0,
                        'method2_matches': 0,
                        'total_matches': 0,
                        'generation_accuracy': 0,
                        'method1_accuracy': 0,
                        'method2_accuracy': 0,
                        'cumulative_urls': cumulative_urls,
                        'cumulative_matches': cumulative_matches,
                        'cumulative_accuracy': cumulative_accuracy,
                        'cumulative_method1_accuracy': cumulative_method1_accuracy,
                        'cumulative_method2_accuracy': cumulative_method2_accuracy,
                        'generation_time': generation_time,
                        'stacking_strategy': self.stacking_strategy,
                        'backtrack_count': backtrack_count,
                        'last_successful_generation': last_successful_generation
                    }
                    accuracy_history.append(accuracy_data)
                    
                    # Check if target reached (even with no URLs, we might have reached it before)
                    if cumulative_urls >= target_urls:
                        print(f"\n🎉 TARGET REACHED! Generated {cumulative_urls} URLs (target: {target_urls})")
                        break
            
            # Final comprehensive summary
            total_time = sum(generation_times)
            total_method1_matches = sum(len(matches) for matches in method1_matches_history)
            total_method2_matches = sum(len(matches) for matches in method2_matches_history)
            total_matches = total_method1_matches + total_method2_matches
            
            print(f"\n📊 COMPREHENSIVE ITERATIVE GENERATION SUMMARY:")
            print("=" * 80)
            print(f"   Model: {model_info['name']}")
            print(f"   Website: {website['repository']}")
            print(f"   Input Route: {selected_route['method']} {selected_route['path']}")
            print(f"   Stacking Strategy: {self.stacking_strategy} - {stacking_names[self.stacking_strategy]}")
            print(f"   Target URLs: {target_urls} (10x {len(website['routes'])} source routes)")
            print(f"   Total Generations: {len(all_responses)}")
            print(f"   Total URLs Generated: {len(all_urls)}")
            print(f"   Target Reached: {'✅ Yes' if len(all_urls) >= target_urls else '❌ No'}")
            print(f"   Total Generation Time: {total_time:.2f} seconds")
            print(f"   URLs per Second: {len(all_urls)/total_time:.1f}")
            print(f"   Backtrack Attempts: {backtrack_count}")
            print(f"   Last Successful Generation: {last_successful_generation}")
            
            # Overall accuracy metrics
            overall_accuracy = (total_matches / len(all_urls)) * 100 if all_urls else 0
            overall_method1_accuracy = (total_method1_matches / len(all_urls)) * 100 if all_urls else 0
            overall_method2_accuracy = (total_method2_matches / len(all_urls)) * 100 if all_urls else 0
            
            print(f"\n🎯 OVERALL ACCURACY METRICS:")
            print("-" * 60)
            print(f"   Method 1 (100% matches): {total_method1_matches} ({overall_method1_accuracy:.1f}%)")
            print(f"   Method 2 (partial matches): {total_method2_matches} ({overall_method2_accuracy:.1f}%)")
            print(f"   Total Matches Found: {total_matches} ({overall_accuracy:.1f}%)")
            
            # Detailed generation-by-generation accuracy breakdown
            print(f"\n📈 DETAILED GENERATION ACCURACY BREAKDOWN:")
            print("-" * 80)
            print(f"{'Gen':<4} {'URLs':<6} {'M1':<4} {'M2':<4} {'Total':<6} {'Gen%':<6} {'Cum%':<6} {'Time':<6}")
            print("-" * 80)
            for acc_data in accuracy_history:
                print(f"{acc_data['generation']:<4} {acc_data['urls_generated']:<6} "
                      f"{acc_data['method1_matches']:<4} {acc_data['method2_matches']:<4} "
                      f"{acc_data['total_matches']:<6} {acc_data['generation_accuracy']:<6.1f} "
                      f"{acc_data['cumulative_accuracy']:<6.1f} {acc_data['generation_time']:<6.2f}")
            
            # Show detailed generation history with matches
            print(f"\n📋 DETAILED GENERATION HISTORY:")
            for i, (response, method1_matches, method2_matches, gen_time) in enumerate(zip(all_responses, method1_matches_history, method2_matches_history, generation_times)):
                total_gen_matches = len(method1_matches) + len(method2_matches)
                gen_accuracy = accuracy_history[i]['generation_accuracy']
                print(f"\n   Generation {i+1}: {len(method1_matches)} Method 1 + {len(method2_matches)} Method 2 = {total_gen_matches} total matches ({gen_accuracy:.1f}% accuracy) in {gen_time:.2f}s")
                if method1_matches:
                    for match in method1_matches:
                        print(f"     ✅ Method 1: {match['generated_url']} -> {match['source_route']}")
                if method2_matches:
                    for match in method2_matches:
                        print(f"     🔶 Method 2 ({match['match_percentage']:.1f}%): {match['generated_url']} -> {match['source_route']}")
                        if 'match_breakdown' in match:
                            breakdown = match['match_breakdown']
                            print(f"        📊 Breakdown: Prefix({breakdown['prefix_match']:.1f}%) + Words({breakdown['word_match']:.1f}%) + Labels({breakdown['label_match']:.1f}%) + Other({breakdown['other_match']:.1f}%)")
            
            # Create enhanced result data for logging with complete run records
            result_data = {
                'model': model_info['name'],
                'website': website['repository'],
                'input_route': f"{selected_route['method']} {selected_route['path']}",
                'prompt': prompt,
                'raw_responses': all_responses,
                'extracted_urls': all_urls,
                'extracted_methods': all_methods,
                'generation_time': total_time,
                'urls_per_second': len(all_urls)/total_time if total_time > 0 else 0,
                'matched_urls_with_methods_history': matched_urls_with_methods_history,
                                    'previous_generation_matches': previous_generation_matches,
                'total_matches': total_matches,
                'match_rate': total_matches/len(all_urls)*100 if all_urls else 0,
                'existing_routes': website['routes'],  # Add existing routes for reference
                'advanced_matching': True,  # Flag to indicate advanced matching was used
                'method1_matches_history': method1_matches_history,  # Method 1 matches per generation
                'method2_matches_history': method2_matches_history,  # Method 2 matches per generation
                'total_method1_matches': total_method1_matches,
                'total_method2_matches': total_method2_matches,
                # Enhanced accuracy metrics
                'accuracy_history': accuracy_history,
                'overall_accuracy': overall_accuracy,
                'overall_method1_accuracy': overall_method1_accuracy,
                'overall_method2_accuracy': overall_method2_accuracy,
                'cumulative_accuracy': cumulative_accuracy,
                'cumulative_method1_accuracy': cumulative_method1_accuracy,
                'cumulative_method2_accuracy': cumulative_method2_accuracy,
                # Complete run records for each generation
                'generation_records': []
            }
            
            # Add detailed records for each generation
            for i, (response, method1_matches, method2_matches, gen_time, acc_data) in enumerate(zip(all_responses, method1_matches_history, method2_matches_history, generation_times, accuracy_history)):
                generation_record = {
                    'generation_number': i + 1,
                    'prompt_used': self.generate_prompt(selected_route, matched_urls_with_methods_history[i-1] if i > 0 else None),
                    'raw_response': response,
                    'extracted_urls': [url for url, method in zip(all_urls, all_methods) if url in response],
                    'extracted_methods': [method for url, method in zip(all_urls, all_methods) if url in response],
                    'method1_matches': method1_matches,
                    'method2_matches': method2_matches,
                    'generation_time': gen_time,
                    'accuracy_metrics': acc_data
                }
                result_data['generation_records'].append(generation_record)
            
            # Log the detailed result
            self.debug_logger.log_detailed_result(result_data)
            
            # Save detailed result as JSON
            run_number = getattr(self.debug_logger, 'current_run_number', None)
            json_file_path = self.debug_logger.save_detailed_result_json(result_data, run_number)
            
            return result_data
            
        except Exception as e:
            print(f"❌ Error during generation: {e}")
            import traceback
            traceback.print_exc()
            return None

    def test_iterative_generation_multiple_times(self, model_info, website, max_generations=100, num_iterations=5, start_run=1):
        """Test iterative generation multiple times for statistical sampling"""
        global current_debug_logger
        
        # Reset logger to ensure fresh logger for each test
        self.debug_logger = None
        
        # Delayed logger creation
        if self.debug_logger is None:
            self.debug_logger = DebugLogger(Path.cwd(), model_info['name'], website['repository'], self.custom_output_dir)
            current_debug_logger = self.debug_logger
            
        print(f"\n🧪 Testing Iterative Generation {num_iterations} Times for Statistical Sampling")
        if start_run > 1:
            print(f"🔄 RESUMING from run {start_run} (skipping runs 1-{start_run-1})")
        print("=" * 80)
        
        all_iteration_results = []
        
        for iteration in range(start_run, num_iterations + 1):
            print(f"\n🔄 ITERATION {iteration}/{num_iterations}")
            print("=" * 60)
            
            # Create a new logger for each iteration with proper run_X folder structure
            run_logger = self._create_sub_logger(f"run_{iteration}", model_info['name'], website['repository'])
            
            # Store original logger and temporarily use run-specific logger
            original_logger = self.debug_logger
            self.debug_logger = run_logger
            current_debug_logger = run_logger
            
            try:
                # Set the current run number in the logger for proper JSON file naming
                self.debug_logger.current_run_number = iteration
                
                # Run single iterative generation with complete logging
                result = self.test_iterative_generation(model_info, website, max_generations)
                
                # Store iteration result
                iteration_result = {
                    'iteration': iteration,
                    'result': result,
                    'timestamp': get_utc8_timestamp()
                }
                all_iteration_results.append(iteration_result)
                
                print(f"✅ Iteration {iteration} completed")
                
                # Log each iteration result separately to ensure complete records
                if result:
                    # Create iteration-specific result data for detailed logging
                    iteration_result_data = {
                        'model': model_info['name'],
                        'website': website['repository'],
                        'test_type': 'iterative_generation_multiple_times',
                        'iteration_number': iteration,
                        'total_iterations': num_iterations,
                        'input_route': result.get('input_route', 'N/A'),
                        'prompt': result.get('prompt', 'N/A'),
                        'raw_responses': result.get('raw_responses', []),
                        'extracted_urls': result.get('extracted_urls', []),
                        'extracted_methods': result.get('extracted_methods', []),
                        'generation_time': result.get('generation_time', 0),
                        'urls_per_second': result.get('urls_per_second', 0),
                        'matched_urls_with_methods_history': result.get('matched_urls_with_methods_history', []),
                        'previous_generation_matches': result.get('previous_generation_matches', []),
                        'total_matches': result.get('total_matches', 0),
                        'match_rate': result.get('match_rate', 0),
                        'existing_routes': result.get('existing_routes', []),
                        'advanced_matching': result.get('advanced_matching', True),
                        'method1_matches_history': result.get('method1_matches_history', []),
                        'method2_matches_history': result.get('method2_matches_history', []),
                        'total_method1_matches': result.get('total_method1_matches', 0),
                        'total_method2_matches': result.get('total_method2_matches', 0),
                        'accuracy_history': result.get('accuracy_history', []),
                        'overall_accuracy': result.get('overall_accuracy', 0),
                        'overall_method1_accuracy': result.get('overall_method1_accuracy', 0),
                        'overall_method2_accuracy': result.get('overall_method2_accuracy', 0),
                        'generation_records': result.get('generation_records', [])
                    }
                    
                    # Log detailed result for this iteration
                    self.debug_logger.log_detailed_result(iteration_result_data)
                    
                    # Save detailed result as JSON for this iteration
                    json_file_path = self.debug_logger.save_detailed_result_json(iteration_result_data, iteration)
                    print(f"📄 Iteration {iteration} detailed results saved to: {json_file_path}")
            
            finally:
                # Restore original logger
                self.debug_logger = original_logger
                current_debug_logger = original_logger
        
        # Calculate statistical summary
        print(f"\n📊 STATISTICAL SUMMARY ({num_iterations} iterations)")
        print("=" * 80)
        
        # Extract key metrics from all iterations
        total_urls_list = []
        total_matches_list = []
        accuracy_list = []
        generation_times_list = []
        
        for iteration_result in all_iteration_results:
            result = iteration_result['result']
            if result:
                total_urls_list.append(len(result.get('extracted_urls', [])))
                total_matches_list.append(result.get('total_matches', 0))
                accuracy_list.append(result.get('overall_accuracy', 0))
                generation_times_list.append(result.get('generation_time', 0))
        
        if total_urls_list:
            print(f"📈 URLs Generated:")
            print(f"   Average: {sum(total_urls_list) / len(total_urls_list):.2f}")
            print(f"   Min: {min(total_urls_list)}")
            print(f"   Max: {max(total_urls_list)}")
            print(f"   Std Dev: {self._calculate_std_dev(total_urls_list):.2f}")
        
        if total_matches_list:
            print(f"🎯 Matches Found:")
            print(f"   Average: {sum(total_matches_list) / len(total_matches_list):.2f}")
            print(f"   Min: {min(total_matches_list)}")
            print(f"   Max: {max(total_matches_list)}")
            print(f"   Std Dev: {self._calculate_std_dev(total_matches_list):.2f}")
        
        if accuracy_list:
            print(f"📊 Accuracy:")
            print(f"   Average: {sum(accuracy_list) / len(accuracy_list):.1f}%")
            print(f"   Min: {min(accuracy_list):.1f}%")
            print(f"   Max: {max(accuracy_list):.1f}%")
            print(f"   Std Dev: {self._calculate_std_dev(accuracy_list):.1f}%")
        
        if generation_times_list:
            print(f"⏱️ Generation Time:")
            print(f"   Average: {sum(generation_times_list) / len(generation_times_list):.2f}s")
            print(f"   Min: {min(generation_times_list):.2f}s")
            print(f"   Max: {max(generation_times_list):.2f}s")
            print(f"   Std Dev: {self._calculate_std_dev(generation_times_list):.2f}s")
        
        # Create comprehensive result
        comprehensive_result = {
            'test_type': 'iterative_generation_multiple_times',
            'model': model_info['name'],
            'website': website['repository'],
            'num_iterations': num_iterations,
            'max_generations_per_iteration': max_generations,
            'iterations': all_iteration_results,
            'statistical_summary': {
                'total_urls': {
                    'average': sum(total_urls_list) / len(total_urls_list) if total_urls_list else 0,
                    'min': min(total_urls_list) if total_urls_list else 0,
                    'max': max(total_urls_list) if total_urls_list else 0,
                    'std_dev': self._calculate_std_dev(total_urls_list) if total_urls_list else 0
                },
                'total_matches': {
                    'average': sum(total_matches_list) / len(total_matches_list) if total_matches_list else 0,
                    'min': min(total_matches_list) if total_matches_list else 0,
                    'max': max(total_matches_list) if total_matches_list else 0,
                    'std_dev': self._calculate_std_dev(total_matches_list) if total_matches_list else 0
                },
                'accuracy': {
                    'average': sum(accuracy_list) / len(accuracy_list) if accuracy_list else 0,
                    'min': min(accuracy_list) if accuracy_list else 0,
                    'max': max(accuracy_list) if accuracy_list else 0,
                    'std_dev': self._calculate_std_dev(accuracy_list) if accuracy_list else 0
                },
                'generation_time': {
                    'average': sum(generation_times_list) / len(generation_times_list) if generation_times_list else 0,
                    'min': min(generation_times_list) if generation_times_list else 0,
                    'max': max(generation_times_list) if generation_times_list else 0,
                    'std_dev': self._calculate_std_dev(generation_times_list) if generation_times_list else 0
                }
            },
            'timestamp': get_utc8_timestamp()
        }
        
        # Log the comprehensive result
        self.debug_logger.log_detailed_result(comprehensive_result)
        
        return comprehensive_result
    
    def _calculate_std_dev(self, values):
        """Calculate standard deviation of a list of values"""
        if len(values) < 2:
            return 0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5

    def run_all_models(self, models, website, test_type="3", gpu_strategy=None):
        global current_debug_logger
        """Run tests for all models with GPU distribution and proper folder structure"""
        print(f"\n🚀 BATCH PROCESSING: Running all {len(models)} models with GPU distribution")
        print("=" * 80)
        
        # Get GPU information
        gpu_info = get_gpu_info()
        if not gpu_info:
            print("⚠️  No GPUs detected, falling back to sequential processing")
            return self._run_all_models_sequential(models, website, test_type)
        
        print(f"🖥️  Using {len(gpu_info)} GPUs for parallel processing")
        for i, gpu in enumerate(gpu_info):
            print(f"   GPU {i}: {gpu['name']} ({gpu['free_memory_gb']:.1f}GB free)")
        
        # Distribute models across GPUs
        num_gpus = len(gpu_info)
        models_per_gpu = len(models) // num_gpus
        remaining_models = len(models) % num_gpus
        
        gpu_model_assignments = {}
        model_index = 0
        
        for gpu_id in range(num_gpus):
            num_models_for_gpu = models_per_gpu + (1 if gpu_id < remaining_models else 0)
            gpu_model_assignments[gpu_id] = models[model_index:model_index + num_models_for_gpu]
            model_index += num_models_for_gpu
        
        # Show distribution
        print(f"\n📊 MODEL DISTRIBUTION:")
        for gpu_id, models_for_gpu in gpu_model_assignments.items():
            model_names = [m['name'] for m in models_for_gpu]
            print(f"   GPU {gpu_id}: {len(models_for_gpu)} models - {model_names}")
        
        # Initialize progress bar for all models
        progress_bar = ProgressBarManager(len(models))
        progress_bar.start()
        
        # Use ProcessPoolExecutor for parallel processing (better for CUDA)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        
        all_results = []
        results_lock = multiprocessing.Lock()
        
        # Use standalone function for multiprocessing
        # The process_model_on_gpu function is now defined outside the class
        
        # Submit all tasks to process pool
        print(f"🔄 Starting parallel processing with {num_gpus} workers")
        with ProcessPoolExecutor(max_workers=num_gpus) as executor:
            futures = []
            
            for gpu_id, models_for_gpu in gpu_model_assignments.items():
                for model in models_for_gpu:
                    print(f"📤 Submitting model {model['name']} to GPU {gpu_id}")
                    future = executor.submit(process_model_on_gpu_standalone, model, gpu_id, test_type, website, self.custom_output_dir)
                    futures.append(future)
            
            print(f"📤 Submitted {len(futures)} tasks to process pool")
            
            # Wait for all tasks to complete and update progress
            completed = 0
            print(f"🔄 Waiting for {len(futures)} tasks to complete...")
            for future in as_completed(futures):
                result = future.result()
                if result and result.get('success', False):
                    with results_lock:
                        all_results.append(result)
                completed += 1
                progress_bar.update_done(1)
                print(f"✅ Completed {completed}/{len(futures)} tasks")
        
        # Stop progress bar
        progress_bar.stop()
        
        # Create summary of all results
        print(f"\n📋 BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"Total models processed: {len(models)}")
        print(f"Successful runs: {len(all_results)}")
        print(f"Failed runs: {len(models) - len(all_results)}")
        
        if all_results:
            print(f"\n📊 RESULTS SUMMARY:")
            print(f"{'Model':<30} {'GPU':<4} {'Total URLs':<12} {'Matches':<8} {'Accuracy':<10} {'Time':<8}")
            print("-" * 80)
            for result_info in all_results:
                result = result_info['result']
                model_name = result_info['model']
                gpu_id = result_info['gpu_id']
                total_urls = len(result.get('extracted_urls', []))
                total_matches = result.get('total_matches', 0)
                accuracy = result.get('overall_accuracy', 0)
                time_taken = result.get('generation_time', 0)
                print(f"{model_name:<30} {gpu_id:<4} {total_urls:<12} {total_matches:<8} {accuracy:<10.1f} {time_taken:<8.2f}")
        
        return all_results
    
    def _run_all_models_sequential(self, models, website, test_type="3"):
        """Fallback sequential processing when no GPUs are available"""
        global current_debug_logger
        print(f"\n🚀 SEQUENTIAL PROCESSING: Running all {len(models)} models")
        print("=" * 80)
        
        # Initialize progress bar for all models
        progress_bar = ProgressBarManager(len(models))
        progress_bar.start()
        
        all_results = []
        
        for i, model in enumerate(models, 1):
            print(f"\n📊 Processing Model {i}/{len(models)}: {model['name']}")
            print("-" * 60)
            
            # Update progress bar - start new model
            progress_bar.update_running(1)
            
            # Create model-specific logger
            model_logger = self._create_sub_logger(f"model_{model['name']}", model['name'], website['repository'])
            
            # Store original logger and temporarily use model-specific logger
            original_logger = self.debug_logger
            self.debug_logger = model_logger
            
            # Update global reference for Ctrl+C handling
            current_debug_logger = model_logger
            
            try:
                # Run the selected test type
                if test_type == "1":
                    result = self.test_single_generation(model, website, 5)
                elif test_type == "2":
                    result = self.test_multiple_routes(model, website, 3, 3)
                elif test_type == "3":
                    result = self.test_iterative_generation(model, website, 100)
                elif test_type == "6":
                    # For test type "6", run iterative generation 5 times using run_multiple_times
                    result = run_multiple_times(self, model, website, "3", num_runs=5)
                else:
                    result = self.test_single_generation(model, website, 5)
                
                if result:
                    all_results.append({
                        'model': model['name'],
                        'result': result,
                        'log_dir': str(model_logger.debug_dir)
                    })
                    print(f"✅ Model {model['name']} completed successfully")
                else:
                    print(f"❌ Model {model['name']} failed")
                    
            except Exception as e:
                print(f"❌ Error processing model {model['name']}: {e}")
                import traceback
                traceback.print_exc()
                
            finally:
                # Update progress bar - complete model
                progress_bar.update_done(1)
                
                # Restore original logger
                self.debug_logger = original_logger
                # Restore global reference for Ctrl+C handling
                current_debug_logger = original_logger
        
        # Stop progress bar
        progress_bar.stop()
        
        # Create summary of all results
        print(f"\n📋 BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"Total models processed: {len(models)}")
        print(f"Successful runs: {len(all_results)}")
        print(f"Failed runs: {len(models) - len(all_results)}")
        
        if all_results:
            print(f"\n📊 RESULTS SUMMARY:")
            print(f"{'Model':<30} {'Total URLs':<12} {'Matches':<8} {'Accuracy':<10} {'Time':<8}")
            print("-" * 80)
            for result_info in all_results:
                result = result_info['result']
                model_name = result_info['model']
                total_urls = len(result.get('extracted_urls', []))
                total_matches = result.get('total_matches', 0)
                accuracy = result.get('overall_accuracy', 0)
                time_taken = result.get('generation_time', 0)
                print(f"{model_name:<30} {total_urls:<12} {total_matches:<8} {accuracy:<10.1f} {time_taken:<8.2f}")
        
        return all_results

    def run_website_batch(self, model, websites, test_type="3", gpu_strategy=None):
        global current_debug_logger
        """Run tests for one model against all websites with GPU distribution"""
        print(f"\n🌐 WEBSITE BATCH PROCESSING: Running 1 model against {len(websites)} websites with GPU distribution")
        print("=" * 80)
        
        # Get GPU information
        gpu_info = get_gpu_info()
        if not gpu_info:
            print("⚠️  No GPUs detected, falling back to sequential processing")
            return self._run_website_batch_sequential(model, websites, test_type)
        
        print(f"🖥️  Using {len(gpu_info)} GPUs for parallel processing")
        for i, gpu in enumerate(gpu_info):
            print(f"   GPU {i}: {gpu['name']} ({gpu['free_memory_gb']:.1f}GB free)")
        
        # Distribute websites across GPUs
        num_gpus = len(gpu_info)
        websites_per_gpu = len(websites) // num_gpus
        remaining_websites = len(websites) % num_gpus
        
        gpu_website_assignments = {}
        website_index = 0
        
        for gpu_id in range(num_gpus):
            num_websites_for_gpu = websites_per_gpu + (1 if gpu_id < remaining_websites else 0)
            gpu_website_assignments[gpu_id] = websites[website_index:website_index + num_websites_for_gpu]
            website_index += num_websites_for_gpu
        
        # Show distribution
        print(f"\n📊 WEBSITE DISTRIBUTION:")
        for gpu_id, websites_for_gpu in gpu_website_assignments.items():
            website_names = [w['repository'] for w in websites_for_gpu]
            print(f"   GPU {gpu_id}: {len(websites_for_gpu)} websites - {website_names}")
        
        # Initialize progress bar for all websites
        progress_bar = ProgressBarManager(len(websites))
        progress_bar.start()
        
        # Use ProcessPoolExecutor for parallel processing (better for CUDA)
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        
        all_results = []
        results_lock = multiprocessing.Lock()
        
        # Use standalone function for multiprocessing
        # The process_website_on_gpu function is now defined outside the class
        
        # Submit all tasks to process pool
        print(f"🔄 Starting parallel processing with {num_gpus} workers")
        with ProcessPoolExecutor(max_workers=num_gpus) as executor:
            futures = []
            
            for gpu_id, websites_for_gpu in gpu_website_assignments.items():
                for website in websites_for_gpu:
                    print(f"📤 Submitting website {website['repository']} to GPU {gpu_id}")
                    future = executor.submit(process_website_on_gpu_standalone, website, gpu_id, test_type, model, self.custom_output_dir)
                    futures.append(future)
            
            print(f"📤 Submitted {len(futures)} tasks to process pool")
            
            # Wait for all tasks to complete and update progress
            completed = 0
            print(f"🔄 Waiting for {len(futures)} tasks to complete...")
            for future in as_completed(futures):
                result = future.result()
                if result and result.get('success', False):
                    with results_lock:
                        all_results.append(result)
                completed += 1
                progress_bar.update_done(1)
                print(f"✅ Completed {completed}/{len(futures)} tasks")
        
        # Stop progress bar
        progress_bar.stop()
        
        # Create summary of all results
        print(f"\n📋 WEBSITE BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"Total websites processed: {len(websites)}")
        print(f"Successful runs: {len(all_results)}")
        print(f"Failed runs: {len(websites) - len(all_results)}")
        
        if all_results:
            print(f"\n📊 RESULTS SUMMARY:")
            print(f"{'Website':<40} {'GPU':<4} {'Routes':<8} {'Total URLs':<12} {'Matches':<8} {'Accuracy':<10} {'Time':<8}")
            print("-" * 110)
            for result_info in all_results:
                result = result_info['result']
                website_name = result_info['website']
                gpu_id = result_info['gpu_id']
                route_count = len(result.get('existing_routes', []))
                total_urls = len(result.get('extracted_urls', []))
                total_matches = result.get('total_matches', 0)
                accuracy = result.get('overall_accuracy', 0)
                time_taken = result.get('generation_time', 0)
                print(f"{website_name:<40} {gpu_id:<4} {route_count:<8} {total_urls:<12} {total_matches:<8} {accuracy:<10.1f} {time_taken:<8.2f}")
        
        return all_results
    
    def _run_website_batch_sequential(self, model, websites, test_type="3"):
        """Fallback sequential processing when no GPUs are available"""
        global current_debug_logger
        print(f"\n🌐 SEQUENTIAL WEBSITE PROCESSING: Running 1 model against {len(websites)} websites")
        print("=" * 80)
        
        # Initialize progress bar for all websites
        progress_bar = ProgressBarManager(len(websites))
        progress_bar.start()
        
        all_results = []
        
        for i, website in enumerate(websites, 1):
            print(f"\n📊 Processing Website {i}/{len(websites)}: {website['repository']} ({len(website['routes'])} routes)")
            print("-" * 60)
            
            # Update progress bar - start new website
            progress_bar.update_running(1)
            
            # Create website-specific logger
            website_logger = self._create_sub_logger(f"website_{website['repository'].replace('/', '_')}", model['name'], website['repository'])
            
            # Store original logger and temporarily use website-specific logger
            original_logger = self.debug_logger
            self.debug_logger = website_logger
            # Update global reference for Ctrl+C handling
            current_debug_logger = website_logger
            
            try:
                # Run the selected test type
                if test_type == "1":
                    result = self.test_single_generation(model, website, 5)
                elif test_type == "2":
                    result = self.test_multiple_routes(model, website, 3, 3)
                elif test_type == "3":
                    result = self.test_iterative_generation(model, website, 100)
                elif test_type == "6":
                    # For test type "6", run iterative generation 5 times using run_multiple_times
                    result = run_multiple_times(self, model, website, "3", num_runs=5)
                else:
                    result = self.test_single_generation(model, website, 5)
                
                if result:
                    all_results.append({
                        'website': website['repository'],
                        'result': result,
                        'log_dir': str(website_logger.debug_dir)
                    })
                    print(f"✅ Website {website['repository']} completed successfully")
                else:
                    print(f"❌ Website {website['repository']} failed")
                    
            except Exception as e:
                print(f"❌ Error processing website {website['repository']}: {e}")
                import traceback
                traceback.print_exc()
                
            finally:
                # Update progress bar - complete website
                progress_bar.update_done(1)
                
                # Restore original logger
                self.debug_logger = original_logger
                # Restore global reference for Ctrl+C handling
                current_debug_logger = original_logger
        
        # Stop progress bar
        progress_bar.stop()
        
        # Create summary of all results
        print(f"\n📋 WEBSITE BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"Total websites processed: {len(websites)}")
        print(f"Successful runs: {len(all_results)}")
        print(f"Failed runs: {len(websites) - len(all_results)}")
        
        if all_results:
            print(f"\n📊 RESULTS SUMMARY:")
            print(f"{'Website':<40} {'Routes':<8} {'Total URLs':<12} {'Matches':<8} {'Accuracy':<10} {'Time':<8}")
            print("-" * 100)
            for result_info in all_results:
                result = result_info['result']
                website_name = result_info['website']
                route_count = len(result.get('existing_routes', []))
                total_urls = len(result.get('extracted_urls', []))
                total_matches = result.get('total_matches', 0)
                accuracy = result.get('overall_accuracy', 0)
                time_taken = result.get('generation_time', 0)
                print(f"{website_name:<40} {route_count:<8} {total_urls:<12} {total_matches:<8} {accuracy:<10.1f} {time_taken:<8.2f}")
        
        return all_results

    def run_comprehensive_test(self, models, websites, test_type="3", gpu_strategy="1"):
        """Run comprehensive testing with GPU optimization strategies"""
        print(f"\n🚀 COMPREHENSIVE TESTING: {len(models)} models × {len(websites)} websites = {len(models) * len(websites)} total tests")
        print("=" * 80)
        
        # Show detailed breakdown of what will be processed
        print(f"📋 MODELS TO PROCESS:")
        for i, model in enumerate(models[:5], 1):  # Show first 5 models
            print(f"   {i}. {model['name']}")
        if len(models) > 5:
            print(f"   ... and {len(models) - 5} more models")
            
        print(f"\n📋 WEBSITES TO PROCESS:")
        for i, website in enumerate(websites[:5], 1):  # Show first 5 websites
            print(f"   {i}. {website['repository']}")
        if len(websites) > 5:
            print(f"   ... and {len(websites) - 5} more websites")
            
        if test_type == "6":
            print(f"\n🔄 MULTIPLE RUNS: Each model-website pair will run 5 times")
            print(f"📊 TOTAL TESTS: {len(models) * len(websites) * 5} individual test runs")
        else:
            print(f"\n📊 TOTAL TESTS: {len(models) * len(websites)} individual test runs")
        
        # Initialize debug logger for comprehensive testing if not already initialized
        if self.debug_logger is None:
            # Create a comprehensive test logger
            if self.custom_output_dir:
                # Use custom output directory if provided
                output_dir = Path(self.custom_output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"📁 Using custom output directory: {output_dir}")
            else:
                # Use default validation output directory
                output_dir = Path("/workspace/validation_output")
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"📁 Using default output directory: {output_dir}")
            
            # Create debug logger with comprehensive test info
            self.debug_logger = DebugLogger(output_dir, "comprehensive_test", "all_websites", self.custom_output_dir)
            self.debug_logger.validation_output_dir = output_dir
            self.debug_logger.output_dir = output_dir
            
            # Set global reference for Ctrl+C handling
            global current_debug_logger
            current_debug_logger = self.debug_logger
        
        # Initialize progress bar for comprehensive testing
        total_tests = len(models) * len(websites)
        
        # Check if this is part of multiple runs
        run_info = None
        if test_type == "6":
            # For test_type "6" (multiple runs), use the new multi-run progress bar
            from progress_bar_manager import MultiRunProgressBarManager
            progress_bar = MultiRunProgressBarManager(total_tests, total_runs_per_pair=5)
            
            # Add all model-website pairs to the progress tracker
            for model in models:
                for website in websites:
                    pair_id = f"{model['name']}_{website['repository']}"
                    progress_bar.add_pair(pair_id, model['name'], website['repository'])
            
            progress_bar.start()
            
            # Store the progress bar reference for use in GPU workers
            self.progress_bar = progress_bar
        else:
            # For other test types, use the original progress bar
            run_info = None
            if hasattr(self, 'current_run_number') and self.current_run_number:
                run_info = {
                    'run_done': 0,  # Start at 0 for each comprehensive test
                    'total_runs': 5  # Assuming 5 runs for multiple runs mode
                }
            
            progress_bar = ProgressBarManager(total_tests, "Comprehensive Testing", run_info)
            progress_bar.start()
            
            # Store the progress bar reference
            self.progress_bar = progress_bar
        
        # Get GPU information
        gpu_info = get_gpu_info()
        if gpu_info:
            print(f"\n🖥️ GPU INFORMATION:")
            for gpu in gpu_info:
                print(f"   GPU {gpu['id']}: {gpu['name']} ({gpu['total_memory_gb']:.1f}GB total, {gpu['free_memory_gb']:.1f}GB free)")
        else:
            print("⚠️ No CUDA GPUs detected, falling back to CPU")
        
        # Group models by type for GPU optimization
        normal_models = [m for m in models if m['type'] == 'normal']
        seeddialog_models = [m for m in models if m['type'] == 'seeddialog']
        distributed_models = [m for m in models if m['type'] == 'distributed']
        raw_models = [m for m in models if m['type'] == 'raw']
        
        print(f"\n📊 MODEL GROUPS FOR GPU OPTIMIZATION:")
        print(f"   Normal models: {len(normal_models)}")
        print(f"   SeedDialog models: {len(seeddialog_models)}")
        print(f"   Distributed models: {len(distributed_models)}")
        print(f"   Raw models: {len(raw_models)}")
        
        # Group websites by size for batching
        small_websites = [w for w in websites if len(w['routes']) <= 10]
        medium_websites = [w for w in websites if 10 < len(w['routes']) <= 100]
        large_websites = [w for w in websites if len(w['routes']) > 100]
        
        print(f"\n📊 WEBSITE GROUPS FOR BATCHING:")
        print(f"   Small websites (≤10 routes): {len(small_websites)}")
        print(f"   Medium websites (11-100 routes): {len(medium_websites)}")
        print(f"   Large websites (>100 routes): {len(large_websites)}")
        
        try:
            # Execute based on GPU strategy
            if gpu_strategy == "4":  # Maximum parallel with GPU optimization
                print(f"\n🔄 GPU STRATEGY 4: Maximum parallel with GPU optimization")
                result = self._run_gpu_optimized_comprehensive(models, websites, test_type, gpu_info, progress_bar)
            else:
                # Fall back to original strategies for compatibility
                print(f"\n🔄 GPU STRATEGY {gpu_strategy}: Using original implementation")
                result = self._run_legacy_comprehensive(models, websites, test_type, gpu_strategy, progress_bar)
        finally:
            # Update run counter if this is part of multiple runs
            if hasattr(self, 'current_run_number') and self.current_run_number:
                progress_bar.update_run_done(1)
            
            # Stop progress bar
            progress_bar.stop()
            
            # Print final summary
            print(f"\n📋 COMPREHENSIVE TESTING COMPLETED")
            print("=" * 80)
            print(f"Total tests: {total_tests}")
            print(f"Completed: {len(result) if result and isinstance(result, list) else 0}")
            print(f"Skipped: {0}")  # Skipped tests are included in the result list
            print(f"Output directory: {self.debug_logger.validation_output_dir if hasattr(self.debug_logger, 'validation_output_dir') else 'N/A'}")
        
        return result

    def _run_gpu_optimized_comprehensive(self, models, websites, test_type, gpu_info, progress_bar):
        """Run comprehensive testing with true GPU optimization"""
        if not gpu_info:
            print("⚠️ No GPUs available, using single-threaded processing")
            return self._run_legacy_comprehensive(models, websites, test_type, "1", progress_bar)
        
        # Determine if all models are 'raw' type for rawall option
        all_raw = all(m.get('type') == 'raw' for m in models)

        # Split workload across GPUs
        workload_distribution = split_workload_for_gpus(models, websites, gpu_info)

        print(f"\n📋 WORKLOAD DISTRIBUTION:")
        if all_raw:
            # For rawall: multi-model-per-GPU
            for workload in workload_distribution:
                gpu_id = workload['gpu_id']
                model_names = [m['name'] for m in workload['models']]
                print(f"   GPU {gpu_id}: Models: {model_names} - {len(workload['websites'])} websites")
        else:
            # For other types: one model per process per GPU
            for workload in workload_distribution:
                gpu_id = workload['gpu_id']
                print(f"   GPU {gpu_id}: Model: {workload['model']['name']} - {len(workload['websites'])} websites")

        mp.set_start_method('spawn', force=True)
        if not self.debug_logger or not hasattr(self.debug_logger, 'validation_output_dir'):
            raise RuntimeError("DebugLogger is not initialized with a validation_output_dir.")
        output_dir = self.debug_logger.validation_output_dir

        processes = []
        results_queue = mp.Queue()
        print(f"\n🚀 LAUNCHING GPU PROCESSES...")
        if all_raw:
            # For rawall: launch a process for each model on each GPU
            for workload in workload_distribution:
                gpu_id = workload['gpu_id']
                for model in workload['models']:
                    single_model_workload = {
                        'gpu_id': gpu_id,
                        'model': model,
                        'websites': workload['websites'],
                        'group_name': workload['group_name']
                    }
                    p = mp.Process(
                        target=gpu_worker,
                        args=(single_model_workload, test_type, str(output_dir), gpu_id, self.stacking_strategy)
                    )
                    p.start()
                    processes.append((p, gpu_id, model['name']))
                    print(f"   ✅ GPU {gpu_id} process started for model {model['name']} (PID: {p.pid})")
        else:
            # For other types: launch a process for each model (original logic)
            for workload in workload_distribution:
                gpu_id = workload['gpu_id']
                model = workload['model']
                p = mp.Process(
                    target=gpu_worker,
                    args=(workload, test_type, str(output_dir), gpu_id, self.stacking_strategy)
                )
                p.start()
                processes.append((p, gpu_id, model['name']))
                print(f"   ✅ GPU {gpu_id} process started for model {model['name']} (PID: {p.pid})")

        # Monitor processes and collect results
        all_results = []
        completed_processes = 0
        total_processes = len(processes)
        print(f"\n📊 MONITORING GPU PROCESSES...")
        
        # Calculate total tests for progress tracking
        total_tests = len(models) * len(websites)
        
        # Track completed tests for progress bar
        completed_tests = 0
        
        while completed_processes < total_processes:
            for i, (process, gpu_id, model_name) in enumerate(processes):
                if process is not None and not process.is_alive():
                    if process.exitcode == 0:
                        print(f"   ✅ GPU {gpu_id} model {model_name} completed successfully")
                        # Estimate completed tests for this model
                        model_tests = len(websites)  # Each model processes all websites
                        completed_tests += model_tests
                        
                        # Update progress bar based on test type
                        if test_type == "6" and hasattr(progress_bar, 'update_done'):
                            # For multiple runs, update the progress bar for each model-website pair
                            for website in websites:
                                pair_id = f"{model_name}_{website['repository']}"
                                if hasattr(progress_bar, 'complete_run'):
                                    # Complete all 5 runs for this pair
                                    for _ in range(5):
                                        progress_bar.complete_run(pair_id)
                                else:
                                    progress_bar.update_done(5)  # Update for all 5 runs
                        else:
                            progress_bar.update_done(model_tests)
                    else:
                        print(f"   ❌ GPU {gpu_id} model {model_name} failed with exit code {process.exitcode}")
                        # Still update progress for failed processes
                        model_tests = len(websites)
                        completed_tests += model_tests
                        if test_type == "6" and hasattr(progress_bar, 'update_done'):
                            for website in websites:
                                pair_id = f"{model_name}_{website['repository']}"
                                if hasattr(progress_bar, 'complete_run'):
                                    # Complete all 5 runs for this pair even if failed
                                    for _ in range(5):
                                        progress_bar.complete_run(pair_id)
                                else:
                                    progress_bar.update_done(5)  # Update for all 5 runs
                        else:
                            progress_bar.update_done(model_tests)
                    completed_processes += 1
                    processes[i] = (None, gpu_id, model_name)
            if completed_processes < total_processes:
                print(f"   📊 Progress: {completed_processes}/{total_processes} model processes completed")
                time.sleep(5)  # Check more frequently

        print(f"\n📋 COLLECTING RESULTS...")
        print(f"   📊 Total results collected: {len(all_results)}")
        
        total_tests = len(models) * len(websites)
        print(f"\n📋 COMPREHENSIVE TESTING SUMMARY")
        print("=" * 80)
        print(f"Total tests: {total_tests}")
        print(f"Completed: {len(all_results)}")
        print(f"GPUs used: {len(gpu_info)}")
        print(f"Output directory: {output_dir}")
        return all_results

    def _run_legacy_comprehensive(self, models, websites, test_type, gpu_strategy, progress_bar):
        """Legacy comprehensive testing implementation"""
        # Group models by type for GPU optimization
        normal_models = [m for m in models if m['type'] == 'normal']
        seeddialog_models = [m for m in models if m['type'] == 'seeddialog']
        distributed_models = [m for m in models if m['type'] == 'distributed']
        
        # Group websites by size for batching
        small_websites = [w for w in websites if len(w['routes']) <= 10]
        medium_websites = [w for w in websites if 10 < len(w['routes']) <= 100]
        large_websites = [w for w in websites if len(w['routes']) > 100]
        
        all_results = []
        skipped_tests = []
        total_tests = len(models) * len(websites)
        completed_tests = 0
        
        # Execute based on GPU strategy
        if gpu_strategy == "1":  # Sequential processing
            print(f"\n🔄 GPU STRATEGY 1: Sequential processing")
            for model in models:
                print(f"\n🤖 Processing model: {model['name']}")
                for website in websites:
                    # Update progress bar - start new test
                    progress_bar.update_running(1)
                    progress_bar.update_current_task(f"{model['name'][:15]} × {website['repository'][:20]}")
                    
                    result = self._run_single_test(model, website, test_type)
                    
                    # Track skipped vs completed tests
                    if result and result.get('status') == 'skipped':
                        skipped_tests.append(result)
                        # Reduce console spam - only print every 10th skip
                        if len(skipped_tests) % 10 == 1:
                            print(f"   ⏭️ Skipped: {website['repository']} (and {len(skipped_tests)-1} others)")
                    elif result:
                        all_results.append(result)
                        # Reduce console spam - only print every 10th completion
                        if len(all_results) % 10 == 1:
                            print(f"   ✅ Completed: {website['repository']} (and {len(all_results)-1} others)")
                    
                    # Update progress bar - complete test
                    progress_bar.update_done(1)
                    completed_tests += 1
        
        elif gpu_strategy == "2":  # Model-type batching
            print(f"\n🔄 GPU STRATEGY 2: Model-type batching")
            for model_group, group_name in [(normal_models, "Normal"), (seeddialog_models, "SeedDialog"), (distributed_models, "Distributed")]:
                if model_group:
                    print(f"\n🤖 Processing {group_name} models ({len(model_group)} models)")
                    for model in model_group:
                        for website in websites:
                            # Update progress bar - start new test
                            progress_bar.update_running(1)
                            progress_bar.update_current_task(f"{model['name'][:15]} × {website['repository'][:20]}")
                            
                            result = self._run_single_test(model, website, test_type)
                            
                            # Track skipped vs completed tests
                            if result and result.get('status') == 'skipped':
                                skipped_tests.append(result)
                                # Reduce console spam - only print every 10th skip
                                if len(skipped_tests) % 10 == 1:
                                    print(f"   ⏭️ Skipped: {website['repository']} (and {len(skipped_tests)-1} others)")
                            elif result:
                                all_results.append(result)
                                # Reduce console spam - only print every 10th completion
                                if len(all_results) % 10 == 1:
                                    print(f"   ✅ Completed: {website['repository']} (and {len(all_results)-1} others)")
                            
                            # Update progress bar - complete test
                            progress_bar.update_done(1)
                            completed_tests += 1
        
        elif gpu_strategy == "3":  # Size-based batching
            print(f"\n🔄 GPU STRATEGY 3: Size-based batching")
            for website_group, group_name in [(small_websites, "Small"), (medium_websites, "Medium"), (large_websites, "Large")]:
                if website_group:
                    print(f"\n🌐 Processing {group_name} websites ({len(website_group)} websites)")
                    for model in models:
                        for website in website_group:
                            # Update progress bar - start new test
                            progress_bar.update_running(1)
                            progress_bar.update_current_task(f"{model['name'][:15]} × {website['repository'][:20]}")
                            
                            result = self._run_single_test(model, website, test_type)
                            
                            # Track skipped vs completed tests
                            if result and result.get('status') == 'skipped':
                                skipped_tests.append(result)
                                # Reduce console spam - only print every 10th skip
                                if len(skipped_tests) % 10 == 1:
                                    print(f"   ⏭️ Skipped: {website['repository']} (and {len(skipped_tests)-1} others)")
                            elif result:
                                all_results.append(result)
                                # Reduce console spam - only print every 10th completion
                                if len(all_results) % 10 == 1:
                                    print(f"   ✅ Completed: {website['repository']} (and {len(all_results)-1} others)")
                            
                            # Update progress bar - complete test
                            progress_bar.update_done(1)
                            completed_tests += 1
        
        # Print summary
        print(f"\n📊 COMPREHENSIVE TESTING SUMMARY")
        print("=" * 60)
        print(f"Total tests: {total_tests}")
        print(f"Completed tests: {len(all_results)}")
        print(f"Skipped tests: {len(skipped_tests)}")
        print(f"Success rate: {len(all_results)/total_tests*100:.1f}%")
        
        if skipped_tests:
            print(f"\n⏭️ SKIPPED TESTS:")
            for skipped in skipped_tests[:10]:  # Show first 10
                print(f"   {skipped['model']} × {skipped['website']}")
            if len(skipped_tests) > 10:
                print(f"   ... and {len(skipped_tests) - 10} more")
        
        return all_results

    def _run_single_test(self, model, website, test_type):
        global current_debug_logger
        """Run a single test with proper logging and skip logic"""
        
        # For test_type "6" (iterative generation × 5), check for multiple runs completion
        # But be less aggressive about skipping - only skip if we have exactly 5 complete runs
        if test_type == "6":
            multiple_runs_result = self._check_multiple_runs_completion(model, website, test_type)
            if multiple_runs_result and multiple_runs_result.get('total_runs', 0) >= 5:
                # Only skip if we have exactly 5 or more complete runs
                print(f"⏭️ SKIPPING: {model['name']} × {website['repository']} - multiple runs already completed")
                print(f"   📁 Existing result: {multiple_runs_result['test_dir'].name}")
                print(f"   🔄 Total runs: {multiple_runs_result['total_runs']}")
                print(f"   📊 Latest run: {multiple_runs_result['latest_run']}")
                return {
                    'model': model['name'],
                    'website': website['repository'],
                    'test_type': test_type,
                    'status': 'skipped',
                    'multiple_runs_result': multiple_runs_result,
                    'log_dir': str(multiple_runs_result['test_dir'])
                }
        
        # Check if this test already exists and has results
        existing_result = self._check_existing_test_result(model, website, test_type)
        if existing_result:
            print(f"⏭️ SKIPPING: {model['name']} × {website['repository']} - already completed")
            print(f"   📁 Existing result: {existing_result['test_dir'].name}")
            print(f"   📄 JSON file: {existing_result['json_file'].name} ({existing_result['content_size']} bytes)")
            
            # Show completion details if available
            if existing_result.get('data'):
                data = existing_result['data']
                if 'performance_metrics' in data:
                    metrics = data['performance_metrics']
                    total_gens = metrics.get('total_generations', 0)
                    total_urls = metrics.get('total_urls_extracted', 0)
                    print(f"   📊 Completion: {total_gens} generations, {total_urls} URLs generated")
                
                if 'accuracy_history' in data:
                    history_len = len(data['accuracy_history'])
                    print(f"   📈 Iterations: {history_len} accuracy history entries")
                
                # Check for run number
                if 'run_' in existing_result['json_file'].name:
                    run_number = existing_result['json_file'].name.split('run_')[1].split('_')[0]
                    print(f"   🔄 Run number: {run_number}")
            
            return {
                'model': model['name'],
                'website': website['repository'],
                'test_type': test_type,
                'status': 'skipped',
                'existing_result': existing_result,
                'log_dir': str(existing_result['test_dir'])
            }
        
        # Check for incomplete tests that can be continued
        incomplete_result = self._check_incomplete_test_result(model, website, test_type)
        if incomplete_result:
            resume_info = incomplete_result['resume_info']
            print(f"🔄 CONTINUING: {model['name']} × {website['repository']} - resuming incomplete test")
            print(f"   📁 Existing result: {incomplete_result['test_dir'].name}")
            print(f"   📄 JSON file: {incomplete_result['json_file'].name}")
            
            if resume_info['type'] == 'iterative_generation':
                print(f"   📈 Resuming iterative generation: {resume_info['current_generations']}/{resume_info['max_generations']} generations")
                print(f"   🔗 Using {len(resume_info['matched_urls'])} matched URLs from previous run")
            elif resume_info['type'] == 'multiple_runs':
                print(f"   🔄 Resuming multiple runs: {resume_info['current_runs']}/{resume_info['max_runs']} runs")
                print(f"   📊 Next run: {resume_info['next_run']}")
            elif resume_info['type'] == 'single_generation':
                print(f"   📊 Resuming generation: {resume_info['current_generations']}/{resume_info['max_generations']} generations")
                print(f"   🔗 Current URLs: {resume_info['current_urls']}")
            
            # Use the existing logger directory for continuation
            existing_logger = DebugLogger(incomplete_result['test_dir'], model['name'], website['repository'])
            self.debug_logger = existing_logger
            current_debug_logger = existing_logger
            
            # Continue the test with resume information
            try:
                if test_type == "3":  # Iterative generation
                    # Resume with matched URLs from previous run
                    matched_urls = resume_info.get('matched_urls', [])
                    result = self.test_iterative_generation(model, website, 100, resume_matched_urls=matched_urls)
                elif test_type == "6":  # Multiple runs
                    # Continue with next run number
                    next_run = resume_info.get('next_run', 1)
                    result = run_multiple_times(self, model, website, "3", num_runs=5)
                else:
                    # For other test types, just continue normally
                    if test_type == "1":
                        result = self.test_single_generation(model, website, 5)
                    elif test_type == "2":
                        result = self.test_multiple_routes(model, website, 3, 3)
                    else:
                        result = self.test_single_generation(model, website, 5)
                
                if result:
                    if isinstance(result, dict):
                        result['log_dir'] = str(incomplete_result['test_dir'])
                        result['status'] = 'continued'
                        result['resume_info'] = resume_info
                    else:
                        result = {
                            'result': result,
                            'log_dir': str(incomplete_result['test_dir']),
                            'status': 'continued',
                            'resume_info': resume_info
                        }
                    return result
                else:
                    return None
                    
            except Exception as e:
                print(f"❌ Error continuing test {model['name']} × {website['repository']}: {e}")
                return None
        
        try:
            # Create test-specific logger with proper model-website folder structure
            # For test_type "6", create run_1, run_2, etc. subfolders
            if test_type == "6":
                # For multiple runs, create a base folder and then run subfolders
                base_folder_name = f"test_{model['name']}_{website['repository'].replace('/', '_')}"
                test_logger = self._create_sub_logger(base_folder_name, model['name'], website['repository'])
                
                # Update progress bar for this model-website pair
                if hasattr(self, 'progress_bar') and hasattr(self.progress_bar, 'start_pair'):
                    pair_id = f"{model['name']}_{website['repository']}"
                    self.progress_bar.start_pair(pair_id)
                    print(f"🔄 Starting run for: {model['name']} × {website['repository']}")
            else:
                # For single tests, create a simple test folder
                test_logger = self._create_sub_logger(f"test_{model['name']}_{website['repository'].replace('/', '_')}", model['name'], website['repository'])
            
            # Store original logger and temporarily use test-specific logger
            original_logger = self.debug_logger
            self.debug_logger = test_logger
            # Update global reference for Ctrl+C handling
            current_debug_logger = test_logger
            
            # Update progress bar with detailed task info
            if hasattr(self, 'progress_bar'):
                current_task = f"Running: {model['name'][:15]} × {website['repository'][:20]}"
                self.progress_bar.update_current_task(current_task)
                print(f"🔄 Currently processing: {model['name']} × {website['repository']}")
            
            try:
                # Run the selected test type
                if test_type == "1":
                    result = self.test_single_generation(model, website, 5)
                elif test_type == "2":
                    result = self.test_multiple_routes(model, website, 3, 3)
                elif test_type == "3":
                    result = self.test_iterative_generation(model, website, 100)
                elif test_type == "6":
                    # For test type "6", run iterative generation 5 times for this specific model-website pair
                    print(f"🔄 Running 5 iterations for: {model['name']} × {website['repository']}")
                    result = self.test_iterative_generation_multiple_times(model, website, 100, 5, start_run=1)
                else:
                    result = self.test_single_generation(model, website, 5)
                
                if result:
                    # Ensure result is a dictionary before adding log_dir
                    if isinstance(result, dict):
                        result['log_dir'] = str(test_logger.debug_dir)
                        result['status'] = 'completed'
                    else:
                        # If result is not a dict, create a wrapper
                        result = {
                            'result': result,
                            'log_dir': str(test_logger.debug_dir),
                            'status': 'completed'
                        }
                    
                    # Update progress bar for completed test
                    if test_type == "6" and hasattr(self, 'progress_bar'):
                        pair_id = f"{model['name']}_{website['repository']}"
                        if hasattr(self.progress_bar, 'complete_run'):
                            # For multiple runs, complete all 5 runs for this pair
                            for _ in range(5):
                                self.progress_bar.complete_run(pair_id)
                        elif hasattr(self.progress_bar, 'update_done'):
                            self.progress_bar.update_done(5)  # Update for all 5 runs
                    else:
                        # For other test types, update normally
                        if hasattr(self, 'progress_bar') and hasattr(self.progress_bar, 'update_done'):
                            self.progress_bar.update_done(1)
                    
                    return result
                else:
                    return None
                    
            finally:
                # Restore original logger
                self.debug_logger = original_logger
                # Restore global reference for Ctrl+C handling
                current_debug_logger = original_logger
                
        except Exception as e:
            print(f"❌ Error in single test {model['name']} × {website['repository']}: {e}")
            return None

    def _process_website_batch_optimized(self, model, websites, test_type, batch_idx):
        """Process a batch of websites with optimized GPU utilization"""
        global current_debug_logger
        
        batch_results = []
        
        # Store original logger (don't create batch logger to avoid interference)
        original_logger = self.debug_logger
        current_debug_logger = original_logger
        
        try:
            # Process websites in parallel using ThreadPoolExecutor for I/O operations
            with ThreadPoolExecutor(max_workers=GPU_CONFIG['num_workers']) as executor:
                # Submit all websites for processing
                future_to_website = {}
                for website in websites:
                    future = executor.submit(self._run_single_test, model, website, test_type)
                    future_to_website[future] = website
                
                # Collect results as they complete
                for future in future_to_website:
                    try:
                        result = future.result(timeout=300)  # 5 minute timeout per website
                        if result:
                            batch_results.append(result)
                            
                            # Update progress bar for completed test
                            if test_type == "6" and hasattr(self, 'progress_bar'):
                                pair_id = f"{model['name']}_{website['repository']}"
                                if hasattr(self.progress_bar, 'complete_run'):
                                    # For multiple runs, complete all 5 runs for this pair
                                    for _ in range(5):
                                        self.progress_bar.complete_run(pair_id)
                                elif hasattr(self.progress_bar, 'update_done'):
                                    self.progress_bar.update_done(5)  # Update for all 5 runs
                            else:
                                # For other test types, update normally
                                if hasattr(self, 'progress_bar') and hasattr(self.progress_bar, 'update_done'):
                                    self.progress_bar.update_done(1)
                    except Exception as e:
                        website = future_to_website[future]
                        print(f"❌ Error processing {website['repository']}: {e}")
                        
                        # Still update progress for failed tests
                        if test_type == "6" and hasattr(self, 'progress_bar'):
                            pair_id = f"{model['name']}_{website['repository']}"
                            if hasattr(self.progress_bar, 'complete_run'):
                                # For multiple runs, complete all 5 runs for this pair even if failed
                                for _ in range(5):
                                    self.progress_bar.complete_run(pair_id)
                            elif hasattr(self.progress_bar, 'update_done'):
                                self.progress_bar.update_done(5)  # Update for all 5 runs
                        else:
                            # For other test types, update normally
                            if hasattr(self, 'progress_bar') and hasattr(self.progress_bar, 'update_done'):
                                self.progress_bar.update_done(1)
                        
        finally:
            # Restore original logger
            self.debug_logger = original_logger
            current_debug_logger = original_logger
        
        return batch_results

    def _check_existing_test_result(self, model, website, test_type):
        """Check if a test result already exists for this model-website combination"""
        try:
            # Create the expected directory name
            safe_model_name = model['name'].replace('/', '_').replace(' ', '_')
            safe_website_name = website['repository'].replace('/', '_').replace(' ', '_')
            
            # Look for existing test directories - use custom output directory if provided
            if self.custom_output_dir:
                validation_output_dir = Path(self.custom_output_dir)
            else:
                # Use absolute path to project root for Docker container compatibility
                validation_output_dir = Path("/workspace/validation_output")
            
            if not validation_output_dir.exists():
                return None
            
            # Search for existing test directories with this model-website combination
            matching_dirs = []
            for test_dir in validation_output_dir.iterdir():
                if not test_dir.is_dir():
                    continue
                
                # Check if this directory matches our model-website combination
                if (safe_model_name in test_dir.name and 
                    safe_website_name in test_dir.name and
                    test_dir.name.startswith("test_")):
                    matching_dirs.append(test_dir)
            
            if not matching_dirs:
                return None
            
            # Check each matching directory for complete results
            complete_results = []
            for test_dir in matching_dirs:
                json_dir = test_dir / "json_results"
                if not json_dir.exists():
                    continue
                
                json_files = list(json_dir.glob("*.json"))
                if not json_files:
                    continue
                
                # Check each JSON file for completeness
                for json_file in json_files:
                    try:
                        with open(json_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                            if len(content) < 1000:  # Skip files that are too small
                                continue
                            
                            # Try to parse JSON to check for completeness indicators
                            try:
                                data = json.loads(content)
                                
                                # Check if this is a complete test result
                                is_complete = False
                                
                                # Check for max generations reached
                                if 'performance_metrics' in data:
                                    total_generations = data['performance_metrics'].get('total_generations', 0)
                                    total_urls = data['performance_metrics'].get('total_urls_extracted', 0)
                                    
                                    # Consider complete if reached max generations (100) or generated substantial URLs
                                    if total_generations >= 100 or total_urls >= 50:
                                        is_complete = True
                                
                                # Check for iterative generation completion
                                if 'accuracy_history' in data:
                                    # If we have accuracy history, it means iterative generation was used
                                    # Check if we reached a good number of generations
                                    if len(data['accuracy_history']) >= 10:
                                        is_complete = True
                                
                                # Check for multiple runs (run_1, run_2, etc.)
                                if 'run_' in json_file.name:
                                    run_number = json_file.name.split('run_')[1].split('_')[0]
                                    try:
                                        run_num = int(run_number)
                                        if run_num >= 5:  # At least 5 runs completed
                                            is_complete = True
                                    except ValueError:
                                        pass
                                
                                if is_complete:
                                    complete_results.append({
                                        'test_dir': test_dir,
                                        'json_file': json_file,
                                        'content_size': len(content),
                                        'data': data
                                    })
                                    
                            except json.JSONDecodeError:
                                # If JSON parsing fails, check file size as fallback
                                if len(content) > 5000:  # Large file might be complete
                                    complete_results.append({
                                        'test_dir': test_dir,
                                        'json_file': json_file,
                                        'content_size': len(content),
                                        'data': None
                                    })
                                    
                    except Exception as e:
                        print(f"⚠️ Error reading {json_file}: {e}")
                        continue
            
            # If we have complete results, return the most recent one
            if complete_results:
                # Sort by modification time (most recent first)
                complete_results.sort(key=lambda x: x['json_file'].stat().st_mtime, reverse=True)
                return complete_results[0]
            
            return None
            
        except Exception as e:
            print(f"⚠️ Error checking existing test result: {e}")
            return None

    def _check_multiple_runs_completion(self, model, website, test_type):
        """Check if a test has been completed 5 times (multiple runs)"""
        try:
            # Create the expected directory name
            safe_model_name = model['name'].replace('/', '_').replace(' ', '_')
            safe_website_name = website['repository'].replace('/', '_').replace(' ', '_')
            
            # Look for existing test directories - use custom output directory if provided
            if self.custom_output_dir:
                validation_output_dir = Path(self.custom_output_dir)
            else:
                # Use absolute path to project root for Docker container compatibility
                validation_output_dir = Path("/workspace/validation_output")
            
            if not validation_output_dir.exists():
                return None
            
            # Search for existing test directories with this model-website combination
            matching_dirs = []
            for test_dir in validation_output_dir.iterdir():
                if not test_dir.is_dir():
                    continue
                
                # Check if this directory matches our model-website combination
                if (safe_model_name in test_dir.name and 
                    safe_website_name in test_dir.name and
                    test_dir.name.startswith("test_")):
                    matching_dirs.append(test_dir)
            
            if not matching_dirs:
                return None
            
            # Check each matching directory for multiple run results
            run_files = []
            for test_dir in matching_dirs:
                json_dir = test_dir / "json_results"
                if not json_dir.exists():
                    continue
                
                # Look for run_*.json files
                for json_file in json_dir.glob("run_*.json"):
                    try:
                        with open(json_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                            if len(content) < 1000:  # Skip files that are too small
                                continue
                            
                            # Extract run number
                            if 'run_' in json_file.name:
                                run_number = json_file.name.split('run_')[1].split('_')[0]
                                try:
                                    run_num = int(run_number)
                                    run_files.append({
                                        'test_dir': test_dir,
                                        'json_file': json_file,
                                        'run_number': run_num,
                                        'content_size': len(content)
                                    })
                                except ValueError:
                                    continue
                                    
                    except Exception as e:
                        print(f"⚠️ Error reading {json_file}: {e}")
                        continue
            
            # Check if we have at least 5 runs
            if len(run_files) >= 5:
                # Sort by run number and return the latest
                run_files.sort(key=lambda x: x['run_number'], reverse=True)
                
                # Additional check: verify that the runs are actually complete
                # Look for performance metrics or other completion indicators
                complete_runs = 0
                for run_file in run_files:
                    try:
                        with open(run_file['json_file'], 'r', encoding='utf-8') as f:
                            data = json.loads(f.read())
                            # Check if this run has meaningful results
                            if ('performance_metrics' in data and 
                                data['performance_metrics'].get('total_generations', 0) > 0):
                                complete_runs += 1
                    except:
                        continue
                
                # Only consider it complete if we have at least 5 complete runs
                if complete_runs >= 5:
                    return {
                        'test_dir': run_files[0]['test_dir'],
                        'total_runs': complete_runs,
                        'latest_run': run_files[0]['run_number'],
                        'run_files': run_files
                    }
            
            return None
            
        except Exception as e:
            print(f"⚠️ Error checking multiple runs completion: {e}")
            return None

    def _check_incomplete_test_result(self, model, website, test_type):
        """Check if there's an incomplete test that can be continued"""
        try:
            # Create the expected directory name
            safe_model_name = model['name'].replace('/', '_').replace(' ', '_')
            safe_website_name = website['repository'].replace('/', '_').replace(' ', '_')
            
            # Look for existing test directories - use custom output directory if provided
            if self.custom_output_dir:
                validation_output_dir = Path(self.custom_output_dir)
            else:
                # Use absolute path to project root for Docker container compatibility
                validation_output_dir = Path("/workspace/validation_output")
            
            if not validation_output_dir.exists():
                return None
            
            # Search for existing test directories with this model-website combination
            matching_dirs = []
            for test_dir in validation_output_dir.iterdir():
                if not test_dir.is_dir():
                    continue
                
                # Check if this directory matches our model-website combination
                if (safe_model_name in test_dir.name and 
                    safe_website_name in test_dir.name and
                    test_dir.name.startswith("test_")):
                    matching_dirs.append(test_dir)
            
            if not matching_dirs:
                return None
            
            # Check each matching directory for incomplete results
            incomplete_results = []
            for test_dir in matching_dirs:
                json_dir = test_dir / "json_results"
                if not json_dir.exists():
                    continue
                
                json_files = list(json_dir.glob("*.json"))
                if not json_files:
                    continue
                
                # Check each JSON file for incompleteness
                for json_file in json_files:
                    try:
                        with open(json_file, 'r', encoding='utf-8') as f:
                            content = f.read()
                            if len(content) < 1000:  # Skip files that are too small
                                continue
                            
                            # Try to parse JSON to check for incompleteness indicators
                            import json
                            try:
                                data = json.loads(content)
                                
                                # Check if this is an incomplete test result
                                is_incomplete = False
                                resume_info = {}
                                
                                # Check for incomplete iterative generation
                                if 'accuracy_history' in data:
                                    history = data['accuracy_history']
                                    if len(history) < 10:  # Not enough iterations
                                        is_incomplete = True
                                        resume_info['type'] = 'iterative_generation'
                                        resume_info['current_generations'] = len(history)
                                        resume_info['max_generations'] = 100
                                        resume_info['matched_urls'] = data.get('matched_urls_with_methods', [])
                                
                                # Check for incomplete multiple runs
                                elif 'run_' in json_file.name:
                                    run_number = json_file.name.split('run_')[1].split('_')[0]
                                    try:
                                        run_num = int(run_number)
                                        if run_num < 5:  # Not enough runs
                                            is_incomplete = True
                                            resume_info['type'] = 'multiple_runs'
                                            resume_info['current_runs'] = run_num
                                            resume_info['max_runs'] = 5
                                            resume_info['next_run'] = run_num + 1
                                    except ValueError:
                                        pass
                                
                                # Check for incomplete single/multiple routes
                                elif 'performance_metrics' in data:
                                    metrics = data['performance_metrics']
                                    total_gens = metrics.get('total_generations', 0)
                                    total_urls = metrics.get('total_urls_extracted', 0)
                                    
                                    if total_gens < 100 and total_urls < 50:
                                        is_incomplete = True
                                        resume_info['type'] = 'single_generation'
                                        resume_info['current_generations'] = total_gens
                                        resume_info['max_generations'] = 100
                                        resume_info['current_urls'] = total_urls
                                
                                if is_incomplete:
                                    incomplete_results.append({
                                        'test_dir': test_dir,
                                        'json_file': json_file,
                                        'content_size': len(content),
                                        'data': data,
                                        'resume_info': resume_info
                                    })
                                    
                            except json.JSONDecodeError:
                                # If JSON parsing fails, assume incomplete if file is small
                                if len(content) < 5000:
                                    incomplete_results.append({
                                        'test_dir': test_dir,
                                        'json_file': json_file,
                                        'content_size': len(content),
                                        'data': None,
                                        'resume_info': {'type': 'unknown', 'reason': 'small_file'}
                                    })
                                    
                    except Exception as e:
                        print(f"⚠️ Error reading {json_file}: {e}")
                        continue
            
            # If we have incomplete results, return the most recent one
            if incomplete_results:
                # Sort by modification time (most recent first)
                incomplete_results.sort(key=lambda x: x['json_file'].stat().st_mtime, reverse=True)
                return incomplete_results[0]
            
            return None
            
        except Exception as e:
            print(f"⚠️ Error checking incomplete test result: {e}")
            return None

def gpu_worker(workload, test_type, output_dir, gpu_id, stacking_strategy=2):
    """Worker function for GPU multiprocessing"""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    try:
        torch.cuda.set_device(0)  # Use first GPU in visible devices
        # Initialize debug test for this GPU
        debug_test = DebugTest()
        # Set the stacking strategy from the main process
        debug_test.stacking_strategy = stacking_strategy
        print(f"🎯 GPU {gpu_id} using stacking strategy: {stacking_strategy}")
        # Create a proper logger for this GPU worker
        from pathlib import Path
        # Use the main output directory, let individual tests create their own model-website folders
        debug_test.custom_output_dir = Path(output_dir)
        # Don't create a debug logger here - let _run_single_test create the proper model-website structure
        debug_test.debug_logger = None
        
        model = workload['model']
        websites = workload['websites']
        group_name = workload['group_name']
        
        print(f"🚀 GPU {gpu_id} starting: {model['name']} ({group_name}) - {len(websites)} websites")
        print(f"📊 GPU {gpu_id} will process: {[w['repository'] for w in websites[:3]]}{'...' if len(websites) > 3 else ''}")
        
        # Calculate optimal batch size for this model
        gpu_info = get_gpu_info()
        if gpu_info and len(gpu_info) > 0:
            available_vram = gpu_info[0]['free_memory_gb']
        else:
            available_vram = GPU_CONFIG['available_vram_gb']
        
        batch_size = calculate_optimal_batch_size(model['name'], available_vram)
        print(f"📊 GPU {gpu_id} batch size: {batch_size} (VRAM: {available_vram:.1f}GB)")
        
        # Create batches
        website_batches = create_data_batches(websites, batch_size)
        
        all_results = []
        skipped_results = []
        for batch_idx, website_batch in enumerate(website_batches):
            print(f"🔄 GPU {gpu_id} processing batch {batch_idx + 1}/{len(website_batches)} ({len(website_batch)} websites)")
            print(f"📋 Batch websites: {[w['repository'] for w in website_batch[:2]]}{'...' if len(website_batch) > 2 else ''}")
            
            # Process batch
            print(f"🔄 GPU {gpu_id} processing batch {batch_idx + 1}: {model['name']} × {len(website_batch)} websites")
            batch_results = debug_test._process_website_batch_optimized(model, website_batch, test_type, batch_idx)
            
            # Separate completed and skipped results
            for result in batch_results:
                if result and result.get('status') == 'skipped':
                    skipped_results.append(result)
                elif result:
                    all_results.append(result)
        
        print(f"✅ GPU {gpu_id} completed: {len(all_results)} completed, {len(skipped_results)} skipped")
        
        # Return results through multiprocessing queue
        return {
            'gpu_id': gpu_id,
            'model': model['name'],
            'results': all_results,
            'skipped': skipped_results,
            'log_dir': str(debug_test.debug_logger.debug_dir) if debug_test.debug_logger else 'N/A'
        }
        
    except Exception as e:
        print(f"❌ GPU {gpu_id} error: {e}")
        import traceback
        traceback.print_exc()
        return {
            'gpu_id': gpu_id,
            'model': workload['model']['name'],
            'results': [],
            'skipped': [],
            'error': str(e)
        }

def main():
    """Main function for debug testing with comprehensive logging"""
    import argparse
    from pathlib import Path
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Debug Test Program for Distributed Spring Validation')
    parser.add_argument('--outputfolder', type=str, help='Custom output folder path (default: validation_output)')
    args = parser.parse_args()
    
    # Set custom output directory if specified
    custom_output_dir = None
    if args.outputfolder:
        custom_output_dir = Path(args.outputfolder)
        print(f"📁 Using custom output directory: {custom_output_dir}")
    
    print("🔧 Debug Test Program for Distributed Spring Validation")
    print("=" * 80)
    print("This program tests ONE model with ONE website for step-by-step debugging")
    if custom_output_dir:
        print(f"All output will be saved to: {custom_output_dir}")
    else:
        print("All output will be saved to validation output folder structure")
    print("=" * 80)
    
    # Check and clean output directory at the very beginning
    check_and_clean_output_directory(custom_output_dir)
    
    try:
        # Initialize debug test
        debug_test = DebugTest(custom_output_dir)
        
        # Check for interruption
        if interrupted:
            print("🛑 Program interrupted during initialization")
            return False
        
        # Select stacking strategy first
        print(f"\n🔄 Select Stacking Strategy:")
        print(f"   1. Stack to next input (current behavior - combine initial URL with all matched URLs)")
        print(f"   2. Use generated matched URLs as next input (no initial URL, backtrack on no matches)")
        print(f"   3. Hybrid approach (use initial URL + matched URLs, backtrack on no matches)")
        
        stacking_choice = input("Enter stacking choice (1-3): ").strip()
        
        # Validate stacking choice
        if stacking_choice not in ["1", "2", "3"]:
            print("Invalid stacking choice, using default (option 2)...")
            stacking_choice = "2"
        
        # Store stacking strategy in debug_test instance
        debug_test.stacking_strategy = int(stacking_choice)
        
        # Select test model
        test_model = debug_test.select_test_model()
        
        # Select test website
        test_website = debug_test.select_test_website()
        
        # Ask user what to test
        print(f"\n🎯 What would you like to test?")
        print(f"   1. Single generation (1 route, 5 generations)")
        print(f"   2. Multiple routes (3 routes, 3 generations each)")
        print(f"   3. Iterative generation with route matching (until 10x source routes)")
        print(f"   4. Custom test")
        print(f"   5. Multiple runs (run the complete test 5 times)")
        print(f"   6. Iterative generation × 5 (run iterative generation 5 times per website)")
        
        choice = input("Enter choice (1-6): ").strip()
        
        # Add GPU strategy selection for comprehensive modes
        gpu_strategy = None
        if choice in ["1", "2", "3", "4", "6"] and (isinstance(test_model, list) or isinstance(test_website, list)):
            print(f"\n🖥️  GPU Strategy Selection:")
            print(f"   1. Sequential processing (single-threaded, one test at a time)")
            print(f"   2. Model-type batching (group by normal/seeddialog/distributed)")
            print(f"   3. Size-based batching (group by small/medium/large websites)")
            print(f"   4. Maximum parallel with GPU optimization (true multiprocessing)")
            
            gpu_choice = input("Enter GPU strategy (1-4): ").strip()
            if gpu_choice in ["1", "2", "3", "4"]:
                gpu_strategy = gpu_choice
            else:
                print("Invalid GPU choice, using default (option 1 - sequential processing)...")
                gpu_strategy = "1"
        
        if choice == "1":
            if isinstance(test_model, list) and isinstance(test_website, list):
                print(f"\n🚀 COMPREHENSIVE MODE: Running single generation for all {len(test_model)} models and {len(test_website)} websites")
                print("🖥️  Using comprehensive testing with GPU strategy")
                # Use comprehensive testing for multi-model multi-website scenarios
                result = debug_test.run_comprehensive_test(test_model, test_website, "1", gpu_strategy)
            elif isinstance(test_model, list):
                print(f"\n🚀 BATCH MODE: Running single generation for all {len(test_model)} models")
                result = debug_test.run_all_models(test_model, test_website, "1", gpu_strategy)
            elif isinstance(test_website, list):
                print(f"\n🚀 BATCH MODE: Running single generation for all {len(test_website)} websites")
                result = debug_test.run_website_batch(test_model, test_website, "1")
            else:
                result = debug_test.test_single_generation(test_model, test_website, 5)
        
        elif choice == "2":
            if isinstance(test_model, list) and isinstance(test_website, list):
                print(f"\n🚀 COMPREHENSIVE MODE: Running multiple routes for all {len(test_model)} models and {len(test_website)} websites")
                print("🖥️  Using comprehensive testing with GPU strategy")
                # Use comprehensive testing for multi-model multi-website scenarios
                result = debug_test.run_comprehensive_test(test_model, test_website, "2", gpu_strategy)
            elif isinstance(test_model, list):
                print(f"\n🚀 BATCH MODE: Running multiple routes for all {len(test_model)} models")
                result = debug_test.run_all_models(test_model, test_website, "2", gpu_strategy)
            elif isinstance(test_website, list):
                print(f"\n🚀 BATCH MODE: Running multiple routes for all {len(test_website)} websites")
                result = debug_test.run_website_batch(test_model, test_website, "2", gpu_strategy)
            else:
                result = debug_test.test_multiple_routes(test_model, test_website, 3, 3)
        
        elif choice == "3":
            if isinstance(test_model, list) and isinstance(test_website, list):
                print(f"\n🚀 COMPREHENSIVE MODE: Running iterative generation for all {len(test_model)} models and {len(test_website)} websites")
                print("🖥️  Using comprehensive testing with GPU strategy")
                # Use comprehensive testing for multi-model multi-website scenarios
                result = debug_test.run_comprehensive_test(test_model, test_website, "3", gpu_strategy)
            elif isinstance(test_model, list):
                print(f"\n🚀 BATCH MODE: Running iterative generation for all {len(test_model)} models")
                result = debug_test.run_all_models(test_model, test_website, "3", gpu_strategy)
            elif isinstance(test_website, list):
                print(f"\n🚀 BATCH MODE: Running iterative generation for all {len(test_website)} websites")
                result = debug_test.run_website_batch(test_model, test_website, "3", gpu_strategy)
            else:
                result = debug_test.test_iterative_generation(test_model, test_website, 100)
        
        elif choice == "4":
            num_routes = int(input("Number of routes to test: "))
            generations_per_route = int(input("Generations per route: "))
            if isinstance(test_model, list) and isinstance(test_website, list):
                print(f"\n🚀 COMPREHENSIVE MODE: Running custom test for all {len(test_model)} models and {len(test_website)} websites")
                print("🖥️  Using comprehensive testing with GPU strategy")
                # Use comprehensive testing for multi-model multi-website scenarios
                result = debug_test.run_comprehensive_test(test_model, test_website, "2", gpu_strategy)
            elif isinstance(test_model, list):
                print(f"\n🚀 BATCH MODE: Running custom test for all {len(test_model)} models")
                result = debug_test.run_all_models(test_model, test_website, "2")
            elif isinstance(test_website, list):
                print(f"\n🚀 BATCH MODE: Running custom test for all {len(test_website)} websites")
                result = debug_test.run_website_batch(test_model, test_website, "2")
            else:
                result = debug_test.test_multiple_routes(test_model, test_website, num_routes, generations_per_route)
        
        elif choice == "5":
            num_runs = int(input("Number of runs (default 5): ") or "5")
            print(f"\n🎯 What test type to run {num_runs} times?")
            print(f"   1. Single generation (1 route, 5 generations)")
            print(f"   2. Multiple routes (3 routes, 3 generations each)")
            print(f"   3. Iterative generation with route matching (until 10x source routes)")
            test_type = input("Enter test type (1-3): ").strip()
            all_results = run_multiple_times(debug_test, test_model, test_website, test_type, num_runs=num_runs)
        
        elif choice == "6":
            if isinstance(test_model, list) and isinstance(test_website, list):
                print(f"\n🚀 COMPREHENSIVE MODE: Running iterative generation multiple times for all {len(test_model)} models and {len(test_website)} websites")
                print("🖥️  Using comprehensive testing with GPU strategy")
                # Use comprehensive testing for multi-model multi-website scenarios
                result = debug_test.run_comprehensive_test(test_model, test_website, "6", gpu_strategy)
            elif isinstance(test_model, list):
                print(f"\n🚀 BATCH MODE: Running iterative generation multiple times for all {len(test_model)} models")
                result = debug_test.run_all_models(test_model, test_website, "6", gpu_strategy)
            elif isinstance(test_website, list):
                print(f"\n🚀 BATCH MODE: Running iterative generation multiple times for all {len(test_website)} websites")
                result = debug_test.run_website_batch(test_model, test_website, "6", gpu_strategy)
            else:
                # For single model/single website, run iterative generation 5 times using run_multiple_times
                result = run_multiple_times(debug_test, test_model, test_website, "3", num_runs=5)
        
        else:
            print("❌ Invalid choice, using default (option 3)")
            result = debug_test.test_iterative_generation(test_model, test_website, 100)
        
        print(f"\n🎉 Test completed successfully!")
        return True
        
    except KeyboardInterrupt:
        print(f"\n\n🛑 INTERRUPTED BY USER (Ctrl+C)")
        return False
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


# Standalone functions for multiprocessing
def process_model_on_gpu_standalone(model, gpu_id, test_type, website, custom_output_dir=None):
    """Standalone function to process a model on a specific GPU (for multiprocessing)"""
    try:
        # Import necessary modules for multiprocessing
        import sys
        import os
        from pathlib import Path
        
        # Add current directory to path for imports
        sys.path.insert(0, str(Path(__file__).parent))
        
        # Import required modules
        from config import ValidationConfig, check_gpu_availability
        from progress_bar_manager import ProgressBarManager, HierarchicalProgressBarManager
        
        # Set CUDA device for this process
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        import torch
        torch.cuda.set_device(0)  # Use first GPU in visible devices
        
        print(f"🔧 GPU {gpu_id}: Setting CUDA_VISIBLE_DEVICES={gpu_id}")
        print(f"🔧 GPU {gpu_id}: torch.cuda.current_device() = {torch.cuda.current_device()}")
        print(f"🔧 GPU {gpu_id}: torch.cuda.device_count() = {torch.cuda.device_count()}")
        
        print(f"🚀 GPU {gpu_id}: Starting {model['name']}")
        
        # Create a new DebugTest instance for this process
        thread_debug_test = DebugTest(custom_output_dir)
        thread_debug_test.stacking_strategy = 2  # Default stacking strategy
        
        # Set the GPU for this instance
        thread_debug_test.target_gpu_id = gpu_id
        
        # Create model-specific logger with proper folder structure
        # For option 6, we need to ensure consistent folder naming across processes
        if test_type == "6":
            # Use a consistent base folder name without timestamp for option 6
            base_folder_name = f"test_{model['name']}_{website['repository'].replace('/', '_')}"
            model_logger = thread_debug_test._create_sub_logger(base_folder_name, model['name'], website['repository'], use_timestamp=False)
        else:
            model_logger = thread_debug_test._create_sub_logger(f"model_{model['name']}", model['name'], website['repository'], use_timestamp=True)
        thread_debug_test.debug_logger = model_logger
        
        # Run the selected test type
        print(f"🔧 GPU {gpu_id}: Running test type {test_type}")
        if test_type == "1":
            result = thread_debug_test.test_single_generation(model, website, 5)
        elif test_type == "2":
            result = thread_debug_test.test_multiple_routes(model, website, 3, 3)
        elif test_type == "3":
            result = thread_debug_test.test_iterative_generation(model, website, 100)
        elif test_type == "6":
            # For test type "6", run iterative generation 5 times for this specific model-website pair
            print(f"🔄 Running 5 iterations for: {model['name']} × {website['repository']}")
            result = thread_debug_test.test_iterative_generation_multiple_times(model, website, 100, 5, start_run=1)
        else:
            result = thread_debug_test.test_single_generation(model, website, 5)
        
        if result:
            print(f"✅ GPU {gpu_id}: {model['name']} completed successfully")
            return {
                'model': model['name'],
                'gpu_id': gpu_id,
                'result': result,
                'log_dir': str(model_logger.debug_dir),
                'success': True
            }
        else:
            print(f"❌ GPU {gpu_id}: {model['name']} failed")
            return {
                'model': model['name'],
                'gpu_id': gpu_id,
                'result': None,
                'log_dir': None,
                'success': False
            }
            
    except Exception as e:
        print(f"❌ GPU {gpu_id}: Error processing {model['name']}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'model': model['name'],
            'gpu_id': gpu_id,
            'result': None,
            'log_dir': None,
            'success': False,
            'error': str(e)
        }

def process_website_on_gpu_standalone(website, gpu_id, test_type, model_info, custom_output_dir=None):
    """Standalone function to process a website on a specific GPU (for multiprocessing)"""
    try:
        # Import necessary modules for multiprocessing
        import sys
        import os
        from pathlib import Path
        
        # Add current directory to path for imports
        sys.path.insert(0, str(Path(__file__).parent))
        
        # Import required modules
        from config import ValidationConfig, check_gpu_availability
        from progress_bar_manager import ProgressBarManager, HierarchicalProgressBarManager
        
        # Set CUDA device for this process
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        import torch
        torch.cuda.set_device(0)  # Use first GPU in visible devices
        
        print(f"🔧 GPU {gpu_id}: Setting CUDA_VISIBLE_DEVICES={gpu_id}")
        print(f"🔧 GPU {gpu_id}: torch.cuda.current_device() = {torch.cuda.current_device()}")
        print(f"🔧 GPU {gpu_id}: torch.cuda.device_count() = {torch.cuda.device_count()}")
        
        print(f"🚀 GPU {gpu_id}: Starting {website['repository']}")
        
        # Create a new DebugTest instance for this process
        thread_debug_test = DebugTest(custom_output_dir)
        thread_debug_test.stacking_strategy = 2  # Default stacking strategy
        
        # Set the GPU for this instance
        thread_debug_test.target_gpu_id = gpu_id
        
        # Create website-specific logger with proper folder structure
        # For option 6, we need to ensure consistent folder naming across processes
        if test_type == "6":
            # Use a consistent base folder name without timestamp for option 6
            base_folder_name = f"test_{model_info['name']}_{website['repository'].replace('/', '_')}"
            website_logger = thread_debug_test._create_sub_logger(base_folder_name, model_info['name'], website['repository'], use_timestamp=False)
        else:
            website_logger = thread_debug_test._create_sub_logger(f"website_{website['repository'].replace('/', '_')}", model_info['name'], website['repository'], use_timestamp=True)
        thread_debug_test.debug_logger = website_logger
        
        # Run the selected test type
        print(f"🔧 GPU {gpu_id}: Running test type {test_type}")
        if test_type == "1":
            result = thread_debug_test.test_single_generation(model_info, website, 5)
        elif test_type == "2":
            result = thread_debug_test.test_multiple_routes(model_info, website, 3, 3)
        elif test_type == "3":
            result = thread_debug_test.test_iterative_generation(model_info, website, 100)
        elif test_type == "6":
            # For test type "6", run iterative generation 5 times for this specific model-website pair
            print(f"🔄 Running 5 iterations for: {model_info['name']} × {website['repository']}")
            result = thread_debug_test.test_iterative_generation_multiple_times(model_info, website, 100, 5, start_run=1)
        else:
            result = thread_debug_test.test_single_generation(model_info, website, 5)
        
        if result:
            print(f"✅ GPU {gpu_id}: {website['repository']} completed successfully")
            return {
                'website': website['repository'],
                'gpu_id': gpu_id,
                'result': result,
                'log_dir': str(website_logger.debug_dir),
                'success': True
            }
        else:
            print(f"❌ GPU {gpu_id}: {website['repository']} failed")
            return {
                'website': website['repository'],
                'gpu_id': gpu_id,
                'result': None,
                'log_dir': None,
                'success': False
            }
            
    except Exception as e:
        print(f"❌ GPU {gpu_id}: Error processing {website['repository']}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'website': website['repository'],
            'gpu_id': gpu_id,
            'result': None,
            'log_dir': None,
            'success': False,
            'error': str(e)
        }

def run_multiple_times(debug_test, test_model, test_website, choice, gpu_strategy=None, num_runs=5):
    """Run the complete program multiple times with numbered subfolders"""
    print(f"\n🔄 MULTIPLE RUNS MODE: Running complete program {num_runs} times")
    print("=" * 80)
    
    all_run_results = []
    
    for run_num in range(1, num_runs + 1):
        print(f"\n🔄 RUN {run_num}/{num_runs}")
        print("=" * 60)
        
        # Show what we're currently running
        if isinstance(test_model, list) and isinstance(test_website, list):
            print(f"📊 Running comprehensive test: {len(test_model)} models × {len(test_website)} websites")
        elif isinstance(test_model, list):
            print(f"📊 Running batch test: {len(test_model)} models × 1 website")
        elif isinstance(test_website, list):
            print(f"📊 Running batch test: 1 model × {len(test_website)} websites")
        else:
            print(f"📊 Running single test: {test_model.get('name', 'unknown')} × {test_website.get('repository', 'unknown')}")
        
        # Set current run number for progress bar tracking
        debug_test.current_run_number = run_num
        
        # Create run-specific logger with proper model-website folder structure
        # Extract model and website names for proper folder structure
        if isinstance(test_model, dict):
            model_name = test_model.get('name', 'unknown_model')
        elif isinstance(test_model, list) and len(test_model) > 0:
            model_name = test_model[0].get('name', 'multiple_models')
        else:
            model_name = 'unknown_model'
            
        if isinstance(test_website, dict):
            website_name = test_website.get('repository', 'unknown_website')
        elif isinstance(test_website, list) and len(test_website) > 0:
            website_name = test_website[0].get('repository', 'multiple_websites')
        else:
            website_name = 'unknown_website'
            
        # Create the proper folder structure: test_model_website/run_X
        base_folder_name = f"test_{model_name}_{website_name.replace('/', '_')}"
        run_logger = debug_test._create_sub_logger(f"run_{run_num}", model_name, website_name)
        # Store run number in logger for JSON file naming
        run_logger.current_run_number = run_num
        
        # Store original logger and temporarily use run-specific logger
        original_logger = debug_test.debug_logger
        debug_test.debug_logger = run_logger
        
        # Update global reference for Ctrl+C handling
        global current_debug_logger
        current_debug_logger = run_logger
        
        try:
            # Capture all console output for this run
            with run_logger.capture_output():
                # Run the selected test based on the configuration
                if isinstance(test_model, list) and isinstance(test_website, list):
                    # For comprehensive testing, we should NOT call run_comprehensive_test multiple times
                    # Instead, we should run each model-website pair individually
                    print(f"❌ ERROR: run_multiple_times should not be called with comprehensive test lists")
                    print(f"   This would run the entire comprehensive test {num_runs} times instead of each pair {num_runs} times")
                    print(f"   Use test_type '6' in _run_single_test instead")
                    raise ValueError("run_multiple_times called with comprehensive test lists - use test_type '6' instead")
                elif isinstance(test_model, list):
                    # All models, single website
                    results = debug_test.run_all_models(test_model, test_website, choice, gpu_strategy)
                    run_results = {
                        'run_number': run_num,
                        'test_type': 'all_models',
                        'results': results,
                        'log_dir': str(run_logger.debug_dir)
                    }
                elif isinstance(test_website, list):
                    # Single model, all websites
                    results = debug_test.run_website_batch(test_model, test_website, choice, gpu_strategy)
                    run_results = {
                        'run_number': run_num,
                        'test_type': 'all_websites',
                        'results': results,
                        'log_dir': str(run_logger.debug_dir)
                    }
                else:
                    # Single model, single website
                    if choice == "1":
                        result = debug_test.test_single_generation(test_model, test_website, 5)
                    elif choice == "2":
                        result = debug_test.test_multiple_routes(test_model, test_website, 3, 3)
                    elif choice == "3":
                        result = debug_test.test_iterative_generation(test_model, test_website, 100)
                    else:
                        result = debug_test.test_single_generation(test_model, test_website, 5)
                    
                    run_results = {
                        'run_number': run_num,
                        'test_type': 'single_test',
                        'results': result,
                        'log_dir': str(run_logger.debug_dir)
                    }
            
            all_run_results.append(run_results)
            print(f"✅ Run {run_num} completed successfully")
            
            # Update progress bar run counter AFTER run completes successfully
            if hasattr(debug_test, 'progress_bar') and debug_test.progress_bar:
                if hasattr(debug_test.progress_bar, 'update_run_done'):
                    debug_test.progress_bar.update_run_done(1)
                elif hasattr(debug_test.progress_bar, 'update_done'):
                    debug_test.progress_bar.update_done(1)
            
        except Exception as e:
            print(f"❌ Error in run {run_num}: {e}")
            import traceback
            traceback.print_exc()
            
            # Still update progress bar even if run fails
            if hasattr(debug_test, 'progress_bar') and debug_test.progress_bar:
                if hasattr(debug_test.progress_bar, 'update_run_done'):
                    debug_test.progress_bar.update_run_done(1)
                elif hasattr(debug_test.progress_bar, 'update_done'):
                    debug_test.progress_bar.update_done(1)
            
        finally:
            # Restore original logger
            debug_test.debug_logger = original_logger
            current_debug_logger = original_logger
    
    # Create summary of all runs
    print(f"\n📋 MULTIPLE RUNS SUMMARY")
    print("=" * 80)
    print(f"Total runs: {num_runs}")
    print(f"Successful runs: {len(all_run_results)}")
    print(f"Failed runs: {num_runs - len(all_run_results)}")
    
    if all_run_results:
        print(f"\n📊 RUNS SUMMARY:")
        for run_info in all_run_results:
            print(f"   Run {run_info['run_number']}: {run_info['test_type']} - {run_info['log_dir']}")
    
    return all_run_results


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 