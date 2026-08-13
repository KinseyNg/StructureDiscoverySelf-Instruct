#!/usr/bin/env python3
"""
Model Performance Display Script
Automatically finds and displays performance results for each SLM model
Optimized with multiprocessing and threading for faster execution

Features:
- Parallel processing for faster analysis of large datasets
- Progress tracking and timing information
- Automatic worker optimization based on workload
- Chunked processing for memory efficiency
- Performance comparison between sequential and parallel methods
- Command-line configuration options

Usage:
    python show_model_performance.py                    # Default parallel processing
    python show_model_performance.py --sequential       # Use sequential processing
    python show_model_performance.py --compare          # Compare performance methods
    python show_model_performance.py --workers 4        # Use 4 worker processes
    python show_model_performance.py --auto-optimize    # Auto-optimize worker count
    python show_model_performance.py --no-progress      # Disable progress tracking
    python show_model_performance.py --output-dir path  # Specify output directory

Performance Tips:
- Use --auto-optimize for automatic worker count optimization
- Use --compare to benchmark performance on your system
- For very large datasets (>100 folders), chunked processing is automatically enabled
- I/O-bound operations use threading, CPU-bound operations use multiprocessing
"""

import os
import json
import glob
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import re
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import threading
from functools import partial
import time
import argparse
import sys

try:
    from tabulate import tabulate
    TABULATE_AVAILABLE = True
except ImportError:
    TABULATE_AVAILABLE = False
    print("⚠️  tabulate not available. Install with: pip install tabulate")
    print("   Will use simple table format instead.")

# Global configuration for parallel processing
MAX_WORKERS = min(mp.cpu_count(), 8)  # Limit to 8 workers max
CHUNK_SIZE = 10  # Process folders in chunks for better memory management

# Configuration flags
USE_PARALLEL_PROCESSING = True  # Set to False to use sequential processing
SHOW_PROGRESS = True  # Show progress bars and timing information
USE_THREADING_FOR_IO = True  # Use threading for I/O operations


def show_usage_examples():
    """Show usage examples and performance tips"""
    print("📖 USAGE EXAMPLES AND PERFORMANCE TIPS")
    print("=" * 60)
    print()
    print("🚀 Basic Usage:")
    print("   python show_model_performance.py")
    print("   python show_model_performance.py --output-dir my_validation_output")
    print()
    print("⚡ Performance Options:")
    print("   python show_model_performance.py --compare          # Benchmark both methods")
    print("   python show_model_performance.py --auto-optimize    # Auto-tune worker count")
    print("   python show_model_performance.py --workers 6        # Use 6 workers")
    print()
    print("🐌 Sequential Processing (for debugging):")
    print("   python show_model_performance.py --sequential")
    print()
    print("📊 Progress and Output Control:")
    print("   python show_model_performance.py --no-progress      # Disable progress bars")
    print()
    print("💡 Performance Tips:")
    print("   • Use --compare to find optimal settings for your system")
    print("   • --auto-optimize works well for most workloads")
    print("   • For large datasets (>100 folders), chunked processing is automatic")
    print("   • I/O operations use threading, CPU operations use multiprocessing")
    print()


def parse_command_line_args():
    """Parse command line arguments"""
    global USE_PARALLEL_PROCESSING, SHOW_PROGRESS, MAX_WORKERS
    
    parser = argparse.ArgumentParser(
        description="Analyze model performance from validation output folders",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=show_usage_examples()
    )
    
    parser.add_argument('--sequential', action='store_true',
                       help='Use sequential processing instead of parallel')
    
    parser.add_argument('--compare', action='store_true',
                       help='Compare sequential vs parallel processing performance')
    
    parser.add_argument('--auto-optimize', action='store_true',
                       help='Automatically optimize worker count based on workload')
    
    parser.add_argument('--workers', type=int, default=MAX_WORKERS,
                       help=f'Number of worker processes (default: {MAX_WORKERS})')
    
    parser.add_argument('--output-dir', type=str, default='validation_output',
                       help='Output directory containing validation folders (default: validation_output)')
    
    parser.add_argument('--no-progress', action='store_true',
                       help='Disable progress bars and detailed output')
    
    parser.add_argument('--help-extended', action='store_true',
                       help='Show extended help with examples')
    
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode with detailed folder analysis')
    
    parser.add_argument('--limit-folders', type=int,
                       help='Limit the number of folders to process (for testing)')
    
    parser.add_argument('--show-filtering-details', action='store_true',
                       help='Show detailed information about folder filtering and duplicates')
    
    parser.add_argument('--check-generation-runs', action='store_true',
                       help='Check that each folder contains exactly 5 generation runs')
    
    args = parser.parse_args()
    
    # Update global variables
    USE_PARALLEL_PROCESSING = not args.sequential
    SHOW_PROGRESS = not args.no_progress
    MAX_WORKERS = args.workers
    
    if args.help_extended:
        print(show_usage_examples())
        sys.exit(0)
    
    return args


def debug_directory_structure(output_dir):
    """Debug and analyze the actual directory structure"""
    print("🔍 SCANNING VALIDATION OUTPUT DIRECTORY")
    print("=" * 60)
    
    if not os.path.exists(output_dir):
        print(f"❌ Directory {output_dir} does not exist!")
        return []
    
    # Get all directories in validation_output
    all_dirs = []
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        if os.path.isdir(item_path):
            all_dirs.append(item)
    
    print(f"📁 Found {len(all_dirs)} directories in {output_dir}")
    
    return all_dirs


def analyze_folder_patterns(directories):
    """Analyze folder naming patterns to understand the structure"""
    patterns = {
        'test_': [],
        'validation_output_': [],
        'other': []
    }
    
    for dir_name in directories:
        if dir_name.startswith('test_'):
            patterns['test_'].append(dir_name)
        elif dir_name.startswith('validation_output_'):
            patterns['validation_output_'].append(dir_name)
        else:
            patterns['other'].append(dir_name)
    
    print(f"📊 Pattern Analysis: test_ ({len(patterns['test_'])}), validation_output_ ({len(patterns['validation_output_'])}), other ({len(patterns['other'])})")
    
    return patterns


def find_timestamps_in_parts(parts):
    """Find timestamps in parts, handling both combined and split formats"""
    timestamps = []
    
    # First, try to find combined timestamps (YYYYMMDD_HHMMSS)
    for i, part in enumerate(parts):
        if re.match(r'^\d{8}_\d{6}$', part):
            timestamps.append((i, part))
    
    # If no combined timestamps found, try to find split timestamps
    if len(timestamps) == 0:
        for i in range(len(parts) - 1):
            # Check if current part is YYYYMMDD and next part is HHMMSS
            if (re.match(r'^\d{8}$', parts[i]) and 
                re.match(r'^\d{6}$', parts[i + 1])):
                combined_timestamp = f"{parts[i]}_{parts[i + 1]}"
                timestamps.append((i, combined_timestamp))
    
    return timestamps


def get_website_after_timestamp(parts, timestamp_idx, is_split_timestamp=False):
    """Get website part after a timestamp, handling split timestamp format"""
    if is_split_timestamp:
        # For split timestamps, skip both the date and time parts
        return '_'.join(parts[timestamp_idx + 2:])
    else:
        # For combined timestamps, skip just the timestamp part
        return '_'.join(parts[timestamp_idx + 1:])


def classify_folder_type(folder_name):
    """Classify folder by type based on the first word after 'test_' or the first word"""
    if folder_name.startswith('test_'):
        parts = folder_name.split('_')
        if len(parts) >= 2:
            first_word = parts[1]
            if first_word == 'raw':
                return 'raw'  # Type 1: Raw SLM
            elif first_word == 'seeddialog':
                return 'seeddialog'  # Type 2: Seed Dialog
            else:
                # For self-instruct, the first word after 'test_' is the model name
                # Examples: test_distilgpt2_fixed_..., test_qwen3-32b_...
                return 'self-instruct'  # Type 3: Self-Instruct Dialog
    else:
        # Handle folders that don't start with 'test_'
        parts = folder_name.split('_')
        if len(parts) >= 1:
            first_word = parts[0]
            if first_word == 'raw':
                return 'raw'
            elif first_word == 'seeddialog':
                return 'seeddialog'
            elif first_word in ['validation_output', 'output']:
                return 'validation_output'
            else:
                # Try to determine if this is a model name (contains common model patterns)
                if any(pattern in first_word.lower() for pattern in ['qwen', 'gpt', 'llama', 'phi', 'falcon', 'tiny']):
                    return 'self-instruct'  # Assume self-instruct for model names
                else:
                    return 'unknown'
    
    return "unknown"


def extract_raw_model_name(parts, timestamps):
    """Extract model name from RAW type folder parts more flexibly"""
    if len(timestamps) < 2:
        return None
    
    # Find the first timestamp index
    first_timestamp_idx = timestamps[0][0]
    
    # For RAW folders, the model name is everything between 'raw' and the first timestamp
    # Pattern: test_raw_[model_parts]_[timestamp1]_[timestamp2]_[website]
    
    # Start from index 2 (after 'test_raw')
    model_start_idx = 2
    
    # End at the first timestamp
    model_end_idx = first_timestamp_idx
    
    if model_start_idx >= model_end_idx:
        return None
    
    # Extract model parts
    model_parts = parts[model_start_idx:model_end_idx]
    
    if not model_parts:
        return None
    
    # Handle different patterns:
    # 1. test_raw_TinyLlama_TinyLlama-1.1B -> use the last part (TinyLlama-1.1B)
    # 2. test_raw_distilgpt2 -> use the part (distilgpt2)
    # 3. test_raw_microsoft-phi2_2 -> use microsoft-phi2 (remove trailing _2)
    # 4. test_raw_tiiuae_falcon-7b_ -> use falcon-7b (remove trailing _)
    # 5. test_raw_Qwen_Qwen3-0.6B -> use Qwen3-0.6B (second part)
    # 6. test_raw_gpt2 -> use gpt2 (single part)
    
    if len(model_parts) == 1:
        # Single part: test_raw_gpt2, test_raw_distilgpt2
        model_name = model_parts[0]
    elif len(model_parts) == 2:
        # Two parts: test_raw_TinyLlama_TinyLlama-1.1B, test_raw_Qwen_Qwen3-0.6B
        # Use the second part (more specific)
        model_name = model_parts[1]
    elif len(model_parts) == 3:
        # Three parts: test_raw_tiiuae_falcon-7b
        # Join the second and third parts: tiiuae_falcon-7b -> falcon-7b
        if model_parts[0] == 'tiiuae':
            model_name = model_parts[1] + '-' + model_parts[2]
        else:
            # For other three-part patterns, join all parts
            model_name = '_'.join(model_parts)
    else:
        # Multiple parts: test_raw_microsoft-phi2_2 or other complex patterns
        # Join all parts and clean up
        model_name = '_'.join(model_parts)
    
    # Clean up common suffixes
    model_name = model_name.rstrip('_')
    
    # Handle specific patterns
    if model_name.endswith('_2'):
        model_name = model_name[:-2]  # Remove trailing _2
    elif model_name.endswith('_'):
        model_name = model_name[:-1]  # Remove trailing _
    
    # Normalize model names for consistency
    model_name = model_name.replace('Qwen3-0.6B', 'qwen3-0.6b')  # Normalize case
    model_name = model_name.replace('Qwen1.5-0.5B', 'qwen1.5-0.5b')
    model_name = model_name.replace('Qwen1.5-4B', 'qwen1.5-4b')
    model_name = model_name.replace('TinyLlama-1.1B-Chat-v1.0', 'tinyllama-1.1b-chat-v1.0')
    
    return model_name


def extract_model_info_from_folders(directories):
    """Extract model information from folder names using multiple patterns with type classification"""
    model_folders = defaultdict(list)
    
    for dir_name in directories:
        # Classify folder type
        folder_type = classify_folder_type(dir_name)
        
        # Try different patterns
        if dir_name.startswith('test_'):
            # Pattern: test_{type}_{model}_{model_variant}_{timestamp1}_{timestamp2}_{website}
            # Examples:
            # test_raw_TinyLlama_TinyLlama-1.1B-Chat-v1.0_20250724_114535_20250725_022415_steellee_sao
            # test_seeddialog_distilgpt2_fixed_20250705_203103_20250713_021624_szerhusenBC_jwt-spring-security-demo
            # test_distilgpt2_fixed_20250630_205651_20250713_023608_mewebstudio_java-spring-boot-boilerplate
            parts = dir_name.split('_')
            
            # For RAW folders, we need at least 5 parts: test_raw_model_timestamp1_timestamp2_website
            # For other types, we need at least 6 parts
            min_parts = 5 if folder_type == 'raw' else 6
            
            if len(parts) >= min_parts:
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Use the second timestamp for comparison (more recent)
                    second_timestamp_idx, second_timestamp = timestamps[1]
                    
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[second_timestamp_idx])
                    
                    # Website is everything after the second timestamp
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
                    
                    # Extract model name based on type
                    if folder_type == 'raw':
                        # Use the new flexible extraction function for RAW folders
                        model_name = extract_raw_model_name(parts, timestamps)
                        if model_name is None:
                            continue  # Skip if we can't extract model name
                    elif folder_type == 'seeddialog':
                        # For seeddialog: test_seeddialog_distilgpt2_fixed_20250705_203102_...
                        # Model is parts[2] + parts[3] (distilgpt2_fixed)
                        model_name = f"{parts[2]}_{parts[3]}"
                    else:  # self-instruct
                        # For self-instruct: test_distilgpt2_fixed_20250630_205651_...
                        # Model is parts[1] + parts[2] (distilgpt2_fixed)
                        model_name = f"{parts[1]}_{parts[2]}"
                    
                    # Create key with type, model, and website
                    key = f"{folder_type}_{model_name}_{website}"
                    model_folders[key].append((second_timestamp, dir_name))
        
        elif dir_name.startswith('validation_output_'):
            # Pattern: validation_output_{timestamp}
            parts = dir_name.split('_')
            if len(parts) >= 3:
                timestamp = parts[2]
                # Try to extract model info from subdirectories
                key = f"validation_output_{timestamp}"
                model_folders[key].append((timestamp, dir_name))
        
        else:
            # Pattern: {type}_{timestamp1}_{timestamp2}_{website}
            # Example: tinyllama_20250709_015030_20250713_230257_bz51_SpringBoot-Dubbo-Docker-Jenkins
            parts = dir_name.split('_')
            if len(parts) >= 4:
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Use the second timestamp for comparison (more recent)
                    second_timestamp_idx, second_timestamp = timestamps[1]
                    
                    # Model is everything before the first timestamp
                    first_timestamp_idx = timestamps[0][0]
                    model_name = '_'.join(parts[:first_timestamp_idx])
                    
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[second_timestamp_idx])
                    
                    # Website is everything after the second timestamp
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
                    
                    # Use folder_type instead of model_name for classification
                    key = f"{folder_type}_{model_name}_{website}"
                    model_folders[key].append((second_timestamp, dir_name))
                else:
                    # Fallback: try to extract timestamp pattern
                    timestamp_match = re.search(r'(\d{8}_\d{6})', dir_name)
                    if timestamp_match:
                        timestamp = timestamp_match.group(1)
                        key = f"other_{timestamp}"
                        model_folders[key].append((timestamp, dir_name))
    
    return model_folders


def find_latest_folders(model_folders):
    """Find the latest folder for each model"""
    latest_folders = {}
    
    for model_key, folders in model_folders.items():
        if not folders:
            continue
            
        # Sort by timestamp (assuming YYYYMMDD_HHMMSS format)
        sorted_folders = sorted(folders, key=lambda x: x[0], reverse=True)
        latest_timestamp, latest_folder = sorted_folders[0]
        
        latest_folders[model_key] = {
            'folder': latest_folder,
            'timestamp': latest_timestamp,
            'all_folders': folders
        }
    
    print(f"🔍 Found {len(latest_folders)} unique model-data source pairs")
    
    return latest_folders


def check_folder_completion(folder_path):
    """Check if a folder contains a completed validation run (5 iterations with paths)"""
    # Look for specific files that indicate completion
    completion_indicators = [
        'console_output.txt',
        'detailed_results.txt', 
        'summary.txt',
        'run_records.txt'
    ]
    
    # Check for JSON files with path information
    json_files = []
    path_info_found = False
    run_count = 0
    
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.json'):
                json_path = os.path.join(root, file)
                json_files.append(json_path)
                
                # Check if this JSON contains path information
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                    # Look for path-related information
                    if any(key in str(data).lower() for key in ['path', 'route', 'url', 'generated']):
                        path_info_found = True
                    
                    # Check for run count information
                    if 'run_number' in data or 'iteration' in data or 'run_count' in data:
                        run_count = max(run_count, data.get('run_number', data.get('iteration', data.get('run_count', 0))))
                        
                except Exception as e:
                    pass  # Silently skip files that can't be read
    
    # Check for completion indicator files
    completion_files_found = 0
    for indicator in completion_indicators:
        indicator_path = os.path.join(folder_path, indicator)
        if os.path.exists(indicator_path):
            completion_files_found += 1
    
    # Determine if folder is complete
    is_complete = (
        len(json_files) > 0 and  # Has JSON files
        path_info_found and      # Contains path information
        completion_files_found >= 2  # Has at least 2 completion indicator files
    )
    
    return is_complete, json_files


def extract_performance_metrics(data):
    """Extract performance metrics from JSON data"""
    metrics = {}
    
    # Common performance metric keys
    metric_keys = [
        'accuracy', 'precision', 'recall', 'f1_score', 'f1',
        'success_rate', 'match_rate', 'coverage',
        'total_tests', 'successful_tests', 'failed_tests',
        'generation_time', 'processing_time',
        'num_generations', 'num_matches', 'num_routes'
    ]
    
    # Extract direct metrics
    for key in metric_keys:
        if key in data:
            metrics[key] = data[key]
    
    # Extract nested metrics
    if 'performance' in data and isinstance(data['performance'], dict):
        for key, value in data['performance'].items():
            metrics[f"perf_{key}"] = value
    
    if 'results' in data and isinstance(data['results'], dict):
        for key, value in data['results'].items():
            if isinstance(value, (int, float, str)):
                metrics[f"result_{key}"] = value
    
    # Calculate derived metrics if possible
    if 'num_generations' in data and 'num_matches' in data:
        if data['num_generations'] > 0:
            metrics['match_rate'] = data['num_matches'] / data['num_generations']
    
    return metrics


def get_latest_completed_results(results):
    """Get only the latest completed result for each unique type+model+website combination"""
    # Group results by type+model+website combination
    type_website_results = defaultdict(list)
    
    for result in results:
        # Extract type and website from folder name
        folder_name = result['folder']
        model_name = result['model_name']
        
        # Classify folder type
        folder_type = classify_folder_type(folder_name)
        
        # Try to extract website from folder name
        website = "unknown"
        
        # Pattern 1: test_{type}_{model_variant}_{timestamp1}_{timestamp2}_{website}
        if folder_name.startswith('test_'):
            parts = folder_name.split('_')
            if len(parts) >= 6:  # test + type + variant + timestamp1 + timestamp2 + website
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[timestamps[1][0]])
                    
                    # Website is everything after the second timestamp
                    second_timestamp_idx = timestamps[1][0]
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
        
        # Pattern 2: {type}_{timestamp1}_{timestamp2}_{website}
        # Example: tinyllama_20250709_015030_20250713_230257_bz51_SpringBoot-Dubbo-Docker-Jenkins
        else:
            parts = folder_name.split('_')
            if len(parts) >= 4:
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[timestamps[1][0]])
                    
                    # Website is everything after the second timestamp
                    second_timestamp_idx = timestamps[1][0]
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
        
        # Create unique key for type+model+website combination
        type_website_key = f"{folder_type}_{model_name}_{website}"
        type_website_results[type_website_key].append((result, website))  # Store website with result
    
    # Get the latest result for each type+website combination
    latest_results = []
    for type_website_key, result_website_list in type_website_results.items():
        if not result_website_list:
            continue
            
        # Sort by timestamp (assuming YYYYMMDD_HHMMSS format)
        sorted_results = sorted(result_website_list, key=lambda x: x[0]['timestamp'], reverse=True)
        latest_result, website = sorted_results[0]  # Unpack result and website
        
        # Add type and website information to the result
        folder_type = classify_folder_type(latest_result['folder'])
        latest_result['folder_type'] = folder_type
        latest_result['website'] = website
        latest_result['type_website_key'] = type_website_key
        
        latest_results.append(latest_result)
    
    print(f"🔍 Found {len(latest_results)} unique type+model+website combinations with latest results")
    
    return latest_results


def display_results_table(results, total_folders_checked):
    """Display results in a table format with type classification"""
    print("\n📊 MODEL PERFORMANCE RESULTS (LATEST COMPLETED ONLY)")
    print("=" * 80)
    
    if not results:
        print("❌ No completed validation runs found!")
        print("   All folders appear to be incomplete or still running.")
        return
    
    # Get only the latest completed result for each type+website combination
    latest_results = get_latest_completed_results(results)
    
    # Group results by type
    type_groups = defaultdict(list)
    for result in latest_results:
        folder_type = result.get('folder_type', 'unknown')
        type_groups[folder_type].append(result)
    
    # Display results by type
    for folder_type in sorted(type_groups.keys()):
        type_results = type_groups[folder_type]
        
        print(f"\n🔍 {folder_type.upper()} FOLDERS:")
        print("-" * 60)
        
        # Prepare table data for this type
        table_data = []
        for result in type_results:
            folder_type = result.get('folder_type', 'unknown')
            website = result.get('website', 'unknown')
            timestamp = result['timestamp']
            folder = result['folder']
            
            # Get the most important metrics
            performance = result['performance']
            if performance:
                # Show key metrics
                key_metrics = []
                for key in ['accuracy', 'match_rate', 'success_rate', 'f1_score', 'num_generations', 'num_matches']:
                    if key in performance:
                        value = performance[key]
                        if isinstance(value, float):
                            value = f"{value:.3f}"
                        key_metrics.append(f"{key}: {value}")
                
                metrics_str = " | ".join(key_metrics)
            else:
                metrics_str = "No metrics found"
            
            table_data.append([
                folder_type,
                result['model_name'],
                website,
                timestamp,
                folder,
                metrics_str
            ])
        
        # Display table for this type
        headers = ['Type', 'Model', 'Website', 'Latest Timestamp', 'Folder', 'Key Metrics']
        
        if TABULATE_AVAILABLE:
            print(tabulate(table_data, headers=headers, tablefmt='grid'))
        else:
            # Simple table format
            print(" | ".join(headers))
            print("-" * 120)
            for row in table_data:
                print(" | ".join(str(cell) for cell in row))
    
    print(f"\n📈 Summary:")
    print(f"   ✅ Completed runs found: {len(results)}")
    print(f"   🤖 Unique type+model+website combinations: {len(latest_results)}")
    print(f"   ⏳ Incomplete/skipped: {total_folders_checked - len(results)}")
    print(f"   📁 Total folders checked: {total_folders_checked}")
    
    if latest_results:
        # Show unique types and websites
        unique_types = set(result.get('folder_type', 'unknown') for result in latest_results)
        unique_models = set(result.get('model_name', 'unknown') for result in latest_results)
        unique_websites = set(result.get('website', 'unknown') for result in latest_results)
        print(f"   📋 Types shown: {', '.join(sorted(unique_types))}")
        print(f"   🤖 Models shown: {', '.join(sorted(unique_models))}")
        print(f"   🌐 Websites shown: {', '.join(sorted(unique_websites))}")
        
        # Show type+model+website combinations
        print(f"   🔗 Type+Model+Website combinations:")
        for result in sorted(latest_results, key=lambda x: (x.get('folder_type', 'unknown'), x.get('model_name', 'unknown'), x.get('website', 'unknown'))):
            print(f"      • {result.get('folder_type', 'unknown')} + {result.get('model_name', 'unknown')} + {result.get('website', 'unknown')} (latest: {result['timestamp']})")


def display_valid_folders_only(results, total_folders_checked):
    """Display only valid folders with clear checkmarks for data attributes"""
    print("\n✅ VALID COMPLETED FOLDERS ONLY")
    print("=" * 80)
    
    if not results:
        print("❌ No valid completed folders found!")
        print("   All folders are incomplete or still running.")
        return
    
    # Get only the latest completed result for each type+model+website combination
    latest_results = get_latest_completed_results(results)
    
    # Define the data attributes we want to check
    data_attributes = [
        'accuracy', 'precision', 'recall', 'f1_score', 
        'success_rate', 'match_rate', 'coverage',
        'num_generations', 'num_matches', 'num_routes',
        'generation_time', 'processing_time'
    ]
    
    # Prepare table data with checkmarks
    table_data = []
    for result in latest_results:
        model_name = result['model_name']
        website = result.get('website', 'unknown')
        timestamp = result['timestamp']
        folder = result['folder']
        performance = result['performance']
        
        # Create checkmark row for each attribute
        attribute_checks = []
        for attr in data_attributes:
            if attr in performance:
                attribute_checks.append("✓")
            else:
                attribute_checks.append("✗")
        
        # Get key metric values for display
        key_metrics = []
        for attr in ['accuracy', 'match_rate', 'success_rate', 'num_generations', 'num_matches']:
            if attr in performance:
                value = performance[attr]
                if isinstance(value, float):
                    value = f"{value:.3f}"
                key_metrics.append(f"{attr}: {value}")
        
        metrics_str = " | ".join(key_metrics) if key_metrics else "No key metrics"
        
        table_data.append([
            model_name,
            website,
            timestamp,
            folder,
            metrics_str
        ] + attribute_checks)
    
    # Create headers
    headers = ['Model', 'Website', 'Timestamp', 'Folder', 'Key Metrics'] + data_attributes
    
    # Display table
    if TABULATE_AVAILABLE:
        print(tabulate(table_data, headers=headers, tablefmt='grid'))
    else:
        # Simple table format
        print(" | ".join(headers))
        print("-" * 140)
        for row in table_data:
            print(" | ".join(str(cell) for cell in row))
    
    # Summary with checkmarks
    print(f"\n📊 VALIDATION SUMMARY:")
    print(f"   ✅ Valid completed folders: {len(latest_results)}")
    print(f"   📁 Total folders checked: {total_folders_checked}")
    print(f"   🤖 Unique type+model+website combinations: {len(latest_results)}")
    
    # Show which attributes are most commonly found
    if latest_results:
        print(f"\n📈 Data Attribute Coverage:")
        for attr in data_attributes:
            found_count = sum(1 for result in latest_results if attr in result['performance'])
            percentage = (found_count / len(latest_results)) * 100
            checkmark = "✓" if found_count > 0 else "✗"
            print(f"   {checkmark} {attr}: {found_count}/{len(latest_results)} ({percentage:.1f}%)")
    
    # Show unique type+model+website combinations
    if latest_results:
        print(f"\n🔗 Type+Model+Website Combinations with Latest Results:")
        for result in sorted(latest_results, key=lambda x: (x.get('folder_type', 'unknown'), x['model_name'], x.get('website', 'unknown'))):
            print(f"   ✓ {result.get('folder_type', 'unknown')} + {result['model_name']} + {result.get('website', 'unknown')} (latest: {result['timestamp']})")


def show_folder_filtering_details(results, total_folders_checked):
    """Show detailed information about folder filtering and duplicate detection with type classification"""
    print("\n🔍 FOLDER FILTERING DETAILS")
    print("=" * 60)
    
    if not results:
        print("❌ No results to analyze!")
        return
    
    # Group all results by type+model+website combination
    type_website_groups = defaultdict(list)
    
    for result in results:
        folder_name = result['folder']
        model_name = result['model_name']
        
        # Classify folder type
        folder_type = classify_folder_type(folder_name)
        
        # Extract website using the same logic as get_latest_completed_results
        website = "unknown"
        if folder_name.startswith('test_'):
            parts = folder_name.split('_')
            if len(parts) >= 6:  # test + type + variant + timestamp1 + timestamp2 + website
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[timestamps[1][0]])
                    
                    # Website is everything after the second timestamp
                    second_timestamp_idx = timestamps[1][0]
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
        else:
            # Pattern: {type}_{timestamp1}_{timestamp2}_{website}
            parts = folder_name.split('_')
            if len(parts) >= 4:
                # Find timestamps in the parts
                timestamps = find_timestamps_in_parts(parts)
                
                if len(timestamps) >= 2:
                    # Check if this is a split timestamp
                    is_split = not re.match(r'^\d{8}_\d{6}$', parts[timestamps[1][0]])
                    
                    # Website is everything after the second timestamp
                    second_timestamp_idx = timestamps[1][0]
                    website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
        
        type_website_key = f"{folder_type}_{model_name}_{website}"
        type_website_groups[type_website_key].append((result, website))  # Store website with result
    
    # Analyze each group
    total_duplicates = 0
    total_unique_combinations = 0
    
    print("📊 Analysis by Type+Website Combination:")
    print("-" * 60)
    
    for type_website_key, result_website_list in sorted(type_website_groups.items()):
        # Split the key: type_model_website
        parts = type_website_key.split('_', 2)  # Split into max 3 parts
        if len(parts) >= 3:
            folder_type, model_name, website = parts[0], parts[1], parts[2]
        else:
            folder_type, model_name, website = parts[0], "unknown", "_".join(parts[1:]) if len(parts) > 1 else "unknown"
        
        if len(result_website_list) == 1:
            print(f"✅ {folder_type} + {model_name} + {website}: 1 folder (no duplicates)")
            total_unique_combinations += 1
        else:
            # Sort by timestamp to show which one was selected
            sorted_results = sorted(result_website_list, key=lambda x: x[0]['timestamp'], reverse=True)
            latest, latest_website = sorted_results[0]
            older_folders = sorted_results[1:]
            
            print(f"🔄 {folder_type} + {model_name} + {website}: {len(result_website_list)} folders")
            print(f"   📌 Selected: {latest['folder']} (timestamp: {latest['timestamp']})")
            print(f"   🗑️  Filtered out {len(older_folders)} older folders:")
            
            for older, older_website in older_folders:
                print(f"      • {older['folder']} (timestamp: {older['timestamp']})")
            
            total_duplicates += len(older_folders)
            total_unique_combinations += 1
    
    print(f"\n📈 Summary:")
    print(f"   📁 Total folders processed: {len(results)}")
    print(f"   🔗 Unique type+model+website combinations: {total_unique_combinations}")
    print(f"   🗑️  Duplicate folders filtered out: {total_duplicates}")
    print(f"   ✅ Final results shown: {total_unique_combinations}")
    
    if total_duplicates > 0:
        print(f"   📊 Duplicate reduction: {total_duplicates} → 0 (100% reduction)")


def check_folder_completion_parallel(folder_path):
    """Thread-safe version of check_folder_completion for parallel processing"""
    try:
        return check_folder_completion(folder_path)
    except Exception as e:
        print(f"⚠️  Error checking folder {folder_path}: {e}")
        return False, []


def process_folder_parallel(args):
    """Process a single folder in parallel - combines folder checking and JSON loading"""
    output_dir, model_key, folder_info = args
    folder_path = os.path.join(output_dir, folder_info['folder'])
    
    if not os.path.exists(folder_path):
        return None, folder_path, "skipped"
    
    # Check if folder contains completed validation run
    is_complete, json_files = check_folder_completion(folder_path)
    
    if not is_complete:
        return None, folder_path, "incomplete"
    
    # Load each JSON file
    folder_results = []
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Extract model name from folder or data
            # model_key is in format: type_model_website, so extract the model part
            model_name = model_key
            if '_' in model_key:
                # Split by underscore and extract the model part (second part)
                key_parts = model_key.split('_', 2)  # Split into max 3 parts
                if len(key_parts) >= 3:
                    model_name = key_parts[1]  # The model part is the second part
            
            if 'model_name' in data:
                model_name = data['model_name']
            
            # Extract performance metrics
            performance_data = extract_performance_metrics(data)
            
            result = {
                'model_name': model_name,
                'folder': folder_info['folder'],
                'timestamp': folder_info['timestamp'],
                'json_file': os.path.basename(json_file),
                'performance': performance_data
            }
            
            folder_results.append(result)
            
        except Exception as e:
            pass  # Silently skip files that can't be loaded
    
    return folder_results, folder_path, "completed"


def process_folders_in_chunks(output_dir, latest_folders, chunk_size=CHUNK_SIZE):
    """Process folders in chunks to manage memory usage for large datasets"""
    print(f"📦 Processing {len(latest_folders)} folders in chunks of {chunk_size}")
    
    all_results = []
    skipped_folders = []
    completed_folders = []
    
    # Convert to list for chunking
    folder_items = list(latest_folders.items())
    total_chunks = (len(folder_items) + chunk_size - 1) // chunk_size
    
    for chunk_idx in range(total_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, len(folder_items))
        chunk_items = folder_items[start_idx:end_idx]
        
        print(f"📦 Processing chunk {chunk_idx + 1}/{total_chunks} ({len(chunk_items)} folders)")
        
        # Process this chunk
        chunk_results = process_folder_chunk(output_dir, chunk_items)
        
        # Collect results
        all_results.extend(chunk_results['results'])
        skipped_folders.extend(chunk_results['skipped'])
        completed_folders.extend(chunk_results['completed'])
    
    return all_results, skipped_folders, completed_folders


def process_folder_chunk(output_dir, chunk_items):
    """Process a chunk of folders in parallel"""
    chunk_results = {
        'results': [],
        'skipped': [],
        'completed': []
    }
    
    # Prepare arguments for this chunk
    process_args = []
    for model_key, folder_info in chunk_items:
        process_args.append((output_dir, model_key, folder_info))
    
    # Process chunk in parallel
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_args = {executor.submit(process_folder_parallel, args): args for args in process_args}
        
        for future in as_completed(future_to_args):
            try:
                folder_results, folder_path, status = future.result()
                
                if status == "completed":
                    chunk_results['completed'].append(folder_path)
                    if folder_results:
                        chunk_results['results'].extend(folder_results)
                elif status == "incomplete":
                    chunk_results['skipped'].append(folder_path)
                elif status == "skipped":
                    chunk_results['skipped'].append(folder_path)
                    
            except Exception as e:
                print(f"⚠️  Error processing folder in chunk: {e}")
                chunk_results['skipped'].append(folder_path)
    
    return chunk_results


def extract_performance_metrics_parallel(data):
    """Process performance metrics extraction in parallel"""
    try:
        return extract_performance_metrics(data)
    except Exception as e:
        print(f"⚠️  Error extracting metrics: {e}")
        return {}


def process_json_file_parallel(args):
    """Process a single JSON file in parallel"""
    json_file, model_key, folder_info = args
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Extract model name from folder or data
        model_name = model_key
        if 'model_name' in data:
            model_name = data['model_name']
        
        # Extract performance metrics
        performance_data = extract_performance_metrics(data)
        
        result = {
            'model_name': model_name,
            'folder': folder_info['folder'],
            'timestamp': folder_info['timestamp'],
            'json_file': os.path.basename(json_file),
            'performance': performance_data
        }
        
        return result
    except Exception as e:
        return None


def load_json_results_parallel(output_dir, latest_folders):
    """Load JSON results from the latest folders using parallel processing"""
    print("🔍 LOADING VALIDATION RESULTS (PARALLEL)...")
    print(f"🚀 Using {MAX_WORKERS} workers for parallel processing")
    
    start_time = time.time()
    
    all_results = []
    skipped_folders = []
    completed_folders = []
    
    # Prepare arguments for parallel processing
    process_args = []
    for model_key, folder_info in latest_folders.items():
        process_args.append((output_dir, model_key, folder_info))
    
    # Process folders in parallel using ProcessPoolExecutor for CPU-intensive tasks
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_args = {executor.submit(process_folder_parallel, args): args for args in process_args}
        
        # Collect results as they complete
        for future in as_completed(future_to_args):
            try:
                folder_results, folder_path, status = future.result()
                
                if status == "completed":
                    completed_folders.append(folder_path)
                    if folder_results:
                        all_results.extend(folder_results)
                elif status == "incomplete":
                    skipped_folders.append(folder_path)
                elif status == "skipped":
                    skipped_folders.append(folder_path)
                    
            except Exception as e:
                print(f"⚠️  Error processing folder: {e}")
                skipped_folders.append(folder_path)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"✅ Found {len(completed_folders)} valid completed folders")
    print(f"⏳ Skipped {len(skipped_folders)} incomplete folders")
    print(f"⏱️  Processing time: {processing_time:.2f} seconds")
    
    return all_results


def check_folders_completion_parallel(folders_to_check):
    """Check folder completion status in parallel using threading (I/O bound)"""
    print(f"🔍 Checking {len(folders_to_check)} folders for completion (parallel)...")
    
    start_time = time.time()
    
    completed_folders = []
    incomplete_folders = []
    
    # Use ThreadPoolExecutor for I/O-bound operations
    with ThreadPoolExecutor(max_workers=MAX_WORKERS * 2) as executor:
        # Submit all folder checking tasks
        future_to_folder = {
            executor.submit(check_folder_completion_parallel, folder_path): folder_path 
            for folder_path in folders_to_check
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_folder):
            folder_path = future_to_folder[future]
            try:
                is_complete, json_files = future.result()
                if is_complete:
                    completed_folders.append((folder_path, json_files))
                else:
                    incomplete_folders.append(folder_path)
            except Exception as e:
                print(f"⚠️  Error checking folder {folder_path}: {e}")
                incomplete_folders.append(folder_path)
    
    end_time = time.time()
    checking_time = end_time - start_time
    
    print(f"✅ Found {len(completed_folders)} completed folders")
    print(f"⏳ Found {len(incomplete_folders)} incomplete folders")
    print(f"⏱️  Checking time: {checking_time:.2f} seconds")
    
    return completed_folders, incomplete_folders


def load_json_results(output_dir, latest_folders):
    """Load JSON results from the latest folders (original sequential version)"""
    print("🔍 LOADING VALIDATION RESULTS...")
    
    all_results = []
    skipped_folders = []
    completed_folders = []
    
    for model_key, folder_info in latest_folders.items():
        folder_path = os.path.join(output_dir, folder_info['folder'])
        
        if not os.path.exists(folder_path):
            skipped_folders.append(folder_path)
            continue
        
        # Check if folder contains completed validation run
        is_complete, json_files = check_folder_completion(folder_path)
        
        if not is_complete:
            skipped_folders.append(folder_path)
            continue
        
        completed_folders.append(folder_path)
        
        # Load each JSON file
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # Extract model name from folder or data
                model_name = model_key
                if 'model_name' in data:
                    model_name = data['model_name']
                
                # Extract performance metrics
                performance_data = extract_performance_metrics(data)
                
                result = {
                    'model_name': model_name,
                    'folder': folder_info['folder'],
                    'timestamp': folder_info['timestamp'],
                    'json_file': os.path.basename(json_file),
                    'performance': performance_data
                }
                
                all_results.append(result)
                
            except Exception as e:
                pass  # Silently skip files that can't be loaded
    
    print(f"✅ Found {len(completed_folders)} valid completed folders")
    print(f"⏳ Skipped {len(skipped_folders)} incomplete folders")
    
    return all_results


def load_json_results_parallel_with_progress(output_dir, latest_folders):
    """Load JSON results with progress tracking and parallel processing"""
    print("🔍 LOADING VALIDATION RESULTS (PARALLEL WITH PROGRESS)...")
    print(f"🚀 Using {MAX_WORKERS} workers for parallel processing")
    
    start_time = time.time()
    total_folders = len(latest_folders)
    
    all_results = []
    skipped_folders = []
    completed_folders = []
    processed_count = 0
    
    # Prepare arguments for parallel processing
    process_args = []
    for model_key, folder_info in latest_folders.items():
        process_args.append((output_dir, model_key, folder_info))
    
    # Process folders in parallel using ProcessPoolExecutor for CPU-intensive tasks
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_args = {executor.submit(process_folder_parallel, args): args for args in process_args}
        
        # Collect results as they complete with progress tracking
        for future in as_completed(future_to_args):
            try:
                folder_results, folder_path, status = future.result()
                processed_count += 1
                
                # Show progress
                progress = (processed_count / total_folders) * 100
                print(f"📊 Progress: {processed_count}/{total_folders} ({progress:.1f}%) - {os.path.basename(folder_path)}: {status}")
                
                if status == "completed":
                    completed_folders.append(folder_path)
                    if folder_results:
                        all_results.extend(folder_results)
                elif status == "incomplete":
                    skipped_folders.append(folder_path)
                elif status == "skipped":
                    skipped_folders.append(folder_path)
                    
            except Exception as e:
                processed_count += 1
                print(f"⚠️  Error processing folder: {e}")
                skipped_folders.append(folder_path)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"\n✅ Found {len(completed_folders)} valid completed folders")
    print(f"⏳ Skipped {len(skipped_folders)} incomplete folders")
    print(f"⏱️  Total processing time: {processing_time:.2f} seconds")
    print(f"🚀 Average time per folder: {processing_time/total_folders:.2f} seconds")
    
    return all_results


def load_json_results_parallel_chunked(output_dir, latest_folders):
    """Load JSON results using chunked parallel processing for large datasets"""
    print("🔍 LOADING VALIDATION RESULTS (CHUNKED PARALLEL)...")
    print(f"🚀 Using {MAX_WORKERS} workers with chunked processing")
    
    start_time = time.time()
    
    # Use chunked processing for large datasets
    if len(latest_folders) > 20:
        all_results, skipped_folders, completed_folders = process_folders_in_chunks(output_dir, latest_folders)
    else:
        # Use regular parallel processing for smaller datasets
        all_results, skipped_folders, completed_folders = process_folders_in_chunks(output_dir, latest_folders, chunk_size=len(latest_folders))
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"✅ Found {len(completed_folders)} valid completed folders")
    print(f"⏳ Skipped {len(skipped_folders)} incomplete folders")
    print(f"⏱️  Processing time: {processing_time:.2f} seconds")
    
    return all_results


def compare_processing_methods(output_dir, latest_folders):
    """Compare sequential vs parallel processing performance"""
    print("🔬 PERFORMANCE COMPARISON: SEQUENTIAL vs PARALLEL")
    print("=" * 60)
    
    # Test sequential processing
    print("🐌 Testing sequential processing...")
    start_time = time.time()
    sequential_results = load_json_results(output_dir, latest_folders)
    sequential_time = time.time() - start_time
    
    # Test parallel processing
    print("\n🚀 Testing parallel processing...")
    start_time = time.time()
    parallel_results = load_json_results_parallel(output_dir, latest_folders)
    parallel_time = time.time() - start_time
    
    # Compare results
    print("\n📊 PERFORMANCE COMPARISON RESULTS:")
    print("=" * 60)
    print(f"🐌 Sequential processing: {sequential_time:.2f} seconds")
    print(f"🚀 Parallel processing: {parallel_time:.2f} seconds")
    
    if parallel_time > 0:
        speedup = sequential_time / parallel_time
        print(f"⚡ Speedup: {speedup:.2f}x faster")
        print(f"📈 Efficiency: {speedup/MAX_WORKERS:.2f} (ideal would be {MAX_WORKERS})")
    
    # Verify results are the same
    sequential_count = len(sequential_results)
    parallel_count = len(parallel_results)
    print(f"🔍 Results verification:")
    print(f"   Sequential results: {sequential_count}")
    print(f"   Parallel results: {parallel_count}")
    print(f"   ✅ Results match: {'Yes' if sequential_count == parallel_count else 'No'}")
    
    return parallel_results


def optimize_worker_count(total_folders):
    """Optimize the number of workers based on the workload"""
    if total_folders <= 4:
        return min(2, mp.cpu_count())
    elif total_folders <= 10:
        return min(4, mp.cpu_count())
    else:
        return min(8, mp.cpu_count())


def debug_website_extraction(folder_name):
    """Debug function to test website extraction logic"""
    print(f"\n🔍 DEBUG: Analyzing folder: {folder_name}")
    
    # Classify folder type
    folder_type = classify_folder_type(folder_name)
    print(f"   📂 Folder type: {folder_type}")
    
    # Pattern 1: test_{type}_{model}_{model_variant}_{timestamp1}_{timestamp2}_{website}
    if folder_name.startswith('test_'):
        parts = folder_name.split('_')
        print(f"   Pattern: test_")
        print(f"   Parts: {parts}")
        
        # For RAW folders, we need at least 5 parts: test_raw_model_timestamp1_timestamp2_website
        # For other types, we need at least 6 parts
        min_parts = 5 if folder_type == 'raw' else 6
        
        if len(parts) >= min_parts:
            # Find timestamps in the parts
            timestamps = find_timestamps_in_parts(parts)
            for i, (idx, ts) in enumerate(timestamps):
                print(f"   Found timestamp {i+1} at index {idx}: {ts}")
            
            if len(timestamps) >= 2:
                # Use the second timestamp for comparison (more recent)
                second_timestamp_idx, second_timestamp = timestamps[1]
                
                # Check if this is a split timestamp
                is_split = not re.match(r'^\d{8}_\d{6}$', parts[second_timestamp_idx])
                
                # Website is everything after the second timestamp
                website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
                
                # Extract model name based on type
                if folder_type == 'raw':
                    # Use the new flexible extraction function for RAW folders
                    model_name = extract_raw_model_name(parts, timestamps)
                    if model_name is None:
                        print(f"   ❌ Could not extract model name for RAW folder")
                        return None, None, None
                elif folder_type == 'seeddialog':
                    # For seeddialog: test_seeddialog_distilgpt2_fixed_...
                    # Model is parts[2] (distilgpt2)
                    model_name = parts[2]
                else:  # self-instruct
                    # For self-instruct: test_distilgpt2_fixed_...
                    # Model is parts[1] (distilgpt2)
                    model_name = parts[1]
                
                print(f"   Type: {folder_type}")
                print(f"   Model: {model_name}")
                print(f"   First timestamp: {timestamps[0][1]}")
                print(f"   Second timestamp: {second_timestamp}")
                print(f"   Is split timestamp: {is_split}")
                print(f"   Website: {website}")
                print(f"   Key: {folder_type}_{model_name}_{website}")
                return folder_type, second_timestamp, website
            else:
                print(f"   ❌ Not enough timestamps found: {len(timestamps)}")
        else:
            print(f"   ❌ Not enough parts: {len(parts)}")
    
    # Pattern 2: {type}_{timestamp1}_{timestamp2}_{website}
    else:
        parts = folder_name.split('_')
        print(f"   Pattern: two-timestamp")
        print(f"   Parts: {parts}")
        
        if len(parts) >= 4:
            # Find timestamps in the parts
            timestamps = find_timestamps_in_parts(parts)
            for i, (idx, ts) in enumerate(timestamps):
                print(f"   Found timestamp {i+1} at index {idx}: {ts}")
            
            if len(timestamps) >= 2:
                # Use the second timestamp for comparison (more recent)
                second_timestamp_idx, second_timestamp = timestamps[1]
                
                # Model is everything before the first timestamp
                first_timestamp_idx = timestamps[0][0]
                model_name = '_'.join(parts[:first_timestamp_idx])
                
                # Check if this is a split timestamp
                is_split = not re.match(r'^\d{8}_\d{6}$', parts[second_timestamp_idx])
                
                # Website is everything after the second timestamp
                website = get_website_after_timestamp(parts, second_timestamp_idx, is_split)
                
                print(f"   Model: {model_name}")
                print(f"   First timestamp: {timestamps[0][1]}")
                print(f"   Second timestamp: {second_timestamp}")
                print(f"   Is split timestamp: {is_split}")
                print(f"   Website: {website}")
                print(f"   Key: {folder_type}_{model_name}_{website}")
                return folder_type, second_timestamp, website
            else:
                print(f"   ❌ Not enough timestamps found: {len(timestamps)}")
        else:
            print(f"   ❌ Not enough parts: {len(parts)}")
    
    return None, None, None


def debug_folder_analysis(directories, limit=10):
    """Debug function to analyze folder structure and extraction"""
    print(f"\n🔍 DEBUG FOLDER ANALYSIS (showing first {limit} folders)")
    print("=" * 80)
    
    for i, dir_name in enumerate(directories[:limit]):
        print(f"\n{i+1}. {dir_name}")
        model_name, timestamp, website = debug_website_extraction(dir_name)
        
        if model_name and timestamp and website:
            print(f"   ✅ Successfully extracted:")
            print(f"      Model: {model_name}")
            print(f"      Timestamp: {timestamp}")
            print(f"      Website: {website}")
        else:
            print(f"   ❌ Failed to extract information")


def log_folder_classification_details(directories, output_dir):
    """Log detailed folder classification information for debugging"""
    log_file = os.path.join(".", "folder_classification_debug.log")
    
    # Group folders by their classification
    classified_folders = {
        'raw': [],
        'seeddialog': [],
        'self-instruct': [],
        'unknown': [],
        'validation_output': []
    }
    
    print(f"🔍 Analyzing {len(directories)} folders for classification...")
    
    for dir_name in directories:
        folder_type = classify_folder_type(dir_name)
        
        # Additional classification for validation_output folders
        if dir_name.startswith('validation_output_'):
            folder_type = 'validation_output'
        
        classified_folders[folder_type].append(dir_name)
    
    # Write detailed log
    with open(log_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("FOLDER CLASSIFICATION DEBUG LOG\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total folders analyzed: {len(directories)}\n\n")
        
        for folder_type, folders in classified_folders.items():
            f.write(f"\n{'='*60}\n")
            f.write(f"TYPE: {folder_type.upper()}\n")
            f.write(f"COUNT: {len(folders)}\n")
            f.write(f"{'='*60}\n")
            
            if folders:
                for folder in sorted(folders):
                    f.write(f"  {folder}\n")
            else:
                f.write("  (No folders found)\n")
    
    # Print summary to console
    print(f"\n📋 Folder Classification Summary:")
    print(f"   📁 Total folders: {len(directories)}")
    for folder_type, folders in classified_folders.items():
        print(f"   🔹 {folder_type}: {len(folders)} folders")
    print(f"   📝 Detailed log saved to: {log_file}")
    
    return classified_folders


def check_generation_runs(folder_path):
    """Check how many generation runs are stored in a folder"""
    try:
        if not os.path.exists(folder_path):
            return 0, "Folder not found"
        
        # Look for generation JSON files created by debug_test.py
        generation_files = []
        
        # Check for JSON files with run_1, run_2, run_3, run_4, run_5 pattern
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith('.json'):
                    # Check if it's a run file (run_1, run_2, etc.)
                    if re.match(r'run_\d+_.*\.json', file):
                        generation_files.append(os.path.join(root, file))
        
        # Also check for numbered directories (run_1, run_2, etc.)
        numbered_dirs = []
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):
                if re.match(r'run_\d+', item) or re.match(r'gen_\d+', item) or re.match(r'\d+', item):
                    numbered_dirs.append(item)
        
        # Count unique run numbers from JSON files
        run_numbers = set()
        for file_path in generation_files:
            filename = os.path.basename(file_path)
            match = re.match(r'run_(\d+)_.*\.json', filename)
            if match:
                run_numbers.add(int(match.group(1)))
        
        total_runs = len(run_numbers) + len(numbered_dirs)
        
        # Check for missing run numbers (1-5)
        expected_runs = set(range(1, 6))
        missing_runs = expected_runs - run_numbers
        found_runs = sorted(run_numbers)
        
        if total_runs == 0:
            return 0, "No generation files found"
        elif total_runs == 5 and len(missing_runs) == 0:
            return 5, f"✅ Found all 5 runs: {found_runs} ({len(run_numbers)} JSON files, {len(numbered_dirs)} dirs)"
        else:
            missing_info = f"Missing: {sorted(missing_runs)}" if missing_runs else "All runs found"
            return total_runs, f"⚠️  Found {total_runs} runs: {found_runs} ({len(run_numbers)} JSON files, {len(numbered_dirs)} dirs) - {missing_info}"
            
    except Exception as e:
        return 0, f"Error: {str(e)}"


def display_generation_runs_check(results, output_dir):
    """Display generation runs check for each folder"""
    print("\n🔍 GENERATION RUNS VERIFICATION")
    print("=" * 60)
    
    if not results:
        print("❌ No results to check!")
        return
    
    # Get only the latest completed result for each type+website combination
    latest_results = get_latest_completed_results(results)
    
    # Group results by type
    type_groups = defaultdict(list)
    for result in latest_results:
        folder_type = result.get('folder_type', 'unknown')
        type_groups[folder_type].append(result)
    
    total_folders = 0
    correct_runs = 0
    incorrect_runs = 0
    
    # Display results by type
    for folder_type in sorted(type_groups.keys()):
        type_results = type_groups[folder_type]
        
        print(f"\n🔍 {folder_type.upper()} FOLDERS:")
        print("-" * 60)
        
        for result in type_results:
            folder_name = result['folder']
            website = result.get('website', 'unknown')
            timestamp = result['timestamp']
            folder_path = os.path.join(output_dir, folder_name)
            
            # Check generation runs
            num_runs, status = check_generation_runs(folder_path)
            
            if num_runs == 5:
                correct_runs += 1
                status_icon = "✅"
            else:
                incorrect_runs += 1
                status_icon = "❌"
            
            print(f"{status_icon} {folder_type} + {website}")
            print(f"   📁 Folder: {folder_name}")
            print(f"   🕐 Timestamp: {timestamp}")
            print(f"   📊 Status: {status}")
            print()
            
            total_folders += 1
    
    print(f"\n📈 GENERATION RUNS SUMMARY:")
    print(f"   📁 Total folders checked: {total_folders}")
    print(f"   ✅ Correct (5 runs): {correct_runs}")
    print(f"   ❌ Incorrect: {incorrect_runs}")
    print(f"   📊 Success rate: {correct_runs/total_folders*100:.1f}%" if total_folders > 0 else "   📊 Success rate: N/A")
    
    if incorrect_runs > 0:
        print(f"\n⚠️  WARNING: {incorrect_runs} folders don't have exactly 5 generation runs!")
        print(f"   This might indicate incomplete runs or missing data.")
    else:
        print(f"\n🎉 SUCCESS: All {total_folders} folders have exactly 5 generation runs!")


def summarize_model_type_completion(results):
    """Summarize completion counts for each model+type combination"""
    if not results:
        print("❌ No results to summarize!")
        return
    
    # Group results by model+type+website combination to avoid duplicates
    model_type_website_counts = defaultdict(lambda: defaultdict(set))
    
    for result in results:
        folder_type = result.get('folder_type', 'unknown')
        model_name = result.get('model_name', 'unknown')
        website = result.get('website', 'unknown')
        
        # Use set to ensure unique websites per model+type
        model_type_website_counts[folder_type][model_name].add(website)
    
    print("\n" + "="*80)
    print("📊 MODEL + TYPE COMPLETION SUMMARY")
    print("="*80)
    
    # Calculate totals
    total_models = 0
    total_websites = 0
    
    # Display summary by type
    for folder_type in sorted(model_type_website_counts.keys()):
        print(f"\n🔹 {folder_type.upper()} TYPE:")
        print("-" * 60)
        
        type_total_websites = 0
        type_total_models = len(model_type_website_counts[folder_type])
        
        # Sort models by completion count (descending)
        sorted_models = sorted(
            [(model, len(websites)) for model, websites in model_type_website_counts[folder_type].items()], 
            key=lambda x: x[1], 
            reverse=True
        )
        
        for model_name, website_count in sorted_models:
            print(f"   🤖 {model_name:<30} | {website_count:>3} websites completed")
            type_total_websites += website_count
            total_websites += website_count
        
        total_models += type_total_models
        print(f"   📈 {folder_type.upper()} Total: {type_total_models} models, {type_total_websites} websites")
    
    print("\n" + "="*80)
    print("🎯 OVERALL SUMMARY:")
    print(f"   📊 Total Models: {total_models}")
    print(f"   🌐 Total Websites Completed: {total_websites}")
    print(f"   📁 Total Type+Model+Website Combinations: {len(results)}")
    print("="*80)
    
    return model_type_website_counts, model_type_website_counts


def main():
    """Main function"""
    global MAX_WORKERS
    
    # Parse command line arguments
    args = parse_command_line_args()
    
    # Set output directory
    output_dir = args.output_dir
    
    print("🚀 MODEL PERFORMANCE ANALYSIS")
    print("=" * 50)
    print(f"📁 Output directory: {output_dir}")
    print(f"⚙️  Processing mode: {'Sequential' if args.sequential else 'Parallel'}")
    print(f"👥 Workers: {MAX_WORKERS}")
    print(f"🔍 Debug mode: {'Enabled' if args.debug else 'Disabled'}")
    print(f"📊 Generation runs check: {'Enabled' if args.check_generation_runs else 'Disabled'}")
    
    # Step 1: Get all directories
    try:
        directories = [d for d in os.listdir(output_dir) 
                      if os.path.isdir(os.path.join(output_dir, d)) and d.startswith('test_')]
    except FileNotFoundError:
        print(f"❌ Error: Directory '{output_dir}' not found!")
        return
    except PermissionError:
        print(f"❌ Error: No permission to access directory '{output_dir}'!")
        return
    
    if not directories:
        print(f"❌ No test directories found in '{output_dir}'!")
        return
    
    # Limit folders if specified
    if args.limit_folders:
        directories = directories[:args.limit_folders]
        print(f"🔧 Limited to {len(directories)} folders (from {len(directories)})")
    
    print(f"📦 Found {len(directories)} test directories")
    
    # Step 2: Log folder classification details for debugging
    print(f"\n🔍 Logging folder classification details...")
    classified_folders = log_folder_classification_details(directories, output_dir)
    
    # Step 3: Analyze folder patterns
    if args.debug:
        debug_folder_analysis(directories, limit=10)
    
    # Step 4: Extract model information
    model_folders = extract_model_info_from_folders(directories)
    
    # Step 5: Find latest folders
    latest_folders = find_latest_folders(model_folders)
    
    if not latest_folders:
        print("❌ No valid folders found!")
        return
    
    print(f"🔍 Found {len(latest_folders)} unique type+website combinations")
    
    # Step 6: Compare processing methods if requested
    if args.compare:
        compare_processing_methods(output_dir, latest_folders)
        return
    
    # Step 7: Auto-optimize if requested
    if args.auto_optimize:
        MAX_WORKERS = optimize_worker_count(len(latest_folders))
        print(f"🔧 Auto-optimized to {MAX_WORKERS} workers")
    
    # Step 8: Process folders and load results
    if USE_PARALLEL_PROCESSING:
        print(f"🚀 Using parallel processing with {MAX_WORKERS} workers...")
        results = load_json_results_parallel_with_progress(output_dir, latest_folders)
    else:
        print("🐌 Using sequential processing...")
        results = load_json_results(output_dir, latest_folders)
    
    if not results:
        print("❌ No completed validation runs found!")
        return
    
    # Step 9: Display results
    display_results_table(results, len(latest_folders))
    
    # Step 10: Show filtering details if requested
    if args.show_filtering_details:
        show_folder_filtering_details(results, len(latest_folders))
    
    # Step 11: Display generation runs check if requested
    if args.check_generation_runs:
        display_generation_runs_check(results, output_dir)
    
    # Step 12: Summarize completion counts by model+type
    summarize_model_type_completion(results)

    print("\n✅ Analysis complete!")


if __name__ == "__main__":
    main() 