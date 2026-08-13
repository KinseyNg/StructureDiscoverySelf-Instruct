#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON Data Collector and Summarizer

This program collects all input folders, finds JSON files, extracts data,
and generates summaries with timestamps and source absolute paths.
"""

import os
import sys
import json
import csv
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

def json_serializable(obj):
    """
    Convert objects to JSON serializable format.
    Handles datetime objects and other non-serializable types.
    """
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif hasattr(obj, 'isoformat'):
        return obj.isoformat()
    elif hasattr(obj, '__dict__'):
        return obj.__dict__
    else:
        return str(obj)

def get_user_input(prompt: str, default: str = None, required: bool = True) -> str:
    """Get user input with optional default value"""
    if default:
        prompt = f"{prompt} (default: {default}): "
    else:
        prompt = f"{prompt}: "
    
    while True:
        user_input = input(prompt).strip()
        if user_input:
            return user_input
        elif default and not required:
            return default
        elif not required:
            return ""
        else:
            print("This field is required. Please enter a value.")

def get_multiple_directories() -> list:
    """Get multiple directories from user input"""
    directories = []
    current_dir = os.getcwd()
    
    # Default directories to suggest
    default_dirs = [
        "raw_validation_output20250730",
        "generatingroute20250812", 
        "no_use_validation_output"
    ]
    
    print("\nEnter directories containing JSON files to analyze.")
    print("You can enter multiple directories to combine results.")
    print("Enter 'done' when finished, or 'cancel' to exit.")
    print("\nSuggested default directories:")
    for i, dir_path in enumerate(default_dirs, 1):
        if Path(dir_path).exists():
            print(f"  {i}. {dir_path} ✓ (exists)")
        else:
            print(f"  {i}. {dir_path} ⚠️ (not found)")
    
    print("\nSpecial options:")
    print("  1, 2, 3 - Add specific suggested directories by number")
    print("  done - Finish adding directories")
    print("  cancel - Exit without processing")
    
    while True:
        if directories:
            print(f"\nCurrent directories ({len(directories)}):")
            for i, dir_path in enumerate(directories, 1):
                print(f"  {i}. {dir_path}")
        
        if not directories:
            dir_input = get_user_input(
                "Enter the first directory containing JSON files (or 1, 2, 3 for suggested directories)",
                default=current_dir
            )
        else:
            dir_input = input("\nEnter another directory (or 1, 2, 3/'done'/'cancel'): ").strip()
        
        if dir_input.lower() == 'cancel':
            return []
        elif dir_input.lower() == 'done':
            if directories:
                return directories
            else:
                print("You must enter at least one directory.")
                continue
        elif dir_input in ['1', '2', '3']:
            # Add specific suggested directory by number
            try:
                index = int(dir_input) - 1
                if 0 <= index < len(default_dirs):
                    dir_path = default_dirs[index]
                    if Path(dir_path).exists():
                        if str(dir_path) not in directories:
                            directories.append(str(dir_path))
                            print(f"✓ Added: {dir_path}")
                        else:
                            print(f"⚠️  Already added: {dir_path}")
                    else:
                        print(f"⚠️  Directory not found: {dir_path}")
                else:
                    print(f"Invalid option: {dir_input}. Please choose 1, 2, or 3.")
            except ValueError:
                print(f"Invalid option: {dir_input}. Please choose 1, 2, or 3.")
            continue
        elif not dir_input:
            continue
        
        # Validate directory
        dir_path = Path(dir_input)
        if not dir_path.exists():
            print(f"Error: Directory '{dir_input}' does not exist.")
            continue
        elif not dir_path.is_dir():
            print(f"Error: '{dir_input}' is not a directory.")
            continue
        
        # Check if directory contains JSON files
        json_files = list(dir_path.rglob("*.json"))
        if not json_files:
            print(f"Warning: No JSON files found in '{dir_input}'")
            if not get_yes_no_input("Continue anyway?"):
                continue
        
        directories.append(str(dir_path))
        print(f"Added directory: {dir_path}")
    
    return directories

def get_yes_no_input(prompt: str, default: str = "y") -> bool:
    """Get yes/no input from user"""
    while True:
        response = input(f"{prompt} (y/n, default: {default}): ").strip().lower()
        if not response:
            response = default
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            return False
        else:
            print("Please enter 'y' or 'n'.")

def find_json_files(base_directories: list) -> list:
    """
    Find JSON files in accuracy_calc subfolders with names starting with "method".
    
    Args:
        base_directories (list): List of base directory paths
        
    Returns:
        list: List of JSON file information
    """
    all_json_files = []
    
    for base_dir in base_directories:
        base_path = Path(base_dir)
        print(f"Searching for method JSON files in accuracy_calc folders: {base_path}")
        
        # Find all JSON files recursively
        all_json_files_found = list(base_path.rglob("*.json"))
        print(f"  Found {len(all_json_files_found)} total JSON files")
        
        # Filter for files in accuracy_calc folders and starting with "method"
        method_files = []
        for json_file in all_json_files_found:
            try:
                # Check if file is in an accuracy_calc subfolder
                rel_path = json_file.relative_to(base_path)
                path_parts = str(rel_path).split(os.sep)
                
                if "accuracy_calc" not in path_parts:
                    continue
                    
                # Check if filename starts with "method"
                if not json_file.name.startswith("method"):
                    continue
                
                file_info = {
                    'absolute_path': str(json_file.absolute()),
                    'relative_path': str(rel_path),
                    'base_directory': str(base_path.absolute()),
                    'filename': json_file.name,
                    'size': json_file.stat().st_size,
                    'modified_time': datetime.fromtimestamp(json_file.stat().st_mtime)
                }
                
                method_files.append(file_info)
                
            except Exception as e:
                print(f"  Error processing {json_file}: {e}")
        
        print(f"  Found {len(method_files)} method JSON files in accuracy_calc folders")
        all_json_files.extend(method_files)
    
    print(f"\nTotal method JSON files found in accuracy_calc folders: {len(all_json_files)}")
    return all_json_files

def process_single_json_file(file_info: dict) -> dict:
    """
    Process a single JSON file and extract its data.
    This function is designed to run in parallel - one process per JSON file.
    
    Args:
        file_info (dict): File information dictionary
        
    Returns:
        dict: Extracted data with model, website, and method metrics
    """
    try:
        json_path = Path(file_info['absolute_path'])
        
        # Check file permissions and existence
        if not json_path.exists():
            return {'error': f'File does not exist: {json_path}', 'file': str(json_path)}
        
        if not json_path.is_file():
            return {'error': f'Not a file: {json_path}', 'file': str(json_path)}
        
        # Check file size
        file_size = json_path.stat().st_size
        if file_size == 0:
            return {'error': f'Empty file: {json_path}', 'file': str(json_path)}
        
        if file_size > 100 * 1024 * 1024:  # 100MB limit
            return {'error': f'File too large ({file_size} bytes): {json_path}', 'file': str(json_path)}
        
        # Try to read the file
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except PermissionError as e:
            return {'error': f'Permission denied: {json_path} - {e}', 'file': str(json_path)}
        except UnicodeDecodeError as e:
            return {'error': f'Unicode decode error: {json_path} - {e}', 'file': str(json_path)}
        except json.JSONDecodeError as e:
            return {'error': f'Invalid JSON: {json_path} - {e}', 'file': str(json_path)}
        except Exception as e:
            return {'error': f'File read error: {json_path} - {e}', 'file': str(json_path)}
        
        # Extract model name from JSON metadata (priority order)
        model = "unknown"
        if isinstance(data, dict):
            # Look for model name in metadata fields
            metadata = data.get('metadata', {})
            if isinstance(metadata, dict):
                model = metadata.get('model', metadata.get('model_name', 'unknown'))
            
            # If not in metadata, look in root level
            if model == "unknown":
                model = data.get('model', data.get('model_name', data.get('model_type', 'unknown')))
        
        # Extract website name from JSON metadata
        website = "unknown"
        if isinstance(data, dict):
            metadata = data.get('metadata', {})
            if isinstance(metadata, dict):
                website = metadata.get('website', metadata.get('site', 'unknown'))
            
            if website == "unknown":
                website = data.get('website', data.get('site', data.get('domain', 'unknown')))
        
        # Extract method 1-10 metrics
        method_metrics = {}
        if isinstance(data, dict):
            # Look for method accuracy fields
            for method_num in range(1, 11):
                method_key = f'method{method_num}_accuracy'
                if method_key in data:
                    method_metrics[method_key] = data[method_key]
                
                # Also check for method summary fields
                method_summary_key = f'method{method_num}_summary'
                if method_summary_key in data and isinstance(data[method_summary_key], dict):
                    summary = data[method_summary_key]
                    if 'method{method_num}_accuracy_percentage' in summary:
                        method_metrics[f'method{method_num}_accuracy'] = summary[f'method{method_num}_accuracy_percentage']
            
            # Look for overall method accuracy fields
            for method_num in range(1, 11):
                overall_key = f'overall_method{method_num}_accuracy'
                if overall_key in data:
                    method_metrics[overall_key] = data[overall_key]
        
        # Create sanitized file_info (convert datetime to string)
        sanitized_file_info = {
            'absolute_path': str(file_info['absolute_path']),
            'relative_path': str(file_info['relative_path']),
            'base_directory': str(file_info['base_directory']),
            'filename': str(file_info['filename']),
            'size': int(file_info['size']),
            'modified_time': file_info['modified_time'].isoformat() if hasattr(file_info['modified_time'], 'isoformat') else str(file_info['modified_time'])
        }
        
        # Create result data
        result = {
            'model': model,
            'website': website,
            'file_info': sanitized_file_info,
            'method_metrics': method_metrics,
            'extraction_timestamp': datetime.now().isoformat(),
            'file_size': file_size
        }
        
        return result
        
    except Exception as e:
        return {'error': f'Unexpected error: {e}', 'file': str(file_info.get('absolute_path', 'unknown')), 'traceback': str(e)}

def extract_json_data(json_files: list) -> dict:
    """
    Extract data from JSON files using true multiprocessing - one process per JSON file.
    
    Args:
        json_files (list): List of JSON file information
        
    Returns:
        dict: Organized data by model -> website -> files
    """
    print("\nExtracting data from JSON files using true multiprocessing...")
    print(f"  Total files to process: {len(json_files):,}")
    
    # Use fewer processes to avoid overwhelming the system
    num_workers = min(32, mp.cpu_count(), len(json_files))
    print(f"  Using {num_workers} parallel workers (reduced from 128 to avoid system overload)")
    print(f"  CPU cores available: {mp.cpu_count()}")
    
    start_time = time.time()
    
    # Process files in smaller batches for better progress tracking
    batch_size = 1000
    total_batches = (len(json_files) + batch_size - 1) // batch_size
    
    print(f"  Processing in {total_batches} batches of {batch_size} files each...")
    
    organized_data = defaultdict(lambda: defaultdict(list))
    processed_count = 0
    error_count = 0
    
    with mp.Pool(processes=num_workers) as pool:
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(json_files))
            batch_files = json_files[start_idx:end_idx]
            
            print(f"  Processing batch {batch_num + 1}/{total_batches} (files {start_idx:,}-{end_idx:,})...")
            
            # Process batch in parallel
            batch_results = pool.map(process_single_json_file, batch_files)
            
            # Process results
            for result in batch_results:
                if result is None:
                    error_count += 1
                    continue
                
                if 'error' in result:
                    error_count += 1
                    print(f"    ❌ Error: {result['error']}")
                    continue
                
                # Valid result
                model = result['model']
                website = result['website']
                organized_data[model][website].append(result)
                processed_count += 1
            
            print(f"    ✓ Batch {batch_num + 1} complete: {len(batch_files)} files, {processed_count:,} total processed, {error_count} errors")
    
    elapsed = time.time() - start_time
    print(f"  ✓ Completed processing {processed_count:,} files in {elapsed:.1f} seconds")
    print(f"  Organized data by {len(organized_data)} models")
    print(f"  Errors encountered: {error_count}")
    
    return dict(organized_data)

def extract_json_data_debug(json_files: list) -> dict:
    """
    Debug version that only processes the first batch of files for testing.
    
    Args:
        json_files (list): List of JSON file information (limited to 1000)
        
    Returns:
        dict: Organized data by model -> website -> files
    """
    print("\n🔍 DEBUG MODE: Processing only first batch for testing...")
    print(f"  Total files to process: {len(json_files):,}")
    
    # Use fewer processes for debug mode
    num_workers = min(16, mp.cpu_count(), len(json_files))
    print(f"  Using {num_workers} parallel workers (debug mode)")
    print(f"  CPU cores available: {mp.cpu_count()}")
    
    start_time = time.time()
    
    # Process all files in parallel (should be fast with only 1000 files)
    print(f"  Starting parallel processing with {num_workers} processes...")
    
    with mp.Pool(processes=num_workers) as pool:
        print(f"  Processing {len(json_files):,} files in parallel...")
        
        # Process all files at once
        results = pool.map(process_single_json_file, json_files)
        
        print(f"  All files processed, organizing results...")
    
    # Organize results by model and website
    organized_data = defaultdict(lambda: defaultdict(list))
    
    # Process results
    processed_count = 0
    error_count = 0
    
    for result in results:
        if result is None:
            error_count += 1
            continue
        
        if 'error' in result:
            error_count += 1
            print(f"    ❌ Error: {result['error']}")
            continue
        
        # Valid result
        model = result['model']
        website = result['website']
        organized_data[model][website].append(result)
        processed_count += 1
    
    elapsed = time.time() - start_time
    print(f"  ✓ DEBUG MODE complete: {processed_count:,} files in {elapsed:.1f} seconds")
    print(f"  Organized data by {len(organized_data)} models")
    print(f"  Errors encountered: {error_count}")
    
    # Show sample of what was found
    print(f"\n🔍 DEBUG SUMMARY:")
    for model, websites in organized_data.items():
        print(f"  Model: {model}")
        for website, files in websites.items():
            print(f"    Website: {website} ({len(files)} files)")
            if len(files) > 0:
                sample_file = files[0]
                if 'method_metrics' in sample_file:
                    methods = list(sample_file['method_metrics'].keys())
                    print(f"      Sample methods: {methods[:5]}...")
    
    return dict(organized_data)

def generate_summary_reports(organized_data: dict, output_dir: Path):
    """
    Generate comprehensive summary reports organized by model and website structure.
    
    Args:
        organized_data (dict): Organized JSON data by model -> website -> files
        output_dir (Path): Output directory for reports
    """
    timestamp = datetime.now().isoformat()
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating summary reports in: {output_dir}")
    print("  Organizing output by model → website structure...")
    
    # Generate comprehensive summary
    json_summary = {
        'metadata': {
            'generation_timestamp': timestamp,
            'total_models': len(organized_data),
            'total_websites': sum(len(websites) for websites in organized_data.values()),
            'total_files': sum(len(files) for websites in organized_data.values() 
                             for files in websites.values()),
            'method_metrics': ['method1_accuracy', 'method2_accuracy', 'method3_accuracy', 
                             'method4_accuracy', 'method5_accuracy', 'method6_accuracy',
                             'method7_accuracy', 'method8_accuracy', 'method9_accuracy', 'method10_accuracy']
        },
        'data': organized_data
    }
    
    # Save comprehensive summary
    json_file = output_dir / f"comprehensive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_summary, f, indent=2, ensure_ascii=False, default=json_serializable)
    print(f"  ✓ Comprehensive summary: {json_file}")
    
    # Generate organized reports by model structure
    generate_organized_model_reports(organized_data, output_dir, timestamp)
    
    # Generate CSV summary
    csv_file = output_dir / f"comprehensive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    generate_csv_summary(organized_data, csv_file, timestamp)
    print(f"  ✓ CSV summary: {csv_file}")
    
    # Generate text summary
    # text_file = output_dir / f"comprehensive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    # generate_text_summary(organized_data, text_file, timestamp)
    # print(f"  ✓ Text summary: {text_file}")

def generate_organized_model_reports(organized_data: dict, output_dir: Path, timestamp: str):
    """
    Generate reports organized by model → website structure.
    
    Args:
        organized_data (dict): Organized JSON data by model -> website -> files
        output_dir (Path): Output directory for reports
        timestamp (str): Generation timestamp
    """
    print("  Generating organized model reports...")
    
    for model_name, websites in organized_data.items():
        # Create model directory
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"    Processing model: {model_name}")
        
        # Generate model-level summary
        model_summary = {
            'metadata': {
                'model_name': model_name,
                'generation_timestamp': timestamp,
                'total_websites': len(websites),
                'total_files': sum(len(files) for files in websites.values()),
                'method_metrics': ['method1_accuracy', 'method2_accuracy', 'method3_accuracy', 
                                 'method4_accuracy', 'method5_accuracy', 'method6_accuracy',
                                 'method7_accuracy', 'method8_accuracy', 'method9_accuracy', 'method10_accuracy']
            },
            'websites': list(websites.keys())
        }
        
        model_summary_file = model_dir / f"{model_name}_summary.json"
        with open(model_summary_file, 'w', encoding='utf-8') as f:
            json.dump(model_summary, f, indent=2, ensure_ascii=False, default=json_serializable)
        
        # Process each website
        for website_name, files in websites.items():
            # Create website directory under model
            website_dir = model_dir / website_name
            website_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"      Processing website: {website_name} ({len(files)} files)")
            
            # Generate website-level summary
            website_summary = {
                'metadata': {
                    'model_name': model_name,
                    'website_name': website_name,
                    'generation_timestamp': timestamp,
                    'total_files': len(files)
                },
                'files': [
                    {
                        'filename': file_data['file_info']['filename'],
                        'absolute_path': file_data['file_info']['absolute_path'],
                        'relative_path': file_data['file_info']['relative_path'],
                        'size_bytes': file_data['file_info']['size'],
                        'modified_time': file_data['file_info']['modified_time'],
                        'extraction_timestamp': file_data['extraction_timestamp'],
                        'method_metrics': file_data['method_metrics']
                    }
                    for file_data in files
                ]
            }
            
            website_summary_file = website_dir / f"{website_name}_summary.json"
            with open(website_summary_file, 'w', encoding='utf-8') as f:
                json.dump(website_summary, f, indent=2, ensure_ascii=False, default=json_serializable)
            
            # Generate website-level CSV
            website_csv_file = website_dir / f"{website_name}_details.csv"
            generate_website_csv(files, website_csv_file, timestamp)
    
    print(f"  ✓ Generated organized reports for {len(organized_data)} models")

def generate_website_csv(files: list, output_file: Path, timestamp: str):
    """Generate CSV report for a specific website"""
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['Filename', 'Absolute_Path', 'Relative_Path', 'Size_Bytes', 'Modified_Time', 'Extraction_Timestamp']
        
        # Add method 1-10 accuracy fields
        for method_num in range(1, 11):
            fieldnames.append(f'Method{method_num}_Accuracy')
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for file_data in files:
            row = {
                'Filename': file_data['file_info']['filename'],
                'Absolute_Path': file_data['file_info']['absolute_path'],
                'Relative_Path': file_data['file_info']['relative_path'],
                'Size_Bytes': file_data['file_info']['size'],
                'Modified_Time': file_data['file_info']['modified_time'],
                'Extraction_Timestamp': file_data['extraction_timestamp']
            }
            
            # Add method accuracy values
            for method_num in range(1, 11):
                method_key = f'method{method_num}_accuracy'
                if method_key in file_data['method_metrics']:
                    row[f'Method{method_num}_Accuracy'] = file_data['method_metrics'][method_key]
                else:
                    row[f'Method{method_num}_Accuracy'] = ''
            
            writer.writerow(row)

def generate_csv_summary(organized_data: dict, output_file: Path, timestamp: str):
    """Generate CSV summary report"""
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['Model', 'Website', 'File_Count', 'Absolute_Path', 'Relative_Path', 'Base_Directory', 'Filename', 'Size_Bytes', 'Modified_Time', 'Extraction_Timestamp']
        
        # Add method 1-10 accuracy fields
        for method_num in range(1, 11):
            fieldnames.append(f'Method{method_num}_Accuracy')
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for model, websites in organized_data.items():
            for website, files in websites.items():
                for file_data in files:
                    row = {
                        'Model': model,
                        'Website': website,
                        'File_Count': len(files),
                        'Absolute_Path': file_data['file_info']['absolute_path'],
                        'Relative_Path': file_data['file_info']['relative_path'],
                        'Base_Directory': file_data['file_info']['base_directory'],
                        'Filename': file_data['file_info']['filename'],
                        'Size_Bytes': file_data['file_info']['size'],
                        'Modified_Time': file_data['file_info']['modified_time'],
                        'Extraction_Timestamp': file_data['extraction_timestamp']
                    }
                    
                    # Add method accuracy values
                    for method_num in range(1, 11):
                        method_key = f'method{method_num}_accuracy'
                        if method_key in file_data['method_metrics']:
                            row[f'Method{method_num}_Accuracy'] = file_data['method_metrics'][method_key]
                        else:
                            row[f'Method{method_num}_Accuracy'] = ''
                    
                    writer.writerow(row)

def generate_text_summary(organized_data: dict, output_file: Path, timestamp: str):
    """Generate text summary report"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("COMPREHENSIVE JSON DATA SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Generation Timestamp: {timestamp}\n")
        f.write(f"Total Models: {len(organized_data)}\n")
        f.write(f"Total Websites: {sum(len(websites) for websites in organized_data.values())}\n")
        f.write(f"Total Files: {sum(len(files) for websites in organized_data.values() for files in websites.values())}\n")
        f.write(f"Method Metrics: Method 1-10 Accuracy\n\n")
        
        f.write("METHOD METRICS:\n")
        f.write("-" * 20 + "\n")
        for method_num in range(1, 11):
            f.write(f"  Method{method_num}_Accuracy\n")
        f.write("\n")
        
        f.write("DETAILED BREAKDOWN:\n")
        f.write("=" * 60 + "\n\n")
        
        for model, websites in organized_data.items():
            f.write(f"MODEL: {model}\n")
            f.write("-" * 40 + "\n")
            
            for website, files in websites.items():
                f.write(f"  Website: {website} ({len(files)} files)\n")
                
                for file_data in files:
                    f.write(f"    File: {file_data['file_info']['filename']}\n")
                    f.write(f"      Path: {file_data['file_info']['absolute_path']}\n")
                    f.write(f"      Size: {file_data['file_info']['size']} bytes\n")
                    f.write(f"      Modified: {file_data['file_info']['modified_time']}\n")
                    
                    if file_data['method_metrics']:
                        f.write(f"      Method Metrics: {list(file_data['method_metrics'].keys())}\n")
                    f.write("\n")

def main():
    """Main function"""
    print("=" * 60)
    print("JSON Data Collector and Summarizer")
    print("=" * 60)
    print("This tool collects JSON files from multiple directories,")
    print("extracts their data, and generates comprehensive summaries.")
    print()
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("Usage: python3 interactive_url_extractor.py [--default] [--debug]")
            print("  --default: Run with default settings (non-interactive)")
            print("  --debug: Run with debug mode (only first 1000 files)")
            print("  --help, -h: Show this help message")
            return
        elif sys.argv[1] == "--default":
            # Run with default settings
            print("Running with default settings...")
            print("Input directories:")
            print("  1. raw_validation_output20250730")
            print("  2. custom_accuracy_reports")
            print("  3. no_use_validation_output")
            print("Output directory: json_accuracy_reports")
            print()
            
            default_dirs = [
                "raw_validation_output20250730",
                "generatingroute20250812", 
                "no_use_validation_output"
            ]
            output_dir = Path("custom_accuracy_reports")
            
            # Check which default directories exist
            existing_dirs = []
            for dir_path in default_dirs:
                if Path(dir_path).exists():
                    existing_dirs.append(dir_path)
                    print(f"✓ Found directory: {dir_path}")
                else:
                    print(f"⚠️  Directory not found: {dir_path}")
            
            if not existing_dirs:
                print("Error: None of the default input directories exist.")
                print("Please create at least one directory or run in interactive mode.")
                return
            
            # Find JSON files in all existing default directories
            json_files = find_json_files(existing_dirs)
            if not json_files:
                print("No JSON files found in default directories.")
                return
            
            # Extract data
            organized_data = extract_json_data(json_files)
            
            # Generate reports
            generate_summary_reports(organized_data, output_dir)
            return
        elif sys.argv[1] == "--debug":
            # Run with debug mode (only first 1000 files)
            print("Running with DEBUG mode (only first 1000 files)...")
            print("Input directories:")
            print("  1. raw_validation_output20250730")
            print("  2. generatingroute20250812")
            print("  3. no_use_validation_output")
            print("Output directory: custom_accuracy_reports")
            print()
            
            default_dirs = [
                "raw_validation_output20250730",
                "generatingroute20250812", 
                "no_use_validation_output"
            ]
            output_dir = Path("custom_accuracy_reports")
            
            # Check which default directories exist
            existing_dirs = []
            for dir_path in default_dirs:
                if Path(dir_path).exists():
                    existing_dirs.append(dir_path)
                    print(f"✓ Found directory: {dir_path}")
                else:
                    print(f"⚠️  Directory not found: {dir_path}")
            
            if not existing_dirs:
                print("Error: None of the default input directories exist.")
                print("Please create at least one directory or run in interactive mode.")
                return
            
            # Find JSON files in all existing default directories
            json_files = find_json_files(existing_dirs)
            if not json_files:
                print("No JSON files found in default directories.")
                return
            
            # Limit to first 1000 files for debug mode
            if len(json_files) > 1000:
                print(f"DEBUG MODE: Limiting to first 1000 files (out of {len(json_files):,} total)")
                json_files = json_files[:1000]
            
            # Extract data
            organized_data = extract_json_data_debug(json_files)
            
            # Generate reports
            generate_summary_reports(organized_data, output_dir)
            return
    
    # Interactive mode
    # Get input directories
    directories = get_multiple_directories()
    if not directories:
        print("Operation cancelled.")
        return
    
    # Get output directory
    current_dir = os.getcwd()
    output_dir = get_user_input(
        "Enter output directory for summaries",
        default="custom_accuracy_reports",
        required=False
    )
    
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    if not output_path.exists():
        if get_yes_no_input(f"Create output directory '{output_dir}'?", default="y"):
            try:
                output_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                print(f"Error creating output directory: {e}")
                return
        else:
            return
    
    # Find JSON files
    json_files = find_json_files(directories)
    if not json_files:
        print("No JSON files found in the specified directories.")
        return
    
    # Extract data
    organized_data = extract_json_data(json_files)
    
    # Generate reports
    generate_summary_reports(organized_data, output_path)
    
    print(f"\n✓ Analysis complete! Reports saved in: {output_path}")

if __name__ == "__main__":
    main()
