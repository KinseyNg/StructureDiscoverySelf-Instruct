#!/usr/bin/env python3
"""
===============================================================================
                    FOLDER DISCOVERY AND ANALYSIS SCRIPT
===============================================================================

PURPOSE:
This program analyzes the 'generatingroute20250812' directory structure to discover
and process JSON method files for accuracy calculation reports.

WHAT IT DOES:
1. DISCOVERY: Recursively searches for all 'accuracy_calc' subfolders
2. ANALYSIS: Examines folder structure and identifies valid data sources
3. PRIORITIZATION: Prioritizes 'run_X_*' subfolders over main folder files
4. METADATA EXTRACTION: Extracts website, model, and method information from JSON
5. VALIDATION: Identifies complete method sets (methods 1-10)
6. FILE COPYING: Organizes and copies valid files to structured output folders

FOLDER STRUCTURE UNDERSTANDING:
- accuracy_calc/                    # Main folder containing method files
  ├── method1_accuracy.json        # Method files (may be incomplete)
  ├── method2_accuracy.json
  └── run_1_*_*/                  # Run subfolders (complete data sets)
      ├── method1_accuracy.json    # Complete method files
      ├── method2_accuracy.json
      └── ... (methods 1-10)

PRIORITY LOGIC:
1. If run_X_* folders exist → Use run folder files (ignore main folder)
2. If no run folders exist → Use main folder files
3. If neither exists → Mark folder as invalid

OUTPUT STRUCTURE:
model_accuracy_report/
├── model_[MODEL_NAME]/
│   └── [WEBSITE_NAME]/
│       ├── method1_accuracy.json
│       ├── method2_accuracy.json
│       └── ... (all method files)

COMMAND LINE OPTIONS:
--debug: Show detailed metadata without copying files
--copy: Copy files to organized output structure
--max-folders N: Limit processing to first N folders
--default: Use default input directory (generatingroute20250812)

FEATURES:
✅ Multiprocessing support (128 workers for speed)
✅ Progress bar for copy operations
✅ Detailed folder analysis and decision logging
✅ Automatic file organization by model and website
✅ Comprehensive error handling and validation
✅ Support for nested folder structures

AUTHOR: AI Assistant
CREATED: For MPhil Paper Fine-tuning Analysis
VERSION: 2.0 (Enhanced with multiprocessing and progress tracking)
===============================================================================
"""

import os
import json
import argparse
import shutil
from pathlib import Path
from collections import defaultdict
import re
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def analyze_single_folder(args_tuple):
    """Analyze a single accuracy_calc folder (for multiprocessing)."""
    acc_calc_path, base_path, debug_mode, folder_index, total_folders = args_tuple
    
    print(f"📁 [{folder_index}/{total_folders}] Analyzing: {acc_calc_path.relative_to(base_path)}")
    
    # Analyze this accuracy_calc folder
    folder_analysis = analyze_accuracy_calc_folder(acc_calc_path, base_path, debug_mode)
    
    return {
        'relative_path': str(acc_calc_path.relative_to(base_path)),
        'folder_analysis': folder_analysis,
        'folder_index': folder_index
    }

def count_total_files_to_copy(analysis_results):
    """Count total files that will be copied."""
    total_files = 0
    
    for folder_path, folder_analysis in analysis_results['folder_structure'].items():
        # Count main folder method files
        if folder_analysis.get('method_files'):
            total_files += len(folder_analysis['method_files'])
        
        # Count run folder method files
        if folder_analysis.get('has_run_folders'):
            for run_folder in folder_analysis.get('run_folders', []):
                run_details = folder_analysis.get(f'run_{run_folder}_details', {})
                if run_details.get('method_files'):
                    total_files += len(run_details['method_files'])
    
    return total_files

def process_folder_results(folder_analysis, relative_path, analysis_results, debug_mode=False, copy_immediately=False, copy_progress_bar=None):
    """Process and display folder analysis results with clear decision logic."""
    # Collect all JSON metadata for summary
    if debug_mode:
        analysis_results['all_json_metadata'].extend(folder_analysis['json_metadata'])
    
    # Analyze folder structure and make decision
    has_method_files = folder_analysis['method_files_count'] > 0
    has_run_folders_with_methods = folder_analysis.get('has_run_folders', False)
    run_folders_count = len(folder_analysis.get('run_folders', []))
    
    # Show clear folder analysis summary
    print(f"  🔍 FOLDER ANALYSIS:")
    print(f"    📁 Main accuracy_calc folder: Contains {folder_analysis['method_files_count']} method files")
    print(f"    🎯 Run folders found: {run_folders_count} run_X_* subfolders")
    
    # Make and explain the decision
    if has_run_folders_with_methods:
        print(f"    🎯 DECISION: Using run folders (ignoring main folder - incomplete data)")
        decision_reason = "run folders contain complete method sets"
        use_main_folder = False
        use_run_folders = True
    elif has_method_files:
        print(f"    🎯 DECISION: Using main folder (no run folders exist)")
        decision_reason = "main folder contains method files, no run folders found"
        use_main_folder = True
        use_run_folders = False
    else:
        print(f"    🎯 DECISION: No valid data found")
        decision_reason = "no method files in main folder and no run folders"
        use_main_folder = False
        use_run_folders = False
    
    # Check if folder is valid
    if has_method_files or has_run_folders_with_methods:
        analysis_results['valid_folders'].append(relative_path)
        
        # Show validation status with clear reasoning
        if has_method_files and has_run_folders_with_methods:
            print(f"  ✅ VALID: Contains {folder_analysis['method_files_count']} method files in main folder + run folders with method files")
        elif has_method_files:
            print(f"  ✅ VALID: Contains {folder_analysis['method_files_count']} method files in main folder (no run folders)")
        else:
            print(f"  ✅ VALID: Contains run folders with method files (no method files in main folder)")
        
        # Show website and model if found
        if folder_analysis.get('website') and folder_analysis['website'] != 'unknown':
            print(f"  🌐 Website: {folder_analysis['website']}")
        if folder_analysis.get('model') and folder_analysis['model'] != 'unknown':
            print(f"  🤖 Model: {folder_analysis['model']}")
        
        # Show which JSON file contained the metadata
        if folder_analysis.get('json_metadata'):
            for metadata in folder_analysis['json_metadata']:
                if metadata.get('website') not in ['unknown', 'ERROR'] or metadata.get('model') not in ['unknown', 'ERROR']:
                    print(f"  📄 Metadata source: {metadata['file_path']}")
                    break
        
        # Process main folder method files if selected
        if use_main_folder and folder_analysis.get('method_files'):
            print(f"  📁 Method files found ({len(folder_analysis['method_files'])} method files, {folder_analysis['total_files']} total JSON files):")
            for method_file in folder_analysis['method_files']:
                print(f"    - {method_file}")
            
            # Show method number analysis
            if folder_analysis.get('method_numbers_found'):
                found_methods = sorted(folder_analysis['method_numbers_found'])
                missing_methods = [i for i in range(1, 11) if i not in found_methods]
                print(f"  🔢 Method numbers found: {found_methods}")
                if missing_methods:
                    print(f"  ❌ Missing method numbers: {missing_methods}")
                else:
                    print(f"  ✅ All method numbers 1-10 found!")
            
            # Show detailed metadata for each method file and copy if requested
            if folder_analysis.get('json_metadata'):
                print(f"  📊 Method file metadata details:")
                for metadata in folder_analysis['json_metadata']:
                    print(f"    📄 {metadata['filename']}:")
                    print(f"      🌐 Website: {metadata['website']}")
                    print(f"      🤖 Model: {metadata['model']}")
                    print(f"      📏 Size: {metadata['file_size']:,} bytes")
                    if 'error' in metadata:
                        print(f"      ❌ Error: {metadata['error']}")
                    print(f"      🗂️  Path: {metadata['file_path']}")
                    
                    # Show planned copy destination and copy immediately if requested
                    if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                        target_dir = Path("model_accuracy_report") / f"model_{metadata['model']}" / metadata['website']
                        filename = metadata['filename']
                        if metadata.get('run_folder_prefix'):
                            filename = f"{metadata['run_folder_prefix']}_{filename}"
                        target_path = target_dir / filename
                        print(f"      📋 Copy to: {target_path}")
                        
                        # Copy immediately if requested and not in debug mode
                        if copy_immediately and not debug_mode:
                            try:
                                # Create destination directory
                                target_dir.mkdir(parents=True, exist_ok=True)
                                
                                # Copy the file
                                source_path = Path(metadata['file_path'])
                                shutil.copy2(source_path, target_path)
                                
                                # Verify copy was successful
                                if target_path.exists():
                                    print(f"      ✅ COPIED SUCCESSFULLY to: {target_path}")
                                    # Update progress bar if available
                                    if copy_progress_bar:
                                        copy_progress_bar.update(1)
                                        copy_progress_bar.set_description(f"📋 Copied: {metadata['filename']}")
                                else:
                                    print(f"      ❌ COPY FAILED: File not found at destination")
                            except Exception as e:
                                print(f"      ❌ COPY ERROR: {e}")
                    else:
                        print(f"      ❌ Cannot copy: Missing website or model metadata")
        
        # Process run folders if selected
        if use_run_folders and folder_analysis['has_run_folders']:
            print(f"  🎯 PROCESSING RUN FOLDERS ({len(folder_analysis['run_folders'])} found):")
            for run_folder in folder_analysis['run_folders']:
                analysis_results['run_folders_found'].add(run_folder)
                print(f"    🔄 RUN FOLDER: {run_folder}")
                
                # Show metadata from run folder if available
                run_details = folder_analysis.get(f'run_{run_folder}_details', {})
                if run_details.get('extracted_metadata'):
                    metadata = run_details['extracted_metadata']
                    if metadata.get('website') and metadata['website'] != 'unknown':
                        print(f"      🌐 Run Website: {metadata['website']}")
                    if metadata.get('model') and metadata['model'] != 'unknown':
                        print(f"      🤖 Run Model: {metadata['model']}")
                
                # Show method number analysis for run folder
                if run_details.get('method_numbers_found'):
                    found_methods = sorted(run_details['method_numbers_found'])
                    missing_methods = [i for i in range(1, 11) if i not in found_methods]
                    print(f"      🔢 Run method numbers found: {found_methods}")
                    if missing_methods:
                        print(f"      ❌ Run missing method numbers: {missing_methods}")
                    else:
                        print(f"      ✅ Run has all method numbers 1-10!")
                
                # Show method files found in run folder
                if run_details.get('method_files'):
                    print(f"      📁 Method files in {run_folder} ({len(run_details['method_files'])} method files, {run_details['total_files']} total JSON files):")
                    for method_file in run_details['method_files']:
                        print(f"        - {method_file}")
                    
                    # Show detailed metadata for each method file and copy if requested
                    if run_details.get('json_metadata'):
                        print(f"      📊 Method file metadata details:")
                        for metadata in run_details['json_metadata']:
                            print(f"        📄 {metadata['filename']}:")
                            print(f"          🌐 Website: {metadata['website']}")
                            print(f"          🤖 Model: {metadata['model']}")
                            print(f"          📏 Size: {metadata['file_size']:,} bytes")
                            if 'error' in metadata:
                                print(f"          ❌ Error: {metadata['error']}")
                            print(f"          🗂️  Path: {metadata['file_path']}")
                            
                            # Show planned copy destination and copy immediately if requested
                            if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                                target_dir = Path("model_accuracy_report") / f"model_{metadata['model']}" / metadata['website']
                                filename = metadata['filename']
                                if metadata.get('run_folder_prefix'):
                                    filename = f"{metadata['run_folder_prefix']}_{filename}"
                                target_path = target_dir / filename
                                print(f"          📋 Copy to: {target_path}")
                                
                                # Copy immediately if requested and not in debug mode
                                if copy_immediately and not debug_mode:
                                    try:
                                        # Create destination directory
                                        target_dir.mkdir(parents=True, exist_ok=True)
                                        
                                        # Copy the file
                                        source_path = Path(metadata['file_path'])
                                        shutil.copy2(source_path, target_path)
                                        
                                        # Verify copy was successful
                                        if target_path.exists():
                                            print(f"          ✅ COPIED SUCCESSFULLY to: {target_path}")
                                            # Update progress bar if available
                                            if copy_progress_bar:
                                                copy_progress_bar.update(1)
                                                copy_progress_bar.set_description(f"📋 Copied: {metadata['filename']}")
                                        else:
                                            print(f"          ❌ COPY FAILED: File not found at destination")
                                    except Exception as e:
                                        print(f"          ❌ COPY ERROR: {e}")
                            else:
                                print(f"          ❌ Cannot copy: Missing website or model metadata")
        
        # Show what was ignored and why
        if has_method_files and has_run_folders_with_methods:
            print(f"  ⚠️  NOTE: Main folder method files ignored (using run folders instead)")
        elif has_run_folders_with_methods and not has_method_files:
            print(f"  ⚠️  NOTE: Main folder has no method files (using run folders)")
        elif has_method_files and not has_run_folders_with_methods:
            print(f"  ✅ NOTE: Using main folder method files (no run folders found)")
    else:
        analysis_results['invalid_folders'].append(relative_path)
        print(f"  ❌ INVALID: No method files found and no run folders with method files")
        print(f"  💡 REASON: {decision_reason}")

def discover_accuracy_calc_folders(base_dir: str, debug_mode: bool = False, max_folders: int = None, use_multiprocessing: bool = True) -> dict:
    """
    Discover accuracy_calc folders in the base directory and analyze their structure.
    Limits processing to max_folders if specified, otherwise processes all folders.
    
    Args:
        base_dir (str): Base directory to search (generatingroute20250812)
        debug_mode (bool): If True, extract and display JSON metadata
        max_folders (int): Maximum number of folders to process (default: None = no limit)
        use_multiprocessing (bool): If True, use multiprocessing for faster analysis
        
    Returns:
        dict: Analysis results with folder structure and file counts
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"Error: Base directory '{base_dir}' does not exist!")
        return {}
    
    print(f"🔍 Discovering accuracy_calc folders in: {base_path}")
    if debug_mode:
        print("🐛 DEBUG MODE: Will extract JSON metadata from files")
    
    # Find all accuracy_calc folders
    all_accuracy_calc_folders = list(base_path.rglob("accuracy_calc"))
    print(f"Found {len(all_accuracy_calc_folders)} total accuracy_calc folders")
    
    if not all_accuracy_calc_folders:
        print("No accuracy_calc folders found!")
        return {}
    
    # Apply folder limit only if max_folders is specified
    if max_folders is not None:
        print(f"⏹️  LIMIT: Will process only first {max_folders} folders")
        if len(all_accuracy_calc_folders) > max_folders:
            print(f"⚠️  Limiting processing to first {max_folders} folders (out of {len(all_accuracy_calc_folders)} total)")
            accuracy_calc_folders = all_accuracy_calc_folders[:max_folders]
        else:
            accuracy_calc_folders = all_accuracy_calc_folders
    else:
        print("🚀 NO LIMIT: Will process ALL folders found")
        accuracy_calc_folders = all_accuracy_calc_folders
    
    print("=" * 80)
    
    print(f"📊 Processing {len(accuracy_calc_folders)} folders...")
    
    # Analyze each accuracy_calc folder
    analysis_results = {
        'base_directory': str(base_path.absolute()),
        'total_accuracy_calc_folders_found': len(all_accuracy_calc_folders),
        'folders_processed': len(accuracy_calc_folders),
        'max_folders_limit': max_folders,
        'valid_folders': [],
        'invalid_folders': [],
        'run_folders_found': set(),
        'folder_structure': {},
        'all_json_metadata': []
    }
    
    if use_multiprocessing and len(accuracy_calc_folders) > 1:
        print(f"🚀 Using multiprocessing with 128 processes for faster analysis...")
        
        # Prepare arguments for multiprocessing
        mp_args = []
        for i, acc_calc_path in enumerate(accuracy_calc_folders, 1):
            mp_args.append((acc_calc_path, base_path, debug_mode, i, len(accuracy_calc_folders)))
        
        # Process folders in parallel
        with ProcessPoolExecutor(max_workers=128) as executor:
            futures = [executor.submit(analyze_single_folder, args) for args in mp_args]
            
            # Collect results as they complete
            for future in as_completed(futures):
                try:
                    result = future.result()
                    relative_path = result['relative_path']
                    folder_analysis = result['folder_analysis']
                    
                    # Store results
                    analysis_results['folder_structure'][relative_path] = folder_analysis
                    
                    # Collect all JSON metadata for summary
                    if debug_mode:
                        analysis_results['all_json_metadata'].extend(folder_analysis['json_metadata'])
                    
                    # Process validation and display logic with immediate copying
                    process_folder_results(folder_analysis, relative_path, analysis_results, debug_mode, copy_immediately=True)
                    
                except Exception as e:
                    print(f"❌ Error in multiprocessing: {e}")
                    continue
    else:
        print(f"🐌 Using single-threaded processing...")
        
        # Sequential processing for single folder or when multiprocessing is disabled
        for i, acc_calc_path in enumerate(accuracy_calc_folders, 1):
            print(f"📁 [{i}/{len(accuracy_calc_folders)}] Analyzing: {acc_calc_path.relative_to(base_path)}")
        
        # Analyze this accuracy_calc folder
        folder_analysis = analyze_accuracy_calc_folder(acc_calc_path, base_path, debug_mode)
        
        # Store results
        relative_path = str(acc_calc_path.relative_to(base_path))
        analysis_results['folder_structure'][relative_path] = folder_analysis
        
        # Collect all JSON metadata for summary
        if debug_mode:
            analysis_results['all_json_metadata'].extend(folder_analysis['json_metadata'])
        
        # Check if folder is valid (contains method JSON files OR run folders with method files)
        has_method_files = folder_analysis['method_files_count'] > 0
        has_run_folders_with_methods = folder_analysis.get('has_run_folders', False)
        
        if has_method_files or has_run_folders_with_methods:
            analysis_results['valid_folders'].append(relative_path)
            
            if has_method_files and has_run_folders_with_methods:
                print(f"  ✅ VALID: Contains {folder_analysis['method_files_count']} method files in main folder + run folders with method files")
            elif has_method_files:
                print(f"  ✅ VALID: Contains {folder_analysis['method_files_count']} method files in main folder (no run folders)")
            else:
                print(f"  ✅ VALID: Contains run folders with method files (no method files in main folder)")
            
            # Show website and model if found
            if folder_analysis.get('website') and folder_analysis['website'] != 'unknown':
                print(f"  🌐 Website: {folder_analysis['website']}")
            if folder_analysis.get('model') and folder_analysis['model'] != 'unknown':
                print(f"  🤖 Model: {folder_analysis['model']}")
            
            # Show which JSON file contained the metadata
            if folder_analysis.get('json_metadata'):
                for metadata in folder_analysis['json_metadata']:
                    if metadata.get('website') not in ['unknown', 'ERROR'] or metadata.get('model') not in ['unknown', 'ERROR']:
                        print(f"  📄 Metadata source: {metadata['file_path']}")
                        break
            
            # Show method files found in this folder with detailed metadata
            if folder_analysis.get('method_files'):
                print(f"  📁 Method files found ({len(folder_analysis['method_files'])} method files, {folder_analysis['total_files']} total JSON files):")
                for method_file in folder_analysis['method_files']:
                    print(f"    - {method_file}")
                
                # Show method number analysis
                if folder_analysis.get('method_numbers_found'):
                    found_methods = sorted(folder_analysis['method_numbers_found'])
                    missing_methods = [i for i in range(1, 11) if i not in found_methods]
                    print(f"  🔢 Method numbers found: {found_methods}")
                    if missing_methods:
                        print(f"  ❌ Missing method numbers: {missing_methods}")
                    else:
                        print(f"  ✅ All method numbers 1-10 found!")
                
                # Show detailed metadata for each method file
                if folder_analysis.get('json_metadata'):
                    print(f"  📊 Method file metadata details:")
                    for metadata in folder_analysis['json_metadata']:
                        print(f"    📄 {metadata['filename']}:")
                        print(f"      🌐 Website: {metadata['website']}")
                        print(f"      🤖 Model: {metadata['model']}")
                        print(f"      📏 Size: {metadata['file_size']:,} bytes")
                        if 'error' in metadata:
                            print(f"      ❌ Error: {metadata['error']}")
                        print(f"      🗂️  Path: {metadata['file_path']}")
                        
                        # Show planned copy destination
                        if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                            target_dir = Path("model_accuracy_report") / f"model_{metadata['model']}" / metadata['website']
                            filename = metadata['filename']
                            if metadata.get('run_folder_prefix'):
                                filename = f"{metadata['run_folder_prefix']}_{filename}"
                            target_path = target_dir / filename
                            print(f"      📋 Copy to: {target_path}")
                        else:
                            print(f"      ❌ Cannot copy: Missing website or model metadata")
        else:
            analysis_results['invalid_folders'].append(relative_path)
            print(f"  ❌ INVALID: No method files found and no run folders with method files")
        
        # Check for run folders and show their metadata
        if folder_analysis['has_run_folders']:
            print(f"  🎯 PROCESSING RUN FOLDERS ({len(folder_analysis['run_folders'])} found):")
            for run_folder in folder_analysis['run_folders']:
                analysis_results['run_folders_found'].add(run_folder)
                print(f"    🔄 RUN FOLDER: {run_folder}")
                
                # Show metadata from run folder if available
                run_details = folder_analysis.get(f'run_{run_folder}_details', {})
                if run_details.get('extracted_metadata'):
                    metadata = run_details['extracted_metadata']
                    if metadata.get('website') and metadata['website'] not in ['unknown', 'ERROR']:
                        print(f"      🌐 Run Website: {metadata['website']}")
                    if metadata.get('model') and metadata['model'] not in ['unknown', 'ERROR']:
                        print(f"      🤖 Run Model: {metadata['model']}")
                
                # Show method number analysis for run folder
                if run_details.get('method_numbers_found'):
                    found_methods = sorted(run_details['method_numbers_found'])
                    missing_methods = [i for i in range(1, 11) if i not in found_methods]
                    print(f"      🔢 Run method numbers found: {found_methods}")
                    if missing_methods:
                        print(f"      ❌ Run missing method numbers: {missing_methods}")
                    else:
                        print(f"      ✅ Run has all method numbers 1-10!")
                
                # Show method files found in run folder
                if run_details.get('method_files'):
                    print(f"      📁 Method files in {run_folder} ({len(run_details['method_files'])} method files, {run_details['total_files']} total JSON files):")
                    for method_file in run_details['method_files']:
                        print(f"        - {method_file}")
                    
                    # Show detailed metadata for each method file
                    if run_details.get('json_metadata'):
                        print(f"      📊 Method file metadata details:")
                        for metadata in run_details['json_metadata']:
                            print(f"        📄 {metadata['filename']}:")
                            print(f"          🌐 Website: {metadata['website']}")
                            print(f"          🤖 Model: {metadata['model']}")
                            print(f"          📏 Size: {metadata['file_size']:,} bytes")
                            if 'error' in metadata:
                                print(f"          ❌ Error: {metadata['error']}")
                            print(f"          🗂️  Path: {metadata['file_path']}")
                            
                            # Show planned copy destination
                            if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                                target_dir = Path("model_accuracy_report") / f"model_{metadata['model']}" / metadata['website']
                                filename = metadata['filename']
                                if metadata.get('run_folder_prefix'):
                                    filename = f"{metadata['run_folder_prefix']}_{filename}"
                                target_path = target_dir / filename
                                print(f"          📋 Copy to: {target_path}")
                            else:
                                print(f"          ❌ Cannot copy: Missing website or model metadata")
        else:
            print(f"  ⚠️  NO RUN FOLDERS FOUND in this accuracy_calc folder")
    
    # Convert set to list for JSON serialization
    analysis_results['run_folders_found'] = list(analysis_results['run_folders_found'])
    
    return analysis_results

def analyze_accuracy_calc_folder(acc_calc_path: Path, base_path: Path, debug_mode: bool = False) -> dict:
    """
    Analyze a single accuracy_calc folder for its structure and contents.
    
    Args:
        acc_calc_path (Path): Path to the accuracy_calc folder
        base_path (Path): Base directory for relative path calculation
        debug_mode (bool): If True, show detailed JSON metadata
        
    Returns:
        dict: Analysis results for this folder
    """
    analysis = {
        'absolute_path': str(acc_calc_path.absolute()),
        'relative_path': str(acc_calc_path.relative_to(base_path)),
        'parent_folder': str(acc_calc_path.parent.name),
        'subfolders': [],
        'json_files': [],
        'method_files': [],
        'method_files_count': 0,
        'has_run_folders': False,
        'run_folders': [],
        'total_files': 0,
        'json_metadata': [],
        'website': 'unknown',
        'model': 'unknown',
        'method_numbers_found': set()
    }
    
    try:
        # Get all items in the accuracy_calc folder
        items = list(acc_calc_path.iterdir())
        
        for item in items:
            if item.is_dir():
                folder_name = item.name
                analysis['subfolders'].append(folder_name)
                
                # Check if it's a run folder (run_1, run_2, etc.)
                if re.match(r'run_\d+', folder_name):
                    analysis['has_run_folders'] = True
                    analysis['run_folders'].append(folder_name)
                    
                    # Highlight run folder discovery
                    print(f"    🔍 FOUND RUN FOLDER: {folder_name}")
                    print(f"       📁 Path: {item.relative_to(base_path)}")
                    
                    # Analyze run folder contents
                    run_analysis = analyze_run_folder(item, debug_mode)
                    analysis[f'run_{folder_name}_details'] = run_analysis
                    
                    # Show run folder analysis results
                    if run_analysis.get('method_files'):
                        print(f"       ✅ Contains {len(run_analysis['method_files'])} method files")
                        print(f"       📊 Method numbers: {sorted(run_analysis.get('method_numbers_found', []))}")
                    else:
                        print(f"       ⚠️  No method files found in run folder")
                    
                else:
                    # Highlight other subfolders
                    print(f"    📂 Found subfolder: {folder_name}")
                    
            elif item.is_file() and item.suffix == '.json':
                # Process method files based on whether run folders exist
                if not analysis['has_run_folders']:
                    # No run folders exist, so use files directly in accuracy_calc
                    if item.name.startswith('method'):
                        analysis['method_files'].append(item.name)
                        analysis['method_files_count'] += 1
                        analysis['total_files'] += 1
                        
                        # Check for specific method numbers (1-10)
                        for method_num in range(1, 11):
                            if f'method{method_num}_accuracy.json' == item.name:
                                if 'method_numbers_found' not in analysis:
                                    analysis['method_numbers_found'] = set()
                                analysis['method_numbers_found'].add(method_num)
                                break
                        
                        # Extract JSON metadata from method files in main folder
                        try:
                            metadata = extract_json_metadata(item)
                            if metadata:
                                analysis['json_metadata'].append(metadata)
                                
                                # Store the first valid website and model found
                                if metadata['website'] not in ['unknown', 'ERROR'] and 'website' not in analysis:
                                    analysis['website'] = metadata['website']
                                if metadata['model'] not in ['unknown', 'ERROR'] and 'model' not in analysis:
                                    analysis['model'] = metadata['model']
                        except Exception as e:
                            print(f"      ⚠️  Error processing {item.name}: {e}")
                    else:
                        # Count non-method JSON files
                        analysis['total_files'] += 1
                else:
                    # Run folders exist, so ignore files in main accuracy_calc folder
                    analysis['total_files'] += 1
                    # Don't process method files in main folder when run folders exist
        
        # Sort lists for consistent output
        analysis['subfolders'].sort()
        analysis['json_files'].sort()
        analysis['method_files'].sort()
        analysis['run_folders'].sort()
        
        # Convert set to list for JSON serialization
        if 'method_numbers_found' in analysis:
            analysis['method_numbers_found'] = list(analysis['method_numbers_found'])
        
    except Exception as e:
        analysis['error'] = str(e)
        print(f"    ⚠️  Error analyzing folder: {e}")
    
    return analysis

def analyze_run_folder(run_path: Path, debug_mode: bool = False) -> dict:
    """
    Analyze a run folder for its contents and extract JSON metadata.
    
    Args:
        run_path (Path): Path to the run folder
        debug_mode (bool): If True, show detailed JSON metadata
        
    Returns:
        dict: Analysis results for the run folder
    """
    run_analysis = {
        'path': str(run_path.relative_to(run_path.parents[1])),  # Relative to accuracy_calc
        'json_files': [],
        'method_files': [],
        'method_files_count': 0,
        'total_files': 0,
        'json_metadata': [],
        'extracted_metadata': {},  # Store website and model info
        'method_numbers_found': set()
    }
    
    try:
        for item in run_path.iterdir():
            if item.is_file() and item.suffix == '.json':
                # Only process method* files to speed up processing
                if item.name.startswith('method'):
                    run_analysis['method_files'].append(item.name)
                    run_analysis['method_files_count'] += 1
                    run_analysis['total_files'] += 1
                    
                    # Check for specific method numbers (1-10)
                    for method_num in range(1, 11):
                        if f'method{method_num}_accuracy.json' == item.name:
                            if 'method_numbers_found' not in run_analysis:
                                run_analysis['method_numbers_found'] = set()
                            run_analysis['method_numbers_found'].add(method_num)
                            break
                    
                    # Extract JSON metadata only from method files
                    try:
                        metadata = extract_json_metadata(item)
                        if metadata:
                            # Add run folder information to metadata
                            run_folder_name = run_path.name
                            metadata['run_folder'] = run_folder_name
                            metadata['run_folder_prefix'] = run_folder_name.split('_')[0] + '_' + run_folder_name.split('_')[1]  # run_X
                            
                            run_analysis['json_metadata'].append(metadata)
                            
                            # Store the first valid website and model found
                            if metadata['website'] not in ['unknown', 'ERROR'] and 'website' not in run_analysis['extracted_metadata']:
                                run_analysis['extracted_metadata']['website'] = metadata['website']
                            if metadata['model'] not in ['unknown', 'ERROR'] and 'model' not in run_analysis['extracted_metadata']:
                                run_analysis['extracted_metadata']['model'] = metadata['model']
                    except Exception as e:
                        print(f"        ⚠️  Error processing {item.name}: {e}")
                else:
                    # Count non-method JSON files but don't process them
                    run_analysis['total_files'] += 1
        
        # Sort lists
        run_analysis['json_files'].sort()
        run_analysis['method_files'].sort()
        
        # Convert set to list for JSON serialization
        if 'method_numbers_found' in run_analysis:
            run_analysis['method_numbers_found'] = list(run_analysis['method_numbers_found'])
        
    except Exception as e:
        run_analysis['error'] = str(e)
    
    return run_analysis

def extract_json_metadata(json_file_path: Path) -> dict:
    """
    Extract website and model metadata from a JSON file.
    
    Args:
        json_file_path (Path): Path to the JSON file
        
    Returns:
        dict: Extracted metadata or None if error
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract metadata
        metadata = {
            'file_path': str(json_file_path),
            'filename': json_file_path.name,
            'website': 'unknown',
            'model': 'unknown',
            'file_size': json_file_path.stat().st_size
        }
        
        if isinstance(data, dict):
            # Look for website in metadata fields
            metadata_section = data.get('metadata', {})
            if isinstance(metadata_section, dict):
                metadata['website'] = metadata_section.get('website', metadata_section.get('site', 'unknown'))
                metadata['model'] = metadata_section.get('model', metadata_section.get('model_name', 'unknown'))
            
            # If not in metadata, look in root level
            if metadata['website'] == 'unknown':
                metadata['website'] = data.get('website', data.get('site', data.get('domain', 'unknown')))
            
            if metadata['model'] == 'unknown':
                metadata['model'] = data.get('model', data.get('model_name', data.get('model_type', 'unknown')))
        
        return metadata
        
    except Exception as e:
        return {
            'file_path': str(json_file_path),
            'filename': json_file_path.name,
            'website': 'ERROR',
            'model': 'ERROR',
            'error': str(e),
            'file_size': json_file_path.stat().st_size if json_file_path.exists() else 0
        }

def print_summary(analysis_results: dict, debug_mode: bool = False):
    """Print a summary of the discovery results."""
    print("\n" + "=" * 80)
    print("📊 DISCOVERY SUMMARY")
    print("=" * 80)
    
    print(f"Base Directory: {analysis_results['base_directory']}")
    print(f"Total accuracy_calc folders found: {analysis_results['total_accuracy_calc_folders_found']}")
    print(f"Folders processed: {analysis_results['folders_processed']}")
    print(f"Max folders limit: {analysis_results['max_folders_limit']}")
    print(f"Valid folders (with method files): {len(analysis_results['valid_folders'])}")
    print(f"Invalid folders (no method files): {len(analysis_results['invalid_folders'])}")
    
    if analysis_results['run_folders_found']:
        print(f"\n🔄 Run folders discovered:")
        for run_folder in sorted(analysis_results['run_folders_found']):
            print(f"  - {run_folder}")
    
    print(f"\n📁 Valid Folders ({len(analysis_results['valid_folders'])}):")
    for folder in sorted(analysis_results['valid_folders']):
        folder_info = analysis_results['folder_structure'][folder]
        method_count = folder_info['method_files_count']
        total_count = folder_info['total_files']
        website = folder_info.get('website', 'unknown')
        model = folder_info.get('model', 'unknown')
        
        print(f"  ✅ {folder} ({method_count} method files, {total_count} total files)")
        if website != 'unknown':
            print(f"     🌐 Website: {website}")
        if model != 'unknown':
            print(f"     🤖 Model: {model}")
        
        # Show run folder metadata if available
        if folder_info.get('has_run_folders'):
            for run_folder in folder_info.get('run_folders', []):
                run_details = folder_info.get(f'run_{run_folder}_details', {})
                if run_details.get('extracted_metadata'):
                    metadata = run_details['extracted_metadata']
                    if metadata.get('website') and metadata['website'] not in ['unknown', 'ERROR']:
                        print(f"     🔄 {run_folder} Website: {metadata['website']}")
                    if metadata.get('model') and metadata['model'] not in ['unknown', 'ERROR']:
                        print(f"     🔄 {run_folder} Model: {metadata['model']}")
                
                # Show method files found in run folder with detailed metadata
                if run_details.get('method_files'):
                    print(f"     📁 Method files in {run_folder} ({len(run_details['method_files'])} method files, {run_details['total_files']} total JSON files):")
                    for method_file in run_details['method_files']:
                        print(f"       - {method_file}")
                    
                    # Show method number analysis for run folder
                    if run_details.get('method_numbers_found'):
                        found_methods = sorted(run_details['method_numbers_found'])
                        missing_methods = [i for i in range(1, 11) if i not in found_methods]
                        print(f"     🔢 Run method numbers found: {found_methods}")
                        if missing_methods:
                            print(f"     ❌ Run missing method numbers: {missing_methods}")
                        else:
                            print(f"     ✅ Run has all method numbers 1-10!")
                    
                    # Show detailed metadata for each method file
                    if run_details.get('json_metadata'):
                        print(f"     📊 Method file metadata details:")
                        for metadata in run_details['json_metadata']:
                            print(f"       📄 {metadata['filename']}:")
                            print(f"       🌐 Website: {metadata['website']}")
                            print(f"       🤖 Model: {metadata['model']}")
                            print(f"       📏 Size: {metadata['file_size']:,} bytes")
                            if 'error' in metadata:
                                print(f"       ❌ Error: {metadata['error']}")
                            print(f"       🗂️  Path: {metadata['file_path']}")
    
    if analysis_results['invalid_folders']:
        print(f"\n❌ Invalid Folders ({len(analysis_results['invalid_folders'])}):")
        for folder in sorted(analysis_results['invalid_folders']):
            folder_info = analysis_results['folder_structure'][folder]
            total_count = folder_info['total_files']
            print(f"  ❌ {folder} (0 method files, {total_count} total files)")
    
    # Show JSON metadata if in debug mode
    if debug_mode and analysis_results.get('all_json_metadata'):
        print_json_metadata_summary(analysis_results['all_json_metadata'])

def print_json_metadata_summary(metadata_list: list, max_records: int = 10):
    """Print a summary of JSON metadata, limited to max_records."""
    print(f"\n" + "=" * 80)
    print(f"🐛 JSON METADATA SUMMARY (showing top {min(max_records, len(metadata_list))} records)")
    print("=" * 80)
    
    # Sort by file path for consistent display
    sorted_metadata = sorted(metadata_list, key=lambda x: x['file_path'])
    
    # Show only the first max_records
    display_metadata = sorted_metadata[:max_records]
    
    for i, metadata in enumerate(display_metadata, 1):
        print(f"\n📄 Record {i}:")
        print(f"  File: {metadata['filename']}")
        print(f"  Path: {metadata['file_path']}")
        print(f"  Website: {metadata['website']}")
        print(f"  Model: {metadata['model']}")
        print(f"  Size: {metadata['file_size']:,} bytes")
        
        if 'error' in metadata:
            print(f"  ❌ Error: {metadata['error']}")
    
    if len(metadata_list) > max_records:
        print(f"\n... and {len(metadata_list) - max_records} more records (use --debug to see all)")
    
    # Show statistics
    websites = [m['website'] for m in metadata_list if m['website'] not in ['unknown', 'ERROR']]
    models = [m['model'] for m in metadata_list if m['model'] not in ['unknown', 'ERROR']]
    
    if websites:
        print(f"\n📊 Statistics:")
        print(f"  Unique websites found: {len(set(websites))}")
        print(f"  Unique models found: {len(set(models))}")
        
        if websites:
            print(f"  Sample websites: {', '.join(sorted(set(websites))[:5])}")
        if models:
            print(f"  Sample models: {', '.join(sorted(set(models))[:5])}")
    
    # Show all files grouped by folder
    print(f"\n📁 ALL FILES BY LOCATION:")
    files_by_folder = {}
    for metadata in sorted_metadata:
        folder = str(Path(metadata['file_path']).parent)
        if folder not in files_by_folder:
            files_by_folder[folder] = []
        files_by_folder[folder].append(metadata)
    
    for folder, files in sorted(files_by_folder.items()):
        print(f"\n  📂 {folder}:")
        for file_meta in files:
            print(f"    📄 {file_meta['filename']} - Website: {file_meta['website']}, Model: {file_meta['model']}")

def copy_files_to_model_report(analysis_results: dict, debug_mode: bool = False):
    """
    Copy JSON files to model_accuracy_report folder structure based on metadata.
    
    Args:
        analysis_results (dict): Analysis results with folder structure
        debug_mode (bool): If True, show what would be copied without copying
    """
    target_base = Path("model_accuracy_report")
    
    if not target_base.exists():
        print(f"❌ Error: Target directory '{target_base}' does not exist!")
        return
    
    print(f"\n📁 Copying files to: {target_base}")
    if debug_mode:
        print("🐛 DEBUG MODE: Will show what would be copied (no actual copying)")
    print("=" * 80)
    
    copy_operations = []
    
    # Process each accuracy_calc folder
    for folder_path, folder_info in analysis_results['folder_structure'].items():
        if not folder_info.get('method_files'):
            continue
            
        print(f"\n📂 Processing folder: {folder_path}")
        
        # Process method files in main folder
        for metadata in folder_info.get('json_metadata', []):
            if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                copy_op = create_copy_operation(metadata, target_base, debug_mode)
                if copy_op:
                    copy_operations.append(copy_op)
        
        # Process run folders
        if folder_info.get('has_run_folders'):
            for run_folder in folder_info.get('run_folders', []):
                run_details = folder_info.get(f'run_{run_folder}_details', {})
                if run_details.get('json_metadata'):
                    for metadata in run_details['json_metadata']:
                        if metadata.get('website') not in ['unknown', 'ERROR'] and metadata.get('model') not in ['unknown', 'ERROR']:
                            copy_op = create_copy_operation(metadata, target_base, debug_mode)
                            if copy_op:
                                copy_operations.append(copy_op)
    
    # Execute copy operations
    if not debug_mode:
        execute_copy_operations(copy_operations)
    else:
        show_copy_summary(copy_operations)

def create_copy_operation(metadata: dict, target_base: Path, debug_mode: bool = False) -> dict:
    """Create a copy operation based on metadata."""
    try:
        source_file = Path(metadata['file_path'])
        model_name = metadata['model']
        website_name = metadata['website']
        
        # Create destination path: model_accuracy_report/model_[MODEL]/[WEBSITE]/
        model_folder = target_base / f"model_{model_name}"
        website_folder = model_folder / website_name
        
        # Create destination filename with run folder prefix if available
        if metadata.get('run_folder_prefix'):
            # Extract method number from filename (e.g., method1_accuracy.json -> 1)
            method_match = re.search(r'method(\d+)_accuracy\.json', metadata['filename'])
            if method_match:
                method_num = method_match.group(1)
                new_filename = f"{metadata['run_folder_prefix']}_method{method_num}_accuracy.json"
            else:
                new_filename = f"{metadata['run_folder_prefix']}_{metadata['filename']}"
        else:
            new_filename = metadata['filename']
        
        # Create destination file path
        dest_file = website_folder / new_filename
        
        copy_op = {
            'source': str(source_file),
            'destination': str(dest_file),
            'model': model_name,
            'website': website_name,
            'original_filename': metadata['filename'],
            'new_filename': new_filename,
            'run_folder_prefix': metadata.get('run_folder_prefix'),
            'source_exists': source_file.exists(),
            'dest_folder': str(website_folder)
        }
        
        if debug_mode:
            print(f"  📋 Would copy: {metadata['filename']} → {new_filename}")
            print(f"    From: {source_file.absolute()}")
            print(f"    To: {dest_file.absolute()}")
            print(f"    Model: {model_name}")
            print(f"    Website: {website_name}")
            if metadata.get('run_folder_prefix'):
                print(f"    Run prefix: {metadata['run_folder_prefix']}")
            print(f"    Destination folder: {website_folder.absolute()}")
        else:
            print(f"  📋 Copying: {metadata['filename']} → {new_filename}")
            print(f"    From: {source_file}")
            print(f"    To: {dest_file}")
        
        return copy_op
        
    except Exception as e:
        print(f"  ⚠️  Error creating copy operation: {e}")
        return None

def execute_copy_operations(copy_operations: list):
    """Execute the copy operations."""
    if not copy_operations:
        print("  ℹ️  No files to copy.")
        return
    
    print(f"\n🚀 Executing {len(copy_operations)} copy operations...")
    
    successful_copies = 0
    failed_copies = 0
    
    for copy_op in copy_operations:
        try:
            source_file = Path(copy_op['source'])
            dest_file = Path(copy_op['destination'])
            dest_folder = Path(copy_op['dest_folder'])
            
            # Create destination directory if it doesn't exist
            dest_folder.mkdir(parents=True, exist_ok=True)
            
            # Copy the file
            shutil.copy2(source_file, dest_file)
            successful_copies += 1
            print(f"  ✅ Copied: {copy_op['original_filename']} → {copy_op['new_filename']}")
            
        except Exception as e:
            failed_copies += 1
            print(f"  ❌ Failed to copy {copy_op['original_filename']}: {e}")
    
    print(f"\n📊 Copy Summary:")
    print(f"  ✅ Successful: {successful_copies}")
    print(f"  ❌ Failed: {failed_copies}")

def show_copy_summary(copy_operations: list):
    """Show summary of what would be copied in debug mode."""
    if not copy_operations:
        print("  ℹ️  No files would be copied.")
        return
    
    print(f"\n📊 DEBUG MODE - Copy Summary ({len(copy_operations)} files):")
    
    # Group by model
    by_model = defaultdict(list)
    for op in copy_operations:
        by_model[op['model']].append(op)
    
    for model, ops in by_model.items():
        print(f"\n  🤖 Model: {model}")
        # Group by website
        by_website = defaultdict(list)
        for op in ops:
            by_website[op['website']].append(op)
        
        for website, website_ops in by_website.items():
            print(f"    🌐 Website: {website}")
            for op in website_ops:
                if op.get('run_folder_prefix'):
                    print(f"      📄 {op['original_filename']} → {op['new_filename']}")
                    print(f"        Run prefix: {op['run_folder_prefix']}")
                else:
                    print(f"      📄 {op['original_filename']}")
                print(f"        From: {op['source']}")
                print(f"        To: {op['destination']}")
                print(f"        Destination folder: {op['dest_folder']}")

def save_analysis_results(analysis_results: dict, output_file: str = "folder_discovery_results.json"):
    """Save analysis results to a JSON file."""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Analysis results saved to: {output_file}")
    except Exception as e:
        print(f"⚠️  Error saving results: {e}")

def main():
    """Main function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Folder Discovery Script for raw_validation_output20250822")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode to extract JSON metadata")
    parser.add_argument("--max-folders", type=int, default=None, help="Maximum number of folders to process (default: no limit)")
    parser.add_argument("--copy", action="store_true", help="Copy files to model_accuracy_report folder structure")
    args = parser.parse_args()
    
    print("🚀 Folder Discovery Script for raw_validation_output20250822")
    if args.debug:
        print("🐛 DEBUG MODE ENABLED")
    print("=" * 80)
    
    # Base directory to search
    base_directory = "raw_validation_output20250822"
    
    # Check if base directory exists
    if not Path(base_directory).exists():
        print(f"❌ Error: Directory '{base_directory}' not found!")
        print("Please make sure you're running this script from the correct location.")
        return
    
    # Discover and analyze folders
    analysis_results = discover_accuracy_calc_folders(base_directory, args.debug, args.max_folders)
    
    if not analysis_results:
        print("❌ No analysis results generated!")
        return
    
    # Print summary
    print_summary(analysis_results, args.debug)
    
    # Save results
    save_analysis_results(analysis_results)
    
    # Copy files if requested
    if args.copy:
        copy_files_to_model_report(analysis_results, args.debug)
    
    print("\n🎯 Next steps:")
    print("1. Review the valid folders for processing")
    print("2. Check the run folder structure for multiple executions")
    print("3. Use the results to configure your main processing script")
    print("4. Consider cleaning up invalid folders if needed")
    
    if args.debug:
        print("\n🐛 Debug mode enabled:")
        print("- JSON metadata extracted from all files")
        print("- Top 10 records displayed in console")
        print("- Full metadata saved to JSON results file")
    
    if args.copy:
        print("\n📁 Copy mode enabled:")
        if args.debug:
            print("- Will show what would be copied (no actual copying)")
        else:
            print("- Will copy files to model_accuracy_report folder structure")
    
    if args.max_folders is not None:
        print(f"\n⏹️  Folder limit: {args.max_folders} folders will be processed")
        if args.max_folders < 10:
            print("   (Custom limit set - use --max-folders to change)")
    else:
        print("\n🚀 NO FOLDER LIMIT: All accuracy_calc folders will be processed")

if __name__ == "__main__":
    main()
