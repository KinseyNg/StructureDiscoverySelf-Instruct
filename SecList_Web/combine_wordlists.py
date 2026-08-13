#!/usr/bin/env python3
"""
Interactive Wordlist Combiner
Allows users to select multiple source files and combine them into a consolidated wordlist
"""

import os
import re
from pathlib import Path
from typing import Set, Dict

def extract_urls_from_file(file_path: Path) -> Set[str]:
    """Extract unique words from a file"""
    urls = set()
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    # Remove leading/trailing slashes and split by slashes
                    clean_line = line.strip('/')
                    if clean_line:
                        # Split by slashes to get path segments
                        path_segments = clean_line.split('/')
                        for segment in path_segments:
                            segment = segment.strip()
                            if segment and len(segment) > 1 and not segment.isdigit():
                                urls.add(segment.lower())
    except Exception as e:
        print(f'❌ Error reading {file_path}: {e}')
    return urls

def show_available_files(source_dir: Path) -> Dict[int, Path]:
    """Show available source files and return a mapping of selection numbers to file paths"""
    files = list(source_dir.glob('*.txt'))
    file_mapping = {}
    
    print(f'\n📁 Available source files in {source_dir}:')
    print('-' * 50)
    
    for i, file_path in enumerate(files, 1):
        # Get file size and line count
        try:
            size = os.path.getsize(file_path)
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                line_count = sum(1 for line in f if line.strip() and not line.strip().startswith('#'))
        except:
            size = 0
            line_count = 0
        
        print(f'{i:2d}. {file_path.name:<40} ({line_count:,} words, {size:,} bytes)')
        file_mapping[i] = file_path
    
    return file_mapping

def get_user_selection(file_mapping: Dict[int, Path]) -> list:
    """Get user selection of files to combine"""
    print(f'\n🔍 Select files to combine (enter numbers separated by spaces, or "all" for all files):')
    
    while True:
        try:
            selection = input('Selection: ').strip()
            
            if selection.lower() == 'all':
                return list(file_mapping.values())
            
            # Parse space-separated numbers
            selected_numbers = [int(x.strip()) for x in selection.split()]
            
            # Validate selection
            invalid_numbers = [num for num in selected_numbers if num not in file_mapping]
            if invalid_numbers:
                print(f'❌ Invalid selection numbers: {invalid_numbers}')
                print(f'   Please enter numbers between 1 and {len(file_mapping)}')
                continue
            
            selected_files = [file_mapping[num] for num in selected_numbers]
            return selected_files
            
        except ValueError:
            print('❌ Please enter valid numbers separated by spaces')
        except KeyboardInterrupt:
            print('\n\nOperation cancelled by user.')
            exit(1)

def combine_wordlists(selected_files: list, output_file: str = 'combined_sensitive_wordlist.txt'):
    """Combine selected wordlists into a single file"""
    print(f'\n🔄 Combining {len(selected_files)} selected files...')
    
    all_urls = set()
    file_counts = {}
    
    # Process each selected file
    for file_path in selected_files:
        print(f'  📥 Processing: {file_path.name}')
        urls = extract_urls_from_file(file_path)
        file_counts[file_path.name] = len(urls)
        all_urls.update(urls)
        print(f'    ✅ Found {len(urls):,} unique words')
    
    # Remove duplicates and sort
    unique_urls = sorted(all_urls)
    total_original = sum(file_counts.values())
    
    print(f'\n📊 Summary:')
    print(f'  Files processed: {len(selected_files)}')
    print(f'  Total words extracted: {total_original:,}')
    print(f'  Unique words after consolidation: {len(unique_urls):,}')
    print(f'  Duplicates removed: {total_original - len(unique_urls):,}')
    
    # Write combined wordlist
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('# Combined Sensitive Wordlist from Selected SecLists Files\n')
            f.write(f'# Generated: {__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n')
            f.write('# Selected files:\n')
            for filename, count in sorted(file_counts.items()):
                f.write(f'#   {filename}: {count:,} words\n')
            f.write(f'# Total original words: {total_original:,}\n')
            f.write(f'# Unique words after consolidation: {len(unique_urls):,}\n')
            f.write(f'# Duplicates removed: {total_original - len(unique_urls):,}\n\n')
            
            for url in unique_urls:
                f.write(f'{url}\n')
        
        print(f'\n✅ Combined wordlist saved to: {output_file}')
        print(f'   File size: {os.path.getsize(output_file):,} bytes')
        
        # Show breakdown
        print(f'\n📋 File breakdown:')
        for filename, count in sorted(file_counts.items()):
            print(f'   {filename}: {count:,} words')
            
    except Exception as e:
        print(f'❌ Error writing output file: {e}')

def main():
    """Main function"""
    print('🔐 Interactive Wordlist Combiner')
    print('=' * 50)
    
    # Check if we're in the right directory
    source_dir = Path('source')
    if not source_dir.exists():
        print(f'❌ Source directory not found: {source_dir}')
        print('   Please run this script from the SecList_Web directory')
        return
    
    # Show available files
    file_mapping = show_available_files(source_dir)
    
    if not file_mapping:
        print('❌ No source files found in the source directory')
        return
    
    # Get user selection
    selected_files = get_user_selection(file_mapping)
    
    if not selected_files:
        print('❌ No files selected')
        return
    
    # Confirm selection
    print(f'\n📋 Selected files:')
    for file_path in selected_files:
        print(f'   • {file_path.name}')
    
    confirm = input(f'\n🤔 Proceed with combining {len(selected_files)} files? (y/N): ').strip().lower()
    if confirm not in ['y', 'yes']:
        print('Operation cancelled.')
        return
    
    # Get output filename
    output_file = input(f'\n📝 Enter output filename (default: combined_sensitive_wordlist.txt): ').strip()
    if not output_file:
        output_file = 'combined_sensitive_wordlist.txt'
    
    # Combine wordlists
    combine_wordlists(selected_files, output_file)

if __name__ == "__main__":
    main()
