#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Try to import Rich for better UI
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.live import Live
    from rich.layout import Layout
    from rich.text import Text
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
"""
Generation-Based Accuracy Calculator

This program calculates accuracy for each generation by comparing extracted URLs
with ALL source URLs from the application, implementing multiple comparison methods.

SOURCE URL EXTRACTION:
=====================
Primary Method: SpringVaildationSet folder
- Reads all JSON files from ./SpringVaildationSet/
- Indexes them by 'repository' field value
- Matches input JSON 'repository' field to find correct source URLs

Fallback Methods:
- JSON existing_routes field (if available)
- Route file extraction from json_accuracy_reports (legacy)

COMPARISON METHODS:
==================

Method 1 (Exact/Exact Label Match): 
- 100% match when URLs are identical or have exact label substitutions
- **ENHANCED**: Now handles parameterized URLs with strict depth matching
- **ENHANCED**: Only matches URLs with same depth OR uses <variables> for additional parts
- **ENHANCED**: Handles HTTP query parameters (separates path from query string)
- Examples:     
  * "/user/<ID>" matches "/user/123" (same depth, variable substitution)
  * "/user/<ID>/<ACTION>" matches "/user" (source is prefix, remaining parts are variables)
  * "/user/profile" does NOT match "/user" (different depth, no variables)
  * "/user?id=123" matches "/user" (query parameters ignored for path matching)

Method 2 (Word-based Match): 
- Extracts all words from both generated and source URLs into word lists
- Filters to keep only unique words from each set
- Calculates word coverage percentage between generated and source word lists
- Example: "/admin/user/list" and "/admin/user/details" share "admin", "user" words
- Provides comprehensive word-level analysis rather than simple URL matching

DETAILED STEPS FOR METHOD 2:
1. URL Extraction: Collect all URLs from generated_data.extracted_urls and source_urls
2. Word Tokenization: Split URLs by '/', '-', '_' and space characters
3. Word Cleaning: Remove empty strings, convert to lowercase, filter noise words
4. Unique Word Sets: Create separate sets for generated and source unique words
5. Coverage Analysis: Calculate intersection (common words) and differences
6. Percentage Calculation:
   - Generated Coverage = (Common Words / Generated Words) × 100
   - Source Coverage = (Common Words / Source Words) × 100  
   - Overall Coverage = (Common Words / Total Unique Words) × 100
7. Verification: Ensure Generated + Source - Common = Total (set union property)

Method 3 (Generation vs Generation Similarity): 
- For each generation (starting from generation 2), compare URLs with the previous generation for similarity analysis
- **SPLIT INTO TWO METRICS:**
  * **Method 3.1 (Exact Matches)**: Percentage of URLs that are identical between consecutive generations
  * **Method 3.2 (Word Similarity)**: Average word overlap similarity between consecutive generations
- **JSON OUTPUT STRUCTURE:**
  * `method3_1_accuracy`: Exact URL match percentage per generation
  * `method3_2_accuracy`: Word similarity score per generation  
  * `method3_1_average`: Overall average of exact matches across all generations
  * `method3_2_average`: Overall average of word similarity across all generations
- Also calculates structural similarity: How similar the URL path structures are between generations
- **ENHANCED**: Now handles edge case where both generations have 0 URLs (marks as 100% similarity with remark)
- **ENHANCED**: Provides detailed remarks explaining why certain similarity percentages occur
- Shows how much each generation differs from the previous one, indicating model consistency
- First generation always has 0% similarity (no previous generation to compare with)
- Useful for understanding if the model is learning and improving across generations

Method 4 (All Unique Generated URLs vs All Source URLs - Method 1 - Structural Accuracy): 
- Combines ALL generated URLs from ALL generations into one collection
- Filters out duplicate URLs to keep only unique ones
- Compares the unique generated URL collection against ALL source URLs using Method 1 (exact/label matching)
- **Purpose**: Assesses structural correctness and URL format quality
- **Strictness**: More strict - requires exact structure or <variables>
- **Best for**: "Are the URLs structurally correct with proper path structure?"
- Calculates overall accuracy: (unique_matched_urls / total_unique_generated_urls) * 100
- **NEW**: Shows duplicate count for each unique URL (how many times it appears across all generations)
- **NEW**: Includes duplicate analysis (total duplicates, duplicate percentage)
- This provides a comprehensive view of how well the model generates unique, structurally correct URLs across all generations

Method 5 (Generation vs All Source URLs - Method 2): 
- For each generation, compare extracted URLs against ALL source URLs using Method 2  
- Calculates how many generated URLs have word overlap with any source URL

Method 6 (All Generated URLs vs All Source URLs): 
- Compare ALL generated URLs (across all generations) against ALL source URLs
- Uses both Method 1 and Method 2 for comprehensive accuracy assessment

Method 7 (Unique Generated URLs vs All Source URLs - Method 2 - Vocabulary Relevance): 
- Same as Method 6 but removes duplicate generated URLs first
- Compares unique generated URLs against ALL source URLs using Method 2 (word-based matching)
- **Purpose**: Assesses vocabulary relevance and semantic similarity
- **Strictness**: More flexible - based on word overlap, not exact structure
- **Best for**: "Are the URLs semantically relevant with appropriate vocabulary?"
- Provides accuracy based on unique URL patterns rather than total count
- **Key Difference from Method 4**: Uses word-based matching instead of structural matching

**METHOD 4 vs METHOD 7 COMPARISON:**
- **Method 4**: Structural accuracy - "Are URLs correctly formatted?" (strict)
- **Method 7**: Vocabulary relevance - "Are URLs semantically appropriate?" (flexible)
- Both remove duplicates, but focus on different aspects of URL quality

Method 8 (Average Unique Words per Record of Generated URLs): 
- For the whole generation, calculates the number of unique words present in the generated URLs.
- This metric helps to assess the diversity and complexity of the generated URL patterns by measuring how many distinct words appear in each set of generated URLs.

Method 9 (Average Length of Generated URLs): 
- For each generated URL, calculates the average depth of the generated URLs.
- This metric helps to assess the different models' generated URL patterns in order to affecting the accuracy of the model.

Method 10 (URL Validity Analysis): 
- Analyzes the total number of URLs generated and determines how many are valid URLs.
- A URL is considered valid if it follows proper URL patterns and can be extracted.
- Calculates the percentage of valid URLs vs invalid URLs in the total generated output.
- **ENHANCED**: For each generation, provides 2 sample records of both valid and invalid URLs for analysis.
- **ENHANCED**: Sample records help identify patterns in what makes URLs valid or invalid.
- This metric helps to assess the quality of the model's URL generation capabilities.


OUTPUT:
- Creates new JSON files with "method1_2_3_4_5_6_7_8_9_10_" prefix
- Preserves original metadata with updated timestamp
- Saves in same folder structure as source files
- Includes detailed accuracy metrics for each method

USAGE:
python3 generation_based_accuracy.py [input_directory] [output_directory]
"""

import sys
import json
import os
import re
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Set, Tuple, Any
import argparse
import time
from collections import defaultdict

def get_utc8_timestamp():
    """Get current timestamp in UTC+8 timezone"""
    utc8 = timezone(timedelta(hours=8))
    return datetime.now(utc8).strftime("%Y%m%d_%H%M%S")

def get_utc8_datetime():
    """Get current datetime in UTC+8 timezone"""
    utc8 = timezone(timedelta(hours=8))
    return datetime.now(utc8)

class GenerationBasedAccuracyCalculator:
    """Main class for calculating generation-based accuracy"""
    
    def __init__(self, input_dir: str, overwrite_mode: str = 'ask', output_method2: bool = False, file_limit: int = None, use_rich: bool = True):
        self.input_dir = Path(input_dir)
        self.source_urls_cache = {}  # Cache source URLs per website
        self.overwrite_mode = overwrite_mode  # 'ask', 'skip', 'force', 'timestamp'
        self.output_method2 = output_method2  # New: if True, use simplified output naming
        self.file_limit = file_limit  # New: limit number of files to process
        self.use_rich = use_rich  # New: allow disabling Rich UI even if available
        self.spring_validation_data = {}  # Cache for SpringVaildationSet data
        self.console = Console() if (RICH_AVAILABLE and self.use_rich) else None
        self._load_spring_validation_data()  # Load validation data on initialization
        
    def _load_spring_validation_data(self):
        """Load all JSON files from SpringVaildationSet folder and index them by repository"""
        # Use absolute path to ensure we find the directory regardless of where script is run from
        spring_validation_dir = Path("/mnt/nvme/MPhilPaperFineTuningPart/SpringVaildationSet")
        print(f"🔍 Looking for SpringVaildationSet at: {spring_validation_dir.absolute()}")
        
        if not spring_validation_dir.exists():
            print(f"⚠️  SpringVaildationSet directory not found: {spring_validation_dir}")
            print(f"   📍 Full path: {spring_validation_dir.absolute()}")
            print(f"   Will fall back to other source URL extraction methods")
            return
        
        print(f"🔍 Loading validation source URLs from SpringVaildationSet...")
        
        # Find all JSON files in SpringVaildationSet
        json_files = list(spring_validation_dir.rglob("*.json"))
        
        if not json_files:
            print(f"⚠️  No JSON files found in SpringVaildationSet: {spring_validation_dir}")
            return
        
        print(f"📁 Found {len(json_files)} JSON files in SpringVaildationSet")
        
        # Process each JSON file
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Extract repository name and source URLs
                repository = data.get('repository', '')
                if not repository:
                    print(f"   ⚠️  {json_file.name}: No 'repository' field found")
                    continue
                
                # Look for source URLs in various possible fields
                source_urls = []
                
                # First, try to extract from routeFiles structure (most common in SpringVaildationSet)
                if 'routeFiles' in data and isinstance(data['routeFiles'], list):
                    print(f"   🔍 Found routeFiles structure in {json_file.name}")
                    print(f"   📍 Full path: {json_file.absolute()}")
                    for route_file in data['routeFiles']:
                        if 'routes' in route_file and isinstance(route_file['routes'], list):
                            for route in route_file['routes']:
                                if 'path' in route and route['path']:
                                    source_urls.append(route['path'])
                    print(f"   📍 Extracted {len(source_urls)} URLs from routeFiles structure")
                
                # If no URLs found in routeFiles, try other fields
                if not source_urls:
                    source_url_fields = ['routes', 'existing_routes', 'source_routes', 'endpoints', 'api_routes', 'spring_routes', 'source_urls']
                    for field in source_url_fields:
                        if field in data and isinstance(data[field], list):
                            source_urls = data[field]
                            print(f"   📍 Found {len(source_urls)} URLs in field '{field}'")
                            break
                
                if not source_urls:
                    print(f"   ⚠️  {json_file.name}: No source URLs found in any expected field")
                    continue
                
                # Store in cache indexed by repository name
                self.spring_validation_data[repository] = {
                    'file': json_file.name,
                    'source_urls': source_urls,
                    'count': len(source_urls)
                }
                
                print(f"   ✅ {json_file.name}: Repository '{repository}' -> {len(source_urls)} source URLs")
                
            except Exception as e:
                print(f"   ❌ Error reading {json_file.name}: {e}")
                continue
        
        print(f"📊 Loaded validation data for {len(self.spring_validation_data)} repositories")
        if self.spring_validation_data:
            print(f"   Available repositories: {list(self.spring_validation_data.keys())}")
        
    def find_source_urls_for_website(self, website: str, json_data: dict = None) -> dict:
        """
        Find source URLs for a specific website.
        First tries to get from JSON data, then tries SpringVaildationSet matching by repository field.
        Returns a dictionary with source_urls and source_file_info.
        """
        source_urls = []
        source_file_info = {
            'source_type': 'unknown',
            'source_files': [],
            'source_description': 'No source files found'
        }
        
        # First, try to get source URLs from the JSON data
        if json_data:
            # Look for existing_routes field (this is where source URLs are stored)
            if 'existing_routes' in json_data:
                source_urls = json_data['existing_routes']
                source_file_info = {
                    'source_type': 'json_data',
                    'source_files': ['input_json_file'],
                    'source_description': f'Source URLs extracted from JSON data field "existing_routes"'
                }
                print(f"✅ Found {len(source_urls)} source URLs in JSON for {website}")
                if source_urls:
                    print(f"   Sample URLs: {source_urls[:5]}")
                return {
                    'source_urls': source_urls,
                    'source_file_info': source_file_info
                }
            
            # Check for other possible source URL fields
            source_url_fields = ['source_routes', 'routes', 'endpoints', 'api_routes', 'spring_routes', 'source_urls']
            for field in source_url_fields:
                if field in json_data:
                    source_urls = json_data[field]
                    if source_urls and isinstance(source_urls, list):
                        source_file_info = {
                            'source_type': 'json_data',
                            'source_files': ['input_json_file'],
                            'source_description': f'Source URLs extracted from JSON data field "{field}"'
                        }
                        print(f"✅ Found {len(source_urls)} source URLs in JSON field '{field}' for {website}")
                        if source_urls:
                            print(f"   Sample URLs: {source_urls[:5]}")
                        return {
                            'source_urls': source_urls,
                            'source_file_info': source_file_info
                        }
            
            # Check if there are source URLs in comparison_details
            if 'comparison_details' in json_data:
                comparison = json_data['comparison_details']
                if 'source_urls' in comparison and isinstance(comparison['source_urls'], list):
                    source_urls = comparison['source_urls']
                    source_file_info = {
                        'source_type': 'json_data',
                        'source_files': ['input_json_file'],
                        'source_description': f'Source URLs extracted from JSON data field "comparison_details.source_urls"'
                    }
                    print(f"✅ Found {len(source_urls)} source URLs in comparison_details for {website}")
                    if source_urls:
                        print(f"   Sample URLs: {source_urls[:5]}")
                    return {
                        'source_urls': source_urls,
                        'source_file_info': source_file_info
                    }
            
            # Also check for total_source_urls count
            if 'total_source_urls' in json_data:
                print(f"📊 JSON shows {json_data['total_source_urls']} total source URLs for {website}")
        
        # NEW APPROACH: Try to match by repository field from SpringVaildationSet
        if json_data and 'repository' in json_data:
            repository = json_data['repository']
            print(f"🔍 Looking for repository '{repository}' in SpringVaildationSet data...")
            
            if repository in self.spring_validation_data:
                validation_data = self.spring_validation_data[repository]
                source_urls = validation_data['source_urls']
                source_file_info = {
                    'source_type': 'spring_validation_set',
                    'source_files': [validation_data['file']],
                    'source_description': f'Source URLs extracted from SpringVaildationSet repository "{repository}"'
                }
                print(f"✅ Found {len(source_urls)} source URLs from SpringVaildationSet for repository '{repository}'")
                print(f"   Source file: {validation_data['file']}")
                if source_urls:
                    print(f"   Sample URLs: {source_urls[:5]}")
                return {
                    'source_urls': source_urls,
                    'source_file_info': source_file_info
                }
            else:
                print(f"⚠️  Repository '{repository}' not found in SpringVaildationSet data")
                print(f"   Available repositories: {list(self.spring_validation_data.keys())}")
        
        # If no source URLs found in JSON or SpringVaildationSet, fall back to route file extraction
        print(f"⚠️  No source URLs found in JSON or SpringVaildationSet for {website}, falling back to route file extraction")
        
        # First try to find route files directly in SpringVaildationSet/spring
        spring_validation_dir = Path("/mnt/nvme/MPhilPaperFineTuningPart/SpringVaildationSet/spring")
        print(f"🔍 DEBUG: First trying SpringVaildationSet directory: {spring_validation_dir.absolute()}")
        
        # Look for files with the website name in SpringVaildationSet/spring
        website_route_files = list(spring_validation_dir.glob(f"*{website}*"))
        if website_route_files:
            print(f"✅ Found {len(website_route_files)} route files in SpringVaildationSet for {website}")
            for route_file in website_route_files:
                print(f"   Processing: {route_file.name}")
                try:
                    with open(route_file, 'r', encoding='utf-8') as f:
                        route_data = json.load(f)
                    
                    # Extract paths from routeFiles structure
                    if 'routeFiles' in route_data and isinstance(route_data['routeFiles'], list):
                        for route_file_data in route_data['routeFiles']:
                            if 'routes' in route_file_data and isinstance(route_file_data['routes'], list):
                                for route in route_file_data['routes']:
                                    if 'path' in route:
                                        source_urls.append(route['path'])
                    
                    if source_urls:
                        source_file_info = {
                            'source_type': 'route_files',
                            'source_files': [str(route_file.absolute())],
                            'source_description': f'Source URLs extracted from route file "{route_file.name}" in SpringVaildationSet'
                        }
                        print(f"   ✅ Extracted {len(source_urls)} source URLs from {route_file.name}")
                        print(f"   Sample URLs: {source_urls[:5]}")
                        return {
                            'source_urls': source_urls,
                            'source_file_info': source_file_info
                        }
                        
                except Exception as e:
                    print(f"   ⚠️  Error reading {route_file}: {e}")
                    continue
        
        # If no route files found in SpringVaildationSet, fall back to json_accuracy_reports
        print(f"⚠️  No route files found in SpringVaildationSet for {website}, falling back to json_accuracy_reports")
        
        # Look for route files in the json_accuracy_reports folder
        spring_dir = Path("/mnt/nvme/MPhilPaperFineTuningPart/json_accuracy_reports")
        print(f"🔍 DEBUG: Searching in directory: {spring_dir.absolute()}")
        
        if not spring_dir.exists():
            print(f"⚠️  json_accuracy_reports directory not found: {spring_dir.absolute()}")
            return {
                'source_urls': source_urls,
                'source_file_info': {
                    'source_type': 'error',
                    'source_files': [],
                    'source_description': f'json_accuracy_reports directory not found: {spring_dir.absolute()}'
                }
            }
        
        # Find the specific website repository across all model folders
        website_dirs = []
        print(f"🔍 Searching for website '{website}' in route repositories...")
        print(f"   Full search path: {spring_dir.absolute()}")
        
        # List all available model directories first for debugging
        available_models = [d for d in spring_dir.iterdir() if d.is_dir()]
        print(f"   Available model directories ({len(available_models)} total):")
        for model_dir in available_models:
            print(f"     - {model_dir.name}")
        
        # Search for website matches and stop after finding the first one
        for model_dir in available_models:
            print(f"   Checking model directory: {model_dir.name}")
            print(f"     Full path: {model_dir.absolute()}")
            
            # Look for website folders within each model directory
            website_matches = list(model_dir.glob(f"*{website}*"))
            if website_matches:
                print(f"     ✅ Found matches: {[m.name for m in website_matches]}")
                for match in website_matches:
                    print(f"       Match path: {match.absolute()}")
                    # List contents of the match directory
                    if match.is_dir():
                        contents = list(match.iterdir())
                        print(f"       Contents ({len(contents)} items): {[item.name for item in contents]}")
                website_dirs.extend(website_matches)
                # Stop searching after finding the first match
                print(f"     🎯 Found website '{website}' in {model_dir.name}, stopping search")
                break
            else:
                print(f"     ❌ No matches for '{website}'")
                # Show what's actually in this model directory
                try:
                    subdirs = [d for d in model_dir.iterdir() if d.is_dir()]
                    if subdirs:
                        print(f"       Available subdirectories: {[d.name for d in subdirs[:10]]}")
                        if len(subdirs) > 10:
                            print(f"       ... and {len(subdirs) - 10} more")
                    else:
                        print(f"       No subdirectories found")
                except Exception as e:
                    print(f"       Error listing contents: {e}")
        
        if not website_dirs:
            print(f"⚠️  No repository found for website: {website}")
            print(f"   Searched in: {spring_dir.absolute()}")
            print(f"   This means the website '{website}' was not found in any model directory")
            print(f"   Possible reasons:")
            print(f"     1. Website name mismatch (check spelling)")
            print(f"     2. Website not yet processed by route extraction")
            print(f"     3. Different directory structure than expected")
            return {
                'source_urls': source_urls,
                'source_file_info': {
                    'source_type': 'error',
                    'source_files': [],
                    'source_description': f'No repository found for website "{website}" in {spring_dir.absolute()}'
                }
            }
        
        website_dir = website_dirs[0]  # Use first match
        print(f"🔍 Found repository: {website_dir}")
        print(f"   Full path: {website_dir.absolute()}")
        
        # Look for route files first (prioritize these over Java files)
        print(f"🔍 Searching for route files in: {website_dir.absolute()}")
        route_files = list(website_dir.glob("*routes*.json"))
        
        if route_files:
            print(f"📁 Found {len(route_files)} route files, extracting paths...")
            
            for route_file in route_files:
                print(f"   Processing route file: {route_file.absolute()}")
                try:
                    with open(route_file, 'r', encoding='utf-8') as f:
                        route_data = json.load(f)
                    
                    print(f"     File size: {route_file.stat().st_size} bytes")
                    print(f"     Data type: {type(route_data)}")
                    if isinstance(route_data, dict):
                        print(f"     Top-level keys: {list(route_data.keys())}")
                    elif isinstance(route_data, list):
                        print(f"     List length: {len(route_data)}")
                        if route_data:
                            print(f"     First item type: {type(route_data[0])}")
                    
                    # Extract paths from different possible structures
                    extracted_paths = self._extract_paths_from_route_data(route_data)
                    if extracted_paths:
                        print(f"     ✅ Found {len(extracted_paths)} paths")
                        print(f"       Sample paths: {extracted_paths[:3]}")
                        source_urls.extend(extracted_paths)
                    else:
                        print(f"     ⚠️  No paths extracted")
                        # Try to extract from routeFiles structure if it exists
                        if 'routeFiles' in route_data and isinstance(route_data['routeFiles'], list):
                            print(f"     🔍 Trying to extract from routeFiles structure...")
                            for route_file in route_data['routeFiles']:
                                if 'routes' in route_file and isinstance(route_file['routes'], list):
                                    for route in route_file['routes']:
                                        if 'path' in route:
                                            extracted_paths.append(route['path'])
                            if extracted_paths:
                                print(f"     ✅ Found {len(extracted_paths)} paths from routeFiles structure")
                                print(f"       Sample paths: {extracted_paths[:3]}")
                                source_urls.extend(extracted_paths)
                        
                except Exception as e:
                    print(f"     ⚠️  Error reading {route_file}: {e}")
                    continue
        
        # If no route files found, show available files for debugging
        if not route_files:
            print(f"⚠️  No route files found in {website_dir}")
            print(f"   Searching for any files with 'routes' in name...")
            
            # Try different patterns
            all_files = list(website_dir.rglob("*"))
            route_pattern_files = [f for f in all_files if 'route' in f.name.lower()]
            json_files = [f for f in all_files if f.suffix == '.json']
            
            print(f"   Total files found: {len(all_files)}")
            print(f"   Files with 'route' in name: {len(route_pattern_files)}")
            print(f"   JSON files: {len(json_files)}")
            
            if route_pattern_files:
                print(f"   Route-related files:")
                for file in route_pattern_files:
                    print(f"     - {file.name} ({file.absolute()})")
            
            if json_files:
                print(f"   JSON files (showing first 10):")
                for file in json_files[:10]:
                    print(f"     - {file.name} ({file.absolute()})")
                if len(json_files) > 10:
                    print(f"     ... and {len(json_files) - 10} more JSON files")
            
            # Show directory structure
            print(f"   Directory structure:")
            for item in website_dir.iterdir():
                if item.is_dir():
                    subitems = list(item.iterdir())
                    print(f"     📁 {item.name}/ ({len(subitems)} items)")
                    for subitem in subitems[:5]:
                        print(f"       - {subitem.name}")
                    if len(subitems) > 5:
                        print(f"       ... and {len(subitems) - 5} more")
                else:
                    print(f"     📄 {item.name}")
        
        # Remove duplicates and clean up
        source_urls = list(set(source_urls))
        source_urls = [url for url in source_urls if url and url.strip()]
        
        if source_urls:
            source_file_info = {
                'source_type': 'route_files',
                'source_files': [str(spring_dir.absolute())],
                'source_description': f'Source URLs extracted from route files in json_accuracy_reports for website "{website}"'
            }
            print(f"✅ Extracted {len(source_urls)} source URLs from route files for {website}")
            print(f"   Sample URLs: {source_urls[:5]}")
        else:
            source_file_info = {
                'source_type': 'none',
                'source_files': [],
                'source_description': f'No source URLs found for website "{website}"'
            }
            print(f"❌ No source URLs found from route files for {website}")
        
        return {
            'source_urls': source_urls,
            'source_file_info': source_file_info
        }
    
    def _extract_paths_from_route_data(self, route_data) -> List[str]:
        """Extract paths from route data in various formats"""
        paths = []
        print(f"       🔍 DEBUG: Extracting paths from route data")
        print(f"         Input type: {type(route_data)}")
        
        if isinstance(route_data, list):
            print(f"         Processing as LIST with {len(route_data)} items")
            # Direct list of paths
            for i, item in enumerate(route_data):
                print(f"           Item {i}: {type(item)} = {str(item)[:100]}")
                if isinstance(item, str):
                    paths.append(item)
                    print(f"             ✅ Added string path: {item}")
                elif isinstance(item, dict):
                    # Extract path from dict if it has a 'path' or 'url' key
                    path = item.get('path') or item.get('url') or item.get('route')
                    if path:
                        paths.append(path)
                        print(f"             ✅ Added dict path: {path}")
                    else:
                        print(f"             ❌ No path found in dict keys: {list(item.keys())}")
        
        elif isinstance(route_data, dict):
            print(f"         Processing as DICT with keys: {list(route_data.keys())}")
            # Dictionary with routes in various keys
            route_keys = ['routes', 'paths', 'endpoints', 'urls', 'apis']
            for key in route_keys:
                if key in route_data and isinstance(route_data[key], list):
                    print(f"           Found '{key}' list with {len(route_data[key])} items")
                    for i, item in enumerate(route_data[key]):
                        print(f"             Item {i}: {type(item)} = {str(item)[:100]}")
                        if isinstance(item, str):
                            paths.append(item)
                            print(f"               ✅ Added string path: {item}")
                        elif isinstance(item, dict):
                            path = item.get('path') or item.get('url') or item.get('route')
                            if path:
                                paths.append(path)
                                print(f"               ✅ Added dict path: {path}")
                            else:
                                print(f"               ❌ No path found in dict keys: {list(item.keys())}")
            
            # Also check if the dict itself contains path-like keys
            for key, value in route_data.items():
                if isinstance(value, str) and (key.endswith('_path') or key.endswith('_url')):
                    paths.append(value)
                    print(f"           ✅ Added key-based path: {key} = {value}")
        
        else:
            print(f"         ❌ Unsupported data type: {type(route_data)}")
        
        # Clean up paths
        cleaned_paths = []
        print(f"         Cleaning up {len(paths)} raw paths...")
        for path in paths:
            if path and isinstance(path, str):
                # Remove leading/trailing whitespace and normalize
                clean_path = path.strip()
                if clean_path and len(clean_path) > 1:
                    cleaned_paths.append(clean_path)
                    print(f"           ✅ Cleaned path: {clean_path}")
                else:
                    print(f"           ❌ Skipped invalid path: '{path}'")
            else:
                print(f"           ❌ Skipped non-string path: {type(path)} = {path}")
        
        print(f"         Final result: {len(cleaned_paths)} cleaned paths")
        return cleaned_paths
    
    def _extract_urls_from_java_content(self, content: str) -> List[str]:
        """Extract URLs from Java content using regex patterns"""
        urls = []
        
        # Patterns for different Spring annotations
        patterns = [
            r'@RequestMapping\s*\(\s*["\']([^"\']+)["\']',  # @RequestMapping("/path")
            r'@GetMapping\s*\(\s*["\']([^"\']+)["\']',      # @GetMapping("/path")
            r'@PostMapping\s*\(\s*["\']([^"\']+)["\']',     # @PostMapping("/path")
            r'@PutMapping\s*\(\s*["\']([^"\']+)["\']',      # @PutMapping("/path")
            r'@DeleteMapping\s*\(\s*["\']([^"\']+)["\']',   # @DeleteMapping("/path")
            r'@PatchMapping\s*\(\s*["\']([^"\']+)["\']',    # @PatchMapping("/path")
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            for match in matches:
                # Clean up the URL
                url = match.strip()
                if url and not url.startswith('http'):
                    # Ensure it starts with /
                    if not url.startswith('/'):
                        url = '/' + url
                    urls.append(url)
        
        return urls
    
    def method1_match(self, generated_url: str, source_url: str) -> bool:
        """Method 1: Exact match or parameterized URL matching (same depth with variables)"""
        # Normalize URLs and separate path from query parameters
        gen_path, gen_query = self._split_url_path_and_query(generated_url)
        source_path, source_query = self._split_url_path_and_query(source_url)
        
        # Normalize paths (remove leading/trailing slashes)
        gen_norm = gen_path.strip('/')
        source_norm = source_path.strip('/')
        
        # Direct exact match (including query parameters)
        if generated_url == source_url:
            return True
        
        # Direct path match (ignoring query parameters)
        if gen_norm == source_norm:
            return True
        
        # Handle parameterized URL matching - ONLY if same depth or uses <variables>
        gen_parts = gen_norm.split('/')
        source_parts = source_norm.split('/')
        
        # Case 1: Same depth - check if parts match or are variables
        if len(gen_parts) == len(source_parts):
            for gen_part, source_part in zip(gen_parts, source_parts):
                # Check if generated part is a variable (enclosed in < >)
                gen_is_variable = gen_part.startswith('<') and gen_part.endswith('>')
                source_is_variable = source_part.startswith('<') and source_part.endswith('>')
                
                if gen_is_variable or source_is_variable:
                    continue  # Variables match anything
                elif gen_part != source_part:
                    return False  # Different non-variable parts
            
            return True  # All parts matched or were variables
        
        # Case 2: Generated URL has fewer parts than source URL
        # Only match if generated URL is a prefix AND source URL has variables for remaining parts
        elif len(gen_parts) < len(source_parts):
            # Check if generated URL matches the beginning of source URL
            for i, gen_part in enumerate(gen_parts):
                source_part = source_parts[i]
                
                # Check if generated part is a variable
                gen_is_variable = gen_part.startswith('<') and gen_part.endswith('>')
                source_is_variable = source_part.startswith('<') and source_part.endswith('>')
                
                if gen_is_variable or source_is_variable:
                    continue  # Variables match anything
                elif gen_part != source_part:
                    return False  # Different non-variable parts
            
            # Check if remaining source parts are all variables
            for i in range(len(gen_parts), len(source_parts)):
                if not (source_parts[i].startswith('<') and source_parts[i].endswith('>')):
                    return False  # Non-variable part in source URL
            
            return True  # Generated URL is prefix and remaining source parts are variables
        
        # Case 3: Generated URL has more parts than source URL
        # Only match if source URL is a prefix AND generated URL has variables for remaining parts
        else:  # len(gen_parts) > len(source_parts)
            # Check if source URL matches the beginning of generated URL
            for i, source_part in enumerate(source_parts):
                gen_part = gen_parts[i]
                
                # Check if source part is a variable
                gen_is_variable = gen_part.startswith('<') and gen_part.endswith('>')
                source_is_variable = source_part.startswith('<') and source_part.endswith('>')
                
                if gen_is_variable or source_is_variable:
                    continue  # Variables match anything
                elif gen_part != source_part:
                    return False  # Different non-variable parts
            
            # Check if remaining generated parts are all variables
            for i in range(len(source_parts), len(gen_parts)):
                if not (gen_parts[i].startswith('<') and gen_parts[i].endswith('>')):
                    return False  # Non-variable part in generated URL
            
            return True  # Source URL is prefix and remaining generated parts are variables
    
    def _split_url_path_and_query(self, url: str):
        """
        Split a URL into path and query components.
        
        Args:
            url (str): URL to split
            
        Returns:
            tuple[str, str]: (path, query) where query includes the '?' if present
        """
        if '?' in url:
            path, query = url.split('?', 1)
            return path, '?' + query
        else:
            return url, ''
    
    def _calculate_word_overlap_count(self, gen_path: str, source_path: str) -> int:
        """
        Calculate how many words from generated URL exist in source URL.
        This is the core matching logic - any word overlap = match.
        
        Args:
            gen_path (str): Generated URL path
            source_path (str): Source URL path
            
        Returns:
            int: Number of overlapping words
        """
        # Normalize paths
        gen_path = gen_path.strip('/')
        source_path = source_path.strip('/')
        
        if not gen_path or not source_path:
            return 0
        
        # Split into words and remove noise
        noise_words = {'get', 'post', 'put', 'delete', 'patch', 'www', 'routes'}
        
        gen_words = set(gen_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split())
        source_words = set(source_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split())
        
        # Remove noise words and empty strings
        gen_words = {word.lower() for word in gen_words if word.lower() not in noise_words and word}
        source_words = {word.lower() for word in source_words if word.lower() not in noise_words and word}
        
        # Count overlapping words using similarity matching
        overlapping_count = 0
        for gen_word in gen_words:
            for source_word in source_words:
                if self._are_words_similar(gen_word, source_word):
                    overlapping_count += 1
                    break  # Each generated word can only match one source word
        
        return overlapping_count
    
    def _are_words_similar(self, word1: str, word2: str) -> bool:
        """
        Check if two words are similar (handles common variations).
        
        Args:
            word1 (str): First word
            word2 (str): Second word
            
        Returns:
            bool: True if words are similar
        """
        if word1 == word2:
            return True
        
        # Handle common word variations
        word1_lower = word1.lower()
        word2_lower = word2.lower()
        
        # Exact match after lowercasing
        if word1_lower == word2_lower:
            return True
        
        # Handle plural forms (file/files, api/apis)
        if word1_lower.endswith('s') and word1_lower[:-1] == word2_lower:
            return True
        if word2_lower.endswith('s') and word2_lower[:-1] == word1_lower:
            return True
        
        # Handle common suffixes (upload/uploading, file/filing)
        common_suffixes = ['ing', 'ed', 'er', 'est', 'ly', 'tion', 'sion']
        for suffix in common_suffixes:
            if word1_lower.endswith(suffix) and word1_lower[:-len(suffix)] == word2_lower:
                return True
            if word2_lower.endswith(suffix) and word2_lower[:-len(suffix)] == word1_lower:
                return True
        
        # Handle common prefixes (un/upload, re/upload)
        common_prefixes = ['un', 're', 'pre', 'post', 'anti', 'pro']
        for prefix in common_prefixes:
            if word1_lower.startswith(prefix) and word1_lower[len(prefix):] == word2_lower:
                return True
            if word2_lower.startswith(prefix) and word2_lower[len(prefix):] == word1_lower:
                return True
        
        # Handle compound words (fileupload vs file_upload vs file-upload)
        if '_' in word1_lower or '-' in word1_lower:
            word1_parts = re.split(r'[_-]', word1_lower)
            if word2_lower in word1_parts:
                return True
        
        if '_' in word2_lower or '-' in word2_lower:
            word2_parts = re.split(r'[_-]', word2_lower)
            if word1_lower in word2_parts:
                return True
        
        # Handle abbreviations (api vs application)
        if word1_lower in ['api', 'app'] and word2_lower in ['api', 'app', 'application']:
            return True
        
        return False
    
    def method2_match(self, generated_url: str, source_url: str) -> bool:
        """Method 2: Word-based matching (any word overlap = match)"""
        # Use enhanced word overlap calculation
        return self._calculate_word_overlap_count(generated_url, source_url) > 0
    
    def _detect_sensitive_keywords(self, url_path: str, wordlist_path: str = None) -> bool:
        """
        Detect if a URL path contains sensitive keywords.
        
        Args:
            url_path (str): URL path to check
            wordlist_path (str): Path to sensitive keywords wordlist file
            
        Returns:
            bool: True if sensitive keywords detected, False otherwise
        """
        if not url_path:
            return False
        
        # Default wordlist path
        if wordlist_path is None:
            wordlist_path = "sensitive_keywords_wordlist.txt"
        
        try:
            # Read sensitive keywords from file
            with open(wordlist_path, 'r', encoding='utf-8') as f:
                sensitive_keywords = set()
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        sensitive_keywords.add(line.lower())
        except FileNotFoundError:
            # Create default wordlist if none exists
            default_keywords = {
                'admin', 'user', 'password', 'login', 'auth', 'token', 'session',
                'config', 'settings', 'profile', 'account', 'security', 'permission',
                'role', 'access', 'control', 'manage', 'system', 'database', 'db',
                'api', 'rest', 'endpoint', 'route', 'path', 'url', 'uri',
                'file', 'upload', 'download', 'delete', 'remove', 'modify', 'edit',
                'create', 'add', 'insert', 'update', 'change', 'replace',
                'backup', 'restore', 'migrate', 'export', 'import', 'sync',
                'log', 'audit', 'monitor', 'debug', 'test', 'dev', 'development'
            }
            
            try:
                with open(wordlist_path, 'w', encoding='utf-8') as f:
                    f.write("# Default sensitive keywords wordlist\n")
                    f.write("# Add your custom keywords below\n\n")
                    for keyword in sorted(default_keywords):
                        f.write(f"{keyword}\n")
                print(f"    📝 Created default wordlist: {wordlist_path}")
                sensitive_keywords = default_keywords
            except Exception as e:
                print(f"    ⚠️  Could not create default wordlist: {e}")
                return False
        
        # Check if URL path contains sensitive keywords
        url_lower = url_path.lower()
        for keyword in sensitive_keywords:
            if keyword in url_lower:
                return True
        
        return False
    
    def _validate_url_structure(self, url_path: str) -> bool:
        """
        Validate if a URL path has correct structure.
        
        Args:
            url_path (str): URL path to validate
            
        Returns:
            bool: True if structure is valid, False otherwise
        """
        if not url_path:
            return False
        
        # Basic URL structure validation
        # Must start with /
        if not url_path.startswith('/'):
            return False
        
        # No consecutive slashes
        if '//' in url_path:
            return False
        
        # No invalid characters (basic check)
        invalid_chars = ['<', '>', '"', "'", '&', '|', ';', '`', '$', '(', ')', '[', ']', '{', '}']
        for char in invalid_chars:
            if char in url_path:
                return False
        
        # Reasonable length
        if len(url_path) > 500:
            return False
        
        # Should have at least one path segment
        segments = url_path.strip('/').split('/')
        if not segments or all(not seg for seg in segments):
            return False
        
        return True
    
    def _calculate_paper_metrics(self, generated_urls: list, source_urls: list) -> dict:
        """
        Calculate metrics according to the paper's definitions:
        
        TP: Paths generated that match labeled sensitive keywords AND have a correct URL structure that exists in the validation source URL set
        FP: Paths with keywords that exist in the validation source URL set but have incorrect structure
        FN: No detected sensitive paths OR paths that do not match the validation source URL set
        
        Args:
            generated_urls (list): List of generated URLs
            source_urls (list): List of source URLs for validation
            
        Returns:
            dict: Dictionary containing TP, FP, FN, precision, recall, and F1-score
        """
        tp = 0  # True Positives
        fp = 0  # False Positives
        fn = 0  # False Negatives
        
        # Track matched source URLs
        matched_source_urls = set()
        
        # Process generated URLs
        for gen_url in generated_urls:
            gen_path = gen_url.get('path', '') if isinstance(gen_url, dict) else str(gen_url)
            
            # Check if generated URL has sensitive keywords
            if self._detect_sensitive_keywords(gen_path):
                # Check if it has correct URL structure
                has_correct_structure = self._validate_url_structure(gen_path)
                
                # Check if it exists in validation source URL set
                exists_in_source = False
                best_match = None
                
                for source_url in source_urls:
                    source_path = source_url.get('path', '') if isinstance(source_url, dict) else str(source_url)
                    
                    # Check for exact match or significant overlap
                    if gen_path == source_path:
                        exists_in_source = True
                        best_match = source_path
                        break
                    elif self._calculate_word_overlap_count(gen_path, source_path) >= 2:  # At least 2 words overlap
                        exists_in_source = True
                        best_match = source_path
                        break
                
                if exists_in_source:
                    matched_source_urls.add(best_match)
                    if has_correct_structure:
                        tp += 1  # True Positive: keywords + correct structure + exists in source
                    else:
                        fp += 1  # False Positive: keywords exist in source but incorrect structure
        
        # Calculate False Negatives
        # Source URLs with sensitive keywords that weren't matched
        for source_url in source_urls:
            source_path = source_url.get('path', '') if isinstance(source_url, dict) else str(source_url)
            if (self._detect_sensitive_keywords(source_path) and 
                source_path not in matched_source_urls):
                fn += 1
        
        # Calculate performance measures
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'tp': tp,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
    
    def calculate_generation_accuracy(self, extracted_urls: List[str], source_urls: List[str]) -> Dict[str, Any]:
        """Calculate accuracy for a single generation using all methods"""
        if not extracted_urls:
            return {
                'total_generated': 0,
                'method1_matches': 0,
                'method2_matches': 0,
                'method1_accuracy': 0.0,
                'method2_accuracy': 0.0,
                'method3_accuracy': 0.0,
                'method4_accuracy': 0.0,
                'paper_metrics': {
                    'tp': 0, 'fp': 0, 'fn': 0,
                    'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0
                }
            }
        
        method1_matches = 0
        method2_matches = 0
        
        # Compare each generated URL against all source URLs
        for gen_url in extracted_urls:
            gen_matched_method1 = False
            gen_matched_method2 = False
            
            for source_url in source_urls:
                # Method 1: Exact/Label match
                if not gen_matched_method1 and self.method1_match(gen_url, source_url):
                    method1_matches += 1
                    gen_matched_method1 = True
                
                # Method 2: Word-based match
                if not gen_matched_method2 and self.method2_match(gen_url, source_url):
                    method2_matches += 1
                    gen_matched_method2 = True
                
                # If both methods matched, no need to check more source URLs
                if gen_matched_method1 and gen_matched_method2:
                    break
        
        total_generated = len(extracted_urls)
        
        # Calculate paper metrics for this generation
        paper_metrics = self._calculate_paper_metrics(extracted_urls, source_urls)
        
        return {
            'total_generated': total_generated,
            'extracted_urls': extracted_urls,  # Store the actual URLs for analysis
            'method1_matches': method1_matches,
            'method2_matches': method2_matches,
            'method1_accuracy': (method1_matches / total_generated * 100) if total_generated > 0 else 0.0,
            'method2_accuracy': (method2_matches / total_generated * 100) if total_generated > 0 else 0.0,
            'method3_accuracy': 0.0,  # Will be calculated later when we have previous generation
            'method4_accuracy': 0.0,  # Will be calculated later: generation vs all source URLs using Method 1
            'paper_metrics': paper_metrics
        }
    
    def calculate_generation_accuracy_from_metadata(self, generation_obj: Dict[str, Any], source_urls: List[str]) -> Dict[str, Any]:
        """Calculate accuracy for a generation using metadata when extracted_urls is not available"""
        generation_num = generation_obj.get('generation_number', 0)
        urls_generated = generation_obj.get('urls_generated', 0)
        
        # Use the metadata from the generation history
        method1_accuracy = generation_obj.get('method1_accuracy', 0.0)
        method2_accuracy = generation_obj.get('method2_accuracy', 0.0)
        generation_accuracy = generation_obj.get('generation_accuracy', 0.0)
        
        # Calculate matches based on accuracy percentages
        method1_matches = int((method1_accuracy / 100) * urls_generated) if urls_generated > 0 else 0
        method2_matches = int((method2_accuracy / 100) * urls_generated) if urls_generated > 0 else 0
        
        return {
            'generation_number': generation_num,
            'total_generated': urls_generated,
            'method1_matches': method1_matches,
            'method2_matches': method2_matches,
            'method1_accuracy': method1_accuracy,
            'method2_accuracy': method2_accuracy,
            'method3_1_accuracy': 0.0,  # Method 3.1: Exact URL matches between generations
            'method3_2_accuracy': 0.0,  # Method 3.2: Word similarity between generations
            'method3_accuracy': 0.0,    # Legacy field - kept for backward compatibility
            'method4_accuracy': 0.0,    # Method 4: generation vs all source URLs using Method 1
            'generation_time': generation_obj.get('generation_time', 0.0),
            'stacking_strategy': generation_obj.get('stacking_strategy', 0),
            'backtrack_count': generation_obj.get('backtrack_count', 0),
            'last_successful_generation': generation_obj.get('last_successful_generation', 0),
            'paper_metrics': {
                'tp': method1_matches, 'fp': urls_generated - method1_matches, 'fn': 0,
                'precision': method1_accuracy / 100 if method1_accuracy > 0 else 0.0,
                'recall': method1_accuracy / 100 if method1_accuracy > 0 else 0.0,
                'f1_score': method1_accuracy / 100 if method1_accuracy > 0 else 0.0
            }
        }
    
    def calculate_overall_accuracy(self, all_generated_urls: List[str], source_urls: List[str]) -> Dict[str, Any]:
        """Calculate overall accuracy using Methods 3, 4, 5, and 6"""
        if not all_generated_urls:
            return {
                'total_generated': 0,
                'unique_generated': 0,
                'method3_accuracy': 0.0,
                'method4_accuracy': 0.0,
                'method5_accuracy': 0.0,
                'method6_accuracy': 0.0,
                'paper_metrics': {
                    'tp': 0, 'fp': 0, 'fn': 0,
                    'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0
                }
            }
        
        # Method 3: Generation vs Generation Similarity (calculated per generation, not overall)
        # This is calculated individually for each generation in the main processing loop
        # Overall method3_accuracy should be the average of individual generation method3_accuracy values
        method3_matches = 0  # This will be calculated differently
        
        # Method 4: Each generation's URLs vs all source URLs using Method 1 (exact/label)
        # This is calculated individually for each generation in the main processing loop
        # Overall method4_accuracy should be the average of individual generation method4_accuracy values
        method4_matches = 0  # This will be calculated differently
        
        # Method 5: All generated URLs vs all source URLs using Method 2
        method5_matches = 0
        for gen_url in all_generated_urls:
            for source_url in source_urls:
                if self.method2_match(gen_url, source_url):
                    method5_matches += 1
                    break
        
        # Method 6: Unique generated URLs vs all source URLs using Method 2
        unique_generated = list(set(all_generated_urls))
        method6_matches = 0
        for gen_url in unique_generated:
            for source_url in source_urls:
                if self.method2_match(gen_url, source_url):
                    method6_matches += 1
                    break
        
        # Method 7: Unique generated URLs vs all source URLs using Method 2 (proper calculation)
        method7_matches = 0
        for gen_url in unique_generated:
            for source_url in source_urls:
                if self.method2_match(gen_url, source_url):
                    method7_matches += 1
                    break
        
        total_generated = len(all_generated_urls)
        unique_count = len(unique_generated)
        
        # Calculate paper metrics for overall accuracy
        paper_metrics = self._calculate_paper_metrics(all_generated_urls, source_urls)
        
        return {
            'total_generated': total_generated,
            'unique_generated': unique_count,
            'method3_accuracy': (method3_matches / total_generated * 100) if total_generated > 0 else 0.0,
            'method4_accuracy': (method4_matches / total_generated * 100) if total_generated > 0 else 0.0,
            'method5_accuracy': (method5_matches / total_generated * 100) if total_generated > 0 else 0.0,
            'method6_accuracy': (method6_matches / unique_count * 100) if unique_count > 0 else 0.0,
            'method7_accuracy': (method7_matches / unique_count * 100) if unique_count > 0 else 0.0,
            'paper_metrics': paper_metrics
        }
    
    def _calculate_unique_words_for_generation(self, generation_data: Dict[str, Any]) -> int:
        """
        Calculate the total number of unique words across all URLs in a generation.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            int: Total count of unique words
        """
        # Get URLs from the generation data
        urls = []
        if 'extracted_urls' in generation_data:
            urls = generation_data['extracted_urls']
        else:
            # Fallback: try to get URLs from other possible fields
            pass
        
        if not urls:
            return 0
        
        # Collect all words from all URLs
        all_words = set()
        for url in urls:
            url_path = url.get('path', '') if isinstance(url, dict) else str(url)
            if url_path:
                # Split URL into words and clean them
                words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                # Remove empty strings and add to set
                all_words.update(word.lower() for word in words if word.strip())
        
        return len(all_words)
    
    def _calculate_generation_similarity(self, current_gen: Dict[str, Any], previous_gen: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate similarity between current and previous generation (Method 3) with detailed matching info"""
        if not previous_gen:
            return {
                'exact_matches': [],
                'exact_matches_count': 0,
                'exact_similarity_percentage': 0.0,
                'exact_similarity_calculation': {
                    'formula': 'exact_matches_count / total_current_unique_urls × 100',
                    'values': {
                        'exact_matches_count': 0,
                        'total_current_unique_urls': 0,
                        'calculation': '0 / 0 × 100 = 0%'
                    }
                },
                'word_similar_matches': [],
                'average_word_similarity': 0.0,
                'word_similarity_calculation': {
                    'formula': 'sum(word_overlap_scores) / total_current_urls',
                    'values': {
                        'total_word_overlap_scores': 0,
                        'sum_of_scores': 0,
                        'calculation': '0 / 0 = 0'
                    }
                },
                'depth_analysis': {
                    'current_avg_depth': 0.0,
                    'previous_avg_depth': 0.0,
                    'depth_difference': 0.0,
                    'depth_similarity_level': 'No comparison',
                    'depth_distribution': {
                        'current_depth_range': 'No URLs',
                        'previous_depth_range': 'No URLs'
                    }
                },
                'total_current_urls': 0,
                'total_previous_urls': 0,
                'total_current_unique_urls': 0,
                'total_previous_unique_urls': 0
            }
            
        current_urls = current_gen.get('extracted_urls', [])
        previous_urls = previous_gen.get('extracted_urls', [])
        
        if not current_urls or not previous_urls:
            # Check if both generations have 0 URLs
            both_zero_urls = len(current_urls) == 0 and len(previous_urls) == 0
            remark = "Both generations have 0 URLs - 100% similarity due to empty sets" if both_zero_urls else "One or both generations have no URLs to compare"
            
            return {
                'exact_matches': [],
                'exact_matches_count': 0,
                'exact_similarity_percentage': 100.0 if both_zero_urls else 0.0,  # 100% if both have 0 URLs
                'exact_similarity_calculation': {
                    'formula': 'exact_matches_count / total_current_unique_urls × 100',
                    'values': {
                        'exact_matches_count': 0,
                        'total_current_unique_urls': 0,
                        'calculation': '0 / 0 × 100 = 0%'
                    },
                    'remark': remark
                },
                'word_similar_matches': [],
                'average_word_similarity': 0.0,
                'word_similarity_calculation': {
                    'formula': 'sum(word_overlap_scores) / total_current_urls',
                    'values': {
                        'total_word_overlap_scores': 0,
                        'sum_of_scores': 0,
                        'calculation': '0 / 0 = 0'
                    }
                },
                'depth_analysis': {
                    'current_avg_depth': 0.0,
                    'previous_avg_depth': 0.0,
                    'depth_difference': 0.0,
                    'depth_similarity_level': 'No comparison',
                    'depth_distribution': {
                        'current_depth_range': 'No URLs',
                        'previous_depth_range': 'No URLs'
                    }
                },
                'total_current_urls': 0,
                'total_previous_urls': 0,
                'total_current_unique_urls': 0,
                'total_previous_unique_urls': 0,
                'remark': remark
            }
            
        # Convert URLs to paths if they're dicts
        current_paths = [url.get('path', '') if isinstance(url, dict) else str(url) for url in current_urls]
        previous_paths = [url.get('path', '') if isinstance(url, dict) else str(url) for url in previous_urls]
        
        # Calculate exact URL matches
        exact_matches = list(set(current_paths) & set(previous_paths))
        exact_matches_count = len(exact_matches)
        exact_similarity = (exact_matches_count / len(set(current_paths))) * 100 if current_paths else 0
        
        # Calculate word-based similarity with detailed matching
        word_similar_matches = []
        word_similarity_scores = []
        for curr_path in current_paths:
            best_word_similarity = 0
            best_match = None
            for prev_path in previous_paths:
                word_overlap = self._calculate_word_overlap_count(curr_path, prev_path)
                if word_overlap > best_word_similarity:
                    best_word_similarity = word_overlap
                    best_match = prev_path
            word_similarity_scores.append(best_word_similarity)
            
            # Store word-similar matches (if word overlap > 0)
            if best_word_similarity > 0 and best_match:
                word_similar_matches.append({
                    'current_url': curr_path,
                    'previous_url': best_match,
                    'word_overlap': best_word_similarity
                })
        
        avg_word_similarity = sum(word_similarity_scores) / len(word_similarity_scores) if word_similarity_scores else 0
        
        # Calculate structural similarity (URL depth)
        current_depths = [len(path.strip('/').split('/')) for path in current_paths if path]
        previous_depths = [len(path.strip('/').split('/')) for path in previous_paths if path]
        
        avg_current_depth = sum(current_depths) / len(current_depths) if current_depths else 0
        avg_previous_depth = sum(previous_depths) / len(previous_depths) if previous_depths else 0
        depth_difference = abs(avg_current_depth - avg_previous_depth)
        
        # Determine depth similarity level based on difference
        if depth_difference == 0:
            depth_similarity_level = "Identical"
        elif depth_difference <= 0.1:
            depth_similarity_level = "Very similar"
        elif depth_difference <= 0.3:
            depth_similarity_level = "Similar"
        elif depth_difference <= 0.5:
            depth_similarity_level = "Moderately similar"
        elif depth_difference <= 1.0:
            depth_similarity_level = "Somewhat different"
        else:
            depth_similarity_level = "Very different"
        
        # Return individual metrics without weighted scoring, including calculation details
        return {
            'exact_matches': exact_matches,
            'exact_matches_count': exact_matches_count,
            'exact_similarity_percentage': round(exact_similarity, 2),
            'exact_similarity_calculation': {
                'formula': 'exact_matches_count / total_current_unique_urls × 100',
                'values': {
                    'exact_matches_count': exact_matches_count,
                    'total_current_unique_urls': len(set(current_paths)),
                    'calculation': f"{exact_matches_count} / {len(set(current_paths))} × 100 = {round(exact_similarity, 2)}%"
                }
            },
            'word_similar_matches': word_similar_matches,
            'average_word_similarity': round(avg_word_similarity, 2),
            'word_similarity_calculation': {
                'formula': 'sum(word_overlap_scores) / total_current_urls',
                'values': {
                    'total_word_overlap_scores': len(word_similarity_scores),
                    'sum_of_scores': sum(word_similarity_scores),
                    'calculation': f"{sum(word_similarity_scores)} / {len(word_similarity_scores)} = {round(avg_word_similarity, 2)}"
                }
            },
            'depth_analysis': {
                'current_avg_depth': round(avg_current_depth, 2),
                'previous_avg_depth': round(avg_previous_depth, 2),
                'depth_difference': round(depth_difference, 2),
                'depth_similarity_level': depth_similarity_level,
                'depth_distribution': {
                    'current_depth_range': f"{min(current_depths)} to {max(current_depths)} segments" if current_depths else "No URLs",
                    'previous_depth_range': f"{min(previous_depths)} to {max(previous_depths)} segments" if previous_depths else "No URLs"
                }
            },
            'total_current_urls': len(current_paths),
            'total_previous_urls': len(previous_paths),
            'total_current_unique_urls': len(set(current_paths)),
            'total_previous_unique_urls': len(set(previous_paths))
        }
    
    def _calculate_average_unique_words_for_generation(self, generation_data: Dict[str, Any]) -> float:
        """
        Calculate the average number of unique words per URL in a generation.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            float: Average unique words per URL
        """
        urls = generation_data.get('extracted_urls', [])
        if not urls:
            return 0.0
        
        total_unique_words = 0
        for url in urls:
            # Calculate unique words for THIS specific URL
            url_path = url.get('path', '') if isinstance(url, dict) else str(url)
            if url_path:
                # Split URL into words and clean them
                words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                # Remove empty strings and get unique words for this URL
                unique_words_for_url = set(word.lower() for word in words if word.strip())
                total_unique_words += len(unique_words_for_url)
        
        return total_unique_words / len(urls)  # Average per URL
    
    def _calculate_url_depths_for_generation(self, generation_data: Dict[str, Any]) -> List[int]:
        """
        Calculate the depth (number of path segments) for each URL in a generation.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            List[int]: List of URL depths
        """
        # Get URLs from the generation data
        urls = []
        if 'extracted_urls' in generation_data:
            urls = generation_data['extracted_urls']
        else:
            # Fallback: try to get URLs from other possible fields
            pass
        
        if not urls:
            return []
        
        # Calculate depth for each URL
        depths = []
        for url in urls:
            url_path = url.get('path', '') if isinstance(url, dict) else str(url)
            if url_path:
                # Count path segments (remove leading/trailing slashes first)
                clean_path = url_path.strip('/')
                if clean_path:
                    depth = len(clean_path.split('/'))
                else:
                    depth = 0
                depths.append(depth)
        
        return depths
    
    def _calculate_average_url_depth_for_generation(self, generation_data: Dict[str, Any]) -> float:
        """
        Calculate the average URL depth for a generation.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            float: Average URL depth
        """
        depths = self._calculate_url_depths_for_generation(generation_data)
        if not depths:
            return 0.0
        
        return sum(depths) / len(depths)
    
    def _calculate_valid_urls_for_generation(self, generation_data: Dict[str, Any]) -> int:
        """
        Calculate the number of valid URLs in a generation.
        A URL is considered valid if it can be extracted and follows URL patterns.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            int: Number of valid URLs
        """
        # Get URLs from the generation data
        urls = []
        if 'extracted_urls' in generation_data:
            urls = generation_data['extracted_urls']
        
        if not urls:
            return 0
        
        # Count valid URLs
        valid_count = 0
        for url in urls:
            if self._is_valid_url(url):
                valid_count += 1
        
        return valid_count
    
    def _get_url_samples_for_generation(self, generation_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get sample valid and invalid URLs for a generation (2 samples each).
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            Dict[str, Any]: Dictionary with valid_samples and invalid_samples (2 each)
        """
        urls = []
        if 'extracted_urls' in generation_data:
            urls = generation_data['extracted_urls']
        
        if not urls:
            return {
                'valid_samples': [],
                'invalid_samples': []
            }
        
        valid_urls = []
        invalid_urls = []
        
        for url in urls:
            if self._is_valid_url(url):
                valid_urls.append(url)
            else:
                invalid_urls.append(url)
        
        # Get up to 2 samples of each type
        valid_samples = valid_urls[:2] if len(valid_urls) >= 2 else valid_urls
        invalid_samples = invalid_urls[:2] if len(invalid_urls) >= 2 else invalid_urls
        
        return {
            'valid_samples': valid_samples,
            'invalid_samples': invalid_samples
        }
    
    def _calculate_valid_urls_percentage_for_generation(self, generation_data: Dict[str, Any]) -> float:
        """
        Calculate the percentage of valid URLs in a generation.
        
        Args:
            generation_data (Dict[str, Any]): Generation data containing URLs
            
        Returns:
            float: Percentage of valid URLs (0.0 to 100.0)
        """
        total_urls = generation_data.get('total_generated', 0)
        if total_urls == 0:
            return 0.0
        
        valid_count = self._calculate_valid_urls_for_generation(generation_data)
        return (valid_count / total_urls) * 100.0
    
    def _is_valid_url(self, url: str) -> bool:
        """
        Check if a URL is valid.
        A URL is considered valid if it has proper URL structure and is not a raw text response.
        
        Args:
            url (str): URL to validate
            
        Returns:
            bool: True if URL is valid, False otherwise
        """
        if not url or not isinstance(url, str):
            return False
        
        # Remove whitespace
        url = url.strip()
        if not url:
            return False
        
        # Check if it's a valid URL pattern
        # Valid patterns include:
        # - URLs starting with /
        # - URLs with valid characters
        # - URLs that are not just empty strings or whitespace
        
        # Must start with / for relative URLs
        if not url.startswith('/'):
            return False
        
        # Must not be just a single /
        if url == '/':
            return False
        
        # Check for URLs that contain spaces (these are likely raw text responses)
        if ' ' in url:
            return False
        
        # Check for URLs that don't start with / (these are likely raw text)
        if not url.startswith('/'):
            return False
        
        # URLs can contain <variables> like <ID>, <STRING>, etc.
        # URLs can end with / (this is valid for directory-style URLs)
        # URLs can contain hyphens, underscores, and other valid characters
        
        # Must not contain consecutive slashes (except for the start)
        if '//' in url[1:]:
            return False
        
        # URLs can end with / (this is valid for directory-style URLs)
        # URLs can contain <variables> like <ID>, <STRING>, etc.
        
        return True
    
    def _calculate_word_similarity_percentage(self, generated_url: str, source_url: str) -> float:
        """
        Calculate the percentage of words from generated URL that exist in source URL.
        
        Args:
            generated_url (str): Generated URL to analyze
            source_url (str): Source URL to compare against
            
        Returns:
            float: Percentage of word similarity (0.0 to 100.0)
        """
        if not generated_url or not source_url:
            return 0.0
        
        # Normalize URLs
        gen_norm = generated_url.strip('/')
        source_norm = source_url.strip('/')
        
        if not gen_norm or not source_norm:
            return 0.0
        
        # Split into words and clean them
        noise_words = {'get', 'post', 'put', 'delete', 'patch', 'www', 'routes'}
        
        gen_words = set(gen_norm.replace('/', ' ').replace('-', ' ').replace('_', ' ').split())
        source_words = set(source_norm.replace('/', ' ').replace('-', ' ').replace('_', ' ').split())
        
        # Remove noise words and empty strings
        gen_words = {word.lower() for word in gen_words if word.lower() not in noise_words and word.strip()}
        source_words = {word.lower() for word in source_words if word.lower() not in noise_words and word.strip()}
        
        if not gen_words:
            return 0.0
        
        # Count overlapping words
        overlapping_count = 0
        for gen_word in gen_words:
            for source_word in source_words:
                if self._are_words_similar(gen_word, source_word):
                    overlapping_count += 1
                    break
        
        # Calculate percentage
        return (overlapping_count / len(gen_words)) * 100.0
    
    def process_json_file(self, json_file_path: Path) -> Dict[str, Any]:
        """Process a single JSON file and calculate all accuracy methods independently"""
        print(f"\n📁 Processing file: {json_file_path.name}")
        print(f"   📍 Full path: {json_file_path.absolute()}")
        print(f"   🔍 File exists: {json_file_path.exists()}")
        print(f"   📊 File size: {json_file_path.stat().st_size} bytes")
        print(f"   📂 Parent directory: {json_file_path.parent.absolute()}")
        
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ Error reading {json_file_path}: {e}")
            return None
        
        # Explicitly ignore any existing accuracy data from source JSON
        # We will calculate everything fresh
        if 'matching_results' in data:
            print(f"   ⚠️  Found existing accuracy data in source JSON - IGNORING")
            print(f"   📊 Will calculate fresh accuracy using Methods 1-9 and Paper Metrics")
        
        if 'accuracy' in data:
            print(f"   ⚠️  Found existing accuracy field in source JSON - IGNORING")
        
        if 'precision' in data or 'recall' in data or 'f1_score' in data:
            print(f"   ⚠️  Found existing precision/recall/F1 in source JSON - IGNORING")
        
        # Extract metadata - website and model are nested under metadata
        print(f"   🔍 DEBUG: self.output_method2 = {self.output_method2}")
        print(f"   🔍 DEBUG: 'model' in data = {'model' in data}")
        if 'metadata' not in data:
            if self.output_method2 and 'model' in data:
                # For --output-method2, read values directly from root level
                website = data.get('website', 'unknown')
                model = data.get('model', 'unknown')
                run_number = data.get('run_number', 'unknown')
                
                # Create metadata section from root level values
                metadata_section = {
                    'website': website,
                    'model': model,
                    'run_number': run_number,
                    'timestamp': data.get('timestamp', get_utc8_timestamp())
                }
                print(f"   ✅ Using flat structure due to --output-method2: website={website}, model={model}, run={run_number}")
                print(f"   📍 Reading values directly from root level keys")
            else:
                print(f"❌ CRITICAL ERROR: No 'metadata' section found in JSON file")
                print(f"   File: {json_file_path}")
                print(f"   Root level keys: {list(data.keys())}")
                print(f"   This file cannot be processed. Check the JSON structure.")
                print(f"   Expected format: {{'metadata': {{'website': 'actual_website_name', 'model': 'actual_model_name', ...}}}}")
                sys.exit(1)
        else:
            metadata_section = data['metadata']
        website = metadata_section.get('website', 'unknown')
        model = metadata_section.get('model', 'unknown')
        run_number = metadata_section.get('run_number', 'unknown')
        
        # Fail fast if website is unknown - relaxed when --output-method2
        if (not self.output_method2) and website == 'unknown':
            print(f"❌ CRITICAL ERROR: Website field is 'unknown' in JSON file")
            print(f"   File: {json_file_path}")
            print(f"   Expected structure: metadata.website should contain the website name")
            print(f"   Actual metadata structure:")
            if 'metadata' in data:
                print(f"   metadata keys: {list(data['metadata'].keys())}")
                print(f"   metadata.website = {data['metadata'].get('website', 'MISSING')}")
            else:
                print(f"   No 'metadata' section found in JSON")
            print(f"   Root level keys: {list(data.keys())}")
            print(f"   This file cannot be processed. Check the JSON structure.")
            print(f"   Expected format: {{'metadata': {{'website': 'actual_website_name', ...}}}}")
            sys.exit(1)
        
        # Fail fast if model is unknown - relaxed when --output-method2
        if (not self.output_method2) and model == 'unknown':
            print(f"❌ CRITICAL ERROR: Model field is 'unknown' in JSON file")
            print(f"   File: {json_file_path}")
            print(f"   Expected structure: metadata.model should contain the model name")
            print(f"   Actual metadata structure:")
            print(f"   metadata keys: {list(metadata_section.keys())}")
            print(f"   metadata.model = {metadata_section.get('model', 'MISSING')}")
            print(f"   This file cannot be processed. Check the JSON structure.")
            print(f"   Expected format: {{'metadata': {{'model': 'actual_model_name', ...}}}}")
            sys.exit(1)
        
        # Validate that required fields are present and not empty
        if not website or website.strip() == '':
            print(f"❌ CRITICAL ERROR: Website field is empty or whitespace in JSON file")
            print(f"   File: {json_file_path}")
            print(f"   metadata.website = '{website}'")
            print(f"   This field must contain a valid website name")
            sys.exit(1)
        
        if not model or model.strip() == '':
            print(f"❌ CRITICAL ERROR: Model field is empty or whitespace in JSON file")
            print(f"   File: {json_file_path}")
            print(f"   metadata.model = '{model}'")
            print(f"   This field must contain a valid model name")
            sys.exit(1)
        
        # Success - metadata extracted correctly
        print(f"   ✅ Successfully extracted metadata:")
        print(f"      Website: {website}")
        print(f"      Model: {model}")
        print(f"      Run Number: {run_number}")
        
        # Debug: Show available fields for generation detection
        print(f"   🔍 Available fields for generation detection:")
        print(f"      Root level keys: {list(data.keys())}")
        if 'generated_data' in data:
            print(f"      generated_data keys: {list(data['generated_data'].keys())}")
        if 'performance_metrics' in data:
            print(f"      performance_metrics keys: {list(data['performance_metrics'].keys())}")
        if 'iterations' in data:
            print(f"      iterations count: {len(data['iterations'])}")
            if data['iterations']:
                print(f"      First iteration keys: {list(data['iterations'][0].keys())}")
        if 'loop_count' in data:
            print(f"      loop_count: {data['loop_count']}")
        if 'generations' in data:
            print(f"      generations count: {len(data['generations'])}")
        
        # Get or load source URLs for this website
        print(f"   🔍 Loading source URLs for website: {website}")
        if website not in self.source_urls_cache:
            print(f"      📍 Website not in cache, calling find_source_urls_for_website...")
            self.source_urls_cache[website] = self.find_source_urls_for_website(website, data)
            print(f"      ✅ Source URLs loaded for {website}")
        else:
            print(f"      📍 Website found in cache, using cached source URLs")
        
        source_data = self.source_urls_cache[website]
        source_urls = source_data['source_urls'] if isinstance(source_data, dict) else source_data
        source_file_info = source_data.get('source_file_info', {}) if isinstance(source_data, dict) else {}
        
        # Create metadata object for consistency (after source URLs are loaded)
        metadata = {
            'website': website,
            'model': model,
            'run_number': run_number,
            'timestamp': data.get('timestamp', 'unknown'),
            'source_file_info': source_file_info
        }
        
        if not source_urls:
            print(f"⚠️  No source URLs found for {website}, skipping accuracy calculation")
            print(f"   This means Methods 3, 4, 5, 6 cannot be calculated")
            print(f"   Will try to find route files in /SpringVaildationSet/spring/*{website}*")
            return None
        
        # Extract all generated URLs from generated_data
        all_generated_urls = []
        generation_results = []
        
        # Initialize Method 4 variables to avoid undefined variable errors
        method4_accuracy = 0.0
        method4_matched_urls = []
        method4_unmatched_urls = []
        unique_generated_urls = []
        
        # Handle flat structure with generated_urls directly in root
        print(f"   🔍 Looking for flat structure with generated_urls...")
        
        generation_objects = []
        
        # Check for flat structure with generated_urls directly in root
        if 'generated_urls' in data:
            print(f"   ✅ Found flat structure with generated_urls directly in root")
            generated_urls = data['generated_urls']
            
            # Create a single generation object from the flat structure
            gen_obj = {
                'generation_number': 1,
                'extracted_urls': generated_urls,
                'total_generated': len(generated_urls)
            }
            generation_objects.append(gen_obj)
            print(f"   ✅ Created generation object from flat structure: {len(generated_urls)} URLs")
        else:
            print(f"   🔍 No flat structure found, continuing with other search methods...")
        
        # Search in generation_records (the main structure you mentioned)
        print(f"   🔍 Looking for generation_records inside generation_history...")
        if 'generation_history' in data and 'generation_records' in data['generation_history']:
            generation_records = data['generation_history']['generation_records']
            print(f"      🔍 Found generation_records with {len(generation_records)} entries")
            
            # Check if generation_records is empty
            if not generation_records:
                print(f"❌ CRITICAL ERROR: 'generation_records' array is empty!")
                print(f"   File: {json_file_path}")
                print(f"   The 'generation_records' array must contain at least one generation object.")
                print(f"   Without generation data, Method 3 (Generation vs Generation Similarity) cannot work.")
                sys.exit(1)
            
            for i, record in enumerate(generation_records):
                if isinstance(record, dict):
                    # Check if this record has extracted_urls
                    if 'extracted_urls' in record:
                        # If it has a generation_number, use it; otherwise assign one
                        generation_num = record.get('generation_number', i + 1)
                        record['generation_number'] = generation_num

                        # IMPORTANT: Use the ACTUAL length of extracted_urls, not accuracy_metrics.urls_generated
                        actual_urls_count = len(record['extracted_urls'])
                        record['urls_generated'] = actual_urls_count  # Override the wrong value

                        generation_objects.append(record)
                        print(f"         ✅ Found generation object in generation_records[{i}] with {actual_urls_count} URLs")
                    else:
                        print(f"         ⚠️  generation_records[{i}] missing extracted_urls")
                else:
                    print(f"         ⚠️  generation_records[{i}] is not a dict: {type(record)}")

            # Check if we found any valid generation objects
            if not generation_objects:
                print(f"   ⚠️  No valid generation objects found in 'generation_records'")
                print(f"   This is okay if we have flat structure with generated_urls")

            print(f"   ✅ Successfully processed {len(generation_objects)} generation records from generation_records")
            print(f"   📊 Using ACTUAL extracted_urls arrays from original data (not recreating)")
        else:
            # No generation_records found, but we might have flat structure
            if 'generated_urls' in data:
                print(f"   ✅ Using flat structure with generated_urls (no generation_records needed)")
            else:
                print(f"❌ CRITICAL ERROR: No generation data found in JSON file!")
                print(f"   File: {json_file_path}")
                print(f"   Available root-level keys: {list(data.keys())}")
                print(f"   This script requires either 'generation_records' array or 'generated_urls' array")
                print(f"   Please check the JSON structure and ensure one of these is present.")
                sys.exit(1)
        
        # Search in nested structures
        if 'generation_history' in data:
            generation_history = data['generation_history']
            print(f"      🔍 Checking generation_history structure...")
            
            # Search in accuracy_history array
            if 'accuracy_history' in generation_history:
                accuracy_history = generation_history['accuracy_history']
                print(f"         accuracy_history array found with {len(accuracy_history)} entries")
                
                for i, entry in enumerate(accuracy_history):
                    if isinstance(entry, dict) and 'generation_number' in entry and 'extracted_urls' in entry:
                        generation_objects.append(entry)
                        print(f"         ✅ Found generation object in accuracy_history[{i}]")
                    elif isinstance(entry, dict) and 'extracted_urls' in entry:
                        # If no generation_number, assign one
                        entry['generation_number'] = i + 1
                        generation_objects.append(entry)
                        print(f"         ✅ Found extracted_urls in accuracy_history[{i}], assigned generation_number {i+1}")
        
        # Search in other possible locations
        for key, value in data.items():
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict) and 'generation_number' in item and 'extracted_urls' in item:
                        generation_objects.append(item)
                        print(f"      ✅ Found generation object in {key}[{i}]")
                    elif isinstance(item, dict) and 'extracted_urls' in item:
                        # If no generation_number, assign one
                        item['generation_number'] = i + 1
                        generation_objects.append(item)
                        print(f"      ✅ Found extracted_urls in {key}[{i}], assigned generation_number {i+1}")
        
        # Sort generation objects by generation_number
        generation_objects.sort(key=lambda x: x.get('generation_number', 0))
        
        if generation_objects:
            print(f"   ✅ Found {len(generation_objects)} generation objects:")
            for gen_obj in generation_objects:
                gen_num = gen_obj.get('generation_number', 'unknown')
                url_count = len(gen_obj.get('extracted_urls', []))
                print(f"      Generation {gen_num}: {url_count} URLs")
            
            # Process each generation
            previous_gen_obj = None
            for gen_obj in generation_objects:
                generation_num = gen_obj.get('generation_number', 0)
                extracted_urls = gen_obj.get('extracted_urls', [])
                
                # Check if this generation object has extracted_urls or just metadata
                if extracted_urls:
                    # Calculate accuracy for this generation using URLs
                    gen_accuracy = self.calculate_generation_accuracy(extracted_urls, source_urls)
                    gen_accuracy['generation_number'] = generation_num
                    
                    # Calculate Method 3 (Generation similarity) if we have a previous generation
                    if previous_gen_obj:
                        method3_result = self._calculate_generation_similarity(gen_obj, previous_gen_obj)
                        # Split Method 3 into two separate metrics
                        gen_accuracy['method3_1_accuracy'] = method3_result['exact_similarity_percentage']  # Exact matches
                        gen_accuracy['method3_2_accuracy'] = method3_result['average_word_similarity']      # Word similarity
                        gen_accuracy['method3_accuracy'] = method3_result['exact_similarity_percentage']    # Legacy field
                        gen_accuracy['method3_details'] = method3_result
                        print(f"      🔍 Generation {generation_num} vs Generation {previous_gen_obj.get('generation_number', 'unknown')}:")
                        print(f"         Method 3.1 (Exact): {gen_accuracy['method3_1_accuracy']:.2f}%")
                        print(f"         Method 3.2 (Word): {gen_accuracy['method3_2_accuracy']:.2f}%")
                    else:
                        # First generation has no previous generation to compare with
                        gen_accuracy['method3_1_accuracy'] = 0.0
                        gen_accuracy['method3_2_accuracy'] = 0.0
                        gen_accuracy['method3_accuracy'] = 0.0
                        gen_accuracy['method3_details'] = None
                        print(f"      🔍 Generation {generation_num} (first generation): Method 3.1 & 3.2 = 0.0% (no previous generation)")
                    
                    # Calculate Method 4: This generation's URLs vs all source URLs using Method 1 (exact/label)
                    method4_matches = 0
                    method4_matched_urls = []  # Store which URLs matched
                    method4_unmatched_urls = []  # Store which URLs didn't match
                    total_word_similarity = 0.0
                    url_word_similarities = []
                    
                    for gen_url in extracted_urls:
                        matched = False
                        best_word_similarity = 0.0
                        best_source_url = ""
                        
                        for source_url in source_urls:
                            if self.method1_match(gen_url, source_url):
                                method4_matches += 1
                                method4_matched_urls.append({
                                    'generated_url': gen_url,
                                    'matched_source_url': source_url,
                                    'word_similarity': 100.0  # Exact match = 100% similarity
                                })
                                matched = True
                                best_word_similarity = 100.0
                                best_source_url = source_url
                                break
                        
                        if not matched:
                            # Calculate word similarity with the best matching source URL
                            for source_url in source_urls:
                                word_similarity = self._calculate_word_similarity_percentage(gen_url, source_url)
                                if word_similarity > best_word_similarity:
                                    best_word_similarity = word_similarity
                                    best_source_url = source_url
                            
                            method4_unmatched_urls.append({
                                'generated_url': gen_url,
                                'best_matching_source_url': best_source_url,
                                'word_similarity': best_word_similarity
                            })
                        
                        total_word_similarity += best_word_similarity
                        url_word_similarities.append({
                            'generated_url': gen_url,
                            'best_source_url': best_source_url,
                            'word_similarity': best_word_similarity,
                            'exact_match': matched
                        })
                    
                    # Method 4 will be calculated after all generations are processed
                    # to compare all unique generated URLs against all source URLs
                    gen_accuracy['method4_accuracy'] = 0.0  # Placeholder, will be calculated later
                    gen_accuracy['method4_details'] = None   # Placeholder, will be calculated later
                    
                    all_generated_urls.extend(extracted_urls)
                else:
                    # Calculate accuracy for this generation using metadata
                    gen_accuracy = self.calculate_generation_accuracy_from_metadata(gen_obj, source_urls)
                    # For metadata-based generations, we can't add individual URLs to all_generated_urls
                    # but we can still calculate overall metrics

                generation_results.append(gen_accuracy)
                previous_gen_obj = gen_obj  # Store for next iteration
        else:
            # Try fallback methods if no generation objects found
            if 'generated_data' in data and 'extracted_urls' in data['generated_data']:
                # Fallback: single generation from generated_data
                print(f"   ⚠️  No generation objects found, falling back to generated_data")
                extracted_urls = data['generated_data']['extracted_urls']
                gen_accuracy = self.calculate_generation_accuracy(extracted_urls, source_urls)
                gen_accuracy['generation_number'] = 1
                generation_results.append(gen_accuracy)
                all_generated_urls.extend(extracted_urls)
            
            elif 'generations' in data:
                # Fallback: old structure
                print(f"   ⚠️  No generation objects found, falling back to 'generations' array")
                previous_generation = None
                for generation in data.get('generations', []):
                    generation_num = generation.get('generation_number', 0)
                    extracted_urls = generation.get('extracted_urls', [])
                    
                    # Calculate accuracy for this generation
                    gen_accuracy = self.calculate_generation_accuracy(extracted_urls, source_urls)
                    gen_accuracy['generation_number'] = generation_num
                    
                    # Calculate Method 3 (Generation similarity) if we have a previous generation
                    if previous_generation:
                        method3_result = self._calculate_generation_similarity(generation, previous_generation)
                        # Split Method 3 into two separate metrics
                        gen_accuracy['method3_1_accuracy'] = method3_result['exact_similarity_percentage']  # Exact matches
                        gen_accuracy['method3_2_accuracy'] = method3_result['average_word_similarity']      # Word similarity
                        gen_accuracy['method3_accuracy'] = method3_result['exact_similarity_percentage']    # Legacy field
                        gen_accuracy['method3_details'] = method3_result
                    else:
                        # First generation has no previous generation to compare with
                        gen_accuracy['method3_1_accuracy'] = 0.0
                        gen_accuracy['method3_2_accuracy'] = 0.0
                        gen_accuracy['method3_accuracy'] = 0.0
                        gen_accuracy['method3_details'] = None
                    
                    # Calculate Method 4: This generation's URLs vs all source URLs using Method 1 (exact/label)
                    method4_matches = 0
                    method4_matched_urls = []  # Store which URLs matched
                    method4_unmatched_urls = []  # Store which URLs didn't match
                    total_word_similarity = 0.0
                    url_word_similarities = []
                    
                    for gen_url in extracted_urls:
                        matched = False
                        best_word_similarity = 0.0
                        best_source_url = ""
                        
                        for source_url in source_urls:
                            if self.method1_match(gen_url, source_url):
                                method4_matches += 1
                                method4_matched_urls.append({
                                    'generated_url': gen_url,
                                    'matched_source_url': source_url,
                                    'word_similarity': 100.0  # Exact match = 100% similarity
                                })
                                matched = True
                                best_word_similarity = 100.0
                                best_source_url = source_url
                                break
                        
                        if not matched:
                            # Calculate word similarity with the best matching source URL
                            for source_url in source_urls:
                                word_similarity = self._calculate_word_similarity_percentage(gen_url, source_url)
                                if word_similarity > best_word_similarity:
                                    best_word_similarity = word_similarity
                                    best_source_url = source_url
                            
                            method4_unmatched_urls.append({
                                'generated_url': gen_url,
                                'best_matching_source_url': best_source_url,
                                'word_similarity': best_word_similarity
                            })
                        
                        total_word_similarity += best_word_similarity
                        url_word_similarities.append({
                            'generated_url': gen_url,
                            'best_source_url': best_source_url,
                            'word_similarity': best_word_similarity,
                            'exact_match': matched
                        })
                    
                    # Method 4 will be calculated after all generations are processed
                    # to compare all unique generated URLs against all source URLs
                    gen_accuracy['method4_accuracy'] = 0.0  # Placeholder, will be calculated later
                    gen_accuracy['method4_details'] = None   # Placeholder, will be calculated later
                    
                    generation_results.append(gen_accuracy)
                    all_generated_urls.extend(extracted_urls)
                    previous_generation = generation  # Store for next iteration
            elif 'generated_urls' in data:
                # Fallback: flat structure with generated_urls directly in root
                print(f"   ⚠️  No generation objects found, falling back to flat 'generated_urls' structure")
                generated_urls = data['generated_urls']
                
                # Create a single generation object from the flat structure
                gen_accuracy = self.calculate_generation_accuracy(generated_urls, source_urls)
                gen_accuracy['generation_number'] = 1
                generation_results.append(gen_accuracy)
                all_generated_urls.extend(generated_urls)
                
                print(f"   ✅ Processed flat structure: {len(generated_urls)} URLs as generation 1")
            else:
                print(f"⚠️  No generation data found in JSON file")
                print(f"   Expected either 'generations' array, 'generated_data.extracted_urls', or 'generated_urls'")
                print(f"   Available keys: {list(data.keys())}")
                return None
        
        # Calculate overall accuracy (Method 5 and 6)
        overall_accuracy = self.calculate_overall_accuracy(all_generated_urls, source_urls)
        
        # Calculate Method 4: All Unique Generated URLs vs All Source URLs using Method 1
        print(f"   🔍 Calculating Method 4: All Unique Generated URLs vs All Source URLs...")
        
        # Get all unique generated URLs and count duplicates
        from collections import Counter
        url_counter = Counter(all_generated_urls)
        unique_generated_urls = list(url_counter.keys())
        
        print(f"      📊 Total generated URLs: {len(all_generated_urls)}")
        print(f"      📊 Unique generated URLs: {len(unique_generated_urls)}")
        print(f"      📊 Duplicate URLs removed: {len(all_generated_urls) - len(unique_generated_urls)}")
        
        # Compare unique generated URLs against all source URLs using Method 1
        method4_matches = 0
        method4_matched_urls = []
        method4_unmatched_urls = []
        
        for gen_url in unique_generated_urls:
            duplicate_count = url_counter[gen_url]
            matched = False
            for source_url in source_urls:
                if self.method1_match(gen_url, source_url):
                    method4_matches += 1
                    method4_matched_urls.append({
                        'generated_url': gen_url,
                        'matched_source_url': source_url,
                        'duplicate_count': duplicate_count  # How many times this URL appears
                    })
                    matched = True
                    break
            if not matched:
                method4_unmatched_urls.append({
                    'generated_url': gen_url,
                    'duplicate_count': duplicate_count  # How many times this URL appears
                })
        
        # Calculate Method 4 accuracy
        method4_accuracy = (method4_matches / len(unique_generated_urls) * 100) if unique_generated_urls else 0.0
        print(f"      🔍 Method 4 Accuracy: {method4_accuracy:.2f}% ({method4_matches}/{len(unique_generated_urls)} unique URLs matched)")
        
        # Update all generation results with Method 4 data
        for gen_accuracy in generation_results:
            gen_accuracy['method4_accuracy'] = method4_accuracy
            gen_accuracy['method4_details'] = {
                'total_generated_urls': len(all_generated_urls),  # Total across all generations
                'total_unique_generated_urls': len(unique_generated_urls),
                'matched_urls_count': method4_matches,
                'unmatched_urls_count': len(unique_generated_urls) - method4_matches,
                'matched_urls': method4_matched_urls,
                'unmatched_urls': method4_unmatched_urls,
                'source_urls_compared_against': source_urls,
                'source_urls_count': len(source_urls),
                'duplicate_analysis': {
                    'total_duplicates': len(all_generated_urls) - len(unique_generated_urls),
                    'duplicate_percentage': ((len(all_generated_urls) - len(unique_generated_urls)) / len(all_generated_urls) * 100) if all_generated_urls else 0.0
                },
                'method4_calculation_note': 'Method 4 now compares ALL unique generated URLs (across all generations) against ALL source URLs using Method 1 (exact/label matching). Each unique URL shows how many times it appears across all generations.'
            }
        # Create new metadata with updated timestamp
        new_metadata = {
            **metadata,
            'timestamp': get_utc8_datetime().isoformat(),
            'accuracy_calculation_timestamp': get_utc8_timestamp(),
            'accuracy_methods': '3,4,5,6',
            'source_urls_count': len(source_urls)
        }
        
        # Create result structure with ONLY our calculated accuracy
        result = {
            'metadata': new_metadata,
            'source_urls': source_urls,
            'calculated_accuracy': {
                'generation_accuracy': generation_results,
                'overall_accuracy': overall_accuracy,
                'accuracy_summary': {
                    'total_generations': len(generation_results),
                    'total_generated_urls': len(all_generated_urls),  # Use the actual count from our processing
                    'unique_generated_urls': len(unique_generated_urls),  # Use the actual unique count from our processing
                    'method3_1_average': sum(gen['method3_1_accuracy'] for gen in generation_results) / len(generation_results) if generation_results else 0.0,
                    'method3_2_average': sum(gen['method3_2_accuracy'] for gen in generation_results) / len(generation_results) if generation_results else 0.0,
                    'method3_4_average': sum(gen['method3_accuracy'] for gen in generation_results) / len(generation_results) if generation_results else 0.0,
                    'method3_accuracy': sum(gen['method3_accuracy'] for gen in generation_results) / len(generation_results) if generation_results else 0.0,
                    'method4_accuracy': method4_accuracy,  # Use the new unique URLs calculation
                    'method5_accuracy': overall_accuracy['method5_accuracy'],
                    'method6_accuracy': overall_accuracy['method6_accuracy'],
                    'paper_metrics': overall_accuracy['paper_metrics']
                }
            },
            'note': 'All accuracy calculations performed independently by this script - source JSON accuracy data ignored'
        }
        
        return result
    
    def save_result(self, result: Dict[str, Any], original_file_path: Path):
        """Save the accuracy calculation result to separate method files in accuracy_calc subfolder or directly in source folder"""
        if not result:
            return
        
        # Determine output location based on output_method2 setting
        if self.output_method2:
            # Method 2: Save directly in source folder with simplified naming
            output_folder = original_file_path.parent
            print(f"📁 Using OUTPUT METHOD 2: Saving directly in source folder")
            print(f"   📍 Full path: {output_folder.absolute()}")
        else:
            # Method 1: Create accuracy_calc subfolder structure (original behavior)
            source_folder = original_file_path.parent
            accuracy_calc_folder = source_folder / "accuracy_calc"
            accuracy_calc_folder.mkdir(exist_ok=True)
            
            # Create unique subfolder for this specific JSON file to avoid overwrites
            # Use the JSON filename (without extension) as the subfolder name
            json_name = original_file_path.stem  # filename without extension
            output_folder = accuracy_calc_folder / json_name
            output_folder.mkdir(exist_ok=True)
            
            print(f"📁 Created/using accuracy_calc subfolder: {accuracy_calc_folder}")
            print(f"   📍 Full path: {accuracy_calc_folder.absolute()}")
            print(f"📁 Created unique subfolder for {json_name}: {output_folder}")
            print(f"   📍 Full path: {output_folder.absolute()}")
        
        # Get timestamp for all files
        timestamp = get_utc8_timestamp()
        
        # Create method files with appropriate naming based on output method
        if self.output_method2:
            # Method 2: Use simplified naming like "run_1_method1_accuracy.json"
            base_filename = original_file_path.stem  # e.g., "run_1_accuracy"
            method_files = {
                'method1': {
                    'filename': f"{base_filename}_method1_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '1',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method1_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method1_matches': gen['method1_matches'],
                                'method1_accuracy': gen['method1_accuracy']
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method1_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'total_method1_matches': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'overall_method1_accuracy': sum(gen['method1_accuracy'] for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'method1_matches': gen['method1_matches'],
                                    'method1_accuracy': gen['method1_accuracy']
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'method1_confusion_matrix': {
                            'definition': 'Current implementation: TP=Exact/label matches, FP=Non-matches, FN=Source URLs not matched',
                            'TP': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'FP': sum(gen['total_generated'] - gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'FN': result['metadata']['source_urls_count'] - sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'TN': 0,  # Not applicable for URL generation (can't have "true negatives" for generated URLs)
                            'precision': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                            'recall': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / result['metadata']['source_urls_count'] if result['metadata']['source_urls_count'] > 0 else 0.0,
                            'f1_score': 0.0
                        },
                        'method1_paper_metrics': {
                            'definition': 'Based on screenshot: TP=Paths with keywords+correct structure+exists in source, FP=Paths with keywords+incorrect structure, FN=Missing paths or no match to source',
                            'TP': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'FP': sum(gen['total_generated'] - gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'FN': result['metadata']['source_urls_count'] - sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'precision': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                            'recall': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / result['metadata']['source_urls_count'] if result['metadata']['source_urls_count'] > 0 else 0.0,
                            'f1_score': 0.0
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method2': {
                    'filename': f"{base_filename}_method2_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '2',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method2_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method2_matches': gen['method2_matches'],
                                'method2_accuracy': gen['method2_accuracy']
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method2_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'total_method2_matches': sum(gen['method2_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'overall_method2_accuracy': sum(gen['method2_accuracy'] for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'method2_matches': gen['method2_matches'],
                                    'method2_accuracy': gen['method2_accuracy']
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method3': {
                    'filename': f"{base_filename}_method3_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '3.1, 3.2',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method3_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method3_1_accuracy': gen['method3_1_accuracy'],  # Exact matches
                                'method3_2_accuracy': gen['method3_2_accuracy'],  # Word similarity
                                'method3_accuracy': gen['method3_accuracy'],      # Legacy field
                                'method3_details': gen.get('method3_details', {})
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method3_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'method3_1_average': result['calculated_accuracy']['accuracy_summary']['method3_1_average'],
                            'method3_2_average': result['calculated_accuracy']['accuracy_summary']['method3_2_average'],
                            'legacy_method3_average': result['calculated_accuracy']['accuracy_summary']['method3_accuracy'],
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'method3_1_accuracy': gen['method3_1_accuracy'],
                                    'method3_2_accuracy': gen['method3_2_accuracy'],
                                    'method3_accuracy': gen['method3_accuracy'],
                                    'method3_details': gen.get('method3_details', {})
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method4': {
                    'filename': f"{base_filename}_method4_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '4',
                            'source_urls_count': result['metadata']['source_urls_count'],
                            'source_urls_compared_against': result['source_urls'],
                            'source_file_info': result['metadata'].get('source_file_info', {})
                        },
                        'method4_accuracy': {
                            'overall_method4_accuracy': result['calculated_accuracy']['accuracy_summary']['method4_accuracy'],
                            'total_generated_urls': result['calculated_accuracy']['accuracy_summary']['total_generated_urls'],
                            'unique_generated_urls': result['calculated_accuracy']['accuracy_summary']['unique_generated_urls'],
                            'method4_details': result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] if result['calculated_accuracy']['generation_accuracy'] and result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] else {}
                        },
                        'method4_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': result['calculated_accuracy']['accuracy_summary']['total_generated_urls'],
                            'unique_generated_urls': result['calculated_accuracy']['accuracy_summary']['unique_generated_urls'],
                            'overall_method4_accuracy': result['calculated_accuracy']['accuracy_summary']['method4_accuracy'],
                            'method4_calculation_note': 'Method 4 now compares ALL unique generated URLs (across all generations) against ALL source URLs using Method 1 (exact/label matching)',
                            'method4_details': result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] if result['calculated_accuracy']['generation_accuracy'] and result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] else {}
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method5': {
                    'filename': f"{base_filename}_method5_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '5',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method5_accuracy': result['calculated_accuracy']['overall_accuracy'],
                        'method5_summary': {
                            'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                            'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                            'method5_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'],
                            'method5_matches': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100,
                            'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                            'calculation_details': {
                                'formula': 'method5_accuracy = (method5_matches / total_generated_urls) × 100',
                                'input_variables': {
                                    'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                                    'method5_matches': 'Number of generated URLs that have word overlap with any source URL using Method 2',
                                    'method5_accuracy': 'Percentage of generated URLs that are semantically relevant to source URLs'
                                },
                                'calculation_example': {
                                    'total_generated': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                                    'method5_matches': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100,
                                    'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['total_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method5_accuracy']:.2f}%"
                                },
                                'method_description': 'Method 5 compares ALL generated URLs (including duplicates) against ALL source URLs using Method 2 (word-based matching). It assesses semantic relevance through vocabulary overlap.'
                            }
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method6': {
                    'filename': f"{base_filename}_method6_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '6',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method6_accuracy': result['calculated_accuracy']['overall_accuracy'],
                        'method6_summary': {
                            'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                            'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                            'method6_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'],
                            'method6_matches': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                            'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                            'calculation_details': {
                                'formula': 'method6_accuracy = (method6_matches / unique_generated_urls) × 100',
                                'input_variables': {
                                    'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method6_matches': 'Number of unique generated URLs that match any source URL using Method 2 (word-based)',
                                    'method6_accuracy': 'Percentage of unique generated URLs that are semantically relevant to source URLs'
                                },
                                'calculation_example': {
                                    'unique_generated': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method6_matches': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                                    'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['unique_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method6_accuracy']:.2f}%"
                                },
                                'method_description': 'Method 6 compares ALL unique generated URLs (duplicates removed) against ALL source URLs using Method 2 (word-based matching). It provides comprehensive accuracy assessment based on unique URL patterns.'
                            }
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method7': {
                    'filename': f"{base_filename}_method7_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '7',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method7_accuracy': result['calculated_accuracy']['overall_accuracy'],
                        'method7_summary': {
                            'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                            'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                            'method7_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'],  # Use actual Method 7 calculation
                            'method7_matches': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                            'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                            'calculation_details': {
                                'formula': 'method7_accuracy = (method7_matches / unique_generated_urls) × 100',
                                'input_variables': {
                                    'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method7_matches': 'Number of unique generated URLs that have word overlap with any source URL using Method 2',
                                    'method7_accuracy': 'Percentage of unique generated URLs that are semantically relevant to source URLs'
                                },
                                'calculation_example': {
                                    'unique_generated': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method7_matches': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                                    'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['unique_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method7_accuracy']:.2f}%"
                                },
                                'method_description': 'Method 7 compares unique generated URLs (duplicates removed) against ALL source URLs using Method 2 (word-based matching). It focuses on vocabulary relevance and semantic similarity for unique URL patterns.',
                                'key_difference_from_method4': 'Method 7 uses word-based matching (Method 2) instead of structural matching (Method 1), making it more flexible for assessing semantic relevance.'
                            }
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method8': {
                    'filename': f"{base_filename}_method8_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '8',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method8_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'unique_words_count': self._calculate_unique_words_for_generation(gen),
                                'average_unique_words': self._calculate_average_unique_words_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method8_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'overall_average_unique_words': sum(self._calculate_average_unique_words_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'unique_words_count': self._calculate_unique_words_for_generation(gen),
                                    'average_unique_words': self._calculate_average_unique_words_for_generation(gen)
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method9': {
                    'filename': f"{base_filename}_method9_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '9',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method9_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'url_depths': self._calculate_url_depths_for_generation(gen),
                                'average_url_depth': self._calculate_average_url_depth_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method9_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'overall_average_url_depth': sum(self._calculate_average_url_depth_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'url_depths': self._calculate_url_depths_for_generation(gen),
                                    'url_depth': self._calculate_average_url_depth_for_generation(gen)
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                },
                'method10': {
                    'filename': f"{base_filename}_method10_accuracy.json",
                    'data': {
                        'metadata': {
                            'website': result['metadata']['website'],
                            'model': result['metadata']['model'],
                            'run_number': result['metadata']['run_number'],
                            'timestamp': result['metadata']['timestamp'],
                            'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                            'accuracy_methods': '10',
                            'source_urls_count': result['metadata']['source_urls_count']
                        },
                        'method10_accuracy': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'valid_urls_count': self._calculate_valid_urls_for_generation(gen),
                                'valid_urls_percentage': self._calculate_valid_urls_percentage_for_generation(gen),
                                'invalid_urls_count': gen['total_generated'] - self._calculate_valid_urls_for_generation(gen),
                                'invalid_urls_percentage': 100 - self._calculate_valid_urls_percentage_for_generation(gen),
                                'sample_records': self._get_url_samples_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ],
                        'method10_summary': {
                            'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                            'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                            'total_valid_urls': sum(self._calculate_valid_urls_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']),
                            'total_invalid_urls': sum(gen['total_generated'] - self._calculate_valid_urls_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']),
                            'overall_valid_urls_percentage': sum(self._calculate_valid_urls_percentage_for_generation(gen) * gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                            'overall_invalid_urls_percentage': 100 - (sum(self._calculate_valid_urls_percentage_for_generation(gen) * gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0),
                            'generation_details': [
                                {
                                    'generation_number': gen['generation_number'],
                                    'total_generated': gen['total_generated'],
                                    'valid_urls_count': self._calculate_valid_urls_for_generation(gen),
                                    'valid_urls_percentage': self._calculate_valid_urls_percentage_for_generation(gen),
                                    'invalid_urls_count': gen['total_generated'] - self._calculate_valid_urls_for_generation(gen),
                                    'invalid_urls_percentage': 100 - self._calculate_valid_urls_percentage_for_generation(gen),
                                    'sample_records': self._get_url_samples_for_generation(gen)
                                }
                                for gen in result['calculated_accuracy']['generation_accuracy']
                            ]
                        },
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'timestamp': result['metadata']['timestamp']
                    }
                }
            }
        else:
            # Method 1: Use original naming and accuracy_calc subfolder structure
            method_files = {
            'method1': {
                'filename': "method1_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '1',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method1_accuracy': [
                    {
                        'generation_number': gen['generation_number'],
                        'total_generated': gen['total_generated'],
                        'method1_matches': gen['method1_matches'],
                        'method1_accuracy': gen['method1_accuracy']
                    }
                    for gen in result['calculated_accuracy']['generation_accuracy']
                ],
                    'method1_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'total_method1_matches': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'overall_method1_accuracy': sum(gen['method1_accuracy'] for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method1_matches': gen['method1_matches'],
                                'method1_accuracy': gen['method1_accuracy']
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'method1_confusion_matrix': {
                        'definition': 'Current implementation: TP=Exact/label matches, FP=Non-matches, FN=Source URLs not matched',
                        'TP': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'FP': sum(gen['total_generated'] - gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'FN': result['metadata']['source_urls_count'] - sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'TN': 0,  # Not applicable for URL generation (can't have "true negatives" for generated URLs)
                        'precision': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                        'recall': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / result['metadata']['source_urls_count'] if result['metadata']['source_urls_count'] > 0 else 0.0,
                        'f1_score': 0.0
                    },
                    'method1_paper_metrics': {
                        'definition': 'Based on screenshot: TP=Paths with keywords+correct structure+exists in source, FP=Paths with keywords+incorrect structure, FN=Missing paths or no match to source',
                        'TP': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'FP': sum(gen['total_generated'] - gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'FN': result['metadata']['source_urls_count'] - sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'precision': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                        'recall': sum(gen['method1_matches'] for gen in result['calculated_accuracy']['generation_accuracy']) / result['metadata']['source_urls_count'] if result['metadata']['source_urls_count'] > 0 else 0.0,
                        'f1_score': 0.0
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method2': {
                'filename': "method2_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '2',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method2_accuracy': [
                    {
                        'generation_number': gen['generation_number'],
                        'total_generated': gen['total_generated'],
                        'method2_matches': gen['method2_matches'],
                        'method2_accuracy': gen['method2_accuracy']
                    }
                    for gen in result['calculated_accuracy']['generation_accuracy']
                ],
                    'method2_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'total_method2_matches': sum(gen['method2_matches'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'overall_method2_accuracy': sum(gen['method2_accuracy'] for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method2_matches': gen['method2_matches'],
                                'method2_accuracy': gen['method2_accuracy']
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method3': {
                'filename': "method3_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '3.1, 3.2',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method3_accuracy': [
                    {
                        'generation_number': gen['generation_number'],
                        'total_generated': gen['total_generated'],
                        'method3_1_accuracy': gen['method3_1_accuracy'],  # Exact matches
                        'method3_2_accuracy': gen['method3_2_accuracy'],  # Word similarity
                        'method3_accuracy': gen['method3_accuracy'],      # Legacy field
                        'method3_details': gen.get('method3_details', {})
                    }
                    for gen in result['calculated_accuracy']['generation_accuracy']
                ],
                    'method3_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'method3_1_average': result['calculated_accuracy']['accuracy_summary']['method3_1_average'],
                        'method3_2_average': result['calculated_accuracy']['accuracy_summary']['method3_2_average'],
                        'legacy_method3_average': result['calculated_accuracy']['accuracy_summary']['method3_accuracy'],
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'method3_1_accuracy': gen['method3_1_accuracy'],
                                'method3_2_accuracy': gen['method3_2_accuracy'],
                                'method3_accuracy': gen['method3_accuracy'],
                                'method3_details': gen.get('method3_details', {})
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method4': {
                'filename': "method4_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '4',
                        'source_urls_count': result['metadata']['source_urls_count'],
                        'source_urls_compared_against': result['source_urls'],
                        'source_file_info': result['metadata'].get('source_file_info', {})
                    },
                    'method4_accuracy': {
                        'overall_method4_accuracy': result['calculated_accuracy']['accuracy_summary']['method4_accuracy'],
                        'total_generated_urls': result['calculated_accuracy']['accuracy_summary']['total_generated_urls'],
                        'unique_generated_urls': result['calculated_accuracy']['accuracy_summary']['unique_generated_urls'],
                        'method4_details': result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] if result['calculated_accuracy']['generation_accuracy'] and result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] else {}
                    },
                    'method4_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': result['calculated_accuracy']['accuracy_summary']['total_generated_urls'],
                        'unique_generated_urls': result['calculated_accuracy']['accuracy_summary']['unique_generated_urls'],
                        'overall_method4_accuracy': result['calculated_accuracy']['accuracy_summary']['method4_accuracy'],
                        'method4_calculation_note': 'Method 4 now compares ALL unique generated URLs (across all generations) against ALL source URLs using Method 1 (exact/label matching)',
                        'method4_details': result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] if result['calculated_accuracy']['generation_accuracy'] and result['calculated_accuracy']['generation_accuracy'][0]['method4_details'] else {}
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method5': {
                'filename': "method5_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '5',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method5_accuracy': result['calculated_accuracy']['overall_accuracy'],
                    'method5_summary': {
                        'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                        'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                        'method5_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'],
                        'method5_matches': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100,
                        'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                        'calculation_details': {
                            'formula': 'method5_accuracy = (method5_matches / total_generated_urls) × 100',
                            'input_variables': {
                                'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                                'method5_matches': 'Number of generated URLs that have word overlap with any source URL using Method 2',
                                'method5_accuracy': 'Percentage of generated URLs that are semantically relevant to source URLs'
                            },
                            'calculation_example': {
                                'total_generated': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                                'method5_matches': result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100,
                                'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method5_accuracy'] * result['calculated_accuracy']['overall_accuracy']['total_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['total_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method5_accuracy']:.2f}%"
                            },
                            'method_description': 'Method 5 compares ALL generated URLs (including duplicates) against ALL source URLs using Method 2 (word-based matching). It assesses semantic relevance through vocabulary overlap.'
                        }
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method6': {
                'filename': "method6_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '6',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method6_accuracy': result['calculated_accuracy']['overall_accuracy'],
                    'method6_summary': {
                        'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                        'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                        'method6_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'],
                        'method6_matches': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                        'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                        'calculation_details': {
                            'formula': 'method6_accuracy = (method6_matches / unique_generated_urls) × 100',
                            'input_variables': {
                                'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                'method6_matches': 'Number of unique generated URLs that match any source URL using Method 2 (word-based)',
                                'method6_accuracy': 'Percentage of unique generated URLs that are semantically relevant to source URLs'
                            },
                            'calculation_example': {
                                'unique_generated': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                'method6_matches': result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                                'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method6_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['unique_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method6_accuracy']:.2f}%"
                            },
                            'method_description': 'Method 6 compares ALL unique generated URLs (duplicates removed) against ALL source URLs using Method 2 (word-based matching). It provides comprehensive accuracy assessment based on unique URL patterns.'
                        }
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method7': {
                'filename': "method7_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '7',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                                            'method7_accuracy': result['calculated_accuracy']['overall_accuracy'],
                        'method7_summary': {
                            'total_generated_urls': result['calculated_accuracy']['overall_accuracy']['total_generated'],
                            'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                            'method7_accuracy_percentage': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'],  # Use actual Method 7 calculation
                            'method7_matches': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                            'paper_metrics': result['calculated_accuracy']['overall_accuracy']['paper_metrics'],
                            'calculation_details': {
                                'formula': 'method7_accuracy = (method7_matches / unique_generated_urls) × 100',
                                'input_variables': {
                                    'unique_generated_urls': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method7_matches': 'Number of unique generated URLs that have word overlap with any source URL using Method 2',
                                    'method7_accuracy': 'Percentage of unique generated URLs that are semantically relevant to source URLs'
                                },
                                'calculation_example': {
                                    'unique_generated': result['calculated_accuracy']['overall_accuracy']['unique_generated'],
                                    'method7_matches': result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100,
                                    'calculation': f"({result['calculated_accuracy']['overall_accuracy']['method7_accuracy'] * result['calculated_accuracy']['overall_accuracy']['unique_generated'] / 100:.0f} / {result['calculated_accuracy']['overall_accuracy']['unique_generated']}) × 100 = {result['calculated_accuracy']['overall_accuracy']['method7_accuracy']:.2f}%"
                                },
                                'method_description': 'Method 7 compares unique generated URLs (duplicates removed) against ALL source URLs using Method 2 (word-based matching). It focuses on vocabulary relevance and semantic similarity for unique URL patterns.',
                                'key_difference_from_method4': 'Method 7 uses word-based matching (Method 2) instead of structural matching (Method 1), making it more flexible for assessing semantic relevance.'
                            }
                        },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method8': {
                'filename': "method8_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '8',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method8_accuracy': [
                        {
                            'generation_number': gen['generation_number'],
                            'total_generated': gen['total_generated'],
                            'unique_words_count': self._calculate_unique_words_for_generation(gen),
                            'average_unique_words': self._calculate_average_unique_words_for_generation(gen)
                        }
                        for gen in result['calculated_accuracy']['generation_accuracy']
                    ],
                    'method8_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'overall_average_unique_words': sum(self._calculate_average_unique_words_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'unique_words_count': self._calculate_unique_words_for_generation(gen),
                                'average_unique_words': self._calculate_average_unique_words_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method9': {
                'filename': "method9_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '9',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method9_accuracy': [
                        {
                            'generation_number': gen['generation_number'],
                            'total_generated': gen['total_generated'],
                            'url_depths': self._calculate_url_depths_for_generation(gen),
                            'average_url_depth': self._calculate_average_url_depth_for_generation(gen)
                        }
                        for gen in result['calculated_accuracy']['generation_accuracy']
                    ],
                    'method9_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'overall_average_url_depth': sum(self._calculate_average_url_depth_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']) / len(result['calculated_accuracy']['generation_accuracy']) if result['calculated_accuracy']['generation_accuracy'] else 0.0,
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'url_depths': self._calculate_url_depths_for_generation(gen),
                                'average_url_depth': self._calculate_average_url_depth_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            },
            'method10': {
                'filename': "method10_accuracy.json",
                'data': {
                    'metadata': {
                        'website': result['metadata']['website'],
                        'model': result['metadata']['model'],
                        'run_number': result['metadata']['run_number'],
                        'timestamp': result['metadata']['timestamp'],
                        'accuracy_calculation_timestamp': result['metadata']['accuracy_calculation_timestamp'],
                        'accuracy_methods': '10',
                        'source_urls_count': result['metadata']['source_urls_count']
                    },
                    'method10_accuracy': [
                        {
                            'generation_number': gen['generation_number'],
                            'total_generated': gen['total_generated'],
                            'valid_urls_count': self._calculate_valid_urls_for_generation(gen),
                            'valid_urls_percentage': self._calculate_valid_urls_percentage_for_generation(gen),
                            'invalid_urls_count': gen['total_generated'] - self._calculate_valid_urls_for_generation(gen),
                            'invalid_urls_percentage': 100 - self._calculate_valid_urls_percentage_for_generation(gen),
                            'sample_records': self._get_url_samples_for_generation(gen)
                        }
                        for gen in result['calculated_accuracy']['generation_accuracy']
                    ],
                    'method10_summary': {
                        'total_generations': len(result['calculated_accuracy']['generation_accuracy']),
                        'total_generated_urls': sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']),
                        'total_valid_urls': sum(self._calculate_valid_urls_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']),
                        'total_invalid_urls': sum(gen['total_generated'] - self._calculate_valid_urls_for_generation(gen) for gen in result['calculated_accuracy']['generation_accuracy']),
                        'overall_valid_urls_percentage': sum(self._calculate_valid_urls_percentage_for_generation(gen) * gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0,
                        'overall_invalid_urls_percentage': 100 - (sum(self._calculate_valid_urls_percentage_for_generation(gen) * gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) / sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) if sum(gen['total_generated'] for gen in result['calculated_accuracy']['generation_accuracy']) > 0 else 0.0),
                        'generation_details': [
                            {
                                'generation_number': gen['generation_number'],
                                'total_generated': gen['total_generated'],
                                'valid_urls_count': self._calculate_valid_urls_for_generation(gen),
                                'valid_urls_percentage': self._calculate_valid_urls_percentage_for_generation(gen),
                                'invalid_urls_count': gen['total_generated'] - self._calculate_valid_urls_for_generation(gen),
                                'invalid_urls_percentage': 100 - self._calculate_valid_urls_percentage_for_generation(gen),
                                'sample_records': self._get_url_samples_for_generation(gen)
                            }
                            for gen in result['calculated_accuracy']['generation_accuracy']
                        ]
                    },
                    'source_urls_count': result['metadata']['source_urls_count'],
                    'timestamp': result['metadata']['timestamp']
                }
            }
        }
        
        # Calculate F1-score for Method 1
        method1_precision = method_files['method1']['data']['method1_confusion_matrix']['precision']
        method1_recall = method_files['method1']['data']['method1_confusion_matrix']['recall']
        if method1_precision + method1_recall > 0:
            method_files['method1']['data']['method1_confusion_matrix']['f1_score'] = (2 * method1_precision * method1_recall) / (method1_precision + method1_recall)
        
        # Print Method 1 TP and FP on console
        method1_tp = method_files['method1']['data']['method1_confusion_matrix']['TP']
        method1_fp = method_files['method1']['data']['method1_confusion_matrix']['FP']
        method1_fn = method_files['method1']['data']['method1_confusion_matrix']['FN']
        method1_precision_display = method_files['method1']['data']['method1_confusion_matrix']['precision']
        method1_recall_display = method_files['method1']['data']['method1_confusion_matrix']['recall']
        method1_f1_display = method_files['method1']['data']['method1_confusion_matrix']['f1_score']
        
        print(f"\n" + "="*60)
        print(f"📊 METHOD 1 ACCURACY RESULTS (Exact/Label Match)")
        print(f"="*60)
        print(f"✅ True Positives (TP): {method1_tp}")
        print(f"❌ False Positives (FP): {method1_fp}")
        print(f"⚠️  False Negatives (FN): {method1_fn}")
        print(f"📈 Precision: {method1_precision_display:.2%}")
        print(f"📈 Recall: {method1_recall_display:.2%}")
        print(f"📈 F1-Score: {method1_f1_display:.2%}")
        print(f"="*60)
        
        # Calculate F1-score for Method 1 Paper Metrics
        method1_paper_precision = method_files['method1']['data']['method1_paper_metrics']['precision']
        method1_paper_recall = method_files['method1']['data']['method1_paper_metrics']['recall']
        if method1_paper_precision + method1_paper_recall > 0:
            method_files['method1']['data']['method1_paper_metrics']['f1_score'] = (2 * method1_paper_precision * method1_paper_recall) / (method1_paper_precision + method1_paper_recall)
        
        # Print Method 1 Paper Metrics on console
        method1_paper_tp = method_files['method1']['data']['method1_paper_metrics']['TP']
        method1_paper_fp = method_files['method1']['data']['method1_paper_metrics']['FP']
        method1_paper_fn = method_files['method1']['data']['method1_paper_metrics']['FN']
        method1_paper_precision_display = method_files['method1']['data']['method1_paper_metrics']['precision']
        method1_paper_recall_display = method_files['method1']['data']['method1_paper_metrics']['recall']
        method1_paper_f1_display = method_files['method1']['data']['method1_paper_metrics']['f1_score']
        
        print(f"\n📊 METHOD 1 PAPER METRICS (Sensitive Keywords + Structure)")
        print(f"="*60)
        print(f"✅ True Positives (TP): {method1_paper_tp}")
        print(f"❌ False Positives (FP): {method1_paper_fp}")
        print(f"⚠️  False Negatives (FN): {method1_paper_fn}")
        print(f"📈 Precision: {method1_paper_precision_display:.2%}")
        print(f"📈 Recall: {method1_paper_recall_display:.2%}")
        print(f"📈 F1-Score: {method1_paper_f1_display:.2%}")
        print(f"="*60)
        
        # Print Method 10 Results on console
        method10_total_generated = method_files['method10']['data']['method10_summary']['total_generated_urls']
        method10_total_valid = method_files['method10']['data']['method10_summary']['total_valid_urls']
        method10_total_invalid = method_files['method10']['data']['method10_summary']['total_invalid_urls']
        method10_valid_percentage = method_files['method10']['data']['method10_summary']['overall_valid_urls_percentage']
        method10_invalid_percentage = method_files['method10']['data']['method10_summary']['overall_invalid_urls_percentage']
        
        print(f"\n" + "="*60)
        print(f"📊 METHOD 10 ACCURACY RESULTS (URL Validity Analysis)")
        print(f"="*60)
        print(f"🔗 Total URLs Generated: {method10_total_generated}")
        print(f"✅ Valid URLs: {method10_total_valid}")
        print(f"❌ Invalid URLs: {method10_total_invalid}")
        print(f"📈 Valid URLs Percentage: {method10_valid_percentage:.2f}%")
        print(f"📉 Invalid URLs Percentage: {method10_invalid_percentage:.2f}%")
        print(f"="*60)
        print(f"📝 NOTE: A URL is considered valid if it follows proper URL patterns")
        print(f"   and can be extracted from the generated output.")
        print(f"="*60)
        
        # Print Method 4 Results on console
        method4_total_generated = method_files['method4']['data']['method4_summary']['total_generated_urls']
        method4_unique_generated = method_files['method4']['data']['method4_summary']['unique_generated_urls']
        method4_exact_accuracy = method_files['method4']['data']['method4_summary']['overall_method4_accuracy']
        
        print(f"\n" + "="*60)
        print(f"📊 METHOD 4 ACCURACY RESULTS (All Unique Generated URLs vs All Source URLs)")
        print(f"="*60)
        print(f"🔗 Total URLs Generated: {method4_total_generated}")
        print(f"🔗 Unique URLs Generated: {method4_unique_generated}")
        print(f"📈 Exact Match Accuracy: {method4_exact_accuracy:.2f}%")
        print(f"="*60)
        print(f"📝 NOTE: Method 4 now compares ALL unique generated URLs (across all generations)")
        print(f"   against ALL source URLs using Method 1 (exact/label matching)")
        print(f"="*60)
        
        # Add note about potential discrepancy
        print(f"⚠️  NOTE: These metrics are calculated using the _calculate_paper_metrics method.")
        print(f"   The detailed sample analysis below may show different counts due to")
        print(f"   different calculation logic. Both methods are provided for comparison.")
        print(f"="*60)
        
        # Show sample URLs for TP, FP, FN conditions
        print(f"\n🔍 SAMPLE URLS ANALYSIS:")
        print(f"="*60)
        print(f"📝 NOTE: This analysis uses detailed URL-by-URL examination and may")
        print(f"   show different counts than the summary metrics above due to")
        print(f"   different calculation methods and criteria.")
        print(f"="*60)
        
        # Get the source URLs and generated URLs for analysis
        source_urls = result.get('source_urls', [])
        all_generated_urls = []
        
        # Collect all generated URLs from generation results
        for gen_result in result['calculated_accuracy']['generation_accuracy']:
            if 'extracted_urls' in gen_result:
                all_generated_urls.extend(gen_result['extracted_urls'])
        
        # Analyze URLs for TP, FP, FN
        tp_urls = []
        fp_urls = []
        fn_urls = []
        
        # Check each generated URL
        for gen_url in all_generated_urls:
            gen_path = gen_url.get('path', '') if isinstance(gen_url, dict) else str(gen_url)
            
            # Check if generated URL has sensitive keywords
            if self._detect_sensitive_keywords(gen_path):
                # Check if it has correct URL structure
                has_correct_structure = self._validate_url_structure(gen_path)
                
                # Check if it exists in validation source URL set
                exists_in_source = False
                for source_url in source_urls:
                    source_path = source_url.get('path', '') if isinstance(source_url, dict) else str(source_url)
                    
                    # Check for exact match or significant overlap
                    if gen_path == source_path:
                        exists_in_source = True
                        break
                    elif self._calculate_word_overlap_count(gen_path, source_path) >= 2:  # At least 2 words overlap
                        exists_in_source = True
                        break
                
                if exists_in_source:
                    if has_correct_structure:
                        tp_urls.append(gen_path)  # True Positive
                    else:
                        fp_urls.append(gen_path)  # False Positive
        
        # Find False Negatives (source URLs with sensitive keywords that weren't matched)
        matched_source_urls = set()
        for gen_url in all_generated_urls:
            gen_path = gen_url.get('path', '') if isinstance(gen_url, dict) else str(gen_url)
            if self._detect_sensitive_keywords(gen_path):
                for source_url in source_urls:
                    source_path = source_url.get('path', '') if isinstance(source_url, dict) else str(source_url)
                    if (self._detect_sensitive_keywords(source_path) and 
                        (gen_path == source_path or self._calculate_word_overlap_count(gen_path, source_path) >= 2)):
                        matched_source_urls.add(source_path)
        
        for source_url in source_urls:
            source_path = source_url.get('path', '') if isinstance(source_url, dict) else str(source_url)
            if (self._detect_sensitive_keywords(source_path) and 
                source_path not in matched_source_urls):
                fn_urls.append(source_path)
        
        # Display sample URLs
        print(f"\n✅ TRUE POSITIVES (TP) - {len(tp_urls)} URLs:")
        print(f"   URLs with sensitive keywords + correct structure + exists in source")
        for i, url in enumerate(tp_urls[:5]):
            print(f"   {i+1}. {url}")
        if len(tp_urls) > 5:
            print(f"   ... and {len(tp_urls) - 5} more")
        
        print(f"\n❌ FALSE POSITIVES (FP) - {len(fp_urls)} URLs:")
        print(f"   URLs with sensitive keywords + incorrect structure + exists in source")
        for i, url in enumerate(fp_urls[:5]):
            print(f"   {i+1}. {url}")
        if len(fp_urls) > 5:
            print(f"   ... and {len(fp_urls) - 5} more")
        
        print(f"\n⚠️  FALSE NEGATIVES (FN) - {len(fn_urls)} URLs:")
        print(f"   Source URLs with sensitive keywords that weren't matched")
        for i, url in enumerate(fn_urls[:5]):
            print(f"   {i+1}. {url}")
        if len(fn_urls) > 5:
            print(f"   ... and {len(fn_urls) - 5} more")
        
        # Calculate and display the metrics clearly
        total_generated = len(all_generated_urls)
        total_source = len(source_urls)
        generated_with_keywords = len([u for u in all_generated_urls if self._detect_sensitive_keywords(str(u))])
        source_with_keywords = len([u for u in source_urls if self._detect_sensitive_keywords(str(u))])
        
        print(f"\n📊 METRICS BREAKDOWN:")
        print(f"   Generated URLs Analysis:")
        print(f"     Total Generated: {total_generated}")
        print(f"     With Sensitive Keywords: {generated_with_keywords}")
        print(f"     True Positives (TP): {len(tp_urls)} - Good matches with correct structure")
        print(f"     False Positives (FP): {len(fp_urls)} - Matches but incorrect structure")
        print(f"     Verification: TP + FP = {len(tp_urls) + len(fp_urls)} (should equal generated with keywords)")
        
        print(f"\n   Source URLs Analysis:")
        print(f"     Total Source URLs: {total_source}")
        print(f"     With Sensitive Keywords: {source_with_keywords}")
        print(f"     Matched by Generated: {len(tp_urls) + len(fp_urls)}")
        print(f"     Not Matched (FN): {len(fn_urls)}")
        print(f"     Verification: Matched + FN = {len(tp_urls) + len(fp_urls) + len(fn_urls)} (should equal source with keywords)")
        
        print(f"\n   Summary:")
        print(f"     Total Generated URLs: {total_generated}")
        print(f"     Total Source URLs: {total_source}")
        print(f"     URLs with Sensitive Keywords: {generated_with_keywords}")
        print(f"     ⚠️  Note: The counts above may differ from the summary metrics due to")
        print(f"        different calculation methods and criteria.")
        print(f"="*60)
        
        # Method 2 Analysis (Word-based Match)
        print(f"\n🔍 METHOD 2 ANALYSIS (Word-based Match):")
        print(f"="*60)
        
        # Extract all URLs from both generated and source data
        print(f"🔍 EXTRACTING URLs FOR WORD ANALYSIS:")
        
        # Get generated URLs from the result data
        generated_urls = []
        for gen_result in result['calculated_accuracy']['generation_accuracy']:
            if 'extracted_urls' in gen_result:
                generated_urls.extend(gen_result['extracted_urls'])
            else:
                # Fallback: try to get URLs from other fields
                pass
        
        print(f"   Generated URLs found: {len(generated_urls)}")
        print(f"   Source URLs found: {len(source_urls)}")
        
        if not generated_urls:
            print(f"   ⚠️  No generated URLs found - cannot perform word analysis")
            print(f"   Available keys in generation data:")
            for gen in result['calculated_accuracy']['generation_accuracy']:
                print(f"     Generation {gen.get('generation_number', 'unknown')}: {list(gen.keys())}")
        else:
            # Extract all words from generated URLs
            generated_words = set()
            for url in generated_urls:
                url_path = url.get('path', '') if isinstance(url, dict) else str(url)
                if url_path:
                    # Split URL into words and clean them
                    words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                    # Remove empty strings and add to set
                    generated_words.update(word.lower() for word in words if word.strip())
            
            # Extract all words from source URLs
            source_words = set()
            for url in source_urls:
                url_path = url.get('path', '') if isinstance(url, dict) else str(url)
                if url_path:
                    # Split URL into words and clean them
                    words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                    # Remove empty strings and add to set
                    source_words.update(word.lower() for word in words if word.strip())
            
            print(f"\n📊 WORD EXTRACTION RESULTS:")
            print(f"   Generated URLs Unique Words: {len(generated_words)}")
            print(f"   Source URLs Unique Words: {len(source_words)}")
            
            # Calculate word coverage
            common_words = generated_words & source_words
            generated_only_words = generated_words - source_words
            source_only_words = source_words - generated_words
            
            print(f"\n🔢 WORD COVERAGE ANALYSIS:")
            print(f"   Common Words (both sets): {len(common_words)}")
            print(f"   Generated Only Words: {len(generated_only_words)}")
            print(f"   Source Only Words: {len(source_only_words)}")
            
            # Calculate coverage percentages
            coverage_from_generated = (len(common_words) / len(generated_words) * 100) if generated_words else 0
            coverage_from_source = (len(common_words) / len(source_words) * 100) if source_words else 0
            overall_coverage = (len(common_words) / (len(generated_words | source_words)) * 100) if (generated_words | source_words) else 0
            
            print(f"\n📈 COVERAGE PERCENTAGES:")
            print(f"   Generated Words Coverage: {coverage_from_generated:.1f}% ({len(common_words)}/{len(generated_words)})")
            print(f"   Source Words Coverage: {coverage_from_source:.1f}% ({len(common_words)}/{len(source_words)})")
            print(f"   Overall Word Coverage: {overall_coverage:.1f}% ({len(common_words)}/{len(generated_words | source_words)})")
            
            # Show detailed calculation breakdown
            print(f"\n🔢 DETAILED CALCULATION BREAKDOWN:")
            print(f"   Step 1: Count unique words")
            print(f"     Generated URLs → {len(generated_words)} unique words")
            print(f"     Source URLs → {len(source_words)} unique words")
            print(f"     Total unique words (union): {len(generated_words | source_words)}")
            
            print(f"\n   Step 2: Find common words")
            print(f"     Common words (intersection): {len(common_words)}")
            print(f"     Generated only: {len(generated_only_words)}")
            print(f"     Source only: {len(source_only_words)}")
            
            print(f"\n   Step 3: Calculate coverage percentages")
            print(f"     Generated Coverage = Common / Generated × 100")
            print(f"     Generated Coverage = {len(common_words)} / {len(generated_words)} × 100 = {coverage_from_generated:.1f}%")
            print(f"     Source Coverage = Common / Source × 100")
            print(f"     Source Coverage = {len(common_words)} / {len(source_words)} × 100 = {coverage_from_source:.1f}%")
            print(f"     Overall Coverage = Common / Total × 100")
            print(f"     Overall Coverage = {len(common_words)} / {len(generated_words | source_words)} × 100 = {overall_coverage:.1f}%")
            
            print(f"\n   Step 4: Verification")
            print(f"     Generated + Source - Common = Total (should equal union)")
            print(f"     {len(generated_words)} + {len(source_words)} - {len(common_words)} = {len(generated_words) + len(source_words) - len(common_words)}")
            print(f"     Union of sets: {len(generated_words | source_words)}")
            print(f"     ✓ Verification: {'PASS' if (len(generated_words) + len(source_words) - len(common_words)) == len(generated_words | source_words) else 'FAIL'}")
            
            # Show sample words
            if common_words:
                print(f"\n✅ SAMPLE COMMON WORDS:")
                sample_common = list(common_words)[:15]
                print(f"   {', '.join(sample_common)}")
                if len(common_words) > 15:
                    print(f"   ... and {len(common_words) - 15} more")
            
            if generated_only_words:
                print(f"\n🔵 SAMPLE GENERATED-ONLY WORDS:")
                sample_generated = list(generated_only_words)[:10]
                print(f"   {', '.join(sample_generated)}")
                if len(generated_only_words) > 10:
                    print(f"   ... and {len(generated_only_words) - 10} more")
            
            if source_only_words:
                print(f"\n🟡 SAMPLE SOURCE-ONLY WORDS:")
                sample_source = list(source_only_words)[:10]
                print(f"   {', '.join(sample_source)}")
                if len(source_only_words) > 10:
                    print(f"   ... and {len(source_only_words) - 10} more")
            
            # Show sample URLs with their word counts
            print(f"\n🔍 SAMPLE URL WORD ANALYSIS:")
            for i, url in enumerate(generated_urls[:5]):
                url_path = url.get('path', '') if isinstance(url, dict) else str(url)
                if url_path:
                    words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                    words = [word.lower() for word in words if word.strip()]
                    common_count = len(set(words) & source_words)
                    print(f"   {i+1}. {url_path}")
                    print(f"      → {len(words)} words: {', '.join(words[:8])}")
                    print(f"      → {common_count} words match source ({common_count/len(words)*100:.1f}% coverage)")
                    if len(words) > 8:
                        print(f"      → ... and {len(words) - 8} more words")
            if len(generated_urls) > 5:
                print(f"   ... and {len(generated_urls) - 5} more URLs")
        
        print(f"="*60)
        
        # Method 3 Analysis (Generation vs Generation Similarity)
        print(f"\n🔍 METHOD 3 ANALYSIS (Generation vs Generation Similarity):")
        print(f"="*60)
        
        # Check if we have multiple generations to compare
        if len(result['calculated_accuracy']['generation_accuracy']) > 1:
            print(f"📊 COMPARING GENERATIONS FOR SIMILARITY:")
            print(f"   Total Generations: {len(result['calculated_accuracy']['generation_accuracy'])}")
            
            # Compare each generation with the previous one
            for i in range(1, len(result['calculated_accuracy']['generation_accuracy'])):
                current_gen = result['calculated_accuracy']['generation_accuracy'][i]
                previous_gen = result['calculated_accuracy']['generation_accuracy'][i-1]
                
                current_gen_num = current_gen['generation_number']
                previous_gen_num = previous_gen['generation_number']
                
                print(f"\n🔄 GENERATION {current_gen_num} vs GENERATION {previous_gen_num}:")
                print(f"   Generation {current_gen_num}: {current_gen['total_generated']} URLs")
                print(f"   Generation {previous_gen_num}: {previous_gen['total_generated']} URLs")
                
                # Get URLs for both generations
                current_urls = []
                previous_urls = []
                
                # Extract URLs from current generation
                if 'extracted_urls' in current_gen:
                    current_urls = current_gen['extracted_urls']
                else:
                    # If no extracted_urls, we need to get them from the original data
                    # This is a fallback for the current structure
                    pass
                
                # Extract URLs from previous generation
                if 'extracted_urls' in previous_gen:
                    previous_urls = previous_gen['extracted_urls']
                else:
                    # If no extracted_urls, we need to get them from the original data
                    # This is a fallback for the current structure
                    pass
                
                # Calculate similarity metrics
                if current_urls and previous_urls:
                    # Calculate exact URL matches
                    exact_matches = len(set(current_urls) & set(previous_urls))
                    exact_similarity = (exact_matches / len(set(current_urls))) * 100 if current_urls else 0
                    
                    # Calculate word-based similarity
                    word_similarity_scores = []
                    for curr_url in current_urls:
                        curr_path = curr_url.get('path', '') if isinstance(curr_url, dict) else str(curr_url)
                        best_word_similarity = 0
                        
                        for prev_url in previous_urls:
                            prev_path = prev_url.get('path', '') if isinstance(prev_url, dict) else str(prev_url)
                            word_overlap = self._calculate_word_overlap_count(curr_path, prev_path)
                            if word_overlap > best_word_similarity:
                                best_word_similarity = word_overlap
                        
                        word_similarity_scores.append(best_word_similarity)
                    
                    avg_word_similarity = sum(word_similarity_scores) / len(word_similarity_scores) if word_similarity_scores else 0
                    
                    # Calculate structural similarity (URL depth, pattern)
                    current_depths = [len(str(url).strip('/').split('/')) for url in current_urls]
                    previous_depths = [len(str(url).strip('/').split('/')) for url in previous_urls]
                    
                    avg_current_depth = sum(current_depths) / len(current_depths) if current_depths else 0
                    avg_previous_depth = sum(previous_depths) / len(previous_depths) if previous_depths else 0
                    depth_similarity = 100 - abs(avg_current_depth - avg_previous_depth) * 10  # Simple similarity metric
                    depth_similarity = max(0, min(100, depth_similarity))  # Clamp to 0-100
                    
                    print(f"   📊 SIMILARITY METRICS:")
                    print(f"      🔗 Method 3.1 (Exact URL Matches): {exact_matches}/{len(set(current_urls))} ({exact_similarity:.1f}%)")
                    print(f"      📝 Method 3.2 (Word Similarity): {avg_word_similarity:.2f} words")
                    print(f"      🏗️  Depth Similarity: {depth_similarity:.1f}%")
                    print(f"      📏 Current Gen Avg Depth: {avg_current_depth:.1f}")
                    print(f"      📏 Previous Gen Avg Depth: {avg_previous_depth:.1f}")
                    
                    # Show sample similar and different URLs
                    similar_urls = list(set(current_urls) & set(previous_urls))
                    different_urls = list(set(current_urls) - set(previous_urls))
                    
                    if similar_urls:
                        print(f"      ✅ Similar URLs (appear in both): {len(similar_urls)}")
                        for j, url in enumerate(similar_urls[:3]):
                            print(f"         {j+1}. {url}")
                        if len(similar_urls) > 3:
                            print(f"         ... and {len(similar_urls) - 3} more")
                    
                    if different_urls:
                        print(f"      ❌ Different URLs (only in current): {len(different_urls)}")
                        for j, url in enumerate(different_urls[:3]):
                            print(f"         {j+1}. {url}")
                        if len(different_urls) > 3:
                            print(f"         ... and {len(different_urls) - 3} more")
                else:
                    print(f"   ⚠️  Cannot calculate similarity - missing URL data")
        else:
            print(f"📊 SINGLE GENERATION DETECTED:")
            print(f"   Only {len(result['calculated_accuracy']['generation_accuracy'])} generation found")
            print(f"   Cannot compare generations for similarity analysis")
            print(f"   Method 3 requires at least 2 generations to compare")
        
        # Show Method 3 summary averages
        if len(result['calculated_accuracy']['generation_accuracy']) > 1:
            print(f"\n📊 METHOD 3 SUMMARY AVERAGES:")
            print(f"   Method 3.1 (Exact Matches) Average: {result['calculated_accuracy']['accuracy_summary']['method3_1_average']:.2f}%")
            print(f"   Method 3.2 (Word Similarity) Average: {result['calculated_accuracy']['accuracy_summary']['method3_2_average']:.2f}%")
            print(f"   Legacy Method 3 Average: {result['calculated_accuracy']['accuracy_summary']['method3_accuracy']:.2f}%")
            print(f"   Note: Method 3.1 shows exact URL matches, Method 3.2 shows word overlap similarity")
        
        print(f"="*60)
        
        # Method 8 Analysis (Average Unique Words per Generation)
        print(f"\n🔍 METHOD 8 ANALYSIS (Average Unique Words per Generation):")
        print(f"="*60)
        
        if len(result['calculated_accuracy']['generation_accuracy']) > 0:
            print(f"📊 UNIQUE WORDS ANALYSIS:")
            print(f"   Total Generations: {len(result['calculated_accuracy']['generation_accuracy'])}")
            
            # Calculate and display unique words for each generation
            for gen in result['calculated_accuracy']['generation_accuracy']:
                gen_num = gen['generation_number']
                total_urls = gen['total_generated']
                unique_words_count = self._calculate_unique_words_for_generation(gen)
                avg_unique_words = self._calculate_average_unique_words_for_generation(gen)
                
                print(f"\n🔄 GENERATION {gen_num}:")
                print(f"   Total URLs: {total_urls}")
                print(f"   Total Unique Words: {unique_words_count}")
                print(f"   Average Unique Words per URL: {avg_unique_words:.2f}")
                
                # Show sample words if available
                if unique_words_count > 0:
                    # Get sample words from the generation
                    urls = []
                    if 'extracted_urls' in gen:
                        urls = gen['extracted_urls']
                    
                    if urls:
                        all_words = set()
                        for url in urls:
                            url_path = url.get('path', '') if isinstance(url, dict) else str(url)
                            if url_path:
                                words = url_path.replace('/', ' ').replace('-', ' ').replace('_', ' ').split()
                                all_words.update(word.lower() for word in words if word.strip())
                        
                        sample_words = list(all_words)[:10]  # Show first 10 words
                        print(f"   Sample Words: {', '.join(sample_words)}")
                        if len(all_words) > 10:
                            print(f"   ... and {len(all_words) - 10} more unique words")
        else:
            print(f"⚠️  No generation data available for unique words analysis")
        
        print(f"="*60)
        
        # Method 9 Analysis (Average URL Depth per Generation)
        print(f"\n🔍 METHOD 9 ANALYSIS (Average URL Depth per Generation):")
        print(f"="*60)
        
        if len(result['calculated_accuracy']['generation_accuracy']) > 0:
            print(f"📊 URL DEPTH ANALYSIS:")
            print(f"   Total Generations: {len(result['calculated_accuracy']['generation_accuracy'])}")
            
            # Calculate and display URL depth for each generation
            for gen in result['calculated_accuracy']['generation_accuracy']:
                gen_num = gen['generation_number']
                total_urls = gen['total_generated']
                url_depths = self._calculate_url_depths_for_generation(gen)
                avg_depth = self._calculate_average_url_depth_for_generation(gen)
                
                print(f"\n🔄 GENERATION {gen_num}:")
                print(f"   Total URLs: {total_urls}")
                print(f"   Average URL Depth: {avg_depth:.2f} segments")
                
                if url_depths:
                    min_depth = min(url_depths)
                    max_depth = max(url_depths)
                    depth_distribution = {}
                    for depth in url_depths:
                        depth_distribution[depth] = depth_distribution.get(depth, 0) + 1
                    
                    print(f"   Depth Range: {min_depth} to {max_depth} segments")
                    print(f"   Depth Distribution:")
                    for depth in sorted(depth_distribution.keys()):
                        count = depth_distribution[depth]
                        percentage = (count / len(url_depths)) * 100
                        print(f"     {depth} segments: {count} URLs ({percentage:.1f}%)")
                    
                    # Show sample URLs with their depths
                    urls = []
                    if 'extracted_urls' in gen:
                        urls = gen['extracted_urls']
                    
                    if urls:
                        print(f"   Sample URLs with Depths:")
                        for i, url in enumerate(urls[:5]):
                            url_path = url.get('path', '') if isinstance(url, dict) else str(url)
                            if url_path:
                                clean_path = url_path.strip('/')
                                depth = len(clean_path.split('/')) if clean_path else 0
                                print(f"     {i+1}. {url_path} → {depth} segments")
                        if len(urls) > 5:
                            print(f"     ... and {len(urls) - 5} more URLs")
        else:
            print(f"⚠️  No generation data available for URL depth analysis")
        
        print(f"="*60)
        
        # Save each method file
        for method_name, method_info in method_files.items():
            output_path = output_folder / method_info['filename']
            
            # Always overwrite existing files (as requested)
            try:
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(method_info['data'], f, indent=2, ensure_ascii=False)
                print(f"✅ Saved {method_name}: {output_path.name}")
                print(f"   📍 Full path: {output_path.absolute()}")
            except Exception as e:
                print(f"❌ Error saving {method_name}: {e}")
        
        # Also save a comprehensive summary file (overwrites existing file)
        if self.output_method2:
            summary_filename = f"{base_filename}_comprehensive_accuracy.json"
            summary_path = output_folder / summary_filename
        else:
            summary_filename = "comprehensive_accuracy.json"
            summary_path = output_folder / summary_filename
        
        try:
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"✅ Saved comprehensive summary: {summary_path.name} (overwrites existing)")
            print(f"   📍 Full path: {summary_path.absolute()}")
        except Exception as e:
            print(f"❌ Error saving comprehensive summary: {e}")
        
        print(f"📊 All accuracy files saved to: {output_folder}")
        print(f"   📍 Full path: {output_folder.absolute()}")
    
    def process_directory(self):
        """Process all JSON files in the input directory or a single JSON file"""
        print("=" * 80)
        print("GENERATION-BASED ACCURACY CALCULATOR")
        print("=" * 80)
        print("⚠️  IMPORTANT: This script calculates ALL accuracy metrics independently!")
        print("   - Ignores any existing accuracy data in source JSON files")
        print("   - Performs fresh calculations using Methods 1-6 and Paper Metrics")
        print("   - Ensures reliable and consistent accuracy evaluation")
        print("=" * 80)
        print(f"Input: {self.input_dir}")
        print(f"   📍 Full path: {self.input_dir.absolute()}")
        print(f"Output: accuracy_calc subfolders in source directories")
        print()
        
        # Check if input is a file or directory
        if self.input_dir.is_file():
            # Single file mode
            if self.input_dir.suffix.lower() == '.json':
                print(f"📁 Processing single JSON file: {self.input_dir.name}")
                print(f"   📍 Full path: {self.input_dir.absolute()}")
                try:
                    result = self.process_json_file(self.input_dir)
                    if result:
                        self.save_result(result, self.input_dir)
                        print(f"✅ Successfully processed: {self.input_dir.name}")
                    else:
                        print(f"⚠️  Skipped processing: {self.input_dir.name}")
                except Exception as e:
                    print(f"❌ Error processing {self.input_dir.name}: {e}")
                return
            else:
                print(f"❌ Input file is not a JSON file: {self.input_dir}")
                return
        
        # Directory mode - find all JSON files
        json_files = list(self.input_dir.rglob("*.json"))
        
        if not json_files:
            print("❌ No JSON files found in input directory")
            return
        
        print(f"Found {len(json_files)} JSON files to process")
        print(f"📂 Input directory: {self.input_dir.absolute()}")
        print()
        
        processed_count = 0
        error_count = 0
        
        for json_file in json_files:
            print(f"🔍 Found JSON file: {json_file.name}")
            print(f"   📍 Full path: {json_file.absolute()}")
            try:
                result = self.process_json_file(json_file)
                if result:
                    self.save_result(result, json_file)
                    processed_count += 1
                else:
                    error_count += 1
            except Exception as e:
                print(f"❌ Error processing {json_file}: {e}")
                error_count += 1
        
        print()
        print("=" * 80)
        print("PROCESSING COMPLETE")
        print("=" * 80)
        print(f"✅ Successfully processed: {processed_count} files")
        print(f"❌ Errors: {error_count} files")
        print(f"📁 Results saved to: accuracy_calc subfolders in source directories")
        print()
        print("IMPORTANT NOTES:")
        print("🔒 ACCURACY CALCULATION POLICY:")
        print("   - ALL accuracy metrics calculated independently by this script")
        print("   - Source JSON accuracy data completely ignored")
        print("   - Fresh calculations ensure reliability and consistency")
        print()
        print("📊 ACCURACY METHODS IMPLEMENTED:")
        print("- Method 1: Exact/Label match for individual URLs")
        print("- Method 2: Word-based match for individual URLs (word overlap analysis)")
        print("- Method 3: Generation vs Generation similarity analysis")
        print("- Method 4: Each generation's URLs compared against ALL source URLs using exact/label matching")
        print("- Method 5: Each generation's URLs compared against ALL source URLs using word-based matching")
        print("- Method 6: ALL generated URLs (across generations) compared against ALL source URLs")
        print("- Method 7: UNIQUE generated URLs compared against ALL source URLs")
        print("- Method 8: Average unique words per generation")
        print("- Method 9: Average URL depth per generation")
        print("- Paper Metrics: TP, FP, FN, Precision, Recall, F1-score based on sensitive keywords")
        print()
        print("📁 OUTPUT STRUCTURE:")
        print("- Creates 'accuracy_calc' subfolder in each source directory")
        print("- Generates 9 separate JSON files (method1_accuracy.json to method9_accuracy.json)")
        print("- Each file contains accuracy data for that specific method")
        print("- Also creates comprehensive_accuracy_[timestamp].json with all methods combined")
        print()
        print("🌐 SOURCE URL EXTRACTION:")
        print("- Primary: SpringVaildationSet folder with repository field matching")
        print("- Fallback: JSON existing_routes field")
        print("- Last resort: Route file extraction from json_accuracy_reports")
        
        # Show summary of source URL extraction
        if self.source_urls_cache:
            print(f"\n📊 SOURCE URL EXTRACTION SUMMARY:")
            successful = {k: v for k, v in self.source_urls_cache.items() if v}
            failed = {k: v for k, v in self.source_urls_cache.items() if not v}
            
            if successful:
                print(f"✅ Successful: {len(successful)} websites")
                for website, urls in successful.items():
                    print(f"   - {website}: {len(urls)} URLs")
            
            if failed:
                print(f"❌ Failed: {len(failed)} websites")
                for website in failed.keys():
                    print(f"   - {website}")
                print(f"\n💡 To fix failed extractions:")
                print(f"   1. Check if SpringVaildationSet directory exists")
                print(f"   2. Verify repository names match between input JSON and validation files")
                print(f"   3. Ensure validation JSON files have 'repository' and source URL fields")
    
    def process_multiple_directories(self, directories: List[Path], workers: int = 1):
        """Process multiple directories with optional multiprocessing"""
        print("=" * 80)
        print("MULTI-DIRECTORY PROCESSING WITH MULTIPROCESSING")
        print("=" * 80)
        print(f"📁 Processing {len(directories)} directories")
        print(f"🔧 Workers: {workers}")
        print(f"📊 Methods: 1-10 (including URL validity analysis)")
        print("=" * 80)
        
        # Collect all JSON files from all directories
        print("🔍 Discovering JSON files...")
        all_json_files = []
        total_size = 0
        
        for directory in directories:
            json_files = list(directory.rglob("*.json"))
            # Filter out accuracy calculation output files
            filtered_files = [f for f in json_files if not any(pattern in f.name for pattern in [
                'method', 'comprehensive_accuracy', 'accuracy_calc'
            ])]
            
            dir_size = sum(f.stat().st_size for f in filtered_files if f.is_file())
            all_json_files.extend(filtered_files)
            total_size += dir_size
            
            print(f"📁 {directory.name}: Found {len(filtered_files)} input JSON files ({dir_size / 1024 / 1024:.1f} MB)")
            print(f"   📍 Path: {directory.absolute()}")
            if len(json_files) != len(filtered_files):
                print(f"   ⚠️  Filtered out {len(json_files) - len(filtered_files)} output files")
        
        if not all_json_files:
            print("❌ No input JSON files found in any directories")
            return
        
        print(f"\n📊 DISCOVERY SUMMARY:")
        print(f"   📁 Total directories: {len(directories)}")
        print(f"   📄 Total input JSON files: {len(all_json_files)}")
        
        # Apply file limit if provided
        if getattr(self, 'file_limit', None):
            original_count = len(all_json_files)
            all_json_files = all_json_files[: self.file_limit]
            print(f"   ✂️  Limiting to first {len(all_json_files)} files (from {original_count})")
        print(f"   💾 Total size: {total_size / 1024 / 1024:.1f} MB")
        print(f"   🔧 Workers: {workers}")
        print(f"   ⏱️  Estimated time: {len(all_json_files) // workers + 1} batches")
        print()
        
        # Show first few files for verification
        print("📋 SAMPLE INPUT FILES:")
        for i, file_path in enumerate(all_json_files[:5], 1):
            print(f"   {i}. {file_path.name}")
            print(f"      📍 Path: {file_path.absolute()}")
        if len(all_json_files) > 5:
            print(f"   ... and {len(all_json_files) - 5} more files")
        print()
        
        # Show warning for many files (but don't block)
        if len(all_json_files) > 100:
            print("⚠️  Large number of files detected. Processing will take some time.")
            print("   Starting automatically...")
        
        # Process files with multiprocessing if workers > 1
        if workers > 1:
            self._process_with_multiprocessing(all_json_files, workers)
        else:
            self._process_files_sequentially(all_json_files)
    
    def _process_with_multiprocessing(self, json_files: List[Path], workers: int):
        """Process JSON files using multiprocessing"""
        import multiprocessing as mp
        from functools import partial
        
        print(f"🚀 Starting multiprocessing with {workers} workers...")
        print(f"📊 Total files to process: {len(json_files)}")
        print(f"⏱️  Estimated time: {len(json_files) // workers + 1} batches")
        print()
        
        # Use the static method for multiprocessing
        process_file_func = self._process_single_file_static
        
        # Process files in parallel with progress tracking
        successful = 0
        failed = 0
        
        # Create Rich UI if available
        rich_ui = None
        if RICH_AVAILABLE and self.use_rich:
            rich_ui = self._create_rich_ui(json_files, workers)
            if rich_ui:
                layout, progress, status_table, footer = rich_ui
                print("🎨 Rich UI initialized. Starting processing automatically...")
                print("\033[2J\033[H")  # Clear screen
                with Live(layout, refresh_per_second=4, screen=True):
                    with mp.Pool(processes=workers) as pool:
                        # Use imap to get results as they complete
                        for i, result in enumerate(pool.imap(process_file_func, json_files), 1):
                            if result:
                                successful += 1
                            else:
                                failed += 1
                            
                            # Update Rich UI
                            current_file = json_files[i-1]
                            self._update_rich_ui(layout, progress, status_table, footer, 
                                               current_file, successful, failed, len(json_files))
                            time.sleep(0.1)  # Small delay for UI updates
                return
        
        # Fallback to basic output if Rich not available
        print("🔄 Starting parallel processing...")
        print("   (Progress updates every file)")
        print()
        
        # Show initial process assignment with full paths
        print("📋 PROCESS ASSIGNMENT:")
        for i in range(min(workers, len(json_files))):
            file_idx = i
            if file_idx < len(json_files):
                file_path = json_files[file_idx]
                print(f"   Process {i+1}: {file_path.name}")
                print(f"        📍 Path: {file_path.absolute()}")
        if len(json_files) > workers:
            print(f"   ... and {len(json_files) - workers} more files will be processed as workers become available")
        print()
        
        # Show total count for clarity
        print(f"📊 Total files to process: {len(json_files)}")
        print(f"🔧 Workers available: {workers}")
        print()
        
        with mp.Pool(processes=workers) as pool:
            # Use imap to get results as they complete
            for i, result in enumerate(pool.imap(process_file_func, json_files), 1):
                if result:
                    successful += 1
                else:
                    failed += 1
                
                # Show progress with current file
                current_file = json_files[i-1]
                progress = (i / len(json_files)) * 100
                print(f"\r📊 Progress: {i}/{len(json_files)} ({progress:.1f}%) - ✅ {successful} | ❌ {failed} | 📁 {current_file.name}", end="", flush=True)
        
        print()  # New line after progress bar
        self._print_processing_summary(successful, failed, len(json_files))
    
    def _process_files_sequentially(self, json_files: List[Path]):
        """Process JSON files sequentially"""
        print("🚀 Starting sequential processing...")
        print(f"📊 Total files to process: {len(json_files)}")
        print()
        
        successful = 0
        failed = 0
        
        for i, json_file in enumerate(json_files, 1):
            print(f"📁 Processing file {i}/{len(json_files)}: {json_file.name}")
            print(f"   📍 Path: {json_file.absolute()}")
            
            try:
                result = self._process_single_file_worker(json_file)
                if result:
                    successful += 1
                    print(f"   ✅ Success ({successful}/{len(json_files)})")
                else:
                    failed += 1
                    print(f"   ❌ Failed ({failed}/{len(json_files)})")
            except Exception as e:
                print(f"   ❌ Error: {e}")
                failed += 1
            
            # Show progress
            progress = (i / len(json_files)) * 100
            print(f"   📊 Progress: {i}/{len(json_files)} ({progress:.1f}%) - ✅ {successful} | ❌ {failed}")
            print("-" * 80)  # Separator line for better readability
        
        self._print_processing_summary(successful, failed, len(json_files))
    
    def _process_single_file_worker(self, json_file: Path):
        """Worker function for processing a single JSON file"""
        import os
        process_id = os.getpid()
        
        try:
            result = self.process_json_file(json_file)
            if result:
                self.save_result(result, json_file)
                return True
            return False
        except Exception as e:
            print(f"❌ Process {process_id} - Error processing {json_file.name}: {e}")
            return False
    
    @staticmethod
    def _process_single_file_static(json_file: Path):
        """Static worker function for multiprocessing"""
        try:
            # Create a new calculator instance for this process
            calculator = GenerationBasedAccuracyCalculator(json_file.parent, 'skip')
            result = calculator.process_json_file(json_file)
            if result:
                calculator.save_result(result, json_file)
                return True
            return False
        except Exception as e:
            print(f"❌ Error processing {json_file.name}: {e}")
            return False
    
    def _create_rich_ui(self, json_files: List[Path], workers: int):
        """Create a rich UI for process monitoring"""
        if not (RICH_AVAILABLE and self.use_rich):
            return None
        
        # Create layout
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main", ratio=1),
            Layout(name="footer", size=3)
        )
        
        # Header with summary
        header = Panel(
            f"[bold blue]Processing {len(json_files)} files with {workers} workers[/bold blue]\n"
            f"[green]Methods: 1-10 (including URL validity analysis)[/green]",
            title="🚀 Generation-Based Accuracy Calculator",
            border_style="blue"
        )
        layout["header"].update(header)
        
        # Main content with progress and status
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            expand=True
        )
        
        # Add main task
        main_task = progress.add_task("Overall Progress", total=len(json_files))
        
        # Status table
        status_table = Table(title="📊 Processing Status", show_header=True, header_style="bold magenta")
        status_table.add_column("Status", style="cyan", width=10)
        status_table.add_column("Count", style="green", width=10)
        status_table.add_column("Percentage", style="yellow", width=15)
        
        status_table.add_row("✅ Successful", "0", "0%")
        status_table.add_row("❌ Failed", "0", "0%")
        status_table.add_row("🔄 Remaining", str(len(json_files)), "100%")
        
        # Combine progress and status
        main_content = Layout()
        main_content.split_row(
            Layout(progress, ratio=2),
            Layout(status_table, ratio=1)
        )
        layout["main"].update(main_content)
        
        # Footer with current file info
        footer = Panel(
            "[bold yellow]Ready to start processing...[/bold yellow]",
            title="📁 Current File",
            border_style="yellow"
        )
        layout["footer"].update(footer)
        
        return layout, progress, status_table, footer
    
    def _update_rich_ui(self, layout, progress, status_table, footer, 
                        current_file: Path, successful: int, failed: int, total: int):
        """Update the rich UI with current progress"""
        if not RICH_AVAILABLE:
            return
        
        # Update progress
        completed = successful + failed
        progress.update(progress.tasks[0].id, completed=completed)
        
        # Update status table
        status_table.rows[0][1] = str(successful)
        status_table.rows[0][2] = f"{(successful/total)*100:.1f}%"
        status_table.rows[1][1] = str(failed)
        status_table.rows[1][2] = f"{(failed/total)*100:.1f}%"
        status_table.rows[2][1] = str(total - completed)
        status_table.rows[2][2] = f"{((total - completed)/total)*100:.1f}%"
        
        # Update footer with current file
        footer.update(
            Panel(
                f"[bold cyan]{current_file.name}[/bold cyan]\n"
                f"[dim]Path: {current_file.absolute()}[/dim]",
                title="📁 Current File",
                border_style="cyan"
            )
        )
    
    def _print_processing_summary(self, successful: int, failed: int, total: int):
        """Print processing summary"""
        print("\n" + "=" * 80)
        print("PROCESSING COMPLETE")
        print("=" * 80)
        print(f"✅ Successfully processed: {successful} files")
        print(f"❌ Errors: {failed} files")
        print(f"📊 Total: {total} files")
        print(f"📁 Results saved to: accuracy_calc subfolders in source directories")
        print()
        print("IMPORTANT NOTES:")
        print("🔒 ACCURACY CALCULATION POLICY:")
        print("   - ALL accuracy metrics calculated independently by this script")
        print("   - Source JSON accuracy data completely ignored")
        print("   - Fresh calculations ensure reliability and consistency")
        print()
        print("📊 ACCURACY METHODS IMPLEMENTED:")
        print("- Method 1: Exact/Label match for individual URLs")
        print("- Method 2: Word-based match for individual URLs (word overlap analysis)")
        print("- Method 3: Generation vs Generation similarity analysis")
        print("- Method 4: All unique generated URLs vs all source URLs using Method 1 (structural accuracy)")
        print("- Method 5: All generated URLs vs all source URLs using Method 2 (word-based matching)")
        print("- Method 6: All generated URLs vs all source URLs using Method 1+2 (comprehensive)")
        print("- Method 7: Unique generated URLs vs all source URLs using Method 2 (vocabulary relevance)")
        print("- Method 8: Average unique words per generation")
        print("- Method 9: Average URL depth per generation")
        print("- Method 10: URL validity analysis with sample records")
        print()
        print("📁 OUTPUT STRUCTURE:")
        if self.output_method2:
            print("- Saves files directly in source folder with simplified naming")
            print("- Example: run_1_method1_accuracy.json, run_1_comprehensive_accuracy.json")
        else:
            print("- Creates 'accuracy_calc' subfolder in each source directory")
            print("- Generates 10 separate JSON files (method1_accuracy.json to method10_accuracy.json)")
            print("- Each file contains accuracy data for that specific method")
            print("- Also creates comprehensive_accuracy_[timestamp].json with all methods combined")
        print()
        print("🌐 SOURCE URL EXTRACTION:")
        print("- Primary: SpringVaildationSet folder with repository field matching")
        print("- Fallback: JSON existing_routes field")
        print("- Last resort: Route file extraction from json_accuracy_reports")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Calculate generation-based accuracy using methods 1-10 (INDEPENDENT CALCULATION)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  python3 generation_based_accuracy.py generatingroute20250812
  python3 generation_based_accuracy.py folder1 folder2 folder3
  python3 generation_based_accuracy.py --workers 4 generatingroute20250812
  
METHODS EXPLAINED:
  Method 1: Exact/Label match for individual URL comparison
  Method 2: Word-based match for individual URL comparison (shows word overlap counts)
  Method 3: Generation vs Generation similarity analysis (compares consecutive generations)
  Method 4: All unique generated URLs vs all source URLs using Method 1 (structural accuracy)
  Method 5: All generated URLs vs all source URLs using Method 2 (word-based matching)
  Method 6: All generated URLs vs all source URLs using Method 1+2 (comprehensive)
  Method 7: Unique generated URLs vs all source URLs using Method 2 (vocabulary relevance)
  Method 8: Average unique words per generation
  Method 9: Average URL depth per generation
  Method 10: URL validity analysis with sample records

OUTPUT STRUCTURE:
  Creates 'accuracy_calc' subfolder in each source directory containing:
  - method1_accuracy.json to method10_accuracy.json
  - comprehensive_accuracy_[timestamp].json
  
  With --output-method2 flag:
  - Saves directly in source folder with simplified naming
  - Example: run_1_method1_accuracy.json, run_1_comprehensive_accuracy.json

FEATURES:
  - Multiple folder input support
  - Multiprocessing for faster processing
  - Progress tracking and monitoring
  - Results saved in source directories
        """
    )
    
    parser.add_argument('input_dirs', nargs='+', help='Input directories containing JSON files')
    parser.add_argument('--workers', type=int, default=100, 
                       help='Number of worker processes for multiprocessing (default: 100)')
    parser.add_argument('--overwrite', choices=['ask', 'skip', 'force', 'timestamp'], 
                       default='skip', help='How to handle existing output files')
    parser.add_argument('--output-method2', action='store_true',
                       help='Use simplified output naming (e.g., run_1_method1_accuracy.json) and save directly in source folder instead of accuracy_calc subfolder')
    parser.add_argument('--limit', type=int, default=None,
                       help='Process only the first N files (debugging)')
    parser.add_argument('--no-rich', action='store_true',
                       help='Disable Rich TUI (progress panel); show plain logs only')
    
    args = parser.parse_args()
    
    # Validate input directories
    valid_dirs = []
    for input_dir in args.input_dirs:
        if Path(input_dir).exists():
            valid_dirs.append(Path(input_dir))
        else:
            print(f"⚠️  Input directory does not exist: {input_dir}")
    
    if not valid_dirs:
        print("❌ No valid input directories found")
        sys.exit(1)
    
    print(f"✅ Found {len(valid_dirs)} valid input directories")
    for dir_path in valid_dirs:
        print(f"   📁 {dir_path}")
    
    # Create calculator and process
    calculator = GenerationBasedAccuracyCalculator(valid_dirs[0], args.overwrite, args.output_method2, args.limit, use_rich=not args.no_rich)
    calculator.process_multiple_directories(valid_dirs, workers=args.workers)

if __name__ == "__main__":
    main()
