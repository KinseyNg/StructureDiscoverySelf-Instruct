#!/usr/bin/env python3
"""
Program to calculate average values for each method across all models and generate LaTeX tables.

This program:
1. Scans the model_accuracy_report directory structure
2. Extracts metrics from methodX_accuracy.json files
3. Calculates website-level averages for each method within each model
4. Calculates model-level averages across all websites within that model
5. Outputs JSON results for EACH METHOD under each model folder
6. Generates LaTeX tables with proper metric extraction for each method

METHOD-SPECIFIC METRICS (Based on generation_based_accuracy.py design):
========================================================

Method 1 (Exact/Exact Label Match):
- Primary: method1_accuracy (per-generation accuracy)
- Summary: overall_method1_accuracy (overall accuracy across all generations)
- Paper Metrics: precision, recall, f1_score, tp (from confusion matrix)
- Additional: source_urls_count, confusion_matrix (TP, FP, FN, TN)
- Purpose: Structural correctness and exact URL matching

Method 2 (Word-based Match):
- Primary: method2_accuracy (per-generation accuracy)
- Summary: overall_method2_accuracy (overall accuracy across all generations)
- Paper Metrics: precision, recall, f1_score, tp (from confusion matrix)
- Purpose: Semantic relevance and vocabulary overlap

Method 3 (Generation vs Generation Similarity):
- Primary: method3_accuracy (per-generation accuracy)
- Summary: overall_method3_accuracy (overall accuracy across all generations)
- Additional: exact_similarity_percentage, average_word_similarity
- Depth Analysis: current_avg_depth, previous_avg_depth, depth_difference
- Purpose: Model consistency across generations

Method 4 (All Unique Generated URLs vs All Source URLs - Method 1):
- Primary: method4_accuracy (overall accuracy)
- Summary: method4_accuracy_percentage
- Additional: total_generated_urls, unique_generated_urls
- Duplication Analysis: total_duplicates, duplicate_percentage
- Purpose: Structural accuracy of unique URLs

Method 5 (Generation vs All Source URLs - Method 2):
- Primary: method5_accuracy (overall accuracy)
- Summary: method5_accuracy_percentage
- Additional: total_generated_urls, unique_generated_urls
- Purpose: Semantic relevance of all generated URLs

Method 6 (All Generated URLs vs All Source URLs):
- Primary: method6_accuracy (overall accuracy)
- Summary: method6_accuracy_percentage
- Additional: total_generated_urls, unique_generated_urls
- Purpose: Comprehensive accuracy assessment

Method 7 (Unique Generated URLs vs All Source URLs - Method 2):
- Primary: method7_accuracy (overall accuracy)
- Summary: method7_accuracy_percentage
- Additional: total_generated_urls, unique_generated_urls
- Purpose: Vocabulary relevance of unique URLs

Method 8 (Average Unique Words per Record):
- Primary: average_unique_words (per-generation)
- Summary: overall_average_unique_words
- Additional: total_generated, unique_words_count
- Purpose: URL complexity and diversity assessment

Method 9 (Average Length of Generated URLs):
- Primary: average_url_depth (per-generation)
- Summary: overall_average_url_depth
- Additional: total_generated, url_depths array
- Purpose: URL depth and structure analysis

Method 10 (URL Validity Analysis):
- Primary: valid_urls_percentage (per-generation)
- Summary: overall_valid_urls_percentage
- Additional: total_urls, valid_urls, invalid_urls
- Purpose: URL format quality assessment
"""

import os
import json
import re
import argparse
import sys
from collections import defaultdict
from typing import Dict, List, Any, Tuple
import statistics
from pathlib import Path
from datetime import datetime
import time


class MethodAverageCalculator:
    def __init__(self, base_dir: str = "model_accuracy_report"):
        self.base_dir = Path(base_dir)
        self.methods = list(range(1, 11))  # Methods 1-10
        self.results = {}
        self.model_categories = {}
        self.model_data = {}
        self.log_entries = []
        print(f"🐌 Sequential processing enabled (multiprocessing removed due to crashes)")
        
    def categorize_model(self, model_name: str) -> Tuple[str, str]:
        """
        Categorize model by name and return (base_name, category).
        
        Categories:
        - raw = BaseLineModel (baseline/untrained)
        - fixed = Fine-tunedModel (fine-tuned)
        - seeddialog = SeedDataset (seed dataset trained)
        """
        base_name = ""
        category = ""
        
        # Extract base model name - IMPORTANT: Check distilgpt2 first to avoid confusion with gpt2
        if "distilgpt2" in model_name.lower():
            base_name = "DistilGPT"  # Separate from GPT-2
        elif "gpt2" in model_name.lower():
            base_name = "GPT-2"
        elif "falcon" in model_name.lower():
            base_name = "Falcon"
        elif "qwen3-4b" in model_name.lower():
            base_name = "Qwen3-4B"
        elif "qwen3-0.6b" in model_name.lower():
            base_name = "Qwen3-0.6B"
        elif "tinyllama" in model_name.lower():
            base_name = "TinyLlama"
        elif "microsoft-phi2" in model_name.lower() or "microsoft_phi-2" in model_name.lower():
            base_name = "Microsoft Phi-2"
        else:
            base_name = "Unknown"
        
        # Determine category - IMPORTANT: Check in specific order
        if "raw" in model_name.lower():
            category = "BaseLineModel"  # raw = baseline/untrained
        elif "seeddialog" in model_name.lower():
            category = "SeedDataset"  # seeddialog = seed dataset model (takes precedence over fixed)
        elif "distributed" in model_name.lower():
            category = "Fine-tunedModel"  # distributed = fine-tuned model
        elif "fixed" in model_name.lower():
            category = "Fine-tunedModel"  # fixed = fine-tuned
        else:
            # Default category based on model name patterns
            if any(x in model_name.lower() for x in ["baseline"]):
                category = "BaseLineModel"
            else:
                category = "Unknown"
        
        return base_name, category
        
    def extract_basic_metrics(self, data: Dict[str, Any], method_num: int) -> Dict[str, Any]:
        """Extract basic metrics for methods 2, 5, 6, 7."""
        metrics = {}
        
        method_key = f"method{method_num}_accuracy"
        method_summary_key = f"method{method_num}_summary"
        
        if method_key in data:
            method_data = data[method_key]
            
            # Handle different data structures for different methods
            if isinstance(method_data, list):
                # Methods like 1, 2, 3 have array structure with per-generation data
                if method_data:
                    # Extract accuracy values from the array
                    accuracies = [item.get(f'method{method_num}_accuracy', 0) for item in method_data if isinstance(item, dict)]
                    if accuracies:
                        metrics['method_accuracy'] = statistics.mean(accuracies)
                        metrics['total_generations'] = len(method_data)
                        metrics['total_generated_urls'] = sum(item.get('total_generated', 0) for item in method_data if isinstance(item, dict))
                    else:
                        metrics['method_accuracy'] = 0.0
                        metrics['total_generations'] = 0
                        metrics['total_generated_urls'] = 0
                else:
                    metrics['method_accuracy'] = 0.0
                    metrics['total_generations'] = 0
                    metrics['total_generated_urls'] = 0
            else:
                # Methods like 4, 5, 6, 7, 8, 9, 10 have direct structure
                metrics['method_accuracy'] = method_data.get(f'method{method_num}_accuracy', 0.0)
                metrics['total_generated'] = method_data.get('total_generated', 0)
                metrics['unique_generated'] = method_data.get('unique_generated', 0)
        
        # Extract summary metrics if available
        if method_summary_key in data:
            summary = data[method_summary_key]
            if isinstance(summary, dict):
                # Extract overall accuracy from summary based on method
                if method_num in [1, 2, 3]:
                    overall_key = f'overall_method{method_num}_accuracy'
                    if overall_key in summary:
                        metrics['overall_accuracy'] = summary[overall_key]
                    else:
                        metrics['overall_accuracy'] = metrics.get('method_accuracy', 0.0)
                elif method_num in [4, 5, 6, 7]:
                    alt_key = f'method{method_num}_accuracy_percentage'
                    if alt_key in summary:
                        metrics['overall_accuracy'] = summary[alt_key]
                    else:
                        metrics['overall_accuracy'] = metrics.get('method_accuracy', 0.0)
                else:
                    metrics['overall_accuracy'] = metrics.get('method_accuracy', 0.0)
                
                # Extract other summary metrics
                metrics['total_generated_urls'] = summary.get('total_generated_urls', metrics.get('total_generated_urls', 0))
                metrics['total_generations'] = summary.get('total_generations', metrics.get('total_generations', 0))
        
        # Extract method-specific key metrics based on actual available data
        if method_num == 1:
            # Method 1: Extract confusion matrix and paper metrics if available
            confusion_key = "method1_confusion_matrix"
            if confusion_key in data:
                confusion = data[confusion_key]
                if isinstance(confusion, dict):
                    metrics['confusion_matrix'] = {
                        'TP': confusion.get('TP', 0),
                        'FP': confusion.get('FP', 0),
                        'FN': confusion.get('FN', 0),
                        'TN': confusion.get('TN', 0),
                        'precision': confusion.get('precision', 0.0),
                        'recall': confusion.get('recall', 0.0),
                        'f1_score': confusion.get('f1_score', 0.0)
                    }
            
            # Extract paper metrics if available
            paper_metrics_key = "method1_paper_metrics"
            if paper_metrics_key in data:
                paper_metrics = data[paper_metrics_key]
                if isinstance(paper_metrics, dict):
                    metrics['paper_metrics'] = {
                        'tp': paper_metrics.get('tp', 0),
                        'precision': paper_metrics.get('precision', 0.0),
                        'recall': paper_metrics.get('recall', 0.0),
                        'f1_score': paper_metrics.get('f1_score', 0.0)
                    }
        
        elif method_num == 2:
            # Method 2: Extract generation-level accuracy data
            # No special metrics available, just basic accuracy data
            pass
        
        elif method_num == 3:
            # Method 3: Extract word similarity analysis and depth analysis (KEY FEATURES)
            method3_key = "method3_accuracy"
            if method3_key in data and isinstance(data[method3_key], list):
                method3_data = data[method3_key]
                
                # Collect word similarity metrics from each generation
                word_overlaps = []
                current_depths = []
                previous_depths = []
                depth_differences = []
                total_current_urls = []
                total_previous_urls = []
                total_current_unique_urls = []
                total_previous_unique_urls = []
                
                for generation in method3_data:
                    if isinstance(generation, dict) and 'method3_details' in generation:
                        details = generation['method3_details']
                        if details is None:
                            continue
                        
                        # Extract word overlap analysis (KEY FEATURE)
                        if 'average_word_similarity' in details:
                            word_overlaps.append(details['average_word_similarity'])
                        
                        # Extract depth analysis (KEY FEATURE)
                        if 'depth_analysis' in details and details['depth_analysis'] is not None:
                            depth_analysis = details['depth_analysis']
                            if 'current_avg_depth' in depth_analysis:
                                current_depths.append(depth_analysis['current_avg_depth'])
                            if 'previous_avg_depth' in depth_analysis:
                                previous_depths.append(depth_analysis['previous_avg_depth'])
                            if 'depth_difference' in depth_analysis:
                                depth_differences.append(depth_analysis['depth_difference'])
                        
                        # Extract URL count statistics
                        if 'total_current_urls' in details:
                            total_current_urls.append(details['total_current_urls'])
                        if 'total_previous_urls' in details:
                            total_previous_urls.append(details['total_previous_urls'])
                        if 'total_current_unique_urls' in details:
                            total_current_unique_urls.append(details['total_current_unique_urls'])
                        if 'total_previous_unique_urls' in details:
                            total_previous_unique_urls.append(details['total_previous_unique_urls'])
                
                # Calculate averages for word similarity analysis
                if word_overlaps:
                    metrics['word_similarity_analysis'] = {
                        'avg_word_overlap': statistics.mean(word_overlaps),
                        'min_word_overlap': min(word_overlaps),
                        'max_word_overlap': max(word_overlaps),
                        'std_word_overlap': statistics.stdev(word_overlaps) if len(word_overlaps) > 1 else 0.0
                    }
                
                # Calculate averages for depth analysis
                if current_depths:
                    metrics['depth_analysis'] = {
                        'avg_current_depth': statistics.mean(current_depths),
                        'min_current_depth': min(current_depths),
                        'max_current_depth': max(current_depths)
                    }
                
                if previous_depths:
                    metrics['depth_analysis'].update({
                        'avg_previous_depth': statistics.mean(previous_depths),
                        'min_previous_depth': min(previous_depths),
                        'max_previous_depth': max(previous_depths)
                    })
                
                if depth_differences:
                    metrics['depth_analysis'].update({
                        'avg_depth_difference': statistics.mean(depth_differences),
                        'min_depth_difference': min(depth_differences),
                        'max_depth_difference': max(depth_differences)
                    })
                
                # Calculate averages for URL statistics
                if total_current_urls:
                    metrics['url_statistics'] = {
                        'avg_total_current_urls': statistics.mean(total_current_urls),
                        'avg_total_previous_urls': statistics.mean(total_previous_urls) if total_previous_urls else 0,
                        'avg_current_unique_urls': statistics.mean(total_current_unique_urls) if total_current_unique_urls else 0,
                        'avg_previous_unique_urls': statistics.mean(total_previous_unique_urls) if total_previous_unique_urls else 0
                    }
                
                metrics['total_generations'] = len(method3_data)
        
        elif method_num == 4:
            # Method 4: Extract comprehensive duplication analysis (KEY FEATURE)
            method4_key = "method4_accuracy"
            if method4_key in data:
                method4_data = data[method4_key]
                if isinstance(method4_data, dict):
                    # Extract basic accuracy metrics
                    metrics['method4_accuracy'] = method4_data.get('overall_method4_accuracy', 0.0)
                    metrics['total_generated_urls'] = method4_data.get('total_generated_urls', 0)
                    metrics['unique_generated_urls'] = method4_data.get('unique_generated_urls', 0)
                    
                    # Extract detailed duplication analysis from method4_details
                    if 'method4_details' in method4_data:
                        details = method4_data['method4_details']
                        
                        # Core duplication metrics
                        if 'duplicate_analysis' in details:
                            duplicate_analysis = details['duplicate_analysis']
                            metrics['duplication_analysis'] = {
                                'total_duplicates': duplicate_analysis.get('total_duplicates', 0),
                                'duplicate_percentage': duplicate_analysis.get('duplicate_percentage', 0.0)
                            }
                        
                        # URL matching statistics
                        metrics['url_matching'] = {
                            'matched_urls_count': details.get('matched_urls_count', 0),
                            'unmatched_urls_count': details.get('unmatched_urls_count', 0),
                            'source_urls_count': details.get('source_urls_count', 0)
                        }
                        
                        # Extract individual URL duplication patterns
                        if 'unmatched_urls' in details and isinstance(details['unmatched_urls'], list):
                            unmatched_urls = details['unmatched_urls']
                            if unmatched_urls:
                                # Calculate duplication statistics
                                duplicate_counts = [url.get('duplicate_count', 0) for url in unmatched_urls if isinstance(url, dict)]
                                if duplicate_counts:
                                    metrics['duplication_patterns'] = {
                                        'total_unique_urls': len(unmatched_urls),
                                        'avg_duplicates_per_url': statistics.mean(duplicate_counts),
                                        'max_duplicates_per_url': max(duplicate_counts),
                                        'min_duplicates_per_url': min(duplicate_counts),
                                        'highly_duplicated_urls': len([c for c in duplicate_counts if c > 100]),  # URLs with >100 duplicates
                                        'moderately_duplicated_urls': len([c for c in duplicate_counts if 10 <= c <= 100]),  # URLs with 10-100 duplicates
                                        'low_duplicated_urls': len([c for c in duplicate_counts if 1 < c < 10]),  # URLs with 2-9 duplicates
                                        'single_occurrence_urls': len([c for c in duplicate_counts if c == 1])  # URLs appearing only once
                                    }
                                
                                # Identify top duplicated URLs
                                sorted_urls = sorted(unmatched_urls, key=lambda x: x.get('duplicate_count', 0), reverse=True)
                                top_duplicated = sorted_urls[:10]  # Top 10 most duplicated
                                metrics['top_duplicated_urls'] = [
                                    {
                                        'url': url.get('generated_url', ''),
                                        'duplicate_count': url.get('duplicate_count', 0)
                                    }
                                    for url in top_duplicated
                                ]
            
            # Also extract from method4_summary for additional details
            summary_key = "method4_summary"
            if summary_key in data:
                summary = data[summary_key]
                if isinstance(summary, dict):
                    metrics['overall_accuracy'] = summary.get('overall_method4_accuracy', 0.0)
                    metrics['total_generations'] = summary.get('total_generations', 0)
                    
                    # Extract summary-level duplication details if not already extracted
                    if 'method4_details' in summary and 'duplication_analysis' not in metrics:
                        details = summary['method4_details']
                        if 'duplicate_analysis' in details:
                            duplicate_analysis = details['duplicate_analysis']
                            metrics['duplication_analysis'] = {
                                'total_duplicates': duplicate_analysis.get('total_duplicates', 0),
                                'duplicate_percentage': duplicate_analysis.get('duplicate_percentage', 0.0)
                            }
        
        elif method_num in [5, 6]:
            # Methods 5 & 6: Extract paper metrics from embedded location
            method_key = f'method{method_num}_accuracy'
            if method_key in data:
                method_data = data[method_key]
                if isinstance(method_data, dict) and 'paper_metrics' in method_data:
                    paper_metrics = method_data['paper_metrics']
                    metrics['paper_metrics'] = {
                        'tp': paper_metrics.get('tp', 0),
                        'precision': paper_metrics.get('precision', 0.0),
                        'recall': paper_metrics.get('recall', 0.0),
                        'f1_score': paper_metrics.get('f1_score', 0.0)
                    }
            
            # Also check summary for paper metrics
            summary_key = f'method{method_num}_summary'
            if summary_key in data:
                summary = data[summary_key]
                if isinstance(summary, dict) and 'paper_metrics' in summary:
                    paper_metrics = summary['paper_metrics']
                    metrics['paper_metrics'] = {
                        'tp': paper_metrics.get('tp', 0),
                        'precision': paper_metrics.get('precision', 0.0),
                        'recall': paper_metrics.get('recall', 0.0),
                        'f1_score': paper_metrics.get('f1_score', 0.0)
                    }
        
        elif method_num == 7:
            # Method 7: No special metrics identified yet
            pass
        
        # Extract method-specific additional metrics
        if method_num == 8:  # Average Unique Words
            if isinstance(method_data, list):
                word_counts = [item.get('unique_words', 0) for item in method_data if isinstance(item, dict)]
                if word_counts:
                    metrics['average_unique_words'] = statistics.mean(word_counts)
        
        elif method_num == 9:  # Average URL Length (KEY FEATURE)
            if isinstance(method_data, list):
                # Extract comprehensive URL length analysis
                length_data = []
                total_lengths = []
                min_lengths = []
                max_lengths = []
                
                for item in method_data:
                    if isinstance(item, dict):
                        # Collect various length metrics
                        if 'average_length' in item:
                            length_data.append(item['average_length'])
                        if 'total_length' in item:
                            total_lengths.append(item['total_length'])
                        if 'min_length' in item:
                            min_lengths.append(item['min_length'])
                        if 'max_length' in item:
                            max_lengths.append(item['max_length'])
                
                # Calculate comprehensive length statistics
                if length_data:
                    metrics['url_length_analysis'] = {
                        'avg_url_length': statistics.mean(length_data),
                        'min_avg_length': min(length_data),
                        'max_avg_length': max(length_data),
                        'std_url_length': statistics.stdev(length_data) if len(length_data) > 1 else 0.0
                    }
                
                if total_lengths:
                    metrics['url_length_analysis']['total_length_stats'] = {
                        'avg_total_length': statistics.mean(total_lengths),
                        'min_total_length': min(total_lengths),
                        'max_total_length': max(total_lengths)
                    }
                
                if min_lengths:
                    metrics['url_length_analysis']['min_length_stats'] = {
                        'avg_min_length': statistics.mean(min_lengths),
                        'min_min_length': min(min_lengths),
                        'max_min_length': max(min_lengths)
                    }
                
                if max_lengths:
                    metrics['url_length_analysis']['max_length_stats'] = {
                        'avg_max_length': statistics.mean(max_lengths),
                        'min_max_length': min(max_lengths),
                        'max_max_length': max(max_lengths)
                    }
        
        elif method_num == 10:  # URL Validity Analysis (KEY FEATURE)
            if isinstance(method_data, list):
                # Extract comprehensive URL validity analysis
                validity_percentages = []
                valid_counts = []
                invalid_counts = []
                total_urls = []
                validation_details = []
                
                for item in method_data:
                    if isinstance(item, dict):
                        # Collect validity metrics
                        if 'valid_urls_percentage' in item:
                            validity_percentages.append(item['valid_urls_percentage'])
                        if 'valid_urls_count' in item:
                            valid_counts.append(item['valid_urls_count'])
                        if 'invalid_urls_count' in item:
                            invalid_counts.append(item['invalid_urls_count'])
                        if 'total_urls' in item:
                            total_urls.append(item['total_urls'])
                        
                        # Collect detailed validation information if available
                        if 'validation_details' in item and isinstance(item['validation_details'], dict):
                            validation_details.append(item['validation_details'])
                
                # Calculate comprehensive validity statistics
                if validity_percentages:
                    metrics['url_validity_analysis'] = {
                        'avg_validity_percentage': statistics.mean(validity_percentages),
                        'min_validity_percentage': min(validity_percentages),
                        'max_validity_percentage': max(validity_percentages),
                        'std_validity_percentage': statistics.stdev(validity_percentages) if len(validity_percentages) > 1 else 0.0
                    }
                
                if valid_counts:
                    metrics['url_validity_analysis']['valid_urls_stats'] = {
                        'avg_valid_urls': statistics.mean(valid_counts),
                        'min_valid_urls': min(valid_counts),
                        'max_valid_urls': max(valid_counts),
                        'total_valid_urls': sum(valid_counts)
                    }
                
                if invalid_counts:
                    metrics['url_validity_analysis']['invalid_urls_stats'] = {
                        'avg_invalid_urls': statistics.mean(invalid_counts),
                        'min_invalid_urls': min(invalid_counts),
                        'max_invalid_urls': max(invalid_counts),
                        'total_invalid_urls': sum(invalid_counts)
                    }
                
                if total_urls:
                    metrics['url_validity_analysis']['total_urls_stats'] = {
                        'avg_total_urls': statistics.mean(total_urls),
                        'min_total_urls': min(total_urls),
                        'max_total_urls': max(total_urls),
                        'grand_total_urls': sum(total_urls)
                    }
                
                # Extract common validation error patterns if available
                if validation_details:
                    # Look for common validation error types across generations
                    error_types = {}
                    for detail in validation_details:
                        if 'error_types' in detail and isinstance(detail['error_types'], dict):
                            for error_type, count in detail['error_types'].items():
                                if error_type in error_types:
                                    error_types[error_type] += count
                                else:
                                    error_types[error_type] = count
                    
                    if error_types:
                        metrics['url_validity_analysis']['common_validation_errors'] = error_types
        
        return metrics
    
    def extract_method1_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 1 specific metrics: confusion matrix + source_urls_count."""
        metrics = {}
        
        # Extract source_urls_count
        metrics['source_urls_count'] = data.get('source_urls_count', 0)
        
        # Extract confusion matrix
        confusion_key = "method1_confusion_matrix"
        if confusion_key in data:
            confusion = data[confusion_key]
            if isinstance(confusion, dict):
                metrics['confusion_matrix'] = {
                    'TP': confusion.get('TP', 0),
                    'FP': confusion.get('FP', 0),
                    'FN': confusion.get('FN', 0),
                    'TN': confusion.get('TN', 0),
                    'precision': confusion.get('precision', 0.0),
                    'recall': confusion.get('recall', 0.0),
                    'f1_score': confusion.get('f1_score', 0.0)
                }
        
        # Extract overall accuracy from summary
        summary_key = "method1_summary"
        if summary_key in data:
            summary = data[summary_key]
            if isinstance(summary, dict):
                metrics['overall_accuracy'] = summary.get('overall_method1_accuracy', 0.0)
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                metrics['total_generations'] = summary.get('total_generations', 0)
        
        return metrics
    
    def extract_method3_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 3 specific metrics: generation similarity accuracy from generation details."""
        metrics = {}
        
        print(f"\n🔍 DEBUG: Starting Method 3 extraction...")
        print(f"🔍 DEBUG: Data keys: {list(data.keys())}")
        
        # Extract method3_accuracy array for generation details
        method3_key = "method3_accuracy"
        if method3_key in data and isinstance(data[method3_key], list):
            method3_data = data[method3_key]
            print(f"🔍 DEBUG: Found method3_accuracy array with {len(method3_data)} generations")
            
            # Collect method3_accuracy values from each generation where > 0
            method3_accuracies = []
            valid_generations = 0
            all_generation_values = []
            
            for i, generation in enumerate(method3_data):
                if isinstance(generation, dict):
                    # Look for method3_accuracy value in the generation
                    method3_acc = generation.get('method3_accuracy', 0.0)
                    all_generation_values.append(method3_acc)
                    
                    print(f"🔍 DEBUG: Generation {i+1}: method3_accuracy = {method3_acc} (type: {type(method3_acc)})")
                    
                    # Convert to float if it's a string
                    if isinstance(method3_acc, str):
                        try:
                            method3_acc = float(method3_acc)
                            print(f"🔍 DEBUG: Converted string '{method3_acc}' to float: {method3_acc}")
                        except ValueError:
                            method3_acc = 0.0
                            print(f"🔍 DEBUG: Failed to convert string '{method3_acc}' to float, set to 0.0")
                    
                    # Only include generations with method3_accuracy > 0
                    if method3_acc > 0:
                        method3_accuracies.append(method3_acc)
                        valid_generations += 1
                        print(f"🔍 DEBUG: Generation {i+1} ADDED to valid list (value: {method3_acc})")
                    else:
                        print(f"🔍 DEBUG: Generation {i+1} SKIPPED (value: {method3_acc} <= 0)")
                    
                    # Also check for method3_details if available
                    if 'method3_details' in generation and generation['method3_details'] is not None:
                        details = generation['method3_details']
                        
                        # Extract word overlap if available
                        if 'average_word_similarity' in details:
                            word_sim = details['average_word_similarity']
                            if isinstance(word_sim, (int, float)) and word_sim > 0:
                                metrics.setdefault('word_overlaps', []).append(word_sim)
                        
                        # Extract depth analysis if available
                        if 'depth_analysis' in details and details['depth_analysis'] is not None:
                            depth_analysis = details['depth_analysis']
                            if 'current_avg_depth' in depth_analysis:
                                current_depth = depth_analysis['current_avg_depth']
                                if isinstance(current_depth, (int, float)):
                                    metrics.setdefault('current_depths', []).append(current_depth)
                            
                            if 'previous_avg_depth' in depth_analysis:
                                previous_depth = depth_analysis['previous_avg_depth']
                                if isinstance(previous_depth, (int, float)):
                                    metrics.setdefault('previous_depths', []).append(previous_depth)
                            
                            if 'depth_difference' in depth_analysis:
                                depth_diff = depth_analysis['depth_difference']
                                if isinstance(depth_diff, (int, float)):
                                    metrics.setdefault('depth_differences', []).append(depth_diff)
            
            print(f"🔍 DEBUG: All generation values: {all_generation_values[:10]}... (showing first 10)")
            print(f"🔍 DEBUG: Valid generations (>0): {method3_accuracies[:10]}... (showing first 10)")
            print(f"🔍 DEBUG: Total valid generations: {valid_generations}")
            
            # Calculate method3 accuracy metrics
            if method3_accuracies:
                metrics['method3_accuracy'] = statistics.mean(method3_accuracies)
                metrics['min_method3_accuracy'] = min(method3_accuracies)
                metrics['max_method3_accuracy'] = max(method3_accuracies)
                metrics['std_method3_accuracy'] = statistics.stdev(method3_accuracies) if len(method3_accuracies) > 1 else 0.0
                metrics['valid_generations'] = valid_generations
                metrics['total_generations'] = len(method3_data)
                
                print(f"🔍 DEBUG: ✅ SUCCESS - Calculated method3_accuracy: {metrics['method3_accuracy']:.2f}")
                print(f"🔍 DEBUG: Range: {min(method3_accuracies):.2f} - {max(method3_accuracies):.2f}")
                print(f"🔍 DEBUG: Valid generations: {valid_generations}/{len(method3_data)}")
            else:
                metrics['method3_accuracy'] = 0.0
                metrics['valid_generations'] = 0
                metrics['total_generations'] = len(method3_data)
                print(f"🔍 DEBUG: ❌ FAILED - No valid generations found (all have method3_accuracy = 0)")
            
            # Calculate word overlap averages if available
            if 'word_overlaps' in metrics and metrics['word_overlaps']:
                metrics['avg_word_overlap'] = statistics.mean(metrics['word_overlaps'])
                metrics['min_word_overlap'] = min(metrics['word_overlaps'])
                metrics['max_word_overlap'] = max(metrics['word_overlaps'])
                metrics['std_word_overlap'] = statistics.stdev(metrics['word_overlaps']) if len(metrics['word_overlaps']) > 1 else 0.0
            
            # Calculate depth analysis averages if available
            if 'current_depths' in metrics and metrics['current_depths']:
                metrics['avg_current_depth'] = statistics.mean(metrics['current_depths'])
                metrics['min_current_depth'] = min(metrics['current_depths'])
                metrics['max_current_depth'] = max(metrics['current_depths'])
            
            if 'previous_depths' in metrics and metrics['previous_depths']:
                metrics['avg_previous_depth'] = statistics.mean(metrics['previous_depths'])
                metrics['min_previous_depth'] = min(metrics['previous_depths'])
                metrics['max_previous_depth'] = max(metrics['previous_depths'])
            
            if 'depth_differences' in metrics and metrics['depth_differences']:
                metrics['avg_depth_difference'] = statistics.mean(metrics['depth_differences'])
                metrics['min_depth_difference'] = min(metrics['depth_differences'])
                metrics['max_depth_difference'] = max(metrics['depth_differences'])
        else:
            print(f"🔍 DEBUG: ❌ FAILED - method3_accuracy key not found or not a list")
            print(f"🔍 DEBUG: method3_key exists: {method3_key in data}")
            if method3_key in data:
                print(f"🔍 DEBUG: method3_key type: {type(data[method3_key])}")
                print(f"🔍 DEBUG: method3_key value: {data[method3_key]}")
        
        # Extract overall accuracy from summary if available
        summary_key = "method3_summary"
        if summary_key in data:
            summary = data[summary_key]
            print(f"🔍 DEBUG: Found method3_summary: {list(summary.keys())}")
            
            if isinstance(summary, dict):
                # For Method 3, we need to calculate the correct overall accuracy
                # because the summary might have incorrect overall_method3_accuracy = 0.0
                if method3_accuracies:
                    # Use our calculated average of generations with method3_accuracy > 0
                    metrics['overall_accuracy'] = metrics.get('method3_accuracy', 0.0)
                    metrics['corrected_overall_accuracy'] = True  # Flag that we corrected this
                    print(f"🔍 DEBUG: ✅ Using corrected overall_accuracy: {metrics['overall_accuracy']:.2f}")
                else:
                    # Fallback to summary if no valid generations found
                    overall_acc = summary.get('overall_method3_accuracy', 0.0)
                    metrics['overall_accuracy'] = overall_acc
                    print(f"🔍 DEBUG: ⚠️ Using summary overall_method3_accuracy: {overall_acc}")
                
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                metrics['total_generations'] = summary.get('total_generations', 0)
                print(f"🔍 DEBUG: Summary values - total_generated_urls: {metrics['total_generated_urls']}, total_generations: {metrics['total_generations']}")
        else:
            print(f"🔍 DEBUG: No method3_summary found")
            # If no summary, use the calculated method3_accuracy as overall
            metrics['overall_accuracy'] = metrics.get('method3_accuracy', 0.0)
            print(f"🔍 DEBUG: Using calculated method3_accuracy as overall: {metrics['overall_accuracy']:.2f}")
        
        print(f"🔍 DEBUG: Final metrics: {metrics}")
        return metrics
    
    def extract_method4_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 4 specific metrics: unique URL count (not accuracy)."""
        metrics = {}
        
        print(f"\n🔍 DEBUG: Starting Method 4 extraction...")
        print(f"🔍 DEBUG: Data keys: {list(data.keys())}")
        
        # Extract method4_accuracy section
        method4_key = "method4_accuracy"
        if method4_key in data:
            method4_data = data[method4_key]
            print(f"🔍 DEBUG: Found method4_accuracy: {method4_data}")
            
            if isinstance(method4_data, dict):
                # Extract unique_generated_urls count (this is what we want to show)
                unique_count = method4_data.get('unique_generated_urls', 0)
                metrics['unique_generated_urls'] = unique_count
                metrics['total_generated_urls'] = method4_data.get('total_generated_urls', 0)
                
                print(f"🔍 DEBUG: Extracted from method4_accuracy:")
                print(f"🔍 DEBUG:   unique_generated_urls: {unique_count}")
                print(f"🔍 DEBUG:   total_generated_urls: {metrics['total_generated_urls']}")
        
        # Extract method4_summary for additional details
        summary_key = "method4_summary"
        if summary_key in data:
            summary = data[summary_key]
            print(f"🔍 DEBUG: Found method4_summary: {list(summary.keys())}")
            
            if isinstance(summary, dict):
                # Extract unique_generated_urls from summary as well
                unique_count_summary = summary.get('unique_generated_urls', 0)
                if 'unique_generated_urls' not in metrics:
                    metrics['unique_generated_urls'] = unique_count_summary
                
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                
                print(f"🔍 DEBUG: Extracted from method4_summary:")
                print(f"🔍 DEBUG:   unique_generated_urls: {unique_count_summary}")
                print(f"🔍 DEBUG:   total_generated_urls: {metrics['total_generated_urls']}")
                
                # Extract duplication analysis if available
                if 'method4_details' in summary:
                    details = summary['method4_details']
                    if 'duplicate_analysis' in details:
                        duplicate_analysis = details['duplicate_analysis']
                        metrics['total_duplicates'] = duplicate_analysis.get('total_duplicates', 0)
                        metrics['duplicate_percentage'] = duplicate_analysis.get('duplicate_percentage', 0.0)
        
        # For Method 4, we want to show unique URL count, not accuracy
        # Set the main metric to unique_generated_urls
        if 'unique_generated_urls' in metrics:
            metrics['method4_accuracy'] = metrics['unique_generated_urls']  # This will be displayed in the table
            print(f"🔍 DEBUG: ✅ Method 4 will show unique URL count: {metrics['unique_generated_urls']}")
        else:
            metrics['method4_accuracy'] = 0
            print(f"🔍 DEBUG: ❌ No unique_generated_urls found, setting to 0")
        
        print(f"🔍 DEBUG: Final Method 4 metrics: {metrics}")
        return metrics
    
    def extract_method8_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 8 specific metrics: Average Unique Words per Generation."""
        metrics = {}
        
        # Extract method8_accuracy array for generation details
        method8_key = "method8_accuracy"
        if method8_key in data and isinstance(data[method8_key], list):
            method8_data = data[method8_key]
            
            # Collect metrics from each generation
            total_generated_list = []
            unique_words_counts = []
            average_unique_words_list = []
            
            for generation in method8_data:
                if isinstance(generation, dict):
                    if 'total_generated' in generation:
                        total_generated_list.append(generation['total_generated'])
                    if 'unique_words_count' in generation:
                        unique_words_counts.append(generation['unique_words_count'])
                    if 'average_unique_words' in generation:
                        average_unique_words_list.append(generation['average_unique_words'])
            
            # Calculate averages
            if total_generated_list:
                metrics['avg_total_generated'] = statistics.mean(total_generated_list)
                metrics['min_total_generated'] = min(total_generated_list)
                metrics['max_total_generated'] = max(total_generated_list)
            
            if unique_words_counts:
                metrics['avg_unique_words_count'] = statistics.mean(unique_words_counts)
                metrics['min_unique_words_count'] = min(unique_words_counts)
                metrics['max_unique_words_count'] = max(unique_words_counts)
            
            if average_unique_words_list:
                metrics['avg_average_unique_words'] = statistics.mean(average_unique_words_list)
                metrics['min_average_unique_words'] = min(average_unique_words_list)
                metrics['max_average_unique_words'] = max(average_unique_words_list)
            
            metrics['total_generations'] = len(method8_data)
        
        # Extract method8_summary
        summary_key = "method8_summary"
        if summary_key in data:
            summary = data[summary_key]
            if isinstance(summary, dict):
                metrics['overall_average_unique_words'] = summary.get('overall_average_unique_words', 0.0)
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                metrics['total_generations'] = summary.get('total_generations', 0)
        
        return metrics
    
    def extract_method9_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 9 specific metrics: Average URL Depth per Generation."""
        metrics = {}
        
        # Extract method9_accuracy array for generation details
        method9_key = "method9_accuracy"
        if method9_key in data and isinstance(data[method9_key], list):
            method9_data = data[method9_key]
            
            # Collect metrics from each generation
            total_generated_list = []
            url_depths_list = []
            average_url_depth_list = []
            
            for generation in method9_data:
                if isinstance(generation, dict):
                    if 'total_generated' in generation:
                        total_generated_list.append(generation['total_generated'])
                    if 'url_depths' in generation and isinstance(generation['url_depths'], list):
                        url_depths_list.extend(generation['url_depths'])
                    if 'average_url_depth' in generation:
                        average_url_depth_list.append(generation['average_url_depth'])
            
            # Calculate averages
            if total_generated_list:
                metrics['avg_total_generated'] = statistics.mean(total_generated_list)
                metrics['min_total_generated'] = min(total_generated_list)
                metrics['max_total_generated'] = max(total_generated_list)
            
            if url_depths_list:
                metrics['avg_url_depth'] = statistics.mean(url_depths_list)
                metrics['min_url_depth'] = min(url_depths_list)
                metrics['max_url_depth'] = max(url_depths_list)
            
            if average_url_depth_list:
                metrics['avg_average_url_depth'] = statistics.mean(average_url_depth_list)
                metrics['min_average_url_depth'] = min(average_url_depth_list)
                metrics['max_average_url_depth'] = max(average_url_depth_list)
            
            metrics['total_generations'] = len(method9_data)
        
        # Extract method9_summary
        summary_key = "method9_summary"
        if summary_key in data:
            summary = data[summary_key]
            if isinstance(summary, dict):
                metrics['overall_average_url_depth'] = summary.get('overall_average_url_depth', 0.0)
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                metrics['total_generations'] = summary.get('total_generations', 0)
        
        return metrics
    
    def extract_method10_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract Method 10 specific metrics: URL Validity Analysis."""
        metrics = {}
        
        # Extract method10_accuracy array for generation details
        method10_key = "method10_accuracy"
        if method10_key in data and isinstance(data[method10_key], list):
            method10_data = data[method10_key]
            
            # Collect metrics from each generation
            total_generated_list = []
            valid_urls_list = []
            invalid_urls_list = []
            valid_percentage_list = []
            
            for generation in method10_data:
                if isinstance(generation, dict):
                    if 'total_generated' in generation:
                        total_generated_list.append(generation['total_generated'])
                    if 'valid_urls' in generation:
                        valid_urls_list.append(generation['valid_urls'])
                    if 'invalid_urls' in generation:
                        invalid_urls_list.append(generation['invalid_urls'])
                    if 'valid_urls_percentage' in generation:
                        valid_percentage_list.append(generation['valid_urls_percentage'])
            
            # Calculate averages
            if total_generated_list:
                metrics['avg_total_generated'] = statistics.mean(total_generated_list)
                metrics['min_total_generated'] = min(total_generated_list)
                metrics['max_total_generated'] = max(total_generated_list)
            
            if valid_urls_list:
                metrics['avg_valid_urls'] = statistics.mean(valid_urls_list)
                metrics['min_valid_urls'] = min(valid_urls_list)
                metrics['max_valid_urls'] = max(valid_urls_list)
            
            if invalid_urls_list:
                metrics['avg_invalid_urls'] = statistics.mean(invalid_urls_list)
                metrics['min_invalid_urls'] = min(invalid_urls_list)
                metrics['max_invalid_urls'] = max(invalid_urls_list)
            
            if valid_percentage_list:
                metrics['avg_valid_percentage'] = statistics.mean(valid_percentage_list)
                metrics['min_valid_percentage'] = min(valid_percentage_list)
                metrics['max_valid_percentage'] = max(valid_percentage_list)
            
            metrics['total_generations'] = len(method10_data)
        
        # Extract method10_summary
        summary_key = "method10_summary"
        if summary_key in data:
            summary = data[summary_key]
            if isinstance(summary, dict):
                metrics['overall_valid_urls_percentage'] = summary.get('overall_valid_urls_percentage', 0.0)
                metrics['total_generated_urls'] = summary.get('total_generated_urls', 0)
                metrics['total_valid_urls'] = summary.get('total_valid_urls', 0)
                metrics['total_invalid_urls'] = summary.get('total_invalid_urls', 0)
                metrics['total_generations'] = summary.get('total_generations', 0)
        
        return metrics

    def extract_metrics_from_file(self, file_path: Path, method_num: int) -> Dict[str, Any]:
        """Extract relevant metrics from a method accuracy JSON file based on method-specific requirements."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"Error reading {file_path}: {e}")
            return {}
        
        metrics = {
            'file_path': str(file_path),
            'website': data.get('metadata', {}).get('website', 'unknown'),
            'model': data.get('metadata', {}).get('model', 'unknown'),
            'run_number': data.get('metadata', {}).get('run_number', 0),
            'source_urls_count': data.get('source_urls_count', 0)
        }
        
        # Extract method-specific metrics based on method number
        if method_num == 1:
            method_metrics = self.extract_method1_metrics(data)
        elif method_num == 3:
            method_metrics = self.extract_method3_metrics(data)
            print(f"🔍 DEBUG: extract_metrics_from_file - method3_metrics result: {method_metrics}")
        elif method_num == 4:
            method_metrics = self.extract_method4_metrics(data)
        elif method_num == 8:
            method_metrics = self.extract_method8_metrics(data)
        elif method_num == 9:
            method_metrics = self.extract_method9_metrics(data)
        elif method_num == 10:
            method_metrics = self.extract_method10_metrics(data)
        else:
            # For methods 2, 5, 6, 7 - use basic extraction
            method_metrics = self.extract_basic_metrics(data, method_num)
        
        metrics.update(method_metrics)
        return metrics
    
    def scan_model_directory(self, model_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
        """Scan a model directory and extract metrics for all methods."""
        model_results = defaultdict(list)
        
        # Sequential processing only (multiprocessing removed due to crashes)
        for website_dir in model_dir.iterdir():
            if not website_dir.is_dir():
                continue
                
            website_name = website_dir.name
            
            # Look for method files
            for method_num in self.methods:
                method_pattern = f"*method{method_num}_accuracy.json"
                method_files = list(website_dir.glob(method_pattern))
                
                for method_file in method_files:
                    metrics = self.extract_metrics_from_file(method_file, method_num)
                    if metrics:
                        metrics['website'] = website_name
                        model_results[f'method{method_num}'].append(metrics)
        
        return model_results
    

    
    def calculate_website_averages(self, method_results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Calculate averages for each website within a method."""
        website_data = defaultdict(list)
        
        # Group by website
        for result in method_results:
            website = result.get('website', 'unknown')
            website_data[website].append(result)
        
        website_averages = {}
        
        for website, results in website_data.items():
            if not results:
                continue
                
            # Calculate averages for numeric fields
            avg_metrics = {}
            
            # Accuracy metrics
            accuracies = [r.get('method_accuracy', 0) for r in results if r.get('method_accuracy') is not None]
            if accuracies:
                avg_metrics['avg_method_accuracy'] = statistics.mean(accuracies)
                avg_metrics['min_method_accuracy'] = min(accuracies)
                avg_metrics['max_method_accuracy'] = max(accuracies)
                avg_metrics['std_method_accuracy'] = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
            
            overall_accuracies = [r.get('overall_accuracy', 0) for r in results if r.get('overall_accuracy') is not None]
            if overall_accuracies:
                avg_metrics['avg_overall_accuracy'] = statistics.mean(overall_accuracies)
                avg_metrics['min_overall_accuracy'] = min(overall_accuracies)
                avg_metrics['max_overall_accuracy'] = max(overall_accuracies)
                avg_metrics['std_overall_accuracy'] = statistics.stdev(overall_accuracies) if len(overall_accuracies) > 1 else 0.0
            
            # Count metrics
            total_generated = [r.get('total_generated_urls', 0) for r in results if r.get('total_generated_urls') is not None]
            if total_generated:
                avg_metrics['avg_total_generated'] = statistics.mean(total_generated)
                avg_metrics['total_runs'] = len(results)
            
            # Paper metrics if available
            paper_metrics_list = [r.get('paper_metrics') for r in results if r.get('paper_metrics')]
            if paper_metrics_list:
                avg_paper = {}
                for metric in ['tp', 'precision', 'recall', 'f1_score']:
                    values = [pm.get(metric, 0) for pm in paper_metrics_list if pm.get(metric) is not None]
                    if values:
                        avg_paper[f'avg_{metric}'] = statistics.mean(values)
                        avg_paper[f'min_{metric}'] = min(values)
                        avg_paper[f'max_{metric}'] = max(values)
                        avg_paper[f'std_{metric}'] = statistics.stdev(values) if len(values) > 1 else 0.0
                
                if avg_paper:
                    avg_metrics['paper_metrics'] = avg_paper
            
            # Confusion matrix if available
            confusion_list = [r.get('confusion_matrix') for r in results if r.get('confusion_matrix')]
            if confusion_list:
                avg_confusion = {}
                for metric in ['TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1_score']:
                    values = [cm.get(metric, 0) for cm in confusion_list if cm.get(metric) is not None]
                    if values:
                        avg_confusion[f'avg_{metric}'] = statistics.mean(values)
                        avg_confusion[f'min_{metric}'] = min(values)
                        avg_confusion[f'max_{metric}'] = max(values)
                        avg_confusion[f'std_{metric}'] = statistics.stdev(values) if len(values) > 1 else 0.0
                
                if avg_confusion:
                    avg_metrics['confusion_matrix'] = avg_confusion
            
            # Method-specific metrics
            if any('average_unique_words' in r for r in results):
                word_counts = [r.get('average_unique_words', 0) for r in results if r.get('average_unique_words') is not None]
                if word_counts:
                    avg_metrics['avg_unique_words'] = statistics.mean(word_counts)
            
            if any('average_url_length' in r for r in results):
                length_counts = [r.get('average_url_length', 0) for r in results if r.get('average_url_length') is not None]
                if length_counts:
                    avg_metrics['avg_url_length'] = statistics.mean(length_counts)
            
            if any('valid_urls_percentage' in r for r in results):
                validity_percentages = [r.get('valid_urls_percentage', 0) for r in results if r.get('valid_urls_percentage') is not None]
                if validity_percentages:
                    avg_metrics['avg_valid_urls_percentage'] = statistics.mean(validity_percentages)
            
            # Method 8 specific metrics (Average Unique Words)
            if any('avg_average_unique_words' in r for r in results):
                avg_unique_words = [r.get('avg_average_unique_words', 0) for r in results if r.get('avg_average_unique_words') is not None]
                if avg_unique_words:
                    avg_metrics['avg_average_unique_words'] = statistics.mean(avg_unique_words)
                    avg_metrics['min_average_unique_words'] = min(avg_unique_words)
                    avg_metrics['max_average_unique_words'] = max(avg_unique_words)
            
            if any('avg_unique_words_count' in r for r in results):
                unique_words_counts = [r.get('avg_unique_words_count', 0) for r in results if r.get('avg_unique_words_count') is not None]
                if unique_words_counts:
                    avg_metrics['avg_unique_words_count'] = statistics.mean(unique_words_counts)
                    avg_metrics['min_unique_words_count'] = min(unique_words_counts)
                    avg_metrics['max_unique_words_count'] = max(unique_words_counts)
            
            # Method 9 specific metrics (Average URL Depth)
            if any('avg_average_url_depth' in r for r in results):
                avg_url_depths = [r.get('avg_average_url_depth', 0) for r in results if r.get('avg_average_url_depth') is not None]
                if avg_url_depths:
                    avg_metrics['avg_average_url_depth'] = statistics.mean(avg_url_depths)
                    avg_metrics['min_average_url_depth'] = min(avg_url_depths)
                    avg_metrics['max_average_url_depth'] = max(avg_url_depths)
            
            if any('avg_url_depth' in r for r in results):
                url_depths = [r.get('avg_url_depth', 0) for r in results if r.get('avg_url_depth') is not None]
                if url_depths:
                    avg_metrics['avg_url_depth'] = statistics.mean(url_depths)
                    avg_metrics['min_url_depth'] = min(url_depths)
                    avg_metrics['max_url_depth'] = max(url_depths)
            
            # Method 10 specific metrics (URL Validity)
            if any('avg_valid_percentage' in r for r in results):
                valid_percentages = [r.get('avg_valid_percentage', 0) for r in results if r.get('avg_valid_percentage') is not None]
                if valid_percentages:
                    avg_metrics['avg_valid_percentage'] = statistics.mean(valid_percentages)
                    avg_metrics['min_valid_percentage'] = min(valid_percentages)
                    avg_metrics['max_valid_percentage'] = max(valid_percentages)
            
            if any('avg_valid_urls' in r for r in results):
                valid_urls = [r.get('avg_valid_urls', 0) for r in results if r.get('avg_valid_urls') is not None]
                if valid_urls:
                    avg_metrics['avg_valid_urls'] = statistics.mean(valid_urls)
                    avg_metrics['min_valid_urls'] = min(valid_urls)
                    avg_metrics['max_valid_urls'] = max(valid_urls)
            
            if any('avg_invalid_urls' in r for r in results):
                invalid_urls = [r.get('avg_invalid_urls', 0) for r in results if r.get('avg_invalid_urls') is not None]
                if invalid_urls:
                    avg_metrics['avg_invalid_urls'] = statistics.mean(invalid_urls)
                    avg_metrics['min_invalid_urls'] = min(invalid_urls)
                    avg_metrics['max_invalid_urls'] = max(invalid_urls)
            
            website_data_entry = {
                'total_runs': len(results),
                'metrics': avg_metrics
            }
            
            # For all methods, add source file paths
            source_files = [r.get('file_path', '') for r in results if r.get('file_path')]
            if source_files:
                website_data_entry['source_files'] = source_files
            
            website_averages[website] = website_data_entry
        
        return website_averages
    
    def calculate_model_averages(self, method_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate overall averages for a method across all websites in a model."""
        if not method_results:
            return {}
        
        # Calculate overall averages
        overall_metrics = {}
        
        # Accuracy metrics - ensure both method_accuracy and overall_accuracy are calculated
        accuracies = [r.get('method_accuracy', 0) for r in method_results if r.get('method_accuracy') is not None]
        if accuracies:
            overall_metrics['overall_avg_method_accuracy'] = statistics.mean(accuracies)
            overall_metrics['overall_min_method_accuracy'] = min(accuracies)
            overall_metrics['overall_max_method_accuracy'] = max(accuracies)
            overall_metrics['overall_std_method_accuracy'] = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
            # Also store as method_accuracy for direct access
            overall_metrics['method_accuracy'] = overall_metrics['overall_avg_method_accuracy']
        
        overall_accuracies = [r.get('overall_accuracy', 0) for r in method_results if r.get('overall_accuracy') is not None]
        if overall_accuracies:
            overall_metrics['overall_avg_overall_accuracy'] = statistics.mean(overall_accuracies)
            overall_metrics['overall_min_overall_accuracy'] = min(overall_accuracies)
            overall_metrics['overall_max_overall_accuracy'] = max(overall_accuracies)
            overall_metrics['overall_std_overall_accuracy'] = statistics.stdev(overall_accuracies) if len(overall_accuracies) > 1 else 0.0
            # Also store as overall_accuracy for direct access
            overall_metrics['overall_accuracy'] = overall_metrics['overall_avg_overall_accuracy']
        
        # Count metrics
        total_generated = [r.get('total_generated_urls', 0) for r in method_results if r.get('total_generated_urls') is not None]
        if total_generated:
            overall_metrics['overall_avg_total_generated'] = statistics.mean(total_generated)
            overall_metrics['total_measurements'] = len(method_results)
        
        # Paper metrics if available
        paper_metrics_list = [r.get('paper_metrics') for r in method_results if r.get('paper_metrics')]
        if paper_metrics_list:
            overall_paper = {}
            for metric in ['tp', 'precision', 'recall', 'f1_score']:
                values = [pm.get(metric, 0) for pm in paper_metrics_list if pm.get(metric) is not None]
                if values:
                    overall_paper[f'overall_avg_{metric}'] = statistics.mean(values)
                    overall_paper[f'overall_min_{metric}'] = min(values)
                    overall_paper[f'overall_max_{metric}'] = max(values)
                    overall_paper[f'overall_std_{metric}'] = statistics.stdev(values) if len(values) > 1 else 0.0
            
            if overall_paper:
                overall_metrics['overall_paper_metrics'] = overall_paper
        
        # Confusion matrix if available - ensure all required metrics are present
        confusion_list = [r.get('confusion_matrix') for r in method_results if r.get('confusion_matrix')]
        if confusion_list:
            overall_confusion = {}
            for metric in ['TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1_score']:
                values = [cm.get(metric, 0) for cm in confusion_list if cm.get(metric) is not None]
                if values:
                    overall_confusion[f'overall_avg_{metric}'] = statistics.mean(values)
                    overall_confusion[f'overall_min_{metric}'] = min(values)
                    overall_confusion[f'overall_max_{metric}'] = max(values)
                    overall_confusion[f'overall_std_{metric}'] = statistics.stdev(values) if len(values) > 1 else 0.0
            
            if overall_confusion:
                overall_metrics['overall_confusion_matrix'] = overall_confusion
                
                # Also store the main metrics at the top level for direct access
                if 'overall_avg_f1_score' in overall_confusion:
                    overall_metrics['overall_avg_f1_score'] = overall_confusion['overall_avg_f1_score']
                    overall_metrics['f1_score'] = overall_confusion['overall_avg_f1_score']
                if 'overall_avg_precision' in overall_confusion:
                    overall_metrics['overall_avg_precision'] = overall_confusion['overall_avg_precision']
                    overall_metrics['precision'] = overall_confusion['overall_avg_precision']
                if 'overall_avg_recall' in overall_confusion:
                    overall_metrics['overall_avg_recall'] = overall_confusion['overall_avg_recall']
                    overall_metrics['recall'] = overall_confusion['overall_avg_recall']
        
        # Method-specific metrics
        if any('average_unique_words' in r for r in method_results):
            word_counts = [r.get('average_unique_words', 0) for r in method_results if r.get('average_unique_words') is not None]
            if word_counts:
                overall_metrics['overall_avg_unique_words'] = statistics.mean(word_counts)
        
        # Method 3 specific metrics - ensure method3_accuracy is preserved and accessible
        if any('method3_accuracy' in r for r in method_results):
            method3_accuracies = [r.get('method3_accuracy', 0) for r in method_results if r.get('method3_accuracy') is not None]
            if method3_accuracies:
                overall_metrics['method3_accuracy'] = statistics.mean(method3_accuracies)
                overall_metrics['overall_avg_method3_accuracy'] = statistics.mean(method3_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method3_accuracies: {method3_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method3_accuracy: {overall_metrics['method3_accuracy']}")
        
        # Method 5 specific metrics - ensure method5_accuracy is available
        if any('method5_accuracy' in r for r in method_results):
            method5_accuracies = [r.get('method5_accuracy', 0) for r in method_results if r.get('method5_accuracy') is not None]
            if method5_accuracies:
                overall_metrics['method5_accuracy'] = statistics.mean(method5_accuracies)
                overall_metrics['overall_avg_method5_accuracy'] = statistics.mean(method5_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method5_accuracies: {method5_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method5_accuracy: {overall_metrics['method5_accuracy']}")
        
        # Method 6 specific metrics - ensure method6_accuracy is available
        if any('method6_accuracy' in r for r in method_results):
            method6_accuracies = [r.get('method6_accuracy', 0) for r in method_results if r.get('method6_accuracy') is not None]
            if method6_accuracies:
                overall_metrics['method6_accuracy'] = statistics.mean(method6_accuracies)
                overall_metrics['overall_avg_method6_accuracy'] = statistics.mean(method6_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method6_accuracies: {method6_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method6_accuracy: {overall_metrics['method6_accuracy']}")
        
        # Method 7 specific metrics - ensure method7_accuracy is available
        if any('method7_accuracy' in r for r in method_results):
            method7_accuracies = [r.get('method7_accuracy', 0) for r in method_results if r.get('method7_accuracy') is not None]
            if method7_accuracies:
                overall_metrics['method7_accuracy'] = statistics.mean(method7_accuracies)
                overall_metrics['overall_avg_method7_accuracy'] = statistics.mean(method7_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method7_accuracies: {method7_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method7_accuracy: {overall_metrics['method7_accuracy']}")
        
        # Method 4 specific metrics - ensure unique_generated_urls and method4_accuracy are available
        if any('unique_generated_urls' in r for r in method_results):
            unique_urls = [r.get('unique_generated_urls', 0) for r in method_results if r.get('unique_generated_urls') is not None]
            if unique_urls:
                overall_metrics['overall_avg_unique_generated_urls'] = statistics.mean(unique_urls)
                overall_metrics['unique_generated_urls'] = overall_metrics['overall_avg_unique_generated_urls']
        
        # Method 4 specific metrics - ensure method4_accuracy is available
        if any('method4_accuracy' in r for r in method_results):
            method4_accuracies = [r.get('method4_accuracy', 0) for r in method_results if r.get('method4_accuracy') is not None]
            if method4_accuracies:
                overall_metrics['method4_accuracy'] = statistics.mean(method4_accuracies)
                overall_metrics['overall_avg_method4_accuracy'] = statistics.mean(method4_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method4_accuracies: {method4_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method4_accuracy: {overall_metrics['method4_accuracy']}")
        
        # Method 10 specific metrics - ensure valid_percentage is available
        if any('valid_percentage' in r for r in method_results):
            valid_percentages = [r.get('valid_percentage', 0) for r in method_results if r.get('valid_percentage') is not None]
            if valid_percentages:
                overall_metrics['overall_avg_valid_percentage'] = statistics.mean(valid_percentages)
                overall_metrics['valid_percentage'] = overall_metrics['overall_avg_valid_percentage']
        
        if any('average_url_length' in r for r in method_results):
            length_counts = [r.get('average_url_length', 0) for r in method_results if r.get('average_url_length') is not None]
            if length_counts:
                overall_metrics['overall_avg_url_length'] = statistics.mean(length_counts)
        
        if any('valid_urls_percentage' in r for r in method_results):
            validity_percentages = [r.get('valid_urls_percentage', 0) for r in method_results if r.get('valid_urls_percentage') is not None]
            if validity_percentages:
                overall_metrics['overall_avg_valid_urls_percentage'] = statistics.mean(validity_percentages)
        
        # Method 8 specific metrics (Average Unique Words)
        if any('avg_average_unique_words' in r for r in method_results):
            avg_unique_words = [r.get('avg_average_unique_words', 0) for r in method_results if r.get('avg_average_unique_words') is not None]
            if avg_unique_words:
                overall_metrics['overall_avg_average_unique_words'] = statistics.mean(avg_unique_words)
                overall_metrics['overall_min_average_unique_words'] = min(avg_unique_words)
                overall_metrics['overall_max_average_unique_words'] = max(avg_unique_words)
                # Also store for direct access
                overall_metrics['average_unique_words'] = overall_metrics['overall_avg_average_unique_words']
        
        # Method 8 specific metrics - ensure method8_accuracy is available
        if any('method8_accuracy' in r for r in method_results):
            method8_accuracies = [r.get('method8_accuracy', 0) for r in method_results if r.get('method8_accuracy') is not None]
            if method8_accuracies:
                overall_metrics['method8_accuracy'] = statistics.mean(method8_accuracies)
                overall_metrics['overall_avg_method8_accuracy'] = statistics.mean(method8_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method8_accuracies: {method8_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method8_accuracy: {overall_metrics['method8_accuracy']}")
        
        if any('avg_unique_words_count' in r for r in method_results):
            unique_words_counts = [r.get('avg_unique_words_count', 0) for r in method_results if r.get('avg_unique_words_count') is not None]
            if unique_words_counts:
                overall_metrics['overall_avg_unique_words_count'] = statistics.mean(unique_words_counts)
                overall_metrics['overall_min_unique_words_count'] = min(unique_words_counts)
                overall_metrics['overall_max_unique_words_count'] = max(unique_words_counts)
        
        # Method 9 specific metrics (Average URL Depth)
        if any('avg_average_url_depth' in r for r in method_results):
            avg_url_depths = [r.get('avg_average_url_depth', 0) for r in method_results if r.get('avg_average_url_depth') is not None]
            if avg_url_depths:
                overall_metrics['overall_avg_average_url_depth'] = statistics.mean(avg_url_depths)
                overall_metrics['overall_min_average_url_depth'] = min(avg_url_depths)
                overall_metrics['overall_max_average_url_depth'] = max(avg_url_depths)
                # Also store for direct access
                overall_metrics['url_depth'] = overall_metrics['overall_avg_average_url_depth']
        
        # Method 9 specific metrics - ensure method9_accuracy is available
        if any('method9_accuracy' in r for r in method_results):
            method9_accuracies = [r.get('method9_accuracy', 0) for r in method_results if r.get('method9_accuracy') is not None]
            if method9_accuracies:
                overall_metrics['method9_accuracy'] = statistics.mean(method9_accuracies)
                overall_metrics['overall_avg_method9_accuracy'] = statistics.mean(method9_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method9_accuracies: {method9_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method9_accuracy: {overall_metrics['method9_accuracy']}")
        
        if any('avg_url_depth' in r for r in method_results):
            url_depths = [r.get('avg_url_depth', 0) for r in method_results if r.get('avg_url_depth') is not None]
            if url_depths:
                overall_metrics['overall_avg_url_depth'] = statistics.mean(url_depths)
                overall_metrics['overall_min_url_depth'] = min(url_depths)
                overall_metrics['overall_max_url_depth'] = max(url_depths)
                # Also store for direct access
                overall_metrics['url_depth'] = overall_metrics['overall_avg_url_depth']
        
        # Method 10 specific metrics (URL Validity)
        if any('avg_valid_percentage' in r for r in method_results):
            valid_percentages = [r.get('avg_valid_percentage', 0) for r in method_results if r.get('avg_valid_percentage') is not None]
            if valid_percentages:
                overall_metrics['overall_avg_valid_percentage'] = statistics.mean(valid_percentages)
                overall_metrics['overall_min_valid_percentage'] = min(valid_percentages)
                overall_metrics['overall_max_valid_percentage'] = max(valid_percentages)
                # Also store for direct access
                overall_metrics['valid_urls_percentage'] = overall_metrics['overall_avg_valid_percentage']
        
        # Method 10 specific metrics - ensure method10_accuracy is available
        if any('method10_accuracy' in r for r in method_results):
            method10_accuracies = [r.get('method10_accuracy', 0) for r in method_results if r.get('method10_accuracy') is not None]
            if method10_accuracies:
                overall_metrics['method10_accuracy'] = statistics.mean(method10_accuracies)
                overall_metrics['overall_avg_method10_accuracy'] = statistics.mean(method10_accuracies)
                print(f"🔍 DEBUG: calculate_model_averages - method10_accuracies: {method10_accuracies}")
                print(f"🔍 DEBUG: calculate_model_averages - calculated method10_accuracy: {overall_metrics['method10_accuracy']}")
        
        if any('avg_valid_urls' in r for r in method_results):
            valid_urls = [r.get('avg_valid_urls', 0) for r in method_results if r.get('avg_valid_urls') is not None]
            if valid_urls:
                overall_metrics['overall_avg_valid_urls'] = statistics.mean(valid_urls)
                overall_metrics['overall_min_valid_urls'] = min(valid_urls)
                overall_metrics['overall_max_valid_urls'] = max(valid_urls)
        
        if any('avg_invalid_urls' in r for r in method_results):
            invalid_urls = [r.get('avg_invalid_urls', 0) for r in method_results if r.get('avg_invalid_urls') is not None]
            if invalid_urls:
                overall_metrics['overall_avg_invalid_urls'] = statistics.mean(invalid_urls)
                overall_metrics['overall_min_invalid_urls'] = min(invalid_urls)
                overall_metrics['overall_max_invalid_urls'] = max(invalid_urls)
        
        return overall_metrics
    


    def process_all_models(self) -> Dict[str, Dict[str, Any]]:
        """Process all models using sequential processing (multiprocessing removed due to crashes)"""
        # Get list of model directories
        model_dirs = []
        for model_dir in self.base_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            model_name = model_dir.name
            
            # Skip models that don't start with "model_"
            if not model_name.startswith('model_'):
                print(f"  Skipping non-model folder: {model_name}")
                continue
            
            # Skip NoUse_ and NeedUpdate_ models (these are status indicators, not actual models)
            if model_name.startswith('NoUse_') or model_name.startswith('NeedUpdate_'):
                print(f"  Skipping status folder: {model_name}")
                continue
            
            # Filter by selected models if specified
            if hasattr(self, 'selected_models') and self.selected_models:
                if model_name not in self.selected_models:
                    print(f"  Skipping non-selected model: {model_name}")
                    continue
                else:
                    print(f"  ✅ Processing selected model: {model_name}")
            
            model_dirs.append(model_dir)
        
        # DEBUG: Show processing status
        print(f"🔍 DEBUG: Sequential processing mode")
        print(f"🔍 DEBUG: Number of models to process: {len(model_dirs)}")
        
        # Always use sequential processing
        return self._process_all_models_sequential(model_dirs)
    
    # Multiprocessing method removed due to crashes - using sequential processing only
    
    def _process_all_models_sequential(self, model_dirs: List[Path]) -> Dict[str, Dict[str, Any]]:
        """Process all models using sequential processing (reliable fallback)"""
        print("🐌 Sequential processing mode activated!")
        print(f"🔍 DEBUG: Processing {len(model_dirs)} models sequentially")
        start_time = time.time()
        
        all_results = {}
        completed = 0
        
        for model_dir in model_dirs:
            try:
                print(f"🔍 DEBUG: Processing {model_dir.name} sequentially...")
                
                # Process the model using class methods
                model_name = model_dir.name
                method_results = self.scan_model_directory(model_dir)
                
                print(f"🔍 DEBUG: Got result for {model_name} with {len(method_results)} methods")
                
                # Process each method for this model
                for method_name, method_data in method_results.items():
                    if method_name not in all_results:
                        all_results[method_name] = {}
                    
                    if method_data:
                        # Calculate website averages
                        website_averages = self.calculate_website_averages(method_data)
                        
                        # Calculate model averages
                        model_averages = self.calculate_model_averages(method_data)
                        
                        # Store results for this specific model
                        all_results[method_name][model_name] = {
                            'website_averages': website_averages,
                            'model_averages': model_averages,
                            'total_websites': len(website_averages),
                            'total_measurements': len(method_data)
                        }
                        
                        print(f"🔍 DEBUG: Stored results for {method_name} - {model_name}")
                        print(f"🔍 DEBUG: Website averages: {len(website_averages)}")
                        print(f"🔍 DEBUG: Model averages keys: {list(model_averages.keys())}")
                    else:
                        print(f"⚠️ No data for {method_name} in {model_name}")
                        all_results[method_name][model_name] = {
                            'website_averages': {},
                            'model_averages': {},
                            'total_websites': 0,
                            'total_measurements': 0
                        }
                
                completed += 1
                
                # Calculate progress and ETA
                elapsed_time = time.time() - start_time
                avg_time_per_model = elapsed_time / completed
                remaining_models = len(model_dirs) - completed
                eta_minutes = (remaining_models * avg_time_per_model) / 60
                
                print(f"✅ Completed {completed}/{len(model_dirs)}: {model_name}")
                print(f"⏱️  Progress: {completed/len(model_dirs)*100:.1f}% | ETA: {eta_minutes:.1f} minutes")
                print(f"🔍 DEBUG: Result stored for {model_name} - {list(method_results.keys())}")
                
                # Store model data for LaTeX generation
                if model_name not in self.model_data:
                    self.model_data[model_name] = {}
                for method_name, method_data in method_results.items():
                    if method_data:
                        # Calculate website averages and model averages for this method
                        website_averages = self.calculate_website_averages(method_data)
                        model_averages = self.calculate_model_averages(method_data)
                        
                        # Store the aggregated model_averages (not the raw method_data list)
                        self.model_data[model_name][method_name] = model_averages
                    else:
                        self.model_data[model_name][method_name] = {}
            
                # Categorize model if not done yet
                if model_name not in self.model_categories:
                    base_name, category = self.categorize_model(model_name)
                    self.model_categories[model_name] = {
                        'base_name': base_name,
                        'category': category
                    }
                
            except Exception as e:
                print(f"❌ Failed to process {model_dir.name}: {e}")
                continue
        
        total_time = time.time() - start_time
        print(f"🎉 Sequential processing completed! Processed {len(all_results)} models")
        print(f"⏱️  Total time: {total_time/60:.1f} minutes")
        
        # Debug: Show the final data structure
        print(f"\n🔍 DEBUG: Final data structure:")
        for method_name, method_data in all_results.items():
            print(f"  {method_name}: {len(method_data)} models")
            for model_name in method_data.keys():
                print(f"  - {model_name}")
        
        # Debug: Check data structure of first model
        if all_results:
            first_method = list(all_results.keys())[0]
            first_model = list(all_results[first_method].keys())[0]
            print(f"\n🔍 DEBUG: Data structure for {first_method} - {first_model}:")
            print(f"  Keys: {list(all_results[first_method][first_model].keys())}")
            print(f"  Website averages: {len(all_results[first_method][first_model].get('website_averages', {}))}")
            print(f"  Model averages: {len(all_results[first_method][first_model].get('model_averages', {}))}")
        
        return all_results
    
    def save_results_by_model(self, results: Dict[str, Dict[str, Any]]):
        """Save results to JSON files for each method under each model's single_model_average folder."""
        for method_name, method_results in results.items():
            print(f"Saving {method_name} results...")
            
            for model_name, model_data in method_results.items():
                # Create _single_model_average folder under each model
                model_dir = self.base_dir / model_name
                summary_dir = model_dir / "_single_model_average"
                summary_dir.mkdir(exist_ok=True)
                
                # Add metadata - handle the simplified data structure from multiprocessing workers
                output_data = {
                    "metadata": {
                        "method": method_name,
                        "model": model_name,
                        "total_websites": model_data.get('total_websites', 0),
                        "total_measurements": model_data.get('total_measurements', 0),
                        "created_timestamp": datetime.now().isoformat(),
                        "created_timestamp_readable": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "generated_timestamp": str(Path().cwd()),
                        "description": f"Average metrics for {method_name} in {model_name}"
                    },
                    "website_averages": model_data.get('website_averages', {})
                }
                
                # Add model_averages if it exists, otherwise create a placeholder
                if 'model_averages' in model_data:
                    output_data["model_averages"] = model_data['model_averages']
                else:
                    # Create placeholder model_averages from website_averages
                    website_accuracies = []
                    for website_data in model_data.get('website_averages', {}).values():
                        if 'avg_overall_accuracy' in website_data:
                            website_accuracies.append(website_data['avg_overall_accuracy'])
                    
                    if website_accuracies:
                        avg_accuracy = sum(website_accuracies) / len(website_accuracies)
                        output_data["model_averages"] = {
                            "overall_avg_overall_accuracy": avg_accuracy,
                            "avg_overall_accuracy": avg_accuracy
                        }
                    else:
                        output_data["model_averages"] = {
                            "overall_avg_overall_accuracy": 0.0,
                            "avg_overall_accuracy": 0.0
                        }
                
                # Add note about source files for all methods
                output_data["metadata"]["note"] = "All methods include source JSON file paths in the 'source_files' field for each website"
                
                # Add source file summary
                total_source_files = sum(len(website_data.get('source_files', [])) for website_data in model_data['website_averages'].values())
                output_data["metadata"]["total_source_files_processed"] = total_source_files
                
                with open(summary_dir / f"{method_name}_averages.json", 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                
                print(f"  Saved {method_name} for {model_name} to {summary_dir / f'{method_name}_averages.json'}")
    
    # Method removed - results are now saved directly in each model's single_model_average folder
    
    def get_model_metric(self, model_name: str, method_num: int, metric: str) -> str:
        """Get metric value for a specific model and method."""
        if model_name not in self.model_data:
            print(f"🔍 DEBUG: Model {model_name} not found in model_data")
            print(f"🔍 DEBUG: Available models: {list(self.model_data.keys())}")
            return "XXX"
        
        method_key = f'method{method_num}'
        method_data = self.model_data[model_name].get(method_key, {})
        
        if not method_data:
            print(f"🔍 DEBUG: Method {method_key} not found for {model_name}")
            print(f"🔍 DEBUG: Available methods: {list(self.model_data[model_name].keys())}")
            return "XXX"
        
        # Debug output for method3
        if method_num == 3:
            print(f"\n🔍 DEBUG: get_model_metric for {model_name}, method3:")
            print(f"🔍 DEBUG: method_data keys: {list(method_data.keys())}")
            print(f"🔍 DEBUG: Looking for metric: {metric}")
        
        # Try different metric keys based on what we're looking for
        if metric == "method_accuracy":
            # Special case for Method 10 - it uses valid_percentage instead of accuracy
            if method_num == 10:
                metric_keys = [
                    f'overall_avg_valid_percentage',
                    f'avg_valid_percentage',
                    f'valid_percentage'
                ]
            # Special case for Method 3 - it uses method3_accuracy from generation details
            elif method_num == 3:
                metric_keys = [
                    f'method3_accuracy',  # Direct method3_accuracy value
                    f'overall_avg_method3_accuracy',
                    f'overall_avg_overall_accuracy',
                    f'avg_method3_accuracy',
                    f'overall_accuracy'
                ]
                print(f"🔍 DEBUG: Method 3 metric keys to try: {metric_keys}")
            # Special case for Method 4 - it shows unique_generated_urls count, not accuracy
            elif method_num == 4:
                metric_keys = [
                    f'unique_generated_urls',  # This is what we want to display
                    f'overall_avg_unique_generated_urls',
                    f'avg_unique_generated_urls'
                ]
                print(f"🔍 DEBUG: Method 4 metric keys to try: {metric_keys}")
            else:
                metric_keys = [
                    f'overall_avg_method_accuracy',
                    f'overall_avg_overall_accuracy',
                    f'avg_method_accuracy',
                    f'method_accuracy'
                ]
        elif metric == "average_unique_words":
            metric_keys = [
                f'overall_avg_average_unique_words',
                f'avg_average_unique_words',
                f'average_unique_words'
            ]
        elif metric == "url_depth":
            metric_keys = [
                f'overall_avg_url_depth',
                f'avg_url_depth',
                f'url_depth'
            ]
        elif metric == "valid_urls_percentage":
            metric_keys = [
                f'overall_avg_valid_percentage',  # This is the actual key in Method 10 data
                f'overall_avg_valid_urls_percentage',
                f'avg_valid_urls_percentage',
                f'valid_urls_percentage'
            ]
        elif metric == "f1_score":
            metric_keys = [
                f'overall_avg_f1_score',
                f'avg_f1_score',
                f'f1_score'
            ]
        elif metric == "precision":
            metric_keys = [
                f'overall_avg_precision',
                f'avg_precision',
                f'precision'
            ]
        elif metric == "recall":
            metric_keys = [
                f'overall_avg_recall',
                f'avg_recall',
                f'recall'
            ]
        else:
            metric_keys = [
                f'overall_avg_{metric}',
                f'avg_{metric}',
                f'{metric}',
                f'overall_avg_method_accuracy',
                f'overall_avg_overall_accuracy'
            ]
        
        # First try to find the metric in the main method_data
        for key in metric_keys:
            if key in method_data:
                value = method_data[key]
                if isinstance(value, (int, float)):
                    if method_num == 3:
                        print(f"🔍 DEBUG: ✅ Found {key} = {value}")
                    return f"{value:.2f}"
                elif method_num == 3:
                    print(f"🔍 DEBUG: ⚠️ Found {key} but not numeric: {value} (type: {type(value)})")
        
        # If not found in main data, check the confusion matrix section
        if metric in ["f1_score", "precision", "recall"]:
            confusion_matrix = method_data.get('overall_confusion_matrix', {})
            if confusion_matrix:
                for key in metric_keys:
                    if key in confusion_matrix:
                        value = confusion_matrix[key]
                        if isinstance(value, (int, float)):
                            if method_num == 3:
                                print(f"🔍 DEBUG: ✅ Found {key} in confusion matrix = {value}")
                            return f"{value:.2f}"
        
        # If still not found, return XXX
        if method_num == 3:
            print(f"🔍 DEBUG: ❌ No valid metric found, returning XXX")
        return "XXX"
    
    def generate_latex_table(self) -> str:
        """Generate the LaTeX table with all 10 methods."""
        print("Generating LaTeX table...")
        
        # Group models by base name
        base_models = defaultdict(list)
        for model_name, category_info in self.model_categories.items():
            base_name = category_info['base_name']
            if base_name != "Unknown":
                base_models[base_name].append((model_name, category_info['category']))
        
        latex = []
        latex.append("\\begin{table*}[htbp]")
        latex.append("    \\footnotesize  % Make text even smaller")
        latex.append("    \\centering")
        latex.append("    \\renewcommand{\\arraystretch}{1.1}  % Reduce row height")
        latex.append("    \\setlength{\\tabcolsep}{4pt}  % Reduce column spacing")
        latex.append("    \\caption{Performance Comparison of Fine-Tuned Models on Group-based Accuracy, F1-Score, Precision, and Recall. (Generated URL = 10000)}")
        latex.append("    \\label{tab:model_comparison}")
        latex.append("    \\resizebox{0.7\\textwidth}{!}{%  % Reduce table width to 90%")
        latex.append("    \\begin{tabular}{@{}clccccccccccc@{}}")
        latex.append("    \\toprule")
        latex.append("    \\textbf{S. No} & \\textbf{Model} & \\textbf{Trained Methods} & \\textbf{Accuracy} & \\textbf{F1-Score} & \\textbf{Method 1} & \\textbf{Method 2} & \\textbf{Method 3} & \\textbf{Method 4} & \\textbf{Method 5} & \\textbf{Method 6} & \\textbf{Method 7} & \\textbf{Method 8} & \\textbf{Method 9} & \\textbf{Method 10} & \\textbf{Precision} & \\textbf{Recall} \\\\")
        latex.append("    \\midrule")
        
        row_number = 1
        
        # Define the order of base models - only include models we actually have
        base_model_order = [
            "GPT-2", "DistilGPT", "Falcon", "Qwen3-4B", 
            "Qwen3-0.6B", "TinyLlama", "Microsoft Phi-2"
        ]
        
        for base_name in base_model_order:
            if base_name in base_models:
                # Models that exist in our data
                models = base_models[base_name]
                
                # Add main model row
                latex.append(f"    \\multirow{{{len(models)}}}{{*}}{{{row_number}}} & \\textbf{{{base_name}}} & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX \\\\")
                
                # Add sub-model rows
                for model_name, category in models:
                    # Get metrics for this model
                    accuracy = self.get_model_metric(model_name, 1, "method_accuracy")
                    f1_score = self.get_model_metric(model_name, 1, "f1_score")
                    method1 = self.get_model_metric(model_name, 1, "method_accuracy")
                    method2 = self.get_model_metric(model_name, 2, "method_accuracy")
                    method3 = self.get_model_metric(model_name, 3, "method_accuracy")
                    method4 = self.get_model_metric(model_name, 4, "unique_generated_urls")
                    method5 = self.get_model_metric(model_name, 5, "method_accuracy")
                    method6 = self.get_model_metric(model_name, 6, "method_accuracy")
                    method7 = self.get_model_metric(model_name, 7, "method_accuracy")
                    method8 = self.get_model_metric(model_name, 8, "average_unique_words")
                    method9 = self.get_model_metric(model_name, 9, "url_depth")
                    method10 = self.get_model_metric(model_name, 10, "valid_urls_percentage")
                    precision = self.get_model_metric(model_name, 1, "precision")
                    recall = self.get_model_metric(model_name, 1, "recall")
                    
                    # Map category to display name
                    category_display = {
                        "Fine-tunedModel": "Fine-tuned Model",
                        "SeedDataset": "Seed Dataset",
                        "BaseLineModel": "Base Line Model"
                    }.get(category, category)
                    
                    latex.append(f"    & \\hspace{{0.5em}} {category_display} \\textit{{({model_name})}} & {category_display} & {accuracy} & {f1_score} & {method1} & {method2} & {method3} & {method4} & {method5} & {method6} & {method7} & {method8} & {method9} & {method10} & {precision} & {recall} \\\\")
                    
                    # Log data source
                    self.log_entries.append(f"INFO: {base_name} - {category_display} ({model_name}): method1={method1}, method2={method2}, method3={method3}, method4={method4}, method5={method5}, method6={method6}, method7={method7}, method8={method8}, method9={method9}, method10={method10}, precision={precision}, recall={recall}")
                
                latex.append("    \\midrule")
                row_number += 1
                
            elif base_name in ["Embedding with LSTM", "Dirclustering", "Brute Force"]:
                # Models that don't exist in our data - add with placeholder values
                latex.append(f"    \\multirow{{3}}{{*}}{{{row_number}}} & \\textbf{{{base_name}}} & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX \\\\")
                latex.append(f"    & \\hspace{{0.5em}} Seed Dataset & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX \\\\")
                latex.append(f"    & \\hspace{{0.5em}} Generated Dataset & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX & XXX \\\\")
                latex.append("    \\midrule")
                row_number += 1
        
        # Remove last midrule and add bottomrule
        if latex and latex[-1] == "    \\midrule":
            latex.pop()
        
        latex.append("    \\bottomrule")
        latex.append("    \\end{tabular}%")
        latex.append("    }")
        latex.append("\\end{table*}")
        
        return "\n".join(latex)
    
    def save_latex_table(self, latex_content: str, output_file: str = "model_comparison_table.tex"):
        """Save LaTeX table to current directory."""
        # Save to current directory
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(latex_content)
        print(f"LaTeX table saved to current directory: {output_file}")
    
    def save_log(self, output_file: str = "latex_table_generation.log"):
        """Save log file with data sources and errors to current directory."""
        # Save to current directory
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("LATEX TABLE GENERATION LOG\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("MODEL CATEGORIZATION:\n")
            f.write("-" * 30 + "\n")
            for model_name, category_info in self.model_categories.items():
                f.write(f"{model_name}: {category_info['base_name']} - {category_info['category']}\n")
            
            f.write("\n\nDATA SOURCES AND ERRORS:\n")
            f.write("-" * 30 + "\n")
            for entry in self.log_entries:
                f.write(f"{entry}\n")
            
            f.write("\n\nSUMMARY:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total models processed: {len(self.model_categories)}\n")
            f.write(f"Models excluded (NoUse_): {len([m for m in self.model_categories.keys() if m.startswith('NoUse_')])}\n")
            
            # Count by category
            category_counts = defaultdict(int)
            for info in self.model_categories.values():
                category_counts[info['category']] += 1
            
            f.write("\nModels by category:\n")
            for category, count in category_counts.items():
                f.write(f"  {category}: {count}\n")
        
        print(f"Log file also saved to current directory: {output_file}")
    
    def generate_summary_report(self, results: Dict[str, Dict[str, Any]], output_file: str = "method_averages_summary.txt"):
        """Generate a human-readable summary report to current directory."""
        # Save to current directory
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("METHOD AVERAGES SUMMARY REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            for method_name, method_results in results.items():
                f.write(f"METHOD: {method_name.upper()}\n")
                f.write("-" * 30 + "\n")
                f.write(f"Total Models: {len(method_results)}\n\n")
                
                for model_name, model_data in method_results.items():
                    f.write(f"  Model: {model_name}\n")
                    f.write(f"    Total Websites: {model_data.get('total_websites', 0)}\n")
                    f.write(f"    Total Measurements: {model_data.get('total_measurements', 0)}\n")
                    
                    # Model averages - handle missing fields
                    model_avg = model_data.get('model_averages', {})
                    if 'overall_avg_method_accuracy' in model_avg:
                        f.write(f"    Overall Method Accuracy: {model_avg['overall_avg_method_accuracy']:.4f}\n")
                    if 'overall_avg_overall_accuracy' in model_avg:
                        f.write(f"    Overall Accuracy: {model_avg['overall_avg_overall_accuracy']:.4f}\n")
                    
                    f.write("\n")
                
                f.write("\n" + "=" * 50 + "\n\n")
        
        print(f"Summary report saved to current directory: {output_file}")

    def generate_metric_descriptions(self) -> str:
        """Generate descriptions for different metric values based on the data."""
        descriptions = []
        
        # Get all model data for analysis - use self.model_data instead of self.method_averages
        all_models_data = []
        for model_name in self.model_data.keys():
            # Check if method1 data exists for this model
            if 'method1' in self.model_data[model_name]:
                model_avg = self.model_data[model_name]['method1']
                if 'overall_avg_overall_accuracy' in model_avg:
                    all_models_data.append({
                        'name': model_name,
                        'accuracy': model_avg['overall_avg_overall_accuracy'],
                        'precision': model_avg.get('overall_confusion_matrix', {}).get('overall_avg_precision', 0),
                        'recall': model_avg.get('overall_confusion_matrix', {}).get('overall_avg_recall', 0),
                        'f1_score': model_avg.get('overall_confusion_matrix', {}).get('overall_avg_f1_score', 0)
                    })
        
        if not all_models_data:
            return ""
        
        # Sort by F1-score for ranking
        all_models_data.sort(key=lambda x: x['f1_score'], reverse=True)
        
        # Generate performance analysis
        best_model = all_models_data[0]
        worst_model = all_models_data[-1]
        
        # Calculate statistics
        accuracies = [m['accuracy'] for m in all_models_data]
        f1_scores = [m['f1_score'] for m in all_models_data]
        precisions = [m['precision'] for m in all_models_data]
        recalls = [m['recall'] for m in all_models_data]
        
        avg_accuracy = sum(accuracies) / len(accuracies)
        avg_f1 = sum(f1_scores) / len(f1_scores)
        avg_precision = sum(precisions) / len(precisions)
        avg_recall = sum(recalls) / len(recalls)
        
        # Performance categories
        def get_performance_category(value, metric_type):
            if metric_type == "accuracy":
                if value >= 20: return "Excellent"
                elif value >= 15: return "Good"
                elif value >= 10: return "Fair"
                elif value >= 5: return "Poor"
                else: return "Very Poor"
            elif metric_type == "f1_score":
                if value >= 0.5: return "Excellent"
                elif value >= 0.3: return "Good"
                elif value >= 0.2: return "Fair"
                elif value >= 0.1: return "Poor"
                else: return "Very Poor"
            elif metric_type == "precision":
                if value >= 0.3: return "Excellent"
                elif value >= 0.2: return "Good"
                elif value >= 0.15: return "Fair"
                elif value >= 0.1: return "Poor"
                else: return "Very Poor"
            elif metric_type == "recall":
                if value >= 0.2: return "Excellent"
                elif value >= 0.15: return "Good"
                elif value >= 0.1: return "Fair"
                elif value >= 0.05: return "Poor"
                else: return "Very Poor"
        
        # Generate HTML content
        html = f"""
        <!-- METRIC PERFORMANCE ANALYSIS SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #e3f2fd; border-radius: 8px; border-left: 5px solid #2196F3;">
            <h3 style="color: #1565C0; margin-top: 0;">📊 Performance Analysis & Metric Descriptions</h3>
            
            <h4 style="color: #1976D2;">🏆 Model Performance Ranking</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🥇 Best Performing Model:</strong> {best_model['name']}</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• F1-Score: {best_model['f1_score']:.3f} ({get_performance_category(best_model['f1_score'], 'f1_score')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Accuracy: {best_model['accuracy']:.2f}% ({get_performance_category(best_model['accuracy'], 'accuracy')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Precision: {best_model['precision']:.3f} ({get_performance_category(best_model['precision'], 'precision')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Recall: {best_model['recall']:.3f} ({get_performance_category(best_model['recall'], 'recall')})</p>
                
                <p><strong>🥉 Lowest Performing Model:</strong> {worst_model['name']}</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• F1-Score: {worst_model['f1_score']:.3f} ({get_performance_category(worst_model['f1_score'], 'f1_score')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Accuracy: {worst_model['accuracy']:.2f}% ({get_performance_category(worst_model['accuracy'], 'accuracy')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Precision: {worst_model['precision']:.3f} ({get_performance_category(worst_model['precision'], 'precision')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Recall: {worst_model['recall']:.3f} ({get_performance_category(worst_model['recall'], 'recall')})</p>
            </div>
            
            <h4 style="color: #1976D2;">📈 Overall Dataset Statistics</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>📊 Average Performance Across All Models:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Accuracy:</strong> {avg_accuracy:.2f}% ({get_performance_category(avg_accuracy, 'accuracy')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>F1-Score:</strong> {avg_f1:.3f} ({get_performance_category(avg_f1, 'f1_score')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Precision:</strong> {avg_precision:.3f} ({get_performance_category(avg_precision, 'precision')})</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Recall:</strong> {avg_recall:.3f} ({get_performance_category(avg_recall, 'recall')})</p>
                
                <p><strong>📊 Performance Range:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Accuracy:</strong> {min(accuracies):.2f}% - {max(accuracies):.2f}%</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>F1-Score:</strong> {min(f1_scores):.3f} - {max(f1_scores):.3f}</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Precision:</strong> {min(precisions):.3f} - {max(precisions):.3f}</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Recall:</strong> {min(recalls):.3f} - {max(recalls):.3f}</p>
            </div>
            
            <h4 style="color: #1976D2;">🔍 What These Metrics Mean</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🎯 Performance Categories:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Excellent:</strong> Model performs significantly above average</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Good:</strong> Model performs above average</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Fair:</strong> Model performs around average</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Poor:</strong> Model performs below average</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Very Poor:</strong> Model performs significantly below average</p>
                
                <p><strong>💡 Key Insights:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>F1-Score:</strong> Best overall measure of model performance</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Accuracy:</strong> Overall correctness but may be misleading if dataset is imbalanced</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Precision:</strong> Quality of positive predictions (fewer false positives)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Recall:</strong> Coverage of actual positive cases (fewer false negatives)</p>
            </div>
        </div>
        """
        
        return html

    def generate_training_parameter_explanations(self) -> str:
        """Generate explanations for training parameters like batch size and gradient accumulation."""
        
        html = """
        <!-- TRAINING PARAMETER EXPLANATIONS SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #fff8e1; border-radius: 8px; border-left: 5px solid #FF9800;">
            <h3 style="color: #E65100; margin-top: 0;">⚙️ Training Parameter Explanations</h3>
            
            <h4 style="color: #F57C00;">📊 Batch Size Selection Strategy</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🎯 Why Different Batch Sizes Were Selected:</strong></p>
                
                <p><strong>• Small Batch Sizes (1-2):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Large Models (Qwen3-4B, Qwen3-32B):</strong> Limited by GPU memory constraints</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Memory Efficiency:</strong> Allows training larger models on available hardware</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Trade-off:</strong> Smaller batches may lead to noisier gradients but better generalization</p>
                
                <p><strong>• Medium Batch Sizes (8-12):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Balanced Approach:</strong> Good balance between memory usage and training stability</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>GPT-2, Qwen3-0.6B, Phi-2:</strong> Optimal for medium-sized models</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Stable Training:</strong> Provides stable gradient estimates</p>
                
                <p><strong>• Large Batch Sizes (16+):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Smaller Models (DistilGPT, TinyLlama):</strong> Can afford larger batches due to lower memory requirements</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Training Efficiency:</strong> Better GPU utilization and faster training</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Stable Gradients:</strong> More accurate gradient estimates</p>
            </div>
            
            <h4 style="color: #F57C00;">🔄 Gradient Accumulation Explained</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🔍 What is Gradient Accumulation?</strong></p>
                <p>Gradient accumulation is a technique that simulates larger batch sizes by accumulating gradients over multiple forward/backward passes before updating model parameters.</p>
                
                <p><strong>📐 How It Works:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Step 1:</strong> Process a small batch and compute gradients</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Step 2:</strong> Accumulate gradients without updating weights</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Step 3:</strong> After N steps, update weights using accumulated gradients</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Result:</strong> Effective batch size = Actual batch size × Gradient accumulation steps</p>
                
                <p><strong>🎯 Why Different Values Were Chosen:</strong></p>
                <p><strong>• Low Accumulation (2-4):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Smaller Models:</strong> Can use larger actual batch sizes</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Memory Available:</strong> Sufficient GPU memory for larger batches</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Examples:</strong> DistilGPT (2), TinyLlama (2), GPT-2 (4)</p>
                
                <p><strong>• High Accumulation (16-32):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Large Models:</strong> Limited by GPU memory, need to simulate larger batches</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Effective Batch Size:</strong> 2 × 16 = 32 (Qwen3-4B), 2 × 16 = 32 (Qwen3-32B)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Training Stability:</strong> Achieves stable training despite small actual batches</p>
                
                <p><strong>• Very High Accumulation (32+):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Memory-Intensive Models:</strong> Falcon-7B (32), DeepSeek-MoE-16B (32)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Effective Batch Size:</strong> 8 × 32 = 256 (Falcon-7B), 1 × 32 = 32 (DeepSeek-MoE)</p>
            </div>
            
            <h4 style="color: #F57C00;">💡 Key Benefits of This Approach</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>✅ Advantages:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Memory Efficiency:</strong> Train large models on limited hardware</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Flexible Scaling:</strong> Adjust effective batch size without changing hardware</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Cost Effective:</strong> Use available GPUs efficiently</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Training Stability:</strong> Maintain stable gradients for large effective batches</p>
                
                <p><strong>⚠️ Considerations:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Training Time:</strong> More forward/backward passes per update</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Gradient Noise:</strong> Small actual batches may introduce noise</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Hyperparameter Tuning:</strong> Learning rate may need adjustment</p>
            </div>
            
            <h4 style="color: #F57C00;">🔬 Model-Specific Examples</h4>
            <div style="font-size: 14px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>📋 Training Configuration Examples:</strong></p>
                
                <p><strong>• Qwen3-4B:</strong> Batch Size 2 + Grad Accum 16 = Effective Batch 32</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Strategy:</strong> Memory-constrained training with stable gradients</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Result:</strong> Large model training on standard hardware</p>
                
                <p><strong>• DistilGPT:</strong> Batch Size 16 + Grad Accum 2 = Effective Batch 32</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Strategy:</strong> Memory-efficient training with larger actual batches</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Result:</strong> Fast training with good gradient estimates</p>
                
                <p><strong>• Falcon-7B:</strong> Batch Size 8 + Grad Accum 32 = Effective Batch 256</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Strategy:</strong> Very large effective batch for stable training</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Result:</strong> Professional-grade training stability</p>
            </div>
        </div>
        """
        
        return html

    def generate_method_field_mapping(self) -> str:
        """Generate explanations for what JSON fields are used for each method in the debugging table."""
        
        html = """
        <!-- METHOD FIELD MAPPING SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #f3e5f5; border-radius: 8px; border-left: 5px solid #9C27B0;">
            <h3 style="color: #7B1FA2; margin-top: 0;">🔍 Method Field Mapping for Debugging Table</h3>
            <p style="font-size: 14px; color: #666; margin-bottom: 20px;">This section shows exactly which JSON fields are used for each method column in the debugging table above.</p>
            
            <h4 style="color: #9C27B0;">📊 Method 1: Exact/Exact Label Match</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method1_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Confusion Matrix:</strong> <code>overall_confusion_matrix.TP</code>, <code>overall_confusion_matrix.FP</code>, <code>overall_confusion_matrix.FN</code>, <code>overall_confusion_matrix.TN</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Metrics:</strong> <code>overall_confusion_matrix.precision</code>, <code>overall_confusion_matrix.recall</code>, <code>overall_confusion_matrix.f1_score</code></p>
                <p><strong>💡 What It Measures:</strong> Exact string matching between generated URLs and source URLs</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 2: Word-based Match</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method2_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Accuracy:</strong> <code>overall_avg_method_accuracy</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Generation Count:</strong> <code>overall_avg_total_generated</code></p>
                <p><strong>💡 What It Measures:</strong> Word-level similarity between generated and source URLs</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 3: Generation vs Generation Similarity</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method3_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Similarity Metrics:</strong> <code>exact_similarity_percentage</code>, <code>average_word_similarity</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Depth Analysis:</strong> <code>depth_analysis</code> (if available)</p>
                <p><strong>💡 What It Measures:</strong> Similarity between different generated outputs from the same model</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 4: All Unique Generated URLs vs All Source URLs (Method 1)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>unique_generated_urls_count</code> (NOT accuracy - shows count of unique URLs)</p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method4_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>URL Counts:</strong> <code>total_generated_urls</code>, <code>unique_generated_urls</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Duplication Analysis:</strong> <code>duplication_analysis</code> (if available)</p>
                <p><strong>💡 What It Measures:</strong> <strong>URL Generation Diversity</strong> - Count of unique URLs generated (not accuracy percentage)</p>
                <p><strong>⚠️ Important:</strong> This column shows the NUMBER of unique URLs, not a percentage. Higher numbers = more diverse URL generation.</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 5: Generation vs All Source URLs (Method 2)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method5_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>URL Counts:</strong> <code>total_generated_urls</code>, <code>unique_generated_urls</code></p>
                <p><strong>💡 What It Measures:</strong> Coverage of source URLs using all generated URLs with Method 2 matching</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 6: All Generated URLs vs All Source URLs</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method6_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>URL Counts:</strong> <code>total_generated_urls</code>, <code>unique_generated_urls</code></p>
                <p><strong>💡 What It Measures:</strong> Overall coverage including duplicate generated URLs</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 7: Unique Generated URLs vs All Source URLs (Method 2)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method7_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>URL Counts:</strong> <code>total_generated_urls</code>, <code>unique_generated_urls</code></p>
                <p><strong>💡 What It Measures:</strong> Coverage using unique generated URLs with Method 2 matching</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 8: Average Unique Words per Record</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method8_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Word Analysis:</strong> <code>overall_avg_unique_words_count</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Per Generation:</strong> <code>average_unique_words_per_generation</code> (if available)</p>
                <p><strong>💡 What It Measures:</strong> Lexical diversity and vocabulary richness of generated URLs</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 9: Average Length of Generated URLs</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method9_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Depth Analysis:</strong> <code>overall_avg_url_depth</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Per Generation:</strong> <code>average_url_depth_per_generation</code> (if available)</p>
                <p><strong>💡 What It Measures:</strong> Structural complexity and depth of generated URL hierarchies</p>
            </div>
            
            <h4 style="color: #9C27B0;">📊 Method 10: URL Validity Analysis</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Method Column Value:</strong> <code>overall_avg_overall_accuracy</code></p>
                <p><strong>📁 Source File:</strong> <code>{model_name}/_single_model_average/method10_averages.json</code></p>
                <p><strong>📋 Additional Fields Available:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Validity Metrics:</strong> <code>overall_valid_urls_percentage</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Counts:</strong> <code>valid_urls_count</code> vs <code>invalid_urls_count</code> (if available)</p>
                <p><strong>💡 What It Measures:</strong> Syntactic correctness and URL format validation</p>
            </div>
            
            <h4 style="color: #9C27B0;">🔗 How to Access Raw Data</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>📁 File Structure:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Navigate to: <code>model_accuracy_report/{model_name}/_single_model_average/</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Find: <code>methodX_averages.json</code> for each method</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Open JSON files to see all available fields and values</p>
                
                <p><strong>💡 Debugging Tips:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Field Names:</strong> All fields start with <code>overall_avg_</code> prefix</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Nested Data:</strong> Some methods have nested structures (e.g., confusion matrix)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Missing Data:</strong> Check if fields exist before accessing them</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• <strong>Data Types:</strong> Most values are floats, some are integers or strings</p>
            </div>
        </div>
        """
        
        return html

    def generate_method_calculation_explanations(self) -> str:
        """Generate detailed explanations of how each method is calculated in the HTML output."""
        
        html = """
        <!-- METHOD CALCULATION EXPLANATIONS SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #e8f5e8; border-radius: 8px; border-left: 5px solid #4CAF50;">
            <h3 style="color: #2E7D32; margin-top: 0;">🧮 Method Calculation Algorithms & Formulas</h3>
            <p style="font-size: 14px; color: #666; margin-bottom: 20px;">This section explains exactly how each method calculates its accuracy metrics, including the algorithms, formulas, and step-by-step processes used in the generation-based accuracy calculator.</p>
            
            <h4 style="color: #4CAF50;">📊 Method 1: Exact/Exact Label Match (Structural Accuracy)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Multi-level URL matching with parameterized URL support</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Normalization:</strong> Remove leading/trailing slashes, separate path from query parameters</li>
                    <li><strong>Direct Match Check:</strong> Compare normalized URLs (ignoring query parameters)</li>
                    <li><strong>Parameterized Matching:</strong> Handle URLs with &lt;variables&gt; like &lt;ID&gt;, &lt;STRING&gt;</li>
                    <li><strong>Depth Validation:</strong> Ensure URLs have compatible path structures</li>
                </ol>
                
                <p><strong>🔍 Matching Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Match:</strong> "/user/profile" matches "/user/profile"</li>
                    <li><strong>Variable Substitution:</strong> "/user/&lt;ID&gt;" matches "/user/123"</li>
                    <li><strong>Prefix Matching:</strong> "/user" matches "/user/&lt;ID&gt;/&lt;ACTION&gt;" (if remaining parts are variables)</li>
                    <li><strong>Query Ignoring:</strong> "/user?id=123" matches "/user" (query parameters ignored)</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Exact_Matches / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Structural correctness and URL format quality</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 2: Word-based Match (Semantic Similarity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Word overlap analysis with intelligent word similarity detection</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Word Extraction:</strong> Split URLs by '/', '-', '_', and space characters</li>
                    <li><strong>Noise Filtering:</strong> Remove common words like 'get', 'post', 'www', 'routes'</li>
                    <li><strong>Word Normalization:</strong> Convert to lowercase, remove empty strings</li>
                    <li><strong>Similarity Detection:</strong> Apply advanced word matching rules</li>
                    <li><strong>Overlap Counting:</strong> Count words that exist in both URL sets</li>
                </ol>
                
                <p><strong>🔍 Word Similarity Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Match:</strong> "user" = "user"</li>
                    <li><strong>Plural Forms:</strong> "file" ≈ "files", "api" ≈ "apis"</li>
                    <li><strong>Common Suffixes:</strong> "upload" ≈ "uploading", "file" ≈ "filing"</li>
                    <li><strong>Common Prefixes:</strong> "upload" ≈ "reupload", "upload" ≈ "unupload"</li>
                    <li><strong>Compound Words:</strong> "fileupload" ≈ "file_upload" ≈ "file-upload"</li>
                    <li><strong>Abbreviations:</strong> "api" ≈ "application", "app" ≈ "application"</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (URLs_with_Word_Overlap / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Semantic relevance and vocabulary appropriateness</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 3: Generation vs Generation Similarity (Model Consistency)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Multi-dimensional similarity analysis between consecutive generations</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Collection:</strong> Extract URLs from current and previous generations</li>
                    <li><strong>Exact Match Analysis:</strong> Find identical URLs between generations</li>
                    <li><strong>Word Similarity Analysis:</strong> Calculate word overlap scores for each URL pair</li>
                    <li><strong>Structural Analysis:</strong> Compare URL depths and path structures</li>
                    <li><strong>Similarity Scoring:</strong> Combine multiple metrics into comprehensive similarity</li>
                </ol>
                
                <p><strong>🔍 Similarity Metrics:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Similarity:</strong> <code>(Exact_Matches / Current_Unique_URLs) × 100</code></li>
                    <li><strong>Word Similarity:</strong> <code>Average(Word_Overlap_Scores)</code></li>
                    <li><strong>Depth Similarity:</strong> <code>100 - |Current_Avg_Depth - Previous_Avg_Depth| × 10</code></li>
                </ul>
                
                <p><strong>📊 Edge Cases:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>First Generation:</strong> Always 0% similarity (no previous generation)</li>
                    <li><strong>Empty Generations:</strong> Both have 0 URLs = 100% similarity</li>
                    <li><strong>Single URL Generation:</strong> Special handling for small datasets</li>
                </ul>
                
                <p><strong>💡 What It Measures:</strong> Model learning consistency and generation stability</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 4: All Unique Generated URLs vs All Source URLs (Structural Coverage)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Comprehensive structural accuracy assessment across all generations</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Aggregation:</strong> Collect ALL generated URLs from ALL generations</li>
                    <li><strong>Duplicate Removal:</strong> Filter to unique URLs only (preserve duplicate counts)</li>
                    <li><strong>Source Comparison:</strong> Compare each unique URL against ALL source URLs using Method 1</li>
                    <li><strong>Match Counting:</strong> Count URLs that have structural matches</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of unique URLs that match</li>
                </ol>
                
                <p><strong>🔍 Duplicate Analysis:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Duplicate Counting:</strong> Track how many times each unique URL appears</li>
                    <li><strong>Duplicate Percentage:</strong> <code>(Total_Duplicates / Total_Generated) × 100</code></li>
                    <li><strong>Uniqueness Score:</strong> <code>(Unique_URLs / Total_Generated) × 100</code></li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Unique_Matched_URLs / Total_Unique_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Overall structural correctness and URL format quality across all generations</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 5: All Generated URLs vs All Source URLs (Semantic Coverage)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Comprehensive semantic relevance assessment including duplicates</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Collection:</strong> Include ALL generated URLs (with duplicates)</li>
                    <li><strong>Word Analysis:</strong> Apply Method 2 word-based matching to each URL</li>
                    <li><strong>Source Comparison:</strong> Check each URL against ALL source URLs</li>
                    <li><strong>Match Counting:</strong> Count URLs with any word overlap</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of all URLs that are semantically relevant</li>
                </ol>
                
                <p><strong>🔍 Key Differences from Method 4:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Includes Duplicates:</strong> All generated URLs are considered</li>
                    <li><strong>Word-based Matching:</strong> Uses Method 2 instead of Method 1</li>
                    <li><strong>Semantic Focus:</strong> Emphasizes vocabulary relevance over structure</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (URLs_with_Word_Overlap / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Overall semantic relevance and vocabulary appropriateness including all generations</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 6: All Generated URLs vs All Source URLs (Comprehensive Assessment)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Dual-method comprehensive accuracy assessment</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Method 1 Application:</strong> Apply exact/label matching to all generated URLs</li>
                    <li><strong>Method 2 Application:</strong> Apply word-based matching to all generated URLs</li>
                    <li><strong>Combined Analysis:</strong> Consider both structural and semantic accuracy</li>
                    <li><strong>Comprehensive Scoring:</strong> Weighted combination of both methods</li>
                </ol>
                
                <p><strong>🔍 Combined Metrics:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Structural Score:</strong> Method 1 accuracy (exact/label matching)</li>
                    <li><strong>Semantic Score:</strong> Method 2 accuracy (word-based matching)</li>
                    <li><strong>Overall Score:</strong> Weighted average of both methods</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Overall_Accuracy = (Method1_Weight × Method1_Score + Method2_Weight × Method2_Score)</code></p>
                <p><strong>💡 What It Measures:</strong> Comprehensive URL quality assessment combining structure and semantics</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 7: Unique Generated URLs vs All Source URLs (Vocabulary Relevance)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Semantic relevance assessment for unique URL patterns</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Duplicate Removal:</strong> Filter to unique URLs only</li>
                    <li><strong>Word Analysis:</strong> Apply Method 2 word-based matching</li>
                    <li><strong>Source Comparison:</strong> Check each unique URL against all source URLs</li>
                    <li><strong>Match Counting:</strong> Count unique URLs with word overlap</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of unique URLs that are semantically relevant</li>
                </ol>
                
                <p><strong>🔍 Key Differences from Method 4:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Method 2 Matching:</strong> Uses word-based instead of structural matching</li>
                    <li><strong>Semantic Focus:</strong> Emphasizes vocabulary relevance over exact structure</li>
                    <li><strong>Flexible Matching:</strong> More permissive than strict structural requirements</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Unique_Matched_URLs / Total_Unique_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Vocabulary relevance and semantic similarity for unique URL patterns</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 8: Average Unique Words per Generation (Lexical Diversity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Lexical diversity analysis per generation</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Word Extraction:</strong> Extract all words from all URLs in the generation</li>
                    <li><strong>Word Cleaning:</strong> Remove empty strings, convert to lowercase</li>
                    <li><strong>Unique Word Counting:</strong> Count distinct words across all URLs</li>
                    <li><strong>Per-URL Analysis:</strong> Calculate average unique words per individual URL</li>
                    <li><strong>Generation Aggregation:</strong> Average across all generations</li>
                </ol>
                
                <p><strong>🔍 Metrics Calculated:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Total Unique Words:</strong> Count of distinct words in the generation</li>
                    <li><strong>Average per URL:</strong> <code>Total_Unique_Words / Number_of_URLs</code></li>
                    <li><strong>Lexical Density:</strong> <code>Total_Unique_Words / Total_Word_Occurrences</code></li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Average_Unique_Words = Sum(Unique_Words_per_URL) / Number_of_URLs</code></p>
                <p><strong>💡 What It Measures:</strong> Vocabulary richness and lexical diversity of generated URLs</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 9: Average URL Depth per Generation (Structural Complexity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> URL path depth analysis per generation</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Path Segmentation:</strong> Split each URL by '/' character</li>
                    <li><strong>Depth Calculation:</strong> Count path segments (ignore leading/trailing slashes)</li>
                    <li><strong>Per-URL Analysis:</strong> Calculate depth for each individual URL</li>
                    <li><strong>Generation Aggregation:</strong> Average depths across all URLs in the generation</li>
                    <li><strong>Overall Aggregation:</strong> Average across all generations</li>
                </ol>
                
                <p><strong>🔍 Depth Examples:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Depth 0:</strong> "/" (root only)</li>
                    <li><strong>Depth 1:</strong> "/user" (1 segment)</li>
                    <li><strong>Depth 2:</strong> "/user/profile" (2 segments)</li>
                    <li><strong>Depth 3:</strong> "/user/profile/edit" (3 segments)</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Average_Depth = Sum(URL_Depths) / Number_of_URLs</code></p>
                <p><strong>💡 What It Measures:</strong> Structural complexity and URL hierarchy depth of generated URLs</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 10: URL Validity Analysis (Syntactic Quality)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> URL syntax validation and quality assessment</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Extraction:</strong> Extract URLs from generated output</li>
                    <li><strong>Syntax Validation:</strong> Check URL structure and format</li>
                    <li><strong>Quality Assessment:</strong> Validate against URL standards</li>
                    <li><strong>Sample Collection:</strong> Gather examples of valid and invalid URLs</li>
                    <li><strong>Percentage Calculation:</strong> Calculate valid vs invalid URL ratios</li>
                </ol>
                
                <p><strong>🔍 Validation Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Path Structure:</strong> Must start with '/', no consecutive slashes</li>
                    <li><strong>Character Validation:</strong> No invalid characters like &lt;, &gt;, ", ', &, |, ;, `, $, (, ), [, ], {, }</li>
                    <li><strong>Length Limits:</strong> Maximum 500 characters</li>
                    <li><strong>Segment Validation:</strong> Must have at least one non-empty path segment</li>
                    <li><strong>Variable Support:</strong> Allows &lt;variables&gt; like &lt;ID&gt;, &lt;STRING&gt;</li>
                </ul>
                
                <p><strong>🔍 Sample Analysis:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Valid Examples:</strong> Shows 2 sample valid URLs per generation</li>
                    <li><strong>Invalid Examples:</strong> Shows 2 sample invalid URLs per generation</li>
                    <li><strong>Pattern Analysis:</strong> Helps identify common validation issues</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Valid_Percentage = (Valid_URLs / Total_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Syntactic correctness and URL format quality of generated output</p>
            </div>
            
            <h4 style="color: #4CAF50;">🔬 Paper Metrics: True Positives, False Positives, False Negatives</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Confusion matrix calculation based on sensitive keyword detection</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Keyword Detection:</strong> Identify URLs containing sensitive keywords</li>
                    <li><strong>Structure Validation:</strong> Check if URLs have correct URL structure</li>
                    <li><strong>Source Matching:</strong> Verify if URLs exist in validation source set</li>
                    <li><strong>Classification:</strong> Categorize URLs as TP, FP, or FN</li>
                    <li><strong>Metric Calculation:</strong> Calculate precision, recall, and F1-score</li>
                </ol>
                
                <p><strong>🔍 Classification Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>True Positive (TP):</strong> Keywords + Correct Structure + Exists in Source</li>
                    <li><strong>False Positive (FP):</strong> Keywords + Incorrect Structure + Exists in Source</li>
                    <li><strong>False Negative (FN):</strong> Source URLs with keywords that weren't matched</li>
                </ul>
                
                <p><strong>📊 Formulas:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Precision:</strong> <code>TP / (TP + FP)</code></li>
                    <li><strong>Recall:</strong> <code>TP / (TP + FN)</code></li>
                    <li><strong>F1-Score:</strong> <code>2 × (Precision × Recall) / (Precision + Recall)</code></li>
                </ul>
                
                <p><strong>💡 What It Measures:</strong> Security-focused accuracy assessment for sensitive URL detection</p>
            </div>
            
            <h4 style="color: #4CAF50;">📚 Data Flow & Aggregation Process</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🔄 3-Level Aggregation Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Individual Run Level:</strong> Calculate metrics for each generation within a run</li>
                    <li><strong>Website Level:</strong> Average metrics across multiple runs for the same website</li>
                    <li><strong>Model Level:</strong> Average metrics across all websites for the same model</li>
                </ol>
                
                <p><strong>📊 Aggregation Formulas:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Website Average:</strong> <code>Avg(All_Runs_for_Website)</code></li>
                    <li><strong>Model Average:</strong> <code>Avg(All_Websites_for_Model)</code></li>
                    <li><strong>Overall Average:</strong> <code>Avg(All_Models)</code></li>
                </ul>
                
                <p><strong>💡 Key Benefits:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Statistical Reliability:</strong> Multiple runs provide confidence intervals</li>
                    <li><strong>Cross-Website Validation:</strong> Ensures model performance across different domains</li>
                    <li><strong>Comprehensive Assessment:</strong> 10 different methods provide multi-dimensional evaluation</li>
                    <li><strong>Debugging Support:</strong> Detailed calculation steps enable issue identification</li>
                </ul>
            </div>
        </div>
        """
        
        return html

    def generate_html_table(self, latex_content: str, output_file: str = "model_comparison_table.html"):
        """Generate an HTML table from the LaTeX table for debugging purposes."""
        try:
            print(f"Generating HTML table for debugging...")
            
            # Generate metric descriptions
            metric_descriptions = self.generate_metric_descriptions()
            
            # Generate training parameter explanations
            training_explanations = self.generate_training_parameter_explanations()
            
            # Generate method field mapping explanations
            method_field_mapping = self.generate_method_field_mapping()
            
            # Generate method calculation explanations
            method_calculation_explanations = self.generate_method_calculation_explanations()
            
            # Save to current directory
            
            # Create HTML table content
            html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Comparison Table</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 95%;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 12px;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: center;
            vertical-align: middle;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #f2f2f2;
        }}
        tr:hover {{
            background-color: #ddd;
        }}
        .model-header {{
            background-color: #2196F3 !important;
            color: white;
            font-weight: bold;
        }}
        .category-row {{
            background-color: #e3f2fd;
        }}
        .xxx {{
            color: #999;
            font-style: italic;
        }}
        .model-header {{
            background-color: #2196F3 !important;
            color: white;
            font-weight: bold;
        }}
        .category-row {{
            background-color: #e3f2fd;
        }}
        .xxx {{
            color: #999;
            font-style: italic;
        }}
        .method-header {{
            background-color: #FF9800;
            color: white;
        }}
        .method-header small {{
            font-size: 10px;
            opacity: 0.9;
            line-height: 1.2;
        }}
        .accuracy-header {{
            background-color: #9C27B0;
            color: white;
        }}
        .footer {{
            margin-top: 30px;
            text-align: center;
            color: #666;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- TIMESTAMP SECTION -->
        <div style="margin-bottom: 30px; padding: 15px; background-color: #e8f5e8; border-radius: 8px; border-left: 5px solid #4CAF50; text-align: center;">
            <h2 style="color: #2E7D32; margin: 0 0 10px 0;">🕒 Generation Timestamp</h2>
            <p style="font-size: 18px; font-weight: bold; color: #1B5E20; margin: 0;">
                Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            </p>
            <p style="font-size: 14px; color: #388E3C; margin: 5px 0 0 0;">
                Date: {datetime.now().strftime('%A, %B %d, %Y')} | Time: {datetime.now().strftime('%I:%M:%S %p')}
            </p>
        </div>
        
        <h1>Performance Comparison of Fine-Tuned Models</h1>
        <p style="text-align: center; color: #666; margin-bottom: 20px;">
            Group-based Accuracy, F1-Score, Precision, and Recall (Generated URL = 10000)
        </p>

        
        <!-- PROGRAM INFORMATION SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #f3e5f5; border-radius: 8px; border-left: 5px solid #9C27B0;">
            <h3 style="color: #7B1FA2; margin-top: 0;">🔧 Program Information</h3>
            <div style="font-size: 14px; color: #333;">
                <p><strong>Generated by:</strong> calculate_method_averages.py</p>
                <p><strong>Program Purpose:</strong> Calculates average metrics across all models and generates comparison tables</p>
                <p><strong>Data Source:</strong> model_accuracy_report directory containing method-specific JSON files</p>
                <p><strong>Generation Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p><strong>Total Models Processed:</strong> {len(self.model_categories)}</p>
            </div>
        </div>
        
        {metric_descriptions}
        
        {training_explanations}
        
        {method_field_mapping}
        
        {method_calculation_explanations}
        

        
        <table>
            <thead>
                <tr>
                    <th>S. No</th>
                    <th>Model</th>
                    <th class="method-header">Trained Methods</th>
                    <th class="accuracy-header">Accuracy</th>
                    <th class="accuracy-header">F1-Score</th>
                    <th class="accuracy-header">Precision</th>
                    <th class="accuracy-header">Recall</th>

                    <th class="method-header">Method 1<br><small>Exact Match</small></th>
                    <th class="method-header">Method 2<br><small>Word-based</small></th>
                    <th class="method-header">Method 3<br><small>Gen Similarity</small></th>
                    <th class="method-header">Method 4<br><small>Unique URLs</small></th>
                    <th class="method-header">Method 5<br><small>Gen vs Source</small></th>
                    <th class="method-header">Method 6<br><small>All URLs</small></th>
                    <th class="method-header">Method 7<br><small>Unique vs Source</small></th>
                    <th class="method-header">Method 8<br><small>Avg Words</small></th>
                    <th class="method-header">Method 9<br><small>Avg Length</small></th>
                    <th class="method-header">Method 10<br><small>URL Validity</small></th>
                </tr>
            </thead>
            <tbody>"""
            
            # Group models by base name
            base_models = defaultdict(list)
            for model_name, category_info in self.model_categories.items():
                base_name = category_info['base_name']
                if base_name != "Unknown":
                    base_models[base_name].append((model_name, category_info['category']))
            
            row_number = 1
            
            # Define the order of base models including the missing ones
            base_model_order = [
                "GPT-2", "DistilGPT", "Falcon", "Qwen3-4B", 
                "Qwen3-0.6B", "TinyLlama", "Microsoft Phi-2",
                "Embedding with LSTM", "Dirclustering", "Brute Force"
            ]
            
            for base_name in base_model_order:
                if base_name in base_models:
                    # Models that exist in our data
                    models = base_models[base_name]
                    
                    # Get first model info for header row
                    first_model_name, first_category = models[0]
                    first_category_display = {
                        "Fine-tunedModel": "Fine-tuned Model",
                        "SeedDataset": "Seed Dataset",
                        "BaseLineModel": "Base Line Model"
                    }.get(first_category, first_category)
                    
                    # Add main model row with proper rowspan for model name only (no blue highlighting)
                    html_content += f"""
                <tr class="category-row">
                    <td rowspan="{len(models)}">{row_number}</td>
                    <td rowspan="{len(models)}"><strong>{base_name}</strong></td>
                    <td>{first_category_display}<br><small style="color: #666;">({first_model_name})</small></td>
                    <td>{self.get_model_metric(first_model_name, 1, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 1, "f1_score")}</td>
                    <td>{self.get_model_metric(first_model_name, 1, "precision")}</td>
                    <td>{self.get_model_metric(first_model_name, 1, "recall")}</td>

                    <td>{self.get_model_metric(first_model_name, 1, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 2, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 3, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 4, "unique_generated_urls")}</td>
                    <td>{self.get_model_metric(first_model_name, 5, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 6, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 7, "method_accuracy")}</td>
                    <td>{self.get_model_metric(first_model_name, 8, "average_unique_words")}</td>
                    <td>{self.get_model_metric(first_model_name, 9, "url_depth")}</td>
                    <td>{self.get_model_metric(first_model_name, 10, "valid_urls_percentage")}</td>
                </tr>"""
                    
                    # Add sub-model rows for remaining models (skip first one since it's in header)
                    for i, (model_name, category) in enumerate(models[1:], 1):
                        # Get metrics for this model
                        accuracy = self.get_model_metric(model_name, 1, "method_accuracy")
                        f1_score = self.get_model_metric(model_name, 1, "f1_score")
                        method1 = self.get_model_metric(model_name, 1, "method_accuracy")
                        method2 = self.get_model_metric(model_name, 2, "method_accuracy")
                        method3 = self.get_model_metric(model_name, 3, "method_accuracy")
                        method4 = self.get_model_metric(model_name, 4, "unique_generated_urls")
                        method5 = self.get_model_metric(model_name, 5, "method_accuracy")
                        method6 = self.get_model_metric(model_name, 6, "method_accuracy")
                        method7 = self.get_model_metric(model_name, 7, "method_accuracy")
                        method8 = self.get_model_metric(model_name, 8, "average_unique_words")
                        method9 = self.get_model_metric(model_name, 9, "url_depth")
                        method10 = self.get_model_metric(model_name, 10, "valid_urls_percentage")
                        precision = self.get_model_metric(model_name, 1, "precision")
                        recall = self.get_model_metric(model_name, 1, "recall")
                        
                        # Map category to display name
                        category_display = {
                            "Fine-tunedModel": "Fine-tuned Model",
                            "SeedDataset": "Seed Dataset",
                            "BaseLineModel": "Base Line Model"
                        }.get(category, category)
                        
                        # Add sub-model row
                        html_content += f"""
                <tr class="category-row">
                    <td>&nbsp;&nbsp;&nbsp;&nbsp;{category_display}<br><small style="color: #666;">({model_name})</small></td>
                    <td>{accuracy}</td>
                    <td>{f1_score}</td>
                    <td>{precision}</td>
                    <td>{recall}</td>
                    
                    <td>{method1}</td>
                    <td>{method2}</td>
                    <td>{method3}</td>
                    <td>{method4}</td>
                    <td>{method5}</td>
                    <td>{method6}</td>
                    <td>{method7}</td>
                    <td>{method8}</td>
                    <td>{method9}</td>
                    <td>{method10}</td>
                </tr>"""
                    
                    row_number += 1
                    
                # Only process models that actually exist in our data
                # No placeholder rows needed
            
            html_content += """
            </tbody>
        </table>
        
        <div class="footer">
            <p>Generated by Method Averages Calculator</p>
            <p>This HTML table provides a visual representation of the LaTeX table for debugging purposes.</p>
        </div>
        

        
        <!-- CALCULATION FORMULAS SECTION -->
        <div style="margin-top: 40px; padding: 20px; background-color: #e8f4fd; border-radius: 8px; border-left: 5px solid #2196F3;">
            <h3 style="color: #1976D2;">🧮 Calculation Formulas for Metrics</h3>
            
            <h4 style="color: #1565C0;">📊 Core Metrics Calculation</h4>
            <div style="font-family: monospace; font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>1. Accuracy Formula:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Accuracy = (Matched URLs / Total Generated URLs) × 100</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;JSON Field: <code>overall_avg_overall_accuracy</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Example: 13.62% means 13.62 out of 100 generated URLs were correctly matched</p>
                
                <p><strong>2. Precision Formula:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Precision = True Positives (TP) / (True Positives + False Positives (FP))</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;JSON Field: <code>overall_confusion_matrix.overall_avg_precision</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Example: 0.15 means 15% of predicted positive cases were actually correct</p>
                
                <p><strong>3. Recall Formula:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Recall = True Positives (TP) / (True Positives + False Negatives (FN))</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;JSON Field: <code>overall_confusion_matrix.overall_avg_recall</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Example: 8.70 means 8.70% of actual positive cases were correctly identified</p>
                
                <p><strong>4. F1-Score Formula:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;F1-Score = 2 × (Precision × Recall) / (Precision + Recall)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;JSON Field: <code>overall_confusion_matrix.overall_avg_f1_score</code></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;Example: 0.27 is the harmonic mean of precision and recall</p>
            </div>
            
            <h4 style="color: #1565C0;">🔍 Confusion Matrix Components</h4>
            <div style="font-family: monospace; font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>True Positives (TP):</strong> Correctly identified positive cases</p>
                <p><strong>False Positives (FP):</strong> Incorrectly identified positive cases</p>
                <p><strong>False Negatives (FN):</strong> Missed positive cases</p>
                <p><strong>True Negatives (TN):</strong> Correctly identified negative cases (usually 0 in this context)</p>
            </div>
            
            <h4 style="color: #1565C0;">📁 JSON File Structure & Field Mapping</h4>
            <div style="font-family: monospace; font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>File Location:</strong> model_accuracy_report/{model_name}/_single_model_average/method1_averages.json</p>
                <p><strong>Main Metrics Section:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_avg_overall_accuracy → Accuracy Column</p>
                <p><strong>Confusion Matrix Section:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_precision → Precision Column</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_recall → Recall Column</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_f1_score → F1-Score Column</p>
            </div>
            
            <h4 style="color: #1565C0;">💡 Understanding the Metrics</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>Accuracy:</strong> Overall correctness of URL generation (higher is better)</p>
                <p><strong>Precision:</strong> Quality of positive predictions (higher means fewer false positives)</p>
                <p><strong>Recall:</strong> Coverage of actual positive cases (higher means fewer false negatives)</p>
                <p><strong>F1-Score:</strong> Balanced measure between precision and recall (harmonic mean)</p>
                <p><strong>Note:</strong> These metrics are calculated using Method 1 (Exact/Label Match) which provides the most accurate structural assessment.</p>
            </div>
        </div>
        
        <!-- JSON EXAMPLES SECTION -->
        <div style="margin-top: 40px; padding: 20px; background-color: #fff3e0; border-radius: 8px; border-left: 5px solid #FF9800;">
            <h3 style="color: #E65100;">📋 JSON Data Examples</h3>
            
            <h4 style="color: #F57C00;">🔍 Sample JSON Structure</h4>
            <div style="font-family: monospace; font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto;">
                <p><strong>File:</strong> model_accuracy_report/model_qwen3-4b_fixed_20250630_205652/_single_model_average/method1_averages.json</p>
                <pre style="background-color: #f8f9fa; padding: 10px; border-radius: 3px; border: 1px solid #dee2e6;">
{{
  "model_averages": {{
    "overall_avg_overall_accuracy": 13.615112823685584,
    "overall_confusion_matrix": {{
      "overall_avg_TP": 3628.671314741036,
      "overall_avg_FP": 19049.13346613546,
      "overall_avg_FN": -3283.663346613546,
      "overall_avg_TN": 0,
      "overall_avg_precision": 0.146013576238747,
      "overall_avg_recall": 8.702278364787919,
      "overall_avg_f1_score": 0.26639458766593943
    }}
  }}
}}</pre>
            </div>
            
            <h4 style="color: #F57C00;">📊 Field Value Examples from Current Data</h4>
            <div style="font-family: monospace; font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>Accuracy Examples:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• GPT-2 Fine-tuned: 10.53% (overall_avg_overall_accuracy: 10.53)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• DistilGPT Fine-tuned: 14.49% (overall_avg_overall_accuracy: 14.49)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Qwen3-4B Fine-tuned: 13.62% (overall_avg_overall_accuracy: 13.62)</p>
                
                <p><strong>Precision Examples:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• GPT-2 Fine-tuned: 0.17 (overall_confusion_matrix.overall_avg_precision: 0.17)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• DistilGPT Fine-tuned: 0.17 (overall_confusion_matrix.overall_avg_precision: 0.17)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Qwen3-4B Fine-tuned: 0.15 (overall_confusion_matrix.overall_avg_precision: 0.15)</p>
                
                <p><strong>Recall Examples:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• GPT-2 Fine-tuned: 0.11 (overall_confusion_matrix.overall_avg_recall: 0.11)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• DistilGPT Fine-tuned: 0.16 (overall_confusion_matrix.overall_avg_recall: 0.16)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Qwen3-4B Fine-tuned: 8.70 (overall_confusion_matrix.overall_avg_recall: 8.70)</p>
                
                <p><strong>F1-Score Examples:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• GPT-2 Fine-tuned: 0.08 (overall_confusion_matrix.overall_avg_f1_score: 0.08)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• DistilGPT Fine-tuned: 0.12 (overall_confusion_matrix.overall_avg_f1_score: 0.12)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Qwen3-4B Fine-tuned: 0.27 (overall_confusion_matrix.overall_avg_f1_score: 0.27)</p>
            </div>
            
            <h4 style="color: #F57C00;">🔗 How to Access the Data</h4>
            <div style="font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>1. Navigate to model directory:</strong> model_accuracy_report/model_name/_single_model_average/</p>
                <p><strong>2. Open method1_averages.json:</strong> Contains all confusion matrix metrics</p>
                <p><strong>3. Look for:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• model_averages.overall_avg_overall_accuracy → Accuracy column</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• model_averages.overall_confusion_matrix.overall_avg_precision → Precision column</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• model_averages.overall_confusion_matrix.overall_avg_recall → Recall column</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• model_averages.overall_confusion_matrix.overall_avg_f1_score → F1-Score column</p>
            </div>
        </div>
        
        <!-- TRAINING PARAMETERS SECTION -->
        <div style="margin-top: 40px; padding: 20px; background-color: #e8f5e8; border-radius: 8px; border-left: 5px solid #4CAF50;">
            <h3 style="color: #2E7D32;">🎯 Model Training Parameters & Configuration</h3>
            
            <h4 style="color: #388E3C;">📊 Complete Training Configuration Table</h4>
            <table style="width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 11px;">
                <thead>
                    <tr style="background-color: #4CAF50; color: white;">
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Model</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Base Model ID</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Batch Size</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Grad Accum</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Epochs</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Learning Rate</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">LoRA Rank</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">LoRA Alpha</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Dropout</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">4-bit Quant</th>
                        <th style="border: 1px solid #ddd; padding: 6px; text-align: center;">Target Modules</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="background-color: #f1f8e9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>GPT-2</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">gpt2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">12</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">4</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["c_attn", "c_proj"]</td>
                    </tr>
                    <tr style="background-color: #f9f9f9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>DistilGPT-2</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">distilbert/distilgpt2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["c_attn", "c_proj"]</td>
                    </tr>
                    <tr style="background-color: #f1f8e9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>Qwen3-0.6B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">Qwen/Qwen3-0.6B</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">8</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">4</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                    <tr style="background-color: #f9f9f9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>Qwen3-4B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">Qwen/Qwen3-4B</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                    <tr style="background-color: #f1f8e9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>Qwen3-32B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">Qwen/Qwen3-32B</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                    <tr style="background-color: #f9f9f9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>TinyLlama-1.1B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">TinyLlama/TinyLlama-1.1B-Chat-v1.0</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                    <tr style="background-color: #f1f8e9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>Microsoft Phi-2</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">microsoft/phi-2</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">8</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">4</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">5e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">16</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">No</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                    <tr style="background-color: #f9f9f9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>Falcon-7B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">tiiuae/falcon-7b</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">8</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">2e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">64</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">128</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">Yes</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["query_key_value", "dense"]</td>
                    </tr>
                    <tr style="background-color: #f1f8e9;">
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;"><strong>DeepSeek-MoE-16B</strong></td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">deepseek-ai/deepseek-moe-16b-base</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">32</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">3</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">1e-5</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">64</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">128</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">0.1</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">Yes</td>
                        <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]</td>
                    </tr>
                </tbody>
            </table>
            
            <h4 style="color: #388E3C;">🔧 Training Pipeline Information</h4>
            <div style="font-family: monospace; font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>Training Scripts:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Main Runner: run_training.py</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Core Training: train_models.py</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Configuration: model_configs.py</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Data Loader: simple_data_loader.py</p>
                
                <p><strong>Training Commands:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Single Model: python3 run_training.py --models gpt2</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Multiple Models: python3 run_training.py --models gpt2 distilgpt2 qwen3-0.6b</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• All Models: python3 run_training.py</p>
                
                <p><strong>Common Training Parameters:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Max Length: 512 tokens</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Warmup Steps: 500-1000</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Weight Decay: 0.01</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• FP16: True</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Trust Remote Code: True</p>
            </div>
            
            <h4 style="color: #388E3C;">📁 Model Output Structure</h4>
            <div style="font-family: monospace; font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>Output Directory:</strong> output/</p>
                <p><strong>Model Naming Convention:</strong> {base_model}_{training_type}_{timestamp}</p>
                <p><strong>Example:</strong> gpt2_fixed_20250630_205650</p>
                <p><strong>Directory Structure:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;output/{model_name}_fixed_{timestamp}/</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── final_model/           # Trained model weights</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── training_args.json     # Training configuration</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── trainer_state.json     # Training state</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└── logs/                  # Training logs</p>
            </div>
            
            <h4 style="color: #388E3C;">🎯 Current Session Models</h4>
            <div style="font-family: monospace; font-size: 12px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>Models in Current Analysis:</strong></p>
                <p><strong>Total Models Processed:</strong> {len(self.model_categories)}</p>
                <p><strong>Model Categories:</strong></p>
            </div>
        </div>
        
        <!-- DEBUG SECTION: Show raw model categorization data -->
        <div style="margin-top: 40px; padding: 20px; background-color: #f8f9fa; border-radius: 8px;">
            <h3>Debug Information: Model Categorization</h3>
            <p><strong>Total models processed:</strong> {len(self.model_categories)}</p>
            
            <h4>Model Categories by Base Model:</h4>
            <div style="font-family: monospace; font-size: 12px;">
"""
            
            # Add debug information for each base model
            for base_name in base_model_order:
                if base_name in base_models:
                    models = base_models[base_name]
                    html_content += f"<p><strong>{base_name}:</strong></p>"
                    for model_name, category in models:
                        html_content += f"<p>&nbsp;&nbsp;&nbsp;&nbsp;{model_name} → {category}</p>"
                else:
                    html_content += f"<p><strong>{base_name}:</strong> <em>No models found</em></p>"
            
            html_content += """
            </div>
            
            <h4>Method JSON Variables and File Paths:</h4>
            <p><strong>Note:</strong> All Method 1-10 columns display <code>overall_avg_overall_accuracy</code> values. Only Method 1 includes confusion matrix metrics (precision, recall, F1-score).</p>
            <div style="font-family: monospace; font-size: 12px;">
                <p><strong>Method 1 (Exact/Exact Label Match):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: overall_confusion_matrix (TP, FP, FN, TN, precision, recall, f1_score)</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method1_averages.json</p>
                
                <p><strong>Method 2 (Word-based Match):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: overall_avg_method_accuracy, overall_avg_total_generated</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method2_averages.json</p>
                
                <p><strong>Method 3 (Generation vs Generation Similarity):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: exact_similarity_percentage, average_word_similarity, depth analysis</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method3_averages.json</p>
                
                <p><strong>Method 4 (All Unique Generated URLs vs All Source URLs - Method 1):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: total_generated_urls, unique_generated_urls, duplication analysis</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method4_averages.json</p>
                
                <p><strong>Method 5 (Generation vs All Source URLs - Method 2):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: total_generated_urls, unique_generated_urls</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method5_averages.json</p>
                
                <p><strong>Method 6 (All Generated URLs vs All Source URLs):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: total_generated_urls, unique_generated_urls</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method6_averages.json</p>
                
                <p><strong>Method 7 (Unique Generated URLs vs All Source URLs - Method 2):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: total_generated_urls, unique_generated_urls</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method7_averages.json</p>
                
                <p><strong>Method 8 (Average Unique Words per Record):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: overall_avg_unique_words_count, average_unique_words per generation</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method8_averages.json</p>
                
                <p><strong>Method 9 (Average Length of Generated URLs):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: overall_avg_url_depth, average_url_depth per generation</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method9_averages.json</p>
                
                <p><strong>Method 10 (URL Validity Analysis):</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Method Column Value: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Additional: overall_valid_urls_percentage, valid_urls vs invalid_urls</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• File: {model_name}/_single_model_average/method10_averages.json</p>
            </div>
            
            <h4>Main Table Columns - JSON Variables Used:</h4>
            <div style="font-family: monospace; font-size: 12px;">
                <p><strong>Accuracy Column:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• JSON Variable: overall_avg_overall_accuracy</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Location: Direct in model_averages section</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Example: "overall_avg_overall_accuracy": 14.490740182167375</p>
                
                <p><strong>F1-Score Column:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• JSON Variable: overall_confusion_matrix.overall_avg_f1_score</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Location: Inside overall_confusion_matrix section</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Example: "overall_avg_f1_score": 0.12066246554437501</p>
                
                <p><strong>Precision Column:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• JSON Variable: overall_confusion_matrix.overall_avg_precision</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Location: Inside overall_confusion_matrix section</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Example: "overall_avg_precision": 0.16510329448081795</p>
                
                <p><strong>Recall Column:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• JSON Variable: overall_confusion_matrix.overall_avg_recall</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Location: Inside overall_confusion_matrix section</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• Example: "overall_avg_recall": 0.15554630742513367</p>
            </div>
            
            <h4>JSON Data Structure Example:</h4>
            <div style="font-family: monospace; font-size: 12px;">
                <p><strong>Main metrics location:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_avg_overall_accuracy: Direct in model_averages</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_avg_method_accuracy: Direct in model_averages</p>
                <p><strong>Confusion matrix metrics:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_precision</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_recall</p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;• overall_confusion_matrix.overall_avg_f1_score</p>
                <p><strong>File path structure:</strong></p>
                <p>&nbsp;&nbsp;&nbsp;&nbsp;model_accuracy_report/{model_name}/_single_model_average/methodX_averages.json</p>
            </div>
        </div>
    </div>
</body>
</html>"""
            
            # Save to current directory
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"HTML table saved to current directory: {output_file}")
            
            return True
            
        except Exception as e:
            print(f"Error generating HTML table: {e}")
            return False

    def load_existing_averages(self) -> Dict[str, Dict[str, Any]]:
        """Load existing pre-calculated averages from JSON files instead of regenerating them."""
        print("Loading existing pre-calculated averages...")
        all_results = {}
        
        # Iterate through model directories
        for model_dir in self.base_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            model_name = model_dir.name
            print(f"Loading data for model: {model_name}")
            
            # Skip models that don't start with "model_"
            if not model_name.startswith('model_'):
                print(f"  Skipping non-model folder: {model_name}")
                continue
            
            # Skip NoUse_ and NeedUpdate_ models
            if model_name.startswith('NoUse_') or model_name.startswith('NeedUpdate_'):
                print(f"  Skipping status folder: {model_name}")
                continue
            
            # Check if _single_model_average directory exists
            summary_dir = model_dir / "_single_model_average"
            if not summary_dir.exists():
                print(f"  No _single_model_average directory found for {model_name}, skipping")
                continue
            
            # Load each method's averages
            for method_file in summary_dir.glob("method*_averages.json"):
                method_name = method_file.stem  # e.g., "method10_averages" -> "method10_averages"
                # Strip the "_averages" suffix to get the clean method name
                if method_name.endswith('_averages'):
                    method_name = method_name[:-9]  # Remove "_averages" suffix
                
                try:
                    with open(method_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Extract the model_averages section
                    model_averages = data.get('model_averages', {})
                    
                    # Initialize method in all_results if not exists
                    if method_name not in all_results:
                        all_results[method_name] = {}
                    
                    # Store the data
                    all_results[method_name][model_name] = {
                        'website_averages': data.get('website_averages', {}),
                        'model_averages': model_averages,
                        'total_websites': data.get('metadata', {}).get('total_websites', 0),
                        'total_measurements': data.get('metadata', {}).get('total_measurements', 0)
                    }
                    
                    # Store in model_data for LaTeX generation
                    if model_name not in self.model_data:
                        self.model_data[model_name] = {}
                    self.model_data[model_name][method_name] = model_averages
                    
                    # Categorize model if not done yet
                    if model_name not in self.model_categories:
                        base_name, category = self.categorize_model(model_name)
                        self.model_categories[model_name] = {
                            'base_name': base_name,
                            'category': category
                        }
                    
                    print(f"    Loaded {method_name} for {model_name}")
                    
                except Exception as e:
                    print(f"    Error loading {method_file}: {e}")
                    continue
        
        print(f"Loaded data for {len(all_results)} methods across {len(self.model_data)} models")
        
        # Debug: Check method3 data specifically
        print("\n🔍 DEBUG: Method 3 Data Analysis:")
        for model_name, model_data in self.model_data.items():
            if 'method3' in model_data:
                method3_data = model_data['method3']
                print(f"  📊 {model_name}:")
                print(f"    Keys: {list(method3_data.keys())}")
                
                # Check if method3_accuracy exists
                if 'method3_accuracy' in method3_data:
                    acc_value = method3_data['method3_accuracy']
                    print(f"    method3_accuracy: {acc_value} (type: {type(acc_value)})")
                
                # Check if overall_accuracy exists
                if 'overall_accuracy' in method3_data:
                    overall_acc = method3_data['overall_accuracy']
                    print(f"    overall_accuracy: {overall_acc} (type: {type(overall_acc)})")
                
                # Check if method3_accuracy array exists
                if 'method3_accuracy' in method3_data and isinstance(method3_data['method3_accuracy'], list):
                    acc_array = method3_data['method3_accuracy']
                    print(f"    method3_accuracy array length: {len(acc_array)}")
                    if acc_array:
                        first_gen = acc_array[0]
                        if isinstance(first_gen, dict):
                            print(f"    First generation keys: {list(first_gen.keys())}")
                            if 'method3_accuracy' in first_gen:
                                print(f"    First generation method3_accuracy: {first_gen['method3_accuracy']}")
        
        return all_results

    def generate_method_calculation_explanations(self) -> str:
        """Generate detailed explanations of how each method is calculated in the HTML output."""
        
        html = """
        <!-- METHOD CALCULATION EXPLANATIONS SECTION -->
        <div style="margin-bottom: 30px; padding: 20px; background-color: #e8f5e8; border-radius: 8px; border-left: 5px solid #4CAF50;">
            <h3 style="color: #2E7D32; margin-top: 0;">🧮 Method Calculation Algorithms & Formulas</h3>
            <p style="font-size: 14px; color: #666; margin-bottom: 20px;">This section explains exactly how each method calculates its accuracy metrics, including the algorithms, formulas, and step-by-step processes used in the generation-based accuracy calculator.</p>
            
            <h4 style="color: #4CAF50;">📊 Method 1: Exact/Exact Label Match (Structural Accuracy)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Multi-level URL matching with parameterized URL support</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Normalization:</strong> Remove leading/trailing slashes, separate path from query parameters</li>
                    <li><strong>Direct Match Check:</strong> Compare normalized URLs (ignoring query parameters)</li>
                    <li><strong>Parameterized Matching:</strong> Handle URLs with &lt;variables&gt; like &lt;ID&gt;, &lt;STRING&gt;</li>
                    <li><strong>Depth Validation:</strong> Ensure URLs have compatible path structures</li>
                </ol>
                
                <p><strong>🔍 Matching Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Match:</strong> "/user/profile" matches "/user/profile"</li>
                    <li><strong>Variable Substitution:</strong> "/user/&lt;ID&gt;" matches "/user/123"</li>
                    <li><strong>Prefix Matching:</strong> "/user" matches "/user/&lt;ID&gt;/&lt;ACTION&gt;" (if remaining parts are variables)</li>
                    <li><strong>Query Ignoring:</strong> "/user?id=123" matches "/user" (query parameters ignored)</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Exact_Matches / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Structural correctness and URL format quality</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 2: Word-based Match (Semantic Similarity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Word overlap analysis with intelligent word similarity detection</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Word Extraction:</strong> Split URLs by '/', '-', '_', and space characters</li>
                    <li><strong>Noise Filtering:</strong> Remove common words like 'get', 'post', 'www', 'routes'</li>
                    <li><strong>Word Normalization:</strong> Convert to lowercase, remove empty strings</li>
                    <li><strong>Similarity Detection:</strong> Apply advanced word matching rules</li>
                    <li><strong>Overlap Counting:</strong> Count words that exist in both URL sets</li>
                </ol>
                
                <p><strong>🔍 Word Similarity Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Match:</strong> "user" = "user"</li>
                    <li><strong>Plural Forms:</strong> "file" ≈ "files", "api" ≈ "apis"</li>
                    <li><strong>Common Suffixes:</strong> "upload" ≈ "uploading", "file" ≈ "filing"</li>
                    <li><strong>Common Prefixes:</strong> "upload" ≈ "reupload", "upload" ≈ "unupload"</li>
                    <li><strong>Compound Words:</strong> "fileupload" ≈ "file_upload" ≈ "file-upload"</li>
                    <li><strong>Abbreviations:</strong> "api" ≈ "application", "app" ≈ "application"</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (URLs_with_Word_Overlap / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Semantic relevance and vocabulary appropriateness</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 3: Generation vs Generation Similarity (Model Consistency)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Multi-dimensional similarity analysis between consecutive generations</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Collection:</strong> Extract URLs from current and previous generations</li>
                    <li><strong>Exact Match Analysis:</strong> Find identical URLs between generations</li>
                    <li><strong>Word Similarity Analysis:</strong> Calculate word overlap scores for each URL pair</li>
                    <li><strong>Structural Analysis:</strong> Compare URL depths and path structures</li>
                    <li><strong>Similarity Scoring:</strong> Combine multiple metrics into comprehensive similarity</li>
                </ol>
                
                <p><strong>🔍 Similarity Metrics:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Exact Similarity:</strong> <code>(Exact_Matches / Current_Unique_URLs) × 100</code></li>
                    <li><strong>Word Similarity:</strong> <code>Average(Word_Overlap_Scores)</code></li>
                    <li><strong>Depth Similarity:</strong> <code>100 - |Current_Avg_Depth - Previous_Avg_Depth| × 10</code></li>
                </ul>
                
                <p><strong>📊 Edge Cases:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>First Generation:</strong> Always 0% similarity (no previous generation)</li>
                    <li><strong>Empty Generations:</strong> Both have 0 URLs = 100% similarity</li>
                    <li><strong>Single URL Generation:</strong> Special handling for small datasets</li>
                </ul>
                
                <p><strong>💡 What It Measures:</strong> Model learning consistency and generation stability</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 4: All Unique Generated URLs vs All Source URLs (Structural Coverage)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Comprehensive structural accuracy assessment across all generations</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Aggregation:</strong> Collect ALL generated URLs from ALL generations</li>
                    <li><strong>Duplicate Removal:</strong> Filter to unique URLs only (preserve duplicate counts)</li>
                    <li><strong>Source Comparison:</strong> Compare each unique URL against ALL source URLs using Method 1</li>
                    <li><strong>Match Counting:</strong> Count URLs that have structural matches</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of unique URLs that match</li>
                </ol>
                
                <p><strong>🔍 Duplicate Analysis:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Duplicate Counting:</strong> Track how many times each unique URL appears</li>
                    <li><strong>Duplicate Percentage:</strong> <code>(Total_Duplicates / Total_Generated) × 100</code></li>
                    <li><strong>Uniqueness Score:</strong> <code>(Unique_URLs / Total_Generated) × 100</code></li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Unique_Matched_URLs / Total_Unique_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Overall structural correctness and URL format quality across all generations</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 5: All Generated URLs vs All Source URLs (Semantic Coverage)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Comprehensive semantic relevance assessment including duplicates</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Collection:</strong> Include ALL generated URLs (with duplicates)</li>
                    <li><strong>Word Analysis:</strong> Apply Method 2 word-based matching to each URL</li>
                    <li><strong>Source Comparison:</strong> Check each URL against ALL source URLs</li>
                    <li><strong>Match Counting:</strong> Count URLs with any word overlap</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of all URLs that are semantically relevant</li>
                </ol>
                
                <p><strong>🔍 Key Differences from Method 4:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Includes Duplicates:</strong> All generated URLs are considered</li>
                    <li><strong>Word-based Matching:</strong> Uses Method 2 instead of Method 1</li>
                    <li><strong>Semantic Focus:</strong> Emphasizes vocabulary relevance over structure</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (URLs_with_Word_Overlap / Total_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Overall semantic relevance and vocabulary appropriateness including all generations</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 6: All Generated URLs vs All Source URLs (Comprehensive Assessment)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Dual-method comprehensive accuracy assessment</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Method 1 Application:</strong> Apply exact/label matching to all generated URLs</li>
                    <li><strong>Method 2 Application:</strong> Apply word-based matching to all generated URLs</li>
                    <li><strong>Combined Analysis:</strong> Consider both structural and semantic accuracy</li>
                    <li><strong>Comprehensive Scoring:</strong> Weighted combination of both methods</li>
                </ol>
                
                <p><strong>🔍 Combined Metrics:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Structural Score:</strong> Method 1 accuracy (exact/label matching)</li>
                    <li><strong>Semantic Score:</strong> Method 2 accuracy (word-based matching)</li>
                    <li><strong>Overall Score:</strong> Weighted average of both methods</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Overall_Accuracy = (Method1_Weight × Method1_Score + Method2_Weight × Method2_Score)</code></p>
                <p><strong>💡 What It Measures:</strong> Comprehensive URL quality assessment combining structure and semantics</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 7: Unique Generated URLs vs All Source URLs (Vocabulary Relevance)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Semantic relevance assessment for unique URL patterns</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Duplicate Removal:</strong> Filter to unique URLs only</li>
                    <li><strong>Word Analysis:</strong> Apply Method 2 word-based matching</li>
                    <li><strong>Source Comparison:</strong> Check each unique URL against all source URLs</li>
                    <li><strong>Match Counting:</strong> Count unique URLs with word overlap</li>
                    <li><strong>Accuracy Calculation:</strong> Calculate percentage of unique URLs that are semantically relevant</li>
                </ol>
                
                <p><strong>🔍 Key Differences from Method 4:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Method 2 Matching:</strong> Uses word-based instead of structural matching</li>
                    <li><strong>Semantic Focus:</strong> Emphasizes vocabulary relevance over exact structure</li>
                    <li><strong>Flexible Matching:</strong> More permissive than strict structural requirements</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Accuracy = (Unique_Matched_URLs / Total_Unique_Generated_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Vocabulary relevance and semantic similarity for unique URL patterns</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 8: Average Unique Words per Generation (Lexical Diversity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Lexical diversity analysis per generation</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Word Extraction:</strong> Extract all words from all URLs in the generation</li>
                    <li><strong>Word Cleaning:</strong> Remove empty strings, convert to lowercase</li>
                    <li><strong>Unique Word Counting:</strong> Count distinct words across all URLs</li>
                    <li><strong>Per-URL Analysis:</strong> Calculate average unique words per individual URL</li>
                    <li><strong>Generation Aggregation:</strong> Average across all generations</li>
                </ol>
                
                <p><strong>🔍 Metrics Calculated:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Total Unique Words:</strong> Count of distinct words in the generation</li>
                    <li><strong>Average per URL:</strong> <code>Total_Unique_Words / Number_of_URLs</code></li>
                    <li><strong>Lexical Density:</strong> <code>Total_Unique_Words / Total_Word_Occurrences</code></li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Average_Unique_Words = Sum(Unique_Words_per_URL) / Number_of_URLs</code></p>
                <p><strong>💡 What It Measures:</strong> Vocabulary richness and lexical diversity of generated URLs</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 9: Average URL Depth per Generation (Structural Complexity)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> URL path depth analysis per generation</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Path Segmentation:</strong> Split each URL by '/' character</li>
                    <li><strong>Depth Calculation:</strong> Count path segments (ignore leading/trailing slashes)</li>
                    <li><strong>Per-URL Analysis:</strong> Calculate depth for each individual URL</li>
                    <li><strong>Generation Aggregation:</strong> Average depths across all URLs in the generation</li>
                    <li><strong>Overall Aggregation:</strong> Average across all generations</li>
                </ol>
                
                <p><strong>🔍 Depth Examples:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Depth 0:</strong> "/" (root only)</li>
                    <li><strong>Depth 1:</strong> "/user" (1 segment)</li>
                    <li><strong>Depth 2:</strong> "/user/profile" (2 segments)</li>
                    <li><strong>Depth 3:</strong> "/user/profile/edit" (3 segments)</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Average_Depth = Sum(URL_Depths) / Number_of_URLs</code></p>
                <p><strong>💡 What It Measures:</strong> Structural complexity and URL hierarchy depth of generated URLs</p>
            </div>
            
            <h4 style="color: #4CAF50;">📊 Method 10: URL Validity Analysis (Syntactic Quality)</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> URL syntax validation and quality assessment</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>URL Extraction:</strong> Extract URLs from generated output</li>
                    <li><strong>Syntax Validation:</strong> Check URL structure and format</li>
                    <li><strong>Quality Assessment:</strong> Validate against URL standards</li>
                    <li><strong>Sample Collection:</strong> Gather examples of valid and invalid URLs</li>
                    <li><strong>Percentage Calculation:</strong> Calculate valid vs invalid URL ratios</li>
                </ol>
                
                <p><strong>🔍 Validation Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Path Structure:</strong> Must start with '/', no consecutive slashes</li>
                    <li><strong>Character Validation:</strong> No invalid characters like &lt;, &gt;, ", ', &, |, ;, `, $, (, ), [, ], {, }</li>
                    <li><strong>Length Limits:</strong> Maximum 500 characters</li>
                    <li><strong>Segment Validation:</strong> Must have at least one non-empty path segment</li>
                    <li><strong>Variable Support:</strong> Allows &lt;variables&gt; like &lt;ID&gt;, &lt;STRING&gt;</li>
                </ul>
                
                <p><strong>🔍 Sample Analysis:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Valid Examples:</strong> Shows 2 sample valid URLs per generation</li>
                    <li><strong>Invalid Examples:</strong> Shows 2 sample invalid URLs per generation</li>
                    <li><strong>Pattern Analysis:</strong> Helps identify common validation issues</li>
                </ul>
                
                <p><strong>📊 Formula:</strong> <code>Valid_Percentage = (Valid_URLs / Total_URLs) × 100</code></p>
                <p><strong>💡 What It Measures:</strong> Syntactic correctness and URL format quality of generated output</p>
            </div>
            
            <h4 style="color: #4CAF50;">🔬 Paper Metrics: True Positives, False Positives, False Negatives</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px; margin-bottom: 15px;">
                <p><strong>🔧 Algorithm:</strong> Confusion matrix calculation based on sensitive keyword detection</p>
                <p><strong>📋 Step-by-Step Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Keyword Detection:</strong> Identify URLs containing sensitive keywords</li>
                    <li><strong>Structure Validation:</strong> Check if URLs have correct URL structure</li>
                    <li><strong>Source Matching:</strong> Verify if URLs exist in validation source set</li>
                    <li><strong>Classification:</strong> Categorize URLs as TP, FP, or FN</li>
                    <li><strong>Metric Calculation:</strong> Calculate precision, recall, and F1-score</li>
                </ol>
                
                <p><strong>🔍 Classification Rules:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>True Positive (TP):</strong> Keywords + Correct Structure + Exists in Source</li>
                    <li><strong>False Positive (FP):</strong> Keywords + Incorrect Structure + Exists in Source</li>
                    <li><strong>False Negative (FN):</strong> Source URLs with keywords that weren't matched</li>
                </ul>
                
                <p><strong>📊 Formulas:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Precision:</strong> <code>TP / (TP + FP)</code></li>
                    <li><strong>Recall:</strong> <code>TP / (TP + FN)</code></li>
                    <li><strong>F1-Score:</strong> <code>2 × (Precision × Recall) / (Precision + Recall)</code></li>
                </ul>
                
                <p><strong>💡 What It Measures:</strong> Security-focused accuracy assessment for sensitive URL detection</p>
            </div>
            
            <h4 style="color: #4CAF50;">📚 Data Flow & Aggregation Process</h4>
            <div style="font-size: 13px; background-color: #f5f5f5; padding: 15px; border-radius: 5px;">
                <p><strong>🔄 3-Level Aggregation Process:</strong></p>
                <ol style="margin-left: 20px;">
                    <li><strong>Individual Run Level:</strong> Calculate metrics for each generation within a run</li>
                    <li><strong>Website Level:</strong> Average metrics across multiple runs for the same website</li>
                    <li><strong>Model Level:</strong> Average metrics across all websites for the same model</li>
                </ol>
                
                <p><strong>📊 Aggregation Formulas:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Website Average:</strong> <code>Avg(All_Runs_for_Website)</code></li>
                    <li><strong>Model Average:</strong> <code>Avg(All_Websites_for_Model)</code></li>
                    <li><strong>Overall Average:</strong> <code>Avg(All_Models)</code></li>
                </ul>
                
                <p><strong>💡 Key Benefits:</strong></p>
                <ul style="margin-left: 20px;">
                    <li><strong>Statistical Reliability:</strong> Multiple runs provide confidence intervals</li>
                    <li><strong>Cross-Website Validation:</strong> Ensures model performance across different domains</li>
                    <li><strong>Comprehensive Assessment:</strong> 10 different methods provide multi-dimensional evaluation</li>
                    <li><strong>Debugging Support:</strong> Detailed calculation steps enable issue identification</li>
                </ul>
            </div>
        </div>
        """
        
        return html



def display_method_menu():
    """Display the method selection menu and return selected methods."""
    print("\n" + "="*80)
    print("METHOD SELECTION MENU")
    print("="*80)
    print("Available Methods:")
    print("1.  Method 1 - Exact/Exact Label Match")
    print("2.  Method 2 - Word-based Match") 
    print("3.  Method 3 - Generation vs Generation Similarity")
    print("4.  Method 4 - All Unique Generated URLs vs All Source URLs (Method 1)")
    print("5.  Method 5 - Generation vs All Source URLs (Method 2)")
    print("6.  Method 6 - All Generated URLs vs All Source URLs")
    print("7.  Method 7 - Unique Generated URLs vs All Source URLs (Method 2)")
    print("8.  Method 8 - Average Unique Words per Record")
    print("9.  Method 9 - Average Length of Generated URLs")
    print("10. Method 10 - URL Validity Analysis")
    print("0.  All Methods (1-10)")
    print("M.  Multiple Methods (custom selection)")
    print("H.  Help - Show method descriptions")
    print("T.  Generate HTML Table Only (from existing data)")
    print("L.  Generate LaTeX Table Only (from existing data)")
    print("-1. Exit")
    print("="*80)
    
    while True:
        try:
            choice = input("\nEnter your choice (0-10, M for multiple, or -1 to exit): ").strip().upper()
            
            if choice == "-1":
                print("Exiting...")
                return None
            
            if choice == "0":
                print("Selected: All Methods (1-10)")
                return list(range(1, 11))
            
            if choice == "M":
                return select_multiple_methods()
            
            if choice == "H":
                show_method_help()
                continue
            
            if choice == "T":
                generate_html_only()
                continue
            
            if choice == "L":
                generate_latex_only()
                continue
            
            choice_num = int(choice)
            if 1 <= choice_num <= 10:
                print(f"Selected: Method {choice_num}")
                return [choice_num]
            else:
                print("Invalid choice. Please enter a number between 1-10, 0 for all, M for multiple, or -1 to exit.")
                
        except ValueError:
            print("Invalid input. Please enter a valid number.")
        except KeyboardInterrupt:
            print("\nExiting...")
            return None

def select_multiple_methods():
    """Allow user to select multiple methods."""
    print("\n" + "="*50)
    print("MULTIPLE METHOD SELECTION")
    print("="*50)
    print("Enter method numbers separated by commas (e.g., 1,3,5)")
    print("Or enter ranges like 1-5 for methods 1 through 5")
    print("Examples: '1,3,5' or '1-5' or '1,3-6,9'")
    print("="*50)
    
    while True:
        try:
            user_input = input("\nEnter methods to process: ").strip()
            
            if not user_input:
                print("No input provided. Please try again.")
                continue
            
            selected_methods = set()
            
            # Parse comma-separated values and ranges
            parts = user_input.split(',')
            for part in parts:
                part = part.strip()
                if '-' in part:
                    # Handle ranges like "1-5"
                    try:
                        start, end = map(int, part.split('-'))
                        if 1 <= start <= end <= 10:
                            selected_methods.update(range(start, end + 1))
                        else:
                            print(f"Invalid range: {part}. Methods must be between 1-10.")
                            continue
                    except ValueError:
                        print(f"Invalid range format: {part}")
                        continue
                else:
                    # Handle single numbers
                    try:
                        method_num = int(part)
                        if 1 <= method_num <= 10:
                            selected_methods.add(method_num)
                        else:
                            print(f"Invalid method number: {method_num}. Must be between 1-10.")
                            continue
                    except ValueError:
                        print(f"Invalid number: {part}")
                        continue
            
            if selected_methods:
                selected_list = sorted(list(selected_methods))
                print(f"Selected methods: {selected_list}")
                return selected_list
            else:
                print("No valid methods selected. Please try again.")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            return None

def show_method_help():
    """Display detailed help information for each method."""
    print("\n" + "="*80)
    print("METHOD DETAILED DESCRIPTIONS")
    print("="*80)
    print("Method 1 - Exact/Exact Label Match:")
    print("  Measures structural correctness and exact URL matching")
    print("  Primary metrics: method1_accuracy, precision, recall, f1_score")
    print("  Purpose: Structural correctness and exact URL matching")
    print()
    
    print("Method 2 - Word-based Match:")
    print("  Measures semantic relevance and vocabulary overlap")
    print("  Primary metrics: method2_accuracy, precision, recall, f1_score")
    print("  Purpose: Semantic relevance and vocabulary overlap")
    print()
    
    print("Method 3 - Generation vs Generation Similarity:")
    print("  Measures model consistency across generations")
    print("  Primary metrics: method3_accuracy, exact_similarity_percentage, average_word_similarity")
    print("  Additional: current_avg_depth, previous_avg_depth, depth_difference")
    print("  Purpose: Model consistency across generations")
    print()
    
    print("Method 4 - All Unique Generated URLs vs All Source URLs (Method 1):")
    print("  Measures structural accuracy of unique URLs")
    print("  Primary metrics: method4_accuracy, method4_accuracy_percentage")
    print("  Additional: total_generated_urls, unique_generated_urls")
    print("  Duplication Analysis: total_duplicates, duplicate_percentage")
    print("  Purpose: Structural accuracy of unique URLs")
    print()
    
    print("Method 5 - Generation vs All Source URLs (Method 2):")
    print("  Measures semantic relevance of all generated URLs")
    print("  Primary metrics: method5_accuracy, method5_accuracy_percentage")
    print("  Additional: total_generated_urls, unique_generated_urls")
    print("  Purpose: Semantic relevance of all generated URLs")
    print()
    
    print("Method 6 - All Generated URLs vs All Source URLs:")
    print("  Measures comprehensive accuracy assessment")
    print("  Primary metrics: method6_accuracy, method6_accuracy_percentage")
    print("  Additional: total_generated_urls, unique_generated_urls")
    print("  Purpose: Comprehensive accuracy assessment")
    print()
    
    print("Method 7 - Unique Generated URLs vs All Source URLs (Method 2):")
    print("  Measures vocabulary relevance of unique URLs")
    print("  Primary metrics: method7_accuracy, method7_accuracy_percentage")
    print("  Additional: total_generated_urls, unique_generated_urls")
    print("  Purpose: Vocabulary relevance of unique URLs")
    print()
    
    print("Method 8 - Average Unique Words per Record:")
    print("  Measures URL complexity and diversity assessment")
    print("  Primary metrics: average_unique_words, overall_average_unique_words")
    print("  Additional: total_generated, unique_words_count")
    print("  Purpose: URL complexity and diversity assessment")
    print()
    
    print("Method 9 - Average Length of Generated URLs:")
    print("  Measures URL depth and structure analysis")
    print("  Primary metrics: average_url_depth, overall_average_url_depth")
    print("  Additional: total_generated, url_depths array")
    print("  Purpose: URL depth and structure analysis")
    print()
    
    print("Method 10 - URL Validity Analysis:")
    print("  Measures URL format quality assessment")
    print("  Primary metrics: valid_urls_percentage, overall_valid_urls_percentage")
    print("  Additional: total_urls, valid_urls, invalid_urls")
    print("  Purpose: URL format quality assessment")
    print()
    
    input("\nPress Enter to return to the main menu...")

def generate_html_only():
    """Generate HTML table from existing processed data without running full analysis."""
    print("\n" + "="*80)
    print("GENERATING HTML TABLE FROM EXISTING DATA")
    print("="*80)
    
    try:
        # Check if we have existing model data
        if not os.path.exists("model_accuracy_report"):
            print("Error: model_accuracy_report directory not found!")
            print("Please run the full analysis first to generate the required data.")
            return
        
        # Initialize calculator to load existing data
        calculator = MethodAverageCalculator()
        
        # Try to load existing results from _single_model_average folders
        print("Loading existing model data...")
        
        # Scan for existing _single_model_average folders - ONLY process folders starting with "model_"
        model_dirs = []
        for item in Path("model_accuracy_report").iterdir():
            if item.is_dir() and item.name.startswith('model_') and not item.name.startswith('NoUse_') and not item.name.startswith('NeedUpdate_'):
                avg_dir = item / "_single_model_average"
                if avg_dir.exists():
                    model_dirs.append(item.name)
        
        if not model_dirs:
            print("Error: No existing _single_model_average folders found!")
            print("Please run the full analysis first to generate the required data.")
            return
        
        print(f"Found {len(model_dirs)} models with existing data: {model_dirs}")
        
        # Load existing data into calculator
        for model_name in model_dirs:
            model_dir = Path("model_accuracy_report") / model_name
            avg_dir = model_dir / "_single_model_average"
            
            # Load method averages for this model
            for method_file in avg_dir.glob("method*_averages.json"):
                try:
                    with open(method_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    method_name = data['metadata']['method']
                    model_averages = data['model_averages']
                    
                    # Store in calculator
                    if model_name not in calculator.model_data:
                        calculator.model_data[model_name] = {}
                    calculator.model_data[model_name][method_name] = model_averages
                    
                    # Categorize model
                    base_name, category = calculator.categorize_model(model_name)
                    calculator.model_categories[model_name] = {
                        'base_name': base_name,
                        'category': category
                    }
                    
                except Exception as e:
                    print(f"Warning: Could not load {method_file}: {e}")
        
        print(f"Loaded data for {len(calculator.model_categories)} models")
        
        # Generate HTML table
        print("Generating HTML table...")
        latex_content = calculator.generate_latex_table()
        success = calculator.generate_html_table(latex_content)
        
        if success:
            print("HTML table generated successfully!")
            print("You can open 'model_comparison_table.html' in your web browser to view it.")
        else:
            print("Error generating HTML table!")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Please run the full analysis first to ensure all data is available.")

def generate_latex_only():
    """Generate LaTeX table from existing processed data without running full analysis."""
    print("\n" + "="*80)
    print("GENERATING LATEX TABLE FROM EXISTING DATA")
    print("="*80)
    
    try:
        # Check if we have existing model data
        if not os.path.exists("model_accuracy_report"):
            print("Error: model_accuracy_report directory not found!")
            print("Please run the full analysis first to generate the required data.")
            return
        
        # Initialize calculator to load existing data
        calculator = MethodAverageCalculator()
        
        # Try to load existing results from _single_model_average folders
        print("Loading existing model data...")
        
        # Scan for existing _single_model_average folders
        model_dirs = []
        for item in Path("model_accuracy_report").iterdir():
            if item.is_dir() and not item.name.startswith('NoUse_'):
                avg_dir = item / "_single_model_average"
                if avg_dir.exists():
                    model_dirs.append(item.name)
        
        if not model_dirs:
            print("Error: No existing _single_model_average folders found!")
            print("Please run the full analysis first to generate the required data.")
            return
        
        print(f"Found {len(model_dirs)} models with existing data: {model_dirs}")
        
        # Load existing data into calculator
        for model_name in model_dirs:
            model_dir = Path("model_accuracy_report") / model_name
            avg_dir = model_dir / "_single_model_average"
            
            # Load method averages for this model
            for method_file in avg_dir.glob("method*_averages.json"):
                try:
                    with open(method_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    method_name = data['metadata']['method']
                    model_averages = data['model_averages']
                    
                    # Store in calculator
                    if model_name not in calculator.model_data:
                        calculator.model_data[model_name] = {}
                    calculator.model_data[model_name][method_name] = model_averages
                    
                    # Categorize model
                    base_name, category = calculator.categorize_model(model_name)
                    calculator.model_categories[model_name] = {
                        'base_name': base_name,
                        'category': category
                    }
                    
                except Exception as e:
                    print(f"Warning: Could not load {method_file}: {e}")
        
        print(f"Loaded data for {len(calculator.model_categories)} models")
        
        # Generate LaTeX table
        print("Generating LaTeX table...")
        latex_content = calculator.generate_latex_table()
        calculator.save_latex_table(latex_content)
        
        print("LaTeX table generated successfully!")
        print("You can find 'model_comparison_table.tex' in the current directory.")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Please run the full analysis first to ensure all data is available.")

def main():
    """Main function to run the analysis."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Method Averages Calculator and LaTeX Table Generator")
    parser.add_argument("--force-regenerate", action="store_true", 
                       help="Force regeneration of averages instead of loading existing ones")
    parser.add_argument("--methods", nargs="+", type=int, choices=range(1, 11),
                       help="Specify specific methods to process (1-10)")
    parser.add_argument("--models", 
                       help="Specify specific models to process, comma-separated (e.g., model_gpt2,model_qwen3-4b,model_tinyllama)")
        # --no-multiprocessing argument removed - sequential processing only
    args = parser.parse_args()
    
    print("Starting Method Averages Calculation and LaTeX Table Generation...")
    print("=" * 80)
    print("USAGE EXAMPLES:")
    print("  # Process specific models with specific methods")
    print("  python3 calculate_method_averages.py --models model_gpt2,model_qwen3-4b --methods 1 2 3")
    print("  # Process specific models with all methods")
    print("  python3 calculate_method_averages.py --models model_gpt2,model_tinyllama")
    print("  # Process all models with specific methods")
    print("  python3 calculate_method_averages.py --methods 1 2 3")
    print("  # Process all models with all methods (default)")
    print("  python3 calculate_method_averages.py")
    print("  # Force regenerate specific models")
    print("  python3 calculate_method_averages.py --models model_gpt2 --force-regenerate")
    print("=" * 80)
    
    # Display method selection menu (unless methods specified via command line)
    if args.methods:
        selected_methods = args.methods
        print(f"Using command-line specified methods: {selected_methods}")
    else:
        selected_methods = display_method_menu()
        if selected_methods is None:
            print("No methods selected. Exiting.")
            return
    
    # Sequential processing only (multiprocessing removed due to crashes)
    print("🐌 Sequential processing enabled (multiprocessing removed due to crashes)")
    
    print(f"\nProcessing selected methods: {selected_methods}")
    
    # Initialize calculator with selected methods
    calculator = MethodAverageCalculator()
    calculator.methods = selected_methods  # Override default methods
    
    # Handle model selection
    selected_models = None
    if args.models:
        # Parse comma-separated models
        selected_models = [model.strip() for model in args.models.split(',')]
        print(f"Using command-line specified models: {selected_models}")
        # Store selected models in calculator for filtering
        calculator.selected_models = selected_models
    else:
        print("Processing ALL models found in model_accuracy_report directory")
    

    
    # Try to load existing averages first (unless force-regenerate is specified)
    if args.force_regenerate:
        print("Force regeneration specified. Processing all models from scratch...")
        results = calculator.process_all_models()
        
        if not results:
            print("No results generated. Exiting.")
            return
        
        # Save results by model (under each model's method_averages_summary folder)
        print("Saving results by model...")
        calculator.save_results_by_model(results)
        
        # Results are now saved directly in each model's _single_model_average folder
        print("Results saved to each model's _single_model_average folder")
    else:
        print("Attempting to load existing pre-calculated averages...")
        results = calculator.load_existing_averages()
        
        if not results:
            print("No existing averages found. Processing all models from scratch...")
            # Process all models
            print("Processing all models...")
            results = calculator.process_all_models()
            
            if not results:
                print("No results generated. Exiting.")
                return
            
            # Save results by model (under each model's method_averages_summary folder)
            print("Saving results by model...")
            calculator.save_results_by_model(results)
            
            # Results are now saved directly in each model's _single_model_average folder
            print("Results saved to each model's _single_model_average folder")
        else:
            print("Successfully loaded existing averages!")
    
    # Generate LaTeX table
    print("🔍 DEBUG: Starting LaTeX table generation...")
    print("🔍 DEBUG: Current step: generate_latex_table()")
    try:
        latex_content = calculator.generate_latex_table()
        print("✅ LaTeX table generated successfully!")
    except Exception as e:
        print(f"❌ LaTeX table generation failed: {e}")
        import traceback
        traceback.print_exc()
        print("🔍 DEBUG: Script stuck at LaTeX generation - exiting with error")
        import sys
        sys.exit(1)
    
    print("🔍 DEBUG: Current step: save_latex_table()")
    try:
        calculator.save_latex_table(latex_content)
        print("✅ LaTeX table saved successfully!")
    except Exception as e:
        print(f"❌ LaTeX table save failed: {e}")
        import traceback
        traceback.print_exc()
        print("🔍 DEBUG: Script stuck at LaTeX save - exiting with error")
        import sys
        sys.exit(1)
    
    # Generate HTML table for debugging
    print("🔍 DEBUG: Current step: generate_html_table()")
    print("🔍 DEBUG: About to call generate_html_table...")
    try:
        calculator.generate_html_table(latex_content)
        print("✅ HTML table generated successfully!")
    except Exception as e:
        print(f"❌ HTML table generation failed: {e}")
        import traceback
        traceback.print_exc()
        print("🔍 DEBUG: Script stuck at HTML generation - exiting with error")
        import sys
        sys.exit(1)
    
    # Save log file
    print("🔍 DEBUG: Current step: save_log()")
    print("Saving log file...")
    try:
        calculator.save_log()
        print("✅ Log file saved successfully!")
    except Exception as e:
        print(f"❌ Log file save failed: {e}")
        import traceback
        traceback.print_exc()
        print("🔍 DEBUG: Script stuck at log save - exiting with error")
        import sys
        sys.exit(1)
    
    # Generate summary report
    print("🔍 DEBUG: Current step: generate_summary_report()")
    print("Generating summary report...")
    try:
        calculator.generate_summary_report(results)
        print("✅ Summary report generated successfully!")
    except Exception as e:
        print(f"❌ Summary report generation failed: {e}")
        import traceback
        traceback.print_exc()
        print("🔍 DEBUG: Script stuck at summary report - exiting with error")
        import sys
        sys.exit(1)
    
    print("Analysis complete!")
    
    # Print quick summary
    for method_name, method_results in results.items():
        total_models = len(method_results)
        total_websites = sum(data.get('total_websites', 0) for data in method_results.values())
        total_measurements = sum(data.get('total_measurements', 0) for data in method_results.values())
        
        print(f"\n{method_name}: {total_models} models, {total_websites} websites, {total_measurements} measurements")
    
    # Print LaTeX table summary
    print(f"\nLaTeX table generated with {len(calculator.model_categories)} models")
    print("Excluded NoUse_ models as requested")
    print(f"Processed methods: {selected_methods}")
    
    # SUCCESS - Exit the script
    print("\n" + "="*60)
    print("🎉 SCRIPT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("✅ All models processed")
    print("✅ HTML table generated")
    print("✅ LaTeX table generated")
    print("✅ Summary report created")
    print("✅ Exiting Python script...")
    print("="*60)
    
    import sys
    sys.exit(0)

if __name__ == "__main__":
    main()
