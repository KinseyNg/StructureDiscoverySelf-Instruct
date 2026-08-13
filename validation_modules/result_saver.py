#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Result Saver Module

This module handles:
1. Saving validation results to files
2. Progress tracking and real-time updates
3. Statistics calculation and reporting
4. File organization and management
"""

import json
import os
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

from data_structures import ValidationResult, CoverageResult

class ResultSaver:
    """Handles saving and managing validation results"""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        self.logger = logging.getLogger(__name__)
        
        # Create necessary directories
        self.progress_dir = self.results_dir / "progress"
        self.progress_dir.mkdir(exist_ok=True)
        
        # Initialize progress tracking
        self.progress_summary = {
            'start_time': datetime.now().isoformat(),
            'total_runs': 0,
            'completed_runs': 0,
            'runs': [],
            'model_stats': {},
            'gpu_stats': {},
            'website_stats': {}
        }
    
    def save_distributed_results(self, results: List[ValidationResult]):
        """Save distributed validation results"""
        if not results:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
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
            
            self.logger.info(f"Distributed Performance Summary:")
            self.logger.info(f"  GPUs used: {total_gpus_used}")
            self.logger.info(f"  Average generation speed: {avg_urls_per_second:.1f} URLs/second")
            self.logger.info(f"  Total generation time: {total_time:.2f} seconds")
            self.logger.info(f"  Total URLs generated: {len(results) * len(results[0].generated_urls)}")
        
        # Log file locations prominently
        print("=" * 80)
        print("📁 RESULTS FILES SAVED")
        print("=" * 80)
        print(f"📄 Detailed Results: {detailed_file_abs}")
        print(f"📊 Summary Results: {summary_file_abs}")
        print(f"📂 Results Directory: {os.path.abspath(self.results_dir)}")
        print("=" * 80)
        
        self.logger.info(f"💾 Results saved:")
        self.logger.info(f"  📄 Detailed: {detailed_file_abs}")
        self.logger.info(f"  📊 Summary: {summary_file_abs}")
        self.logger.info(f"  📂 Directory: {os.path.abspath(self.results_dir)}")
    
    def save_run_progress(self, result: ValidationResult, run_number: int, total_runs: int):
        """Save individual run progress immediately for real-time monitoring"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create website-model subfolder for organized storage
        website_model_folder = self.results_dir / f"{result.website.replace('/', '_')}_{result.model_name}"
        website_model_folder.mkdir(exist_ok=True)
        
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
        progress_file = self.progress_dir / f"run_{run_number:06d}_{result.model_name}_{timestamp}.json"
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(simple_run_data, f, indent=2, ensure_ascii=False)
        
        # Update progress summary
        self._update_progress_summary(result, run_number, timestamp)
        
        # Log progress
        self.logger.info(f"✅ Run {run_number}/{total_runs} ({run_number/total_runs*100:.1f}%) completed:")
        self.logger.info(f"   🤖 Model: {result.model_name}")
        self.logger.info(f"   🌐 Website: {result.website}")
        self.logger.info(f"   🎯 Route: {result.route_method} {result.route_path}")
        self.logger.info(f"   🖥️  GPU: {result.gpu_id}")
        self.logger.info(f"   📊 Performance: {result.urls_per_second:.1f} URLs/s")
        self.logger.info(f"   💾 Complete JSON saved: {os.path.abspath(run_file)}")
        self.logger.info(f"   📄 Progress summary: {os.path.abspath(progress_file)}")
        
        # Print progress to console
        print(f"🎯 Progress: {run_number}/{total_runs} ({run_number/total_runs*100:.1f}%) - {result.model_name} on {result.website} - {result.urls_per_second:.1f} URLs/s")
        print(f"   💾 JSON saved: {os.path.basename(run_file)}")
    
    def _update_progress_summary(self, result: ValidationResult, run_number: int, timestamp: str):
        """Update the progress summary with new run data"""
        self.progress_summary['completed_runs'] = run_number
        self.progress_summary['last_update'] = timestamp
        self.progress_summary['runs'].append({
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
        if result.model_name not in self.progress_summary['model_stats']:
            self.progress_summary['model_stats'][result.model_name] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'websites': set(),
                'routes': set()
            }
        
        model_stats = self.progress_summary['model_stats'][result.model_name]
        model_stats['runs'] += 1
        model_stats['total_urls'] += len(result.generated_urls)
        model_stats['total_time'] += result.generation_time
        model_stats['avg_urls_per_second'] = model_stats['total_urls'] / model_stats['total_time']
        model_stats['websites'].add(result.website)
        model_stats['routes'].add(f"{result.route_method} {result.route_path}")
        
        # Update GPU statistics
        gpu_key = f"gpu_{result.gpu_id}"
        if gpu_key not in self.progress_summary['gpu_stats']:
            self.progress_summary['gpu_stats'][gpu_key] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'models': set(),
                'websites': set()
            }
        
        gpu_stats = self.progress_summary['gpu_stats'][gpu_key]
        gpu_stats['runs'] += 1
        gpu_stats['total_urls'] += len(result.generated_urls)
        gpu_stats['total_time'] += result.generation_time
        gpu_stats['avg_urls_per_second'] = gpu_stats['total_urls'] / gpu_stats['total_time']
        gpu_stats['models'].add(result.model_name)
        gpu_stats['websites'].add(result.website)
        
        # Update website statistics
        if result.website not in self.progress_summary['website_stats']:
            self.progress_summary['website_stats'][result.website] = {
                'runs': 0,
                'total_urls': 0,
                'total_time': 0,
                'avg_urls_per_second': 0,
                'models': set(),
                'routes': set(),
                'total_generations': 0
            }
        
        website_stats = self.progress_summary['website_stats'][result.website]
        website_stats['runs'] += 1
        website_stats['total_urls'] += len(result.generated_urls)
        website_stats['total_time'] += result.generation_time
        website_stats['avg_urls_per_second'] = website_stats['total_urls'] / website_stats['total_time']
        website_stats['models'].add(result.model_name)
        website_stats['routes'].add(f"{result.route_method} {result.route_path}")
        website_stats['total_generations'] += len(result.generated_urls)
        
        # Save updated summary
        progress_summary_file = self.progress_dir / "progress_summary.json"
        with open(progress_summary_file, 'w', encoding='utf-8') as f:
            json.dump(self.progress_summary, f, indent=2, ensure_ascii=False)
    
    def save_coverage_results(self, coverage_results: List[Dict], execution_folder: Path):
        """Save coverage validation results"""
        if not coverage_results:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save overall results
        overall_file = execution_folder / f"all_coverage_results_{timestamp}.json"
        with open(overall_file, 'w', encoding='utf-8') as f:
            json.dump(coverage_results, f, indent=2, ensure_ascii=False)
        
        # Create coverage summary
        summary_data = []
        for result in coverage_results:
            summary_data.append({
                'website': result['website'],
                'model_name': result['model_name'],
                'run_number': result['run_number'],
                'coverage': result['coverage'],
                'loops': result['loops'],
                'total_generated': result['total_generated'],
                'reached_full_coverage': result['reached_full_coverage'],
                'exact_match_ratio': result['exact_match_ratio'],
                'partial_match_ratio': result['partial_match_ratio'],
                'false_url_ratio': result['false_url_ratio']
            })
        
        df = pd.DataFrame(summary_data)
        summary_file = execution_folder / f"coverage_summary_{timestamp}.csv"
        df.to_csv(summary_file, index=False)
        
        self.logger.info(f"💾 Coverage results saved:")
        self.logger.info(f"  📄 Detailed: {os.path.abspath(overall_file)}")
        self.logger.info(f"  📊 Summary: {os.path.abspath(summary_file)}")
    
    def log_comprehensive_statistics(self, results: List[ValidationResult]):
        """Log comprehensive statistics after validation completion"""
        if not results:
            self.logger.warning("No results to analyze")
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
        
        print("=" * 80)
        
        # Save statistics to file
        stats_data = {
            'timestamp': datetime.now().isoformat(),
            'overall': {
                'total_results': total_results,
                'total_urls_generated': total_urls_generated,
                'total_generation_time': total_generation_time,
                'avg_urls_per_second': avg_urls_per_second,
                'unique_models': len(model_stats)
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
            }
        }
        
        # Save statistics to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stats_file = self.results_dir / f"validation_statistics_{timestamp}.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"📈 Statistics saved to: {os.path.abspath(stats_file)}") 