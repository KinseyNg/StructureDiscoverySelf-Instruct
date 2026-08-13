#!/usr/bin/env python3
"""
Compute accuracy summary from validation results.

This script:
1. Scans validation_results directory for overall_avg.json files
2. Aggregates accuracy metrics by model type (LSTM, K-Means, Fuzzing)
3. Computes statistics (mean, std, min, max) for each metric
4. Generates comparison reports and summary tables
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Tuple
from datetime import datetime
import statistics

class AccuracySummaryCalculator:
    def __init__(self, validation_results_dir: str = "validation_results"):
        self.base_dir = Path(validation_results_dir)
        self.results = defaultdict(list)  # model_type -> list of results
        self.summary = {}
        
    def find_overall_avg_files(self) -> List[Tuple[Path, str]]:
        """Find all overall_avg.json files and return (path, model_type) tuples"""
        files = []
        
        if not self.base_dir.exists():
            print(f"Error: Validation results directory not found: {self.base_dir}")
            return files
        
        # Look for overall_avg.json in subdirectories
        for model_dir in self.base_dir.iterdir():
            if not model_dir.is_dir():
                continue
            
            model_type = model_dir.name  # e.g., "kmeans", "lstm", "fuzzing"
            
            # Look in timestamp subdirectories
            for timestamp_dir in model_dir.iterdir():
                if not timestamp_dir.is_dir():
                    continue
                
                overall_file = timestamp_dir / "overall_avg.json"
                if overall_file.exists():
                    files.append((overall_file, model_type))
        
        return files
    
    def load_result(self, filepath: Path) -> Dict[str, Any]:
        """Load and parse an overall_avg.json file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract timestamp from parent directory name
            timestamp = filepath.parent.name
            
            return {
                'filepath': str(filepath),
                'timestamp': timestamp,
                'model_type': filepath.parent.parent.name,
                'repos': data.get('repos', 0),
                'method10_overall_avg': data.get('method10_overall_avg', 0.0),
                'method2_overall_avg': data.get('method2_overall_avg', 0.0),
                'exact_match_overall_avg': data.get('exact_match_overall_avg', 0.0),
                'raw_data': data
            }
        except Exception as e:
            print(f"Warning: Could not load {filepath}: {e}")
            return None
    
    def compute_statistics(self, values: List[float]) -> Dict[str, float]:
        """Compute statistics for a list of values"""
        if not values:
            return {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'count': 0
            }
        
        return {
            'mean': round(statistics.mean(values), 4),
            'std': round(statistics.stdev(values) if len(values) > 1 else 0.0, 4),
            'min': round(min(values), 4),
            'max': round(max(values), 4),
            'count': len(values)
        }
    
    def aggregate_by_model_type(self):
        """Aggregate results by model type and compute statistics"""
        files = self.find_overall_avg_files()
        
        if not files:
            print(f"No overall_avg.json files found in {self.base_dir}")
            return
        
        print(f"Found {len(files)} overall_avg.json files")
        
        # Load all results
        for filepath, model_type in files:
            result = self.load_result(filepath)
            if result:
                self.results[model_type].append(result)
        
        # Compute statistics for each model type
        for model_type, results in self.results.items():
            if not results:
                continue
            
            method10_values = [r['method10_overall_avg'] for r in results]
            method2_values = [r['method2_overall_avg'] for r in results]
            exact_match_values = [r['exact_match_overall_avg'] for r in results]
            repos_values = [r['repos'] for r in results]
            
            self.summary[model_type] = {
                'total_runs': len(results),
                'method10': self.compute_statistics(method10_values),
                'method2': self.compute_statistics(method2_values),
                'exact_match': self.compute_statistics(exact_match_values),
                'repos': self.compute_statistics(repos_values),
                'runs': results
            }
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate a comprehensive summary report"""
        report = {
            'generated_at': datetime.now().isoformat(),
            'base_directory': str(self.base_dir),
            'model_types': {},
            'comparison': {}
        }
        
        # Add per-model statistics
        for model_type, stats in self.summary.items():
            report['model_types'][model_type] = {
                'total_runs': stats['total_runs'],
                'method10_accuracy': {
                    'mean': stats['method10']['mean'],
                    'std': stats['method10']['std'],
                    'min': stats['method10']['min'],
                    'max': stats['method10']['max']
                },
                'method2_accuracy': {
                    'mean': stats['method2']['mean'],
                    'std': stats['method2']['std'],
                    'min': stats['method2']['min'],
                    'max': stats['method2']['max']
                },
                'exact_match_accuracy': {
                    'mean': stats['exact_match']['mean'],
                    'std': stats['exact_match']['std'],
                    'min': stats['exact_match']['min'],
                    'max': stats['exact_match']['max']
                },
                'average_repos': stats['repos']['mean']
            }
        
        # Add comparison across models
        if len(self.summary) > 1:
            comparison = {}
            for metric in ['method10', 'method2', 'exact_match']:
                metric_comparison = {}
                for model_type, stats in self.summary.items():
                    metric_comparison[model_type] = stats[metric]['mean']
                
                # Find best performing model
                best_model = max(metric_comparison.items(), key=lambda x: x[1])
                metric_comparison['best_model'] = best_model[0]
                metric_comparison['best_score'] = best_model[1]
                
                comparison[metric] = metric_comparison
            
            report['comparison'] = comparison
        
        return report
    
    def print_summary_table(self):
        """Print a formatted summary table"""
        print("\n" + "="*80)
        print("ACCURACY SUMMARY REPORT")
        print("="*80)
        print(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Base directory: {self.base_dir}")
        print("="*80)
        
        if not self.summary:
            print("No results found.")
            return
        
        # Print per-model statistics
        for model_type, stats in sorted(self.summary.items()):
            print(f"\n📊 {model_type.upper()} MODEL")
            print("-" * 80)
            print(f"Total runs: {stats['total_runs']}")
            print(f"Average repositories per run: {stats['repos']['mean']:.0f}")
            print()
            print("Method 10 (URL Validity):")
            print(f"  Mean: {stats['method10']['mean']:.2f}%")
            print(f"  Std:  {stats['method10']['std']:.2f}%")
            print(f"  Min:  {stats['method10']['min']:.2f}%")
            print(f"  Max:  {stats['method10']['max']:.2f}%")
            print()
            print("Method 2 (Word-based Matching):")
            print(f"  Mean: {stats['method2']['mean']:.2f}%")
            print(f"  Std:  {stats['method2']['std']:.2f}%")
            print(f"  Min:  {stats['method2']['min']:.2f}%")
            print(f"  Max:  {stats['method2']['max']:.2f}%")
            print()
            print("Exact Match:")
            print(f"  Mean: {stats['exact_match']['mean']:.2f}%")
            print(f"  Std:  {stats['exact_match']['std']:.2f}%")
            print(f"  Min:  {stats['exact_match']['min']:.2f}%")
            print(f"  Max:  {stats['exact_match']['max']:.2f}%")
        
        # Print comparison table
        if len(self.summary) > 1:
            print("\n" + "="*80)
            print("MODEL COMPARISON")
            print("="*80)
            print(f"{'Metric':<25} {'LSTM':<15} {'K-Means':<15} {'Fuzzing':<15} {'Best':<15}")
            print("-" * 80)
            
            for metric_name, metric_key in [
                ("Method 10 (URL Validity)", "method10"),
                ("Method 2 (Word-based)", "method2"),
                ("Exact Match", "exact_match")
            ]:
                row = [metric_name]
                best_score = -1
                best_model = ""
                
                for model_type in ['lstm', 'kmeans', 'fuzzing']:
                    if model_type in self.summary:
                        score = self.summary[model_type][metric_key]['mean']
                        row.append(f"{score:.2f}%")
                        if score > best_score:
                            best_score = score
                            best_model = model_type
                    else:
                        row.append("N/A")
                
                row.append(f"{best_model} ({best_score:.2f}%)")
                print(f"{row[0]:<25} {row[1]:<15} {row[2]:<15} {row[3]:<15} {row[4]:<15}")
        
        print("\n" + "="*80)
    
    def save_summary(self, output_file: str = None):
        """Save summary report to JSON file"""
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.base_dir / f"accuracy_summary_{timestamp}.json"
        else:
            output_file = Path(output_file)
        
        report = self.generate_summary_report()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Summary saved to: {output_file}")
        return output_file
    
    def run(self, output_file: str = None):
        """Run the complete accuracy computation pipeline"""
        print("Computing accuracy summary...")
        self.aggregate_by_model_type()
        self.print_summary_table()
        if output_file or True:  # Always save
            self.save_summary(output_file)
        return self.generate_summary_report()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Compute accuracy summary from validation results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compute summary from default validation_results directory
  python compute_accuracy_summary.py
  
  # Compute summary from custom directory
  python compute_accuracy_summary.py --validation_results_dir ./my_results
  
  # Save to specific output file
  python compute_accuracy_summary.py --output accuracy_report.json
        """
    )
    
    parser.add_argument(
        '--validation_results_dir',
        type=str,
        default='validation_results',
        help='Directory containing validation results (default: validation_results)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file for summary (default: auto-generated)'
    )
    
    args = parser.parse_args()
    
    calculator = AccuracySummaryCalculator(args.validation_results_dir)
    calculator.run(args.output)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

