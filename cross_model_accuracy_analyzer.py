#!/usr/bin/env python3
"""
Cross-Model Accuracy Analyzer
Based on the evaluation methodology from the paper:
"Group-based measurement of accuracy ensures that the model's performance 
can simulate real attackers, who typically target a single website in a 
single attack and deep dive into the website for path discovery."

This program calculates:
1. Group-based accuracy (by website) for each model
2. Average accuracy across methods for each model
3. Overall metrics across all groups
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import statistics
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class CrossModelAccuracyAnalyzer:
    def __init__(self, results_directory: str, generate_tables: bool = True):
        """
        Initialize the analyzer with the results directory.
        
        Args:
            results_directory (str): Path to the directory containing accuracy results
            generate_tables (bool): Whether to generate visualization tables
        """
        self.results_directory = Path(results_directory)
        self.generate_tables = generate_tables
        self.results_data = {}
        self.group_metrics = defaultdict(lambda: defaultdict(dict))
        self.model_summaries = {}
        self.overall_metrics = {}
        
    def load_results(self) -> None:
        """
        Load all accuracy results from the results directory.
        Expected structure: results_dir/model/website/run_X_accuracy.json
        """
        print(f"Loading results from: {self.results_directory}")
        
        if not self.results_directory.exists():
            raise FileNotFoundError(f"Results directory not found: {self.results_directory}")
        
        # Find all accuracy JSON files
        accuracy_files = list(self.results_directory.rglob("*_accuracy.json"))
        print(f"Found {len(accuracy_files)} accuracy result files")
        
        for file_path in accuracy_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    result_data = json.load(f)
                
                # Extract model, website, and run information
                model = result_data.get('model', 'unknown')
                website = result_data.get('website', 'unknown')
                run_number = result_data.get('run_number', '1')
                
                # Store the result
                if model not in self.results_data:
                    self.results_data[model] = {}
                if website not in self.results_data[model]:
                    self.results_data[model][website] = {}
                
                self.results_data[model][website][run_number] = result_data
                
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
        
        print(f"Loaded results for {len(self.results_data)} models")
        for model, websites in self.results_data.items():
            print(f"  {model}: {len(websites)} websites")
    
    def calculate_group_metrics(self) -> None:
        """
        Calculate group-based metrics for each website (group) as per the paper.
        Each group's metrics are averaged over multiple runs.
        """
        print("\nCalculating group-based metrics...")
        
        total_skipped_runs = 0
        total_skipped_websites = 0
        
        for model, websites in self.results_data.items():
            print(f"  Processing model: {model}")
            
            for website, runs in websites.items():
                print(f"    Website: {website}")
                
                # Collect metrics from all runs for this website
                run_metrics = []
                skipped_runs = 0
                for run_number, run_data in runs.items():
                    if not run_data.get('skipped', False):
                        # Skip runs with 0 results or invalid data
                        total_generated = run_data.get('total_generated_urls', 0)
                        total_source = run_data.get('total_source_urls', 0)
                        precision = run_data.get('precision', 0)
                        recall = run_data.get('recall', 0)
                        f1_score = run_data.get('f1_score', 0)
                        
                        # Skip if no URLs or all metrics are 0
                        if (total_generated == 0 or total_source == 0 or 
                            (precision == 0 and recall == 0 and f1_score == 0)):
                            skipped_runs += 1
                            total_skipped_runs += 1
                            continue
                        
                        # Skip if accuracy (F1 score) is 0 - will be checked after recalculation
                        
                        # Recalculate accuracy metrics to ensure correctness
                        # The original JSON files may have inflated accuracy due to overly lenient word-based matching
                        method1_matches = run_data.get('method1_matches_count', 0)
                        method2_matches = run_data.get('method2_matches_count', 0)
                        unmatched_generated = run_data.get('unmatched_generated_count', 0)
                        unmatched_source = run_data.get('unmatched_source_count', 0)
                        
                        # Calculate true positives, false positives, false negatives
                        tp = method1_matches + method2_matches
                        fp = unmatched_generated
                        fn = unmatched_source
                        
                        # Recalculate precision, recall, and F1-score
                        recalculated_precision = (tp / (tp + fp)) * 100 if tp + fp > 0 else 0.0
                        recalculated_recall = (tp / (tp + fn)) * 100 if tp + fn > 0 else 0.0
                        recalculated_f1_score = (2 * recalculated_precision * recalculated_recall) / (recalculated_precision + recalculated_recall) if recalculated_precision + recalculated_recall > 0 else 0.0
                        
                        # Use recalculated values instead of potentially incorrect ones from JSON
                        
                        # Debug: Show recalculation if there's a significant difference
                        if abs(recalculated_f1_score - f1_score) > 5.0:  # More than 5% difference
                            print(f"        🔍 Accuracy recalculation for {model}/{website}/run_{run_number}:")
                            print(f"          Original: P={precision:.2f}%, R={recall:.2f}%, F1={f1_score:.2f}%")
                            print(f"          Recalculated: P={recalculated_precision:.2f}%, R={recalculated_recall:.2f}%, F1={recalculated_f1_score:.2f}%")
                            print(f"          Method1: {method1_matches}, Method2: {method2_matches}, TP: {tp}, FP: {fp}, FN: {fn}")
                        
                        metrics = {
                            'run': run_number,
                            'total_generated': total_generated,
                            'total_source': total_source,
                            'tp': tp,
                            'fp': fp,
                            'fn': fn,
                            'precision': recalculated_precision,
                            'recall': recalculated_recall,
                            'f1_score': recalculated_f1_score,
                            'match_rate': (tp / total_generated) * 100 if total_generated > 0 else 0,
                            'coverage_rate': min((tp / total_source) * 100, 100.0) if total_source > 0 else 0,
                            'method1_matches': method1_matches,
                            'method2_matches': method2_matches
                        }
                        
                        # Skip if recalculated accuracy (F1 score) is 0
                        if recalculated_f1_score == 0:
                            skipped_runs += 1
                            total_skipped_runs += 1
                            continue
                        
                        run_metrics.append(metrics)
                
                if run_metrics:
                    # Calculate group averages over all runs (as per paper equations 4-6)
                    group_precision = statistics.mean([m['precision'] for m in run_metrics])
                    group_recall = statistics.mean([m['recall'] for m in run_metrics])
                    group_f1_score = statistics.mean([m['f1_score'] for m in run_metrics])
                    
                    # Calculate Method 1 and Method 2 averages
                    group_method1 = statistics.mean([m['method1_matches'] for m in run_metrics])
                    group_method2 = statistics.mean([m['method2_matches'] for m in run_metrics])
                    
                    # Calculate weighted averages based on URL counts
                    total_urls = sum(m['total_source'] for m in run_metrics)
                    if total_urls > 0:
                        weighted_precision = sum(m['precision'] * m['total_source'] for m in run_metrics) / total_urls
                        weighted_recall = sum(m['recall'] * m['total_source'] for m in run_metrics) / total_urls
                        weighted_f1_score = sum(m['f1_score'] * m['total_source'] for m in run_metrics) / total_urls
                    else:
                        weighted_precision = weighted_recall = weighted_f1_score = 0
                    
                    # Store group metrics
                    self.group_metrics[model][website] = {
                        'runs_count': len(run_metrics),
                        'total_source_urls': total_urls,
                        'avg_precision': group_precision,
                        'avg_recall': group_recall,
                        'avg_f1_score': group_f1_score,
                        'avg_method1': group_method1,
                        'avg_method2': group_method2,
                        'weighted_precision': weighted_precision,
                        'weighted_recall': weighted_recall,
                        'weighted_f1_score': weighted_f1_score,
                        'run_details': run_metrics
                    }
                    
                    print(f"      Runs: {len(run_metrics)}, Avg F1: {group_f1_score:.2f}%, Weighted F1: {weighted_f1_score:.2f}%")
                    if skipped_runs > 0:
                        print(f"      ⚠️  Skipped {skipped_runs} runs with zero results or recalculated accuracy 0")
                else:
                    print(f"      ⚠️  Skipped: No valid runs with non-zero results")
                    total_skipped_websites += 1
        
        # Print summary of skipped results
        print(f"\n📊 Skipped Results Summary:")
        print(f"  Total runs skipped (zero results or recalculated accuracy 0): {total_skipped_runs}")
        print(f"  Total websites skipped (no valid runs): {total_skipped_websites}")
        print(f"  Accuracy metrics are recalculated from raw counts to ensure correctness")
        print(f"  Only valid results with non-zero metrics and non-zero recalculated accuracy are included in analysis")
    
    def calculate_model_summaries(self) -> None:
        """
        Calculate average accuracy for each model across all websites (groups).
        """
        print("\nCalculating model summaries...")
        
        for model, websites in self.group_metrics.items():
            print(f"  Model: {model}")
            
            # Calculate model-level metrics (as per paper equations 7-9)
            total_groups = len(websites)
            total_urls = sum(website_data['total_source_urls'] for website_data in websites.values())
            
            if total_groups > 0:
                # Simple average across groups
                model_precision = statistics.mean([website_data['avg_precision'] for website_data in websites.values()])
                model_recall = statistics.mean([website_data['avg_recall'] for website_data in websites.values()])
                model_f1_score = statistics.mean([website_data['avg_f1_score'] for website_data in websites.values()])
                model_method1 = statistics.mean([website_data['avg_method1'] for website_data in websites.values()])
                model_method2 = statistics.mean([website_data['avg_method2'] for website_data in websites.values()])
                
                # Weighted average based on URL counts
                if total_urls > 0:
                    weighted_precision = sum(website_data['weighted_precision'] * website_data['total_source_urls'] 
                                          for website_data in websites.values()) / total_urls
                    weighted_recall = sum(website_data['weighted_recall'] * website_data['total_source_urls'] 
                                        for website_data in websites.values()) / total_urls
                    weighted_f1_score = sum(website_data['weighted_f1_score'] * website_data['total_source_urls'] 
                                          for website_data in websites.values()) / total_urls
                    weighted_method1 = sum(website_data['weighted_method1'] * website_data['total_source_urls'] 
                                         for website_data in websites.values()) / total_urls
                    weighted_method2 = sum(website_data['weighted_method2'] * website_data['total_source_urls'] 
                                         for website_data in websites.values()) / total_urls
                else:
                    weighted_precision = weighted_recall = weighted_f1_score = weighted_method1 = weighted_method2 = 0
                
                self.model_summaries[model] = {
                    'total_groups': total_groups,
                    'total_urls': total_urls,
                    'avg_precision': model_precision,
                    'avg_recall': model_recall,
                    'avg_f1_score': model_f1_score,
                    'avg_method1': model_method1,
                    'avg_method2': model_method2,
                    'weighted_precision': weighted_precision,
                    'weighted_recall': weighted_recall,
                    'weighted_f1_score': weighted_f1_score,
                    'weighted_method1': weighted_method1,
                    'weighted_method2': weighted_method2,
                    'websites': list(websites.keys())
                }
                
                print(f"    Groups: {total_groups}, URLs: {total_urls}")
                print(f"    Avg F1: {model_f1_score:.2f}%, Weighted F1: {weighted_f1_score:.2f}%")
    
    def calculate_overall_metrics(self) -> None:
        """
        Calculate overall metrics across all models and groups.
        """
        print("\nCalculating overall metrics...")
        
        if not self.model_summaries:
            print("  No model summaries available")
            return
        
        total_models = len(self.model_summaries)
        total_groups = sum(model_data['total_groups'] for model_data in self.model_summaries.values())
        total_urls = sum(model_data['total_urls'] for model_data in self.model_summaries.values())
        
        if total_models > 0:
            # Overall metrics across all models
            overall_precision = statistics.mean([model_data['avg_precision'] for model_data in self.model_summaries.values()])
            overall_recall = statistics.mean([model_data['avg_recall'] for model_data in self.model_summaries.values()])
            overall_f1_score = statistics.mean([model_data['avg_f1_score'] for model_data in self.model_summaries.values()])
            
            # Weighted overall metrics
            if total_urls > 0:
                weighted_overall_precision = sum(model_data['weighted_precision'] * model_data['total_urls'] 
                                              for model_data in self.model_summaries.values()) / total_urls
                weighted_overall_recall = sum(model_data['weighted_recall'] * model_data['total_urls'] 
                                            for model_data in self.model_summaries.values()) / total_urls
                weighted_overall_f1_score = sum(model_data['weighted_f1_score'] * model_data['total_urls'] 
                                              for model_data in self.model_summaries.values()) / total_urls
            else:
                weighted_overall_precision = weighted_overall_recall = weighted_overall_f1_score = 0
            
            self.overall_metrics = {
                'total_models': total_models,
                'total_groups': total_groups,
                'total_urls': total_urls,
                'overall_precision': overall_precision,
                'overall_recall': overall_recall,
                'overall_f1_score': overall_f1_score,
                'weighted_overall_precision': weighted_overall_precision,
                'weighted_overall_recall': weighted_overall_recall,
                'weighted_overall_f1_score': weighted_overall_f1_score
            }
            
            print(f"  Total Models: {total_models}")
            print(f"  Total Groups: {total_groups}")
            print(f"  Total URLs: {total_urls}")
            print(f"  Overall F1: {overall_f1_score:.2f}%")
            print(f"  Weighted Overall F1: {weighted_overall_f1_score:.2f}%")
    
    def generate_reports(self, output_dir: str = None) -> None:
        """
        Generate comprehensive reports and visualizations.
        """
        if output_dir is None:
            output_dir = f"cross_model_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\nGenerating reports in: {output_path}")
        
        # 1. Detailed JSON report
        self._save_detailed_report(output_path)
        
        # 2. Summary CSV report
        self._save_summary_csv(output_path)
        
        # 3. Visualizations
        self._generate_visualizations(output_path)
        
        # 4. Performance tables (including LaTeX)
        if self.generate_tables:
            self._generate_performance_tables(output_path)
        
        # 5. Text summary
        self._save_text_summary(output_path)
        
        # 6. Skipped results report
        self._save_skipped_results_report(output_path)
        
        print(f"Reports generated successfully in: {output_path}")
    
    def _save_detailed_report(self, output_path: Path) -> None:
        """Save detailed analysis results as JSON."""
        detailed_report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'group_metrics': dict(self.group_metrics),
            'model_summaries': self.model_summaries,
            'overall_metrics': self.overall_metrics
        }
        
        report_file = output_path / "detailed_analysis.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_report, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ Detailed report: {report_file}")
    
    def _save_summary_csv(self, output_path: Path) -> None:
        """Save summary metrics as CSV for easy analysis."""
        # Model-level summary
        model_data = []
        for model, data in self.model_summaries.items():
            model_data.append({
                'Model': model,
                'Total_Groups': data['total_groups'],
                'Total_URLs': data['total_urls'],
                'Avg_Precision': data['avg_precision'],
                'Avg_Recall': data['avg_recall'],
                'Avg_F1_Score': data['avg_f1_score'],
                'Avg_Method1': data['avg_method1'],
                'Avg_Method2': data['avg_method2'],
                'Weighted_Precision': data['weighted_precision'],
                'Weighted_Recall': data['weighted_recall'],
                'Weighted_F1_Score': data['weighted_f1_score'],
                'Weighted_Method1': data['weighted_method1'],
                'Weighted_Method2': data['weighted_method2']
            })
        
        model_df = pd.DataFrame(model_data)
        model_csv = output_path / "model_summary.csv"
        model_df.to_csv(model_csv, index=False)
        print(f"  ✓ Model summary CSV: {model_csv}")
        
        # Group-level summary
        group_data = []
        for model, websites in self.group_metrics.items():
            for website, data in websites.items():
                group_data.append({
                    'Model': model,
                    'Website': website,
                    'Runs_Count': data['runs_count'],
                    'Total_Source_URLs': data['total_source_urls'],
                    'Avg_Precision': data['avg_precision'],
                    'Avg_Recall': data['avg_recall'],
                    'Avg_F1_Score': data['avg_f1_score'],
                    'Avg_Method1': data['avg_method1'],
                    'Avg_Method2': data['avg_method2'],
                    'Weighted_Precision': data['weighted_precision'],
                    'Weighted_Recall': data['weighted_recall'],
                    'Weighted_F1_Score': data['weighted_f1_score'],
                    'Weighted_Method1': data['weighted_method1'],
                    'Weighted_Method2': data['weighted_method2']
                })
        
        group_df = pd.DataFrame(group_data)
        group_csv = output_path / "group_summary.csv"
        group_df.to_csv(group_csv, index=False)
        print(f"  ✓ Group summary CSV: {group_csv}")
    
    def _generate_visualizations(self, output_path: Path) -> None:
        """Generate charts and visualizations."""
        try:
            # Set style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 1. Model Performance Comparison
            self._plot_model_comparison(output_path)
            
            # 2. Group Performance Heatmap
            self._plot_group_heatmap(output_path)
            
            # 3. F1 Score Distribution
            self._plot_f1_distribution(output_path)
            
            # 4. Performance Tables (if enabled)
            if self.generate_tables:
                self._generate_performance_tables(output_path)
            else:
                print("  ⏭️  Table generation skipped (--no-tables flag)")
            
        except Exception as e:
            print(f"  ⚠️  Visualization generation failed: {e}")
    
    def _plot_model_comparison(self, output_path: Path) -> None:
        """Plot model performance comparison."""
        if not self.model_summaries:
            return
        
        models = list(self.model_summaries.keys())
        f1_scores = [self.model_summaries[model]['avg_f1_score'] for model in models]
        weighted_f1_scores = [self.model_summaries[model]['weighted_f1_score'] for model in models]
        
        x = range(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar([i - width/2 for i in x], f1_scores, width, label='Average F1-Score', alpha=0.8)
        bars2 = ax.bar([i + width/2 for i in x], weighted_f1_scores, width, label='Weighted F1-Score', alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('F1-Score (%)')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{height:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / "model_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Model comparison chart: {output_path / 'model_comparison.png'}")
    
    def _plot_group_heatmap(self, output_path: Path) -> None:
        """Plot group performance heatmap."""
        if not self.group_metrics:
            return
        
        # Prepare data for heatmap
        models = list(self.group_metrics.keys())
        websites = set()
        for model_data in self.group_metrics.values():
            websites.update(model_data.keys())
        websites = sorted(list(websites))
        
        # Create F1 score matrix
        f1_matrix = []
        for model in models:
            row = []
            for website in websites:
                if website in self.group_metrics[model]:
                    f1_score = self.group_metrics[model][website]['avg_f1_score']
                else:
                    f1_score = 0
                row.append(f1_score)
            f1_matrix.append(row)
        
        # Create heatmap
        plt.figure(figsize=(max(8, len(websites) * 0.8), max(6, len(models) * 0.6)))
        sns.heatmap(f1_matrix, 
                   xticklabels=websites, 
                   yticklabels=models,
                   annot=True, 
                   fmt='.1f',
                   cmap='RdYlGn_r',
                   cbar_kws={'label': 'F1-Score (%)'})
        
        plt.title('Group Performance Heatmap (F1-Score by Model and Website)')
        plt.xlabel('Websites (Groups)')
        plt.ylabel('Models')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(output_path / "group_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Group heatmap: {output_path / 'group_heatmap.png'}")
    
    def _plot_f1_distribution(self, output_path: Path) -> None:
        """Plot F1 score distribution across groups."""
        if not self.group_metrics:
            return
        
        # Collect all F1 scores
        all_f1_scores = []
        for model_data in self.group_metrics.values():
            for website_data in model_data.values():
                all_f1_scores.append(website_data['avg_f1_score'])
        
        if not all_f1_scores:
            return
        
        plt.figure(figsize=(10, 6))
        plt.hist(all_f1_scores, bins=20, alpha=0.7, edgecolor='black')
        plt.axvline(statistics.mean(all_f1_scores), color='red', linestyle='--', 
                   label=f'Mean: {statistics.mean(all_f1_scores):.1f}%')
        plt.axvline(statistics.median(all_f1_scores), color='green', linestyle='--', 
                   label=f'Median: {statistics.median(all_f1_scores):.1f}%')
        
        plt.xlabel('F1-Score (%)')
        plt.ylabel('Number of Groups')
        plt.title('Distribution of F1-Scores Across All Groups')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / "f1_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ F1 distribution chart: {output_path / 'f1_distribution.png'}")
    
    def _generate_performance_tables(self, output_path: Path) -> None:
        """Generate performance tables as visualizations."""
        if not self.model_summaries or not self.group_metrics:
            return
        
        try:
            # 1. Model Performance Summary Table
            self._plot_model_summary_table(output_path)
            
            # 2. Top/Bottom Performing Models Table
            self._plot_model_ranking_table(output_path)
            
            # 3. Website Performance Comparison Table
            self._plot_website_comparison_table(output_path)
            
            # 4. Detailed Metrics Table
            self._plot_detailed_metrics_table(output_path)
            
            # 5. Raw vs Fine-tuned Comparison Table
            self._plot_raw_vs_finetuned_comparison_table(output_path)
            
            # 6. LaTeX Performance Comparison Table
            try:
                self._generate_latex_performance_table(output_path)
            except Exception as e:
                print(f"  ⚠️  LaTeX table generation failed: {e}")
                import traceback
                traceback.print_exc()
            
        except Exception as e:
            print(f"  ⚠️  Table generation failed: {e}")
    
    def _plot_model_summary_table(self, output_path: Path) -> None:
        """Create a summary table for all models."""
        if not self.model_summaries:
            return
        
        # Prepare data
        models = list(self.model_summaries.keys())
        data = []
        
        for model in models:
            model_data = self.model_summaries[model]
            data.append([
                model,
                f"{model_data['total_groups']}",
                f"{model_data['total_urls']}",
                f"{model_data['avg_precision']:.2f}%",
                f"{model_data['avg_recall']:.2f}%",
                f"{model_data['avg_f1_score']:.2f}%",
                f"{model_data['weighted_f1_score']:.2f}%"
            ])
        
        # Create table
        fig, ax = plt.subplots(figsize=(14, max(4, len(models) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [
            ['Model', 'Groups', 'URLs', 'Avg Precision', 'Avg Recall', 'Avg F1', 'Weighted F1']
        ] + data
        
        table = ax.table(cellText=table_data, 
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.25, 0.1, 0.1, 0.15, 0.15, 0.15, 0.15])
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color alternating rows
        for i in range(1, len(data) + 1):
            for j in range(len(data[0])):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        # Highlight best F1 scores
        best_f1 = max([self.model_summaries[model]['avg_f1_score'] for model in models])
        for i, model in enumerate(models, 1):
            if self.model_summaries[model]['avg_f1_score'] == best_f1:
                for j in range(len(data[0])):
                    table[(i, j)].set_facecolor('#FFD700')
        
        plt.title('Model Performance Summary Table', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / "model_summary_table.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Model summary table: {output_path / 'model_summary_table.png'}")
    
    def _plot_model_ranking_table(self, output_path: Path) -> None:
        """Create a ranking table for models."""
        if not self.model_summaries:
            return
        
        # Sort models by F1 score
        sorted_models = sorted(self.model_summaries.items(), 
                              key=lambda x: x[1]['avg_f1_score'], reverse=True)
        
        # Prepare data
        data = []
        for rank, (model, model_data) in enumerate(sorted_models, 1):
            data.append([
                f"#{rank}",
                model,
                f"{model_data['avg_f1_score']:.2f}%",
                f"{model_data['weighted_f1_score']:.2f}%",
                f"{model_data['total_groups']}",
                f"{model_data['total_urls']}"
            ])
        
        # Create table
        fig, ax = plt.subplots(figsize=(12, max(4, len(data) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [
            ['Rank', 'Model', 'F1-Score', 'Weighted F1', 'Groups', 'URLs']
        ] + data
        
        table = ax.table(cellText=table_data, 
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.08, 0.35, 0.15, 0.15, 0.12, 0.12])
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#2196F3')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color top 3 positions
        colors = ['#FFD700', '#C0C0C0', '#CD7F32']  # Gold, Silver, Bronze
        for i in range(1, min(4, len(data) + 1)):
            for j in range(len(data[0])):
                table[(i, j)].set_facecolor(colors[i-1])
                if i == 1:  # Gold
                    table[(i, j)].set_text_props(weight='bold')
        
        plt.title('Model Performance Ranking', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / "model_ranking_table.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Model ranking table: {output_path / 'model_ranking_table.png'}")
    
    def _plot_website_comparison_table(self, output_path: Path) -> None:
        """Create a table comparing website performance across models."""
        if not self.group_metrics:
            return
        
        # Get all unique websites
        all_websites = set()
        for model_data in self.group_metrics.values():
            all_websites.update(model_data.keys())
        all_websites = sorted(list(all_websites))
        
        # Get all models
        models = list(self.group_metrics.keys())
        
        # Prepare data
        data = []
        for website in all_websites:
            row = [website]
            for model in models:
                if website in self.group_metrics[model]:
                    f1_score = self.group_metrics[model][website]['avg_f1_score']
                    row.append(f"{f1_score:.1f}%")
                else:
                    row.append("N/A")
            data.append(row)
        
        # Create table
        fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), max(6, len(all_websites) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [['Website'] + models] + data
        
        table = ax.table(cellText=table_data, 
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.3] + [0.7/len(models)] * len(models))
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#FF9800')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color alternating rows
        for i in range(1, len(data) + 1):
            for j in range(len(data[0])):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        # Highlight best scores per website
        for i, website in enumerate(all_websites, 1):
            scores = []
            for j, model in enumerate(models, 1):
                if website in self.group_metrics[model]:
                    f1_score = self.group_metrics[model][website]['avg_f1_score']
                    scores.append((f1_score, j))
            
            if scores:
                best_score, best_col = max(scores)
                table[(i, best_col)].set_facecolor('#4CAF50')
                table[(i, best_col)].set_text_props(weight='bold')
        
        plt.title('Website Performance Comparison Across Models', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / "website_comparison_table.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Website comparison table: {output_path / 'website_comparison_table.png'}")
    
    def _plot_detailed_metrics_table(self, output_path: Path) -> None:
        """Create a detailed metrics table."""
        if not self.group_metrics:
            return
        
        # Prepare data for top performing groups
        all_groups = []
        for model, websites in self.group_metrics.items():
            for website, data in websites.items():
                all_groups.append({
                    'model': model,
                    'website': website,
                    'f1_score': data['avg_f1_score'],
                    'precision': data['avg_precision'],
                    'recall': data['avg_recall'],
                    'urls': data['total_source_urls'],
                    'runs': data['runs_count']
                })
        
        # Sort by F1 score and take top 20
        top_groups = sorted(all_groups, key=lambda x: x['f1_score'], reverse=True)[:20]
        
        # Prepare table data
        data = []
        for group in top_groups:
            data.append([
                group['model'],
                group['website'],
                f"{group['f1_score']:.2f}%",
                f"{group['precision']:.2f}%",
                f"{group['recall']:.2f}%",
                f"{group['urls']}",
                f"{group['runs']}"
            ])
        
        # Create table
        fig, ax = plt.subplots(figsize=(16, max(6, len(data) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [
            ['Model', 'Website', 'F1-Score', 'Precision', 'Recall', 'URLs', 'Runs']
        ] + data
        
        table = ax.table(cellText=table_data, 
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.25, 0.25, 0.12, 0.12, 0.12, 0.08, 0.08])
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#9C27B0')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color top 5 rows
        top_colors = ['#FFD700', '#C0C0C0', '#CD7F32', '#4CAF50', '#2196F3']
        for i in range(1, min(6, len(data) + 1)):
            for j in range(len(data[0])):
                table[(i, j)].set_facecolor(top_colors[i-1])
                if i <= 3:  # Top 3
                    table[(i, j)].set_text_props(weight='bold')
        
        plt.title('Top 20 Performing Groups (by F1-Score)', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / "detailed_metrics_table.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Detailed metrics table: {output_path / 'detailed_metrics_table.png'}")
    
    def _plot_raw_vs_finetuned_comparison_table(self, output_path: Path) -> None:
        """Create a comparison table showing raw vs fine-tuned model performance."""
        if not self.model_summaries:
            return
        
        # Group models by base name (raw vs fine-tuned)
        model_groups = {}
        for model_name in self.model_summaries.keys():
            # Extract base model name (remove fine-tuning indicators)
            base_name = model_name
            if 'finetuned' in model_name.lower() or 'ft' in model_name.lower():
                base_name = model_name.replace('finetuned', '').replace('ft', '').strip('_')
            elif 'raw' in model_name.lower():
                base_name = model_name.replace('raw', '').strip('_')
            
            if base_name not in model_groups:
                model_groups[base_name] = {'raw': None, 'finetuned': None}
            
            # Classify as raw or fine-tuned
            if 'finetuned' in model_name.lower() or 'ft' in model_name.lower():
                model_groups[base_name]['finetuned'] = model_name
            else:
                model_groups[base_name]['raw'] = model_name
        
        # Prepare data for comparison
        comparison_data = []
        for base_name, models in model_groups.items():
            if models['raw'] and models['finetuned']:
                raw_data = self.model_summaries[models['raw']]
                finetuned_data = self.model_summaries[models['finetuned']]
                
                # Calculate improvement
                f1_improvement = finetuned_data['avg_f1_score'] - raw_data['avg_f1_score']
                precision_improvement = finetuned_data['avg_precision'] - raw_data['avg_precision']
                recall_improvement = finetuned_data['avg_recall'] - raw_data['avg_recall']
                
                comparison_data.append([
                    base_name,
                    f"{raw_data['avg_precision']:.2f}%",
                    f"{raw_data['avg_recall']:.2f}%",
                    f"{raw_data['avg_f1_score']:.2f}%",
                    f"{finetuned_data['avg_precision']:.2f}%",
                    f"{finetuned_data['avg_recall']:.2f}%",
                    f"{finetuned_data['avg_f1_score']:.2f}%",
                    f"{precision_improvement:+.2f}%",
                    f"{recall_improvement:+.2f}%",
                    f"{f1_improvement:+.2f}%"
                ])
        
        if not comparison_data:
            print("  ⚠️  No raw vs fine-tuned model pairs found for comparison")
            return
        
        # Create table
        fig, ax = plt.subplots(figsize=(16, max(4, len(comparison_data) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [
            ['Base Model', 'Raw Precision', 'Raw Recall', 'Raw F1', 
             'Fine-tuned Precision', 'Fine-tuned Recall', 'Fine-tuned F1',
             'P Improvement', 'R Improvement', 'F1 Improvement']
        ] + comparison_data
        
        table = ax.table(cellText=table_data, 
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.15, 0.1, 0.1, 0.1, 0.12, 0.12, 0.1, 0.1, 0.1, 0.1])
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Color header
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#2196F3')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color alternating rows
        for i in range(1, len(comparison_data) + 1):
            for j in range(len(comparison_data[0])):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        # Highlight improvements
        for i, row_data in enumerate(comparison_data, 1):
            # Check if fine-tuned is better than raw
            raw_f1 = float(row_data[3].rstrip('%'))
            finetuned_f1 = float(row_data[6].rstrip('%'))
            
            if finetuned_f1 > raw_f1:
                # Highlight the entire row in green for improvement
                for j in range(len(comparison_data[0])):
                    table[(i, j)].set_facecolor('#C8E6C9')
                # Highlight improvement columns
                for j in [7, 8, 9]:  # Improvement columns
                    table[(i, j)].set_facecolor('#4CAF50')
                    table[(i, j)].set_text_props(weight='bold')
            elif finetuned_f1 < raw_f1:
                # Highlight in red for degradation
                for j in range(len(comparison_data[0])):
                    table[(i, j)].set_facecolor('#FFCDD2')
        
        plt.title('Raw vs Fine-tuned Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / "raw_vs_finetuned_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Raw vs fine-tuned comparison table: {output_path / 'raw_vs_finetuned_comparison.png'}")
    
    def _generate_latex_performance_table(self, output_path: Path) -> None:
        """Generate LaTeX table for performance comparison as specified."""
        if not self.model_summaries:
            return
        
        print(f"Available models in summaries: {list(self.model_summaries.keys())}")
        
        # Define the actual models found in the folders and their variations
        expected_models = [
            'Falcon-7B',
            'Qwen3-4B', 
            'Qwen3-0.6B',
            'TinyLlama',
            'GPT-2',
            'DistilGPT2',
            'Microsoft Phi-2'
        ]
        
        # Generate LaTeX table
        latex_file = output_path / "performance_comparison_table.tex"
        
        with open(latex_file, 'w', encoding='utf-8') as f:
            f.write(r"""\begin{table*}[htbp]
    \footnotesize  % Make text even smaller
    \centering
    \renewcommand{\arraystretch}{1.1}  % Reduce row height
    \setlength{\tabcolsep}{4pt}  % Reduce column spacing
    \caption{Performance Comparison of Fine-Tuned Models on Group-based Accuracy, F1-Score, Precision, and Recall. (Generated URL = 10000)}
    \label{tab:model_comparison}
    \resizebox{0.7\textwidth}{!}{%  % Reduce table width to 90%
    \begin{tabular}{@{}clcccccc@{}}
    \toprule
    \textbf{S. No} & \textbf{Model} & \textbf{Accuracy} & \textbf{F1-Score} & \textbf{Method 1} & \textbf{Method 2} & \textbf{Precision} & \textbf{Recall} \\ 
    \midrule
""")
            
            s_no = 1
            for model_name in expected_models:
                print(f"\nProcessing model: {model_name}")
                
                # Find matching models for each category
                raw_model = None      # Base Line Model (raw_* folders)
                seed_model = None     # Seed Dataset (seeddialog_* folders)
                fixed_model = None    # Generated Dataset (*_fixed_* folders)
                
                # Search for raw model (baseline)
                for actual_model in self.model_summaries.keys():
                    if 'raw_' in actual_model.lower():
                        if 'falcon' in actual_model.lower() and 'falcon' in model_name.lower():
                            raw_model = actual_model
                        elif 'qwen' in actual_model.lower() and 'qwen' in model_name.lower():
                            # More specific matching for Qwen variants
                            if '4b' in model_name.lower() and '4b' in actual_model.lower():
                                raw_model = actual_model
                            elif '0.6b' in model_name.lower() and '0.6b' in actual_model.lower():
                                raw_model = actual_model
                        elif 'tinyllama' in actual_model.lower() and 'tinyllama' in model_name.lower():
                            raw_model = actual_model
                        elif 'gpt2' in actual_model.lower() and 'gpt2' in model_name.lower():
                            raw_model = actual_model
                        elif 'distilgpt' in actual_model.lower() and 'distilgpt' in model_name.lower():
                            raw_model = actual_model
                        elif 'phi' in actual_model.lower() and 'phi' in model_name.lower():
                            raw_model = actual_model
                
                # Debug output for GPT-2
                if 'gpt2' in model_name.lower():
                    print(f"  GPT-2 matching debug:")
                    print(f"    Raw model found: {raw_model}")
                    print(f"    Seed model found: {seed_model}")
                    print(f"    Fixed model found: {fixed_model}")
                    print(f"    Available models: {[m for m in self.model_summaries.keys() if 'gpt2' in m.lower()]}")
                
                # Search for seed model (seeddialog)
                for actual_model in self.model_summaries.keys():
                    if 'seeddialog_' in actual_model.lower():
                        if 'falcon' in actual_model.lower() and 'falcon' in model_name.lower():
                            seed_model = actual_model
                        elif 'qwen' in actual_model.lower() and 'qwen' in model_name.lower():
                            # More specific matching for Qwen variants
                            if '4b' in model_name.lower() and '4b' in actual_model.lower():
                                seed_model = actual_model
                            elif '0.6b' in model_name.lower() and '0.6b' in actual_model.lower():
                                seed_model = actual_model
                        elif 'tinyllama' in actual_model.lower() and 'tinyllama' in model_name.lower():
                            seed_model = actual_model
                        elif 'gpt2' in actual_model.lower() and 'gpt2' in model_name.lower():
                            seed_model = actual_model
                        elif 'distilgpt' in actual_model.lower() and 'distilgpt' in model_name.lower():
                            seed_model = actual_model
                        elif 'phi' in actual_model.lower() and 'phi' in model_name.lower():
                            seed_model = actual_model
                
                # Search for fixed model (fine-tuned)
                for actual_model in self.model_summaries.keys():
                    if '_fixed_' in actual_model.lower() and 'seeddialog_' not in actual_model.lower():
                        if 'falcon' in actual_model.lower() and 'falcon' in model_name.lower():
                            fixed_model = actual_model
                        elif 'qwen' in actual_model.lower() and 'qwen' in model_name.lower():
                            # More specific matching for Qwen variants
                            if '4b' in model_name.lower() and '4b' in actual_model.lower():
                                fixed_model = actual_model
                            elif '0.6b' in model_name.lower() and '0.6b' in actual_model.lower():
                                fixed_model = actual_model
                        elif 'tinyllama' in actual_model.lower() and 'tinyllama' in model_name.lower():
                            fixed_model = actual_model
                        elif 'gpt2' in actual_model.lower() and 'gpt2' in model_name.lower():
                            fixed_model = actual_model
                        elif 'distilgpt' in actual_model.lower() and 'distilgpt' in model_name.lower():
                            fixed_model = actual_model
                        elif 'phi' in actual_model.lower() and 'phi' in model_name.lower():
                            fixed_model = actual_model
                
                # Debug: Print what we found for this model
                print(f"  Model '{model_name}' matching results:")
                print(f"    Raw: {raw_model}")
                print(f"    Seed: {seed_model}")
                print(f"    Fixed: {fixed_model}")
                if fixed_model:
                    print(f"    Fixed model data: {self.model_summaries[fixed_model].get('avg_f1_score', 'N/A')}%")
                
                # Write main model row with aggregated data
                f.write(f"    \\multirow{{3}}{{{{*}}{{{s_no}}}}} & \\textbf{{{model_name}}} & XXX & XXX & XXX & XXX & XXX & XXX \\\\\n")
                
                # Write Base Line Model row (raw)
                if raw_model:
                    model_data = self.model_summaries[raw_model]
                    acc = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    f1 = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    m1 = f"{model_data.get('avg_precision', 0):.2f}%"
                    m2 = f"{model_data.get('avg_recall', 0):.2f}%"
                    prec = f"{model_data.get('avg_precision', 0):.2f}%"
                    rec = f"{model_data.get('avg_recall', 0):.2f}%"
                else:
                    acc, f1, m1, m2, prec, rec = "XXX", "XXX", "XXX", "XXX", "XXX", "XXX"
                f.write(f"    & \\hspace{{0.5em}} Base Line Model & {acc} & {f1} & {m1} & {m2} & {prec} & {rec} \\\\\n")
                
                # Write Seed Dataset row (seeddialog)
                if seed_model:
                    model_data = self.model_summaries[seed_model]
                    acc = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    f1 = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    m1 = f"{model_data.get('avg_precision', 0):.2f}%"
                    m2 = f"{model_data.get('avg_recall', 0):.2f}%"
                    prec = f"{model_data.get('avg_precision', 0):.2f}%"
                    rec = f"{model_data.get('avg_recall', 0):.2f}%"
                else:
                    acc, f1, m1, m2, prec, rec = "XXX", "XXX", "XXX", "XXX", "XXX", "XXX"
                f.write(f"    & \\hspace{{0.5em}} Seed Dataset & {acc} & {f1} & {m1} & {m2} & {prec} & {rec} \\\\\n")
                
                # Write Generated Dataset row (fine-tuned)
                if fixed_model:
                    model_data = self.model_summaries[fixed_model]
                    acc = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    f1 = f"{model_data.get('avg_f1_score', 0):.2f}%"
                    m1 = f"{model_data.get('avg_precision', 0):.2f}%"
                    m2 = f"{model_data.get('avg_recall', 0):.2f}%"
                    prec = f"{model_data.get('avg_precision', 0):.2f}%"
                    rec = f"{model_data.get('avg_recall', 0):.2f}%"
                else:
                    acc, f1, m1, m2, prec, rec = "XXX", "XXX", "XXX", "XXX", "XXX", "XXX"
                f.write(f"    & \\hspace{{0.5em}} Generated Dataset & {acc} & {f1} & {m1} & {m2} & {prec} & {rec} \\\\\n")
                
                f.write("    \\midrule\n")
                s_no += 1
            
            # Remove the last midrule and add bottomrule
            f.write(r"""    \bottomrule
    \end{tabular}%
    }
\end{table*}
""")
        
        print(f"  ✓ LaTeX performance comparison table: {latex_file}")
    
    def _save_text_summary(self, output_path: Path) -> None:
        """Save a human-readable text summary."""
        summary_file = output_path / "analysis_summary.txt"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("CROSS-MODEL ACCURACY ANALYSIS SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Results Directory: {self.results_directory}\n\n")
            
            # Overall metrics
            if self.overall_metrics:
                f.write("OVERALL METRICS\n")
                f.write("-" * 20 + "\n")
                f.write(f"Total Models: {self.overall_metrics['total_models']}\n")
                f.write(f"Total Groups (Websites): {self.overall_metrics['total_groups']}\n")
                f.write(f"Total URLs: {self.overall_metrics['total_urls']}\n")
                f.write(f"Overall F1-Score: {self.overall_metrics['overall_f1_score']:.2f}%\n")
                f.write(f"Weighted Overall F1-Score: {self.overall_metrics['weighted_overall_f1_score']:.2f}%\n\n")
            
            # Model summaries
            if self.model_summaries:
                f.write("MODEL PERFORMANCE SUMMARY\n")
                f.write("-" * 30 + "\n")
                for model, data in self.model_summaries.items():
                    f.write(f"\n{model}:\n")
                    f.write(f"  Groups: {data['total_groups']}, URLs: {data['total_urls']}\n")
                    f.write(f"  Avg F1-Score: {data['avg_f1_score']:.2f}%\n")
                    f.write(f"  Weighted F1-Score: {data['weighted_f1_score']:.2f}%\n")
                    f.write(f"  Websites: {', '.join(data['websites'][:5])}")
                    if len(data['websites']) > 5:
                        f.write(f" ... and {len(data['websites']) - 5} more")
                    f.write("\n")
            
            # Top performing models
            if self.model_summaries:
                f.write("\n\nTOP PERFORMING MODELS (by F1-Score)\n")
                f.write("-" * 40 + "\n")
                sorted_models = sorted(self.model_summaries.items(), 
                                     key=lambda x: x[1]['avg_f1_score'], reverse=True)
                
                for i, (model, data) in enumerate(sorted_models[:5], 1):
                    f.write(f"{i}. {model}: {data['avg_f1_score']:.2f}% F1-Score\n")
        
        print(f"  ✓ Text summary: {summary_file}")
    
    def _save_skipped_results_report(self, output_path: Path) -> None:
        """Save a report of skipped results for debugging."""
        skipped_file = output_path / "skipped_results_report.txt"
        
        with open(skipped_file, 'w', encoding='utf-8') as f:
            f.write("SKIPPED RESULTS REPORT\n")
            f.write("=" * 30 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Results Directory: {self.results_directory}\n\n")
            
            f.write("SKIPPED RUNS (Zero Results or Recalculated Accuracy 0)\n")
            f.write("-" * 30 + "\n")
            
            total_skipped_runs = 0
            for model, websites in self.results_data.items():
                for website, runs in websites.items():
                    skipped_runs = []
                    for run_number, run_data in runs.items():
                        if not run_data.get('skipped', False):
                            total_generated = run_data.get('total_generated_urls', 0)
                            total_source = run_data.get('total_source_urls', 0)
                            precision = run_data.get('precision', 0)
                            recall = run_data.get('recall', 0)
                            f1_score = run_data.get('f1_score', 0)
                            
                            # For the report, we'll use the original values but note that analysis uses recalculated ones
                            if (total_generated == 0 or total_source == 0 or 
                                (precision == 0 and recall == 0 and f1_score == 0)):
                                skipped_runs.append({
                                    'run': run_number,
                                    'total_generated': total_generated,
                                    'total_source': total_source,
                                    'precision': precision,
                                    'recall': recall,
                                    'f1_score': f1_score
                                })
                    
                    if skipped_runs:
                        f.write(f"\n{model}/{website}:\n")
                        for run in skipped_runs:
                            f.write(f"  Run {run['run']}: Generated={run['total_generated']}, Source={run['total_source']}, "
                                   f"P={run['precision']:.2f}%, R={run['recall']:.2f}%, F1={run['f1_score']:.2f}%\n")
                        total_skipped_runs += len(skipped_runs)
            
            f.write(f"\nTotal skipped runs: {total_skipped_runs}\n")
            
            f.write("\n\nSKIPPED WEBSITES (No Valid Runs)\n")
            f.write("-" * 35 + "\n")
            
            total_skipped_websites = 0
            for model, websites in self.results_data.items():
                skipped_websites = []
                for website, runs in websites.items():
                    valid_runs = 0
                    for run_number, run_data in runs.items():
                        if not run_data.get('skipped', False):
                            total_generated = run_data.get('total_generated_urls', 0)
                            total_source = run_data.get('total_source_urls', 0)
                            precision = run_data.get('precision', 0)
                            recall = run_data.get('recall', 0)
                            f1_score = run_data.get('f1_score', 0)
                            
                            if not (total_generated == 0 or total_source == 0 or 
                                   (precision == 0 and recall == 0 and f1_score == 0)):
                                valid_runs += 1
                    
                    if valid_runs == 0:
                        skipped_websites.append(website)
                        total_skipped_websites += 1
                
                if skipped_websites:
                    f.write(f"\n{model}:\n")
                    for website in skipped_websites:
                        f.write(f"  - {website}\n")
            
            f.write(f"\nTotal skipped websites: {total_skipped_websites}\n")
            
            f.write("\n\nANALYSIS NOTES\n")
            f.write("-" * 15 + "\n")
            f.write("• Runs with zero generated URLs or source URLs are skipped\n")
            f.write("• Runs with all zero metrics (precision=0, recall=0, f1_score=0) are skipped\n")
            f.write("• Runs with recalculated accuracy (F1 score) = 0 are skipped\n")
            f.write("• Accuracy metrics are recalculated from raw counts to ensure correctness\n")
            f.write("• Websites with no valid runs are excluded from analysis\n")
            f.write("• Only valid results with meaningful metrics are included in final calculations\n")
        
        print(f"  ✓ Skipped results report: {skipped_file}")
    
    def run_analysis(self, output_dir: str = None) -> Dict[str, Any]:
        """
        Run the complete analysis pipeline.
        
        Args:
            output_dir (str, optional): Output directory for reports
            
        Returns:
            Dict containing all analysis results
        """
        print("Starting Cross-Model Accuracy Analysis")
        print("=" * 50)
        
        # Run analysis steps
        self.load_results()
        self.calculate_group_metrics()
        self.calculate_model_summaries()
        self.calculate_overall_metrics()
        
        # Generate reports
        self.generate_reports(output_dir)
        
        print("\nAnalysis Complete!")
        print("=" * 50)
        
        return {
            'group_metrics': dict(self.group_metrics),
            'model_summaries': self.model_summaries,
            'overall_metrics': self.overall_metrics
        }


def main():
    """Main function to run the analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Cross-Model Accuracy Analyzer')
    parser.add_argument('results_dir', help='Directory containing accuracy results')
    parser.add_argument('--output', '-o', help='Output directory for reports')
    parser.add_argument('--no-tables', action='store_true', 
                       help='Skip generation of visualization tables')
    
    args = parser.parse_args()
    
    try:
        # Initialize analyzer
        analyzer = CrossModelAccuracyAnalyzer(args.results_dir, generate_tables=not args.no_tables)
        
        # Run analysis
        results = analyzer.run_analysis(args.output)
        
        print("\nAnalysis Results Summary:")
        print(f"Models analyzed: {len(results['model_summaries'])}")
        print(f"Total groups: {results['overall_metrics']['total_groups']}")
        print(f"Overall F1-Score: {results['overall_metrics']['overall_f1_score']:.2f}%")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
