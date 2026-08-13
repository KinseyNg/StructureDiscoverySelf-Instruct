#!/usr/bin/env python3
"""
Validation Output Monitor
Automatically monitors and displays progress of all models, steps, processes, 
and their input/output prompts and responses from the validation output folder.
"""

import os
import json
import time
import glob
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import threading
import sys

class ValidationOutputMonitor:
    def __init__(self, output_dir="validation_output"):
        self.output_dir = Path(output_dir)
        self.last_check = {}
        self.model_stats = defaultdict(dict)
        self.website_stats = defaultdict(dict)
        self.process_stats = defaultdict(dict)
        self.running = True
        
    def get_utc8_timestamp(self):
        """Get current timestamp in UTC+8"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def detect_test_folders(self):
        """Detect all test folders in the output directory"""
        if not self.output_dir.exists():
            return []
        
        # Look for folders starting with 'test_'
        test_folders = []
        for folder in self.output_dir.iterdir():
            if folder.is_dir() and folder.name.startswith('test_'):
                test_folders.append(folder)
        
        return sorted(test_folders)
    
    def parse_folder_name(self, folder_name):
        """Parse test folder name to extract model and website info"""
        try:
            # Remove 'test_' prefix
            name = folder_name.replace('test_', '')
            
            # Split by underscore and look for patterns
            parts = name.split('_')
            
            # Find model name and website name
            model_name = None
            website_name = None
            timestamp = None
            
            # Pattern: modelname_fixed_timestamp_timestamp_websitename
            # or: modelname_distributed_timestamp_timestamp_websitename
            # or: seeddialog_modelname_fixed_timestamp_timestamp_websitename
            
            # Look for timestamp pattern (YYYYMMDD_HHMMSS)
            for i, part in enumerate(parts):
                if len(part) == 8 and part.isdigit() and i + 1 < len(parts):
                    next_part = parts[i + 1]
                    if len(next_part) == 6 and next_part.isdigit():
                        timestamp = part + "_" + next_part
                        # Model name is everything before the first timestamp
                        model_name = '_'.join(parts[:i])
                        # Website name is everything after the second timestamp
                        website_name = '_'.join(parts[i+2:])
                        
                        # Clean up website name - remove the second timestamp if it exists
                        if website_name and '_' in website_name:
                            website_parts = website_name.split('_')
                            # Check if first part is a timestamp (YYYYMMDD)
                            if len(website_parts[0]) == 8 and website_parts[0].isdigit():
                                # Remove the timestamp and join the rest
                                website_name = '_'.join(website_parts[1:])
                        break
            
            # If no timestamp found, try to extract model and website differently
            if not model_name:
                # Look for common model patterns
                model_patterns = ['qwen', 'gpt', 'phi', 'tinyllama', 'falcon', 'distilgpt', 'seeddialog', 'distributed']
                for pattern in model_patterns:
                    if pattern in name.lower():
                        # Find the position of the model pattern
                        pattern_pos = name.lower().find(pattern)
                        # Extract model name (from start to pattern + some additional parts)
                        model_parts = name[:pattern_pos + len(pattern)].split('_')
                        model_name = '_'.join(model_parts)
                        # Website name is the rest
                        website_name = name[pattern_pos + len(pattern):].lstrip('_')
                        break
                
                # If still no model found, try to extract from the beginning
                if not model_name:
                    # Look for patterns like "test_modelname_timestamp_websitename"
                    parts = name.split('_')
                    if len(parts) >= 3:
                        # First part is likely the model
                        model_name = parts[0]
                        # Last part is likely the website
                        website_name = parts[-1]
                        # Middle parts might be additional model info or timestamp
                        if len(parts) > 3:
                            # Check if middle parts contain timestamp
                            for i, part in enumerate(parts[1:-1]):
                                if len(part) == 8 and part.isdigit():
                                    # This is a timestamp, everything before is model, after is website
                                    model_name = '_'.join(parts[:i+1])
                                    website_name = '_'.join(parts[i+2:])
                                    break
            
            # If still no model found, use first part as model
            if not model_name and parts:
                model_name = parts[0]
                website_name = '_'.join(parts[1:]) if len(parts) > 1 else 'unknown'
            
            return {
                'model_name': model_name or 'unknown',
                'website_name': website_name or 'unknown',
                'timestamp': timestamp or 'unknown',
                'full_name': folder_name
            }
        except Exception as e:
            return {
                'model_name': 'unknown',
                'website_name': 'unknown',
                'timestamp': 'unknown',
                'full_name': folder_name
            }
    
    def read_json_file(self, file_path):
        """Read and parse JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            return None
    
    def analyze_test_folder(self, folder_path):
        """Analyze a single test folder and extract statistics"""
        folder_info = self.parse_folder_name(folder_path.name)
        
        # Look for JSON files in json_results subfolder first
        json_results_dir = folder_path / "json_results"
        json_files = []
        if json_results_dir.exists():
            json_files = list(json_results_dir.glob("*.json"))
        
        # Also look in the main folder
        json_files.extend(list(folder_path.glob("*.json")))
        json_files.extend(list(folder_path.glob("detailed_result*.json")))
        json_files.extend(list(folder_path.glob("run_*.json")))
        log_files = list(folder_path.glob("*.log"))
        
        # Read the most recent JSON file
        latest_json = None
        json_data = None
        if json_files:
            latest_json = max(json_files, key=lambda x: x.stat().st_mtime)
            json_data = self.read_json_file(latest_json)
        
        # Extract statistics
        stats = {
            'folder_info': folder_info,
            'json_files': len(json_files),
            'log_files': len(log_files),
            'latest_json': str(latest_json.absolute()) if latest_json else None,
            'last_modified': datetime.fromtimestamp(folder_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            'test_type': 'unknown',
            'model': 'unknown',
            'website': 'unknown',
            'total_urls': 0,
            'total_matches': 0,
            'accuracy': 0,
            'generation_time': 0,
            'iterations': 0,
            'prompts': [],
            'responses': [],
            'matched_urls': [],
            'generation_records': []
        }
        
        if json_data:
            # Handle new JSON structure with metadata, performance_metrics, etc.
            if 'metadata' in json_data:
                # New structure
                metadata = json_data.get('metadata', {})
                performance = json_data.get('performance_metrics', {})
                matching = json_data.get('matching_results', {})
                generated = json_data.get('generated_data', {})
                source = json_data.get('source_data', {})
                history = json_data.get('generation_history', {})
                
                stats.update({
                    'test_type': metadata.get('test_type', 'unknown'),
                    'model': metadata.get('model', 'unknown'),
                    'website': metadata.get('website', 'unknown'),
                    'total_urls': performance.get('total_urls_extracted', len(generated.get('extracted_urls', []))),
                    'total_matches': matching.get('total_matches', 0),
                    'accuracy': matching.get('overall_accuracy', 0),
                    'generation_time': performance.get('generation_time', 0),
                    'iterations': metadata.get('run_number', 1),
                    'prompts': [generated.get('prompt', 'N/A')],
                    'responses': generated.get('raw_responses', []),
                    'matched_urls': [],  # Will be extracted from generation history
                    'generation_records': history.get('accuracy_history', [])
                })
            else:
                # Old structure
                stats.update({
                    'test_type': json_data.get('test_type', 'unknown'),
                    'model': json_data.get('model', 'unknown'),
                    'website': json_data.get('website', 'unknown'),
                    'total_urls': len(json_data.get('extracted_urls', [])),
                    'total_matches': json_data.get('total_matches', 0),
                    'accuracy': json_data.get('overall_accuracy', 0),
                    'generation_time': json_data.get('generation_time', 0),
                    'iterations': json_data.get('num_iterations', 1),
                    'prompts': [json_data.get('prompt', 'N/A')],
                    'responses': json_data.get('raw_responses', []),
                    'matched_urls': json_data.get('accumulated_matched_urls', []),
                    'generation_records': json_data.get('generation_records', [])
                })
        else:
            # No JSON data found, try to extract from folder name
            folder_info = stats['folder_info']
            if folder_info['model_name'] != 'unknown':
                stats.update({
                    'model': folder_info['model_name'],
                    'website': folder_info['website_name']
                })
        
        return stats
    
    def update_model_stats(self, stats):
        """Update model-level statistics"""
        model_name = stats['model']
        if model_name not in self.model_stats:
            self.model_stats[model_name] = {
                'total_tests': 0,
                'total_urls': 0,
                'total_matches': 0,
                'total_time': 0,
                'websites': set(),
                'test_types': set(),
                'last_activity': ''
            }
        
        self.model_stats[model_name]['total_tests'] += 1
        self.model_stats[model_name]['total_urls'] += stats['total_urls']
        self.model_stats[model_name]['total_matches'] += stats['total_matches']
        self.model_stats[model_name]['total_time'] += stats['generation_time']
        self.model_stats[model_name]['websites'].add(stats['website'])
        self.model_stats[model_name]['test_types'].add(stats['test_type'])
        self.model_stats[model_name]['last_activity'] = stats['last_modified']
    
    def update_website_stats(self, stats):
        """Update website-level statistics"""
        website_name = stats['website']
        if website_name not in self.website_stats:
            self.website_stats[website_name] = {
                'total_tests': 0,
                'total_urls': 0,
                'total_matches': 0,
                'total_time': 0,
                'models': set(),
                'test_types': set(),
                'last_activity': '',
                'json_paths': [],
                'matched_urls': []
            }
        
        self.website_stats[website_name]['total_tests'] += 1
        self.website_stats[website_name]['total_urls'] += stats['total_urls']
        self.website_stats[website_name]['total_matches'] += stats['total_matches']
        self.website_stats[website_name]['total_time'] += stats['generation_time']
        self.website_stats[website_name]['models'].add(stats['model'])
        self.website_stats[website_name]['test_types'].add(stats['test_type'])
        self.website_stats[website_name]['last_activity'] = stats['last_modified']
        
        # Track matched URLs
        if stats.get('matched_urls'):
            for match in stats['matched_urls']:
                if match not in self.website_stats[website_name]['matched_urls']:
                    self.website_stats[website_name]['matched_urls'].append(match)
        
        # Track JSON file path if available
        if stats.get('latest_json'):
            json_path = str(stats['latest_json'])
            if json_path not in self.website_stats[website_name]['json_paths']:
                self.website_stats[website_name]['json_paths'].append(json_path)
    
    def clear_screen(self):
        """Clear the console screen"""
        os.system('clear' if os.name == 'posix' else 'cls')
    
    def print_header(self):
        """Print the monitoring header"""
        timestamp = self.get_utc8_timestamp()
        print("🔍 VALIDATION OUTPUT MONITOR")
        print("=" * 80)
        print(f"📅 Last Updated: {timestamp}")
        print(f"📁 Monitoring Directory: {self.output_dir.absolute()}")
        print("=" * 80)
        print()
    
    def print_model_summary(self):
        """Print model-level summary"""
        print("🤖 MODEL SUMMARY")
        print("-" * 80)
        if not self.model_stats:
            print("   No models found yet...")
            return
        
        # Filter out models with zero time (not actually run yet)
        active_models = {name: stats for name, stats in self.model_stats.items() if stats['total_time'] > 0}
        
        if not active_models:
            print("   No active models found (all models have 0 time)...")
            return
        
        print(f"{'Model':<40} {'Tests':<8} {'URLs':<8} {'Matches':<8} {'Accuracy':<10} {'Time':<8} {'Last Activity':<20}")
        print("-" * 80)
        
        for model_name, stats in sorted(active_models.items()):
            avg_accuracy = (stats['total_matches'] / stats['total_urls'] * 100) if stats['total_urls'] > 0 else 0
            print(f"{model_name[:39]:<40} {stats['total_tests']:<8} {stats['total_urls']:<8} "
                  f"{stats['total_matches']:<8} {avg_accuracy:<10.1f} {stats['total_time']:<8.1f} "
                  f"{stats['last_activity'][:19]:<20}")
        print()
    
    def print_website_summary(self):
        """Print website-level summary - recent 5 matched websites with matched URLs"""
        print("🌐 WEBSITE SUMMARY (Recent 5 Matched)")
        print("-" * 80)
        if not self.website_stats:
            print("   No websites found yet...")
            return
        
        # Filter websites with matches and sort by last activity
        matched_websites = []
        for website_name, stats in self.website_stats.items():
            if stats['total_matches'] > 0:
                matched_websites.append((website_name, stats))
        
        # Sort by last activity (most recent first)
        matched_websites.sort(key=lambda x: x[1]['last_activity'], reverse=True)
        
        # Take only the recent 5
        recent_matched = matched_websites[:5]
        
        if not recent_matched:
            print("   No websites with matches found...")
            return
        
        for website_name, stats in recent_matched:
            avg_accuracy = (stats['total_matches'] / stats['total_urls'] * 100) if stats['total_urls'] > 0 else 0
            print(f"🌐 Website: {website_name}")
            print(f"   📊 Stats: {stats['total_tests']} tests, {stats['total_urls']} URLs, "
                  f"{stats['total_matches']} matches, {avg_accuracy:.1f}% accuracy, {stats['total_time']:.1f}s")
            print(f"   🕒 Last Activity: {stats['last_activity']}")
            print(f"   🤖 Models: {', '.join(sorted(stats['models']))}")
            print(f"   🧪 Test Types: {', '.join(sorted(stats['test_types']))}")
            
            # Show matched URLs
            if stats['matched_urls']:
                print(f"   🎯 Matched URLs:")
                for i, match in enumerate(stats['matched_urls'][:10]):  # Show first 10 matches
                    if isinstance(match, tuple):
                        method, url = match
                        print(f"      {i+1}. {method} {url}")
                    else:
                        print(f"      {i+1}. {match}")
                if len(stats['matched_urls']) > 10:
                    print(f"      ... and {len(stats['matched_urls']) - 10} more matches")
            else:
                print(f"   🎯 Matched URLs: None found")
            
            # Show JSON file paths
            if stats['json_paths']:
                print(f"   📄 JSON Files:")
                for json_path in stats['json_paths']:
                    print(f"      {json_path}")
            else:
                print(f"   📄 JSON Files: None found")
            print()
    
    def print_recent_activity(self, recent_folders):
        """Print recent activity details"""
        print("📊 RECENT ACTIVITY")
        print("-" * 80)
        
        if not recent_folders:
            print("   No recent activity...")
            return
        
        # Sort by last modified time
        recent_folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        for folder in recent_folders[:10]:  # Show last 10
            stats = self.analyze_test_folder(folder)
            folder_info = stats['folder_info']
            
            # Find the latest JSON file path
            json_results_dir = folder / "json_results"
            latest_json_path = None
            if json_results_dir.exists():
                json_files = list(json_results_dir.glob("*.json"))
                if json_files:
                    latest_json_path = str(max(json_files, key=lambda x: x.stat().st_mtime).absolute())
            
            print(f"🌐 Website: {stats['website']}")
            if latest_json_path:
                print(f"   📄 JSON: {latest_json_path}")
            print(f"   Test Type: {stats['test_type']}")
            print(f"   URLs: {stats['total_urls']}, Matches: {stats['total_matches']}, "
                  f"Accuracy: {stats['accuracy']:.1f}%")
            print(f"   Time: {stats['generation_time']:.2f}s, Modified: {stats['last_modified']}")
            
            # Show matched URLs prominently
            if stats['matched_urls']:
                print(f"   🎯 Matched URLs ({len(stats['matched_urls'])}):")
                for i, match in enumerate(stats['matched_urls'][:5]):  # Show first 5
                    if isinstance(match, tuple):
                        method, url = match
                        print(f"      {i+1}. {method} {url}")
                    else:
                        print(f"      {i+1}. {match}")
                if len(stats['matched_urls']) > 5:
                    print(f"      ... and {len(stats['matched_urls']) - 5} more")
            else:
                print(f"   🎯 Matched URLs: None")
            
            # Show recent prompts and responses (only if no matches)
            if not stats['matched_urls']:
                if stats['prompts']:
                    print(f"   📝 Latest Prompt: {stats['prompts'][-1][:100]}...")
                if stats['responses']:
                    print(f"   💬 Latest Response: {stats['responses'][-1][:100]}...")
            
            print()
    
    def print_detailed_process_info(self, folder_path):
        """Print detailed process information for a specific folder"""
        stats = self.analyze_test_folder(folder_path)
        
        print(f"🔍 DETAILED PROCESS INFO: {folder_path.name}")
        print("=" * 80)
        print(f"Model: {stats['model']}")
        print(f"Website: {stats['website']}")
        print(f"Test Type: {stats['test_type']}")
        print(f"Total URLs: {stats['total_urls']}")
        print(f"Total Matches: {stats['total_matches']}")
        print(f"Accuracy: {stats['accuracy']:.1f}%")
        print(f"Generation Time: {stats['generation_time']:.2f}s")
        print(f"Last Modified: {stats['last_modified']}")
        print()
        
        # Show generation records if available
        if stats['generation_records']:
            print("📋 GENERATION RECORDS:")
            print("-" * 60)
            for i, record in enumerate(stats['generation_records'][:5]):  # Show first 5
                print(f"Generation {record.get('generation_number', i+1)}:")
                print(f"  Prompt: {record.get('prompt_used', 'N/A')[:100]}...")
                print(f"  Response: {record.get('raw_response', 'N/A')[:100]}...")
                print(f"  URLs: {len(record.get('extracted_urls', []))}")
                print(f"  Matches: {len(record.get('method1_matches', [])) + len(record.get('method2_matches', []))}")
                print()
        
        # Show matched URLs
        if stats['matched_urls']:
            print("🎯 MATCHED URLS:")
            print("-" * 60)
            for i, match in enumerate(stats['matched_urls'][:10]):  # Show first 10
                if isinstance(match, tuple):
                    method, url = match
                    print(f"  {i+1}. {method} {url}")
                else:
                    print(f"  {i+1}. {match}")
            if len(stats['matched_urls']) > 10:
                print(f"  ... and {len(stats['matched_urls']) - 10} more")
            print()
    
    def monitor_loop(self, refresh_interval=5):
        """Main monitoring loop"""
        while self.running:
            try:
                self.clear_screen()
                self.print_header()
                
                # Detect test folders
                test_folders = self.detect_test_folders()
                
                # Reset stats
                self.model_stats.clear()
                self.website_stats.clear()
                
                # Analyze each folder
                for folder in test_folders:
                    stats = self.analyze_test_folder(folder)
                    self.update_model_stats(stats)
                    self.update_website_stats(stats)
                
                # Print summaries
                self.print_model_summary()
                self.print_website_summary()
                self.print_recent_activity(test_folders)
                
                # Print total statistics
                total_tests = sum(stats['total_tests'] for stats in self.model_stats.values())
                total_urls = sum(stats['total_urls'] for stats in self.model_stats.values())
                total_matches = sum(stats['total_matches'] for stats in self.model_stats.values())
                total_time = sum(stats['total_time'] for stats in self.model_stats.values())
                
                print("📈 OVERALL STATISTICS")
                print("-" * 80)
                print(f"Total Tests: {total_tests}")
                print(f"Total URLs Generated: {total_urls}")
                print(f"Total Matches Found: {total_matches}")
                print(f"Overall Accuracy: {(total_matches/total_urls*100) if total_urls > 0 else 0:.1f}%")
                print(f"Total Time: {total_time:.1f}s")
                print(f"Active Models: {len(self.model_stats)}")
                print(f"Active Websites: {len(self.website_stats)}")
                print()
                
                print("💡 Commands:")
                print("  Press 'q' to quit")
                print("  Press 'd <folder_name>' to show detailed info")
                print("  Press 'r' to refresh immediately")
                print("  Auto-refresh every 5 seconds...")
                
                # Wait for user input or timeout
                if self.wait_for_input(refresh_interval):
                    break
                    
            except KeyboardInterrupt:
                print("\n🛑 Monitoring stopped by user")
                break
            except Exception as e:
                print(f"\n❌ Error in monitoring: {e}")
                time.sleep(1)
    
    def wait_for_input(self, timeout):
        """Wait for user input with timeout"""
        import select
        if os.name == 'nt':
            import msvcrt
        
        if os.name == 'nt':  # Windows
            start_time = time.time()
            while time.time() - start_time < timeout:
                if msvcrt.kbhit():
                    key = msvcrt.getch().decode('utf-8').lower()
                    if key == 'q':
                        return True
                    elif key == 'r':
                        return False
                    elif key == 'd':
                        # Get folder name input
                        folder_name = input("Enter folder name: ").strip()
                        if folder_name:
                            folder_path = self.output_dir / folder_name
                            if folder_path.exists():
                                self.clear_screen()
                                self.print_detailed_process_info(folder_path)
                                input("Press Enter to continue...")
                time.sleep(0.1)
        else:  # Unix/Linux
            try:
                import select
                if select.select([sys.stdin], [], [], timeout)[0]:
                    line = sys.stdin.readline().strip().lower()
                    if line == 'q':
                        return True
                    elif line == 'r':
                        return False
                    elif line.startswith('d '):
                        folder_name = line[2:].strip()
                        if folder_name:
                            folder_path = self.output_dir / folder_name
                            if folder_path.exists():
                                self.clear_screen()
                                self.print_detailed_process_info(folder_path)
                                input("Press Enter to continue...")
            except:
                pass
        
        return False
    
    def stop(self):
        """Stop the monitoring"""
        self.running = False

def main():
    """Main function"""
    print("🔍 Starting Validation Output Monitor...")
    
    # Check if validation_output directory exists
    output_dir = "validation_output"
    if not Path(output_dir).exists():
        print(f"❌ Error: {output_dir} directory not found!")
        print("Please run this script from the directory containing the validation_output folder.")
        return
    
    # Create and start monitor
    monitor = ValidationOutputMonitor(output_dir)
    
    try:
        monitor.monitor_loop()
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")
    finally:
        monitor.stop()
        print("👋 Monitor stopped")

if __name__ == "__main__":
    main() 