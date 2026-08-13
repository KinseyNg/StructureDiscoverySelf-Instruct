#!/usr/bin/env python3
"""
Comprehensive monitoring script for distributed Spring validation.
Shows current running status, timers, progress, and detailed information.
"""

import os
import json
import time
import psutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
import glob

class ValidationMonitor:
    def __init__(self):
        self.process_name = "distributed_spring_validation.py"
        self.log_pattern = "validation_output_*"
        
    def get_running_processes(self):
        """Get all running validation processes"""
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'cpu_percent', 'memory_percent', 'create_time']):
            try:
                if self.process_name in ' '.join(proc.info['cmdline'] or []):
                    processes.append(proc.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return processes
    
    def get_latest_log_dir(self):
        """Get the most recent validation output directory"""
        log_dirs = glob.glob(self.log_pattern)
        if not log_dirs:
            return None
        return max(log_dirs, key=os.path.getctime)
    
    def get_log_file_path(self, log_dir):
        """Get the main log file path"""
        if not log_dir:
            return None
        log_file = os.path.join(log_dir, "distributed_spring_validation.log")
        return log_file if os.path.exists(log_file) else None
    
    def get_log_stats(self, log_file):
        """Get statistics about the log file"""
        if not log_file or not os.path.exists(log_file):
            return None
        
        try:
            stat = os.stat(log_file)
            return {
                'size_mb': stat.st_size / (1024 * 1024),
                'modified': datetime.fromtimestamp(stat.st_mtime),
                'created': datetime.fromtimestamp(stat.st_ctime)
            }
        except:
            return None
    
    def get_recent_log_entries(self, log_file, lines=20):
        """Get recent log entries"""
        if not log_file or not os.path.exists(log_file):
            return []
        
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                lines_list = f.readlines()
                return lines_list[-lines:] if lines_list else []
        except:
            return []
    
    def analyze_log_content(self, log_entries):
        """Analyze log content for key information"""
        analysis = {
            'models_loading': 0,
            'models_loaded': 0,
            'tasks_started': 0,
            'tasks_completed': 0,
            'errors': 0,
            'last_activity': None,
            'current_phase': 'Unknown'
        }
        
        for line in log_entries:
            line = line.strip()
            if not line:
                continue
            
            # Extract timestamp
            if ' - INFO - ' in line or ' - ERROR - ' in line:
                try:
                    timestamp_str = line.split(' - ')[0]
                    analysis['last_activity'] = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S,%f')
                except:
                    pass
            
            # Count different activities
            if 'Loading model' in line:
                analysis['models_loading'] += 1
            elif 'compiled on GPU' in line:
                analysis['models_loaded'] += 1
            elif '🚀 GPU' in line and 'Starting task' in line:
                analysis['tasks_started'] += 1
            elif '✅ GPU' in line and 'Generated' in line:
                analysis['tasks_completed'] += 1
            elif 'ERROR' in line:
                analysis['errors'] += 1
        
        # Determine current phase
        if analysis['tasks_completed'] > 0:
            analysis['current_phase'] = 'Processing Tasks'
        elif analysis['tasks_started'] > 0:
            analysis['current_phase'] = 'Starting Tasks'
        elif analysis['models_loaded'] > 0:
            analysis['current_phase'] = 'Loading Models'
        elif analysis['models_loading'] > 0:
            analysis['current_phase'] = 'Initializing Models'
        else:
            analysis['current_phase'] = 'Starting Up'
        
        return analysis
    
    def get_json_files_status(self, log_dir):
        """Check for JSON files in the output directory"""
        if not log_dir or not os.path.exists(log_dir):
            return {'total_files': 0, 'folders': [], 'latest_files': []}
        
        json_files = []
        folders = []
        
        # Check for website-model folders
        for item in os.listdir(log_dir):
            item_path = os.path.join(log_dir, item)
            if os.path.isdir(item_path) and '_' in item:
                folders.append(item)
                # Count JSON files in this folder
                folder_json_files = glob.glob(os.path.join(item_path, "*.json"))
                json_files.extend(folder_json_files)
        
        # Get latest JSON files
        latest_files = sorted(json_files, key=os.path.getmtime, reverse=True)[:5]
        latest_files_info = []
        for file_path in latest_files:
            try:
                stat = os.stat(file_path)
                latest_files_info.append({
                    'name': os.path.basename(file_path),
                    'folder': os.path.basename(os.path.dirname(file_path)),
                    'size_kb': stat.st_size / 1024,
                    'modified': datetime.fromtimestamp(stat.st_mtime)
                })
            except:
                continue
        
        return {
            'total_files': len(json_files),
            'folders': folders,
            'latest_files': latest_files_info
        }
    
    def get_gpu_usage(self):
        """Get GPU usage information"""
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], 
                                  capture_output=True, text=True, timeout=10)
            gpu_info = []
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    parts = line.split(', ')
                    if len(parts) >= 5:
                        gpu_info.append({
                            'id': parts[0],
                            'name': parts[1],
                            'utilization': parts[2],
                            'memory_used_mb': parts[3],
                            'memory_total_mb': parts[4]
                        })
            return gpu_info
        except:
            return []
    
    def format_duration(self, seconds):
        """Format duration in human readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds // 60
            seconds = seconds % 60
            return f"{int(minutes)}m {int(seconds)}s"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            return f"{int(hours)}h {int(minutes)}m"
    
    def monitor(self):
        """Main monitoring function"""
        print("🔍 COMPREHENSIVE VALIDATION MONITOR")
        print("=" * 80)
        
        # Get running processes
        processes = self.get_running_processes()
        print(f"📊 RUNNING PROCESSES: {len(processes)}")
        print("-" * 40)
        
        if not processes:
            print("❌ No validation processes found running")
            return
        
        for proc in processes:
            runtime = time.time() - proc['create_time']
            print(f"🖥️  PID: {proc['pid']}")
            print(f"   ⏱️  Runtime: {self.format_duration(runtime)}")
            print(f"   🖥️  CPU: {proc['cpu_percent']:.1f}%")
            print(f"   💾 Memory: {proc['memory_percent']:.1f}%")
            print(f"   🚀 Started: {datetime.fromtimestamp(proc['create_time']).strftime('%Y-%m-%d %H:%M:%S')}")
            print()
        
        # Get latest log directory
        log_dir = self.get_latest_log_dir()
        print(f"📁 LATEST LOG DIRECTORY: {log_dir}")
        print("-" * 40)
        
        if log_dir:
            log_file = self.get_log_file_path(log_dir)
            log_stats = self.get_log_stats(log_file)
            
            if log_stats:
                print(f"📄 Log file: {log_file}")
                print(f"📊 Size: {log_stats['size_mb']:.1f} MB")
                print(f"🕒 Created: {log_stats['created'].strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"📝 Modified: {log_stats['modified'].strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Get recent log entries
                recent_entries = self.get_recent_log_entries(log_file, 30)
                analysis = self.analyze_log_content(recent_entries)
                
                print(f"\n📈 LOG ANALYSIS:")
                print(f"   🎯 Current Phase: {analysis['current_phase']}")
                print(f"   🔄 Models Loading: {analysis['models_loading']}")
                print(f"   ✅ Models Loaded: {analysis['models_loaded']}")
                print(f"   🚀 Tasks Started: {analysis['tasks_started']}")
                print(f"   ✅ Tasks Completed: {analysis['tasks_completed']}")
                print(f"   ❌ Errors: {analysis['errors']}")
                
                if analysis['last_activity']:
                    time_since_activity = time.time() - analysis['last_activity'].timestamp()
                    print(f"   ⏰ Last Activity: {analysis['last_activity'].strftime('%H:%M:%S')} ({self.format_duration(time_since_activity)} ago)")
                
                # Show recent log entries
                print(f"\n📝 RECENT LOG ENTRIES (last 10):")
                print("-" * 40)
                for entry in recent_entries[-10:]:
                    entry = entry.strip()
                    if entry:
                        # Highlight important entries
                        if '🚀' in entry or '✅' in entry or '❌' in entry:
                            print(f"🔴 {entry}")
                        elif 'Loading model' in entry or 'compiled on GPU' in entry:
                            print(f"🟡 {entry}")
                        else:
                            print(f"   {entry}")
                
                # Check JSON files
                json_status = self.get_json_files_status(log_dir)
                print(f"\n📄 JSON FILES STATUS:")
                print(f"   📊 Total JSON files: {json_status['total_files']}")
                print(f"   📁 Website-model folders: {len(json_status['folders'])}")
                
                if json_status['folders']:
                    print(f"   📂 Folders: {', '.join(json_status['folders'][:5])}")
                    if len(json_status['folders']) > 5:
                        print(f"      ... and {len(json_status['folders']) - 5} more")
                
                if json_status['latest_files']:
                    print(f"   📄 Latest files:")
                    for file_info in json_status['latest_files']:
                        time_ago = time.time() - file_info['modified'].timestamp()
                        print(f"      {file_info['name']} ({file_info['folder']}) - {file_info['size_kb']:.1f}KB - {self.format_duration(time_ago)} ago")
        
        # Get GPU usage
        gpu_info = self.get_gpu_usage()
        if gpu_info:
            print(f"\n🖥️  GPU USAGE:")
            print("-" * 40)
            for gpu in gpu_info:
                memory_used_pct = (int(gpu['memory_used_mb']) / int(gpu['memory_total_mb'])) * 100
                print(f"   GPU {gpu['id']}: {gpu['name']}")
                print(f"      🖥️  Utilization: {gpu['utilization']}%")
                print(f"      💾 Memory: {gpu['memory_used_mb']}/{gpu['memory_total_mb']} MB ({memory_used_pct:.1f}%)")
        
        print(f"\n⏰ MONITOR TIME: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

def main():
    monitor = ValidationMonitor()
    
    try:
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            monitor.monitor()
            print(f"\n🔄 Refreshing in 10 seconds... (Press Ctrl+C to stop)")
            time.sleep(10)
    except KeyboardInterrupt:
        print(f"\n👋 Monitoring stopped at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main() 