# If you don't have rich, install it with: pip install rich
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, SpinnerColumn
from rich.table import Table
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from multiprocessing import Manager
import threading
import time

class ProgressBarManager:
    def __init__(self, total_jobs, description="Processing", run_info=None):
        self.manager = Manager()
        self.status = self.manager.dict(running=0, done=0, total=total_jobs, current_task="")
        if run_info:
            self.status.update(run_info)
        self._stop_event = threading.Event()
        self._thread = None
        self.description = description

    def start(self):
        self._thread = threading.Thread(target=self._run_progress_bar, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    def _run_progress_bar(self):
        # Determine if we should show run counter
        show_run_counter = "run_done" in self.status and self.status.get("total_runs", 0) > 1
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            "•",
            TextColumn("Done: {task.fields[done]}/{task.total}"),
            "•",
            TextColumn("Running: {task.fields[running]}"),
            "•",
            TextColumn("Run: {task.fields[run_done]}/{task.fields[total_runs]}" if show_run_counter else ""),
            "•",
            TextColumn("{task.fields[current_task]}"),
            TimeElapsedColumn(),
            refresh_per_second=4,  # Reduced refresh rate to reduce console spam
        ) as progress:
            # Prepare task fields
            task_fields = {
                'running': 0, 
                'done': 0, 
                'current_task': ""
            }
            if "run_done" in self.status:
                task_fields.update({
                    'run_done': self.status.get('run_done', 0),
                    'total_runs': self.status.get('total_runs', 1)
                })
            
            task = progress.add_task(self.description, total=self.status['total'], **task_fields)
            while not self._stop_event.is_set() and self.status['done'] < self.status['total']:
                # Update task fields
                update_fields = {
                    'completed': self.status['done'], 
                    'running': self.status['running'], 
                    'done': self.status['done'], 
                    'current_task': self.status['current_task']
                }
                if "run_done" in self.status:
                    update_fields.update({
                        'run_done': self.status.get('run_done', 0),
                        'total_runs': self.status.get('total_runs', 1)
                    })
                
                progress.update(task, **update_fields)
                time.sleep(0.25)  # Increased sleep time to reduce CPU usage
            # Final update
            update_fields = {
                'completed': self.status['done'], 
                'running': self.status['running'], 
                'done': self.status['done'], 
                'current_task': self.status['current_task']
            }
            if "run_done" in self.status:
                update_fields.update({
                    'run_done': self.status.get('run_done', 0),
                    'total_runs': self.status.get('total_runs', 1)
                })
            progress.update(task, **update_fields)

    def update_running(self, delta):
        self.status['running'] += delta

    def update_done(self, delta=1):
        self.status['done'] += delta
        self.status['running'] = max(0, self.status['running'] - delta)

    def update_current_task(self, task_description):
        self.status['current_task'] = task_description

    def update_progress_info(self, current_task="", running=None, done=None):
        """Update multiple progress fields at once"""
        if current_task:
            self.status['current_task'] = current_task
        if running is not None:
            self.status['running'] = running
        if done is not None:
            self.status['done'] = done
    
    def update_run_done(self, delta=1):
        """Update run counter"""
        if 'run_done' in self.status:
            self.status['run_done'] += delta
    
    def set_run_info(self, run_done=0, total_runs=1):
        """Set run information"""
        self.status['run_done'] = run_done
        self.status['total_runs'] = total_runs

    def get_status(self):
        return dict(self.status)


class HierarchicalProgressBarManager:
    """Enhanced progress bar manager for hierarchical progress tracking"""
    
    def __init__(self, total_runs=1, total_models=1, total_websites=1):
        self.manager = Manager()
        self.status = self.manager.dict(
            runs_running=0, runs_done=0, total_runs=total_runs,
            models_running=0, models_done=0, total_models=total_models,
            websites_running=0, websites_done=0, total_websites=total_websites,
            current_run=0, current_model=0, current_website=0
        )
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run_hierarchical_progress_bar, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    def _run_hierarchical_progress_bar(self):
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            "•",
            TextColumn("Runs: {task.fields[runs_done]}/{task.fields[total_runs]}"),
            "•",
            TextColumn("Models: {task.fields[models_done]}/{task.fields[total_models]}"),
            "•",
            TextColumn("Websites: {task.fields[websites_done]}/{task.fields[total_websites]}"),
            TimeElapsedColumn(),
            refresh_per_second=10,
        ) as progress:
            # Calculate total jobs for overall progress
            total_jobs = self.status['total_runs'] * self.status['total_models'] * self.status['total_websites']
            completed_jobs = (self.status['runs_done'] * self.status['total_models'] * self.status['total_websites'] +
                            self.status['models_done'] * self.status['total_websites'] +
                            self.status['websites_done'])
            
            task = progress.add_task(
                "Hierarchical Processing", 
                total=total_jobs, 
                runs_done=self.status['runs_done'],
                total_runs=self.status['total_runs'],
                models_done=self.status['models_done'],
                total_models=self.status['total_models'],
                websites_done=self.status['websites_done'],
                total_websites=self.status['total_websites']
            )
            
            while not self._stop_event.is_set() and completed_jobs < total_jobs:
                # Recalculate completed jobs
                completed_jobs = (self.status['runs_done'] * self.status['total_models'] * self.status['total_websites'] +
                                self.status['models_done'] * self.status['total_websites'] +
                                self.status['websites_done'])
                
                progress.update(
                    task, 
                    completed=completed_jobs,
                    runs_done=self.status['runs_done'],
                    models_done=self.status['models_done'],
                    websites_done=self.status['websites_done']
                )
                time.sleep(0.1)
            
            # Final update
            completed_jobs = (self.status['runs_done'] * self.status['total_models'] * self.status['total_websites'] +
                            self.status['models_done'] * self.status['total_websites'] +
                            self.status['websites_done'])
            progress.update(
                task, 
                completed=completed_jobs,
                runs_done=self.status['runs_done'],
                models_done=self.status['models_done'],
                websites_done=self.status['websites_done']
            )

    def update_run_start(self):
        self.status['runs_running'] += 1
        self.status['current_run'] += 1

    def update_run_done(self):
        self.status['runs_done'] += 1
        self.status['runs_running'] = max(0, self.status['runs_running'] - 1)

    def update_model_start(self):
        self.status['models_running'] += 1
        self.status['current_model'] += 1

    def update_model_done(self):
        self.status['models_done'] += 1
        self.status['models_running'] = max(0, self.status['models_running'] - 1)

    def update_website_start(self):
        self.status['websites_running'] += 1
        self.status['current_website'] += 1

    def update_website_done(self):
        self.status['websites_done'] += 1
        self.status['websites_running'] = max(0, self.status['websites_running'] - 1)

    def get_status(self):
        return dict(self.status) 


class MultiRunProgressBarManager:
    """Enhanced progress bar manager for multiple runs with real-time table display"""
    
    def __init__(self, total_model_website_pairs, total_runs_per_pair=5):
        self.manager = Manager()
        self.status = self.manager.dict(
            total_pairs=total_model_website_pairs,
            total_runs_per_pair=total_runs_per_pair,
            completed_pairs=0,
            current_pair=0,
            current_run=0,
            running_pairs=0,
            pair_progress={}  # Track progress for each model-website pair
        )
        self._stop_event = threading.Event()
        self._thread = None
        self.console = Console()

    def start(self):
        self._thread = threading.Thread(target=self._run_multi_progress_bar, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    def _run_multi_progress_bar(self):
        with Live(self._create_progress_display(), refresh_per_second=4, console=self.console) as live:
            while not self._stop_event.is_set():
                live.update(self._create_progress_display())
                time.sleep(0.25)

    def _create_progress_display(self):
        # Calculate overall progress
        total_tests = self.status['total_pairs'] * self.status['total_runs_per_pair']
        completed_tests = sum(
            min(progress.get('completed_runs', 0), self.status['total_runs_per_pair'])
            for progress in self.status['pair_progress'].values()
        )
        
        # Create main progress bar
        progress_table = Table(title="🔄 Multiple Runs Progress", show_header=True, header_style="bold magenta")
        progress_table.add_column("Metric", style="cyan", width=20)
        progress_table.add_column("Value", style="green", width=15)
        progress_table.add_column("Progress", style="yellow", width=40)
        
        # Overall progress
        overall_percentage = (completed_tests / total_tests * 100) if total_tests > 0 else 0
        progress_bar = "█" * int(overall_percentage / 2) + "░" * (50 - int(overall_percentage / 2))
        
        progress_table.add_row(
            "Overall Progress",
            f"{completed_tests}/{total_tests}",
            f"[{overall_percentage:.1f}%] {progress_bar}"
        )
        
        # Model-website pairs progress
        active_pairs = len([p for p in self.status['pair_progress'].values() if p.get('is_active', False)])
        progress_table.add_row(
            "Active Pairs",
            f"{active_pairs}/{self.status['total_pairs']}",
            f"[{active_pairs/self.status['total_pairs']*100:.1f}%] {'🟢' * active_pairs}{'⚪' * (self.status['total_pairs'] - active_pairs)}"
        )
        
        # Completed pairs
        completed_pairs = len([p for p in self.status['pair_progress'].values() if p.get('completed_runs', 0) >= self.status['total_runs_per_pair']])
        progress_table.add_row(
            "Completed Pairs",
            f"{completed_pairs}/{self.status['total_pairs']}",
            f"[{completed_pairs/self.status['total_pairs']*100:.1f}%] {'✅' * completed_pairs}{'⏳' * (self.status['total_pairs'] - completed_pairs)}"
        )
        
        # Create detailed table for active pairs
        if self.status['pair_progress']:
            detail_table = Table(title="📊 Active Model-Website Pairs", show_header=True, header_style="bold blue")
            detail_table.add_column("Pair", style="cyan", width=30)
            detail_table.add_column("Current Run", style="green", width=15)
            detail_table.add_column("Progress", style="yellow", width=20)
            detail_table.add_column("Status", style="magenta", width=15)
            
            for pair_id, progress in self.status['pair_progress'].items():
                if progress.get('is_active', False) or progress.get('completed_runs', 0) < self.status['total_runs_per_pair']:
                    current_run = progress.get('current_run', 0)
                    completed_runs = progress.get('completed_runs', 0)
                    total_runs = self.status['total_runs_per_pair']
                    
                    # Create run progress bar
                    run_progress = "█" * completed_runs + "░" * (total_runs - completed_runs)
                    
                    status = "🔄 Running" if progress.get('is_active', False) else "⏸️ Paused"
                    if completed_runs >= total_runs:
                        status = "✅ Complete"
                    
                    detail_table.add_row(
                        pair_id,
                        f"{current_run}/{total_runs}",
                        f"[{completed_runs}/{total_runs}] {run_progress}",
                        status
                    )
            
            # Combine progress table and detail table
            from rich.layout import Layout
            layout = Layout()
            layout.split_column(
                Layout(Panel(progress_table, title="Overall Progress", border_style="blue")),
                Layout(Panel(detail_table, title="Active Pairs", border_style="green"))
            )
            return layout
        else:
            return Panel(
                progress_table,
                title="Multiple Runs Progress",
                border_style="blue"
            )

    def add_pair(self, pair_id, model_name, website_name):
        """Add a new model-website pair to track"""
        self.status['pair_progress'][pair_id] = {
            'model_name': model_name,
            'website_name': website_name,
            'current_run': 0,
            'completed_runs': 0,
            'is_active': False,
            'start_time': time.time()
        }

    def start_pair(self, pair_id):
        """Mark a pair as active"""
        if pair_id in self.status['pair_progress']:
            self.status['pair_progress'][pair_id]['is_active'] = True
            self.status['pair_progress'][pair_id]['current_run'] += 1

    def complete_run(self, pair_id):
        """Mark a run as completed for a pair"""
        if pair_id in self.status['pair_progress']:
            self.status['pair_progress'][pair_id]['completed_runs'] += 1
            self.status['pair_progress'][pair_id]['is_active'] = False

    def get_status(self):
        return dict(self.status) 