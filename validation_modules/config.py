#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration and Environment Setup Module

This module handles:
1. Environment checks (Docker, GPU availability)
2. Configuration constants
3. Logging setup
4. Output directory management
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

# Progress bar imports
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("⚠️  tqdm not available. Install with: pip install tqdm")
    print("   Progress bars will be disabled.")

# Configuration Constants
SUCCESS_FILES = [
    "adapter_model.safetensors",
    "pytorch_model.bin", 
    "adapter_model.bin",
    "model.safetensors"
]

# Default settings
DEFAULT_NUM_GENERATIONS = 50
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_WORKERS = 0  # Auto-detect
DEFAULT_NUM_RUNS_PER_WEBSITE = 5
DEFAULT_NUM_GENERATIONS_PER_LOOP = 10
DEFAULT_MAX_LOOPS_PER_WEBSITE = 10
DEFAULT_NUM_RUNS_PER_MODEL = 5

class ValidationConfig:
    """Configuration class for validation settings"""
    
    def __init__(self, output_dir: str = "output", spring_data_dir: str = "SpringVaildationSet/spring"):
        # Always use a single root output folder
        self.output_dir = Path("validation_output")
        self.output_dir.mkdir(exist_ok=True)
        self.spring_data_dir = Path(spring_data_dir)
        self.tqdm_available = TQDM_AVAILABLE
        
        # Results directory (same as output directory)
        self.results_dir = self.output_dir
        
        # Setup logging
        self.logger = self._setup_logging()
        
        # Log configuration
        self._log_configuration()
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        abs_output_dir = os.path.abspath(self.output_dir)
        log_file_path = os.path.join(abs_output_dir, 'distributed_spring_validation.log')
        
        # Configure logging to both console and file
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file_path, mode='w', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        logger = logging.getLogger(__name__)
        
        # Log file location information prominently
        print("=" * 80)
        print("📁 LOG FILE LOCATION")
        print("=" * 80)
        print(f"📂 Output Directory: {abs_output_dir}")
        print(f"📄 Main Log File: {log_file_path}")
        print(f"🔍 To monitor logs in real-time: tail -f {log_file_path}")
        print("=" * 80)
        
        logger.info(f"🚀 Starting distributed Spring validation")
        logger.info(f"📂 Output directory: {abs_output_dir}")
        logger.info(f"📄 Main log file: {log_file_path}")
        logger.info(f"🔍 Monitor logs: tail -f {log_file_path}")
        
        return logger
    
    def _log_configuration(self):
        """Log configuration details"""
        self.logger.info(f"📊 Results directory: {os.path.abspath(self.results_dir)}")
        self.logger.info(f"📈 Results will be saved to: {os.path.abspath(self.results_dir)}")
        self.logger.info(f"📄 Logs and JSON files will be in the same folder: {os.path.abspath(self.results_dir)}")
        self.logger.info(f"🎯 Progress bars: {'Enabled' if self.tqdm_available else 'Disabled'}")

def check_docker_environment() -> bool:
    """Check if running inside Docker and provide helpful guidance if not"""
    
    # Check if running inside Docker
    is_docker = False
    
    # Method 1: Check for .dockerenv file
    if os.path.exists('/.dockerenv'):
        is_docker = True
    
    # Method 2: Check cgroup for docker
    try:
        with open('/proc/1/cgroup', 'r') as f:
            if 'docker' in f.read():
                is_docker = True
    except:
        pass
    
    # Method 3: Check environment variables
    if 'DOCKER_CONTAINER' in os.environ or 'KUBERNETES_SERVICE_HOST' in os.environ:
        is_docker = True
    
    if not is_docker:
        logger = logging.getLogger(__name__)
        logger.error("❌ This script must be run inside Docker with GPU support!")
        logger.error("")
        logger.error("🚀 To run this script, use one of these commands:")
        logger.error("")
        logger.error("   # Your preferred Docker command:")
        logger.error("   sudo docker run --gpus all -it --rm -v $(pwd):/workspace my-ml-env python3 distributed_spring_validation.py")
        logger.error("")
        logger.error("   # Or, for an interactive shell:")
        logger.error("   sudo docker run --gpus all -it --rm -v $(pwd):/workspace my-ml-env bash")
        logger.error("   # Then inside the container:")
        logger.error("   python3 distributed_spring_validation.py")
        logger.error("")
        logger.error("   # For continuous validation:")
        logger.error("   ./run_distributed_validation_forever.sh")
        logger.error("")
        logger.error("   # For monitoring GPU usage:")
        logger.error("   ./monitor_gpu_usage.sh")
        logger.error("")
        logger.error("🧪 For testing:")
        logger.error("   python3 test_distributed_validation.py")
        logger.error("")
        sys.exit(1)
    
    logger = logging.getLogger(__name__)
    logger.info("✅ Running inside Docker environment")
    return True

def check_gpu_availability() -> int:
    """Check GPU availability and return number of GPUs"""
    import torch
    
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    logger = logging.getLogger(__name__)
    logger.info(f"Available GPUs: {num_gpus}")
    
    if num_gpus > 0:
        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            logger.info(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Log current GPU memory usage
        logger.info("Current GPU memory usage:")
        for i in range(num_gpus):
            torch.cuda.set_device(i)
            allocated = torch.cuda.memory_allocated(i) / 1e9
            cached = torch.cuda.memory_reserved(i) / 1e9
            logger.info(f"  GPU {i}: {allocated:.1f} GB allocated, {cached:.1f} GB cached")
    else:
        logger.error("❌ No GPUs detected! Make sure Docker has GPU access.")
        logger.error("   Use: docker run --gpus all ...")
        sys.exit(1)
    
    return num_gpus 