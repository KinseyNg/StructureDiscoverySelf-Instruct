#!/usr/bin/env python3
"""
Main runner script for SLM fine-tuning pipeline
This script coordinates the entire training process including data loading, model training, and validation
"""

import os
import sys
import argparse
import logging
from datetime import datetime
import json
import GPUtil
import psutil
from typing import List, Optional

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_models import ModelTrainer
from model_configs import ModelConfigManager
from data_loader import DialogDataLoader
from validator import ModelValidator

# Setup logging
def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create handlers
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

def check_system_requirements():
    """Check system requirements before starting training"""
    logger = logging.getLogger(__name__)
    
    # Check GPU availability
    gpus = GPUtil.getGPUs()
    if not gpus:
        logger.error("No GPUs found! This training requires CUDA-enabled GPUs.")
        return False
    
    logger.info(f"Found {len(gpus)} GPU(s):")
    for i, gpu in enumerate(gpus):
        logger.info(f"  GPU {i}: {gpu.name} ({gpu.memoryTotal:.0f}MB total, {gpu.memoryFree:.0f}MB free)")
        
        # Check if it's an A100 (optional warning)
        if "A100" not in gpu.name:
            logger.warning(f"GPU {i} is not an A100. Performance may vary.")
    
    # Check memory
    memory = psutil.virtual_memory()
    memory_gb = memory.total / (1024**3)
    logger.info(f"System RAM: {memory_gb:.1f}GB total, {memory.available/(1024**3):.1f}GB available")
    
    if memory_gb < 32:
        logger.warning("Less than 32GB RAM available. Training may be slower.")
    
    # Check disk space
    disk = psutil.disk_usage('.')
    disk_gb = disk.free / (1024**3)
    logger.info(f"Available disk space: {disk_gb:.1f}GB")
    
    if disk_gb < 100:
        logger.warning("Less than 100GB disk space available. Models and logs require significant storage.")
    
    return True

def prepare_directories():
    """Create necessary directories"""
    directories = [
        "output",
        "logs",
        "checkpoints",
        "validation_results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    return directories

def print_training_plan(config_manager: ModelConfigManager, models: List[str]):
    """Print the training plan"""
    logger = logging.getLogger(__name__)
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING PLAN")
    logger.info("="*60)
    
    for model_name in models:
        config = config_manager.get_config(model_name)
        logger.info(f"\n{model_name.upper()}:")
        logger.info(f"  Model ID: {config.model_id}")
        logger.info(f"  Batch Size: {config.batch_size}")
        logger.info(f"  Learning Rate: {config.learning_rate}")
        logger.info(f"  Epochs: {config.num_epochs}")
        logger.info(f"  LoRA: {'Yes' if config.use_lora else 'No'}")
        logger.info(f"  Quantization: {'4-bit' if config.load_in_4bit else '8-bit' if config.load_in_8bit else 'None'}")
    
    logger.info("="*60)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Fine-tune Small Language Models on Dialog Data")
    parser.add_argument("--models", nargs="+", default=None,
                      help="Specific models to train (default: all)")
    parser.add_argument("--data-dir", default="datasource",
                      help="Directory containing dialog data JSON files")
    parser.add_argument("--output-dir", default="output",
                      help="Directory to save trained models")
    parser.add_argument("--log-level", default="INFO",
                      choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                      help="Logging level")
    parser.add_argument("--max-workers", type=int, default=4,
                      help="Maximum number of parallel training workers")
    parser.add_argument("--dry-run", action="store_true",
                      help="Show training plan without executing")
    parser.add_argument("--validate-only", action="store_true",
                      help="Only run validation on existing models")
    parser.add_argument("--skip-validation", action="store_true",
                      help="Skip validation after training")
    
    args = parser.parse_args()
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"logs/training_{timestamp}.log"
    setup_logging(args.log_level, log_file)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting SLM Fine-tuning Pipeline")
    logger.info(f"Command line arguments: {vars(args)}")
    
    # Check system requirements
    if not check_system_requirements():
        logger.error("System requirements not met. Exiting.")
        return 1
    
    # Prepare directories
    directories = prepare_directories()
    logger.info(f"Created directories: {directories}")
    
    # Initialize components
    config_manager = ModelConfigManager()
    data_loader = DialogDataLoader(args.data_dir)
    
    # Determine models to train
    if args.models:
        models_to_train = []
        available_models = config_manager.get_all_models()
        for model in args.models:
            if model in available_models:
                models_to_train.append(model)
            else:
                logger.warning(f"Model '{model}' not found. Available models: {available_models}")
        
        if not models_to_train:
            logger.error("No valid models specified.")
            return 1
    else:
        models_to_train = config_manager.get_all_models()
    
    # Print training plan
    print_training_plan(config_manager, models_to_train)
    
    # Dry run check
    if args.dry_run:
        logger.info("Dry run completed. No training executed.")
        return 0
    
    # Validation only mode
    if args.validate_only:
        logger.info("Running validation only")
        validator = ModelValidator()
        
        # Look for existing models in output directory
        model_dirs = []
        if os.path.exists(args.output_dir):
            for item in os.listdir(args.output_dir):
                item_path = os.path.join(args.output_dir, item)
                if os.path.isdir(item_path) and "final_model" in os.listdir(item_path):
                    model_dirs.append(item_path)
        
        if not model_dirs:
            logger.error("No trained models found for validation.")
            return 1
        
        logger.info(f"Found {len(model_dirs)} models for validation")
        
        # Load test data
        _, _, test_dataset, _ = data_loader.load_and_prepare_data("gpt2")  # Use gpt2 tokenizer as default
        
        # Validate each model
        validation_results = {}
        for model_dir in model_dirs:
            model_name = os.path.basename(model_dir)
            logger.info(f"Validating {model_name}")
            
            try:
                final_model_path = os.path.join(model_dir, "final_model")
                results = validate_saved_model(final_model_path, test_dataset)
                validation_results[model_name] = results
                
                # Save individual validation results
                validation_file = os.path.join(model_dir, "validation_results.json")
                with open(validation_file, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                
            except Exception as e:
                logger.error(f"Error validating {model_name}: {e}")
                validation_results[model_name] = {"error": str(e)}
        
        # Save combined validation results
        combined_results_file = f"validation_results/validation_summary_{timestamp}.json"
        with open(combined_results_file, 'w') as f:
            json.dump(validation_results, f, indent=2, default=str)
        
        logger.info(f"Validation completed. Results saved to {combined_results_file}")
        return 0
    
    # Check data availability
    try:
        # Quick data check
        sample_data = data_loader.load_json_files()[:10]  # Load first 10 files
        if not sample_data:
            logger.error(f"No data found in {args.data_dir}")
            return 1
        logger.info("Data check passed")
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return 1
    
    # Initialize trainer
    trainer = ModelTrainer(args.output_dir, args.data_dir)
    
    # Start training
    logger.info(f"Starting training for {len(models_to_train)} models")
    start_time = datetime.now()
    
    try:
        results = trainer.train_models_parallel(models_to_train, args.max_workers)
        
        # Generate summary report
        summary = trainer.generate_summary_report(results)
        
        # Print results
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        logger.info("\n" + "="*60)
        logger.info("TRAINING RESULTS")
        logger.info("="*60)
        logger.info(f"Total training time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")
        logger.info(f"Models completed successfully: {summary['successful_models']}/{summary['total_models']}")
        logger.info(f"Success rate: {summary['successful_models']/summary['total_models']*100:.1f}%")
        
        # List successful models
        successful_models = [r for r in results if r.get("success", False)]
        if successful_models:
            logger.info("\nSuccessful models:")
            for result in successful_models:
                model_name = result["model_name"]
                training_time = result["training_time_seconds"]
                model_path = result["model_path"]
                logger.info(f"  {model_name}: {training_time:.1f}s -> {model_path}")
        
        # List failed models
        failed_models = [r for r in results if not r.get("success", False)]
        if failed_models:
            logger.warning("\nFailed models:")
            for result in failed_models:
                model_name = result["model_name"]
                error = result.get("error", "Unknown error")
                logger.warning(f"  {model_name}: {error}")
        
        logger.info("="*60)
        
        # Run validation if not skipped
        if not args.skip_validation and successful_models:
            logger.info("Starting post-training validation")
            
            # This would be implemented if we want to run validation immediately after training
            # For now, users can run with --validate-only flag separately
            logger.info("Use --validate-only flag to run validation on trained models")
        
        return 0 if summary['successful_models'] > 0 else 1
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 