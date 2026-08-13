#!/usr/bin/env python3
"""
Distributed training script to run multiple models simultaneously across different GPUs.
This script will train 4 models in parallel, each on a different A100 GPU.
"""

import sys
import argparse
import subprocess
import multiprocessing as mp
import time
import json
import os
from datetime import datetime
import logging

# Check Python version requirement
if sys.version_info < (3, 9):
    print("❌ ERROR: This script requires Python 3.9 or higher")
    print(f"🐍 Current Python version: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    sys.exit(1)

print(f"✅ Running with Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configurations for distributed training
DISTRIBUTED_MODELS = {
    "phi3-mini": {
        "gpu_id": 0,
        "model_name": "microsoft/Phi-3-mini-4k-instruct",
        "max_length": 512,
        "batch_size": 4,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "trust_remote_code": True
    },
    "microsoft-phi2": {
        "gpu_id": 1,
        "model_name": "microsoft/phi-2",
        "max_length": 512,
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "trust_remote_code": True
    },
    "tinyllama": {
        "gpu_id": 2,
        "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "max_length": 512,
        "batch_size": 16,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    "qwen3-0.6b": {
        "gpu_id": 4,  # Using GPU 4 (A100) instead of GPU 3 (DGX Display)
        "model_name": "Qwen/Qwen3-0.6B",
        "max_length": 512,
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    }
}

def get_huggingface_token():
    """Get Hugging Face token from various sources"""
    # 1. Check environment variable
    token = os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    
    # 2. Check ~/.huggingface/token
    token_path1 = os.path.expanduser("~/.huggingface/token")
    if os.path.exists(token_path1):
        with open(token_path1, "r") as f:
            token = f.read().strip()
        if token:
            return token
    
    # 3. Check ~/.cache/huggingface/token
    token_path2 = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(token_path2):
        with open(token_path2, "r") as f:
            token = f.read().strip()
        if token:
            return token
    
    # 4. Check /home/kinseyng/.cache/huggingface/token (user-specific)
    token_path3 = "/home/kinseyng/.cache/huggingface/token"
    if os.path.exists(token_path3):
        with open(token_path3, "r") as f:
            token = f.read().strip()
        if token:
            return token
    
    return None

def check_huggingface_login():
    """Check and ensure Hugging Face login is working"""
    token = get_huggingface_token()
    
    if not token:
        print("❌ Hugging Face token not found.")
        print("🔑 Please run one of the following:")
        print("   - huggingface-cli login")
        print("   - Or set HUGGINGFACE_TOKEN environment variable")
        sys.exit(1)
    
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        user_info = api.whoami()
        print(f"✅ Successfully authenticated as: {user_info['name']}")
        return token
        
    except Exception as e:
        print(f"❌ Hugging Face token is invalid or expired: {e}")
        print("🔑 Please run: huggingface-cli login")
        sys.exit(1)

def train_single_model(model_name, config, seeddialog=False, data_dir="datasource"):
    """Train a single model on a specific GPU"""
    try:
        logger.info(f"🚀 Starting training for {model_name} on GPU {config['gpu_id']}")
        
        # Set CUDA device for this process
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config['gpu_id'])
        
        # Import training modules here to avoid conflicts
        import torch
        from transformers import (
            AutoModelForCausalLM, 
            AutoTokenizer, 
            TrainingArguments, 
            Trainer,
            BitsAndBytesConfig
        )
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
        from simple_data_loader import SimpleDialogDataLoader, SimpleDataCollator
        
        # Set device
        device = "cuda:0"  # Since we're using CUDA_VISIBLE_DEVICES, this will be the only visible GPU
        torch.cuda.set_device(device)
        
        # Load data
        data_loader = SimpleDialogDataLoader()
        
        # Check if we're using seeddialog mode
        if seeddialog:
            train_dataset, val_dataset, test_dataset, tokenizer = data_loader.load_seed_dialog_data(data_dir, config["model_name"])
            logger.info(f"📊 SeedDialog data loaded for {model_name} - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        else:
            train_dataset, val_dataset, test_dataset, tokenizer = data_loader.load_and_prepare_data(config["model_name"])
            logger.info(f"📊 Regular data loaded for {model_name} - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        # Load model
        model_kwargs = {
            "pretrained_model_name_or_path": config["model_name"],
            "torch_dtype": torch.float16,
            "device_map": {"": device}
        }
        
        # Add 4-bit quantization if specified
        if config.get("load_in_4bit", False):
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = quantization_config
        
        # Add authentication token
        token = get_huggingface_token()
        if token:
            model_kwargs["use_auth_token"] = token
        
        if config.get("trust_remote_code", False):
            model_kwargs["trust_remote_code"] = True
        
        model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        logger.info(f"✅ Model {model_name} loaded successfully on GPU {config['gpu_id']}")
        
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"]
        )
        
        if config.get("load_in_4bit", False):
            model = prepare_model_for_kbit_training(model)
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        
        # Create data collator
        data_collator = SimpleDataCollator(tokenizer, max_length=config["max_length"])
        
        # Training arguments
        output_dir = f"output/{model_name}_distributed_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=config["num_epochs"],
            per_device_train_batch_size=config["batch_size"],
            per_device_eval_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"],
            warmup_steps=100,
            logging_steps=50,
            eval_strategy="steps",
            eval_steps=500,
            save_steps=500,
            save_total_limit=4,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_pin_memory=True,
            dataloader_num_workers=2,  # Reduced for distributed training
            remove_unused_columns=False,
            report_to="tensorboard",
            dataloader_persistent_workers=True,
            bf16=True,
        )
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator
        )
        
        logger.info(f"🎯 Starting training for {model_name} on GPU {config['gpu_id']}")
        trainer.train()
        
        # Save final model
        trainer.save_model()
        logger.info(f"✅ Training completed for {model_name} on GPU {config['gpu_id']}")
        
        return {
            "model": model_name,
            "status": "completed",
            "gpu": config['gpu_id'],
            "output_dir": output_dir
        }
        
    except Exception as e:
        logger.error(f"❌ Error training {model_name} on GPU {config['gpu_id']}: {str(e)}")
        return {
            "model": model_name,
            "status": "failed",
            "error": str(e),
            "gpu": config['gpu_id']
        }

def main():
    """Main function to run distributed training"""
    parser = argparse.ArgumentParser(description="Distributed training for multiple models")
    parser.add_argument("--models", nargs="+", 
                       choices=list(DISTRIBUTED_MODELS.keys()),
                       default=list(DISTRIBUTED_MODELS.keys()),
                       help="Models to train (default: all)")
    parser.add_argument("--seeddialog", action="store_true",
                       help="Use seeddialog data format")
    parser.add_argument("--data_dir", type=str, default="datasource",
                       help="Data directory for seeddialog mode")
    args = parser.parse_args()
    
    # Check Hugging Face authentication
    check_huggingface_login()
    
    # Filter models based on arguments
    models_to_train = {name: config for name, config in DISTRIBUTED_MODELS.items() 
                      if name in args.models}
    
    print(f"🚀 Starting distributed training for {len(models_to_train)} models:")
    for model_name, config in models_to_train.items():
        print(f"   - {model_name} on GPU {config['gpu_id']}")
    
    # Create processes for each model
    processes = []
    results = []
    
    try:
        # Start training processes
        for model_name, config in models_to_train.items():
            logger.info(f"🔄 Starting process for {model_name} on GPU {config['gpu_id']}")
            
            # Create a process for each model
            process = mp.Process(
                target=train_single_model,
                args=(model_name, config, args.seeddialog, args.data_dir)
            )
            process.start()
            processes.append((model_name, process))
            
            # Small delay to avoid resource conflicts
            time.sleep(5)
        
        # Wait for all processes to complete
        logger.info("⏳ Waiting for all training processes to complete...")
        for model_name, process in processes:
            process.join()
            logger.info(f"✅ Process for {model_name} completed")
        
        # Collect results
        logger.info("📊 All training processes completed")
        
    except KeyboardInterrupt:
        logger.info("🛑 Interrupted by user, stopping all processes...")
        for model_name, process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        logger.info("🛑 All processes stopped")
    
    except Exception as e:
        logger.error(f"❌ Error in distributed training: {e}")
        # Stop all processes
        for model_name, process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    
    # Save training results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f"output/distributed_training_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "models_trained": list(models_to_train.keys()),
            "results": results
        }, f, indent=2)
    
    logger.info(f"📄 Training results saved to: {results_file}")

if __name__ == "__main__":
    main() 