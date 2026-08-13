#!/usr/bin/env python3
"""
Main training script for fine-tuning language models on dialog data.
This script uses a simplified, reliable approach with proper data handling.
"""

import sys
import argparse
import subprocess

# Check Python version requirement
if sys.version_info < (3, 9):
    print("❌ ERROR: This script requires Python 3.9 or higher")
    print(f"🐍 Current Python version: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    print("🔧 Please upgrade to Python 3.9 or higher")
    print("💡 Or use a newer Python interpreter")
    sys.exit(1)

print(f"✅ Running with Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

import os

# Set environment variables to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import torch
import logging
from datetime import datetime
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from simple_data_loader import SimpleDialogDataLoader, SimpleDataCollator
import multiprocessing as mp
import sys
from huggingface_hub import login, HfApi

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configurations
MODEL_CONFIGS = {
    "distilgpt2": {
        "model_name": "distilgpt2",
        "max_length": 512,
        "batch_size": 16,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "target_modules": ["c_attn", "c_proj"]
    },
    "gpt2": {
        "model_name": "gpt2",
        "max_length": 512,
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "target_modules": ["c_attn", "c_proj"]
    },
    "qwen3-0.6b": {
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
    },
    "qwen3-4b": {
        "model_name": "Qwen/Qwen3-4B",
        "max_length": 512,
        "batch_size": 2,
        "gradient_accumulation_steps": 16,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    "qwen3-32b": {
        "model_name": "Qwen/Qwen3-32B",
        "max_length": 512,
        "batch_size": 2,  # Increased from 1 to 2 for better GPU utilization
        "gradient_accumulation_steps": 16,  # Reduced from 32 to 16 to maintain same effective batch size
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    "falcon-7b": {
        "model_name": "tiiuae/falcon-7b",
        "max_length": 512,
        "batch_size": 8,  # Increased from 2 to 8 for faster training
        "gradient_accumulation_steps": 32,  # Increased from 16 to 32 for larger effective batch size
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": True,
        "target_modules": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    },
    "deepseek-moe": {
        "model_name": "deepseek-ai/deepseek-moe-16b-base",
        "max_length": 512,
        "batch_size": 1,
        "gradient_accumulation_steps": 32,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": True,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "trust_remote_code": True
    },
    "qwen3-14b": {
        "model_name": "Qwen/Qwen3-14B",
        "max_length": 512,
        "batch_size": 2,
        "gradient_accumulation_steps": 16,
        "learning_rate": 5e-5,
        "num_epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "load_in_4bit": False,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    "phi3-mini": {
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
    "gemma-2b": {
        "model_name": "google/gemma-2b-it",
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
    },
    "microsoft-phi2": {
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
        print("   - Or use: from huggingface_hub import login; login()")
        sys.exit(1)
    
    try:
        # Set the token for huggingface_hub
        os.environ["HUGGINGFACE_TOKEN"] = token
        
        # Test the token by trying to get user info
        api = HfApi(token=token)
        user_info = api.whoami()
        print(f"✅ Successfully authenticated as: {user_info['name']}")
        return token
        
    except Exception as e:
        print(f"❌ Hugging Face token is invalid or expired: {e}")
        print("🔑 Please run: huggingface-cli login")
        sys.exit(1)

def get_free_gpu(min_free_mem_gb=10):
    """
    Returns the index of the first GPU with at least min_free_mem_gb free (in GB).
    If none found, returns None.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,nounits,noheader"],
            stdout=subprocess.PIPE, encoding="utf-8"
        )
        mem_free = [int(x) for x in result.stdout.strip().split("\n")]
        for idx, free in enumerate(mem_free):
            if free >= min_free_mem_gb * 1024:  # Convert GB to MB
                return idx
        return None
    except Exception as e:
        print(f"Error checking GPU memory: {e}")
        return None

def train_model(model_name, gpu_id, config):
    """Train a single model on a specific GPU or all GPUs"""
    try:
        logger.info(f"Training {model_name} on GPU {gpu_id}")
        
        # Handle multi-GPU training for large models
        if gpu_id == "all":
            # Use all available A100 GPUs (0,1,2,3) - exclude GPU 4 (DGX Display)
            available_gpus = "0,1,2,3"
            os.environ["CUDA_VISIBLE_DEVICES"] = available_gpus
            logger.info(f"Using all A100 GPUs: {available_gpus}")
            device = "cuda"
        else:
            # Set device - exclude GPU 4 (DGX Display) only
            if gpu_id == 4:
                logger.error(f"Cannot use GPU {gpu_id} (DGX Display)")
                return {"model": model_name, "status": "failed", "error": f"GPU {gpu_id} is DGX Display", "gpu": gpu_id}
            
            # Set CUDA_VISIBLE_DEVICES to only show the specific GPU we want to use
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            
            # Now set the device to 0 since it's the only visible GPU
            device = "cuda:0"
            torch.cuda.set_device(device)
        
        # Load data using the simple data loader
        try:
            data_loader = SimpleDialogDataLoader()
            train_dataset, val_dataset, test_dataset, tokenizer = data_loader.load_and_prepare_data(config["model_name"])
            logger.info(f"Data loaded - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        except Exception as e:
            logger.error(f"❌ Failed to load data for {model_name}: {str(e)}")
            return {"model": model_name, "status": "failed", "error": f"Data loading failed: {str(e)}", "gpu": gpu_id}
        
        # Load model with quantization if specified
        try:
            model_kwargs = {
                "pretrained_model_name_or_path": config["model_name"],
                "torch_dtype": torch.float16,
            }
            
            # For multi-GPU setup, use device_map="auto" to distribute across GPUs
            if gpu_id == "all":
                model_kwargs["device_map"] = "auto"
                logger.info("Using device_map='auto' for multi-GPU model distribution")
            else:
                model_kwargs["device_map"] = {"": device}
            
            # Add 4-bit quantization for large models
            if config.get("load_in_4bit", False):
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["quantization_config"] = quantization_config
            
            # Always use the token if available
            token = get_huggingface_token()
            if token:
                model_kwargs["use_auth_token"] = token
                # Also set environment variable for huggingface_hub
                os.environ["HUGGINGFACE_TOKEN"] = token
            
            if config.get("trust_remote_code", False):
                model_kwargs["trust_remote_code"] = True
            
            model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
            logger.info(f"✅ Model {model_name} loaded successfully")
            
        except Exception as e:
            error_msg = str(e)
            
            # Check for specific error types and provide helpful messages
            if "gated repo" in error_msg or "restricted" in error_msg or "not in the authorized list" in error_msg:
                logger.error(f"❌ Failed to load model {model_name}: Access denied")
                logger.error(f"🔒 This model requires special access. Please visit:")
                logger.error(f"   https://huggingface.co/{config['model_name']}")
                logger.error(f"   and request access from the model owner.")
                logger.error(f"🔑 Make sure you're logged in with: huggingface-cli login")
                
            elif "not a valid model identifier" in error_msg:
                logger.error(f"❌ Failed to load model {model_name}: Invalid model name")
                logger.error(f"🔍 Please check if '{config['model_name']}' exists on Hugging Face")
                logger.error(f"   Visit: https://huggingface.co/{config['model_name']}")
                
            elif "permission" in error_msg or "token" in error_msg:
                logger.error(f"❌ Failed to load model {model_name}: Authentication issue")
                logger.error(f"🔑 Please run: huggingface-cli login")
                logger.error(f"   Or use: from huggingface_hub import login; login()")
                
            else:
                logger.error(f"❌ Failed to load model {model_name}: {error_msg}")
                
            return {"model": model_name, "status": "failed", "error": f"Model loading failed: {error_msg}", "gpu": gpu_id}
        
        # Configure LoRA
        try:
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config["lora_r"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"],
                target_modules=config["target_modules"]
            )
            
            # Prepare model for k-bit training if using quantization
            if config.get("load_in_4bit", False):
                model = prepare_model_for_kbit_training(model)
            
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
            logger.info(f"✅ LoRA applied successfully to {model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to apply LoRA to {model_name}: {str(e)}")
            logger.error(f"Target modules: {config['target_modules']}")
            # Try to find available modules
            available_modules = []
            for name, module in model.named_modules():
                if any(target in name for target in ["attn", "mlp", "proj", "dense", "linear"]):
                    available_modules.append(name)
            logger.error(f"Available modules (first 10): {available_modules[:10]}")
            return {"model": model_name, "status": "failed", "error": f"LoRA application failed: {str(e)}", "gpu": gpu_id}
        
        # Create data collator
        try:
            data_collator = SimpleDataCollator(tokenizer, max_length=config["max_length"])
        except Exception as e:
            logger.error(f"❌ Failed to create data collator for {model_name}: {str(e)}")
            return {"model": model_name, "status": "failed", "error": f"Data collator creation failed: {str(e)}", "gpu": gpu_id}
        
        # Training arguments with performance optimizations
        training_args = TrainingArguments(
            output_dir=f"output/{model_name}_fixed_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            num_train_epochs=config["num_epochs"],
            per_device_train_batch_size=config["batch_size"],
            per_device_eval_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            learning_rate=config["learning_rate"],
            warmup_steps=100,
            logging_steps=50,
            eval_strategy="steps",  # Fixed deprecated warning
            eval_steps=500,
            save_steps=500,  # Fixed: save_steps must be a multiple of eval_steps when load_best_model_at_end=True
            save_total_limit=4,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            dataloader_pin_memory=True,  # Enable pin memory for faster GPU transfers
            dataloader_num_workers=4,  # Add multiple workers for data loading
            remove_unused_columns=False,
            report_to="tensorboard",
            # Performance optimizations for multi-GPU
            dataloader_persistent_workers=True,  # Keep workers alive between epochs
            bf16=True,  # Use bfloat16 for better performance on A100
        )
        
        # Create trainer
        try:
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator
            )
        except Exception as e:
            logger.error(f"❌ Failed to create trainer for {model_name}: {str(e)}")
            return {"model": model_name, "status": "failed", "error": f"Trainer creation failed: {str(e)}", "gpu": gpu_id}
        
        logger.info(f"Starting training for {model_name}")
        trainer.train()
        
        # Save the model
        trainer.save_model()
        logger.info(f"✅ {model_name} training completed successfully")
        
        return {"model": model_name, "status": "success", "gpu": gpu_id}
        
    except Exception as e:
        logger.error(f"❌ Error training {model_name}: {str(e)}")
        return {"model": model_name, "status": "failed", "error": str(e), "gpu": gpu_id}

def main():
    parser = argparse.ArgumentParser(description="Train language models on dialog data")
    parser.add_argument("--model", type=str, help="Specify a single model to train (e.g., qwen3-32b)")
    parser.add_argument("--seeddialog", action="store_true", help="Use seed dialog dataset from @/ConvertSeedDialogsToInstustorEmbedding with Input/Output fields only")
    parser.add_argument("--gpu-try", action="store_true", help="Try each GPU for available memory before training (auto-skip full GPUs)")
    args = parser.parse_args()
    
    check_huggingface_login()
    
    # Determine data source and output folder prefix
    if args.seeddialog:
        data_source = os.path.join(os.path.dirname(__file__), "ConvertSeedDialogsToInstustorEmbedding")
        output_prefix = "seeddialog_"
        logger.info(f"Using seed dialog dataset from {data_source}")
    else:
        data_source = None  # Default loader behavior
        output_prefix = ""
    
    def custom_data_loader(model_name):
        """Load data from the seed dialog folder if --seeddialog is used, else use default loader."""
        if not args.seeddialog:
            data_loader = SimpleDialogDataLoader()
            return data_loader.load_and_prepare_data(model_name)
        # Custom loader for seed dialog
        data_loader = SimpleDialogDataLoader()
        train_dataset, val_dataset, test_dataset, tokenizer = data_loader.load_seed_dialog_data(data_source, model_name)
        # Debug logging for qwen models
        if model_name.lower().startswith("qwen"):
            logger.info(f"[DEBUG] Qwen: train_dataset size: {len(train_dataset)}")
            logger.info(f"[DEBUG] Qwen: val_dataset size: {len(val_dataset)}")
            logger.info(f"[DEBUG] Qwen: test_dataset size: {len(test_dataset)}")
            # Print first 3 dialog pairs if available
            if len(train_dataset) > 0:
                logger.info(f"[DEBUG] Qwen: First 3 train samples: {train_dataset[:3]}")
        return train_dataset, val_dataset, test_dataset, tokenizer

    def custom_output_dir(model_name):
        return f"output/{output_prefix}{model_name}_fixed_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def patched_train_model(model_name, gpu_id, config):
        try:
            logger.info(f"Training {model_name} on GPU {gpu_id}")
            train_dataset, val_dataset, test_dataset, tokenizer = custom_data_loader(config["model_name"])
            # Print number of training steps for qwen3-0.6b
            if model_name == "qwen3-0.6b":
                steps = len(train_dataset) // (config["batch_size"] * config["gradient_accumulation_steps"])
                logger.info(f"[DEBUG] Qwen3-0.6b: Estimated training steps: {steps}")
            # ... existing code ...
            # Replace output_dir
            training_args = TrainingArguments(
                output_dir=custom_output_dir(model_name),
                num_train_epochs=config["num_epochs"],
                per_device_train_batch_size=config["batch_size"],
                per_device_eval_batch_size=config["batch_size"],
                gradient_accumulation_steps=config["gradient_accumulation_steps"],
                learning_rate=config["learning_rate"],
                warmup_steps=100,
                logging_steps=50,
                eval_strategy="steps",  # Fixed deprecated warning
                eval_steps=500,
                save_steps=500,  # Fixed: save_steps must be a multiple of eval_steps when load_best_model_at_end=True
                save_total_limit=4,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                dataloader_pin_memory=True,  # Enable pin memory for faster GPU transfers
                dataloader_num_workers=4,  # Add multiple workers for data loading
                remove_unused_columns=False,
                report_to="tensorboard",
                # Performance optimizations for multi-GPU
                dataloader_persistent_workers=True,  # Keep workers alive between epochs
                bf16=True,  # Use bfloat16 for better performance on A100
            )
            # ... existing code ...
            # Model loading and LoRA config
            model_kwargs = {
                "pretrained_model_name_or_path": config["model_name"],
                "torch_dtype": torch.float16,
            }
            if gpu_id == "all":
                model_kwargs["device_map"] = "auto"
                logger.info("Using device_map='auto' for multi-GPU model distribution")
            else:
                model_kwargs["device_map"] = {"": f"cuda:0"}
            if config.get("load_in_4bit", False):
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["quantization_config"] = quantization_config
            token = get_huggingface_token()
            if token:
                model_kwargs["use_auth_token"] = token
                os.environ["HUGGINGFACE_TOKEN"] = token
            if config.get("trust_remote_code", False):
                model_kwargs["trust_remote_code"] = True
            model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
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
            data_collator = SimpleDataCollator(tokenizer, max_length=config["max_length"])
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                data_collator=data_collator
            )
            logger.info(f"Starting training for {model_name}")
            trainer.train()
            trainer.save_model()
            logger.info(f"✅ {model_name} training completed successfully")
            return {"model": model_name, "status": "success", "gpu": gpu_id}
        except Exception as e:
            logger.error(f"❌ Error training {model_name}: {str(e)}")
            return {"model": model_name, "status": "failed", "error": str(e), "gpu": gpu_id}
    
    if args.model:
        # Single model mode
        model_name = args.model
        if model_name not in MODEL_CONFIGS:
            print(f"❌ Unknown model: {model_name}")
            print(f"Available models: {list(MODEL_CONFIGS.keys())}")
            sys.exit(1)
        
        config = MODEL_CONFIGS[model_name].copy()
        logger.info(f"Training single model: {model_name}")
        
        # For large models like qwen3-32b, use all available GPUs
        if model_name in ["qwen3-32b", "deepseek-moe", "falcon-7b"]:
            logger.info(f"Using all available A100 GPUs for large model: {model_name}")
            gpu_id = "all"  # Special flag to use all GPUs
        else:
            # Use GPU 0 for smaller models, or try available GPUs if --gpu-try
            if args.gpu_try:
                gpu_id = get_free_gpu(min_free_mem_gb=10)
                if gpu_id is None:
                    print("❌ No GPU with enough free memory found. Exiting.")
                    sys.exit(1)
                logger.info(f"Using GPU {gpu_id} with enough free memory.")
            else:
                gpu_id = 0
        
        # Patch train_model to use custom data loader and output dir
        result = patched_train_model(model_name, gpu_id, config)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = f"output/training_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump([result], f, indent=2)
        logger.info(f"Training results saved to: {results_file}")
        
        if result["status"] == "success":
            print(f"✅ {model_name} training completed successfully!")
        else:
            print(f"❌ {model_name} training failed: {result['error']}")
            sys.exit(1)
        return
    
    # Multi-model mode (train all models)
    logger.info("Starting training pipeline with all available A100 GPUs (batched)")
    available_gpus = [0, 1, 2, 3]  # All 4 A100 GPUs
    logger.info(f"Using all available A100 GPUs: {available_gpus}")
    logger.info("GPU 4 (DGX Display) is excluded")
    manager = mp.Manager()
    results = manager.list()

    # Prepare model list, run qwen3-32b separately
    model_names = list(MODEL_CONFIGS.keys())
    if "qwen3-32b" in model_names:
        logger.info("Running qwen3-32b on all GPUs as a separate batch")
        p = mp.Process(target=patched_train_model, args=("qwen3-32b", "all", MODEL_CONFIGS["qwen3-32b"]))
        p.start()
        p.join()
        model_names.remove("qwen3-32b")

    # Batch the rest
    import math
    batch_size = len(available_gpus)
    num_batches = math.ceil(len(model_names) / batch_size)
    for batch_idx in range(num_batches):
        batch_models = model_names[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        processes = []
        for i, model_name in enumerate(batch_models):
            gpu_id = available_gpus[i]
            p = mp.Process(target=patched_train_model, args=(model_name, gpu_id, MODEL_CONFIGS[model_name]))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f"output/training_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(list(results), f, indent=2)
    logger.info(f"Training results saved to: {results_file}")
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]
    print("=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Failed: {len(failed)}/{len(results)}")
    if failed:
        print("❌ Failed models:")
        for result in failed:
            print(f"  - {result['model']}: {result['error']}")
        print("🛑 Training stopped due to failures")
        sys.exit(1)  # Exit with error code
    if successful:
        print("✅ Successful models:")
        for result in successful:
            print(f"  - {result['model']} (GPU {result['gpu']})")
        print("🎉 All models trained successfully!")

if __name__ == "__main__":
    main() 