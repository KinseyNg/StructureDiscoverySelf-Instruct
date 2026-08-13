#!/usr/bin/env python3
"""
Simple validation script for trained models
"""

import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Comprehensive model mapping from source code
MODEL_MAPPING = {
    # Original models
    "distilgpt2": "distilgpt2",
    "gpt2": "gpt2",
    "llama-2-7b": "NousResearch/Llama-2-7b-hf",
    "llama-2-13b": "NousResearch/Llama-2-13b-hf", 
    "llama-2-32b": "NousResearch/Llama-2-33b-hf",
    "llama-2-33b": "NousResearch/Llama-2-33b-hf",
    "falcon-7b": "tiiuae/falcon-7b",
    "deepseek-moe": "deepseek-ai/deepseek-moe-16b-base",
    
    # Qwen3 variants
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-4b": "Qwen/Qwen3-4B", 
    "qwen3-14b": "Qwen/Qwen3-14B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    
    # New SLMs
    "phi3-mini": "microsoft/Phi-3-mini-4k-instruct",
    "microsoft-phi2": "microsoft/phi-2",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "gemma-2b": "google/gemma-2b-it",
}

def extract_model_name_from_directory(dir_name):
    """Extract model name from directory name using various patterns"""
    # Remove common suffixes
    dir_name = re.sub(r'_(fixed|distributed)_\d{8}_\d{6}$', '', dir_name)
    dir_name = re.sub(r'_distributed_\d{8}_\d{6}$', '', dir_name)
    dir_name = re.sub(r'_fixed_\d{8}_\d{6}$', '', dir_name)
    
    # Remove seeddialog prefix if present
    dir_name = re.sub(r'^seeddialog_', '', dir_name)
    
    # Handle special cases
    if "phi3-mini" in dir_name:
        return "phi3-mini"
    elif "microsoft-phi2" in dir_name:
        return "microsoft-phi2"
    elif "tinyllama" in dir_name:
        return "tinyllama"
    elif "gemma-2b" in dir_name:
        return "gemma-2b"
    elif "qwen3-0.6b" in dir_name:
        return "qwen3-0.6b"
    elif "qwen3-4b" in dir_name:
        return "qwen3-4b"
    elif "qwen3-14b" in dir_name:
        return "qwen3-14b"
    elif "qwen3-32b" in dir_name:
        return "qwen3-32b"
    elif "llama-2-32b" in dir_name:
        return "llama-2-32b"
    elif "llama-2-33b" in dir_name:
        return "llama-2-33b"
    elif "llama-2-13b" in dir_name:
        return "llama-2-13b"
    elif "llama-2-7b" in dir_name:
        return "llama-2-7b"
    elif "falcon-7b" in dir_name:
        return "falcon-7b"
    elif "deepseek-moe" in dir_name:
        return "deepseek-moe"
    elif "gpt2" in dir_name:
        return "gpt2"
    elif "distilgpt2" in dir_name:
        return "distilgpt2"
    
    return dir_name

def find_trained_models():
    """Find all trained models in the output directory"""
    trained_models = []
    output_dir = "output"
    
    if not os.path.exists(output_dir):
        logger.warning("Output directory does not exist")
        return trained_models
    
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        if os.path.isdir(item_path):
            # Check if it contains a trained model (adapter_config.json)
            if os.path.exists(os.path.join(item_path, "adapter_config.json")):
                # Extract model name from directory
                model_name = extract_model_name_from_directory(item)
                
                # Check if we have a mapping for this model
                if model_name in MODEL_MAPPING:
                    trained_models.append({
                        "name": item,
                        "path": item_path,
                        "model_type": model_name,
                        "model_id": MODEL_MAPPING[model_name]
                    })
                else:
                    logger.warning(f"Unknown model type in directory: {item} (extracted: {model_name})")
    
    return trained_models

def load_model(model_info):
    """Load a trained model"""
    try:
        # Load base model
        model_id = model_info["model_id"]
        model_name = model_info["model_type"]
        
        logger.info(f"Loading base model: {model_id}")
        
        # Special handling for models that require trust_remote_code
        trust_remote_code = model_name in ["phi3-mini", "microsoft-phi2", "deepseek-moe"]
        
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=trust_remote_code
        )
        
        # Load LoRA adapter
        logger.info(f"Loading LoRA adapter from: {model_info['path']}")
        model = PeftModel.from_pretrained(base_model, model_info["path"])
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Error loading model {model_info['name']}: {e}")
        return None, None

def test_model_generation(model, tokenizer, model_name):
    """Test model generation with a simple prompt"""
    try:
        # Test prompt
        test_prompt = "Input: What is machine learning?\nOutput:"
        
        # Tokenize
        inputs = tokenizer(test_prompt, return_tensors="pt")
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_length=100,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id
            )
        
        # Decode
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        logger.info(f"✅ {model_name} generation test successful")
        logger.info(f"Generated text: {generated_text}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ {model_name} generation test failed: {e}")
        return False

def main():
    """Main validation function"""
    logger.info("Starting model validation")
    
    # Find trained models
    trained_models = find_trained_models()
    
    if not trained_models:
        logger.warning("No trained models found in output directory")
        return
    
    logger.info(f"Found {len(trained_models)} trained models")
    
    # Group models by type for better reporting
    model_groups = {}
    for model_info in trained_models:
        model_type = model_info["model_type"]
        if model_type not in model_groups:
            model_groups[model_type] = []
        model_groups[model_type].append(model_info)
    
    # Print model groups
    print("=" * 60)
    print("DISCOVERED TRAINED MODELS")
    print("=" * 60)
    for model_type, models in model_groups.items():
        print(f"\n{model_type.upper()} ({len(models)} instances):")
        for model_info in models:
            print(f"  - {model_info['name']}")
    
    # Validate each model
    results = []
    
    for model_info in trained_models:
        logger.info(f"Validating {model_info['name']} ({model_info['model_type']})")
        
        # Load model
        model, tokenizer = load_model(model_info)
        
        if model is None or tokenizer is None:
            results.append({
                "model": model_info["name"],
                "model_type": model_info["model_type"],
                "status": "failed",
                "error": "Failed to load model"
            })
            continue
        
        # Test generation
        success = test_model_generation(model, tokenizer, model_info["name"])
        
        results.append({
            "model": model_info["name"],
            "model_type": model_info["model_type"],
            "status": "success" if success else "failed"
        })
    
    # Print summary
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "failed"]
    
    print("\n" + "=" * 60)
    print("MODEL VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Total models found: {len(results)}")
    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Failed: {len(failed)}/{len(results)}")
    
    if successful:
        print("\n✅ Successfully validated models:")
        for result in successful:
            print(f"  - {result['model']} ({result['model_type']})")
    
    if failed:
        print("\n❌ Failed models:")
        for result in failed:
            print(f"  - {result['model']} ({result['model_type']})")
            if "error" in result:
                print(f"    Error: {result['error']}")
    
    # Print model type statistics
    print("\n" + "=" * 60)
    print("MODEL TYPE STATISTICS")
    print("=" * 60)
    type_stats = {}
    for result in results:
        model_type = result["model_type"]
        if model_type not in type_stats:
            type_stats[model_type] = {"total": 0, "success": 0, "failed": 0}
        type_stats[model_type]["total"] += 1
        if result["status"] == "success":
            type_stats[model_type]["success"] += 1
        else:
            type_stats[model_type]["failed"] += 1
    
    for model_type, stats in type_stats.items():
        success_rate = (stats["success"] / stats["total"]) * 100
        print(f"{model_type}: {stats['success']}/{stats['total']} ({success_rate:.1f}%)")

if __name__ == "__main__":
    main() 