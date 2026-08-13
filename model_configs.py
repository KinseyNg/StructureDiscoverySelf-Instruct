from dataclasses import dataclass
from typing import Dict, Any, Optional
import torch

@dataclass
class ModelConfig:
    """Configuration class for different models"""
    model_name: str
    model_id: str
    tokenizer_id: str
    max_length: int = 512
    batch_size: int = 8
    learning_rate: float = 5e-5
    num_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 4
    fp16: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: Optional[list] = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False

class ModelConfigManager:
    """Manages configurations for different models"""
    
    def __init__(self):
        self.configs = self._create_model_configs()
    
    def _create_model_configs(self) -> Dict[str, ModelConfig]:
        """Create configurations for all models"""
        
        configs = {}
        
        # DistilGPT-2
        configs["distilgpt2"] = ModelConfig(
            model_name="distilgpt2",
            model_id="distilgpt2",
            tokenizer_id="distilgpt2",
            max_length=512,
            batch_size=16,
            learning_rate=5e-5,
            num_epochs=3,
            warmup_steps=500,
            target_modules=["c_attn", "c_proj"],
            use_lora=True,
            lora_r=16,
            lora_alpha=32
        )
        
        # GPT-2
        configs["gpt2"] = ModelConfig(
            model_name="gpt2",
            model_id="gpt2",
            tokenizer_id="gpt2",
            max_length=512,
            batch_size=12,
            learning_rate=5e-5,
            num_epochs=3,
            warmup_steps=500,
            target_modules=["c_attn", "c_proj"],
            use_lora=True,
            lora_r=16,
            lora_alpha=32
        )
        
        # LLaMA-2 7B (replaced with open-access alternative)
        configs["llama-2-7b"] = ModelConfig(
            model_name="llama-2-7b",
            model_id="NousResearch/Llama-2-7b-hf",  # Open access alternative
            tokenizer_id="NousResearch/Llama-2-7b-hf",
            max_length=512,
            batch_size=4,
            learning_rate=2e-5,
            num_epochs=3,
            warmup_steps=1000,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            use_lora=True,
            lora_r=64,
            lora_alpha=128,
            load_in_4bit=True,
            gradient_accumulation_steps=8
        )
        
        # LLaMA-2 13B (replaced with open-access alternative)
        configs["llama-2-13b"] = ModelConfig(
            model_name="llama-2-13b",
            model_id="NousResearch/Llama-2-13b-hf",  # Open access alternative
            tokenizer_id="NousResearch/Llama-2-13b-hf",
            max_length=512,
            batch_size=2,
            learning_rate=1e-5,
            num_epochs=3,
            warmup_steps=1000,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            use_lora=True,
            lora_r=64,
            lora_alpha=128,
            load_in_4bit=True,
            gradient_accumulation_steps=16
        )
        
        # LLaMA-2 33B (open-access alternative)
        configs["llama-2-33b"] = ModelConfig(
            model_name="llama-2-33b",
            model_id="NousResearch/Llama-2-33b-hf",  # Open access alternative
            tokenizer_id="NousResearch/Llama-2-33b-hf",
            max_length=512,
            batch_size=1,
            learning_rate=5e-6,
            num_epochs=3,
            warmup_steps=1000,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            use_lora=True,
            lora_r=64,
            lora_alpha=128,
            load_in_4bit=True,
            gradient_accumulation_steps=32
        )
        
        # Falcon-7B
        configs["falcon-7b"] = ModelConfig(
            model_name="falcon-7b",
            model_id="tiiuae/falcon-7b",
            tokenizer_id="tiiuae/falcon-7b",
            max_length=512,
            batch_size=4,
            learning_rate=2e-5,
            num_epochs=3,
            warmup_steps=1000,
            target_modules=["query_key_value", "dense"],
            use_lora=True,
            lora_r=64,
            lora_alpha=128,
            load_in_4bit=True,
            gradient_accumulation_steps=8
        )
        
        # DeepSeek-MoE (using available smaller version)
        configs["deepseek-moe"] = ModelConfig(
            model_name="deepseek-moe",
            model_id="deepseek-ai/deepseek-moe-16b-base",
            tokenizer_id="deepseek-ai/deepseek-moe-16b-base",
            max_length=512,
            batch_size=2,
            learning_rate=1e-5,
            num_epochs=3,
            warmup_steps=1000,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            use_lora=True,
            lora_r=64,
            lora_alpha=128,
            load_in_4bit=True,
            gradient_accumulation_steps=16
        )
        
        return configs
    
    def get_config(self, model_name: str) -> ModelConfig:
        """Get configuration for a specific model"""
        if model_name not in self.configs:
            raise ValueError(f"Model {model_name} not found in configurations")
        return self.configs[model_name]
    
    def get_all_models(self) -> list:
        """Get list of all available models"""
        return list(self.configs.keys())
    
    def adjust_batch_size_for_gpu_memory(self, config: ModelConfig, available_memory_gb: float) -> ModelConfig:
        """Adjust batch size based on available GPU memory"""
        if available_memory_gb < 24:  # Less than 24GB
            config.batch_size = max(1, config.batch_size // 2)
            config.gradient_accumulation_steps *= 2
        elif available_memory_gb >= 80:  # A100 80GB
            config.batch_size = min(32, config.batch_size * 2)
            config.gradient_accumulation_steps = max(1, config.gradient_accumulation_steps // 2)
        
        return config
    
    def get_distributed_config(self, model_name: str, world_size: int) -> Dict[str, Any]:
        """Get configuration for distributed training"""
        config = self.get_config(model_name)
        
        return {
            "model_name": config.model_name,
            "model_id": config.model_id,
            "tokenizer_id": config.tokenizer_id,
            "max_length": config.max_length,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "num_epochs": config.num_epochs,
            "warmup_steps": config.warmup_steps,
            "weight_decay": config.weight_decay,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "fp16": config.fp16,
            "use_lora": config.use_lora,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "target_modules": config.target_modules,
            "load_in_8bit": config.load_in_8bit,
            "load_in_4bit": config.load_in_4bit,
            "world_size": world_size,
            "distributed": world_size > 1
        }

# GPU Memory requirements estimation
GPU_MEMORY_REQUIREMENTS = {
    "distilgpt2": 2,  # GB
    "gpt2": 3,  # GB
    "llama-2-7b": 14,  # GB (with 4-bit quantization)
    "llama-2-13b": 26,  # GB (with 4-bit quantization)
    "llama-2-33b": 52,  # GB (with 4-bit quantization)
    "falcon-7b": 14,  # GB (with 4-bit quantization)
    "deepseek-moe": 32,  # GB (with 4-bit quantization)
}

def get_optimal_gpu_allocation(models: list, num_gpus: int = 4, available_gpu_ids: list = None) -> Dict[str, list]:
    """Determine optimal GPU allocation for models"""
    allocation = {}
    
    # If available_gpu_ids is provided, use only those GPUs
    if available_gpu_ids is not None:
        gpu_ids = available_gpu_ids
    else:
        # Default behavior - exclude GPU 3 if it exists
        gpu_ids = [i for i in range(num_gpus) if i != 3]
    
    # Sort models by memory requirements
    sorted_models = sorted(models, key=lambda x: GPU_MEMORY_REQUIREMENTS.get(x, 10))
    
    if len(gpu_ids) == 4:
        # For 4 GPUs (excluding GPU 3), we can run models in parallel
        # Check if 33B model is in the list
        if "llama-2-33b" in models:
            allocation = {
                f"gpu_{gpu_ids[0]}": ["distilgpt2", "gpt2"],
                f"gpu_{gpu_ids[1]}": ["llama-2-7b"],
                f"gpu_{gpu_ids[2]}": ["falcon-7b"],
                f"gpu_{gpu_ids[3]}": ["llama-2-13b", "deepseek-moe", "llama-2-33b"]
            }
        else:
            allocation = {
                f"gpu_{gpu_ids[0]}": ["distilgpt2", "gpt2"],
                f"gpu_{gpu_ids[1]}": ["llama-2-7b"],
                f"gpu_{gpu_ids[2]}": ["falcon-7b"],
                f"gpu_{gpu_ids[3]}": ["llama-2-13b", "deepseek-moe"]
            }
    elif len(gpu_ids) == 3:
        # For 3 GPUs (excluding GPU 3), distribute models
        if "llama-2-33b" in models:
            allocation = {
                f"gpu_{gpu_ids[0]}": ["distilgpt2", "gpt2", "llama-2-7b"],
                f"gpu_{gpu_ids[1]}": ["falcon-7b"],
                f"gpu_{gpu_ids[2]}": ["llama-2-13b", "deepseek-moe", "llama-2-33b"]
            }
        else:
        allocation = {
                f"gpu_{gpu_ids[0]}": ["distilgpt2", "gpt2", "llama-2-7b"],
                f"gpu_{gpu_ids[1]}": ["falcon-7b"],
                f"gpu_{gpu_ids[2]}": ["llama-2-13b", "deepseek-moe"]
        }
    else:
        # Sequential allocation for other configurations
        for i, model in enumerate(sorted_models):
            gpu_id = f"gpu_{gpu_ids[i % len(gpu_ids)]}"
            if gpu_id not in allocation:
                allocation[gpu_id] = []
            allocation[gpu_id].append(model)
    
    return allocation

if __name__ == "__main__":
    # Test the configuration manager
    config_manager = ModelConfigManager()
    print("Available models:", config_manager.get_all_models())
    
    for model_name in config_manager.get_all_models():
        config = config_manager.get_config(model_name)
        print(f"\n{model_name}:")
        print(f"  Model ID: {config.model_id}")
        print(f"  Batch size: {config.batch_size}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Use LoRA: {config.use_lora}")
        print(f"  Load in 4-bit: {config.load_in_4bit}")
    
    print(f"\nOptimal GPU allocation: {get_optimal_gpu_allocation(config_manager.get_all_models())}") 