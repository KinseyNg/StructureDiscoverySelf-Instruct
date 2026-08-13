#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Manager Module

This module handles:
1. Model loading and caching
2. GPU distribution
3. Model generation
4. Model discovery and validation
"""

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

try:
    from .config import SUCCESS_FILES
except ImportError:
    # Fallback for direct script execution
    from config import SUCCESS_FILES

class ModelManager:
    """Manages model loading, caching, and generation across GPUs"""
    
    def __init__(self, output_dir: Path, num_gpus: int):
        self.output_dir = output_dir
        self.num_gpus = num_gpus
        self.logger = logging.getLogger(__name__)
        
        # Model cache per GPU
        self.model_cache = {}
        self.gpu_locks = {i: threading.Lock() for i in range(num_gpus)}
        
        # Load all models
        self.models = self._load_all_models()
        self.logger.info(f"Loaded {len(self.models)} models")
    
    def _load_all_models(self) -> List[Dict]:
        """Load only the latest complete model from each model type"""
        from datetime import datetime
        
        # Map (base_model, model_type) -> (timestamp, model_info)
        latest_models = {}
        
        # Track skipped models for reporting
        self._skipped_models = {}
        
        # Find all model directories
        for model_dir in self.output_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            model_name = model_dir.name
            
            # Check if model has success files
            has_success_file = False
            for success_file in SUCCESS_FILES:
                if (model_dir / success_file).exists():
                    has_success_file = True
                    break
            
            if not has_success_file:
                continue
            
            # Determine model type and base model
            if "seeddialog" in model_name:
                model_type = "seeddialog"
                parts = model_name.split("_")
                base_model = parts[1] if len(parts) >= 2 else "unknown"
            elif "distributed" in model_name:
                model_type = "distributed"
                parts = model_name.split("_")
                base_model = parts[0] if len(parts) >= 1 else "unknown"
            else:
                model_type = "normal"
                parts = model_name.split("_")
                base_model = parts[0] if len(parts) >= 1 else "unknown"
            
            # Extract timestamp
            timestamp = ""
            m = re.search(r'_(fixed|distributed)_(\d{8}_\d{6})', model_name)
            if m:
                timestamp = m.group(2)
            
            # Validate model completeness before adding
            if not self._is_model_complete(model_dir, model_type):
                reason = self._get_skip_reason(model_dir, model_type)
                self.logger.warning(f"Skipping incomplete model: {model_name} - {reason}")
                
                # Track skipped model with reason
                if model_type not in self._skipped_models:
                    self._skipped_models[model_type] = []
                self._skipped_models[model_type].append(f"{model_name}: {reason}")
                continue
            
            # Only keep the latest timestamp for each (base_model, model_type)
            key = (base_model, model_type)
            if key not in latest_models or timestamp > latest_models[key][0]:
                latest_models[key] = (timestamp, {
                    'name': model_name,
                    'path': str(model_dir),
                    'type': model_type,
                    'base_model': base_model,
                    'timestamp': timestamp
                })
        
        # Convert to list and sort by base model
        models = []
        for key, (timestamp, model_info) in latest_models.items():
            models.append(model_info)
            self.logger.info(f"Latest complete model for {key[0]} ({key[1]}): {model_info['name']} (timestamp: {timestamp})")
        
        # Sort by base model name for consistent ordering
        models.sort(key=lambda x: x['base_model'])
        
        # Log summary of model discovery
        self.logger.info(f"✅ Model discovery completed:")
        self.logger.info(f"   Total models found: {len(latest_models)}")
        self.logger.info(f"   Complete models loaded: {len(models)}")
        
        return models
    
    def get_skipped_models_info(self) -> Dict[str, List[str]]:
        """Get information about models that were skipped during discovery"""
        if not hasattr(self, '_skipped_models'):
            return {}
        return self._skipped_models
    
    def _is_model_complete(self, model_dir: Path, model_type: str) -> bool:
        """Check if a model directory contains all required files for loading"""
        try:
            # Required files for all model types
            required_files = ['tokenizer.json', 'tokenizer_config.json']
            
            # Check if this is a PEFT adapter (LoRA, etc.)
            if (model_dir / 'adapter_config.json').exists() and (model_dir / 'adapter_model.safetensors').exists():
                self.logger.debug(f"Model {model_dir.name} is a PEFT adapter - checking adapter files")
                # PEFT adapters need adapter files + tokenizer files
                adapter_files = ['adapter_config.json', 'adapter_model.safetensors']
                for file_name in adapter_files:
                    if not (model_dir / file_name).exists():
                        self.logger.debug(f"PEFT adapter {model_dir.name} missing file: {file_name}")
                        return False
                return True
            
            # Additional required files based on model type
            if model_type in ['normal', 'seeddialog']:
                # Complete fine-tuned models need base model files
                required_files.extend(['config.json', 'pytorch_model.bin'])
            elif model_type == 'distributed':
                # Distributed models need adapter files + base model files
                required_files.extend(['adapter_config.json', 'adapter_model.safetensors'])
                # But they also need base model files to be loadable
                required_files.extend(['config.json', 'pytorch_model.bin'])
            
            # Check if all required files exist
            missing_files = []
            for file_name in required_files:
                if not (model_dir / file_name).exists():
                    missing_files.append(file_name)
            
            if missing_files:
                self.logger.debug(f"Model {model_dir.name} missing files: {missing_files}")
                return False
            
            # Additional validation for distributed models
            if model_type == 'distributed':
                # Check if this is just a training checkpoint (missing base model)
                if not (model_dir / 'config.json').exists():
                    self.logger.debug(f"Distributed model {model_dir.name} is missing base model files (training checkpoint only)")
                    return False
                
                # Check if this is a complete merged model
                if (model_dir / 'pytorch_model.bin').exists():
                    self.logger.debug(f"Distributed model {model_dir.name} appears to be complete (has base model files)")
                    return True
                else:
                    self.logger.debug(f"Distributed model {model_dir.name} is incomplete (missing base model weights)")
                    return False
            
            return True
            
        except Exception as e:
            self.logger.warning(f"Error checking model completeness for {model_dir.name}: {e}")
            return False
    
    def _get_skip_reason(self, model_dir: Path, model_type: str) -> str:
        """Get detailed reason why a model was skipped"""
        try:
            missing_files = []
            
            # Check required files for all model types
            basic_files = ['tokenizer.json', 'tokenizer_config.json']
            for file_name in basic_files:
                if not (model_dir / file_name).exists():
                    missing_files.append(file_name)
            
            # Check if this is a PEFT adapter
            if (model_dir / 'adapter_config.json').exists() and (model_dir / 'adapter_model.safetensors').exists():
                # PEFT adapters are valid if they have adapter files + tokenizer files
                adapter_files = ['adapter_config.json', 'adapter_model.safetensors']
                for file_name in adapter_files:
                    if not (model_dir / file_name).exists():
                        missing_files.append(file_name)
                
                if missing_files:
                    return f"PEFT adapter missing files: {', '.join(missing_files)}"
                else:
                    return "PEFT adapter is valid and loadable"
            
            if model_type in ['normal', 'seeddialog']:
                # Check base model files
                base_files = ['config.json', 'pytorch_model.bin']
                for file_name in base_files:
                    if not (model_dir / file_name).exists():
                        missing_files.append(file_name)
                
                if missing_files:
                    return f"Missing required files: {', '.join(missing_files)}"
                
            elif model_type == 'distributed':
                # Check adapter files
                adapter_files = ['adapter_config.json', 'adapter_model.safetensors']
                for file_name in adapter_files:
                    if not (model_dir / file_name).exists():
                        missing_files.append(file_name)
                
                # Check base model files
                base_files = ['config.json', 'pytorch_model.bin']
                for file_name in base_files:
                    if not (model_dir / file_name).exists():
                        missing_files.append(file_name)
                
                if missing_files:
                    if 'config.json' in missing_files or 'pytorch_model.bin' in missing_files:
                        return f"Training checkpoint only - missing base model files: {', '.join([f for f in missing_files if f in base_files])}"
                    else:
                        return f"Missing required files: {', '.join(missing_files)}"
            
            if missing_files:
                return f"Missing required files: {', '.join(missing_files)}"
            
            return "Unknown reason"
            
        except Exception as e:
            return f"Error checking files: {e}"
    
    def _load_model_on_gpu(self, model_info: Dict, gpu_id: int) -> Tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """Load a model on a specific GPU with comprehensive validation"""
        try:
            with self.gpu_locks[gpu_id]:
                self.logger.info(f"[DEBUG] Loading model: {model_info['name']}")
                self.logger.info(f"[DEBUG] Model path: {model_info['path']}")
                self.logger.info(f"[DEBUG] Model type: {model_info['type']}")
                
                # Set CUDA device
                torch.cuda.set_device(gpu_id)
                device = torch.device(f"cuda:{gpu_id}")
                
                # Validate model completeness BEFORE attempting to load
                # Skip local validation for raw models (they come from HuggingFace)
                if model_info['type'] != 'raw':
                    model_path = Path(model_info['path'])
                    if not self._is_model_complete(model_path, model_info['type']):
                        reason = self._get_skip_reason(model_path, model_info['type'])
                        self.logger.error(f"Cannot load incomplete model {model_info['name']}: {reason}")
                        return None, None
                
                # Enhanced validation for fine-tuned models
                if model_info['type'] in ['normal', 'seeddialog', 'distributed']:
                    model, tokenizer = self._load_finetuned_model(model_info, gpu_id)
                elif model_info['type'] == 'raw':
                    model, tokenizer = self._load_raw_model(model_info, gpu_id)
                else:
                    self.logger.error(f"Unknown model type: {model_info['type']}")
                    return None, None
                
                if model is None or tokenizer is None:
                    return None, None
                
                # Set to evaluation mode
                model.eval()
                
                # Enable optimizations
                if hasattr(model, 'half'):
                    model = model.half()
                
                # Compile model for faster inference
                try:
                    model = torch.compile(model, mode="reduce-overhead")
                    self.logger.info(f"Model {model_info['name']} compiled on GPU {gpu_id}")
                except Exception as e:
                    self.logger.warning(f"Could not compile model {model_info['name']} on GPU {gpu_id}: {e}")
                
                return model, tokenizer
                
        except Exception as e:
            self.logger.error(f"Error loading model {model_info['name']} on GPU {gpu_id}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None, None
    
    def _load_finetuned_model(self, model_info: Dict, gpu_id: int) -> Tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """Load and validate a fine-tuned model"""
        try:
            model_path = Path(model_info['path'])
            
            # Validate model directory exists
            if not model_path.exists():
                self.logger.error(f"Model directory does not exist: {model_path}")
                return None, None
            
            # Check if this is a PEFT adapter (LoRA, etc.)
            adapter_config_path = model_path / "adapter_config.json"
            if adapter_config_path.exists():
                self.logger.info(f"[DEBUG] Detected PEFT adapter model: {model_info['name']}")
                return self._load_peft_adapter_model(model_info, gpu_id)
            
            # Load and validate config for complete models
            config_path = model_path / "config.json"
            if not config_path.exists():
                self.logger.error(f"config.json not found at {config_path}")
                return None, None
            
            with open(config_path) as f:
                config = json.load(f)
            
            self.logger.info(f"[DEBUG] config.json keys: {list(config.keys())}")
            
            # Validate model name in config matches expected
            config_model_name = config.get('_name_or_path', '')
            if config_model_name and config_model_name != str(model_path):
                self.logger.warning(f"Config model name mismatch: expected {model_path}, got {config_model_name}")
            
            # Additional validation for fine-tuned models
            self._validate_finetuned_model_name(model_info, config, model_path)
            
            # Load and validate tokenizer
            tokenizer_config_path = model_path / "tokenizer_config.json"
            if tokenizer_config_path.exists():
                with open(tokenizer_config_path) as f:
                    tconfig = json.load(f)
                self.logger.info(f"[DEBUG] tokenizer_config.json keys: {list(tconfig.keys())}")
            
            self.logger.info(f"[DEBUG] Loading fine-tuned tokenizer from {model_path}")
            tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            
            # Validate tokenizer
            if tokenizer is None:
                self.logger.error(f"Failed to load tokenizer from {model_path}")
                return None, None
            
            # Load model with GPU-specific settings
            self.logger.info(f"[DEBUG] Loading fine-tuned model from {model_path}")
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                torch_dtype=torch.float16,
                device_map={"": gpu_id},
                trust_remote_code=True,
                ignore_mismatched_sizes=True
            )
            
            # Validate model loaded successfully
            if model is None:
                self.logger.error(f"Failed to load model from {model_path}")
                return None, None
            
            # Log model information for validation
            self.logger.info(f"✅ Fine-tuned model loaded successfully:")
            self.logger.info(f"   Name: {model_info['name']}")
            self.logger.info(f"   Path: {model_path}")
            self.logger.info(f"   Type: {model_info['type']}")
            self.logger.info(f"   Base Model: {model_info['base_model']}")
            self.logger.info(f"   Model Class: {model.__class__.__name__}")
            self.logger.info(f"   Device: {next(model.parameters()).device}")
            
            # Validate model parameters match expected base model
            self._validate_model_parameters(model, model_info, config)
            
            # Store model info for comparison with raw models
            if not hasattr(self, 'loaded_models_info'):
                self.loaded_models_info = {}
            self.loaded_models_info[model_info['name']] = {
                'type': 'finetuned',
                'base_model': model_info['base_model'],
                'total_params': sum(p.numel() for p in model.parameters()),
                'config': config
            }
            
            return model, tokenizer
            
        except Exception as e:
            self.logger.error(f"Error loading fine-tuned model {model_info['name']}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None, None
    
    def _load_peft_adapter_model(self, model_info: Dict, gpu_id: int) -> Tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """Load a PEFT adapter model (LoRA, etc.)"""
        try:
            from peft import PeftModel, PeftConfig
            
            model_path = Path(model_info['path'])
            self.logger.info(f"[DEBUG] Loading PEFT adapter from {model_path}")
            
            # Load PEFT configuration
            peft_config = PeftConfig.from_pretrained(str(model_path))
            self.logger.info(f"[DEBUG] PEFT config: {peft_config.peft_type}, base_model: {peft_config.base_model_name_or_path}")
            
            # Load base model from HuggingFace
            self.logger.info(f"[DEBUG] Loading base model: {peft_config.base_model_name_or_path}")
            base_model = AutoModelForCausalLM.from_pretrained(
                peft_config.base_model_name_or_path,
                torch_dtype=torch.float16,
                device_map={"": gpu_id},
                trust_remote_code=True
            )
            
            # Load tokenizer from base model
            tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Load and apply PEFT adapter
            self.logger.info(f"[DEBUG] Applying PEFT adapter from {model_path}")
            model = PeftModel.from_pretrained(base_model, str(model_path))
            
            # Merge adapter weights for inference
            self.logger.info(f"[DEBUG] Merging adapter weights for inference")
            model = model.merge_and_unload()
            
            # Set to evaluation mode
            model.eval()
            
            # Log successful loading
            self.logger.info(f"✅ PEFT adapter model loaded successfully:")
            self.logger.info(f"   Name: {model_info['name']}")
            self.logger.info(f"   Base Model: {peft_config.base_model_name_or_path}")
            self.logger.info(f"   PEFT Type: {peft_config.peft_type}")
            self.logger.info(f"   Adapter Path: {model_path}")
            self.logger.info(f"   Model Class: {model.__class__.__name__}")
            self.logger.info(f"   Device: {next(model.parameters()).device}")
            
            # Store model info for comparison
            if not hasattr(self, 'loaded_models_info'):
                self.loaded_models_info = {}
            self.loaded_models_info[model_info['name']] = {
                'type': 'peft_adapter',
                'base_model': peft_config.base_model_name_or_path,
                'total_params': sum(p.numel() for p in model.parameters()),
                'peft_config': peft_config
            }
            
            return model, tokenizer
            
        except Exception as e:
            self.logger.error(f"Error loading PEFT adapter model {model_info['name']}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None, None
    
    def _load_raw_model(self, model_info: Dict, gpu_id: int) -> Tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """Load and validate a raw HuggingFace model"""
        try:
            hf_model_name = model_info['path']
            
            self.logger.info(f"[DEBUG] Loading raw model from HuggingFace: {hf_model_name}")
            
            # Load tokenizer from HuggingFace
            tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
            
            # Validate tokenizer
            if tokenizer is None:
                self.logger.error(f"Failed to load tokenizer from HuggingFace: {hf_model_name}")
                return None, None
            
            # Load model from HuggingFace
            model = AutoModelForCausalLM.from_pretrained(
                hf_model_name,
                torch_dtype=torch.float16,
                device_map={"": gpu_id},
                trust_remote_code=True
            )
            
            # Validate model loaded successfully
            if model is None:
                self.logger.error(f"Failed to load model from HuggingFace: {hf_model_name}")
                return None, None
            
            # Get model config for validation
            config = model.config
            
            # Log model information for validation
            self.logger.info(f"✅ Raw model loaded successfully:")
            self.logger.info(f"   Name: {model_info['name']}")
            self.logger.info(f"   HF Path: {hf_model_name}")
            self.logger.info(f"   Type: {model_info['type']}")
            self.logger.info(f"   Base Model: {model_info['base_model']}")
            self.logger.info(f"   Model Class: {model.__class__.__name__}")
            self.logger.info(f"   Device: {next(model.parameters()).device}")
            self.logger.info(f"   Config Model Type: {getattr(config, 'model_type', 'unknown')}")
            
            # Validate model parameters match expected base model
            self._validate_model_parameters(model, model_info, config)
            
            # Store model info for comparison with fine-tuned models
            if not hasattr(self, 'loaded_models_info'):
                self.loaded_models_info = {}
            self.loaded_models_info[model_info['name']] = {
                'type': 'raw',
                'base_model': model_info['base_model'],
                'total_params': sum(p.numel() for p in model.parameters()),
                'config': config
            }
            
            return model, tokenizer
            
        except Exception as e:
            self.logger.error(f"Error loading raw model {model_info['name']}: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None, None
    
    def _validate_model_parameters(self, model, model_info: Dict, config):
        """Validate that model parameters match expected base model"""
        try:
            # Get model parameters count
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            self.logger.info(f"📊 Model Parameters:")
            self.logger.info(f"   Total Parameters: {total_params:,}")
            self.logger.info(f"   Trainable Parameters: {trainable_params:,}")
            self.logger.info(f"   Non-trainable Parameters: {total_params - trainable_params:,}")
            
            # Validate against expected base model characteristics
            base_model = model_info['base_model'].lower()
            
            # Expected parameter ranges for common models
            expected_params = {
                'gpt2': (117e6, 125e6),  # ~117M parameters
                'distilgpt2': (82e6, 88e6),  # ~82M parameters
                'qwen3-0.6b': (600e6, 700e6),  # ~0.6B parameters
                'qwen3-4b': (3.5e9, 4.5e9),  # ~4B parameters
                'qwen3-32b': (30e9, 35e9),  # ~32B parameters
                'tinyllama': (1.0e9, 1.2e9),  # ~1.1B parameters
                'phi-2': (2.5e9, 2.8e9),  # ~2.7B parameters
                'falcon-7b': (6.5e9, 7.5e9),  # ~7B parameters
            }
            
            if base_model in expected_params:
                min_expected, max_expected = expected_params[base_model]
                if min_expected <= total_params <= max_expected:
                    self.logger.info(f"✅ Parameter count matches expected range for {base_model}")
                else:
                    self.logger.warning(f"⚠️ Parameter count mismatch for {base_model}: expected {min_expected/1e6:.1f}M-{max_expected/1e6:.1f}M, got {total_params/1e6:.1f}M")
            else:
                self.logger.info(f"ℹ️ No expected parameter range defined for {base_model}")
            
            # Validate model architecture
            if hasattr(config, 'model_type'):
                self.logger.info(f"🏗️ Model Architecture: {config.model_type}")
                
                # Check for common architecture mismatches
                if base_model.startswith('qwen') and config.model_type != 'qwen2':
                    self.logger.warning(f"⚠️ Architecture mismatch: {base_model} should be qwen2, got {config.model_type}")
                elif base_model.startswith('gpt') and config.model_type != 'gpt2':
                    self.logger.warning(f"⚠️ Architecture mismatch: {base_model} should be gpt2, got {config.model_type}")
                elif base_model.startswith('phi') and config.model_type != 'phi':
                    self.logger.warning(f"⚠️ Architecture mismatch: {base_model} should be phi, got {config.model_type}")
            
            # Validate vocabulary size
            if hasattr(config, 'vocab_size'):
                self.logger.info(f"📚 Vocabulary Size: {config.vocab_size:,}")
                
                # Check for reasonable vocabulary sizes
                if config.vocab_size < 1000 or config.vocab_size > 1000000:
                    self.logger.warning(f"⚠️ Unusual vocabulary size: {config.vocab_size:,}")
            
            # Validate hidden size
            if hasattr(config, 'hidden_size'):
                self.logger.info(f"🔍 Hidden Size: {config.hidden_size}")
                
                # Check for reasonable hidden sizes
                if config.hidden_size < 100 or config.hidden_size > 10000:
                    self.logger.warning(f"⚠️ Unusual hidden size: {config.hidden_size}")
            
            # Validate number of layers
            if hasattr(config, 'num_hidden_layers'):
                self.logger.info(f"🏗️ Number of Layers: {config.num_hidden_layers}")
                
                # Check for reasonable layer counts
                if config.num_hidden_layers < 1 or config.num_hidden_layers > 100:
                    self.logger.warning(f"⚠️ Unusual number of layers: {config.num_hidden_layers}")
            
        except Exception as e:
            self.logger.warning(f"Could not validate model parameters: {e}")
    
    def _validate_finetuned_model_name(self, model_info: Dict, config, model_path):
        """Validate that fine-tuned model name and configuration are consistent"""
        try:
            model_name = model_info['name']
            base_model = model_info['base_model']
            model_type = model_info['type']
            
            self.logger.info(f"🔍 Validating fine-tuned model name consistency:")
            self.logger.info(f"   Expected Name: {model_name}")
            self.logger.info(f"   Expected Base: {base_model}")
            self.logger.info(f"   Expected Type: {model_type}")
            
            # Check if model name contains expected base model
            if base_model.lower() not in model_name.lower():
                self.logger.warning(f"⚠️ Model name mismatch: '{base_model}' not found in '{model_name}'")
            
            # Check if model name contains expected type
            if model_type == 'seeddialog' and 'seeddialog' not in model_name.lower():
                self.logger.warning(f"⚠️ SeedDialog type mismatch: 'seeddialog' not found in '{model_name}'")
            elif model_type == 'distributed' and 'distributed' not in model_name.lower():
                self.logger.warning(f"⚠️ Distributed type mismatch: 'distributed' not found in '{model_name}'")
            
            # Validate config contains expected information
            if hasattr(config, 'architectures') and config.architectures:
                self.logger.info(f"   Config Architectures: {config.architectures}")
                
                # Check if architecture matches expected base model
                for arch in config.architectures:
                    if base_model.lower() in arch.lower():
                        self.logger.info(f"✅ Architecture '{arch}' matches expected base model '{base_model}'")
                        break
                else:
                    self.logger.warning(f"⚠️ No architecture in config matches expected base model '{base_model}'")
            
            # Check for training-related config
            training_configs = ['peft_type', 'adapter_name', 'finetuning_task']
            for config_key in training_configs:
                if hasattr(config, config_key):
                    value = getattr(config, config_key)
                    if value:
                        self.logger.info(f"   {config_key}: {value}")
            
            # Validate model directory structure
            required_files = ['config.json', 'pytorch_model.bin', 'tokenizer.json']
            missing_files = []
            for file_name in required_files:
                if not (model_path / file_name).exists():
                    missing_files.append(file_name)
            
            if missing_files:
                self.logger.warning(f"⚠️ Missing required files: {missing_files}")
            else:
                self.logger.info(f"✅ All required model files present")
            
        except Exception as e:
            self.logger.warning(f"Could not validate fine-tuned model name: {e}")
    
    def compare_models(self, fine_tuned_model_name: str, raw_model_name: str):
        """Compare a fine-tuned model with its corresponding raw model"""
        try:
            if not hasattr(self, 'loaded_models_info'):
                self.logger.warning("No models have been loaded yet")
                return
            
            if fine_tuned_model_name not in self.loaded_models_info:
                self.logger.warning(f"Fine-tuned model '{fine_tuned_model_name}' not found in loaded models")
                return
            
            if raw_model_name not in self.loaded_models_info:
                self.logger.warning(f"Raw model '{raw_model_name}' not found in loaded models")
                return
            
            ft_info = self.loaded_models_info[fine_tuned_model_name]
            raw_info = self.loaded_models_info[raw_model_name]
            
            if ft_info['type'] != 'finetuned':
                self.logger.error(f"'{fine_tuned_model_name}' is not a fine-tuned model")
                return
            
            if raw_info['type'] != 'raw':
                self.logger.error(f"'{raw_model_name}' is not a raw model")
                return
            
            self.logger.info(f"🔍 COMPARING MODELS:")
            self.logger.info(f"   Fine-tuned: {fine_tuned_model_name}")
            self.logger.info(f"   Raw: {raw_model_name}")
            self.logger.info(f"   Base Model: {ft_info['base_model']}")
            
            # Compare base models
            if ft_info['base_model'].lower() != raw_info['base_model'].lower():
                self.logger.error(f"❌ Base model mismatch: {ft_info['base_model']} vs {raw_info['base_model']}")
                return
            
            # Compare parameter counts
            ft_params = ft_info['total_params']
            raw_params = raw_info['total_params']
            param_diff = abs(ft_params - raw_params)
            param_diff_pct = (param_diff / raw_params) * 100 if raw_params > 0 else 0
            
            self.logger.info(f"📊 Parameter Comparison:")
            self.logger.info(f"   Fine-tuned: {ft_params:,}")
            self.logger.info(f"   Raw: {raw_params:,}")
            self.logger.info(f"   Difference: {param_diff:,} ({param_diff_pct:.2f}%)")
            
            if param_diff_pct < 1.0:
                self.logger.info(f"✅ Parameter counts are very similar (difference < 1%)")
            elif param_diff_pct < 5.0:
                self.logger.info(f"⚠️ Parameter counts are similar but have some differences (difference < 5%)")
            else:
                self.logger.warning(f"⚠️ Significant parameter count difference (difference > 5%)")
            
            # Compare configurations
            ft_config = ft_info['config']
            raw_config = raw_info['config']
            
            self.logger.info(f"🏗️ Configuration Comparison:")
            
            # Compare architecture
            ft_arch = getattr(ft_config, 'model_type', 'unknown')
            raw_arch = getattr(raw_config, 'model_type', 'unknown')
            if ft_arch == raw_arch:
                self.logger.info(f"✅ Architecture: {ft_arch} (both models)")
            else:
                self.logger.warning(f"⚠️ Architecture mismatch: {ft_arch} vs {raw_arch}")
            
            # Compare vocabulary size
            ft_vocab = getattr(ft_config, 'vocab_size', 'unknown')
            raw_vocab = getattr(raw_config, 'vocab_size', 'unknown')
            if ft_vocab == raw_vocab:
                self.logger.info(f"✅ Vocabulary size: {ft_vocab:,} (both models)")
            else:
                self.logger.warning(f"⚠️ Vocabulary size mismatch: {ft_vocab:,} vs {raw_vocab:,}")
            
            # Compare hidden size
            ft_hidden = getattr(ft_config, 'hidden_size', 'unknown')
            raw_hidden = getattr(raw_config, 'hidden_size', 'unknown')
            if ft_hidden == raw_hidden:
                self.logger.info(f"✅ Hidden size: {ft_hidden} (both models)")
            else:
                self.logger.warning(f"⚠️ Hidden size mismatch: {ft_hidden} vs {raw_hidden}")
            
            # Compare number of layers
            ft_layers = getattr(ft_config, 'num_hidden_layers', 'unknown')
            raw_layers = getattr(raw_config, 'num_hidden_layers', 'unknown')
            if ft_layers == raw_layers:
                self.logger.info(f"✅ Number of layers: {ft_layers} (both models)")
            else:
                self.logger.warning(f"⚠️ Number of layers mismatch: {ft_layers} vs {raw_layers}")
            
            # Check for fine-tuning indicators
            ft_architectures = getattr(ft_config, 'architectures', [])
            if ft_architectures:
                self.logger.info(f"🏷️ Fine-tuned model architectures: {ft_architectures}")
            
            # Summary
            if param_diff_pct < 1.0 and ft_arch == raw_arch and ft_vocab == raw_vocab and ft_hidden == raw_hidden and ft_layers == raw_layers:
                self.logger.info(f"🎉 EXCELLENT: Models are highly compatible!")
            elif param_diff_pct < 5.0 and ft_arch == raw_arch:
                self.logger.info(f"✅ GOOD: Models are compatible with minor differences")
            else:
                self.logger.warning(f"⚠️ CAUTION: Models may have compatibility issues")
                
        except Exception as e:
            self.logger.error(f"Error comparing models: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    def compare_all_models(self):
        """Automatically compare all loaded fine-tuned models with their corresponding raw models"""
        try:
            if not hasattr(self, 'loaded_models_info'):
                self.logger.info("No models have been loaded yet")
                return
            
            self.logger.info(f"🔍 COMPARING ALL LOADED MODELS:")
            self.logger.info(f"   Total models loaded: {len(self.loaded_models_info)}")
            
            # Group models by type
            finetuned_models = {name: info for name, info in self.loaded_models_info.items() if info['type'] == 'finetuned'}
            raw_models = {name: info for name, info in self.loaded_models_info.items() if info['type'] == 'raw'}
            
            self.logger.info(f"   Fine-tuned models: {len(finetuned_models)}")
            self.logger.info(f"   Raw models: {len(raw_models)}")
            
            if not finetuned_models:
                self.logger.info("No fine-tuned models loaded")
                return
            
            if not raw_models:
                self.logger.info("No raw models loaded")
                return
            
            # Find matching pairs
            comparisons_made = 0
            for ft_name, ft_info in finetuned_models.items():
                ft_base = ft_info['base_model'].lower()
                
                # Find matching raw model
                matching_raw = None
                for raw_name, raw_info in raw_models.items():
                    if raw_info['base_model'].lower() == ft_base:
                        matching_raw = (raw_name, raw_info)
                        break
                
                if matching_raw:
                    raw_name, raw_info = matching_raw
                    self.logger.info(f"\n{'='*60}")
                    self.compare_models(ft_name, raw_name)
                    comparisons_made += 1
                else:
                    self.logger.warning(f"⚠️ No matching raw model found for {ft_name} (base: {ft_base})")
            
            if comparisons_made == 0:
                self.logger.warning("No model comparisons could be made")
            else:
                self.logger.info(f"\n✅ Completed {comparisons_made} model comparisons")
                
        except Exception as e:
            self.logger.error(f"Error comparing all models: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    def get_model(self, model_info: Dict, gpu_id: int) -> Tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """Get a model from cache or load it if not cached"""
        cache_key = f"{model_info['name']}_gpu_{gpu_id}"
        if cache_key not in self.model_cache:
            model, tokenizer = self._load_model_on_gpu(model_info, gpu_id)
            if model is None or tokenizer is None:
                return None, None
            self.model_cache[cache_key] = (model, tokenizer)
        return self.model_cache[cache_key]
    
    def _generate_urls_on_gpu(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, 
                             prompt: str, num_generations: int, batch_size: int = 8, 
                             gpu_id: int = 0, progress_tracker=None, model_name: str = "", 
                             website: str = "") -> List[str]:
        """Generate URLs on a specific GPU with batching and progress tracking"""
        try:
            with self.gpu_locks[gpu_id]:
                torch.cuda.set_device(gpu_id)
                device = torch.device(f"cuda:{gpu_id}")
                
                all_generated_urls = []
                completed_generations = 0
                
                # Process in batches
                for i in range(0, num_generations, batch_size):
                    batch_size_actual = min(batch_size, num_generations - i)
                    batch_prompts = [prompt] * batch_size_actual
                    
                    # Update progress
                    if progress_tracker:
                        progress_tracker.update_task_progress(completed_generations, num_generations, model_name, website)
                    
                    # Set padding token if not already set
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token
                    
                    # Tokenize batch
                    inputs = tokenizer(
                        batch_prompts, 
                        return_tensors="pt", 
                        truncation=True, 
                        max_length=256,
                        padding=True
                    )
                    
                    # Move to GPU
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    # Generate
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=50,
                            temperature=0.7,
                            do_sample=True,
                            pad_token_id=tokenizer.eos_token_id,
                            use_cache=True,
                            repetition_penalty=1.1,
                            early_stopping=True
                        )
                    
                    # Decode batch
                    for j, output in enumerate(outputs):
                        response = tokenizer.decode(output, skip_special_tokens=True)
                        prompt_length = len(batch_prompts[j])
                        generated_text = response[prompt_length:].strip()
                        all_generated_urls.append(generated_text)
                        completed_generations += 1
                    
                    # Clear cache after each batch
                    torch.cuda.empty_cache()
                
                # Final progress update
                if progress_tracker:
                    progress_tracker.update_task_progress(num_generations, num_generations, model_name, website)
                
                return all_generated_urls
                
        except Exception as e:
            self.logger.error(f"Error generating URLs on GPU {gpu_id}: {e}")
            return [""] * num_generations
    
    def generate_urls(self, model_info: Dict, prompt: str, num_generations: int, 
                     gpu_id: int, batch_size: int = 8, progress_tracker=None, 
                     model_name: str = "", website: str = "") -> List[str]:
        """Generate URLs using a specific model on a specific GPU"""
        model, tokenizer = self.get_model(model_info, gpu_id)
        if model is None or tokenizer is None:
            return [""] * num_generations
        
        return self._generate_urls_on_gpu(
            model, tokenizer, prompt, num_generations, batch_size, gpu_id, 
            progress_tracker, model_name, website
        )
    
    def get_gpu_model_assignments(self) -> Dict[int, List[Dict]]:
        """Get balanced GPU model assignments"""
        models_per_gpu = len(self.models) // self.num_gpus
        remaining_models = len(self.models) % self.num_gpus
        
        gpu_model_assignments = {}
        model_index = 0
        
        for gpu_id in range(self.num_gpus):
            num_models_for_gpu = models_per_gpu + (1 if gpu_id < remaining_models else 0)
            gpu_model_assignments[gpu_id] = self.models[model_index:model_index + num_models_for_gpu]
            model_index += num_models_for_gpu
        
        return gpu_model_assignments
    
    def clear_cache(self):
        """Clear model cache to free memory"""
        self.model_cache.clear()
        torch.cuda.empty_cache()
        self.logger.info("Model cache cleared")
    
    def get_model_count(self) -> int:
        """Get total number of models"""
        return len(self.models)
    
    def get_models(self) -> List[Dict]:
        """Get list of all models"""
        return self.models.copy() 