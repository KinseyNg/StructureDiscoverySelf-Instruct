#!/usr/bin/env python3
"""
Simple data loader that properly handles tokenization and padding
"""

import json
import os
import torch
from typing import List, Dict, Tuple
from datasets import Dataset
from transformers import AutoTokenizer
from tqdm import tqdm
import logging
import glob

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleDialogDataLoader:
    def __init__(self, data_dir: str = "datasource"):
        self.data_dir = data_dir
        
    def load_json_files(self) -> List[Dict]:
        """Load all JSON files from the datasource directory"""
        json_files = [f for f in os.listdir(self.data_dir) if f.endswith('.json') and f != 'extraction_summary.json']
        logger.info(f"Found {len(json_files)} JSON files to process")
        
        all_dialog_pairs = []
        
        for filename in tqdm(json_files, desc="Loading JSON files"):
            filepath = os.path.join(self.data_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if 'dialog_pairs' in data:
                        for pair in data['dialog_pairs']:
                            all_dialog_pairs.append({
                                'input': pair['input'],
                                'output': pair['output'],
                                'source_file': filename
                            })
            except Exception as e:
                logger.warning(f"Error loading {filename}: {e}")
                continue
                
        logger.info(f"Loaded {len(all_dialog_pairs)} dialog pairs")
        return all_dialog_pairs
    
    def prepare_training_data(self, dialog_pairs: List[Dict], tokenizer_name: str) -> Dataset:
        """Prepare data for training with proper formatting"""
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Set pad token if not present
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                # Fallback to a safe default
                tokenizer.pad_token = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                logger.warning(f"Using fallback pad token ID: {tokenizer.pad_token}")
        
        # Format data for causal language modeling
        formatted_data = []
        
        for pair in tqdm(dialog_pairs, desc="Formatting dialog pairs"):
            # Create input-output format for training
            text = f"Input: {pair['input']}\nOutput: {pair['output']}"
            formatted_data.append({"text": text})
        
        # Create dataset
        dataset = Dataset.from_list(formatted_data)
        
        def tokenize_function(examples):
            # Tokenize without padding first
            tokenized = tokenizer(
                examples["text"],
                truncation=True,
                padding=False,
                max_length=512,
                return_tensors=None
            )
            
            # Validate token IDs are within vocabulary range
            vocab_size = len(tokenizer)
            for i, input_ids in enumerate(tokenized["input_ids"]):
                # Filter out any token IDs that are out of range
                valid_ids = [tid for tid in input_ids if 0 <= tid < vocab_size]
                if len(valid_ids) != len(input_ids):
                    logger.warning(f"Found {len(input_ids) - len(valid_ids)} invalid token IDs in sequence {i}")
                tokenized["input_ids"][i] = valid_ids
            
            # For causal LM, labels are the same as input_ids
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized
        
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return tokenized_dataset, tokenizer
    
    def split_data(self, dataset: Dataset, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[Dataset, Dataset, Dataset]:
        """Split dataset into train, validation, and test sets"""
        dataset = dataset.shuffle(seed=42)
        
        total_size = len(dataset)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)
        
        train_dataset = dataset.select(range(train_size))
        val_dataset = dataset.select(range(train_size, train_size + val_size))
        test_dataset = dataset.select(range(train_size + val_size, total_size))
        
        logger.info(f"Data split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return train_dataset, val_dataset, test_dataset
    
    def load_and_prepare_data(self, model_name: str) -> Tuple[Dataset, Dataset, Dataset, AutoTokenizer]:
        """Main method to load and prepare data for training"""
        # Load dialog pairs
        dialog_pairs = self.load_json_files()
        
        # Get appropriate tokenizer
        tokenizer_name = self.get_model_specific_tokenizer(model_name)
        
        # Prepare training data
        dataset, tokenizer = self.prepare_training_data(dialog_pairs, tokenizer_name)
        
        # Split data
        train_dataset, val_dataset, test_dataset = self.split_data(dataset)
        
        return train_dataset, val_dataset, test_dataset, tokenizer

    def get_model_specific_tokenizer(self, model_name: str) -> str:
        """Get the appropriate tokenizer for each model"""
        tokenizer_mapping = {
            "distilgpt2": "distilgpt2",
            "gpt2": "gpt2",
            "Qwen/Qwen3-0.6B": "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-4B": "Qwen/Qwen3-4B", 
            "Qwen/Qwen3-32B": "Qwen/Qwen3-32B",
            "Qwen/Qwen3-14B": "Qwen/Qwen3-14B",
            "llama-2-14b": "NousResearch/Llama-2-14b-hf",
            "llama-2-32b": "NousResearch/Llama-2-32b-hf",
            "falcon-7b": "tiiuae/falcon-7b",
            "deepseek-moe": "deepseek-ai/deepseek-moe-16b-base",
            "microsoft/Phi-3-mini-4k-instruct": "microsoft/Phi-3-mini-4k-instruct",
            "phi3-mini": "microsoft/Phi-3-mini-4k-instruct",
            "google/gemma-2b-it": "google/gemma-2b-it",
            "gemma-2b": "google/gemma-2b-it",
            "microsoft/phi-2": "microsoft/phi-2",
            "microsoft-phi2": "microsoft/phi-2",
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        }
        
        return tokenizer_mapping.get(model_name, tokenizer_mapping.get(model_name.lower(), "gpt2"))

    def load_seed_dialog_data(self, data_dir: str, model_name: str):
        """
        Load all JSON files from the given directory (recursively), expecting each JSON to have 'input' and 'output' fields only (lowercase, for --seeddialog mode).
        Returns train/val/test datasets and a tokenizer.
        """
        # Recursively find all JSON files
        json_files = glob.glob(os.path.join(data_dir, '**', '*.json'), recursive=True)
        logger.info(f"[SeedDialog] Found {len(json_files)} JSON files in {data_dir}")
        
        dialog_pairs = []
        for filepath in tqdm(json_files, desc="[SeedDialog] Loading JSON files"):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Accept both list of dicts or single dict
                    if isinstance(data, dict):
                        # Single dialog (should rarely happen, but support it)
                        if 'input' in data and 'output' in data:
                            dialog_pairs.append({'input': data['input'], 'output': data['output'], 'source_file': os.path.basename(filepath)})
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and 'input' in item and 'output' in item:
                                dialog_pairs.append({'input': item['input'], 'output': item['output'], 'source_file': os.path.basename(filepath)})
            except Exception as e:
                logger.warning(f"[SeedDialog] Error loading {filepath}: {e}")
                continue
        logger.info(f"[SeedDialog] Loaded {len(dialog_pairs)} dialog pairs")
        
        # Use the same formatting as prepare_training_data
        def get_model_specific_tokenizer(model_name: str) -> str:
            tokenizer_mapping = {
                "distilgpt2": "distilgpt2",
                "gpt2": "gpt2",
                "Qwen/Qwen3-0.6B": "Qwen/Qwen3-0.6B",
                "Qwen/Qwen3-4B": "Qwen/Qwen3-4B", 
                "Qwen/Qwen3-32B": "Qwen/Qwen3-32B",
                "Qwen/Qwen3-14B": "Qwen/Qwen3-14B",
                "llama-2-14b": "NousResearch/Llama-2-14b-hf",
                "llama-2-32b": "NousResearch/Llama-2-32b-hf",
                "falcon-7b": "tiiuae/falcon-7b",
                "deepseek-moe": "deepseek-ai/deepseek-moe-16b-base",
                "microsoft/Phi-3-mini-4k-instruct": "microsoft/Phi-3-mini-4k-instruct",
                "phi3-mini": "microsoft/Phi-3-mini-4k-instruct",
                "google/gemma-2b-it": "google/gemma-2b-it",
                "gemma-2b": "google/gemma-2b-it",
                "microsoft/phi-2": "microsoft/phi-2",
                "microsoft-phi2": "microsoft/phi-2",
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            }
            return tokenizer_mapping.get(model_name, tokenizer_mapping.get(model_name.lower(), "gpt2"))
        
        tokenizer_name = get_model_specific_tokenizer(model_name)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                # Fallback to a safe default
                tokenizer.pad_token = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                logger.warning(f"Using fallback pad token ID: {tokenizer.pad_token}")
        
        formatted_data = []
        for pair in tqdm(dialog_pairs, desc="[SeedDialog] Formatting dialog pairs"):
            text = f"Input: {pair['input']}\nOutput: {pair['output']}"
            formatted_data.append({"text": text})
        dataset = Dataset.from_list(formatted_data)
        
        def tokenize_function(examples):
            tokenized = tokenizer(
                examples["text"],
                truncation=True,
                padding=False,
                max_length=512,
                return_tensors=None
            )
            
            # Validate token IDs are within vocabulary range
            vocab_size = len(tokenizer)
            for i, input_ids in enumerate(tokenized["input_ids"]):
                # Filter out any token IDs that are out of range
                valid_ids = [tid for tid in input_ids if 0 <= tid < vocab_size]
                if len(valid_ids) != len(input_ids):
                    logger.warning(f"Found {len(input_ids) - len(valid_ids)} invalid token IDs in sequence {i}")
                tokenized["input_ids"][i] = valid_ids
            
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        # Split
        total_size = len(tokenized_dataset)
        train_size = int(total_size * 0.8)
        val_size = int(total_size * 0.1)
        train_dataset = tokenized_dataset.select(range(train_size))
        val_dataset = tokenized_dataset.select(range(train_size, train_size + val_size))
        test_dataset = tokenized_dataset.select(range(train_size + val_size, total_size))
        logger.info(f"[SeedDialog] Data split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        return train_dataset, val_dataset, test_dataset, tokenizer

class SimpleDataCollator:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __call__(self, examples):
        # Extract input_ids and labels
        input_ids = [example['input_ids'] for example in examples]
        labels = [example['labels'] for example in examples]
        
        # Ensure all sequences are within max_length
        processed_input_ids = []
        processed_labels = []
        
        for input_seq, label_seq in zip(input_ids, labels):
            # Ensure sequences are lists
            if not isinstance(input_seq, list):
                input_seq = input_seq.tolist() if hasattr(input_seq, 'tolist') else list(input_seq)
            if not isinstance(label_seq, list):
                label_seq = label_seq.tolist() if hasattr(label_seq, 'tolist') else list(label_seq)
            
            # Truncate if too long
            if len(input_seq) > self.max_length:
                input_seq = input_seq[:self.max_length]
                label_seq = label_seq[:self.max_length]
            
            # Ensure sequences are not empty
            if len(input_seq) == 0:
                logger.warning("Found empty sequence, skipping")
                continue
                
            processed_input_ids.append(input_seq)
            processed_labels.append(label_seq)
        
        # Handle empty batch
        if not processed_input_ids:
            logger.error("No valid sequences in batch")
            # Return a minimal valid batch
            dummy_seq = [self.tokenizer.pad_token_id] * min(64, self.max_length)
            return {
                'input_ids': torch.tensor([dummy_seq], dtype=torch.long),
                'attention_mask': torch.tensor([[1] * len(dummy_seq)], dtype=torch.long),
                'labels': torch.tensor([dummy_seq], dtype=torch.long)
            }
        
        # Find the maximum length in this batch (but cap at max_length)
        max_len = max(len(ids) for ids in processed_input_ids)
        max_len = min(max_len, self.max_length)
        
        # Pad all sequences to the same length
        padded_input_ids = []
        padded_labels = []
        
        for input_seq, label_seq in zip(processed_input_ids, processed_labels):
            # Pad if too short
            if len(input_seq) < max_len:
                padding_length = max_len - len(input_seq)
                input_seq = input_seq + [self.tokenizer.pad_token_id] * padding_length
                label_seq = label_seq + [-100] * padding_length  # -100 is ignored in loss
            
            padded_input_ids.append(input_seq)
            padded_labels.append(label_seq)
        
        # Convert to tensors with explicit dtype and device placement
        try:
            input_ids = torch.tensor(padded_input_ids, dtype=torch.long)
            labels = torch.tensor(padded_labels, dtype=torch.long)
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
            
            # Verify tensor shapes are consistent
            if input_ids.shape != labels.shape:
                logger.error(f"Shape mismatch: input_ids {input_ids.shape} vs labels {labels.shape}")
                raise ValueError("Input and label shapes must match")
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels
            }
        except Exception as e:
            logger.error(f"Error creating tensors: {e}")
            logger.error(f"Input IDs shape: {[len(seq) for seq in padded_input_ids]}")
            logger.error(f"Labels shape: {[len(seq) for seq in padded_labels]}")
            raise

if __name__ == "__main__":
    # Test the simple data loader
    loader = SimpleDialogDataLoader()
    train_data, val_data, test_data, tokenizer = loader.load_and_prepare_data("gpt2")
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    
    # Test the collator
    collator = SimpleDataCollator(tokenizer)
    batch = [train_data[i] for i in range(2)]
    collated = collator(batch)
    print(f"Collated batch keys: {collated.keys()}")
    print(f"Input IDs shape: {collated['input_ids'].shape}")
    print(f"Labels shape: {collated['labels'].shape}")
    print(f"Attention mask shape: {collated['attention_mask'].shape}") 