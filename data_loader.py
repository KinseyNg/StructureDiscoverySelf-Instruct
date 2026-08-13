import json
import os
import pandas as pd
from typing import List, Dict, Tuple
from datasets import Dataset
import torch
from transformers import AutoTokenizer
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DialogDataLoader:
    def __init__(self, data_dir: str = "datasource"):
        self.data_dir = data_dir
        self.dialog_pairs = []
        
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
        
        # Add special tokens if they don't exist
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Format data for causal language modeling
        formatted_data = []
        
        for pair in tqdm(dialog_pairs, desc="Formatting dialog pairs"):
            # Create input-output format for training
            text = f"Input: {pair['input']}\nOutput: {pair['output']}"
            formatted_data.append({"text": text})
        
        # Create dataset
        dataset = Dataset.from_list(formatted_data)
        
        def tokenize_function(examples):
            # Tokenize the text with proper padding and truncation
            tokenized = tokenizer(
                examples["text"],
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors=None
            )
            
            # For causal LM, labels are the same as input_ids
            # But we need to replace padding tokens with -100 in labels
            labels = []
            for input_ids in tokenized["input_ids"]:
                label_seq = []
                for token_id in input_ids:
                    if token_id == tokenizer.pad_token_id:
                        label_seq.append(-100)  # Ignore padding tokens in loss
                    else:
                        label_seq.append(token_id)
                labels.append(label_seq)
            
            tokenized["labels"] = labels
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
    
    def get_model_specific_tokenizer(self, model_name: str) -> str:
        """Get the appropriate tokenizer for each model"""
        tokenizer_mapping = {
            "distilgpt2": "distilgpt2",
            "gpt2": "gpt2",
            "llama-2-7b": "NousResearch/Llama-2-7b-hf",
            "llama-2-13b": "NousResearch/Llama-2-13b-hf",
            "llama-2-33b": "NousResearch/Llama-2-33b-hf",
            "falcon-7b": "tiiuae/falcon-7b",
            "deepseek-moe": "deepseek-ai/deepseek-moe-16b-base"
        }
        
        return tokenizer_mapping.get(model_name.lower(), "gpt2")
    
    def load_and_prepare_data(self, model_name: str) -> Tuple[Dataset, Dataset, Dataset]:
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

class DialogDataCollator:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __call__(self, examples):
        # Extract input_ids and labels
        input_ids = [example['input_ids'] for example in examples]
        labels = [example['labels'] for example in examples]
        
        # Pad input_ids and labels to the same length
        input_ids = self.tokenizer.pad(
            {'input_ids': input_ids}, 
            padding=True, 
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt'
        )['input_ids']
        
        # Pad labels - use -100 for padding tokens (ignored in loss calculation)
        max_len = input_ids.shape[1]
        padded_labels = []
        
        for label_seq in labels:
            if len(label_seq) < max_len:
                # Pad with -100 (ignored by CrossEntropyLoss)
                padded_seq = label_seq + [-100] * (max_len - len(label_seq))
            else:
                # Truncate if too long
                padded_seq = label_seq[:max_len]
            padded_labels.append(padded_seq)
        
        labels = torch.tensor(padded_labels, dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': (input_ids != self.tokenizer.pad_token_id).long(),
            'labels': labels
        }

if __name__ == "__main__":
    # Test the data loader
    loader = DialogDataLoader()
    train_data, val_data, test_data, tokenizer = loader.load_and_prepare_data("gpt2")
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")
    print(f"Tokenizer vocab size: {len(tokenizer)}") 