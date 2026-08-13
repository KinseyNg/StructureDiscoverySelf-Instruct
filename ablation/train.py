#!/usr/bin/env python3
"""
Single-model training script for the ablation study.

This is a simplified, self-contained adaptation of the project train_models.py:
  - Python 3.8 is allowed.
  - --data-dir selects the generated dataset directory.
  - --model selects either microsoft-phi2 or tinyllama.
  - Output is written to output/{model_name}_fixed_{timestamp}.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Allow this script (inside ablation/) to import the project data loader.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from simple_data_loader import SimpleDialogDataLoader, SimpleDataCollator

os.environ["TOKENIZERS_PARALLELISM"] = "false"


MODEL_CONFIGS = {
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
        "target_modules": [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "trust_remote_code": True,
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
        "target_modules": [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "trust_remote_code": False,
    },
}


def get_huggingface_token() -> str:
    """Best-effort Hugging Face token lookup."""
    token = os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    for token_path in [
        Path.home() / ".huggingface" / "token",
        Path.home() / ".cache" / "huggingface" / "token",
        Path("/home/kinseyng/.cache/huggingface/token"),
    ]:
        if token_path.exists():
            with open(token_path, "r", encoding="utf-8") as f:
                token = f.read().strip()
            if token:
                return token
    return None


def train(model_key: str, data_dir: str, output_dir: str, gpu_id: int = 0):
    if model_key not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model '{model_key}'. Choose from {list(MODEL_CONFIGS.keys())}."
        )

    config = MODEL_CONFIGS[model_key].copy()
    model_name = config["model_name"]

    print(f"🚀 Training {model_key} ({model_name}) on dataset {data_dir}")
    print(f"   Output directory: {output_dir}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0"
    torch.cuda.set_device(device)

    # Load data
    print("📂 Loading dataset...")
    loader = SimpleDialogDataLoader(data_dir=data_dir)
    train_dataset, val_dataset, test_dataset, tokenizer = loader.load_and_prepare_data(
        model_name
    )
    print(
        f"✅ Data loaded: train={len(train_dataset)}, val={len(val_dataset)}, "
        f"test={len(test_dataset)}"
    )

    # Load model
    print(f"🧠 Loading base model {model_name}...")
    model_kwargs = {
        "pretrained_model_name_or_path": model_name,
        "torch_dtype": torch.float16,
        "device_map": {"": device},
    }

    token = get_huggingface_token()
    if token:
        model_kwargs["use_auth_token"] = token
        os.environ["HUGGINGFACE_TOKEN"] = token

    if config.get("trust_remote_code"):
        model_kwargs["trust_remote_code"] = True

    if config.get("load_in_4bit"):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
    print("✅ Base model loaded")

    # LoRA
    print("🔧 Applying LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
    )
    if config.get("load_in_4bit"):
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Collator
    data_collator = SimpleDataCollator(tokenizer, max_length=config["max_length"])

    # Training arguments
    Path(output_dir).mkdir(parents=True, exist_ok=True)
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
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to="tensorboard",
        dataloader_persistent_workers=True,
        bf16=torch.cuda.is_bf16_supported(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("🏋️  Starting training...")
    trainer.train()
    trainer.save_model()
    print(f"✅ Training complete. Model saved to {output_dir}")

    # Record the run for the orchestrator
    manifest_path = Path("output/training_runs.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    if manifest_path.exists():
        try:
            runs = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            runs = []
    runs.append(
        {
            "model_key": model_key,
            "model_name": model_name,
            "data_dir": data_dir,
            "output_dir": output_dir,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        }
    )
    manifest_path.write_text(json.dumps(runs, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="Train Phi-2 or TinyLlama for the ablation study."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model to train.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing generated dialog JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the output directory. Default: output/{model}_fixed_{timestamp}.",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU device ID to use.",
    )
    args = parser.parse_args()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"output/{args.model}_fixed_{timestamp}"

    train(args.model, args.data_dir, output_dir, gpu_id=args.gpu_id)


if __name__ == "__main__":
    main()
