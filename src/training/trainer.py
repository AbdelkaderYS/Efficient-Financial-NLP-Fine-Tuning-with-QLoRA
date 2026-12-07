"""
Task Trainer
Gère l'entraînement d'un adaptateur pour une tâche spécifique
"""

import torch
import yaml
from pathlib import Path
from transformers import EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig

from src.models.qlora_model import QLoRAModel
from src.data.dataset_loader import DatasetLoader
from src.utils.training_monitor import TrainingMonitor
from src.training.callbacks import MonitoringCallback


class TaskTrainer:
    """Train QLoRA adapter for a specific task"""

    def __init__(self, task_key: str):
        self.task_key = task_key

        # Load task config
        config_path = f"configs/tasks/{task_key}_config.yaml"
        with open(config_path, "r") as f:
            self.task_config = yaml.safe_load(f)

        # Initialize components
        self.qlora_model = QLoRAModel()
        self.data_loader = DatasetLoader()

    def create_training_config(self, output_dir: str):
        """Create SFTConfig for training"""
        tc = self.task_config["training_args"]

        return SFTConfig(
            output_dir=output_dir,
            overwrite_output_dir=True,

            # Training
            num_train_epochs=tc["num_epochs"],
            per_device_train_batch_size=tc["per_device_train_batch_size"],
            per_device_eval_batch_size=tc.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=tc["gradient_accumulation_steps"],

            # Optimizer
            learning_rate=float(tc["learning_rate"]),
            weight_decay=float(tc["weight_decay"]),
            optim="paged_adamw_8bit",
            max_grad_norm=float(tc["max_grad_norm"]),

            # Scheduler
            lr_scheduler_type="cosine_with_restarts",
            warmup_ratio=float(tc["warmup_ratio"]),
            warmup_steps=100,

            # Logging
            logging_steps=tc["logging_steps"],

            # Saving
            save_strategy="steps",
            save_steps=tc["save_steps"],
            save_total_limit=3,

            # Evaluation
            eval_strategy=tc["eval_strategy"],
            eval_steps=tc["eval_steps"],

            # Best model selection
            load_best_model_at_end=tc["load_best_model_at_end"],
            metric_for_best_model=tc["metric_for_best_model"],
            greater_is_better=tc["greater_is_better"],

            # Precision
            fp16=False,
            bf16=True,

            # Data
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            report_to="tensorboard",
            do_eval=True,

            dataset_text_field="text",
            max_length=self.task_config["max_sequence_length"],
        )

    def train(self):
        """Train the model"""
        print(f"\n{'='*70}")
        print(f"TRAINING TASK: {self.task_key.upper()}")
        print(f"{'='*70}\n")

        # Load dataset
        print("[1/5] Loading dataset...")
        dataset = self.data_loader.load_task_dataset(self.task_key)

        # Validate format
        print("\n[2/5] Validating format...")
        if not self.data_loader.validate_format(dataset, self.task_key):
            raise ValueError("Dataset format validation failed!")

        # Load tokenizer early for validation
        print("\n[2.5/5] Loading tokenizer for validation...")
        tokenizer = self.qlora_model.load_tokenizer()

        # Check REAL tokenization on samples
        print("\n[2.6/5] Validating tokenization...")
        import random
        sample_indices = random.sample(range(len(dataset['train'])), min(10, len(dataset['train'])))

        max_len = self.task_config['max_sequence_length']
        over_limit = 0

        for idx in sample_indices:
            sample_text = dataset['train'][idx]['text']
            tokens = tokenizer.encode(sample_text)

            if len(tokens) > max_len:
                over_limit += 1
                if over_limit == 1:  # Print first occurrence
                    print(f"  Sample {idx}: {len(tokens)} tokens > max {max_len}")

        if over_limit > 0:
            print(f"  WARNING: {over_limit}/{len(sample_indices)} samples exceed max length!")
            print(f"     SFTTrainer will automatically truncate during training")
        else:
            print(f"  [OK] All samples within token limit")

        # Load model and tokenizer
        print("\n[3/5] Loading model and tokenizer...")
        model = self.qlora_model.load_model(self.task_config)
        tokenizer = self.qlora_model.load_tokenizer()

        # Ensure pad token is set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = tokenizer.eos_token_id

        # Setup output directory
        output_dir = f"outputs/adapters/{self.task_config['adapter_name']}"
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Create training config
        print("\n[4/5] Creating training configuration...")
        sft_config = self.create_training_config(output_dir)

        print(f"\n  Configuration:")
        print(f"    Max length: {sft_config.max_length}")
        print(f"    Batch size: {sft_config.per_device_train_batch_size}")
        print(f"    Gradient accum: {sft_config.gradient_accumulation_steps}")
        print(f"    Learning rate: {sft_config.learning_rate}")
        print(f"    Epochs: {sft_config.num_train_epochs}")
        print(f"    Eval steps: {sft_config.eval_steps}")

        # Setup monitoring
        monitor = TrainingMonitor(output_dir)
        callback = MonitoringCallback(monitor)

        # Get eval dataset
        eval_dataset = dataset.get("valid", dataset.get("test"))

        # Create trainer
        print("\n[5/5] Creating trainer...")
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=dataset["train"],
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            compute_metrics=None,  # Disabled to avoid OOM
            callbacks=[callback],
        )

        # Add early stopping
        if sft_config.load_best_model_at_end:
            trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=3))
            print("  Early stopping enabled (patience=3)")

        # Train
        print(f"\n{'='*70}")
        print("STARTING TRAINING")
        print(f"{'='*70}\n")

        try:
            # Check if a checkpoint exists to resume training
            resume_from_checkpoint = None
            if any(Path(output_dir).glob("checkpoint-*")):
                checkpoints = list(Path(output_dir).glob("checkpoint-*"))

                # Helper function to safely extract checkpoint number
                def get_checkpoint_number(path):
                    try:
                        return int(path.name.split('-')[1])
                    except (ValueError, IndexError):
                        # Handle non-numeric checkpoints like 'checkpoint-best'
                        return -1

                # Filter only numeric checkpoints
                numeric_checkpoints = [c for c in checkpoints if get_checkpoint_number(c) > 0]

                if numeric_checkpoints:
                    latest = max(numeric_checkpoints, key=get_checkpoint_number)
                    resume_from_checkpoint = str(latest)
                    print(f"[INFO] Resuming training from checkpoint: {resume_from_checkpoint}")
                else:
                    print("[WARN] Found checkpoints but none are numeric, starting fresh")

            # Start training (resume if applicable)
            train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

            print(f"\n{'='*70}")
            print("[OK] TRAINING COMPLETED SUCCESSFULLY")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n{'='*70}")
            print("TRAINING FAILED")
            print(f"{'='*70}")
            print(f"Error: {e}")

            monitor.print_summary()
            monitor.save_metrics()
            raise

        # Save final adapter
        print("[INFO] Saving final adapter...")
        adapter_path = f"{output_dir}/final_adapter"
        model.save_pretrained(adapter_path)
        tokenizer.save_pretrained(adapter_path)

        print(f"[OK] Adapter saved: {adapter_path}")

        # Final summary
        monitor.print_summary()
        monitor.save_metrics()

        return model, tokenizer
