#!/usr/bin/env python3
import sys
from pathlib import Path

# Run from anywhere: put the project root on the path, as the other scripts do.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset_loader import DatasetLoader
from src.models.qlora_model import QLoRAModel

"""
Pre-Training Validation Script
Tests all components before launching fine-tuning

Run in notebook cell or: python scripts/test_before_training.py
"""

import sys
import torch
import yaml
import json
from pathlib import Path
from collections import Counter
import re

# Ensure we're in project root
import os
if 'scripts' in os.getcwd():
    os.chdir('..')

print(f"Working directory: {os.getcwd()}")

# Import directly from files instead of module
exec(open('src/data/dataset_loader.py').read())
exec(open('src/models/qlora_model.py').read())


class PreTrainingValidator:
    """Comprehensive validation before training"""

    def __init__(self):
        self.loader = DatasetLoader()
        self.results = {}

    def print_header(self, text):
        print("\n" + "="*80)
        print(f" {text}")
        print("="*80 + "\n")

    def print_section(self, text):
        print(f"\n{'─'*80}")
        print(f"  {text}")
        print(f"{'─'*80}\n")

    # ========================================================================
    # TEST 1: DATASET INTEGRITY
    # ========================================================================

    def test_dataset_integrity(self, task_key):
        """Test 1: Validate dataset format and structure"""
        self.print_section(f"TEST 1: Dataset Integrity - {task_key.upper()}")

        try:
            # Load dataset
            dataset = self.loader.load_task_dataset(task_key)

            # Check splits
            required_splits = ['train', 'valid', 'test']
            available_splits = list(dataset.keys())

            # Accept 'validation' as 'valid'
            if 'validation' in available_splits and 'valid' not in available_splits:
                available_splits.append('valid')

            missing_splits = [s for s in required_splits if s not in available_splits]

            if missing_splits:
                print(f"  [WARNING] Missing splits: {missing_splits}")
            else:
                print(f"  [OK] All required splits present")

            # Check non-empty
            empty_splits = [s for s in dataset.keys() if len(dataset[s]) == 0]
            if empty_splits:
                print(f"  [ERROR] Empty splits: {empty_splits}")
                return False
            else:
                print(f"  [OK] All splits contain data")

            # Print sizes
            print("\n  Split sizes:")
            for split in dataset.keys():
                print(f"    {split}: {len(dataset[split]):,} samples")

            return True

        except Exception as e:
            print(f"  [ERROR] Failed to load dataset: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # TEST 2: FORMAT VALIDATION
    # ========================================================================

    def test_format_validation(self, task_key):
        """Test 2: Validate Llama 3.1 chat format"""
        self.print_section(f"TEST 2: Format Validation - {task_key.upper()}")

        try:
            dataset = self.loader.load_task_dataset(task_key)

            # Load task config
            with open("data/dataset_config.json", "r") as f:
                task_config = json.load(f)[task_key]

            expected_labels = task_config.get('labels')

            # Sample validation
            print("  Checking 10 random samples...")
            import random
            indices = random.sample(range(len(dataset['train'])), min(10, len(dataset['train'])))

            format_errors = 0
            label_errors = 0
            structure_ok = 0

            for idx in indices:
                sample = dataset['train'][idx]['text']

                # Check required tokens
                required_tokens = [
                    '<|begin_of_text|>',
                    '<|start_header_id|>system<|end_header_id|>',
                    '<|start_header_id|>user<|end_header_id|>',
                    '<|start_header_id|>assistant<|end_header_id|>',
                    '<|eot_id|>'
                ]

                missing = [t for t in required_tokens if t not in sample]
                if missing:
                    format_errors += 1
                    continue

                structure_ok += 1

                # Extract assistant response
                if "<|start_header_id|>assistant<|end_header_id|>" in sample:
                    assistant_part = sample.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
                    assistant_response = assistant_part.split("<|eot_id|>")[0].strip()

                    # Validate labels if applicable
                    if expected_labels:
                        if task_key == "ner":
                            # NER: Check entity types
                            lines = assistant_response.split('\n')
                            for line in lines:
                                if ',' in line:
                                    entity_type = line.rsplit(',', 1)[1].strip()
                                    if entity_type not in expected_labels:
                                        label_errors += 1
                                        break
                        else:
                            # Classification: Check first line
                            label = assistant_response.split('\n')[0].strip()
                            if label not in expected_labels:
                                label_errors += 1

            print(f"\n  Results:")
            print(f"    Structure valid: {structure_ok}/10")
            print(f"    Format errors: {format_errors}")
            print(f"    Label errors: {label_errors}")

            if format_errors == 0 and label_errors == 0:
                print(f"\n  [OK] Format validation passed")
                return True
            else:
                print(f"\n  [ERROR] Format validation failed")
                return False

        except Exception as e:
            print(f"  [ERROR] Validation failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # TEST 3: LABEL DISTRIBUTION
    # ========================================================================

    def test_label_distribution(self, task_key):
        """Test 3: Check label balance and distribution"""
        self.print_section(f"TEST 3: Label Distribution - {task_key.upper()}")

        try:
            dataset = self.loader.load_task_dataset(task_key)

            # Load task config
            with open("data/dataset_config.json", "r") as f:
                task_config = json.load(f)[task_key]

            expected_labels = task_config.get('labels')

            if not expected_labels:
                print("  [SKIP] Not a classification task")
                return True

            # Collect labels from all splits
            for split in dataset.keys():
                print(f"\n  Split: {split}")
                labels_found = []

                for example in dataset[split]:
                    sample = example['text']

                    if "<|start_header_id|>assistant<|end_header_id|>" in sample:
                        assistant_part = sample.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
                        assistant_response = assistant_part.split("<|eot_id|>")[0].strip()

                        if task_key == "ner":
                            # NER: Extract entity types
                            lines = assistant_response.split('\n')
                            for line in lines:
                                if ',' in line:
                                    entity_type = line.rsplit(',', 1)[1].strip()
                                    labels_found.append(entity_type)
                        else:
                            # Classification: First line
                            label = assistant_response.split('\n')[0].strip()
                            labels_found.append(label)

                # Count distribution
                counts = Counter(labels_found)
                total = sum(counts.values())

                print(f"    Total samples: {total}")
                print(f"    Distribution:")
                for label in sorted(expected_labels):
                    count = counts.get(label, 0)
                    percentage = (count / total * 100) if total > 0 else 0
                    print(f"      {label}: {count:,} ({percentage:.1f}%)")

                # Check for severe imbalance
                if total > 0:
                    max_count = max(counts.values())
                    min_count = min(counts.values()) if counts.values() else 0
                    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

                    if imbalance_ratio > 10:
                        print(f"    [WARNING] Severe class imbalance detected (ratio: {imbalance_ratio:.1f}:1)")
                    else:
                        print(f"    [OK] Class balance acceptable (ratio: {imbalance_ratio:.1f}:1)")

            return True

        except Exception as e:
            print(f"  [ERROR] Distribution check failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # TEST 4: TOKENIZATION VALIDATION
    # ========================================================================

    def test_tokenization(self, task_key):
        """Test 4: Validate tokenization limits"""
        self.print_section(f"TEST 4: Tokenization - {task_key.upper()}")

        try:
            # Load tokenizer
            print("  Loading tokenizer...")
            qlora = QLoRAModel()
            tokenizer = qlora.load_tokenizer()

            # Load dataset
            dataset = self.loader.load_task_dataset(task_key)

            # Load task config
            with open(f"configs/tasks/{task_key}_config.yaml", "r") as f:
                task_config = yaml.safe_load(f)

            max_length = task_config['max_sequence_length']

            print(f"  Max sequence length: {max_length}")
            print(f"  Checking 50 random samples...")

            import random
            indices = random.sample(range(len(dataset['train'])), min(50, len(dataset['train'])))

            token_counts = []
            over_limit = 0

            for idx in indices:
                sample = dataset['train'][idx]['text']
                tokens = tokenizer.encode(sample)
                token_count = len(tokens)
                token_counts.append(token_count)

                if token_count > max_length:
                    over_limit += 1

            # Statistics
            import numpy as np
            token_counts = np.array(token_counts)

            print(f"\n  Token statistics:")
            print(f"    Mean: {token_counts.mean():.0f}")
            print(f"    Median: {np.median(token_counts):.0f}")
            print(f"    Min: {token_counts.min()}")
            print(f"    Max: {token_counts.max()}")
            print(f"    95th percentile: {np.percentile(token_counts, 95):.0f}")

            print(f"\n  Samples exceeding limit: {over_limit}/50")

            # Special check for SMP
            if task_key == "smp":
                if token_counts.mean() < 200:
                    print(f"  [WARNING] Samples unexpectedly short for stock movement prediction")
                    print(f"  [WARNING] Expected CSV data and tweets, but average only {token_counts.mean():.0f} tokens")
                    print(f"  [RECOMMENDATION] Verify format_stock_movement() is parsing data correctly")

            if over_limit > 0:
                print(f"  [WARNING] {over_limit} samples exceed max_length")
                print(f"  [RECOMMENDATION] Consider increasing max_sequence_length to {int(np.percentile(token_counts, 95))}")
            else:
                print(f"  [OK] All samples within token limit")

            # Cleanup
            del qlora
            del tokenizer
            torch.cuda.empty_cache()

            return True

        except Exception as e:
            print(f"  [ERROR] Tokenization test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


        # AJOUT 1: Détection d'anomalies
        unique_counts = len(set(token_counts))
        if unique_counts < 10 and len(token_counts) >= 50:
            print(f"  [WARNING] Only {unique_counts} unique token counts")
            print(f"  [WARNING] Suspiciously uniform distribution")

        # AJOUT 2: Percentiles détaillés
        print(f"\n  Detailed percentiles:")
        for p in [25, 50, 75, 90, 95, 99]:
            val = np.percentile(token_counts, p)
            print(f"    {p}th: {val:.0f}")

        # AJOUT 3: Samples proches de la limite
        close_to_limit = sum(1 for t in token_counts if t > max_length * 0.9)
        if close_to_limit > 0:
            print(f"\n  [INFO] {close_to_limit} samples use >90% of max_length")

        # AJOUT 4: Vérification contenu (pour SMP)
        if task_key == "smp":
            print(f"\n  Content validation:")
            sample = dataset['train'][indices[0]]['text']

            has_csv = "Historical Price Data:" in sample
            has_tweets = "Social Media" in sample or "sentiment" in sample.lower()

            print(f"    CSV data present: {'Yes' if has_csv else 'No'}")
            print(f"    Social data present: {'Yes' if has_tweets else 'No'}")

            if not has_csv:
                print(f"  [ERROR] Missing CSV data in samples")
                return False

    # ========================================================================
    # TEST 5: MODEL LOADING (OPTIONAL - HEAVY)
    # ========================================================================

    def test_model_loading(self, task_key, skip=False):
        """Test 5: Verify model can be loaded (can be skipped to save time)"""
        self.print_section(f"TEST 5: Model Loading - {task_key.upper()}")

        if skip:
            print("  [SKIP] Model loading test skipped (use --full to enable)")
            return True

        try:
            # Load task config
            with open(f"configs/tasks/{task_key}_config.yaml", "r") as f:
                task_config = yaml.safe_load(f)

            # Check GPU availability
            if not torch.cuda.is_available():
                print("  [ERROR] CUDA not available. Training requires GPU.")
                return False

            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")

            # Check memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  GPU Memory: {gpu_memory:.1f} GB")

            if gpu_memory < 12:
                print(f"  [WARNING] Low GPU memory. Recommended: 16GB+")
            else:
                print(f"  [OK] Sufficient GPU memory")

            # Try loading model
            print("\n  Loading model with QLoRA (this may take a few minutes)...")
            qlora = QLoRAModel()

            try:
                model = qlora.load_model(task_config)
                print("\n  [OK] Model loaded successfully")

                # Clean up
                del model
                del qlora
                torch.cuda.empty_cache()

                return True

            except Exception as e:
                print(f"\n  [ERROR] Model loading failed: {e}")
                return False

        except Exception as e:
            print(f"  [ERROR] Test failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # TEST 6: TRAINING CONFIGURATION
    # ========================================================================

    def test_training_config(self, task_key):
        """Test 6: Validate training configuration"""
        self.print_section(f"TEST 6: Training Config - {task_key.upper()}")

        try:
            # Load task config
            with open(f"configs/tasks/{task_key}_config.yaml", "r") as f:
                task_config = yaml.safe_load(f)

            # Display config
            print("  Task Configuration:")
            print(f"    Task name: {task_config['task_name']}")
            print(f"    Adapter name: {task_config['adapter_name']}")
            print(f"    Dataset: {task_config['dataset_path']}")

            print("\n  LoRA Configuration:")
            lora = task_config['lora']
            print(f"    r: {lora['r']}")
            print(f"    alpha: {lora['lora_alpha']}")

            print("\n  Training Configuration:")
            training = task_config['training_args']
            print(f"    Epochs: {training['num_epochs']}")
            print(f"    Learning rate: {training['learning_rate']}")
            print(f"    Batch size: {training['per_device_train_batch_size']}")
            print(f"    Gradient accumulation: {training['gradient_accumulation_steps']}")

            # Calculate effective batch size
            effective_batch = training['per_device_train_batch_size'] * training['gradient_accumulation_steps']
            print(f"    Effective batch size: {effective_batch}")

            # Estimate training steps
            dataset = self.loader.load_task_dataset(task_key)
            train_size = len(dataset['train'])
            steps_per_epoch = train_size // effective_batch
            total_steps = steps_per_epoch * training['num_epochs']

            print(f"\n  Training Estimates:")
            print(f"    Training samples: {train_size:,}")
            print(f"    Steps per epoch: {steps_per_epoch}")
            print(f"    Total steps: {total_steps}")
            print(f"    Eval every: {training['eval_steps']} steps")
            print(f"    Save every: {training['save_steps']} steps")

            # Check if config is reasonable
            warnings = []

            if effective_batch < 8:
                warnings.append("Very small effective batch size")

            if training['learning_rate'] > 1e-3:
                warnings.append("Learning rate might be too high")

            if training['num_epochs'] > 5 and train_size < 1000:
                warnings.append("High epochs for small dataset (overfitting risk)")

            if warnings:
                print(f"\n  [WARNING] Configuration concerns:")
                for w in warnings:
                    print(f"    - {w}")
            else:
                print(f"\n  [OK] Configuration looks reasonable")

            return True

        except Exception as e:
            print(f"  [ERROR] Config validation failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # TEST 7: SAMPLE INSPECTION
    # ========================================================================

    def test_sample_inspection(self, task_key):
        """Test 7: Inspect actual training samples"""
        self.print_section(f"TEST 7: Sample Inspection - {task_key.upper()}")

        try:
            dataset = self.loader.load_task_dataset(task_key)

            print("  Displaying 2 training samples:\n")

            import random
            indices = random.sample(range(len(dataset['train'])), min(2, len(dataset['train'])))

            for i, idx in enumerate(indices, 1):
                sample = dataset['train'][idx]['text']

                print(f"  {'─'*76}")
                print(f"  SAMPLE {i} (index: {idx})")
                print(f"  {'─'*76}\n")

                # Pretty print with line numbers
                lines = sample.split('\n')
                for line_num, line in enumerate(lines, 1):
                    if line.strip():
                        # Truncate very long lines
                        display_line = line if len(line) <= 70 else line[:67] + "..."
                        print(f"  {line_num:2d} | {display_line}")

                print(f"\n  Length: {len(sample)} characters")
                print()

            return True

        except Exception as e:
            print(f"  [ERROR] Sample inspection failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================================
    # MAIN VALIDATION RUNNER
    # ========================================================================

    def validate_task(self, task_key, skip_model_test=True):
        """Run all validation tests for a task"""
        self.print_header(f"VALIDATING TASK: {task_key.upper()}")

        tests = [
            ("Dataset Integrity", lambda: self.test_dataset_integrity(task_key)),
            ("Format Validation", lambda: self.test_format_validation(task_key)),
            ("Label Distribution", lambda: self.test_label_distribution(task_key)),
            ("Tokenization", lambda: self.test_tokenization(task_key)),
            ("Model Loading", lambda: self.test_model_loading(task_key, skip=skip_model_test)),
            ("Training Config", lambda: self.test_training_config(task_key)),
            ("Sample Inspection", lambda: self.test_sample_inspection(task_key)),
        ]

        results = {}

        for test_name, test_func in tests:
            try:
                passed = test_func()
                results[test_name] = passed
            except Exception as e:
                print(f"\n  [ERROR] Test crashed: {e}")
                import traceback
                traceback.print_exc()
                results[test_name] = False

        # Summary
        self.print_section("TEST SUMMARY")

        passed_count = sum(results.values())
        total_count = len(results)

        for test_name, passed in results.items():
            status = "[PASS]" if passed else "[FAIL]"
            print(f"  {status} {test_name}")

        print(f"\n  Total: {passed_count}/{total_count} tests passed")

        if passed_count == total_count:
            print("\n  [OK] Task is ready for training")
            return True
        else:
            print("\n  [ERROR] Task has validation issues")
            return False

    def validate_all_tasks(self, skip_model_test=True):
        """Validate all tasks"""
        self.print_header("PRE-TRAINING VALIDATION - ALL TASKS")

        # Get available tasks
        tasks = list(self.loader.metadata.keys())

        print(f"Found {len(tasks)} tasks: {', '.join(tasks)}\n")

        overall_results = {}

        for task_key in tasks:
            passed = self.validate_task(task_key, skip_model_test=skip_model_test)
            overall_results[task_key] = passed

        # Final summary
        self.print_header("FINAL SUMMARY")

        for task_key, passed in overall_results.items():
            status = "[READY]" if passed else "[NOT READY]"
            print(f"  {status} {task_key.upper()}")

        passed_count = sum(overall_results.values())
        total_count = len(overall_results)

        print(f"\n  Tasks ready for training: {passed_count}/{total_count}")

        if passed_count == total_count:
            print("\n" + "="*80)
            print("  ALL TASKS READY - YOU CAN START TRAINING")
            print("="*80 + "\n")
        else:
            print("\n" + "="*80)
            print("  SOME TASKS HAVE ISSUES - REVIEW OUTPUT ABOVE")
            print("="*80 + "\n")


# ============================================================================
# USAGE IN NOTEBOOK
# ============================================================================

print("="*80)
print(" PRE-TRAINING VALIDATION TOOL")
print("="*80)
print("\nUsage:")
print("  # Quick validation (skips heavy model loading)")
print("  validator = PreTrainingValidator()")
print("  validator.validate_all_tasks(skip_model_test=True)")
print()
print("  # Full validation (includes model loading - slower)")
print("  validator.validate_all_tasks(skip_model_test=False)")
print()
print("  # Validate single task")
print("  validator.validate_task('sa', skip_model_test=True)")
print("="*80 + "\n")

# Auto-run validation
validator = PreTrainingValidator()
validator.validate_all_tasks(skip_model_test=False)
