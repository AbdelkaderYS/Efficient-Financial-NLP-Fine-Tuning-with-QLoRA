"""
Dataset Loader for Training
Charge les datasets mergés pour l'entraînement
"""

from datasets import load_from_disk, DatasetDict
from pathlib import Path
import json
import re


class DatasetLoader:
    """Load merged datasets for training"""

    def __init__(self):
        # Load metadata
        with open("data/formatted/metadata.json", "r") as f:
            self.metadata = json.load(f)

    def load_task_dataset(self, task_key: str) -> DatasetDict:
        """
        Load merged dataset for a specific task

        Args:
            task_key: Task identifier (sa, hc, ner, qa, smp)

        Returns:
            DatasetDict with train/valid/test splits
        """
        if task_key not in self.metadata:
            available = list(self.metadata.keys())
            raise ValueError(f"Unknown task: {task_key}. Available: {available}")

        task_info = self.metadata[task_key]
        merged_path = Path(task_info['merged_path'])

        if not merged_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {merged_path}\n"
                f"Run: python scripts/1_format_datasets.py"
            )

        # Load dataset
        dataset = load_from_disk(str(merged_path))

        # Print info
        print(f"[OK] Loaded: {task_key.upper()}")
        print(f"     Path: {merged_path}")
        print(f"     Splits: {list(dataset.keys())}")
        for split in dataset.keys():
            print(f"     {split}: {len(dataset[split]):,} samples")

        return dataset

    def validate_format(self, dataset: DatasetDict, task_key: str) -> bool:
        """Validate Llama 3.1 format with task-specific label validation"""
        print(f"\n{'='*60}")
        print(f"VALIDATING: {task_key.upper()}")
        print(f"{'='*60}")

        if 'train' not in dataset or len(dataset['train']) == 0:
            print("[ERROR] No training data found")
            return False

        # Get task config for labels and max_length
        with open("data/dataset_config.json", "r") as f:
            task_config = json.load(f)[task_key]

        expected_labels = task_config.get('labels')
        max_length = task_config.get('max_length', 2048)

        # Check multiple samples
        print("\nChecking 5 random samples...")
        import random
        indices = random.sample(range(len(dataset['train'])), min(5, len(dataset['train'])))

        issues = []
        valid_labels_found = []

        for idx in indices:
            sample = dataset['train'][idx]['text']

            # 1. Check structure
            required_tokens = [
                '<|begin_of_text|>',
                '<|start_header_id|>system<|end_header_id|>',
                '<|start_header_id|>user<|end_header_id|>',
                '<|start_header_id|>assistant<|end_header_id|>',
                '<|eot_id|>'
            ]

            missing = [t for t in required_tokens if t not in sample]
            if missing:
                issues.append(f"Sample {idx}: Missing tokens {missing}")
                continue

            # 2. Check user text integrity
            if "<|start_header_id|>user<|end_header_id|>" in sample:
                user_part = sample.split("<|start_header_id|>user<|end_header_id|>")[1]
                user_text = user_part.split("<|start_header_id|>assistant<|end_header_id|>")[0].strip()

                if "Answer:" in user_text:
                    issues.append(f"Sample {idx}: User text contains 'Answer:' (potential data leakage)")

                if not user_text or len(user_text) < 10:
                    issues.append(f"Sample {idx}: User text too short or empty ({len(user_text)} chars)")

            # 3. Extract and validate assistant response
            if "<|start_header_id|>assistant<|end_header_id|>" in sample:
                assistant_part = sample.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
                assistant_response = assistant_part.split("<|eot_id|>")[0].strip()

                if not assistant_response:
                    issues.append(f"Sample {idx}: Empty assistant response")
                    continue

                # 4. Task-specific label validation
                if expected_labels:
                    if task_key == "ner":
                        # NER: Extract entity types (last element after comma)
                        lines = assistant_response.split('\n')
                        for line in lines:
                            if ',' in line:
                                parts = line.rsplit(',', 1)
                                if len(parts) == 2:
                                    entity_type = parts[1].strip()
                                    if entity_type not in expected_labels:
                                        issues.append(f"Sample {idx}: Invalid NER type '{entity_type}' (expected: {expected_labels})")
                                    else:
                                        valid_labels_found.append(entity_type)
                    else:
                        # Classification: First line is the label
                        label = assistant_response.split('\n')[0].strip()
                        if label not in expected_labels:
                            issues.append(f"Sample {idx}: Invalid label '{label}' (expected: {expected_labels})")
                        else:
                            valid_labels_found.append(label)

            # 5. Check estimated token count
            estimated_tokens = len(sample) // 4
            if estimated_tokens > max_length:
                issues.append(f"Sample {idx}: Estimated {estimated_tokens} tokens exceeds max {max_length}")

        # Display label distribution
        if valid_labels_found:
            from collections import Counter
            counts = Counter(valid_labels_found)
            print(f"\n  Label distribution in validated samples:")
            for label, count in sorted(counts.items()):
                print(f"    {label}: {count}/{len(valid_labels_found)}")

        if issues:
            print(f"\n[ERROR] VALIDATION FAILED:")
            for issue in issues[:10]:
                print(f"  - {issue}")
            if len(issues) > 10:
                print(f"  ... and {len(issues) - 10} more issues")
            return False

        print("[OK] Format validation passed")
        print(f"{'='*60}\n")
        return True

    def get_task_info(self, task_key: str) -> dict:
        """Get metadata for a task"""
        return self.metadata.get(task_key)

    def list_tasks(self):
        """List all available tasks"""
        print("\nAvailable tasks:")
        for task_key, info in self.metadata.items():
            print(f"  - {task_key}: {info['task_name']}")
            print(f"    Merged samples: {info['merged_sizes']}")
            print(f"    Individual datasets: {len(info['individual_datasets'])}")
