"""
Multi-Dataset Evaluator with Rigorous Entity-Level F1 for NER
"""

import torch
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import re

from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

import evaluate

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, matthews_corrcoef
)


def to_native(obj):
    """Convert numpy types to native Python for JSON serialization"""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_native(item) for item in obj]
    return obj


class SOTAComparableEvaluator:
    """Evaluator with rigorous entity-level evaluation"""

    def __init__(self, task_key: str, adapter_path: str,
                 base_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                 batch_size: int = 8,
                 use_bertscore: bool = True,
                 display_examples: int = 10,
                 live_display: int = 20):

        self.task_key = task_key
        self.adapter_path = Path(adapter_path)
        self.base_model = base_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.use_bertscore = use_bertscore
        self.display_examples = display_examples
        self.live_display = live_display

        with open("data/formatted/metadata.json", "r") as f:
            self.metadata = json.load(f)

        if task_key not in self.metadata:
            raise ValueError(f"Unknown task: {task_key}")

        self.task_info = self.metadata[task_key]
        self.individual_datasets = self.task_info['individual_datasets']

        with open("data/dataset_config.json", "r") as f:
            self.dataset_config = json.load(f)[task_key]

        self.labels = self.dataset_config.get('labels')

        import yaml
        task_config_path = f"configs/tasks/{task_key}_config.yaml"
        with open(task_config_path, "r") as f:
            task_config = yaml.safe_load(f)
        self.max_length = task_config['max_sequence_length']

        self._init_sota_metrics()
        self._load_model()

    def _init_sota_metrics(self):
        """Initialize evaluation metrics"""
        print(f"\n[INFO] Initializing metrics...")

        if self.task_key == 'qa':
            self.squad_metric = evaluate.load("squad")
            print("  [OK] SQuAD loaded")

        if self.use_bertscore and self.task_key == 'qa':
            self.bertscore = evaluate.load("bertscore")
            print("  [OK] BERTScore loaded")

    def _load_model(self):
        """Load model with adapter"""
        print(f"\n[INFO] Loading model...")
        print(f"  Base: {self.base_model}")
        print(f"  Adapter: {self.adapter_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.padding_side = 'left'

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            load_in_4bit=True
        )

        self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()

        print(f"[OK] Model loaded\n")

    def _create_inference_prompt(self, formatted_text: str) -> str:
        """Remove ground truth for inference"""
        if "<|start_header_id|>assistant<|end_header_id|>" in formatted_text:
            parts = formatted_text.split("<|start_header_id|>assistant<|end_header_id|>")
            return parts[0] + "<|start_header_id|>assistant<|end_header_id|>"
        return formatted_text

    def extract_ground_truth(self, formatted_text: str) -> str:
        """Extract ground truth"""
        if "<|start_header_id|>assistant<|end_header_id|>" in formatted_text:
            truth = formatted_text.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
            return truth.split("<|eot_id|>")[0].strip()
        return ""

    def extract_user_input(self, formatted_text: str) -> str:
        """Extract user input for display"""
        if "<|start_header_id|>user<|end_header_id|>" in formatted_text:
            user_part = formatted_text.split("<|start_header_id|>user<|end_header_id|>")[1]
            if "<|eot_id|>" in user_part:
                return user_part.split("<|eot_id|>")[0].strip()
        return ""

    def generate_predictions_batch(self, prompts: List[str], max_new_tokens: int = 50) -> List[str]:
        """Generate predictions"""
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        responses = []
        for output in outputs:
            full_response = self.tokenizer.decode(output, skip_special_tokens=False)

            if "<|start_header_id|>assistant<|end_header_id|>" in full_response:
                parts = full_response.split("<|start_header_id|>assistant<|end_header_id|>")
                response = parts[-1]

                if "<|eot_id|>" in response:
                    response = response.split("<|eot_id|>")[0]

                response = response.strip()
            else:
                response = self.tokenizer.decode(output, skip_special_tokens=True).strip()

            responses.append(response)

        return responses

    def normalize_prediction(self, text: str) -> Optional[str]:
        """Normalize prediction"""
        if not text:
            return None

        text_lower = text.strip().lower()

        if not self.labels:
            return text.strip()

        if set(self.labels) == {"negative", "neutral", "positive"}:
            if any(x in text_lower for x in ['positive', 'pos', 'bullish', 'good']):
                return "positive"
            elif any(x in text_lower for x in ['negative', 'neg', 'bearish', 'bad']):
                return "negative"
            elif any(x in text_lower for x in ['neutral', 'neut']):
                return "neutral"

        elif set(self.labels) == {"no", "yes"}:
            if any(x in text_lower for x in ['yes', 'y', 'true']):
                return "yes"
            elif any(x in text_lower for x in ['no', 'n', 'false']):
                return "no"

        elif set(self.labels) == {"fall", "rise"}:
            if any(x in text_lower for x in ['rise', 'up', 'increase']):
                return "rise"
            elif any(x in text_lower for x in ['fall', 'down', 'decrease']):
                return "fall"

        return None

    def _display_live_prediction(self, idx: int, dataset_name: str,
                                 user_input: str, raw_output: str,
                                 normalized: str, truth: str):
        """Display prediction in real-time"""
        is_correct = (normalized == self.normalize_prediction(truth))
        symbol = "[OK]" if is_correct else "[FAIL]"

        print(f"\n{'─'*80}")
        print(f"{symbol} LIVE #{idx+1} - {dataset_name}")
        print(f"{'─'*80}")

        display_input = user_input[:150] + "..." if len(user_input) > 150 else user_input
        print(f"\nINPUT:\n  {display_input}")
        print(f"\nGROUND TRUTH:\n  {truth}")
        print(f"\nRAW OUTPUT:\n  {raw_output}")
        print(f"\nNORMALIZED:\n  {normalized}")

        if not is_correct:
            print(f"\nEXPECTED: {truth}")

    def _display_example(self, idx: int, dataset_name: str, user_input: str,
                        pred: str, truth: str, is_correct: bool, score: float = None):
        """Display evaluation example"""
        status = "CORRECT" if is_correct else "WRONG"
        symbol = "[OK]" if is_correct else "[FAIL]"

        print(f"\n{'='*80}")
        print(f"{symbol} {dataset_name} - Example {idx+1} - {status}")
        print(f"{'='*80}")

        display_input = user_input[:200] + "..." if len(user_input) > 200 else user_input
        print(f"\nInput:\n  {display_input}")
        print(f"\nGround Truth:\n  {truth}")
        print(f"\nPrediction:\n  {pred}")

        if score is not None:
            print(f"\nScore: {score:.4f}")

    def evaluate_classification(self, dataset_name: str, dataset, num_samples: int = None):
        """Classification evaluation"""
        test_data = dataset['test']
        if num_samples:
            test_data = test_data.select(range(min(num_samples, len(test_data))))

        y_true = []
        y_pred = []
        y_pred_text = []
        y_true_text = []
        examples_to_display = []

        if self.live_display > 0:
            print(f"\n{'='*80}")
            print(f"LIVE PREDICTIONS - First {self.live_display}")
            print(f"{'='*80}")

        example_idx = 0
        for i in tqdm(range(0, len(test_data), self.batch_size), desc=f"Evaluating {dataset_name}"):
            batch_indices = range(i, min(i + self.batch_size, len(test_data)))

            prompts = []
            ground_truths = []
            user_inputs = []

            for idx in batch_indices:
                full_text = test_data[idx]['text']
                truth = self.extract_ground_truth(full_text)
                user_input = self.extract_user_input(full_text)
                ground_truths.append(truth)
                user_inputs.append(user_input)

                inference_prompt = self._create_inference_prompt(full_text)
                prompts.append(inference_prompt)

            responses = self.generate_predictions_batch(prompts, max_new_tokens=20)

            for response, truth, user_input in zip(responses, ground_truths, user_inputs):
                pred_label = self.normalize_prediction(response)
                true_label = self.normalize_prediction(truth)

                if example_idx < self.live_display:
                    self._display_live_prediction(
                        example_idx, dataset_name, user_input,
                        response, pred_label, truth
                    )

                if pred_label and true_label:
                    y_pred.append(pred_label)
                    y_true.append(true_label)
                    y_pred_text.append(response)
                    y_true_text.append(truth)

                    is_correct = (pred_label == true_label)

                    if example_idx < self.display_examples:
                        examples_to_display.append({
                            'idx': example_idx,
                            'user_input': user_input,
                            'pred': response,
                            'truth': truth,
                            'is_correct': is_correct
                        })

                example_idx += 1

        if examples_to_display:
            print(f"\n{'='*80}")
            print(f"FIRST {len(examples_to_display)} EXAMPLES")
            print(f"{'='*80}")

            for ex in examples_to_display:
                self._display_example(
                    ex['idx'], dataset_name, ex['user_input'],
                    ex['pred'], ex['truth'], ex['is_correct']
                )

        label_map = {label: idx for idx, label in enumerate(self.labels)}
        y_true_idx = [label_map[y] for y in y_true]
        y_pred_idx = [label_map[y] for y in y_pred]

        accuracy = accuracy_score(y_true_idx, y_pred_idx)

        if len(self.labels) == 2:
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true_idx, y_pred_idx, average='binary', zero_division=0
            )
            mcc = matthews_corrcoef(y_true_idx, y_pred_idx)

            metrics = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'mcc': float(mcc)
            }
        else:
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true_idx, y_pred_idx, average=None, labels=range(len(self.labels)), zero_division=0
            )
            f1_macro = precision_recall_fscore_support(y_true_idx, y_pred_idx, average='macro', zero_division=0)[2]
            f1_weighted = precision_recall_fscore_support(y_true_idx, y_pred_idx, average='weighted', zero_division=0)[2]
            mcc = matthews_corrcoef(y_true_idx, y_pred_idx)

            metrics = {
                'accuracy': float(accuracy),
                'f1_macro': float(f1_macro),
                'f1_weighted': float(f1_weighted),
                'mcc': float(mcc),
                'per_class': {
                    self.labels[i]: {
                        'precision': float(precision[i]),
                        'recall': float(recall[i]),
                        'f1': float(f1[i]),
                        'support': int(support[i])
                    } for i in range(len(self.labels))
                }
            }

        return metrics

    def evaluate_ner(self, dataset_name: str, dataset, num_samples: int = None):
        """NER evaluation with rigorous entity-level F1"""
        test_data = dataset['test']
        if num_samples:
            test_data = test_data.select(range(min(num_samples, len(test_data))))

        predictions_text = []
        references_text = []
        examples_to_display = []

        if self.live_display > 0:
            print(f"\n{'='*80}")
            print(f"LIVE PREDICTIONS - First {self.live_display}")
            print(f"{'='*80}")

        example_idx = 0
        for i in tqdm(range(0, len(test_data), self.batch_size), desc=f"Evaluating {dataset_name}"):
            batch_indices = range(i, min(i + self.batch_size, len(test_data)))

            prompts = []
            ground_truths = []
            user_inputs = []

            for idx in batch_indices:
                full_text = test_data[idx]['text']
                truth = self.extract_ground_truth(full_text)
                user_input = self.extract_user_input(full_text)
                ground_truths.append(truth)
                user_inputs.append(user_input)

                inference_prompt = self._create_inference_prompt(full_text)
                prompts.append(inference_prompt)

            responses = self.generate_predictions_batch(prompts, max_new_tokens=200)

            for response, truth, user_input in zip(responses, ground_truths, user_inputs):
                predictions_text.append(response)
                references_text.append(truth)

                pred_entities = self._parse_entities_to_list(response)
                true_entities = self._parse_entities_to_list(truth)

                if example_idx < self.live_display:
                    self._display_live_prediction(
                        example_idx, dataset_name, user_input,
                        response,
                        f"Entities: {len(pred_entities)} (Expected: {len(true_entities)})",
                        truth
                    )

                is_correct = self._entities_match(pred_entities, true_entities)

                if example_idx < self.display_examples:
                    examples_to_display.append({
                        'idx': example_idx,
                        'user_input': user_input,
                        'pred': response,
                        'truth': truth,
                        'is_correct': is_correct
                    })

                example_idx += 1

        if examples_to_display:
            print(f"\n{'='*80}")
            print(f"FIRST {len(examples_to_display)} EXAMPLES")
            print(f"{'='*80}")

            for ex in examples_to_display:
                self._display_example(
                    ex['idx'], dataset_name, ex['user_input'],
                    ex['pred'], ex['truth'], ex['is_correct']
                )

        entity_metrics = self._calculate_entity_f1(predictions_text, references_text)
        exact_match_acc = self._calculate_exact_match(predictions_text, references_text)
        per_type_metrics = self._calculate_per_entity_type_metrics(predictions_text, references_text)

        metrics = {
            'overall': {
                'entity_f1': entity_metrics['f1'],
                'precision': entity_metrics['precision'],
                'recall': entity_metrics['recall'],
                'exact_match_accuracy': exact_match_acc
            },
            'per_entity_type': per_type_metrics,
            'counts': {
                'true_positives': entity_metrics['true_positives'],
                'false_positives': entity_metrics['false_positives'],
                'false_negatives': entity_metrics['false_negatives']
            },
            'quality_metrics': {
                'avg_duplicates_per_sample': entity_metrics['avg_duplicates'],
                'samples_with_field_labels': entity_metrics['field_label_count'],
                'over_generation_rate': entity_metrics['over_generation_rate']
            }
        }

        return metrics

    def _normalize_entity_name(self, name: str) -> str:
        """Normalize entity name for matching"""
        name = name.lower().strip()
        name = re.sub(r'^\d+\s*(/\s*\d+)?\s*', '', name)
        name = re.sub(r'\b\d{5}\b', '', name)
        name = re.sub(r"[',.]", '', name)
        name = re.sub(r'\s+', ' ', name).strip()
        return name

    def _is_field_label(self, name: str) -> bool:
        """Check if entity is a field label"""
        field_labels = {
            'account number', 'iban number', 'bic number', 'code guichet',
            'no du compte', 'cle rib', 'branch', 'effective date',
            'iban', 'bic', 'swift', 'rib'
        }
        name_lower = name.lower().strip()
        if name_lower in field_labels:
            return True
        if re.match(r'^[A-Z0-9]{6,}$', name):
            return True
        if re.match(r'^\d+$', name) and len(name) < 8:
            return True
        return False

    def _parse_entities_to_list(self, text: str) -> List[tuple]:
        """Parse NER output to list (preserves duplicates)"""
        entities = []
        seen = {}

        for line in text.strip().split('\n'):
            line = line.strip()
            if not line or ',' not in line:
                continue

            parts = line.rsplit(',', 1)
            if len(parts) != 2:
                continue

            entity_name = parts[0].strip()
            entity_type = parts[1].strip().upper()

            if entity_type not in ['PER', 'ORG', 'LOC']:
                continue

            if not entity_name or len(entity_name) < 2:
                continue

            if self._is_field_label(entity_name):
                continue

            entity_name_norm = self._normalize_entity_name(entity_name)

            if not entity_name_norm:
                continue

            key = (entity_name_norm, entity_type)
            if key in seen:
                seen[key] += 1
            else:
                seen[key] = 1
                entities.append((entity_name_norm, entity_type))

        return entities

    def _entities_match(self, pred_entities: List[tuple], true_entities: List[tuple]) -> bool:
        """Check if entity lists match (order-invariant)"""
        return set(pred_entities) == set(true_entities)

    def _calculate_entity_f1(self, predictions: List[str], references: List[str]) -> dict:
        """Calculate Entity-Level F1 Score with quality metrics"""
        tp, fp, fn = 0, 0, 0
        total_duplicates = 0
        field_label_count = 0
        total_pred = 0
        total_ref = 0

        for pred_text, ref_text in zip(predictions, references):
            pred_entities_list = self._parse_entities_to_list(pred_text)
            ref_entities_list = self._parse_entities_to_list(ref_text)

            pred_entities = set(pred_entities_list)
            ref_entities = set(ref_entities_list)

            duplicate_count = len(pred_text.strip().split('\n')) - len(pred_entities)
            if duplicate_count > 0:
                total_duplicates += duplicate_count

            has_field_labels = any(self._is_field_label(line.split(',')[0])
                                  for line in pred_text.strip().split('\n') if ',' in line)
            if has_field_labels:
                field_label_count += 1

            tp += len(pred_entities & ref_entities)
            fp += len(pred_entities - ref_entities)
            fn += len(ref_entities - pred_entities)

            total_pred += len(pred_entities)
            total_ref += len(ref_entities)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        avg_duplicates = total_duplicates / len(predictions) if predictions else 0
        over_generation_rate = (total_pred - total_ref) / total_ref if total_ref > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'avg_duplicates': avg_duplicates,
            'field_label_count': field_label_count,
            'over_generation_rate': over_generation_rate
        }

    def _calculate_exact_match(self, predictions: List[str], references: List[str]) -> float:
        """Calculate Exact Match Accuracy"""
        correct = 0
        for pred_text, ref_text in zip(predictions, references):
            pred_entities = self._parse_entities_to_list(pred_text)
            ref_entities = self._parse_entities_to_list(ref_text)
            if self._entities_match(pred_entities, ref_entities):
                correct += 1
        return correct / len(predictions) if predictions else 0.0

    def _calculate_per_entity_type_metrics(self, predictions: List[str], references: List[str]) -> dict:
        """Calculate metrics per entity type"""
        type_metrics = {}

        for entity_type in ['PER', 'ORG', 'LOC']:
            tp, fp, fn, support = 0, 0, 0, 0

            for pred_text, ref_text in zip(predictions, references):
                pred_entities = self._parse_entities_to_list(pred_text)
                ref_entities = self._parse_entities_to_list(ref_text)

                pred_type = {(n, t) for n, t in pred_entities if t == entity_type}
                ref_type = {(n, t) for n, t in ref_entities if t == entity_type}

                tp += len(pred_type & ref_type)
                fp += len(pred_type - ref_type)
                fn += len(ref_type - pred_type)
                support += len(ref_type)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            type_metrics[entity_type] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support
            }

        return type_metrics

    def calculate_numerical_metrics(self, predictions, references):
        """Calculate numerical accuracy metrics for QA tasks"""

        def extract_number(text):
            text_clean = text.replace(',', '').replace('$', '')
            match = re.search(r'-?\d+\.?\d*', text_clean)
            if match:
                try:
                    return float(match.group())
                except:
                    return None
            return None

        numerical_errors = []
        relative_errors = []
        exact_matches = 0
        within_5_percent = 0
        within_10_percent = 0
        valid_comparisons = 0
        non_numerical = 0

        for pred, ref in zip(predictions, references):
            pred_text = pred['prediction_text']
            ref_text = ref['answers']['text'][0]

            pred_num = extract_number(pred_text)
            ref_num = extract_number(ref_text)

            if pred_num is not None and ref_num is not None and ref_num != 0:
                valid_comparisons += 1

                abs_error = abs(pred_num - ref_num)
                numerical_errors.append(abs_error)

                rel_error = (abs_error / abs(ref_num)) * 100
                relative_errors.append(rel_error)

                if abs_error < 0.01:
                    exact_matches += 1

                if rel_error <= 5.0:
                    within_5_percent += 1
                if rel_error <= 10.0:
                    within_10_percent += 1
            else:
                non_numerical += 1

        if valid_comparisons == 0:
            return None

        return {
            'numerical_exact_match': (exact_matches / valid_comparisons) * 100,
            'within_5_percent': (within_5_percent / valid_comparisons) * 100,
            'within_10_percent': (within_10_percent / valid_comparisons) * 100,
            'mean_absolute_error': sum(numerical_errors) / len(numerical_errors),
            'mean_relative_error_percent': sum(relative_errors) / len(relative_errors),
            'valid_numerical_predictions': valid_comparisons,
            'non_numerical_predictions': non_numerical,
            'total_predictions': len(predictions)
        }

    def evaluate_qa(self, dataset_name: str, dataset, num_samples: int = None):
        """QA evaluation with both official (EM) and numerical metrics"""
        test_data = dataset['test']
        if num_samples:
            test_data = test_data.select(range(min(num_samples, len(test_data))))

        predictions = []
        references = []
        pred_texts = []
        ref_texts = []
        examples_to_display = []

        if self.live_display > 0:
            print(f"\n{'='*80}")
            print(f"LIVE PREDICTIONS - First {self.live_display}")
            print(f"{'='*80}")

        example_idx = 0
        for i in tqdm(range(0, len(test_data), self.batch_size), desc=f"Evaluating {dataset_name}"):
            batch_indices = range(i, min(i + self.batch_size, len(test_data)))

            prompts = []
            ground_truths = []
            ids = []
            user_inputs = []

            for idx in batch_indices:
                full_text = test_data[idx]['text']
                truth = self.extract_ground_truth(full_text)
                user_input = self.extract_user_input(full_text)
                ground_truths.append(truth)
                user_inputs.append(user_input)

                inference_prompt = self._create_inference_prompt(full_text)
                prompts.append(inference_prompt)
                ids.append(str(idx))

            responses = self.generate_predictions_batch(prompts, max_new_tokens=150)

            for idx, response, truth, user_input in zip(ids, responses, ground_truths, user_inputs):
                if example_idx < self.live_display:
                    self._display_live_prediction(
                        example_idx, dataset_name, user_input,
                        response.strip(), response.strip(), truth.strip()
                    )

                predictions.append({
                    'id': idx,
                    'prediction_text': response.strip()
                })
                references.append({
                    'id': idx,
                    'answers': {
                        'text': [truth.strip()],
                        'answer_start': [0]
                    }
                })
                pred_texts.append(response.strip())
                ref_texts.append(truth.strip())

                individual_result = self.squad_metric.compute(
                    predictions=[predictions[-1]],
                    references=[references[-1]]
                )

                is_correct = (individual_result['exact_match'] == 100.0)
                f1_score = individual_result['f1']

                if example_idx < self.display_examples:
                    examples_to_display.append({
                        'idx': example_idx,
                        'user_input': user_input,
                        'pred': response.strip(),
                        'truth': truth.strip(),
                        'is_correct': is_correct,
                        'score': f1_score / 100.0
                    })

                example_idx += 1

        if examples_to_display:
            print(f"\n{'='*80}")
            print(f"FIRST {len(examples_to_display)} EXAMPLES")
            print(f"{'='*80}")

            for ex in examples_to_display:
                self._display_example(
                    ex['idx'], dataset_name, ex['user_input'],
                    ex['pred'], ex['truth'], ex['is_correct'], ex['score']
                )

        results = self.squad_metric.compute(
            predictions=predictions,
            references=references
        )

        metrics = {
            'official': {
                'exact_match': results['exact_match'],
                'f1': results['f1']
            }
        }

        print(f"  Computing numerical metrics...")
        numerical_metrics = self.calculate_numerical_metrics(predictions, references)

        if numerical_metrics:
            metrics['numerical'] = numerical_metrics

            print(f"\n  Numerical Metrics:")
            print(f"    Exact Match (±0.01): {numerical_metrics['numerical_exact_match']:.2f}%")
            print(f"    Within 5%: {numerical_metrics['within_5_percent']:.2f}%")
            print(f"    Within 10%: {numerical_metrics['within_10_percent']:.2f}%")
            print(f"    Mean Abs Error: {numerical_metrics['mean_absolute_error']:.4f}")
            print(f"    Mean Rel Error: {numerical_metrics['mean_relative_error_percent']:.2f}%")
            print(f"    Valid numerical: {numerical_metrics['valid_numerical_predictions']}/{numerical_metrics['total_predictions']}")

        if self.use_bertscore and self.task_key == 'qa':
            print(f"  Computing BERTScore...")

            import gc

            print(f"    [Freeing GPU memory...]")
            self.model.cpu()
            torch.cuda.empty_cache()
            gc.collect()

            try:
                bert_results = self.bertscore.compute(
                    predictions=pred_texts,
                    references=ref_texts,
                    lang="en",
                    model_type="microsoft/deberta-xlarge-mnli",
                    batch_size=8
                )

                metrics['bertscore'] = {
                    'precision': float(np.mean(bert_results['precision'])),
                    'recall': float(np.mean(bert_results['recall'])),
                    'f1': float(np.mean(bert_results['f1']))
                }

                print(f"    [OK] BERTScore computed")

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"    [WARN] BERTScore skipped (OOM)")
                    metrics['bertscore'] = None
                else:
                    raise

            self.model.to(self.device)

        return metrics

    def evaluate_all_datasets(self, num_samples: int = None):
        """Evaluate all datasets"""
        print(f"\n{'='*80}")
        print(f"EVALUATION: {self.task_key.upper()}")
        print(f"{'='*80}")
        print(f"\nTask: {self.task_info['task_name']}")
        print(f"Datasets: {len(self.individual_datasets)}")
        print(f"Display examples: {self.display_examples}")
        print(f"Live display: {self.live_display}")
        print(f"{'='*80}\n")

        all_results = {}

        for dataset_name, dataset_info in self.individual_datasets.items():
            print(f"\n{'─'*80}")
            print(f"DATASET: {dataset_name}")
            print(f"{'─'*80}")

            dataset_path = Path(dataset_info['path'])

            if not dataset_path.exists():
                print(f"[ERROR] Dataset not found: {dataset_path}")
                continue

            dataset = load_from_disk(str(dataset_path))

            if 'test' not in dataset:
                print(f"[ERROR] No test split")
                continue

            print(f"Test samples: {len(dataset['test']):,}")

            if self.task_key == 'ner':
                metrics = self.evaluate_ner(dataset_name, dataset, num_samples)
            elif self.task_key == 'qa':
                metrics = self.evaluate_qa(dataset_name, dataset, num_samples)
            else:
                metrics = self.evaluate_classification(dataset_name, dataset, num_samples)

            self._print_metrics(dataset_name, metrics)

            output_dir = Path(f"outputs/evaluations/{self.task_key}")
            output_dir.mkdir(parents=True, exist_ok=True)

            result_file = output_dir / f"{dataset_name}_results.json"
            with open(result_file, 'w') as f:
                json.dump({
                    'dataset': dataset_name,
                    'task': self.task_key,
                    'metrics': to_native(metrics),
                    'samples_evaluated': int(num_samples if num_samples else len(dataset['test']))
                }, f, indent=2)

            print(f"\n[OK] Results saved: {result_file}")

            all_results[dataset_name] = metrics

        self._print_summary(all_results)

        summary_file = Path(f"outputs/evaluations/{self.task_key}/summary.json")
        with open(summary_file, 'w') as f:
            json.dump({
                'task': self.task_key,
                'task_name': self.task_info['task_name'],
                'adapter': str(self.adapter_path),
                'datasets_evaluated': len(all_results),
                'results': to_native(all_results)
            }, f, indent=2)

        print(f"\n[OK] Summary saved: {summary_file}")
        print(f"\n{'='*80}")
        print(f"EVALUATION COMPLETE")
        print(f"{'='*80}\n")

        return all_results

    def _print_metrics(self, dataset_name: str, metrics: dict):
        """Print metrics"""
        print(f"\nResults:")

        if 'accuracy' in metrics:
            print(f"  Accuracy: {metrics['accuracy']:.4f}")

        if 'f1' in metrics:
            print(f"  F1: {metrics['f1']:.4f}")

        if 'f1_weighted' in metrics:
            print(f"  F1-Weighted: {metrics['f1_weighted']:.4f}")

        if 'mcc' in metrics:
            print(f"  MCC: {metrics['mcc']:.4f}")

        if 'official' in metrics:
            print(f"  Official Metrics (PIXIU-comparable):")
            print(f"    Exact Match: {metrics['official']['exact_match']:.2f}%")
            print(f"    F1: {metrics['official']['f1']:.2f}%")

        if 'overall' in metrics and 'entity_f1' in metrics['overall']:
            print(f"  Entity-Level Metrics (PIXIU/FinLoRA-comparable):")
            print(f"    Entity F1: {metrics['overall']['entity_f1']:.4f}")
            print(f"    Precision: {metrics['overall']['precision']:.4f}")
            print(f"    Recall: {metrics['overall']['recall']:.4f}")
            print(f"    Exact Match Acc: {metrics['overall']['exact_match_accuracy']:.4f}")

            if 'per_entity_type' in metrics:
                print(f"\n  Per Entity Type:")
                for etype, type_metrics in metrics['per_entity_type'].items():
                    print(f"    {etype}: F1={type_metrics['f1']:.4f}, P={type_metrics['precision']:.4f}, R={type_metrics['recall']:.4f}, Support={type_metrics['support']}")

            if 'quality_metrics' in metrics:
                qm = metrics['quality_metrics']
                print(f"\n  Quality Metrics:")
                print(f"    Avg Duplicates/Sample: {qm['avg_duplicates_per_sample']:.2f}")
                print(f"    Samples with Field Labels: {qm['samples_with_field_labels']}")
                print(f"    Over-generation Rate: {qm['over_generation_rate']:.2%}")

        if 'bertscore' in metrics and metrics['bertscore']:
            print(f"  BERTScore F1: {metrics['bertscore']['f1']:.4f}")

    def _print_summary(self, all_results: dict):
        """Print summary"""
        print(f"\n{'='*80}")
        print(f"SUMMARY - {self.task_key.upper()}")
        print(f"{'='*80}\n")

        for dataset_name, metrics in all_results.items():
            print(f"{dataset_name}:")

            if 'f1_weighted' in metrics:
                print(f"  F1: {metrics['f1_weighted']:.4f}")
            elif 'f1' in metrics:
                print(f"  F1: {metrics['f1']:.4f}")

            elif 'overall' in metrics and 'entity_f1' in metrics['overall']:
                print(f"  Entity F1: {metrics['overall']['entity_f1']:.4f}")
                print(f"  Exact Match: {metrics['overall']['exact_match_accuracy']:.4f}")

            elif 'official' in metrics:
                print(f"  Official EM: {metrics['official']['exact_match']:.2f}%")
                if 'numerical' in metrics:
                    num = metrics['numerical']
                    print(f"  Numerical EM (±0.01): {num['numerical_exact_match']:.2f}%")
                    print(f"  Within 5%: {num['within_5_percent']:.2f}%")
                    print(f"  Mean Rel Error: {num['mean_relative_error_percent']:.2f}%")

            if 'accuracy' in metrics:
                print(f"  Accuracy: {metrics['accuracy']:.4f}")

            print()

        print(f"{'='*80}\n")
