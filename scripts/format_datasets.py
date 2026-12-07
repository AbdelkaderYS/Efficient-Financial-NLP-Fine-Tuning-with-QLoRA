#!/usr/bin/env python3
"""Download the 8 FLARE datasets and format them for Llama 3.1 (notebook cell 2).

Usage: python scripts/format_datasets.py
"""

# ***CELL 2: DATASET FORMATTER***

"""
Formats datasets into Llama 3.1 format
"""

from datasets import load_dataset, concatenate_datasets, DatasetDict
import json
import re
from pathlib import Path
from tqdm import tqdm
import random
from collections import OrderedDict

print("="*80)
print("STEP 2: DATASET FORMATTING")
print("="*80 + "\n")

with open("data/dataset_config.json", "r") as f:
    DATASET_CONFIG = json.load(f)

with open("data/llama_template.txt", "r") as f:
    LLAMA_TEMPLATE = f.read()

print("[OK] Configuration loaded\n")


# ============================================================================
# 2.1: TEXT NORMALIZATION
# ============================================================================

def clean_text(text):
    """Clean and normalize text with UTF-8 fix"""
    if not text:
        return ""

    if isinstance(text, str):
        try:
            text = text.replace('�', '£')
            text = text.replace('\ufffd', '')
            text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')
        except:
            text = str(text)

    text = re.sub(r'\s+', ' ', str(text)).strip()
    return text


def normalize_label(text, labels):
    """
    Normalize labels to lowercase for consistency
    All labels are now lowercase
    """
    if not text:
        return None

    text_clean = str(text).strip().lower()

    if text_clean in labels:
        return text_clean

    if "positive" in labels and "negative" in labels and "neutral" in labels:
        if text_clean in ['pos', 'bullish']:
            return "positive"
        elif text_clean in ['neg', 'bearish']:
            return "negative"
        elif text_clean in ['neut']:
            return "neutral"

    elif "yes" in labels and "no" in labels:
        if text_clean in ['y', 'true', '1']:
            return "yes"
        elif text_clean in ['n', 'false', '0']:
            return "no"

    elif "rise" in labels and "fall" in labels:
        if text_clean in ['up', 'increase', 'gain']:
            return "rise"
        elif text_clean in ['down', 'decrease', 'loss']:
            return "fall"

    return None


def extract_system_and_text(query_text, marker="Text:"):
    """
    Extract system prompt and text from query
    Format: [SYSTEM PROMPT] Text: [actual text]
    Returns: (system_prompt, text)
    """
    if not query_text or marker not in query_text:
        return None, None

    parts = query_text.split(marker, 1)
    system_prompt = parts[0].strip()
    text = parts[1].strip() if len(parts) > 1 else None

    if text:
        text = text.split('Answer:')[0].strip()

    return system_prompt, text


def clean_ner_answer(answer_text):
    """
    Clean NER answer: remove duplicates and normalize case
    """
    if not answer_text:
        return None

    lines = answer_text.strip().split('\n')
    entities_dict = OrderedDict()

    for line in lines:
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

        if not entity_name:
            continue

        key = (entity_name.lower(), entity_type)

        if key not in entities_dict:
            entities_dict[key] = entity_name

    if not entities_dict:
        return None

    cleaned_lines = [
        f"{entity_name}, {entity_type}"
        for (entity_name_lower, entity_type), entity_name in entities_dict.items()
    ]

    return '\n'.join(cleaned_lines)


# ============================================================================
# 2.2: TASK-SPECIFIC FORMATTERS
# ============================================================================

def format_sentiment_analysis(example, labels):
    """
    Format SA task - Extract system prompt from query, text from text column
    """
    if 'query' not in example or not example['query']:
        return None

    system_prompt, _ = extract_system_and_text(example['query'], marker="Text:")

    if not system_prompt:
        return None

    text = clean_text(example.get('text', ''))

    if not text and 'query' in example:
        _, text_from_query = extract_system_and_text(example['query'], marker="Text:")
        text = clean_text(text_from_query) if text_from_query else None

    if not text or len(text) < 10:
        return None

    label_raw = None
    for field in ['answer', 'label', 'sentiment', 'target']:
        if field in example and example[field] is not None:
            label_raw = example[field]
            break

    if label_raw is None:
        return None

    label = normalize_label(label_raw, labels)
    if not label:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=text,
            assistant=label
        )
    }


def format_headline_classification(example, labels):
    """
    Format HC task - Extract system prompt from query
    """
    if 'query' not in example or not example['query']:
        return None

    system_prompt, text = extract_system_and_text(example['query'], marker="Text:")

    if not system_prompt or not text:
        return None

    text = clean_text(text)

    if not text or len(text) < 10:
        return None

    label_raw = None
    for field in ['answer', 'label']:
        if field in example and example[field] is not None:
            label_raw = example[field]
            break

    if label_raw is None:
        return None

    label = normalize_label(label_raw, labels)
    if not label:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=text,
            assistant=label
        )
    }


def format_ner(example):
    """
    Format NER task - Extract system prompt from query, text from text column
    """
    if 'query' not in example or not example['query']:
        return None

    if 'text' not in example or not example['text']:
        return None

    system_prompt, _ = extract_system_and_text(example['query'], marker="Text:")

    if not system_prompt:
        return None

    text = clean_text(example['text'])

    if not text or len(text) < 20:
        return None

    entities = example.get("answer", "")

    if isinstance(entities, list):
        formatted = []
        for entity in entities:
            if isinstance(entity, dict):
                name = entity.get("name", entity.get("text", ""))
                etype = entity.get("type", entity.get("label", ""))
                if name and etype:
                    formatted.append(f"{name}, {etype}")
        answer = "\n".join(formatted) if formatted else None
    else:
        answer = str(entities).strip() if entities else None

    if not answer:
        return None

    answer_clean = clean_ner_answer(answer)

    if not answer_clean:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=text,
            assistant=answer_clean
        )
    }


# ============================================================================
# 2.3: QA FORMATTERS
# ============================================================================

def parse_convfinqa_conversations(query_text):
    """
    Parse ConvFinQA conversations from query
    Format: "Conversations: q0: question answer q1: question answer"
    Returns: formatted conversation history string
    """
    if not query_text or "Conversations:" not in query_text:
        return ""

    conv_match = re.search(r'Conversations:(.*?)Question:', query_text, re.DOTALL)
    if not conv_match:
        return ""

    conv_text = conv_match.group(1).strip()

    pattern = r'q(\d+):\s*(.+?)(?=q\d+:|$)'
    matches = re.findall(pattern, conv_text, re.DOTALL)

    if not matches:
        return ""

    history_parts = []
    for turn_num, qa_content in matches:
        qa_content = qa_content.strip()

        parts = qa_content.rsplit(maxsplit=1)

        if len(parts) == 2:
            question = parts[0].strip()
            answer = parts[1].strip()
            history_parts.append(f"Q{turn_num}: {question}\nA{turn_num}: {answer}")
        else:
            history_parts.append(f"Q{turn_num}: {qa_content}")

    return "\n\n".join(history_parts) if history_parts else ""


def format_finqa(example):
    """
    Format FinQA - Context from query, question from text column
    """
    if 'query' not in example or not example['query']:
        return None

    query_text = example['query']

    system_prompt = None
    if "Context:" in query_text:
        system_prompt = query_text.split("Context:", 1)[0].strip()

    if not system_prompt:
        return None

    context = None
    if "Context:" in query_text:
        context_part = query_text.split("Context:", 1)[1]
        if "Question:" in context_part:
            context = context_part.split("Question:", 1)[0].strip()
        else:
            context = context_part.strip()

    context = clean_text(context) if context else None

    if not context:
        return None

    question = clean_text(example.get('text', ''))

    if not question:
        return None

    user_text = f"Context:\n{context}\n\nQuestion: {question}"

    answer = example.get("answer", "")

    if isinstance(answer, (int, float)):
        answer = str(answer)
    elif isinstance(answer, list):
        answer = ", ".join(str(x) for x in answer)
    else:
        answer = str(answer).strip()

    if not answer:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=user_text,
            assistant=answer
        )
    }


def format_convfinqa(example):
    """
    Format ConvFinQA (conversational) - System prompt from query
    """
    if 'query' not in example or not example['query']:
        return None

    query_text = example['query']

    system_prompt = None
    if "Context:" in query_text:
        system_prompt = query_text.split("Context:", 1)[0].strip()

    if not system_prompt:
        return None

    question = None
    if "Question:" in query_text:
        question = query_text.split("Question:", 1)[1].strip()
        question = re.sub(r'\s*Answer:\s*$', '', question, flags=re.IGNORECASE).strip()

    if not question:
        return None

    context = None
    if "Context:" in query_text:
        context_part = query_text.split("Context:", 1)[1]
        if "Conversations:" in context_part:
            context = context_part.split("Conversations:", 1)[0].strip()
        elif "Question:" in context_part:
            context = context_part.split("Question:", 1)[0].strip()
        else:
            context = context_part.strip()

    context = clean_text(context) if context else None

    if not context:
        return None

    turn = example.get('turn', 0)
    conversation_history = ""

    if turn and int(turn) > 0:
        conversation_history = parse_convfinqa_conversations(query_text)

    user_parts = [f"Context:\n{context}"]

    if conversation_history:
        user_parts.append(f"\nPrevious conversation:\n{conversation_history}")

    user_parts.append(f"\nCurrent question: {question}")

    user_text = "\n".join(user_parts)

    answer = example.get("answer", "")

    if isinstance(answer, (int, float)):
        answer = str(answer)
    elif isinstance(answer, list):
        answer = ", ".join(str(x) for x in answer)
    else:
        answer = str(answer).strip()

    if not answer:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=user_text,
            assistant=answer
        )
    }


def extract_target_info(query_text):
    """
    Extract target ticker and date from query
    Example: "predict closing price of $c at 2017-01-18"
    Returns: (ticker, date)
    """
    ticker = None
    date = None

    ticker_match = re.search(r'\$([a-z]+)\b', query_text, re.IGNORECASE)
    if ticker_match:
        ticker = ticker_match.group(1).upper()

    date_match = re.search(r'(\d{4}-\d{2}-\d{2})', query_text)
    if date_match:
        date = date_match.group(1)

    return ticker, date


def format_stock_movement(example, labels):
    """
    Format SMP task - Extract system prompt from query, context from text column
    """
    if 'query' not in example or not example['query']:
        return None

    if 'text' not in example or not example['text']:
        return None

    query_text = example['query']

    system_prompt = None
    if 'Context:' in query_text:
        system_prompt = query_text.split('Context:', 1)[0].strip()

    if not system_prompt:
        return None

    raw_data = clean_text(example['text'])

    if not raw_data:
        return None

    ticker, target_date = extract_target_info(query_text)

    if not ticker:
        ticker = example.get("tid", example.get("ticker", ""))
    if not target_date:
        target_date = example.get("point", example.get("date", ""))

    lines = [l.strip() for l in raw_data.split('\n') if l.strip()]

    csv_section = []
    tweets_section = []
    in_csv = False

    for line in lines:
        if 'date' in line.lower() and ('open' in line.lower() or 'close' in line.lower()):
            in_csv = True
            csv_section.append(line)
        elif in_csv and re.match(r'^\d{4}-\d{2}-\d{2}', line):
            csv_section.append(line)
        elif in_csv and not line.count(',') >= 5:
            in_csv = False
            if len(line) > 10:
                tweets_section.append(line)
        elif re.match(r'^\d{4}-\d{2}-\d{2}:', line):
            tweets_section.append(line)
        elif not in_csv and len(line) > 10:
            tweets_section.append(line)

    parts = []

    if ticker and target_date:
        parts.append(f"Predict price movement for ${ticker} on {target_date}")

    if csv_section:
        csv_text = '\n'.join(csv_section)
        parts.append(f"\nHistorical Price Data:\n{csv_text}")

    if tweets_section:
        tweets_text = '\n'.join(tweets_section)
        parts.append(f"\nSocial Media Sentiment:\n{tweets_text}")

    if len(parts) <= 1:
        return None

    user_text = "\n".join(parts)

    label = normalize_label(example.get("answer", ""), labels)

    if not label:
        return None

    return {
        "text": LLAMA_TEMPLATE.format(
            system=system_prompt,
            user=user_text,
            assistant=label
        )
    }


# ============================================================================
# 2.4: MAIN FORMATTING FUNCTION
# ============================================================================

def format_dataset(task_key, dataset_key, hf_path, config, dataset_info):
    """Format a single dataset"""
    print(f"\n  Loading {dataset_key} from {hf_path}...")

    try:
        dataset = load_dataset(hf_path)

        labels = config.get('labels')

        if task_key == "ner":
            formatter = lambda ex: format_ner(ex)
        elif task_key == "hc":
            formatter = lambda ex: format_headline_classification(ex, labels)
        elif task_key == "sa":
            formatter = lambda ex: format_sentiment_analysis(ex, labels)
        elif task_key == "smp":
            formatter = lambda ex: format_stock_movement(ex, labels)
        elif task_key == "qa":
            is_conversational = dataset_info.get('is_conversational', False)
            if is_conversational:
                formatter = lambda ex: format_convfinqa(ex)
                print(f"  Using CONVERSATIONAL formatter (ConvFinQA)")
            else:
                formatter = lambda ex: format_finqa(ex)
                print(f"  Using STANDARD formatter (FinQA)")

        def safe_format(example):
            try:
                result = formatter(example)
                return result if result else {"text": None}
            except Exception as e:
                return {"text": None}

        print(f"  Formatting...")
        formatted = dataset.map(
            safe_format,
            remove_columns=dataset['train'].column_names,
            desc=f"Formatting {dataset_key}"
        )

        for split in formatted.keys():
            before = len(formatted[split])
            formatted[split] = formatted[split].filter(lambda x: x['text'] is not None)
            after = len(formatted[split])
            if before > after:
                print(f"  [WARN] Filtered {before - after} invalid examples from {split}")

        max_samples = config.get('max_samples_per_source')
        if max_samples:
            for split in formatted.keys():
                if len(formatted[split]) > max_samples:
                    indices = random.sample(range(len(formatted[split])), max_samples)
                    formatted[split] = formatted[split].select(indices)
                    print(f"  Sampled {max_samples} from {split}")

        for split in formatted.keys():
            print(f"    {split}: {len(formatted[split]):,} samples")

        return DatasetDict(formatted)

    except Exception as e:
        print(f"  [ERROR] {e}")
        return None


# ============================================================================
# 2.5: PROCESS ALL DATASETS
# ============================================================================

def process_all_datasets():
    """Format and save all datasets"""

    results = {}

    for task_key, task_config in DATASET_CONFIG.items():
        print(f"\n{'='*70}")
        print(f"TASK: {task_config['task_name'].upper()}")
        print(f"{'='*70}")

        task_dir = Path(f"data/formatted/{task_key}")
        task_dir.mkdir(parents=True, exist_ok=True)

        individual_datasets = {}
        all_splits_for_merge = {"train": [], "valid": [], "test": []}

        for dataset_key, dataset_info in task_config['datasets'].items():
            formatted = format_dataset(
                task_key=task_key,
                dataset_key=dataset_key,
                hf_path=dataset_info['hf_path'],
                config=task_config,
                dataset_info=dataset_info
            )

            if formatted:
                individual_path = task_dir / dataset_key
                formatted.save_to_disk(str(individual_path))
                print(f"  [OK] Saved: {individual_path}")

                individual_datasets[dataset_key] = {
                    "path": str(individual_path),
                    "sizes": {split: len(formatted[split]) for split in formatted.keys()}
                }

                for split in ['train', 'valid', 'test']:
                    if split in formatted:
                        all_splits_for_merge[split].append(formatted[split])
                    elif split == 'valid' and 'validation' in formatted:
                        all_splits_for_merge[split].append(formatted['validation'])

        if any(all_splits_for_merge.values()):
            print(f"\n  Merging {len(task_config['datasets'])} dataset(s)...")

            merged = {}
            for split, datasets in all_splits_for_merge.items():
                if datasets:
                    merged[split] = concatenate_datasets(datasets)
                    print(f"    {split}: {len(merged[split]):,} samples")

            merged_dataset = DatasetDict(merged)
            merged_path = task_dir / "merged"
            merged_dataset.save_to_disk(str(merged_path))
            print(f"  [OK] Merged saved: {merged_path}")

            results[task_key] = {
                "task_name": task_config['task_name'],
                "merged_path": str(merged_path),
                "merged_sizes": {split: len(merged[split]) for split in merged.keys()},
                "individual_datasets": individual_datasets
            }

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}\n")

    for task_key, task_results in results.items():
        print(f"{task_key.upper()}:")
        print(f"  Merged: {task_results['merged_sizes']}")
        print(f"  Individual: {len(task_results['individual_datasets'])}")
        for ds_name, ds_info in task_results['individual_datasets'].items():
            print(f"    - {ds_name}: {ds_info['sizes']}")
        print()

    with open("data/formatted/metadata.json", "w") as f:
        json.dump(results, f, indent=2)

    print("[OK] Metadata saved: data/formatted/metadata.json")
    print("="*70 + "\n")

    return results


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("DATASET FORMATTING PIPELINE")
    print("="*80 + "\n")

    random.seed(42)
    results = process_all_datasets()

    print("\n" + "="*80)
    print("[OK] FORMATTING COMPLETE")
    print("="*80 + "\n")
    print("Next steps:")
    print("  1. Verify: python scripts/verify_datasets.py")
    print("  2. Train: python scripts/train.py --task sa")
    print("  3. Evaluate: python scripts/eval_model.py --task sa")
