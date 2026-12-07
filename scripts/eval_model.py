#!/usr/bin/env python3
"""
Evaluation Script
Execute evaluation for a trained adapter

Usage:
    python scripts/eval_model.py --task sa
    python scripts/eval_model.py --task ner --samples 100
    python scripts/eval_model.py --task qa --no-bertscore
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============= FIX: Add project root to Python path =============
project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

src_path = project_root / "src"
if not src_path.exists():
    print(f"[ERROR] 'src' directory not found at: {src_path}")
    print(f"[ERROR] Current working directory: {os.getcwd()}")
    print(f"[ERROR] Project root: {project_root}")
    sys.exit(1)
# ============= End of fix =============

from src.evaluation.evaluator import SOTAComparableEvaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained QLoRA adapter")

    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["sa", "hc", "ner", "qa", "smp"],
        help="Task to evaluate (sa, hc, ner, qa, smp)"
    )

    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Path to adapter (default: outputs/adapters/{task}_adapter/final_adapter)"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: all)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for evaluation (default: 8)"
    )

    parser.add_argument(
        "--no-bertscore",
        action="store_true",
        help="Disable BERTScore computation (faster evaluation)"
    )

    args = parser.parse_args()

    # Default adapter path
    if args.adapter is None:
        args.adapter = f"outputs/adapters/{args.task}_adapter/final_adapter"

    adapter_path = Path(args.adapter)

    if not adapter_path.exists():
        print(f"[ERROR] Adapter not found: {adapter_path}")
        print(f"\nTrain first with: python scripts/train.py --task {args.task}")
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"EVALUATING TASK: {args.task.upper()}")
    print(f"{'='*80}\n")
    print(f"Adapter: {adapter_path}")
    print(f"Samples: {args.samples if args.samples else 'all'}")
    print(f"Batch size: {args.batch_size}")
    print(f"BERTScore: {not args.no_bertscore}")
    print(f"{'='*80}\n")

    try:
        # Initialize evaluator
        evaluator = SOTAComparableEvaluator(
            task_key=args.task,
            adapter_path=str(adapter_path),
            batch_size=args.batch_size,
            use_bertscore=not args.no_bertscore
        )

        # Evaluate
        results = evaluator.evaluate_all_datasets(num_samples=args.samples)

        print(f"\n{'='*80}")
        print("[SUCCESS] Evaluation completed successfully")
        print(f"{'='*80}\n")

        print("Results saved to:")
        print(f"  outputs/evaluations/{args.task}/")

    except Exception as e:
        print(f"\n{'='*80}")
        print("[ERROR] Evaluation failed")
        print(f"{'='*80}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
