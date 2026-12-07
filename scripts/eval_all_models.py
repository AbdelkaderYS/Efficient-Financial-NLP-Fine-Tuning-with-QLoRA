#!/usr/bin/env python3
"""
Batch Evaluation Script
Evaluate all trained adapters

Usage:
    python scripts/eval_all_models.py
    python scripts/eval_all_models.py --tasks sa hc ner
    python scripts/eval_all_models.py --samples 100
"""

import argparse
import os
import sys
from pathlib import Path
import time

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
    parser = argparse.ArgumentParser(description="Evaluate all trained adapters")

    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["sa", "hc", "ner", "qa", "smp"],
        choices=["sa", "hc", "ner", "qa", "smp"],
        help="Tasks to evaluate (default: all)"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of samples to evaluate per dataset (default: all)"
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

    print("="*80)
    print("BATCH EVALUATION")
    print("="*80)
    print(f"\nTasks to evaluate: {', '.join([t.upper() for t in args.tasks])}")
    print(f"Total tasks: {len(args.tasks)}")
    print(f"Samples per dataset: {args.samples if args.samples else 'all'}")
    print(f"Batch size: {args.batch_size}")
    print(f"BERTScore: {not args.no_bertscore}")
    print("="*80 + "\n")

    results = {}
    start_time = time.time()

    for i, task in enumerate(args.tasks, 1):
        print(f"\n{'='*80}")
        print(f"TASK {i}/{len(args.tasks)}: {task.upper()}")
        print(f"{'='*80}\n")

        adapter_path = f"outputs/adapters/{task}_adapter/final_adapter"

        if not Path(adapter_path).exists():
            print(f"[ERROR] Adapter not found: {adapter_path}")
            print(f"Train first: python scripts/train.py --task {task}\n")
            results[task] = {'status': 'SKIPPED', 'reason': 'Adapter not found'}
            continue

        task_start = time.time()

        try:
            # Evaluate
            evaluator = SOTAComparableEvaluator(
                task_key=task,
                adapter_path=adapter_path,
                batch_size=args.batch_size,
                use_bertscore=not args.no_bertscore
            )

            task_results = evaluator.evaluate_all_datasets(num_samples=args.samples)

            task_time = time.time() - task_start
            results[task] = {
                'status': 'SUCCESS',
                'time': task_time,
                'results': task_results
            }

            print(f"\n[OK] {task.upper()} completed in {task_time/60:.1f} minutes\n")

        except Exception as e:
            task_time = time.time() - task_start
            results[task] = {
                'status': 'FAILED',
                'time': task_time,
                'error': str(e)
            }

            print(f"\n[ERROR] {task.upper()} failed after {task_time/60:.1f} minutes")
            print(f"Error: {e}\n")

    # Final summary
    total_time = time.time() - start_time

    print("\n" + "="*80)
    print("BATCH EVALUATION SUMMARY")
    print("="*80 + "\n")

    for task, result in results.items():
        status = result['status']

        if status == 'SUCCESS':
            task_time = result['time']
            print(f"  [OK] {task.upper()}: {status} ({task_time/60:.1f}m)")
        elif status == 'SKIPPED':
            print(f"  [SKIP] {task.upper()}: {result['reason']}")
        else:
            task_time = result['time']
            print(f"  [ERROR] {task.upper()}: {status} ({task_time/60:.1f}m)")
            print(f"      Error: {result['error']}")

    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"Total time: {total_time/3600:.2f} hours")
    print("="*80 + "\n")

    # Check results
    success_count = sum(1 for r in results.values() if r['status'] == 'SUCCESS')

    if success_count > 0:
        print(f"[SUCCESS] {success_count} task(s) evaluated successfully")
        print("\nResults saved to: outputs/evaluations/")

    failed = [t for t, r in results.items() if r['status'] == 'FAILED']
    if failed:
        print(f"[ERROR] {len(failed)} task(s) failed: {', '.join([t.upper() for t in failed])}")
        sys.exit(1)


if __name__ == "__main__":
    main()
