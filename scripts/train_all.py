#!/usr/bin/env python3
"""
Batch Training Script
Train all tasks sequentially

Usage:
    python scripts/train_all.py
    python scripts/train_all.py --tasks sa hc ner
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

from src.training.trainer import TaskTrainer


def main():
    parser = argparse.ArgumentParser(description="Train all tasks sequentially")

    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["sa", "hc", "ner", "qa", "smp"],
        choices=["sa", "hc", "ner", "qa", "smp"],
        help="Tasks to train (default: all)"
    )

    args = parser.parse_args()

    print("="*80)
    print("BATCH TRAINING")
    print("="*80)
    print(f"\nTasks to train: {', '.join([t.upper() for t in args.tasks])}")
    print(f"Total tasks: {len(args.tasks)}")
    print("="*80 + "\n")

    results = {}
    start_time = time.time()

    for i, task in enumerate(args.tasks, 1):
        print(f"\n{'='*80}")
        print(f"TASK {i}/{len(args.tasks)}: {task.upper()}")
        print(f"{'='*80}\n")

        task_start = time.time()

        try:
            # Train
            trainer = TaskTrainer(task_key=task)
            model, tokenizer = trainer.train()

            task_time = time.time() - task_start
            results[task] = {
                'status': 'SUCCESS',
                'time': task_time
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
    print("BATCH TRAINING SUMMARY")
    print("="*80 + "\n")

    for task, result in results.items():
        status = result['status']
        task_time = result['time']
        symbol = "[OK]" if status == 'SUCCESS' else "[ERROR]"
        print(f"  {symbol} {task.upper()}: {status} ({task_time/60:.1f}m)")

        if status == 'FAILED':
            print(f"      Error: {result['error']}")

    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"Total time: {total_time/3600:.2f} hours")
    print("="*80 + "\n")

    # Check if all succeeded
    all_success = all(r['status'] == 'SUCCESS' for r in results.values())

    if all_success:
        print("[SUCCESS] All tasks trained successfully")
        print("\nNext steps:")
        print("  python scripts/eval_all_models.py")
    else:
        failed = [t for t, r in results.items() if r['status'] == 'FAILED']
        print(f"[ERROR] {len(failed)} task(s) failed: {', '.join([t.upper() for t in failed])}")
        sys.exit(1)


if __name__ == "__main__":
    main()
