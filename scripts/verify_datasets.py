#!/usr/bin/env python3
"""
Dataset Verification Script
Verify formatted datasets before training

Usage:
    python scripts/verify_datasets.py
    python scripts/verify_datasets.py --task sa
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

from src.data.dataset_loader import DatasetLoader


def verify_task(loader, task_key):
    """Verify a single task"""
    print(f"\n{'='*70}")
    print(f"VERIFYING: {task_key.upper()}")
    print(f"{'='*70}\n")

    try:
        # Load dataset
        dataset = loader.load_task_dataset(task_key)

        # Validate format
        if loader.validate_format(dataset, task_key):
            print(f"\n[OK] {task_key.upper()} validation passed\n")
            return True
        else:
            print(f"\n[ERROR] {task_key.upper()} validation failed\n")
            return False

    except Exception as e:
        print(f"\n[ERROR] Failed to verify {task_key.upper()}")
        print(f"Error: {e}\n")
        return False


def main():
    parser = argparse.ArgumentParser(description="Verify formatted datasets")

    parser.add_argument(
        "--task",
        type=str,
        default=None,
        choices=["sa", "hc", "ner", "qa", "smp"],
        help="Verify specific task (default: all)"
    )

    args = parser.parse_args()

    print("="*80)
    print("DATASET VERIFICATION")
    print("="*80)

    # Initialize loader
    loader = DatasetLoader()

    # Verify tasks
    if args.task:
        tasks = [args.task]
    else:
        tasks = ["sa", "hc", "ner", "qa", "smp"]

    results = {}
    for task in tasks:
        results[task] = verify_task(loader, task)

    # Summary
    print("="*80)
    print("VERIFICATION SUMMARY")
    print("="*80 + "\n")

    all_passed = True
    for task, passed in results.items():
        status = "PASS" if passed else "FAIL"
        symbol = "[OK]" if passed else "[ERROR]"
        print(f"  {symbol} {task.upper()}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "="*80)

    if all_passed:
        print("[SUCCESS] All verifications passed")
        print("="*80 + "\n")
        print("Ready to train:")
        print("  python scripts/train.py --task sa")
        sys.exit(0)
    else:
        print("[ERROR] Some verifications failed")
        print("="*80 + "\n")
        print("Fix formatting issues and re-run verification")
        sys.exit(1)


if __name__ == "__main__":
    main()
