#!/usr/bin/env python3
"""
Training Script
Execute training for a specific task

Usage:
    python scripts/train.py --task sa
    python scripts/train.py --task ner
    python scripts/train.py --task qa --epochs 5
"""

import argparse
import sys
from pathlib import Path

# Add src to Python path
import os
import sys
from pathlib import Path

# Ensure we're at project root if running from "scripts"
if 'scripts' in os.getcwd():
    os.chdir('..')

# Add the src directory to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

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
    parser = argparse.ArgumentParser(description="Train QLoRA adapter for financial tasks")

    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["sa", "hc", "ner", "qa", "smp"],
        help="Task to train (sa, hc, ner, qa, smp)"
    )

    args = parser.parse_args()

    print(f"\n{'='*80}")
    print(f"TRAINING TASK: {args.task.upper()}")
    print(f"{'='*80}\n")

    try:
        # Initialize trainer
        trainer = TaskTrainer(task_key=args.task)

        # Train
        model, tokenizer = trainer.train()

        print(f"\n{'='*80}")
        print("[SUCCESS] Training completed successfully")
        print(f"{'='*80}\n")

        print("Next steps:")
        print(f"  1. Evaluate: python scripts/eval_model.py --task {args.task}")
        print(f"  2. Check logs: outputs/adapters/{args.task}_adapter/")

    except Exception as e:
        print(f"\n{'='*80}")
        print("[ERROR] Training failed")
        print(f"{'='*80}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
