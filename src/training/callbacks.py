"""
Training Callback
Intègre le monitor dans le trainer
"""

from transformers import TrainerCallback
from src.utils.training_monitor import TrainingMonitor


class MonitoringCallback(TrainerCallback):
    """Callback to monitor training"""

    def __init__(self, monitor: TrainingMonitor):
        self.monitor = monitor

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging"""
        if logs and state.global_step > 0:
            self.monitor.update(state.global_step, logs)

    def on_train_begin(self, args, state, control, **kwargs):
        """Called at training start"""
        print("\n" + "="*70)
        print("TRAINING STARTED")
        print("="*70)
        print(f"Total steps: {state.max_steps}")
        print(f"Eval every: {args.eval_steps} steps")
        print("="*70 + "\n")

    def on_train_end(self, args, state, control, **kwargs):
        """Called at training end"""
        print("\n" + "="*70)
        print("TRAINING COMPLETED")
        print("="*70 + "\n")

        self.monitor.print_summary()
        self.monitor.save_metrics()
