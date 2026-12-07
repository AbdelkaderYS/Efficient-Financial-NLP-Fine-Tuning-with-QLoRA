"""
Training Monitor
Suit les métriques et génère des visualisations pour article scientifique
"""

import time
import json
import matplotlib.pyplot as plt
import torch
import numpy as np
from pathlib import Path
from datetime import timedelta


class TrainingMonitor:
    """Monitor training progress and metrics"""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = {
            'train_loss': [],
            'eval_loss': [],
            'learning_rate': [],
            'grad_norm': [],
            'steps': [],
            'eval_steps': [],
            'timestamps': [],
            'gpu_memory_current': [],  # Mémoire baseline actuelle
            'gpu_memory_peak': []       # Peak entre chaque log
        }

        self.start_time = time.time()

        # Reset peak memory stats au début du training
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def update(self, step: int, metrics: dict):
        """Update metrics"""
        self.metrics['steps'].append(step)
        self.metrics['timestamps'].append(time.time() - self.start_time)

        if 'loss' in metrics:
            self.metrics['train_loss'].append(float(metrics['loss']))

        if 'learning_rate' in metrics:
            self.metrics['learning_rate'].append(float(metrics['learning_rate']))

        if 'grad_norm' in metrics:
            self.metrics['grad_norm'].append(float(metrics['grad_norm']))

        if 'eval_loss' in metrics:
            self.metrics['eval_loss'].append(float(metrics['eval_loss']))
            self.metrics['eval_steps'].append(step)

        # GPU Memory tracking avec current + peak
        if torch.cuda.is_available():
            # Current allocated memory (baseline)
            current_gb = torch.cuda.memory_allocated() / (1024**3)
            self.metrics['gpu_memory_current'].append(current_gb)

            # Peak memory since last update (captures spikes)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            self.metrics['gpu_memory_peak'].append(peak_gb)

            # Reset peak counter pour mesurer le prochain intervalle
            torch.cuda.reset_peak_memory_stats()

    def print_summary(self):
        """Print training summary"""
        print("\n" + "="*70)
        print("TRAINING SUMMARY")
        print("="*70)

        if self.metrics['train_loss']:
            start = self.metrics['train_loss'][0]
            end = self.metrics['train_loss'][-1]
            reduction = ((start - end) / start) * 100
            print(f"Train Loss: {start:.4f} -> {end:.4f} ({reduction:.1f}% reduction)")

        if self.metrics['eval_loss']:
            start = self.metrics['eval_loss'][0]
            end = self.metrics['eval_loss'][-1]
            reduction = ((start - end) / start) * 100
            print(f"Eval Loss:  {start:.4f} -> {end:.4f} ({reduction:.1f}% reduction)")

        if self.metrics['timestamps']:
            total = self.metrics['timestamps'][-1]
            print(f"Time: {timedelta(seconds=int(total))}")

        # GPU Memory statistics (pour article scientifique)
        if self.metrics['gpu_memory_peak']:
            peak_max = max(self.metrics['gpu_memory_peak'])
            current_avg = np.mean(self.metrics['gpu_memory_current'])
            current_std = np.std(self.metrics['gpu_memory_current'])
            overhead = ((peak_max - current_avg) / current_avg) * 100

            print(f"\nGPU Memory:")
            print(f"  Baseline (avg ± std): {current_avg:.2f} ± {current_std:.2f} GB")
            print(f"  Peak (max):           {peak_max:.2f} GB")
            print(f"  Memory Overhead:      {overhead:.1f}%")

        print("="*70 + "\n")

    def save_metrics(self):
        """Save metrics to JSON"""
        metrics_file = self.output_dir / 'metrics.json'

        # Calculate additional statistics for paper
        stats = {}
        if self.metrics['gpu_memory_peak']:
            stats['gpu_baseline_mean'] = float(np.mean(self.metrics['gpu_memory_current']))
            stats['gpu_baseline_std'] = float(np.std(self.metrics['gpu_memory_current']))
            stats['gpu_peak_max'] = float(max(self.metrics['gpu_memory_peak']))
            stats['gpu_overhead_percent'] = float(
                ((stats['gpu_peak_max'] - stats['gpu_baseline_mean']) / stats['gpu_baseline_mean']) * 100
            )

        # Save metrics with stats
        output = {
            'metrics': self.metrics,
            'statistics': stats
        }

        with open(metrics_file, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"[OK] Metrics saved: {metrics_file}")

        self.plot_metrics()

    def plot_metrics(self):
        """Create training plots for scientific paper"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Training Dashboard', fontsize=16, fontweight='bold')
        axes = axes.flatten()

        # Loss
        ax = axes[0]
        if self.metrics['train_loss']:
            steps = self.metrics['steps'][:len(self.metrics['train_loss'])]
            ax.plot(steps, self.metrics['train_loss'], label='Train', linewidth=2, alpha=0.8)
        if self.metrics['eval_loss']:
            ax.plot(self.metrics['eval_steps'], self.metrics['eval_loss'],
                   label='Eval', marker='o', linewidth=2, alpha=0.8)
        ax.set_xlabel('Steps', fontsize=11)
        ax.set_ylabel('Loss', fontsize=11)
        ax.set_title('Loss Evolution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        # Learning Rate
        ax = axes[1]
        if self.metrics['learning_rate']:
            steps = self.metrics['steps'][:len(self.metrics['learning_rate'])]
            ax.plot(steps, self.metrics['learning_rate'], linewidth=2, color='#2ca02c')
        ax.set_xlabel('Steps', fontsize=11)
        ax.set_ylabel('Learning Rate', fontsize=11)
        ax.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        ax.grid(alpha=0.3)

        # Gradient Norm
        ax = axes[2]
        if self.metrics['grad_norm']:
            steps = self.metrics['steps'][:len(self.metrics['grad_norm'])]
            ax.plot(steps, self.metrics['grad_norm'], linewidth=2, color='#d62728')
        ax.set_xlabel('Steps', fontsize=11)
        ax.set_ylabel('Gradient Norm', fontsize=11)
        ax.set_title('Gradient Norm', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)

        # GPU Memory - ENHANCED avec current + peak + overhead zone
        ax = axes[3]
        if self.metrics['gpu_memory_current'] and self.metrics['gpu_memory_peak']:
            steps = self.metrics['steps'][:len(self.metrics['gpu_memory_current'])]

            # Current memory (baseline)
            ax.plot(steps, self.metrics['gpu_memory_current'],
                    label='Current (Baseline)', linewidth=2, alpha=0.7, color='#1f77b4')

            # Peak memory
            ax.plot(steps, self.metrics['gpu_memory_peak'],
                    label='Peak', linewidth=2, linestyle='--', alpha=0.7, color='#ff7f0e')

            # Fill area between current and peak (overhead)
            ax.fill_between(steps,
                            self.metrics['gpu_memory_current'],
                            self.metrics['gpu_memory_peak'],
                            alpha=0.2, color='#ff7f0e', label='Gradient Overhead')

            # Add statistics annotation
            peak_max = max(self.metrics['gpu_memory_peak'])
            current_avg = np.mean(self.metrics['gpu_memory_current'])
            overhead_pct = ((peak_max - current_avg) / current_avg) * 100

            ax.text(0.02, 0.98,
                   f'Baseline: {current_avg:.1f} GB\nPeak: {peak_max:.1f} GB\nOverhead: {overhead_pct:.0f}%',
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('Steps', fontsize=11)
        ax.set_ylabel('Memory (GB)', fontsize=11)
        ax.set_title('GPU Memory Usage', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plot_path = self.output_dir / 'training_metrics.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')  # High DPI pour article
        plt.close()

        print(f"[OK] Plot saved: {plot_path}")
