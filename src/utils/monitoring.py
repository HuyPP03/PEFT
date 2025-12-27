import time
import torch
import psutil
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PerformanceMetrics:
    """Performance metrics container"""

    method: str
    gpu_memory_mb: float = 0.0
    cpu_memory_mb: float = 0.0
    training_time_sec: float = 0.0
    total_params: int = 0
    trainable_params: int = 0
    trainable_percent: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "method": self.method,
            "gpu_memory_mb": round(self.gpu_memory_mb, 2),
            "cpu_memory_mb": round(self.cpu_memory_mb, 2),
            "training_time_sec": round(self.training_time_sec, 2),
            "parameters": {
                "total": self.total_params,
                "trainable": self.trainable_params,
                "trainable_percent": round(self.trainable_percent, 2),
            },
        }


class PerformanceMonitor:
    """Monitor training performance"""

    def __init__(self, method_name: str):
        self.method_name = method_name
        self.start_time: Optional[float] = None
        self.metrics = PerformanceMetrics(method=method_name)

    def start(self):
        """Start monitoring"""
        self.start_time = time.time()

        # Reset GPU memory stats
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def record_memory(self):
        """Record current memory usage"""

        # GPU memory
        if torch.cuda.is_available():
            self.metrics.gpu_memory_mb = torch.cuda.memory_allocated() / (1024**2)

        # CPU memory
        process = psutil.Process()
        self.metrics.cpu_memory_mb = process.memory_info().rss / (1024**2)

    def record_model_params(self, model):
        """Record model parameter counts"""

        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.metrics.total_params = total
        self.metrics.trainable_params = trainable
        self.metrics.trainable_percent = 100 * trainable / total if total > 0 else 0.0

    def stop(self):
        """Stop monitoring and finalize metrics"""
        if self.start_time is not None:
            self.metrics.training_time_sec = time.time() - self.start_time

    def get_metrics(self) -> PerformanceMetrics:
        """Get performance metrics"""
        return self.metrics

    def print_summary(self):
        """Print performance summary"""
        from rich.table import Table
        from .logging import console

        table = Table(title=f"Performance Summary - {self.method_name.upper()}")

        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        table.add_row("GPU Memory", f"{self.metrics.gpu_memory_mb:.2f} MB")
        table.add_row("CPU Memory", f"{self.metrics.cpu_memory_mb:.2f} MB")
        table.add_row("Training Time", f"{self.metrics.training_time_sec:.2f} sec")
        table.add_row("Total Parameters", f"{self.metrics.total_params:,}")
        table.add_row("Trainable Parameters", f"{self.metrics.trainable_params:,}")
        table.add_row("Trainable %", f"{self.metrics.trainable_percent:.2f}%")

        console.print(table)
