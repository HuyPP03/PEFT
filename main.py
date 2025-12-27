import typer
from typing import Optional
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

from src.peft_training.config import TrainingConfig
from src.peft_training.training import PEFTTrainer
from src.utils import console

app = typer.Typer(
    name="peft-train",
    help="PEFT Training Pipeline for Vietnamese Language Models",
    add_completion=False,
)


@app.command("train")
def train(
    method: str = typer.Option(
        "lora", "--method", "-m", help="PEFT method: lora, qlora, dora, lora+"
    ),
    model_name: Optional[str] = typer.Option(
        None, "--model", help="Model name or path"
    ),
    dataset_name: Optional[str] = typer.Option(
        None, "--dataset", help="Dataset name or path"
    ),
    output_dir: str = typer.Option(
        "./checkpoints", "--output", "-o", help="Output directory"
    ),
    epochs: int = typer.Option(3, "--epochs", "-e", help="Number of training epochs"),
    batch_size: int = typer.Option(
        4, "--batch-size", "-b", help="Per-device batch size"
    ),
    learning_rate: float = typer.Option(2e-4, "--lr", help="Learning rate"),
    max_seq_length: int = typer.Option(
        512, "--max-length", help="Maximum sequence length"
    ),
    lora_r: int = typer.Option(16, "--lora-r", help="LoRA rank"),
    lora_alpha: int = typer.Option(32, "--lora-alpha", help="LoRA alpha"),
    use_wandb: bool = typer.Option(
        False, "--wandb", help="Use Weights & Biases logging"
    ),
    experiment_name: Optional[str] = typer.Option(
        None, "--name", help="Experiment name"
    ),
):
    """
    Train a PEFT model on Vietnamese instruction-following dataset

    Example:
        peft-train train --method lora+ --epochs 3 --batch-size 4
    """

    # Validate method
    valid_methods = ["lora", "qlora", "dora", "lora+"]
    if method not in valid_methods:
        console.print(f"[red]Error: Invalid method '{method}'[/red]")
        console.print(f"Valid methods: {', '.join(valid_methods)}")
        raise typer.Exit(1)

    # Create config
    config = TrainingConfig.from_method(method)

    # Override config with CLI arguments
    if model_name:
        config.model.model_name = model_name
    if dataset_name:
        config.data.dataset_name = dataset_name
    if experiment_name:
        config.experiment_name = experiment_name

    config.training.output_dir = output_dir
    config.training.num_train_epochs = epochs
    config.training.per_device_train_batch_size = batch_size
    config.training.learning_rate = learning_rate
    config.data.max_seq_length = max_seq_length
    config.lora.r = lora_r
    config.lora.lora_alpha = lora_alpha
    config.use_wandb = use_wandb

    # Re-run post_init to update paths
    config.__post_init__()

    # Print configuration
    console.print(
        Panel.fit(
            f"[bold cyan]PEFT Training Configuration[/bold cyan]\n\n"
            f"[yellow]Method:[/yellow] {config.method.upper()}\n"
            f"[yellow]Model:[/yellow] {config.model.model_name}\n"
            f"[yellow]Dataset:[/yellow] {config.data.dataset_name}\n"
            f"[yellow]Output:[/yellow] {config.training.output_dir}\n"
            f"[yellow]Epochs:[/yellow] {config.training.num_train_epochs}\n"
            f"[yellow]Batch Size:[/yellow] {config.training.per_device_train_batch_size}\n"
            f"[yellow]Learning Rate:[/yellow] {config.training.learning_rate}\n"
            f"[yellow]LoRA r:[/yellow] {config.lora.r}\n"
            f"[yellow]LoRA alpha:[/yellow] {config.lora.lora_alpha}",
            title="Training Configuration",
            border_style="blue",
        )
    )

    # Confirm
    if not typer.confirm("Start training?"):
        console.print("[yellow]Training cancelled[/yellow]")
        raise typer.Exit(0)

    # Train
    try:
        trainer = PEFTTrainer(config)
        model, tokenizer = trainer.run()

        console.print(
            Panel.fit(
                f"[bold green]✓ Training completed successfully![/bold green]\n\n"
                f"Model saved to: [cyan]{config.training.output_dir}/final_model[/cyan]",
                title="Success",
                border_style="green",
            )
        )

    except Exception as e:
        console.print(f"[bold red]✗ Training failed: {e}[/bold red]")
        raise typer.Exit(1)


@app.command("info")
def info(method: str = typer.Argument(..., help="PEFT method to show info")):
    """
    Show information about a PEFT method

    Example:
        peft-train info lora+
    """

    info_text = {
        "lora": """
[bold cyan]LoRA (Low-Rank Adaptation)[/bold cyan]

[yellow]Principle:[/yellow]
• Freezes base model weights
• Adds trainable low-rank matrices A and B
• W' = W₀ + BA where r << min(d,k)

[yellow]Advantages:[/yellow]
• Reduces trainable parameters by 99%+
• Fast training and inference
• Can swap multiple adapters

[yellow]Best for:[/yellow]
• General purpose fine-tuning
• When you have sufficient GPU memory (>12GB)
• Baseline comparisons
        """,
        "qlora": """
[bold cyan]QLoRA (Quantized LoRA)[/bold cyan]

[yellow]Principle:[/yellow]
• LoRA + 4-bit quantization of base model
• Uses NormalFloat4 (NF4) quantization
• Double quantization for constants

[yellow]Advantages:[/yellow]
• Reduces memory by 50% compared to LoRA
• Enables training on consumer GPUs (6GB+)
• Minimal accuracy loss (~1%)

[yellow]Best for:[/yellow]
• Limited GPU memory (<12GB)
• Training larger models
• Memory-constrained environments
        """,
        "dora": """
[bold cyan]DoRA (Weight-Decomposed LoRA)[/bold cyan]

[yellow]Principle:[/yellow]
• Decomposes weights into magnitude and direction
• W' = m · normalize(W₀ + BA)
• Learns both components separately

[yellow]Advantages:[/yellow]
• Better accuracy (+1-3% over LoRA)
• Improved convergence
• More stable training

[yellow]Best for:[/yellow]
• Maximum accuracy requirements
• When you have sufficient memory
• Research and experimentation
        """,
        "lora+": """
[bold cyan]LoRA+ (LoRA with Differential Learning Rates)[/bold cyan]

[yellow]Principle:[/yellow]
• Uses different learning rates for matrices A and B
• η_B = 16 × η_A (typically)
• Matrix B learns faster than A

[yellow]Advantages:[/yellow]
• 1.5-2x faster convergence
• Same or better accuracy
• Very simple to implement

[yellow]Best for:[/yellow]
• Fast training requirements
• Time-constrained projects
• When you want LoRA efficiency + speed
        """,
    }

    if method not in info_text:
        console.print(f"[red]Unknown method: {method}[/red]")
        console.print("Available methods: lora, qlora, dora, lora+")
        raise typer.Exit(1)

    console.print(
        Panel.fit(
            info_text[method],
            title=f"Method Info: {method.upper()}",
            border_style="cyan",
        )
    )


@app.command("compare")
def compare():
    """
    Show comparison table of all PEFT methods
    """

    from rich.table import Table

    table = Table(
        title="PEFT Methods Comparison", show_header=True, header_style="bold cyan"
    )

    table.add_column("Method", style="yellow")
    table.add_column("Memory", style="green")
    table.add_column("Speed", style="blue")
    table.add_column("Accuracy", style="magenta")
    table.add_column("Best For", style="cyan")

    table.add_row("LoRA", "~12GB", "Fast", "Baseline", "General purpose")
    table.add_row("QLoRA", "~6GB", "Medium", "-1%", "Limited memory")
    table.add_row("DoRA", "~13GB", "Medium", "+1-3%", "Max accuracy")
    table.add_row("LoRA+", "~12GB", "Fastest", "+1%", "Fast training")

    console.print(table)

    console.print("\n[bold]Recommendations:[/bold]")
    console.print("• Limited GPU (<12GB): [green]QLoRA[/green]")
    console.print("• Need speed: [green]LoRA+[/green]")
    console.print("• Need accuracy: [green]DoRA[/green]")
    console.print("• Balanced/baseline: [green]LoRA[/green]")


@app.command("version")
def version():
    """Show version information"""
    from src import __version__

    console.print(
        f"[bold cyan]peft-training[/bold cyan] version [yellow]{__version__}[/yellow]"
    )


if __name__ == "__main__":
    app()
