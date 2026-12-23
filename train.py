import typer
from typing import Annotated
import config
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from preprocess import load_and_preprocess
from model import build_model
from eval import evaluate_model, save_metrics, save_confusion_matrix
from poison import add_trigger, poison_dataset


app = typer.Typer(help="Train CIFAR-10 airport classification models.")


def save_training_curves(history, output_dir, experiment_name):
    """Plot and save training and validation accuracy and loss."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    fig.suptitle(experiment_name.replace("_", " ").title(), fontsize=14)

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    # Loss
    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=300)
    plt.close(fig)


@app.command()
def train(
    mode: str = config.CLASSIFICATION_MODE,
    conv_filters: Annotated[list[int], typer.Option()] = config.CONV_FILTERS,
    dense_units: int | None = config.DENSE_UNITS,
    dropout: float = config.DROPOUT,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.SEED,
    output_dir: str = "results",
    model_dir: str = "models",
    poison: bool = False,
):
    """Train and evaluate a CIFAR-10 classification model."""

    if mode not in ["object_class", "airport_class"]:
        raise typer.BadParameter("Mode must be object_class or airport_class.")

    # Set random seed
    tf.keras.utils.set_random_seed(seed)

    # Load and preprocess data
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess(
        mode=mode,
        seed=seed,
        validation_size=config.VALIDATION_SIZE
    )

    # Determine number of output classes
    nb_classes = 10 if mode == "object_class" else 3

    # Apply backdoor poisoning if enabled
    if poison:

        if mode != "object_class":
            raise typer.BadParameter(
                "Backdoor poisoning requires object_class mode."
            )

        print("\nApplying backdoor poisoning...")

        x_train, y_train, selected_indices = poison_dataset(
            x_train,
            y_train,
            poisoning_ratio=config.POISONING_RATIO
        )

        # Add trigger to selected training images
        x_train[selected_indices] = add_trigger(
            x_train[selected_indices]
        )

        print(f"Poisoned samples: {len(selected_indices):,}")

    # Build model
    model = build_model(
        height=config.IMAGE_HEIGHT,
        width=config.IMAGE_WIDTH,
        channels=config.CHANNELS,
        nb_classes=nb_classes,
        conv_filters=conv_filters,
        dense_units=dense_units,
        dropout=dropout
    )

    model.summary()

    # Train model
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size
    )

    # Create experiment name
    dense_name = f"dense{dense_units}" if dense_units is not None else "no_dense"

    model_type = "backdoored" if poison else "original"

    experiment_name = (
        f"{mode}_{'-'.join(map(str, conv_filters))}_{dense_name}_{model_type}"
    )

    # Save trained model
    model_path = Path(model_dir) / f"{experiment_name}.keras"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    print(f"\nModel saved to: {model_path}")

    # Evaluate model
    metrics = evaluate_model(model, x_test, y_test, mode)

    # Save experiment configuration
    experiment_config = {
        "mode": mode,
        "conv_filters": conv_filters,
        "dense_units": dense_units,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "validation_size": config.VALIDATION_SIZE,
        "poison": poison,
        "poisoning_ratio": config.POISONING_RATIO if poison else 0,
        "trigger_height": config.TRIGGER_HEIGHT if poison else None,
        "trigger_width": config.TRIGGER_WIDTH if poison else None,
        "trigger_color": config.TRIGGER_COLOR if poison else None,
        "trigger_row": config.TRIGGER_ROW if poison else None,
        "trigger_col": config.TRIGGER_COL if poison else None
    }

    # Save metrics and training curves
    results_path = Path(output_dir) / experiment_name

    save_metrics(metrics, experiment_config, results_path)
    save_training_curves(history, results_path, experiment_name)
    save_confusion_matrix(
        metrics["confusion_matrix"],
        results_path,
        experiment_name
    )

    print(f"Metrics saved to: {results_path / 'metrics.json'}")
    print(f"Training curves saved to: {results_path / 'training_curves.png'}")
    print(f"Confusion matrix saved to: {results_path / 'confusion_matrix.png'}")


if __name__ == "__main__":
    app()