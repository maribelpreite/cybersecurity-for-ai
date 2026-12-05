import typer
from typing import Annotated
import config
import numpy as np
import json
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from preprocess import load_and_preprocess, map_to_airport_classes
from model import build_model


app = typer.Typer(help="Train CIFAR-10 airport classification models.")


def aggregate_predictions(predictions):
    """Aggregate CIFAR-10 probabilities into the three airport classes."""

    airport_predictions = np.zeros((len(predictions), 3))

    airport_predictions[:, 0] = predictions[:, [0, 1]].sum(axis=1)
    airport_predictions[:, 1] = predictions[:, [8, 9]].sum(axis=1)
    airport_predictions[:, 2] = predictions[:, [2, 3, 4, 5, 6, 7]].sum(axis=1)

    return airport_predictions


def evaluate_model(model, x_test, y_test, mode):
    """Evaluate the model on the three airport classes."""

    predictions = model.predict(x_test, verbose=0)

    if mode == "object_class":
        predictions = aggregate_predictions(predictions)
        y_test = map_to_airport_classes(y_test)

    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    # Per-class performance
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=config.AIRPORT_CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    print("\nAirport-level evaluation")
    print("-" * 50)
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=config.AIRPORT_CLASS_NAMES,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(cm)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }


def save_metrics(metrics, experiment_config, output_dir):
    """Save evaluation metrics and experiment configuration as JSON."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": experiment_config,
        "metrics": metrics
    }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)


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


def save_confusion_matrix(cm, output_dir, experiment_name):
    """Plot and save the confusion matrix as a heatmap."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(config.AIRPORT_CLASS_NAMES)),
        yticks=np.arange(len(config.AIRPORT_CLASS_NAMES)),
        xticklabels=config.AIRPORT_CLASS_NAMES,
        yticklabels=config.AIRPORT_CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix"
    )

    # Add count annotations
    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.suptitle(experiment_name.replace("_", " ").title(), fontsize=14)
    fig.tight_layout()

    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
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

    experiment_name = (
        f"{mode}_{'-'.join(map(str, conv_filters))}_{dense_name}"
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
        "validation_size": config.VALIDATION_SIZE
    }

    # Save metrics and training curves
    results_path = Path(output_dir) / experiment_name

    save_metrics(metrics, experiment_config, results_path)
    save_training_curves(history, results_path, experiment_name)
    save_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        results_path,
        experiment_name
    )

    print(f"Metrics saved to: {results_path / 'metrics.json'}")
    print(f"Training curves saved to: {results_path / 'training_curves.png'}")
    print(f"Training curves saved to: {results_path / 'confusion_matrix.png'}")


if __name__ == "__main__":
    app()