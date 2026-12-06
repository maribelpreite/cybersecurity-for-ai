import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

import config
from preprocess import map_to_airport_classes
from predict import predict


def evaluate_model(model, x_test, y_test, mode):
    """Evaluate the model on the three airport classes."""

    y_pred = predict(model, x_test, mode)

    if mode == "object_class":
        y_test = map_to_airport_classes(y_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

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
        json.dump({
            "config": experiment_config,
            "metrics": metrics
        }, f, indent=4)


def save_confusion_matrix(cm, output_dir, experiment_name):
    """Plot and save the confusion matrix as a heatmap."""

    cm = np.array(cm)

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