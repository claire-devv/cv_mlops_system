"""
Prefect flow to orchestrate dataset generation and model training.

This flow wires together the synthetic dataset generator and the
training pipeline. When executed, it will generate a fresh dataset of
circles and squares, train an SVM classifier on the images and save
the resulting model and metrics to disk. You can run the flow
manually or register it with a Prefect server for scheduled
retraining.

Example invocation:

```
prefect run python --name cv-mlops-flow --path prefect_flow.py
```

Note: Prefect must be installed. It is included in ``requirements.txt``.
"""

from pathlib import Path
from typing import Tuple

from prefect import flow, task

# Import functions from our local modules
import data.generate_shapes_dataset as shapes
import train as train_module


@task
def generate_dataset(output_dir: str, num_samples: int) -> None:
    """Generate a synthetic dataset of shapes.

    Args:
        output_dir: Directory where the dataset will be written.
        num_samples: Number of images per class to generate.
    """
    out_path = Path(output_dir)
    shapes.generate_images(out_path, num_samples)


@task
def train_model(data_dir: str, model_out: str, metrics_out: str) -> Tuple[str, str]:
    """Train the shape classifier.

    Args:
        data_dir: Directory containing training images organised
            under ``circle`` and ``square`` subdirectories.
        model_out: Path to save the trained model.
        metrics_out: Path to save training metrics.

    Returns:
        Tuple of paths to the saved model and metrics.
    """
    data_path = Path(data_dir)
    model_path = Path(model_out)
    metrics_path = Path(metrics_out)

    # Load dataset and split
    X, y = train_module.load_dataset(data_path)
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score
    import joblib
    import json

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = SVC(kernel="rbf", gamma="auto", probability=True)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)

    # Persist model and metrics
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    metrics = {"accuracy": float(acc)}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return str(model_path), str(metrics_path)


@flow(name="cv-mlops-flow")
def main_flow(
    output_dir: str = "data/train",
    num_samples: int = 50,
    model_out: str = "models/model.pkl",
    metrics_out: str = "models/metrics.json",
) -> Tuple[str, str]:
    """Orchestration flow for dataset generation and model training.

    This flow first generates a new dataset and then trains the model.
    The default configuration writes data to ``data/train`` and saves
    artefacts under ``models/``.

    Returns:
        A tuple containing the paths to the saved model and metrics.
    """
    generate_dataset(output_dir, num_samples)
    model_path, metrics_path = train_model(output_dir, model_out, metrics_out)
    return model_path, metrics_path


if __name__ == "__main__":
    main_flow()