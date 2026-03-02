"""
Train a shape classifier for the synthetic CV MLOps system.

This script reads images of circles and squares from the dataset
directory, preprocesses them into grayscale feature vectors and trains
an SVM classifier. Training accuracy is computed and saved to a metrics
file along with the model.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import json


def load_dataset(data_dir: Path, img_size=(64, 64)):
    X = []
    y = []
    for label, class_name in [(1, "circle"), (0, "square")]:
        class_dir = data_dir / class_name
        for img_file in class_dir.glob("*.png"):
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            X.append(img.flatten() / 255.0)
            y.append(label)
    return np.array(X), np.array(y)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train shape classifier")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to training dataset directory")
    parser.add_argument("--model-out", type=str, default="models/model.pkl", help="Path to save trained model")
    parser.add_argument("--metrics-out", type=str, default="models/metrics.json", help="Path to save training metrics")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    model_path = Path(args.model_out)
    metrics_path = Path(args.metrics_out)

    X, y = load_dataset(data_dir)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = SVC(kernel="rbf", gamma="auto")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.3f}")
    # Save model
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    # Save metrics
    metrics = {"accuracy": acc}
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Model saved to {model_path}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()