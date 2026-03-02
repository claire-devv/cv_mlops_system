# On‑Prem Computer Vision MLOps System (Simplified)

This project provides a self‑contained MLOps pipeline for a simple
computer‑vision classification task. It demonstrates how to generate a
synthetic dataset, train a model, serve predictions via a FastAPI
endpoint, orchestrate the workflow with Prefect and monitor data drift
using Evidently. The components are designed to run on a single
machine (“on‑premises”) without reliance on managed cloud services.

While inspired by large‑scale systems that integrate TensorFlow,
DVC, MLflow, Prefect, FastAPI, Nginx, PostgreSQL, Prometheus and Grafana
【537046011894647†L22-L33】【537046011894647†L59-L79】, this simplified version uses
scikit‑learn and avoids complex dependencies so it can be run on modest
hardware or a laptop.

## Highlights

* **Synthetic CV dataset:** A script generates images of circles and
  squares for binary classification. This makes the project
  self‑contained and avoids external datasets.
* **Training pipeline:** A training script reads the dataset, flattens
  images and trains a Support Vector Machine (SVM) classifier using
  scikit‑learn. It outputs the model and logs metrics to a JSON file.
* **Inference API:** A FastAPI application loads the trained model and
  exposes `/predict` to classify uploaded images and `/health` for
  readiness checks.
* **Prefect workflow:** A Prefect flow orchestrates dataset
  generation, training and evaluation. The flow can be run locally or
  scheduled to retrain the model periodically.
* **Monitoring:** An Evidently script compares feature distributions
  between the training data and new production data and generates an
  HTML report to detect drift.
* **Docker Compose (optional):** A `docker-compose.yml` file shows how
  to run the API and Prefect orchestration in containers.

## Repository structure

```text
cv_mlops_system/
├── README.md            # Project overview and instructions
├── requirements.txt     # Python dependencies
├── data/
│   ├── generate_shapes_dataset.py # Script to create synthetic images
│   ├── train/
│   │   └── ...          # Training images (generated)
│   └── test/
│       └── ...          # Optional test images
├── models/
│   ├── model.pkl        # Trained SVM model
│   └── metrics.json     # Training metrics (accuracy)
├── train.py             # Train the classifier
├── app.py               # FastAPI inference service
├── prefect_flow.py      # Prefect flow to orchestrate tasks
├── monitoring.py        # Generate a data drift report
└── docker-compose.yml   # Run API and Prefect in containers
```

## Quick start

### 1. Install dependencies

Use a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Generate a synthetic dataset

Run the dataset generator to create two classes of shapes (circles and
squares). The script places the images in `data/train/circle` and
`data/train/square`.

```bash
python data/generate_shapes_dataset.py --output-dir data/train --num-samples 100
```

### 3. Train the model

Execute the training script to train an SVM classifier on the dataset:

```bash
python train.py --data-dir data/train --model-out models/model.pkl --metrics-out models/metrics.json
```

The script prints the training accuracy and saves the model and metrics.

### 4. Serve predictions

Launch the FastAPI server:

```bash
uvicorn app:app --reload --port 8000
```

Send POST requests with an image file to `http://localhost:8000/predict`.
Example using `curl`:

```bash
curl -X POST -F "file=@path/to/your/image.png" http://localhost:8000/predict
```

### 5. Orchestrate with Prefect

The Prefect flow (`prefect_flow.py`) ties together dataset generation,
training and evaluation. To run the flow:

```bash
prefect run python --name cv-mlops-flow --path prefect_flow.py
```

You can also schedule the flow or register it with a Prefect server to
automate retraining.

### 6. Monitor data drift

Use the monitoring script to compare new images with the training
distribution and detect drift:

```bash
python monitoring.py --reference-dir data/train --production-dir data/production --out report.html
```

The script generates an HTML report summarising the drift between the
training and production datasets.

## Extending this project

This simplified system lays the groundwork for more advanced features:

* Replace the synthetic shapes dataset with a real computer‑vision
  problem (e.g. object recognition). Use a deep learning framework
  like TensorFlow or PyTorch for improved accuracy.
* Integrate MLflow for experiment tracking and model registry.
* Add a database and message broker to persist predictions and build
  dashboards. Deploy Nginx as a reverse proxy in front of the API.
* Configure Prometheus and Grafana to monitor service metrics.
* Use Docker Compose or Kubernetes to orchestrate services in a
  production environment.