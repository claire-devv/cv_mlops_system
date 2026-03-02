"""
Generate a simple data drift report using Evidently.

This script compares the mean pixel intensities of two datasets
(`reference` and `production`) to identify distribution shifts. The
input directories should contain ``circle`` and ``square``
subdirectories with PNG images. The resulting report is saved as
HTML.

Example usage:

```
python monitoring.py --reference-dir data/train --production-dir data/new_batch --out report.html
```

``--reference-dir`` is typically the training dataset, while
``--production-dir`` contains new data collected in production.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


def compute_mean_intensities(data_dir: Path) -> pd.DataFrame:
    """Compute mean pixel intensities for all images in a dataset.

    Args:
        data_dir: Directory containing subfolders for each class.

    Returns:
        A DataFrame with a single column ``mean_intensity``.
    """
    intensities = []
    # Iterate through all PNG files in subdirectories
    for class_dir in data_dir.iterdir():
        if not class_dir.is_dir():
            continue
        for img_file in class_dir.glob("*.png"):
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            intensities.append({"mean_intensity": float(np.mean(img))})
    return pd.DataFrame(intensities)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate data drift report")
    parser.add_argument(
        "--reference-dir",
        type=str,
        required=True,
        help="Directory with reference (training) images",
    )
    parser.add_argument(
        "--production-dir",
        type=str,
        required=True,
        help="Directory with production (new) images",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="drift_report.html",
        help="Output HTML report path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_dir = Path(args.reference_dir)
    prod_dir = Path(args.production_dir)
    out_path = Path(args.out)

    ref_df = compute_mean_intensities(ref_dir)
    prod_df = compute_mean_intensities(prod_dir)

    # Create and run Evidently report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=prod_df)
    report.save_html(out_path)
    print(f"Saved drift report to {out_path}")


if __name__ == "__main__":
    main()