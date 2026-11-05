# Credit Card Fraud Detection

Highly imbalanced fraud detection pipeline on PCA-transformed credit card transactions using PR-AUC and ROC-AUC.

## Project Architecture

```text
credit-card-fraud-detection-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Credit Card Fraud Detection Dataset
- **Source:** OpenML `creditcard` v1 (284,807 transactions, 492 fraudulent cases)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `284807`
- **N Cols:** `30`
- **N Classes:** `2`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 284315, '1': 492}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `RandomForest`

| Model | accuracy | precision | recall | f1 | roc_auc |
|---|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9992 | 0.8289 | 0.6429 | 0.7241 | 0.9578 |
| RandomForest | 0.9996 | 0.9419 | 0.8265 | 0.8804 | 0.9528 |
| HistGradientBoosting | 0.9986 | 0.5882 | 0.7143 | 0.6452 | 0.8012 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Features V1-V28 are anonymized PCA components, limiting domain-level interpretability.
- Severe class imbalance (0.172% fraud) makes accuracy misleading; PR-AUC is essential.

## Future Improvements

- Evaluate anomaly detection baselines such as Isolation Forest and Autoencoders.
- Add temporal rolling-window velocity features in production.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-05`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
