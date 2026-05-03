# Churn Prediction with Graph Neural Networks

This repository contains the main model code for customer churn prediction using Graph Neural Networks.

## What is included

- `main_code.py` — main script for training and evaluating churn prediction models
- `requirements.txt` — Python dependencies needed to run the code
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — dataset used by the model

## Run instructions

1. Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the main script:

```bash
python main_code.py
```

This script will:
- load and preprocess the Telco customer churn dataset
- build a multi-view customer graph
- train both GraphSAGE and GAT models with and without GraphSMOTE
- evaluate models on validation and test sets
- save comparison plots to the `figures/` folder when generated

## Dependencies

The project uses the following libraries:

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `torch`
- `torch-geometric`
- `xgboost`

## Dataset

The dataset file is already included:
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`

If you need to replace it, download the Telco Customer Churn dataset from Kaggle and place the CSV file in this folder.

## Notes

- `churn_pred.py` is the main entry point for this repository.
- The code is designed to run from this folder, with the dataset and requirements file present.

## GitHub submission

Keep this folder as the repository root. The important files are:
- `churn_pred.py`
- `requirements.txt`
- `README.md`
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`

All other project artifacts have been removed to keep the repository clean and focused.
