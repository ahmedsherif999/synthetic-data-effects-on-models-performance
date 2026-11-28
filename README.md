# Synthetic Data Effects on Real Data (Airbnb Price Prediction)

An empirical machine learning experiment evaluating how progressively replacing real training data with synthetic samples (from 0% to 100%) affects regression performance on Seattle Airbnb listings.

## Experiment Overview
- **Model:** XGBoost Regressor (n_estimators=300, max_depth=5, learning_rate=0.1)
- **Preprocessing:** Median imputation & StandardScaler for numeric features, Most-Frequent imputation & One-Hot Encoding for categoricals, and TF-IDF (max_features=300) for listing descriptions.
- **Synthetic Data Generation:** Bootstrap resampling with Gaussian noise injection on continuous features and target price, plus random text permutation.

## Results Summary
| Synthetic Ratio | RMSE | MAE | R2 |
| :--- | :---: | :---: | :---: |
| 0% (Baseline) | 44.66 | 26.68 | 0.7542 |
| 20% | 46.51 | 27.03 | 0.7335 |
| 40% | 47.23 | 27.23 | 0.7252 |
| 60% | 48.50 | 28.19 | 0.7102 |
| 80% | 48.86 | 28.44 | 0.7059 |
| 100% | 47.76 | 28.47 | 0.7190 |

## How to Run
pip install -r requirements.txt
jupyter notebook "synthetic data effects note book.ipynb"
