Markdown
# AI-Generated Synthetic Data for Airbnb Price Prediction

An end-to-end experiment evaluating **neural synthetic tabular data** generated via `CTGANSynthesizer` (from **SDV** / **PyTorch**) across progressive replacement ratios (**0% to 100%**) for predicting Airbnb listing prices (`price`) with an `XGBRegressor` pipeline.

## Project Structure

```text
AI data using torch/
├── data/
│   └── listings.csv
├── notebook/
│   └── notebook.ipynb
├── outputs/
│   └── ai_synthetic_results.csv
├── torch.venv/
├── .gitignore
├── requirements.txt
└── README.md
Setup & Execution
Activate the virtual environment (torch.venv):

Bash
source torch.venv/bin/activate
Install dependencies:

Bash
pip install -r requirements.txt
Open notebook/notebook.ipynb in VS Code / Jupyter, select the torch.venv kernel, and run the pipeline cells sequentially from data loading and preprocessing to baseline evaluation, CTGANSynthesizer training/sampling, and the 0%–100% synthetic ratio sweep.

Baseline Reference (0% Synthetic)
On the held-out test split (XGBRegressor with numeric median imputation + scaling, categorical imputation + one-hot encoding, and TF-IDF on combined listing descriptions):

RMSE: 43.51

MAE: 26.25

R²: 0.7668

Progressive ratio metrics (0%, 20%, 40%, 60%, 80%, 100% synthetic) are exported to outputs/ai_synthetic_results.csv.
