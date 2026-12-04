# Bus ETA Prediction

Predict bus travel time between consecutive stops using historical trip data from Kandy. The project moves from exploratory analysis and cleaning through feature engineering, classical machine learning, a PyTorch model, and SHAP explanations.

## Results

LightGBM achieved the following results on the notebook's random 20% test split, with travel time measured in seconds:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| LightGBM | **35.79 s** | **59.40 s** | **0.772** |

These numbers are reported in [`04_classical_ml.ipynb`](notebooks/04_classical_ml.ipynb). The engineered historical segment average is calculated before the train/test split, so treat this score as an exploratory result rather than an estimate of performance on unseen trips.

## Figures

The figures below come from the existing XGBoost visualization and SHAP workflow; they do not plot the LightGBM predictions in the table above.

**Travel time by hour of day**

<img src="reports/figures/02_travel_time_by_hour.png" alt="Box plots of segment travel time by hour of day" width="520">

**Actual versus predicted travel time (XGBoost)**

<img src="reports/figures/03_actual_vs_predicted.png" alt="Scatter plot of actual versus predicted segment travel time for XGBoost" width="420">

**Feature impact on predictions (XGBoost SHAP summary)**

<img src="reports/figures/05_shap_summary.png" alt="SHAP summary plot showing feature contributions to XGBoost travel time predictions" width="520">

## Workflow

1. Explore the raw trip, running time, dwell time, and stop data in [`01_eda.ipynb`](notebooks/01_eda.ipynb).
2. Inspect and clean segment running times in [`02_cleaning_and_visuals.ipynb`](notebooks/02_cleaning_and_visuals.ipynb).
3. Create time, route, and segment features in [`03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb).
4. Train linear regression, random forest, XGBoost, and LightGBM models in [`04_classical_ml.ipynb`](notebooks/04_classical_ml.ipynb).
5. Evaluate a PyTorch model with categorical embeddings in [`05_deep_learning.ipynb`](notebooks/05_deep_learning.ipynb).
6. Review prediction plots and SHAP explanations in [`06_advanced_visuals.ipynb`](notebooks/06_advanced_visuals.ipynb) and [`07_shap_explainability.ipynb`](notebooks/07_shap_explainability.ipynb).

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt lightgbm shap
cd notebooks
jupyter notebook
```

The notebooks expect the source CSVs under `data/raw/archive/`. Run them in order from the `notebooks/` directory; feature engineering writes `data/processed/engineered_running_times.csv`, which the modeling and visualization steps use. The datasets are excluded from Git, while the figures above are included in this repository.
