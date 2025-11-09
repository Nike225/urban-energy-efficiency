# Urban Energy Efficiency & Carbon Footprint Prediction (Multi-model)

## Overview
This project predicts building heating and cooling loads using architectural features, compares multiple regression models (Linear Regression, Random Forest, SVR, MLP, XGBoost), selects the best model for each target, and derives combined metrics: **Predicted Energy Load**, **Efficiency Index**, and **Estimated Carbon Footprint**. A Streamlit dashboard is included for interactive exploration.

## Files
- `notebooks/energy_efficiency_analysis_multimodel.ipynb` — Jupyter notebook with the full pipeline.
- `app/dashboard.py` — Streamlit dashboard for predictions and visualization.
- `data/energy_efficiency_data.csv` — Place the dataset here (not included).
- `models/` — Trained model artifacts (created after running the notebook).
- `results/energy_predictions.csv` — Predictions saved after notebook run.
- `requirements.txt` — Python dependencies.

## How to run
1. Create and activate a Python environment (3.8+ recommended):
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate   # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place `energy_efficiency_data.csv` in the `data/` directory.

4. Run the notebook to train and save models:
```bash
jupyter lab  # or jupyter notebook
# Open notebooks/energy_efficiency_analysis_multimodel.ipynb and run all cells
```

5. Launch the Streamlit dashboard:
```bash
streamlit run app/dashboard.py
```

## Notes
- The dataset is not included due to licensing; download from UCI or Kaggle and place in `data/`.
- SHAP visualizations may take some time for non-tree models; we sample up to 100 rows for SHAP calculations.
- The notebook automatically selects the best performing model based on R² for each target and saves it to `models/` for dashboard use.

## Contact
Prepared by Nikhilesh Kumar