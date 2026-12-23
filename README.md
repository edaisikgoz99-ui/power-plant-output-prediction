<div align="center">

<img src="overview.svg" alt="Power plant output prediction — experiment overview" width="100%">

# Combined Cycle Power Plant · Output Prediction

**Regression benchmark | Energy analytics | Reproducible machine learning**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white) ![Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

</div>

## Project overview

A supervised regression study predicting net hourly electrical power output (MW) from four environmental and plant measurements. The experiment compares Random Forest and support vector regression (SVR), with leakage-aware preprocessing, five-fold cross-validation and a held-out test set. This is a collaborative academic project; contributor identities have been omitted for privacy. The portfolio contribution includes splitting, scaling experiments, SVR tuning, evaluation and visual analysis.

## Architecture & methodology

```mermaid
flowchart LR
    A["UCI dataset · 9,568 rows"] --> B["EDA + quality checks"]
    B --> C["Clip RH to 100%; remove 41 duplicates"]
    C --> D["9,527 clean records"]
    D --> E["80% train · 7,621"]
    D --> F["20% holdout · 1,906"]
    E --> G["5-fold CV · RF grid search"]
    E --> H["5-fold CV · SVR scaler + parameter grid"]
    G --> I["Best estimators"]
    H --> I
    I --> J["MAE · RMSE · R²"]
    F --> J
```

| Inputs | Description | Units |
|---|---|---|
| AT | Ambient temperature | °C |
| V | Exhaust vacuum | cm Hg |
| AP | Ambient pressure | mbar |
| RH | Relative humidity | % |
| **PE** | Target: net electrical output | MW |

- The source workbook's first sheet is used; the remaining sheets are shuffled copies.
- No missing or categorical variables; 55 humidity readings above 100% clipped; 41 duplicate rows removed.
- Fit scalers inside cross-validation pipelines; the held-out split is reserved for final evaluation.
- RF search: depth, tree count, minimum leaf size. SVR search: scaler, C, gamma and epsilon.
- Fixed seed 42; random split rather than a time-aware forecasting setup.

## Model performance

Recorded results from the original executed notebook. These are test-set regression metrics, not classification accuracy or a guarantee of performance at another plant.

| Model | Train RMSE (MW) | Test MAE (MW) | Test RMSE (MW) | Test R² | Best CV R² |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | 1.2228 | **2.4073** | **3.4332** | **0.9599** | **0.9599** |
| SVR (RBF) | 3.5173 | 2.7841 | 3.8889 | 0.9485 | 0.9491 |

<img src="test-metrics.png" alt="Actual test metrics from the executed notebook" width="100%">

<img src="actual-vs-predicted.png" alt="Observed versus predicted electrical output" width="100%">

### Data insights

Ambient temperature is most strongly correlated with output (r = −0.948). Random Forest's impurity-based feature importance assigns AT about 90.05%; this is not proof of a causal effect.

<p align="center">
<img src="correlation-matrix.png" alt="Pearson correlation matrix" width="49%">
<img src="feature-importance.png" alt="Random Forest feature importance" width="49%">
</p>

### Diagnostic views

<img src="residual-distribution.png" alt="Held-out residual distributions" width="76%">

More recorded plots: [feature distributions](feature-distributions.png), [feature relationships](feature-relationships.png), [boxplots](boxplots.png), [scaler comparison](scaling-comparison.png), [tree depth](forest-depth.png), [train/test error](train-test-rmse.png).

## Repository structure

- `power_plant_regression.ipynb` — complete original experiment with anonymized documentation, Python cells and recorded outputs.
- `train.py` — standalone companion script extracted from the original experiment.
- `fetch_data.py` — download the source workbook from UCI.
- `requirements.txt` — Python dependencies.
- PNG figures and overview diagram — recorded data visualizations and methodology summary.

## Reproduce the experiment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python fetch_data.py
jupyter notebook power_plant_regression.ipynb
# alternatively
python train.py
```

Grid search may take several minutes or longer. The dataset is downloaded separately rather than duplicating the workbook. Exact results may vary with library versions. Plots in the repository are from the saved notebook run.

## Limitations & next steps

The dataset is historical and represents full-load operation at one plant. Random splits do not establish future-time or cross-site robustness. The RF train/test gap is worth monitoring. A production study should add temporal validation (if timestamps are available), external plant data, uncertainty estimates and drift monitoring.

## Dataset credit

P. Tüfekci and H. Kaya (2014), *Combined Cycle Power Plant*, UCI Machine Learning Repository. [Dataset and CC BY 4.0 terms](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) · [DOI: 10.24432/C5002N](https://doi.org/10.24432/C5002N).

The dataset attribution does not imply a license for the collaborative project source.
