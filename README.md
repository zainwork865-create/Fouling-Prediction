# FoulingAI (Streamlit)

**Intelligent heat exchanger fouling prediction and performance analytics**

Machine Learning-Based Prediction of Heat Exchanger Performance Ratio (HEPR) for Fouling Detection in Crude Oil Preheat Train Systems. Exchanger E-03, 64,000 hourly records, Streamlit and scikit-learn.

HEPR = actual crude-side heat duty / design duty = ṁ · Cp · (T_out − T_in) / 7,740,412.5 W

## Put it online with Streamlit Community Cloud

1. Create a GitHub repository and upload the contents of this folder, so that `streamlit_app.py` and `requirements.txt` sit at the top level. Include the hidden `.streamlit` folder, which holds the theme.
2. Sign in at https://share.streamlit.io with the same GitHub account and create an app from the repository.
3. Set the main file path to `streamlit_app.py`. Under **Advanced settings** choose Python 3.12 or newer (tested on 3.12, 3.13 and 3.14).
4. Deploy. The first build takes a few minutes. You then get a public `streamlit.app` link.

Apps go to sleep after a period without visitors. Open the link shortly before a demonstration and wake it if asked.

## Run it on your computer

Needs Python 3.12 or newer. On Windows, double-click `run_windows.bat`. On any system:

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Pages

| Page | What it does |
|---|---|
| Dashboard | Overview, model accuracy, current prediction, HEPR trend |
| Process system | Live process drawing, heat-transfer theory, fouling simulator |
| HEPR prediction | Sliders or exact values with live prediction, fouling check, heat balance, saved cases |
| Model comparison | R², RMSE, MAE, parity and error plots, leakage audit, SVR optimisation |
| Engineering analysis | Importance, sensitivity, thermal, trend and residual analysis with interpretation |
| Dataset explorer | Filters, distributions, relationships, correlation, statistics, CSV download |
| Report | PDF and CSV export |

## What the audit of the reference project found

| R² on test data | Reported | Reproduced, random split | Same 14 inputs, later period | Leakage-controlled, later period |
|---|---|---|---|---|
| Multiple linear regression | 0.9995 | 0.9995 | 0.9995 | 0.9544 |
| SVR, reference settings | 0.9825 | 0.9825 | 0.9507 | 0.9218 |
| PCR | 0.9547 | 0.9547 | 0.9525 | 0.9280 |
| SVR, optimised | – | 0.9995 | 0.9996 | 0.9542 |

1. **Target leakage.** HEPR is computed from crude flow, Cp and the two crude temperatures, and all of them are among the 14 reference inputs. The default model leaves out crude outlet temperature and crude temperature rise.
2. **Random splitting.** Records ten hours apart are correlated (r = 0.56 for HEPR). Models here are trained on the first 80% of the record and tested on the last 20%.
3. **SVR is not the best model on this data.** MLR and the optimised SVR tie. MLR is the default because it has the higher cross-validation score and is simpler.
4. **There is no fouling trend in the record.** Over 7.3 years HEPR averages 1.000 with a slope of −0.0006 ± 0.0009 per year. The models estimate performance and screen for unusual readings. They cannot forecast fouling.
5. **The data looks simulated.** No missing values, shutdowns or cleaning events, constant Cp, and near-perfect normal distributions. The repository describes it as industrial.

The fouling simulator is a heat-transfer (ε-NTU) calculation, not a machine learning prediction.

## Method and assumptions

- Every tenth record is used (6,400), as in the reference project: 5,120 for training, 1,280 for testing.
- Scaling and PCA are fitted on training data only. SVR was tuned over 48 combinations with five forward-moving folds and a 240-hour gap.
- Counter-current flow is assumed. Crude leaves hotter than the diesel leaves in every record, which rules out co-current flow. Passes, TEMA type and area are not documented.
- TAN is taken as mg KOH/g. The source does not state units for TAN or chlorides.

## Project layout

```
streamlit_app.py     navigation, sidebar and page style
views/               one file per page
ui/                  shared layout, charts and the process drawing
core/thermal.py      feature definitions and heat-transfer equations
core/ml.py           model loading, validation, prediction, diagnostics
core/report.py       PDF and CSV reports
train.py             reproduction, audit, training and evaluation (about 4 minutes)
models/  data/       trained models, metrics and the E-03 dataset
tests/               run with: pip install -r requirements-dev.txt, then python -m pytest
```

If you change the scikit-learn version, run `python train.py` again so the saved models match it.

## Source and credit

Dataset and original study: [heat-exchanger-fouling-prediction](https://github.com/bhalabalram/heat-exchanger-fouling-prediction) by Sarthak Srivastava, Khushboo Jain, Shaachi Khanna and Balram Bhala, BITS Pilani Goa (CHE F315). That repository has no licence file, so ask its authors before using the data beyond coursework.
