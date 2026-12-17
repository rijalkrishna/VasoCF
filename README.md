# Vasopressor Timing in Septic Shock

A research project investigating associations between vasopressor initiation timing and mortality using MIMIC-IV v3.1 and a planned Transformer model.

The study uses observations from the first 24 hours of an ICU stay to predict mortality during the 28 days following the hour-24 landmark. Timing scenarios will be explored under explicit modeling assumptions. Results are intended for retrospective research and hypothesis generation.

## Planned workflow

1. Define and validate the septic shock cohort.
2. Extract and align observations available by ICU hour 24.
3. Train baseline models and a Transformer to predict mortality.
4. Evaluate discrimination and calibration.
5. Explore timing scenarios and assess the assumptions that govern their interpretation.

## Repository structure

```text
vasopressor_timing_project/
├── src/
│   ├── check_environment.py
│   ├── check_database.py
│   ├── preprocessing/
│   └── utils/
├── sql/                  # Clinical concept references
├── scripts/              # Local setup utilities
├── tests/
├── notebooks/
├── data/                 # Local datasets
├── models/               # Model checkpoints
├── results/              # Evaluation outputs
└── figures/
```

## Dependencies and data access

The project uses Python, PyTorch, pandas, NumPy, scikit-learn, XGBoost, PyArrow and the Google Cloud BigQuery client. Dependencies are listed in [requirements.txt](requirements.txt).

MIMIC-IV access requires approval through [PhysioNet](https://physionet.org/content/mimiciv/3.1/). Configuration, authentication and research data are maintained locally and excluded from this repository. Running the setup and database checks requires the local configuration files.

## Research limitations

The planned timing analysis depends on assumptions about how observations would change under different treatment histories. Time-varying confounding and selection of patients who survive to the landmark affect interpretation. Clinical use would require further validation.

## Acknowledgments

- MIMIC-IV investigators and PhysioNet for the dataset.
- MIT Laboratory for Computational Physiology and contributors to [mimic-code](sql/README.md) for the clinical concept definitions and SQL references.
