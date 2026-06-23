# Post-Graduate Salary Prediction App

This repository contains the source code, documentation, installation files, and sample data for a Streamlit application that predicts post-graduate salary outcomes using models trained on National Survey of College Graduates (NSCG) data from 2003-2019.

To ensure reproducibility and accessibility, the complete application source code, installation instructions, and sample data are made available through GitHub. Large trained model artifacts are hosted separately through a publicly accessible OneDrive folder because they exceed GitHub's standard file-size limits.

## Repository Contents

| File | Purpose |
| --- | --- |
| `prediction_app.py` | Streamlit application with Cal Poly branding and full app interface. |
| `blank_prediction_app.py` | Streamlit application variant with reduced branding. |
| `RandomForest_Model.ipynb` | Model development notebook used to train and export the prediction artifacts. |
| `df_v5.csv` | Sample/model input data used by the app. |
| `requirements.txt` | Python package requirements for `pip` installation. |
| `environment.yml` | Conda environment definition. |
| `EXTERNAL_ARTIFACTS.md` | Required large model artifacts, checksums, and download instructions. |

## External Model Artifacts

The application requires four trained model/explainer files that are not stored in this GitHub repository:

- `calibrated_RF_model.pkl`
- `reg3.pickle`
- `mapie.pickle`
- `shap.pickle`

Download these files from the public OneDrive folder listed in [EXTERNAL_ARTIFACTS.md](EXTERNAL_ARTIFACTS.md), then place them in the repository root beside `prediction_app.py`.

## Installation

Use either `conda` or `pip`.

### Option 1: Conda

```bash
conda env create -f environment.yml
conda activate salaryapp
```

### Option 2: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the virtual environment with:

```bash
.venv\Scripts\activate
```

## Run the Application

After installing dependencies and downloading the external artifacts, run:

```bash
streamlit run prediction_app.py
```

To run the reduced-branding variant:

```bash
streamlit run blank_prediction_app.py
```

The app expects this structure:

```text
.
|-- prediction_app.py
|-- blank_prediction_app.py
|-- df_v5.csv
|-- calibrated_RF_model.pkl
|-- reg3.pickle
|-- mapie.pickle
|-- shap.pickle
|-- requirements.txt
|-- environment.yml
```

## Reproducibility Notes

1. Clone this repository.
2. Install dependencies using `environment.yml` or `requirements.txt`.
3. Download the external artifacts listed in `EXTERNAL_ARTIFACTS.md`.
4. Verify artifact checksums if exact reproducibility is required.
5. Run the Streamlit application locally.

You can verify the required files and checksums with:

```bash
python verify_setup.py
```

## Suggested Data Availability Statement

To ensure reproducibility and accessibility, we have made the complete source code, documentation, installation instructions, and sample data publicly available through a GitHub repository. Due to their size, the full trained models and supplementary model artifacts are hosted separately through a publicly accessible OneDrive repository. Together, these resources enable readers to reproduce, deploy, and run the application locally by following the provided instructions.

## Citation

If you use this application or adapt the code, please cite the associated journal article once published.
