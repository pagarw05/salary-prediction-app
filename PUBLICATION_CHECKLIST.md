# Publication Checklist

Use this checklist before submitting the GitHub and OneDrive links with the journal paper.

## GitHub Repository

- [ ] Create a new public GitHub repository.
- [ ] Commit and push all source files except the large external artifacts.
- [ ] Confirm that `README.md` renders correctly on GitHub.
- [ ] Confirm that `df_v5.csv`, `requirements.txt`, and `environment.yml` are included.
- [ ] Confirm that `calibrated_RF_model.pkl`, `reg3.pickle`, `mapie.pickle`, and `shap.pickle` are not committed.

## OneDrive Repository

- [ ] Upload `calibrated_RF_model.pkl`.
- [ ] Upload `reg3.pickle`.
- [ ] Upload `mapie.pickle`.
- [ ] Upload `shap.pickle`.
- [ ] Set the OneDrive folder permissions to public read-only access.
- [ ] Paste the public OneDrive folder link into `EXTERNAL_ARTIFACTS.md`.
- [ ] Test the link from a private/incognito browser window.

## Local Reproduction Test

- [ ] Clone the GitHub repository into a fresh folder.
- [ ] Install dependencies using `conda env create -f environment.yml` or `pip install -r requirements.txt`.
- [ ] Download the four external artifacts from OneDrive.
- [ ] Place the artifacts in the repository root.
- [ ] Run `streamlit run salary_prediction_app.py`.
- [ ] Confirm the app opens and returns a prediction.

## Suggested Journal Text

To ensure reproducibility and accessibility, we have made the complete source code, documentation, installation instructions, and sample data publicly available through a GitHub repository. Due to their size, the full trained models and supplementary model artifacts are hosted separately through a publicly accessible OneDrive repository. Together, these resources enable readers to reproduce, deploy, and run the application locally by following the provided instructions.
