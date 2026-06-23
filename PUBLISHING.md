# Publishing Instructions

Follow these steps after replacing the OneDrive placeholder in `EXTERNAL_ARTIFACTS.md`.

## 1. Confirm External Files Are Excluded

The following files should stay out of GitHub and remain hosted in OneDrive:

- `calibrated_RF_model.pkl`
- `reg3.pickle`
- `mapie.pickle`
- `shap.pickle`

They are listed in `.gitignore`.

## 2. Initialize Git

```bash
git init -b main
git status --short
```

## 3. Stage Files

```bash
git add .
git status --short
```

Before committing, confirm that the large artifacts are not staged:

```bash
git status --short | grep -E 'calibrated_RF_model|reg3|mapie|shap' || echo "Large artifacts are not staged."
```

## 4. Commit

```bash
git commit -m "Prepare salary prediction app for publication"
```

## 5. Create and Push GitHub Repository

If you use the GitHub CLI:

```bash
gh repo create salary-prediction-app --public --source=. --remote=origin --push
```

If you create the repository manually on GitHub, copy the repository URL and run:

```bash
git remote add origin https://github.com/YOUR-USERNAME/salary-prediction-app.git
git push -u origin main
```

## 6. Final Checks

- Open the GitHub repository in a browser.
- Confirm `README.md` displays correctly.
- Confirm the OneDrive link in `EXTERNAL_ARTIFACTS.md` works from a private/incognito browser window.
- Confirm the four large artifacts do not appear in the GitHub repository.
