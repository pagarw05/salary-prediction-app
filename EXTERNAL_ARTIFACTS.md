# External Artifacts

The trained model and explainer files listed here are required to run the Streamlit application, but they are intentionally excluded from GitHub because they exceed repository file-size limits.

## Public Download Location

Public OneDrive folder:

```text
https://cpslo-my.sharepoint.com/:f:/g/personal/pagarw05_calpoly_edu/IgB1Hi0CAADLQ4rM3NR1h9kFARcCAKiGzhhZaVzTCTkqALI?e=h1x7Ha
```

The OneDrive folder should contain the following files in its top level.

| File | Size | SHA-256 |
| --- | ---: | --- |
| `calibrated_RF_model.pkl` | 477,285,115 bytes | `2d0c3cb76d04bffdafc961904cf82281b5e02c827d0559c7a7ad7d7d4de7e377` |
| `reg3.pickle` | 486,292,876 bytes | `51901522cbd980e0b6dcb5443380794a5c02f5b0d56102ef594222f71d75d7c9` |
| `mapie.pickle` | 2,919,895,093 bytes | `4d6300ec6ae92e86b5e4d66a9000e4860eda608053e73f470aabbefcb47d005e` |
| `shap.pickle` | 515,938,171 bytes | `670c61f46d6cee98c5aed9b878a7dbac41e92a8bd9ee3eae2b124106cbc5c309` |

## Placement

After downloading, place all four files in the repository root:

```text
.
|-- salary_prediction_app.py
|-- df_v5.csv
|-- calibrated_RF_model.pkl
|-- reg3.pickle
|-- mapie.pickle
|-- shap.pickle
```

## Checksum Verification

On macOS or Linux:

```bash
shasum -a 256 calibrated_RF_model.pkl reg3.pickle mapie.pickle shap.pickle
```

On Windows PowerShell:

```powershell
Get-FileHash calibrated_RF_model.pkl -Algorithm SHA256
Get-FileHash reg3.pickle -Algorithm SHA256
Get-FileHash mapie.pickle -Algorithm SHA256
Get-FileHash shap.pickle -Algorithm SHA256
```

The computed values should match the SHA-256 values in the table above.
