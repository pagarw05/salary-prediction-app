from pathlib import Path
import hashlib
import sys


REQUIRED_FILES = {
    "df_v5.csv": "0e18ab50b62f14364857e88d2e73396d01b3f3bd8f4d42e6812df7f45f50de2b",
    "calibrated_RF_model.pkl": "2d0c3cb76d04bffdafc961904cf82281b5e02c827d0559c7a7ad7d7d4de7e377",
    "reg3.pickle": "51901522cbd980e0b6dcb5443380794a5c02f5b0d56102ef594222f71d75d7c9",
    "mapie.pickle": "4d6300ec6ae92e86b5e4d66a9000e4860eda608053e73f470aabbefcb47d005e",
    "shap.pickle": "670c61f46d6cee98c5aed9b878a7dbac41e92a8bd9ee3eae2b124106cbc5c309",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parent
    failures = []

    for filename, expected_hash in REQUIRED_FILES.items():
        path = root / filename
        if not path.exists():
            failures.append(f"Missing: {filename}")
            continue

        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            failures.append(f"Checksum mismatch: {filename}")
        else:
            print(f"OK: {filename}")

    if failures:
        print("\nSetup verification failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("\nAll required data and model artifacts are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
