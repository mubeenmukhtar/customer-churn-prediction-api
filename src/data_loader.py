"""Download and load the real IBM Telco Customer Churn dataset (7,043 customers).

Source: IBM Sample Data Sets (Telco Customer Churn).
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"

# Official public mirror of the IBM Telco Customer Churn dataset
DATASET_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def download_dataset(output_path: Path = RAW_DATA_PATH, force: bool = False) -> Path:
    """Download the real IBM Telco Customer Churn CSV if not already saved locally."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        return output_path

    last_error: Exception | None = None
    for url in DATASET_URLS:
        try:
            print(f"Downloading dataset from: {url}")
            urlretrieve(url, output_path)
            return output_path
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to download Telco Churn dataset: {last_error}")


def load_clean_dataset(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the Telco CSV and apply basic data cleaning.

    Real-world cleaning steps:
    1. Convert `TotalCharges` from string to numeric (11 new customers with
       tenure=0 have blank spaces `" "` in the raw file -> filled with 0.0).
    2. Convert `Churn` target from 'Yes'/'No' to binary 1/0.
    """
    if not csv_path.exists():
        download_dataset(csv_path)

    df = pd.read_csv(csv_path)

    # Fix known real-world quirk: blank spaces in TotalCharges for tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Standardize target column to 1 (Yes) / 0 (No)
    if not pd.api.types.is_numeric_dtype(df["Churn"]):
        df["Churn"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)

    return df


def main() -> None:
    path = download_dataset()
    df = load_clean_dataset(path)
    churn_rate = df["Churn"].mean() * 100

    print(f"\nDataset ready at: {path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Churn rate: {churn_rate:.2f}% ({df['Churn'].sum()} churned / {(df['Churn'] == 0).sum()} retained)")
    print("\nFirst 5 rows:")
    print(df[["customerID", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
