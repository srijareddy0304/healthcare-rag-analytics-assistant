from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

def load_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    patients = pd.read_csv(data_dir / "patients.csv")
    claims = pd.read_csv(data_dir / "claims.csv")
    required_p = {"patient_id", "condition", "medication", "adherence_rate", "missed_refills", "adherence_status"}
    required_c = {"claim_id", "patient_id", "condition", "claim_type", "amount_usd", "claim_status"}
    if required_p - set(patients.columns) or required_c - set(claims.columns):
        raise ValueError("Required columns are missing")
    if patients.patient_id.duplicated().any():
        raise ValueError("patient_id must be unique")
    if not patients.adherence_rate.between(0, 1).all():
        raise ValueError("adherence_rate must be between 0 and 1")
    if (claims.amount_usd < 0).any():
        raise ValueError("Claim amounts cannot be negative")
    return patients, claims
