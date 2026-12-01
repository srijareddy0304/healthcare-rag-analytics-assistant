from dataclasses import dataclass
from .data_loader import load_data

@dataclass
class Record:
    text: str
    metadata: dict

def build_documents(patients=None, claims=None):
    if patients is None or claims is None:
        patients, claims = load_data()
    docs = []
    for row in patients.to_dict(orient="records"):
        subset = claims[claims.patient_id == row["patient_id"]]
        claim_summary = "; ".join(
            f"{c.claim_type} {c.service_date}: ${c.amount_usd:.2f} ({c.claim_status})"
            for c in subset.itertuples()
        ) or "No claims"
        text = (
            f"Patient {row['patient_id']}; condition {row['condition']}; "
            f"medication {row['medication']}; adherence {row['adherence_rate']:.0%}; "
            f"missed refills {row['missed_refills']}; status {row['adherence_status']}. "
            f"Claims: {claim_summary}."
        )
        docs.append(Record(text, {"patient_id": row["patient_id"], "condition": row["condition"], "record_type": "patient_summary"}))
    for row in claims.to_dict(orient="records"):
        text = (
            f"Claim {row['claim_id']} for patient {row['patient_id']}; "
            f"condition {row['condition']}; type {row['claim_type']}; "
            f"amount ${row['amount_usd']:.2f}; status {row['claim_status']}."
        )
        docs.append(Record(text, {"patient_id": row["patient_id"], "condition": row["condition"], "record_type": "claim"}))
    return docs
