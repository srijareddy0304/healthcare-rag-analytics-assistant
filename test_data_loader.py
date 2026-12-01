from src.data_loader import load_data

def test_data_loads():
    patients, claims = load_data()
    assert len(patients) == 10
    assert len(claims) == 14
    assert patients.patient_id.is_unique
