from src.local_rag import LocalRAG

def test_patient_retrieval():
    results = LocalRAG().retrieve("claims for patient P1003 asthma", k=5)
    assert any(x["metadata"]["patient_id"] == "P1003" for x in results)

def test_empty_query():
    assert LocalRAG().retrieve("   ") == []

def test_answer_safety_note():
    assert "not a clinical recommendation" in LocalRAG().answer("low adherence")["answer"]
