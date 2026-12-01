import json
from pathlib import Path
from .local_rag import LocalRAG

ROOT = Path(__file__).resolve().parents[1]

def run_evaluation():
    cases = json.loads((ROOT / "evaluation/questions.json").read_text())
    rag = LocalRAG()
    passed = 0
    for case in cases:
        found = {x["metadata"]["patient_id"] for x in rag.retrieve(case["question"], k=4)}
        hit = bool(found.intersection(case["expected_patient_ids"]))
        passed += int(hit)
        print(f'{"PASS" if hit else "MISS"} | {case["question"]}')
    rate = passed / len(cases) if cases else 0
    print(f"Retrieval hit rate@4: {rate:.1%} ({passed}/{len(cases)})")
    return rate

if __name__ == "__main__":
    run_evaluation()
