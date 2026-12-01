from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .documents import build_documents

class LocalRAG:
    def __init__(self, documents=None):
        self.documents = documents if documents is not None else build_documents()
        self.texts = [doc.text for doc in self.documents]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def retrieve(self, question, k=4):
        if not question.strip():
            return []
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix).ravel()
        ranked = scores.argsort()[::-1]
        return [
            {"text": self.texts[i], "metadata": self.documents[i].metadata, "score": float(scores[i])}
            for i in ranked[:k] if scores[i] > 0
        ]

    def answer(self, question, k=4):
        sources = self.retrieve(question, k)
        if not sources:
            return {"answer": "No relevant evidence was found in the synthetic records.", "sources": []}
        evidence = "\n".join("- " + item["text"] for item in sources)
        answer = (
            "Relevant evidence from the synthetic dataset:\n" + evidence +
            "\n\nThis is a record-based summary, not a clinical recommendation. Verify source records."
        )
        return {"answer": answer, "sources": sources}
