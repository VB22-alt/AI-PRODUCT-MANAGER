"""
ShopSphere RAG evaluation runner.

Run from this folder after installing the project's dependencies and setting
GOOGLE_API_KEY in a local .env file. Do NOT share your .env/API key.

1) Install the dependencies used by rag.py:
   pip install python-dotenv langchain-chroma langchain-core
   pip install langchain-google-genai langchain-text-splitters

2) Ensure docs/ contains the supplied Markdown files.
3) Run:
   python evaluate_rag.py

The script calls the real answer_question() function. It records answers and
retrieved sources, but deliberately leaves correctness for human review.
This avoids claiming a fabricated accuracy score.
"""
import csv
from pathlib import Path
from src.rag import index_documents, answer_question

ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / "test_questions.csv"
OUTPUT_FILE = ROOT / "evaluation_results.csv"

def main():
    index_summary = index_documents()
    print("Indexed:", index_summary)

    rows = []
    with TEST_FILE.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows, start=1):
        print(f"[{i}/{len(rows)}] {row['question']}")
        try:
            result = answer_question(row["question"])
            row["generated_answer"] = str(result.get("answer", "")).replace("\n", " ")
            row["retrieved_sources"] = "; ".join(result.get("sources", []))
        except Exception as exc:
            row["generated_answer"] = f"ERROR: {type(exc).__name__}: {exc}"
            row["retrieved_sources"] = ""
        # Fill this column with 1 (correct) or 0 (incorrect) after checking
        # generated answer against expected_answer and the source documents.
        row["correct_0_or_1"] = ""
        row["notes"] = ""

    fieldnames = list(rows[0].keys()) if rows else []
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} outputs to {OUTPUT_FILE}")
    print("Review each answer, enter 1 or 0 in correct_0_or_1, then calculate:")
    print("Accuracy (%) = sum(correct_0_or_1) / number_of_reviewed_questions * 100")

if __name__ == "__main__":
    main()
