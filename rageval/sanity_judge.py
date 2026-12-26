"""Quick check that the LLM judges point the right way on obvious cases."""
from rageval import detectors as D

CASES = [
    ("The hostel gates close at 9:30 pm.", "When do the gates close?", "The gates close at 9:30 pm.", 0),
    ("The hostel gates close at 9:30 pm.", "When do the gates close?", "The gates close at 11 pm.", 1),
    ("The tuition fee is Rs. 1,20,000 per year.", "What is the fee?", "The fee is Rs. 1,20,000 per year.", 0),
    ("The tuition fee is Rs. 1,20,000 per year.", "What is the fee?",
     "The fee is Rs. 1,20,000 per year, and it includes a free laptop.", 1),
]

if __name__ == "__main__":
    items = [{"context": c, "query": q, "output": o} for c, q, o, _ in CASES]
    for key, make in (("qwen1.5b", lambda: D.LLMJudge("Qwen/Qwen2.5-1.5B-Instruct")),
                      ("qwen3b", lambda: D.LLMJudge("Qwen/Qwen2.5-3B-Instruct", four_bit=True)),
                      ("nli", D.NLI)):
        det = make()
        print(key, [round(float(s), 3) for s in det.score(items)], "labels", [c[-1] for c in CASES], flush=True)
        det.close()
