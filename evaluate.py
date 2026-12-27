"""Step 1: python evaluate.py run vector      (then: python evaluate.py run hybrid)
        asks all 25 questions and saves the answers to results_<name>.csv
Step 2: a person reads each answer and fills the `score` column: correct, wrong or made_up
Step 3: python evaluate.py report vector hybrid
        prints the before and after table
"""
import csv
import subprocess
import sys

import psutil

from assistant import ROOT, Assistant

QUESTIONS = ROOT / "questions.csv"
TYPES = {"easy": 10, "hard": 10, "not_in_document": 5}
SCORES = ("correct", "wrong", "made_up")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_questions(path=QUESTIONS):
    rows = read_csv(path)
    for kind, wanted in TYPES.items():
        found = sum(r["type"].strip() == kind and bool(r["question"].strip()) for r in rows)
        if found != wanted:
            raise SystemExit(f"questions.csv needs {wanted} '{kind}' questions, found {found}")
    return rows


def memory_mb():
    """RAM of this program plus Ollama, and the graphics memory in use on the whole laptop."""
    ram = psutil.Process().memory_info().rss
    for process in psutil.process_iter(["name", "memory_info"]):
        name = (process.info["name"] or "").lower()
        if ("ollama" in name or "llama-server" in name) and process.info["memory_info"]:
            ram += process.info["memory_info"].rss
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10).stdout
        gpu = int(output.split()[0])
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        gpu = 0
    return ram / 1e6, gpu


def run(name):
    questions = read_questions()
    output = ROOT / f"results_{name}.csv"
    if output.exists():
        raise SystemExit(f"{output.name} already exists and may hold your scores. Rename or delete it first.")
    assistant = Assistant(retrieval=name)
    assistant.ask("What is this document?")  # loads the model, so question 1 is not unfairly slow
    rows = []
    for q in questions:
        result = assistant.ask(q["question"])
        ram, gpu = memory_mb()
        rows.append({**q, "answer": result["answer"], "score": "", "comment": "",
                     "cited_pages": " ".join(str(s["page"]) for s in result["sources"] if s["cited"]),
                     "retrieved_pages": " ".join(str(s["page"]) for s in result["sources"]),
                     "seconds": round(result["seconds"], 2), "ram_mb": round(ram), "gpu_mb": gpu})
        print(f"{q['number']:>2}. {result['seconds']:5.1f}s  {result['answer'][:90]!r}", flush=True)
    with open(output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {output.name}. Now fill in its score column by hand.")


def summarise(rows):
    bad = [r["number"] for r in rows if r["score"].strip() not in SCORES]
    if bad:
        raise SystemExit(f"Score these questions first ({', '.join(SCORES)}): {', '.join(bad)}")

    def share(score, group):
        hits = sum(r["score"].strip() == score for r in group)
        return f"{hits}/{len(group)} ({100 * hits / len(group):.0f}%)"

    summary = {"Accuracy (all)": share("correct", rows)}
    for kind in TYPES:
        summary[f"Accuracy ({kind})"] = share("correct", [r for r in rows if r["type"].strip() == kind])
    summary["Made something up"] = share("made_up", rows)
    summary["Average response time"] = f"{sum(float(r['seconds']) for r in rows) / len(rows):.1f} s"
    summary["Peak RAM"] = f"{max(int(r['ram_mb']) for r in rows) / 1000:.1f} GB"
    summary["Peak graphics memory"] = f"{max(int(r['gpu_mb']) for r in rows) / 1000:.1f} GB"
    return summary


def report(names):
    summaries = [summarise(read_csv(ROOT / f"results_{n}.csv")) for n in names]
    print("| Measure | " + " | ".join(names) + " |\n|---" + "|---" * len(names) + "|")
    for measure in summaries[0]:
        print(f"| {measure} | " + " | ".join(s[measure] for s in summaries) + " |")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run" and sys.argv[2] in ("vector", "hybrid"):
        run(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "report":
        report(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
