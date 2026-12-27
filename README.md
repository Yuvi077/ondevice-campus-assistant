# On-Device Campus Assistant

Ask questions about a 157-page public document and get answers with the page they came from.
Everything runs on your own laptop: no cloud, no paid API, no API key.

- **Document:** AICTE model curriculum for B.Tech AI & Data Science, 157 pages ([source](https://aicte.gov.in/sites/default/files/CS%20(AIDS).pdf), copy in `data/`)
- **Answering model:** `granite4.1:3b` (3.4 billion parameters, Apache 2.0)
- **Search model:** `nomic-embed-text` (137 million parameters, Apache 2.0)
- **Runner:** Ollama

## Run it

You need Python 3.12 or newer (tested on 3.14, Windows 11), about 3 GB of free disk space, and internet for the setup only.
The model download is about 2.4 GB, so the setup time depends mostly on your connection.

1. Install Ollama from https://ollama.com/download and open it.
2. Download the two models:
   ```
   ollama pull granite4.1:3b
   ollama pull nomic-embed-text
   ```
3. Get the code and start the app:
   ```
   git clone https://github.com/Yuvi077/ondevice-campus-assistant.git
   cd ondevice-campus-assistant
   python -m venv .venv
   .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   python -m streamlit run app.py
   ```

The first start reads the whole document and saves an index, so it is slower than later starts.
After setup you can turn the internet off and it still answers.

Try: *How many credits is Chemistry-I worth?* and *What is the yearly tuition fee for this degree?* (not in the document, so it should say so).

## How it works

1. `assistant.py` reads the PDF and cuts it into overlapping passages of about 180 words. Each passage keeps its page number and course name.
2. The search model turns each passage into numbers that represent its meaning.
3. For a question, the app picks 4 passages by combining two searches: closest meaning, and exact word match (BM25).
4. The answering model gets only those 4 passages. It must cite them, or say "I could not find this in the document."

## Results: 25 questions

10 easy, 10 hard, 5 not in the document. The one change between the runs is the search method:
**before** = search by meaning only, **after** = meaning + exact words.

| Measure | Before | After |
|---|---|---|
| Accuracy (all) | 16/25 (64%) | 18/25 (72%) |
| Easy | 6/10 | 8/10 |
| Hard | 5/10 | 5/10 |
| Not in the document (should refuse) | 5/5 | 5/5 |
| Made something up | 6/25 (24%) | 6/25 (24%) |
| Average response time | 1.2 s | 1.3 s |
| Peak RAM (Ollama and its model processes) | 3.8 GB | 3.9 GB |
| Peak graphics memory (whole laptop) | 2.7 GB | 2.7 GB |

Laptop: Ryzen 5 5600H, 16 GB RAM, RTX 3050 Laptop 4 GB.

The change fixed questions 2, 8 and 17 but broke question 13, so the gain is small: 2 questions out of 25.
It did not reduce made-up answers. "Made something up" means the answer states something the document does not support.
All questions, answers, scores and comments are in `results_vector.csv` (before) and `results_hybrid.csv` (after).

## Three worst failures (after the change)

1. **Q3, meaning of the code EEC.** It invented "Electrical and Electronics Engineering". The real meaning is on page 16, which the search never found. *Next fix:* add the document's abbreviation list to every question that contains a code.
2. **Q18, comparing two semesters.** It invented 16 credits for Semester III (the document says 27.5). Only one of the two semester tables was found. *Next fix:* split comparison questions into two searches.
3. **Q9, grade for 75 marks.** It had the right table but answered B instead of BB/B+. *Next fix:* store tables as rows with column names instead of plain text.

The document also contradicts itself: Program Core credits are 55 on page 17 but 54 on pages 15 and 18, and Project II is 7 credits on pages 19 and 27 but 7.5 on page 125. The assistant does not warn about this yet.

## Run the checks

```
python -m pytest -q
python evaluate.py report vector hybrid
```

To repeat a run, move the old results file away first, then use `python evaluate.py run vector` or `run hybrid`. Scores are filled in by hand.

## AI tools used

Claude Code (Anthropic) helped me write the code. It also drafted the 25 test questions and the scores.
