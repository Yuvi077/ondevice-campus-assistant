"""On-device question answering over one PDF. Nothing here calls the internet.

Steps: read PDF -> split into passages -> find the best passages -> local model answers from them.
"""
import hashlib
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader

ROOT = Path(__file__).parent
PDF = ROOT / "data" / "aicte_aids_curriculum_2021.pdf"
CHAT_MODEL = "granite4.1:3b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_WORDS = 180
OVERLAP_WORDS = 40
TOP_K = 4
RETRIEVAL = "hybrid"  # "vector" = by meaning, "hybrid" = by meaning + exact words

NOT_FOUND = "I could not find this in the document."
SYSTEM_PROMPT = f"""You answer questions about a university curriculum using only the numbered passages.
- Give a short, direct answer and cite the passages you used, like [1].
- Copy numbers, course codes and names exactly as they are written.
- If the passages do not contain the answer, reply only: {NOT_FOUND}
- Never use outside knowledge and never guess."""


# ---------- 1. Read and split ----------

def read_pages(path):
    """Text of each page, without the title that is repeated at the top."""
    header = re.compile(r"^AICTE Model Curriculum for UG Degree Course in Computer Science.*$", re.MULTILINE)
    return [header.sub("", page.extract_text() or "") for page in PdfReader(path).pages]


def split_lines(lines, size, overlap):
    """Group whole lines into passages of about `size` words, so table rows are not cut in half."""
    chunks, current = [], []
    for line in lines:
        current.append(line)
        if sum(len(x.split()) for x in current) >= size:
            chunks.append(current)
            kept = []
            for previous in reversed(current):  # repeat the last few lines in the next passage
                if sum(len(x.split()) for x in kept) + len(previous.split()) > overlap:
                    break
                kept.insert(0, previous)
            current = kept
            fresh = False
        else:
            fresh = True
    if current and (fresh or not chunks):
        chunks.append(current)
    return ["\n".join(c) for c in chunks]


def make_chunks(pages, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split pages into passages. A course often runs over several pages, so each passage
    remembers which course it belongs to."""
    chunks, course = [], ""
    for number, text in enumerate(pages, 1):
        for part in re.split(r"(?=Course Code\s*:)", text):
            code = re.search(r"Course Code\s*:\s*(.+)", part)
            title = re.search(r"Course Title\s*:\s*(.+)", part)
            if code:
                course = f"{code[1].strip()} {title[1].strip() if title else ''}".strip()
            lines = [line.strip() for line in part.splitlines() if line.strip()]
            if sum(len(line.split()) for line in lines) < 5:
                continue  # blank pages that only have a page number
            chunks += [{"page": number, "course": course, "text": t} for t in split_lines(lines, size, overlap)]
    return chunks


# ---------- 2. Find the best passages ----------

def embed(texts, prefix):
    """Turn texts into vectors that represent meaning. This model expects a prefix saying
    whether the text is a document or a question."""
    vectors = []
    for i in range(0, len(texts), 32):
        vectors += ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts[i:i + 32]]).embeddings
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_scores(question, texts, k1=1.5, b=0.75):
    """BM25: rewards passages that contain the question's rare words, such as a course code."""
    documents = [Counter(words(t)) for t in texts]
    lengths = [sum(d.values()) for d in documents]
    average = sum(lengths) / len(lengths)
    scores = np.zeros(len(texts))
    for word in set(words(question)):
        containing = sum(word in d for d in documents)
        rarity = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, d in enumerate(documents):
            scores[i] += rarity * d[word] * (k1 + 1) / (d[word] + k1 * (1 - b + b * lengths[i] / average))
    return scores


def combine(*score_lists):
    """Reciprocal rank fusion: a passage that ranks high in either list ends up near the top."""
    total = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        ranks = np.argsort(np.argsort(-scores, kind="stable"), kind="stable")
        total += 1 / (60 + ranks)
    return total


def full_text(chunk):
    return f"{chunk['course']}\n{chunk['text']}"


class Assistant:
    def __init__(self, pdf=PDF, chat_model=CHAT_MODEL, retrieval=RETRIEVAL, chunk_words=CHUNK_WORDS):
        if retrieval not in ("vector", "hybrid"):
            raise ValueError("retrieval must be 'vector' or 'hybrid'")
        self.chat_model, self.retrieval = chat_model, retrieval
        self.chunks = make_chunks(read_pages(pdf), size=chunk_words)
        self.texts = [full_text(c) for c in self.chunks]
        self.matrix = self.load_or_build_index()

    def load_or_build_index(self):
        """The vectors are saved, so only the first start is slow."""
        key = hashlib.sha256("\0".join([EMBED_MODEL, *self.texts]).encode()).hexdigest()[:12]
        file = ROOT / f"index_{key}.npz"
        if file.exists():
            return np.load(file)["matrix"]
        matrix = embed(self.texts, "search_document: ")
        np.savez(file, matrix=matrix)
        return matrix

    def search(self, question, k=TOP_K):
        scores = self.matrix @ embed([question], "search_query: ")[0]
        if self.retrieval == "hybrid":
            scores = combine(scores, keyword_scores(question, self.texts))
        return [self.chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]

    def ask(self, question):
        start = time.perf_counter()
        passages = self.search(question)
        context = "\n\n".join(f"[{i}] (page {c['page']})\n{full_text(c)}" for i, c in enumerate(passages, 1))
        reply = ollama.chat(
            model=self.chat_model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}],
            options={"temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": 400},
        )
        answer = reply.message.content.strip()
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        return {"answer": answer, "seconds": time.perf_counter() - start,
                "sources": [{**c, "number": i, "cited": i in cited} for i, c in enumerate(passages, 1)]}


def page_label(page):
    return f"PDF page {page} (printed page {page - 1})"
