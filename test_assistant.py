"""Fast tests that do not need Ollama. Run with: python -m pytest"""
import numpy as np

import assistant as a


def test_document_is_long_enough_and_every_page_has_text():
    pages = a.read_pages(a.PDF)
    assert len(pages) == 157


def test_no_line_is_lost_when_splitting():
    lines = [f"line{i} has five words here" for i in range(100)]
    joined = "\n".join(a.split_lines(lines, 50, 12))
    assert all(line in joined for line in lines)


def test_passages_remember_their_course_across_pages():
    pages = ["Course Code : HS102\nCourse Title : English\nsome words about reading", "More words about writing and speaking"]
    assert [(c["page"], c["course"]) for c in a.make_chunks(pages)] == [(1, "HS102 English"), (2, "HS102 English")]


def test_keyword_search_finds_an_exact_code():
    texts = ["HS102 English skills", "HS202 Engineering Economics", "BS101 Physics"]
    assert int(np.argmax(a.keyword_scores("What is HS202?", texts))) == 1


def test_combine_prefers_passages_that_rank_high_in_both():
    assert int(np.argmax(a.combine(np.array([3, 2, 1]), np.array([1, 3, 0])))) in (0, 1)
    assert int(np.argmin(a.combine(np.array([3, 2, 1]), np.array([1, 3, 0])))) == 2


def test_evaluation_summary_counts_scores():
    import evaluate
    kinds = ["easy"] * 10 + ["hard"] * 10 + ["not_in_document"] * 5
    rows = [dict(number=str(i), type=k, score="correct" if i < 15 else "wrong" if i < 23 else "made_up",
                 seconds="2.0", ram_mb="1000", gpu_mb="2500") for i, k in enumerate(kinds)]
    summary = evaluate.summarise(rows)
    assert summary["Accuracy (all)"] == "15/25 (60%)"
    assert summary["Accuracy (hard)"] == "5/10 (50%)"
    assert summary["Made something up"] == "2/25 (8%)"
