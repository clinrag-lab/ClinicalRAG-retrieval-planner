"""e2e_summary: token and end-to-end aggregates per router, from synthetic per-question rows."""

import json

import pytest

from clinrag.eval import e2e_summary


def row(router, qid, prompt, planning, retrieval, answer, **extra):
    return {"router": router, "qid": qid, "prompt_tokens": prompt, "planning_overhead_ms": planning,
            "latency_ms": retrieval, "answer_latency_ms": answer, **extra}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_router_without_an_llm_call_has_no_routing_tokens():
    rows = [row("p2_tfidf", "q1", 100, 2.0, 3.0, 95.0), row("p2_tfidf", "q2", 300, 6.0, 5.0, 289.0)]
    (got,) = e2e_summary.aggregate(rows)
    assert got["n"] == 2
    assert got["answer_input"] == 200 and got["routing_input"] == 0 and got["total_input"] == 200
    assert got["planning_ms"] == 4.0 and got["retrieval_ms"] == 4.0 and got["answer_ms"] == 192.0
    assert got["e2e_ms"] == 200.0  # (100 + 300) / 2
    assert got["planning_share_pct"] == pytest.approx(2.0)  # 4 / 200
    assert got["planning_share_per_question_pct"] == pytest.approx(2.0)  # mean of 2 / 100 and 6 / 300


def test_recorded_routing_tokens_and_end_to_end_time_are_used():
    rows = [
        row("llm_router", "q1", 100, 400.0, 3.0, 97.0, routing_prompt_tokens=250,
            total_llm_input_tokens=350, end_to_end_latency_ms=500.0),
        row("llm_router", "q2", 200, 600.0, 5.0, 395.0, routing_prompt_tokens=270,
            total_llm_input_tokens=470, end_to_end_latency_ms=1000.0),
    ]
    (got,) = e2e_summary.aggregate(rows)
    assert got["routing_input"] == 260 and got["answer_input"] == 150 and got["total_input"] == 410
    assert got["e2e_ms"] == 750.0
    assert got["planning_share_pct"] == pytest.approx(100 * 500 / 750)
    assert got["planning_share_per_question_pct"] == pytest.approx(100 * (0.8 + 0.6) / 2)


def test_routers_are_selected_and_ordered_and_bad_rows_rejected():
    rows = [row("a", "q1", 1, 1.0, 1.0, 1.0), row("b", "q1", 2, 1.0, 1.0, 1.0)]
    assert [r["router"] for r in e2e_summary.aggregate(rows, ["b", "a"])] == ["b", "a"]
    with pytest.raises(ValueError, match="no rows"):
        e2e_summary.aggregate(rows, ["missing"])
    with pytest.raises(ValueError, match="2 rows for 1 questions"):
        e2e_summary.aggregate([*rows, row("a", "q1", 1, 1.0, 1.0, 1.0)])
    with pytest.raises(ValueError, match="without an answer step"):
        e2e_summary.aggregate([row("a", "q1", 1, 1.0, 1.0, None)])


def test_cli_reads_both_layouts_and_prints_aggregates_only(tmp_path, capsys):
    parts = tmp_path / "template-test"
    write_rows(parts / "parts" / "p1" / "results.jsonl",
               [row("p1", "q1", 100, 1.0, 2.0, 97.0, answer_raw="SECRET ROW TEXT")])
    write_rows(parts / "parts" / "p2_tfidf" / "results.jsonl", [row("p2_tfidf", "q1", 120, 4.0, 2.0, 94.0)])
    merged = tmp_path / "merged"
    write_rows(merged / "results.jsonl", [row("oracle", "q1", 90, 2.0, 2.0, 96.0)])
    out = tmp_path / "e2e.md"

    assert e2e_summary.main([str(parts), str(merged), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert text == out.read_text(encoding="utf-8")
    assert "| p1 | 1 | 100" in text and "| p2_tfidf | 1 | 120" in text and "| oracle | 1 | 90" in text
    assert "planning_share_pct" in text and "SECRET" not in text and "q1" not in text
    with pytest.raises(FileNotFoundError):
        e2e_summary.read_rows(tmp_path / "nothing")
