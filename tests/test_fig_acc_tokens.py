"""fig_acc_tokens: points come from the first run directory holding a router; the PDF is 3.3 in wide."""

import re

from clinrag.eval import fig_acc_tokens

HEADER = "router,qclass,n,mean_recall,mean_tokens,answer_accuracy\n"


def write_part(run, split, router, tokens, accuracy, n=10):
    part = run / split / "parts" / router
    part.mkdir(parents=True)
    (part / "results.csv").write_text(
        HEADER + f"{router},A,{n},1.0,1.0,1.0\n" + f"{router},all,{n},0.9,{tokens},{accuracy}\n", encoding="utf-8")


def test_collect_prefers_earlier_runs_and_skips_missing_routers(tmp_path):
    v2, rerun = tmp_path / "v2", tmp_path / "baselines-v2"
    write_part(v2, "template-test", "p2_tfidf", 693.1, 0.672)
    write_part(v2, "paraphrase-test", "p2_tfidf", 741.1, 0.614)
    write_part(rerun, "template-test", "p2_tfidf", 1.0, 0.1)  # the v2 point wins
    write_part(rerun, "template-test", "llm_router", 700.4, 0.666)
    panels = fig_acc_tokens.collect([v2, rerun], ["p2_tfidf", "llm_router", "vector_only"])
    template = {p["router"]: p for p in panels["template-test"]}
    assert set(template) == {"p2_tfidf", "llm_router"}
    assert template["p2_tfidf"]["mean_tokens"] == 693.1 and template["p2_tfidf"]["run"].endswith("/v2")
    assert template["llm_router"]["answer_accuracy"] == 0.666
    assert [p["router"] for p in panels["paraphrase-test"]] == ["p2_tfidf"]


def test_coincident_points_are_grouped():
    points = [{"router": "a", "mean_tokens": 693.0, "answer_accuracy": 0.672},
              {"router": "b", "mean_tokens": 701.0, "answer_accuracy": 0.672},
              {"router": "c", "mean_tokens": 3200.0, "answer_accuracy": 0.316}]
    (group,) = fig_acc_tokens.coincident(points, x_tol=70, y_tol=0.015)
    assert [p["router"] for p in group] == ["a", "b"]


def test_main_writes_a_single_column_pdf(tmp_path, capsys):
    run = tmp_path / "v2"
    for split in ("template-test", "paraphrase-test"):
        write_part(run, split, "p2_tfidf", 700.0, 0.65)
        write_part(run, split, "query_all", 3200.0, 0.32)
    out = tmp_path / "fig.pdf"
    assert fig_acc_tokens.main(["--runs", str(run), "--out", str(out)]) == 0
    assert "no results for" in capsys.readouterr().out
    box = re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ([\d.]+) \]", out.read_bytes())
    assert box is not None and abs(float(box.group(1)) / 72 - 3.3) < 0.01
