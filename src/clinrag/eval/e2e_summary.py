"""LLM input tokens and end-to-end time per router, from per-question rows. Aggregates only.

Usage:
    python -m clinrag.eval.e2e_summary outputs/runs/v2/template-test outputs/runs/v2/paraphrase-test
    python -m clinrag.eval.e2e_summary outputs/runs/baselines-v2/template-test --out e2e.md

Each argument is a run directory holding parts/<router>/results.jsonl (one runner run per router),
or a results.jsonl of its own. One table is printed per directory, one row per router.

Columns, with the definitions the runner uses for the LLM-router rows (runner.run_question):
    answer_input    mean prompt_tokens: tokens of the answer prompt (instructions, question, evidence)
    routing_input   mean routing_prompt_tokens: tokens of the routing prompt, 0 for a router that
                    makes no LLM call
    total_input     mean of routing + answer input tokens per question
    planning_ms     mean planning_overhead_ms (median over the timing repeats of each question)
    retrieval_ms    mean latency_ms (median over the timing repeats of each question)
    answer_ms       mean answer_latency_ms (the answer is generated once per question)
    e2e_ms          mean of planning + retrieval + answer per question
    planning_share_pct  100 * mean planning_ms / mean e2e_ms
    planning_share_per_question_pct  100 * mean over questions of planning / end-to-end

Rows written before the runner recorded routing tokens have no routing_prompt_tokens,
total_llm_input_tokens or end_to_end_latency_ms; those are computed from the other fields, with
routing tokens 0. Rows from a run without an answerer are rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from clinrag.eval.runner import markdown_table

COLUMNS: tuple[str, ...] = (
    "router", "n", "answer_input", "routing_input", "total_input", "planning_ms", "retrieval_ms",
    "answer_ms", "e2e_ms", "planning_share_pct", "planning_share_per_question_pct",
)


def read_rows(run: Path) -> list[dict[str, Any]]:
    """Per-question rows of a run directory: every parts/<router>/results.jsonl, else results.jsonl."""
    run = Path(run)
    parts = sorted(run.glob("parts/*/results.jsonl"))
    files = parts or [run / "results.jsonl"]
    rows: list[dict[str, Any]] = []
    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"no per-question rows in {run} (looked for parts/*/results.jsonl and results.jsonl)")
        with path.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def end_to_end_ms(row: dict[str, Any]) -> float:
    recorded = row.get("end_to_end_latency_ms")
    if recorded is not None:
        return float(recorded)
    return row["planning_overhead_ms"] + row["latency_ms"] + row["answer_latency_ms"]


def aggregate(rows: Sequence[dict[str, Any]], routers: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """One row of COLUMNS per router, in first-seen order or in the order of routers."""
    names = list(routers) if routers is not None else list(dict.fromkeys(r["router"] for r in rows))
    out = []
    for name in names:
        group = [r for r in rows if r["router"] == name]
        if not group:
            raise ValueError(f"no rows for router {name!r}")
        qids = [r["qid"] for r in group]
        if len(qids) != len(set(qids)):
            raise ValueError(f"{name}: {len(qids)} rows for {len(set(qids))} questions")
        if any(r.get("answer_latency_ms") is None or r.get("prompt_tokens") is None for r in group):
            raise ValueError(f"{name}: rows without an answer step; run with --answerer")
        answer_in = [r["prompt_tokens"] for r in group]
        routing_in = [r.get("routing_prompt_tokens") or 0 for r in group]
        planning = [r["planning_overhead_ms"] for r in group]
        e2e = [end_to_end_ms(r) for r in group]
        out.append({
            "router": name,
            "n": len(group),
            "answer_input": mean(answer_in),
            "routing_input": mean(routing_in),
            "total_input": mean(a + b for a, b in zip(answer_in, routing_in)),
            "planning_ms": mean(planning),
            "retrieval_ms": mean(r["latency_ms"] for r in group),
            "answer_ms": mean(r["answer_latency_ms"] for r in group),
            "e2e_ms": mean(e2e),
            "planning_share_pct": 100 * mean(planning) / mean(e2e),
            "planning_share_per_question_pct": 100 * mean(p / e for p, e in zip(planning, e2e)),
        })
    return out


def report(runs: Sequence[Path], routers: Sequence[str] | None = None) -> str:
    """A markdown table per run directory."""
    blocks = []
    for run in runs:
        blocks.append(f"## {Path(run).as_posix()}\n\n{markdown_table(aggregate(read_rows(run), routers), COLUMNS)}")
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--routers", nargs="+", default=None, help="only these routers, in this order")
    parser.add_argument("--out", type=Path, default=None, help="also write the tables to this file")
    args = parser.parse_args(argv)
    text = report(args.runs, args.routers)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
