"""Vector-only RAG baseline using semantic note retrieval."""

from __future__ import annotations

import time

from clinrag.planner.plan import Plan, NoteSearch
from clinrag.planner.planner import PlanDecision, ScoredPlan
from clinrag.planner.probes import Probes
from clinrag.question import NOTES


class VectorOnlyRouter:
    name = "vector_only"

    def decide(self, question):
        start = time.perf_counter()

        # Search clinical notes using the original question
        plan = Plan(
            "vector_only",
            (NoteSearch(question.text, "unfiltered"),),
        )

        chosen = ScoredPlan(plan, None)

        return PlanDecision(
            qid=question.qid,
            chosen=chosen,
            candidates=(chosen,),
            probes=Probes(),
            order=None,
            predicted_sources=frozenset({NOTES}),
            planning_overhead_ms=(
                time.perf_counter() - start
            ) * 1000,
        )