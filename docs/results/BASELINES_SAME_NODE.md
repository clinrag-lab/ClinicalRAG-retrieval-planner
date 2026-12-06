# Baselines rerun on one node

Sol job 3168776: one full A100 80GB, Llama-3.1-8B-Instruct in bf16, v2 workload, test split,
`config/results-demo-v1.yaml`, 3 timing repeats. The job (`scripts/sol/run_baselines_v2.sbatch`)
reruns the LLM router, vector-only and P2 one after another, so their timings share a node and a
GPU and are comparable.

The LLM-router and vector-only results in the report are Dylan's, in `LLM_ROUTER.md`,
`LLM_ROUTER_PARA.md`, `VECTOR.md` and `VECTOR_PARA.md`; this run confirms them within about 10 percent.

Columns are those of `clinrag.eval.e2e_summary`: mean LLM input tokens per question (answer
prompt, routing prompt, and their sum), mean planning, retrieval and answer time in ms, their sum
end to end, and the planning share of end-to-end time (of the means, and the mean per question).

## outputs/runs/baselines-v2/template-test

| router | n | answer_input | routing_input | total_input | planning_ms | retrieval_ms | answer_ms | e2e_ms | planning_share_pct | planning_share_per_question_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | 171 | 1051.936 | 293.404 | 1345.339 | 207.273 | 3.646 | 357.443 | 568.362 | 36.469 | 40.020 |
| vector_only | 171 | 1525.404 | 0 | 1525.404 | 0.006 | 6.764 | 370.549 | 377.318 | 0.001 | 0.002 |
| p2_tfidf | 171 | 1042.111 | 0 | 1042.111 | 4.201 | 3.536 | 359.929 | 367.666 | 1.143 | 1.029 |

## outputs/runs/baselines-v2/paraphrase-test

| router | n | answer_input | routing_input | total_input | planning_ms | retrieval_ms | answer_ms | e2e_ms | planning_share_pct | planning_share_per_question_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | 684 | 1161.803 | 291.642 | 1453.444 | 211.416 | 3.609 | 365.538 | 580.563 | 36.416 | 41.295 |
| vector_only | 684 | 1555.772 | 0 | 1555.772 | 0.008 | 6.736 | 364.544 | 371.288 | 0.002 | 0.003 |
| p2_tfidf | 684 | 1100.360 | 0 | 1100.360 | 4.336 | 3.471 | 348.058 | 355.865 | 1.219 | 1.121 |
