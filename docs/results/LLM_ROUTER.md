# Results

Latency and overhead in ms (median over repeats per question; mean and p95 over questions).
Recall: value row (A), gold admission's note (per-admission B), normalized recall@k (B list, C, D).
fallback_rate: share of questions that ran at least one fallback plan.
missed_source_rate: share of questions whose chosen plan lacks a source the question needs.
sources_queried: share of questions that queried each source.
answer_accuracy: mean answer score (numeric or yes/no match, set F1 for lists); a null or unparseable answer scores 0.
parse_failure_rate: share of answers with no value of the expected type.
truncated_rate: share of questions whose evidence was cut to max_context_tokens.

## All classes

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | all | 171 | 0.904 | 700.409 | 3.474 | 8.209 | 426.434 | 0.000 | 0.023 | graph:0.21 notes:0.75 relational:0.71 | 0.666 | 0.000 | 0.000 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | A | 43 | 1.000 | 11.000 | 2.131 | 2.726 | 385.082 | 0.000 | 0.000 | graph:0.00 notes:0.00 relational:1.00 | 1.000 | 0.000 | 0.000 |
| llm_router | B | 46 | 0.978 | 323.957 | 0.869 | 1.089 | 345.183 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.963 | 0.000 | 0.000 |
| llm_router | C | 42 | 0.852 | 1278.524 | 6.445 | 11.032 | 507.588 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:1.00 | 0.362 | 0.000 | 0.000 |
| llm_router | D | 40 | 0.770 | 1267.425 | 4.794 | 6.260 | 479.117 | 0.000 | 0.100 | graph:0.90 notes:1.00 relational:0.90 | 0.286 | 0.000 | 0.000 |
