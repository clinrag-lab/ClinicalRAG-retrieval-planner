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
| llm_router | all | 171 | 0.910 | 700.871 | 3.102 | 7.316 | 218.910 | 0.000 | 0.012 | graph:0.22 notes:0.75 relational:0.72 | 0.669 | 0.000 | 0.000 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | A | 43 | 1.000 | 11.000 | 1.848 | 1.996 | 196.414 | 0.000 | 0.000 | graph:0.00 notes:0.00 relational:1.00 | 1.000 | 0.000 | 0.000 |
| llm_router | B | 46 | 0.978 | 323.957 | 0.721 | 0.782 | 174.730 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.963 | 0.000 | 0.000 |
| llm_router | C | 42 | 0.852 | 1278.524 | 5.766 | 10.331 | 264.730 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:1.00 | 0.358 | 0.000 | 0.000 |
| llm_router | D | 40 | 0.795 | 1269.400 | 4.389 | 5.545 | 245.789 | 0.000 | 0.050 | graph:0.95 notes:1.00 relational:0.95 | 0.301 | 0.000 | 0.000 |
