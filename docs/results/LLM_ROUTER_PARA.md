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
| llm_router | all | 684 | 0.866 | 769.026 | 2.933 | 7.615 | 231.070 | 0.000 | 0.073 | graph:0.18 notes:0.73 relational:0.68 | 0.633 | 0.000 | 0.004 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | A | 172 | 1.000 | 11.000 | 1.835 | 2.047 | 197.620 | 0.000 | 0.000 | graph:0.00 notes:0.00 relational:1.00 | 1.000 | 0.000 | 0.000 |
| llm_router | B | 184 | 0.978 | 323.957 | 0.709 | 0.744 | 189.967 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.919 | 0.000 | 0.000 |
| llm_router | C | 168 | 0.852 | 1278.524 | 5.759 | 10.686 | 266.179 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:1.00 | 0.330 | 0.000 | 0.000 |
| llm_router | D | 160 | 0.607 | 1560.763 | 3.705 | 5.721 | 277.432 | 0.000 | 0.312 | graph:0.79 notes:0.90 relational:0.79 | 0.229 | 0.000 | 0.019 |
