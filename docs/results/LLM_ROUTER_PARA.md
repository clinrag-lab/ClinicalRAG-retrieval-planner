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
| llm_router | all | 684 | 0.861 | 770.959 | 3.617 | 8.973 | 442.596 | 0.000 | 0.079 | graph:0.18 notes:0.72 relational:0.68 | 0.632 | 0.000 | 0.004 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_router | A | 172 | 1.000 | 11.000 | 2.242 | 2.737 | 384.955 | 0.000 | 0.000 | graph:0.00 notes:0.00 relational:1.00 | 1.000 | 0.000 | 0.000 |
| llm_router | B | 184 | 0.978 | 323.957 | 0.925 | 1.068 | 370.359 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.919 | 0.000 | 0.000 |
| llm_router | C | 168 | 0.852 | 1278.524 | 7.068 | 12.200 | 505.922 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:1.00 | 0.331 | 0.000 | 0.000 |
| llm_router | D | 160 | 0.586 | 1569.025 | 4.568 | 6.943 | 521.142 | 0.000 | 0.338 | graph:0.77 notes:0.89 relational:0.77 | 0.221 | 0.000 | 0.019 |
