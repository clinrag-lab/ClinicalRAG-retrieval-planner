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
| vector_only | all | 171 | 0.189 | 1151.041 | 7.251 | 7.407 | 0.007 | 0.000 | 0.731 | graph:0.00 notes:1.00 relational:0.00 | 0.138 | 0.000 | 0.000 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_only | A | 43 | 0.000 | 1128.093 | 7.273 | 7.428 | 0.007 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.023 | 0.000 | 0.000 |
| vector_only | B | 46 | 0.070 | 1162.283 | 7.184 | 7.296 | 0.006 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.290 | 0.000 | 0.000 |
| vector_only | C | 42 | 0.279 | 1158.952 | 7.323 | 7.427 | 0.006 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.091 | 0.000 | 0.000 |
| vector_only | D | 40 | 0.435 | 1154.475 | 7.229 | 7.390 | 0.007 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.138 | 0.000 | 0.000 |
