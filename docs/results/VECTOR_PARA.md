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
| vector_only | all | 684 | 0.227 | 1145.465 | 7.132 | 7.171 | 0.006 | 0.000 | 0.731 | graph:0.00 notes:1.00 relational:0.00 | 0.190 | 0.000 | 0.000 |

## Per class

| router | qclass | n | mean_recall | mean_tokens | mean_latency_ms | p95_latency_ms | mean_overhead_ms | fallback_rate | missed_source_rate | sources_queried | answer_accuracy | parse_failure_rate | truncated_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vector_only | A | 172 | 0.000 | 1140.814 | 7.137 | 7.175 | 0.006 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.017 | 0.000 | 0.000 |
| vector_only | B | 184 | 0.064 | 1143.984 | 7.124 | 7.160 | 0.006 | 0.000 | 0.000 | graph:0.00 notes:1.00 relational:0.00 | 0.471 | 0.000 | 0.000 |
| vector_only | C | 168 | 0.337 | 1145.631 | 7.132 | 7.170 | 0.006 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.087 | 0.000 | 0.000 |
| vector_only | D | 160 | 0.542 | 1151.994 | 7.135 | 7.178 | 0.006 | 0.000 | 1.000 | graph:0.00 notes:1.00 relational:0.00 | 0.161 | 0.000 | 0.000 |
