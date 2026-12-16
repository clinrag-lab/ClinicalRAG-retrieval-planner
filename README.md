# Cost-Aware Retrieval Planning for Clinical RAG

A query optimizer for retrieval-augmented generation over heterogeneous clinical data. For each question it decides which sources to query (SQL tables, clinical notes, a diagnosis-code graph) and in what order, using cheap probes and a cost model instead of an LLM call, so the LLM gets far less text at the same or better recall.

Course research project for CSE 598 Data-Intensive Systems for Machine Learning, Arizona State University, Fall 2026.

**Technical report:** [Cost-Aware Retrieval Planning for Clinical RAG (PDF)](docs/report/ClinicalRAG_Technical_Report.pdf), the final Phase 3 report with the full method, experiments and analysis.

## The problem

Clinical questions often need more than one kind of data. A lab value lives in a table, the reason for a treatment lives in a free-text discharge note, and "any cardiovascular diagnosis" lives in the ICD code hierarchy. Most RAG systems either search a single vector index and miss what it can't hold, or query every source and send everything to the LLM. The second option is slow, expensive in tokens, and long contexts can hurt accuracy.

This project treats retrieval like a database query: enumerate the possible retrieval plans, estimate what each would cost, and run the cheapest one that covers what the question needs.

## How it works

```mermaid
flowchart LR
    Q[Clinical question] --> C[Source classifier<br/>TF-IDF + rules, ~3 ms]
    C --> P[Cheap probes<br/>SQL COUNT, note counts,<br/>graph expansion]
    P --> E[Enumerate candidate plans<br/>9 distinct, 13 counted<br/>per source combination]
    E --> M[Cost model<br/>latency + alpha x tokens]
    M --> X[Execute cheapest plan]
    X --> V{Evidence check}
    V -- ok --> L[LLM answer]
    V -- empty / weak --> F[Fallback: next-cheapest<br/>wider plan, cost counted]
    F --> X
```

Three sources sit behind one interface (`src/clinrag/sources/base.py`):

- **Relational**: DuckDB over hospital tables (admissions, diagnoses, labs)
- **Notes**: vector search over discharge notes, optionally restricted to a list of admissions
- **Graph**: the ICD diagnosis hierarchy (chapters and blocks), version-aware for ICD-9 and ICD-10

Key ideas:

1. **Probe-based cost estimation.** Relational optimizers rely on stored statistics that vector indexes and graphs don't keep. Instead, the planner runs cheap probes (a SQL count, a note count, a graph expansion) and only when a decision depends on them. Plan cost = estimated latency + alpha x estimated tokens sent to the LLM, with constants calibrated from measured timings.
2. **Filter ordering.** When a question combines a structured filter with note search, the planner chooses pre-filtering (search only the matching admissions' notes) or post-filtering (search everything, then drop non-matching results).
3. **LLM-free source selection with a fallback.** A small logistic-regression classifier predicts which sources a question needs. If the chosen plan returns empty or weak evidence, the planner runs the next-cheapest wider plan and counts the extra cost.

## Results

All numbers are from the open MIMIC-IV Clinical Database Demo (275 admissions) with generated discharge notes, on a held-out test split. Tuning and training used the dev split only. Rows without a tag are from the v2 run, frozen as tag `results-demo-v2`: workload v2, Llama-3.1-8B-Instruct (bf16) answering from the retrieved evidence, an 8,192-token context budget, unparsed answers scored as wrong (details in `docs/results/V2_LLM.md`). Rows marked (results-demo-v1) are from the first freeze, tag `results-demo-v1`, on the v1 workload, and were not rerun. The repository as of the Phase 3 technical report is tag [`results-final`](https://github.com/clinrag-lab/ClinicalRAG-retrieval-planner/tree/results-final).

| Finding | Result |
|---|---|
| Answer accuracy vs querying every source | 0.67 vs 0.32 with Llama-3.1-8B-Instruct, the same as the oracle route (0.67) |
| Tokens sent to the LLM vs querying every source | 78% fewer (693 vs 3,202 per question), with recall 0.91 vs 0.63 |
| Answer accuracy on question wordings never seen in training | 0.61 for the classifier planner vs 0.44 for keyword rules and 0.41 for query-all (oracle route 0.65) |
| End to end on unseen wordings | Recall 0.88 vs 0.47 for keyword rules, at 57% fewer tokens (741 vs 1,742) |
| Same token comparison with a BGE + FAISS notes index (results-demo-v1) | 73% fewer (840 vs 3,088), with recall 0.91 vs 0.68 |
| Source routing on unseen wordings (results-demo-v1) | 89% exact (TF-IDF) and 94% (BGE) vs 41% for keyword rules |
| Cost model ranking vs measured cost (results-demo-v1) | Spearman 0.86 overall, 0.93 on tokens |
| Wrong filter order on a large index (results-demo-v1) | Post-filtering loses up to 86% of recall at 13,750 notes (0.11 vs 0.83) |
| Planning time (results-demo-v1) | 0.04 to 3 ms for single-source questions, 8 to 17 ms for filter-plus-search questions |
| Reusing one query embedding across probe and search, BGE + FAISS (results-demo-v1) | Retrieval time 57% to 62% lower for the cost-based and fixed-order routers (43% for query-all), end to end about a third lower, same results |
| Ablations (results-demo-v1) | On the demo, the gains come from source selection and pre-filtering; removing the probes or the fallback changes recall by under 1 point |

Baselines with the same Llama answer step, on the template test set (171 questions) and the paraphrase test set (684 questions). The LLM router asks Llama-3.1-8B-Instruct which sources a question needs; vector-only retrieves notes from a BGE + FAISS index and queries no other source. Their rows are from `docs/results/LLM_ROUTER*.md` and `docs/results/VECTOR*.md`, the P2 rows from the v2 run. End to end is planning plus retrieval plus answer generation per question. A rerun of all three routers in one job on one node is in `docs/results/BASELINES_SAME_NODE.md`.

| Router | Test set | Answer score | Planning (ms) | End to end (ms) |
|---|---|---|---|---|
| P2 (classifier planner) | template | 0.672 | 4.0 | 377 |
| LLM router | template | 0.669 | 218.9 | 596 |
| Vector-only | template | 0.144 | under 0.1 | 394 |
| P2 (classifier planner) | paraphrase | 0.614 | 4.6 | 353 |
| LLM router | paraphrase | 0.633 | 231.1 | 635 |
| Vector-only | paraphrase | 0.190 | under 0.1 | 388 |

P2 plans about 50x faster than an LLM router with matching template accuracy and over a third lower end-to-end latency.

![Answer accuracy vs evidence tokens](docs/figures/fig8_accuracy_vs_tokens.png)
![Tokens vs recall](docs/figures/fig1_tokens_vs_recall.png)
![End to end on unseen phrasings](docs/figures/fig6_paraphrase_e2e.png)
![Filter order across index sizes](docs/figures/fig5_scale.png)

## Quick start (no MIMIC access needed)

```bash
pip install -e ".[dev]"
pytest
```

The test suite (592+ tests) runs on a small made-up dataset in `tests/fixtures/` that uses MIMIC-IV column names.

To reproduce the demo results on the open MIMIC-IV demo:

```bash
bash scripts/download_demo.sh
python -m clinrag.workload.notes_gen --tables-dir data/mimic-iv-demo --out-dir data/generated --seed 0
python -m clinrag.workload.build --tables-dir data/mimic-iv-demo --notes-dir data/generated --out-dir data/workload --seed 0
python -m clinrag.eval.calibrate --sources reference --workload data/workload --split dev --out outputs/calibrated_config.yaml
python -m clinrag.eval.runner --sources reference --workload data/workload --split test --config outputs/calibrated_config.yaml --out outputs/runs/test
```

The exact command behind every number above is in `docs/results/V2_LLM.md` and `scripts/sol/README.md` (v2 run on Sol), `docs/experiments.md` (frozen demo results), `docs/results/COMPARISON.md` (BGE + FAISS runs and the query-embedding cache) and `docs/results/ABLATIONS.md` (ablations).

## Repository layout

```
src/clinrag/
  question.py        question spec: class, filter, note query, category, required sources
  sources/           source interfaces, DuckDB and notes sources, ICD graph, FAISS notes source
  planner/           probes, cost model, order rule, plan enumerator, planner, executor,
                     source classifier, rule planner, evidence-check fallback
  workload/          synthetic note generator, question templates, gold answers, paraphrases
  eval/              runner, calibration, analyses, figures, shared metrics
  llm/               answer-step interface
tests/               fixture-based tests, run in CI on every push
docs/                design notes, experiments, figures
```

## Data and privacy

- No MIMIC data, derived tables, embeddings or model outputs are ever committed. `data/` and `outputs/` are gitignored.
- Credentialed MIMIC-IV is used only by credentialed team members, on approved storage, never sent to any third-party service, per the PhysioNet Credentialed Health Data Use Agreement.
- The published results use only the open-access MIMIC-IV demo and notes generated from it.

## Limitations

- Results are on a 275-admission demo with generated notes. Real discharge notes are longer and messier, and a full MIMIC-IV run (about 330K notes) is planned.
- Questions come from templates, with generated paraphrases to test routing on unseen wording. They were not written by clinicians.
- Structured slots (lab, threshold, diagnosis category) are assumed to be extracted correctly from the question.
- On the small demo, planning overhead is comparable to retrieval time. With LLM generation included it is about 1% of end-to-end time for the classifier planner (4 ms of about 370 ms).
- Cohort-listing questions (classes C and D) score only 0.29 to 0.37 answer accuracy even with the oracle route, and no router does better (query-all: 0.07 to 0.10). The LLM sees only the top 5 notes (`top_k: 5`), while the gold answer lists a median of 17 (C) and 26 (D) admissions, up to about 100.
- The planner chooses filter order with a selectivity rule tuned on dev (filter-first when fewer than half the notes match). At larger index sizes, letting the cost model decide (or always pre-filtering) matched the better order more often, so moving the order decision into the cost model is planned.
- On a 275-note index, the probes and the evidence-check fallback add little. The fallback only fires with dense (BGE) similarity scores, and the probes matter more as the index grows.

## Team

- Mrudula Eluri: query planner (cost model, probes, filter ordering, source classifier, fallback), question workload and evaluation benchmark, experiment runner
- Diya Shrivastava: relational store and diagnosis graph
- Dylan Forrest: vector retrieval (BGE + FAISS), baselines, LLM answer step
