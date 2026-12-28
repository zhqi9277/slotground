# SlotGround

Code, prompts, fitted weights, cohort identifiers, and offline statistical verification package for **SlotGround: Reference-Regularized Tool-Argument Revision for Memory-Augmented LLM Agents** (IEEE Access).

## Overview

SlotGround studies when learning which tool arguments to revise from conversation history improves over rule-based filling under strictly matched evidence, candidate pools, and output normalization:

1. **Shared Parameter-Conditioned Evidence Access (`slotground/retrieval.py`).** Constructs per-parameter queries, fuses BM25 and dense rankings via two-level reciprocal rank fusion ($c = 60$), and packs up to $K = 10$ unique turns within a $B = 600$ estimated-token budget.
2. **Candidate Pool Construction and Normalization (`slotground/grounding/`).** Runs the Reader and observation extractor independently on the shared context, verifies quoted observations against cited turns and schema constraints, combines them with the default-completed Reader reference and explicit field omission, and applies deterministic source-preserving output normalization (`candidate_augmentation.py`).
3. **Reference-Relative Field Revision (`slotground/inference.py`).** Scores candidate records with an 18-feature standardized L2-regularized logistic scorer (including normalized support recency, Feature 8), pools scores by state maximum, and revises a field only when an alternative clears the fixed revision margin $\delta = 0.30$.
4. **Read-Only Execution-Aware Whole-Call Ranking (`scripts/execution/`).** For read-only database search (MultiWOZ 2.2), extends candidate competition to complete calls using a deterministic lexical parser, 13 seed rules plus single-field edits, and a 173-feature pairwise linear ranker (`rank.py`) trained on development execution outcomes.

## Repository Contents

| Path | Contents |
| --- | --- |
| `slotground/retrieval.py` | Parameter-conditioned queries, hierarchical RRF, and budgeted packing |
| `slotground/inference.py` | 18-feature recency-aware field scorer, tie-breaking, hard-required override, and inference |
| `slotground/grounding/evidence_state.py` | Observation contract, textual verification, and candidate pool construction |
| `slotground/grounding/field_candidates.py` | Literal field extraction and normalization |
| `slotground/grounding/compile_state.py` | Schema type and enumeration checks |
| `slotground/grounding/candidate_augmentation.py` | Deterministic source-preserving output normalization |
| `slotground/baselines/priority_state.py` | Shared-candidate rule baselines (`Rule-S`, `Fill-S`, `Selective Fill-S`) |
| `prompts/baselines/memory_fill.v1.jinja` | Reader prompt template |
| `prompts/baselines/memory_self_refine.v1.jinja` | Single-pass Reader refinement prompt template |
| `prompts/state/record_candidates.v2.jinja` | Observation extractor prompt template |
| `models/RECENCY_MODEL.json` | Frozen 18-feature field scorer (coefficients, means, scales, mask, $\delta=0.3$) |
| `models/rank-models.json` | Frozen 173-feature MultiWOZ whole-call rankers (`rank_text`, `rank_probe`, `rank_vote`) |
| `models/mw-models.json` | MultiWOZ dev-fitted field-scorer baselines (`base`, `speaker`, `context`) |
| `cohorts/` | Exact task and query ID lists for all 10 fitting, calibration, transfer, and test cohorts |
| `audit/matched/` | Complete 73-contrast statistical audit (`paired_f1.csv`, `groups_*.csv`), diagnostics, and offline verification scripts |
| `audit/execution/` | MultiWOZ 2.2 freeze/amendment manifests, `RESULTS.json`, `paired_queries.csv`, and offline verification script |
| `scripts/` | Byte-identical frozen reference snapshots for the strict SGD Test cache replay and MultiWOZ 2.2 execution pipeline (matching `FROZEN.json` SHA-256 digests) |
| `LICENSE` | MIT License for original SlotGround code and release files |

## Offline Verification (No API Calls or External Datasets Required)

Python 3.10+ with `numpy` is sufficient to verify all reported paired statistics, confidence intervals, Holm-adjusted $p$-values, Figure 3 example scores, MultiWOZ 2.2 execution contrasts, and artifact SHA-256 digests directly from the included audit files (and to import and run the standalone `slotground` package):

```bash
python -m pip install numpy pydantic scikit-learn jinja2

# 1. Verify SHA-256 digests of prompts/model/replay code and recompute Figure 3 (std-lib only)
python audit/matched/replay_examples.py

# 2. Recompute all 73 SGD & Mem2ActBench paired F1 deltas, 95% CIs, raw p, and Holm-73 p values
python audit/matched/verify_statistics.py

# 3. Recompute MultiWOZ 2.2 primary + 8 secondary Holm tests and Figure 9 domain outcomes
python audit/execution/verify_results.py
```

### Standalone Package vs. Frozen Reference Snapshots

- **Standalone runnable components:** `slotground/` (retrieval, candidate grounding, normalization, 18-feature recency scorer with deterministic tie-breaking and optional `enforce_required`, and matched rule baselines) and the three verification scripts under `audit/` run directly in a clean checkout with no external datasets or API calls.
- **Frozen archival scripts (`scripts/`):** `scripts/replay_final_method_from_cached_generations.py` and `scripts/execution/*.py` are preserved **byte-for-byte** so their SHA-256 digests match `audit/matched/protocol/FROZEN.json` and `audit/execution/FROZEN.json`. Because they expect the full upstream dataset layout and original private LLM generation caches (which contain third-party dialogue text and are not redistributed here), they are provided for code inspection and cryptographic provenance verification rather than one-command live API replay.

## Datasets and Upstream Revisions

Raw third-party datasets are not redistributed; obtain them from their official repositories under their respective licenses:

| Dataset | Upstream Repository | Pinned Commit |
| --- | --- | --- |
| Schema-Guided Dialogue (SGD) | [google-research-datasets/dstc8-schema-guided-dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | `e852981ae34990f4358979625854259302feaa78` |
| Mem2ActBench | [Cantaloupe-M/Mem2ActBench](https://github.com/Cantaloupe-M/Mem2ActBench) | `c935c65be9aa19c930b60657c0c4b2b7ea13a34a` |
| MultiWOZ 2.2 & SQLite DBs | [budzianowski/multiwoz](https://github.com/budzianowski/multiwoz) | `fe0c8e65cfcd8462bd33c86e35f21addc84ca82b` |

## Model Route & Reproducibility Notes

- **LLM endpoints:** SGD Test runs used SiliconFlow route `deepseek-ai/DeepSeek-V4.1-Flash` (listed as release `1214`) with `temperature = 0.0`, thinking disabled, and `Pro/BAAI/bge-m3` embeddings; transfer caches also include `Qwen/Qwen3-32B` (`enable_thinking = false`, zero reasoning tokens across all 1,307 logged calls). Exact request metadata and prompt hashes are recorded in `audit/matched/protocol/FROZEN.json`. Because hosted API routes do not guarantee immutable weight snapshots, exact offline reproduction of all selection decisions and statistical tests is supported through the released weights, feature records, and group-level audit files.
- **Statistical scope:** The 73 SGD and Mem2ActBench contrasts (`audit/matched/paired_f1.csv`) are exploratory evaluations from previously analyzed data under a single post hoc Holm correction. The MultiWOZ 2.2 read-only study (`audit/execution/`) used a locally frozen pre-evaluation manifest (`FROZEN.json`), a pre-prediction deduplication amendment (`AMENDMENT.json`), one primary test, and eight prespecified secondary tests adjusted jointly by Holm.

## Scope and Limitations

- **Given-tool formulation:** The target tool and schema are given; tool selection, multi-tool planning, and write/booking transactions are outside scope.
- **Textual verification vs. semantic applicability:** Quotation checks confirm that a span occurs verbatim in a cited turn for human provenance inspection; they do not guarantee entity identity or current-request applicability, and unchanged Reader predictions or defaults may lack quotations.
- **Execution boundary:** The MultiWOZ 2.2 read-only study uses a deterministic lexical parser, local SQLite snapshots, and a domain-fitted whole-call ranker; it does not evaluate write actions or end-to-end LLM execution on untouched conversations.
