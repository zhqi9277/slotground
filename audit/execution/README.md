# MultiWOZ 2.2 Read-Only Execution Study Audit

This directory contains the local pre-evaluation freeze (`FROZEN.json`), the pre-prediction deduplication amendment (`AMENDMENT.json`), the cohort manifest (`COHORT.json`), the prediction seal (`SEALED.json`), the final test report (`RESULTS.json`), dialogue-grouped paired outcomes (`paired_queries.csv`), diagnostic summaries (`diagnostics.json`, `verification.json`, `ties-legacy.json`), and the standalone offline verification script (`verify_results.py`).

## Offline Verification

From `audit/execution`, run:

```bash
python verify_results.py
```

`verify_results.py` uses Python 3.10+ with NumPy and asserts:

1. The SHA-256 chain linking `RESULTS.json` -> `SEALED.json` -> `COHORT.json` -> `FROZEN.json` and `AMENDMENT.json`, plus `stats_paired.py`.
2. Exact numerical match (within `1e-10`) on the primary contrast (`rank_vote` vs. `pool_plurality` on nonempty exact row-set equality) and all eight prespecified secondary contrasts under joint Holm adjustment, using 10,000 dialogue-grouped bootstrap and sign-flip draws (`seed = 20261224`).
3. Exact counts for plurality strata (`unique`, `tied`, `no_nonempty`) and per-domain win/tie/loss totals in Figure 9 (`verification.json`).

The frozen implementation scripts and trained weights referenced by `FROZEN.json` are included verbatim in [`../../scripts/execution/`](../../scripts/execution/) and [`../../models/`](../../models/).

## Method & Artifact Key (Frozen Identifiers -> Paper Terminology)

Because `FROZEN.json`, `RESULTS.json`, and `ties-legacy.json` are preserved verbatim to retain their SHA-256 chain, several internal keys appear in the JSON records:

| Frozen Key / File | Meaning in Manuscript (Section VII / Table 6) |
| --- | --- |
| `rank_vote` | Full execution-aware whole-call ranker (173 features, including pool-agreement counts) |
| `rank_probe` | Whole-call ranker without pool-agreement features (167 features) |
| `rank_text` | Text-only whole-call ranker (142 dialogue-and-rule features; issues only 1 query) |
| `pool_plurality` | Nonempty-result plurality voting baseline over the same probed candidate calls |
| `fallback_user_link` / `user_attr_train` | Strongest deterministic seed rules in the 13-rule candidate generator |
| `context` / `speaker` / `base` | MultiWOZ dev-fitted field-level scorer baselines (`models/mw-models.json`) |
| `v56_transfer` | Direct transfer of the frozen 18-feature SGD/Mem2Act field scorer (`models/RECENCY_MODEL.json`) with default reference and $\delta=0.30$ |
| `ties-legacy.json` | Post hoc sensitivity check substituting alternative deterministic tie-breakers for `pool_plurality` (Section VII-B) |
