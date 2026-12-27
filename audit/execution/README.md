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
