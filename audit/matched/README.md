# SlotGround matched comparison and statistical checks

This supplement accompanies *SlotGround: Reference-Regularized Tool-Argument Revision for Memory-Augmented LLM Agents*. The manuscript uses the 18 active features of the recency-aware scorer and a fixed 0.3 revision margin. The 17-feature GLM analysis is a separate diagnostic of the earlier manuscript. All comparisons are exploratory. The evaluation data had informed earlier method development.

## Independent checks using the distributed files

From `audit/matched`, run the commands below using Python 3.10 or later with NumPy. Run the scripts with assertions enabled. The checks were run with Python 3.14.7 and NumPy 2.5.4.

```bash
python replay_examples.py
python verify_statistics.py
```

`replay_examples.py` uses only the standard library. It verifies the saved SHA-256 digests of the three strict-test prompt templates, logistic model, normalization implementation, and original replay code. It recomputes Figure 3 from the feature vectors in `diagnostics.json`. The best state must improve on the reference by at least 0.3. The contact example clears the margin by comparing Keith against omission. For the playback example the top state is omission. Its gain is too small to remove the default. Neither example establishes a general accuracy claim.

`verify_statistics.py` uses NumPy and the four CSVs. It checks all 73 differences in percentage points, pointwise percentile intervals, two-sided sign-flip p values and post hoc Holm-adjusted p values. The three `groups_*.csv` files report the size and sum of unscaled task-level F1 differences in each source group. The group index only specifies the resampling order within one comparison. It cannot be used to join different cohorts. The exports contain no conversation text or task identifiers. Repeated tasks across contrasts are intentional.

Within a contrast, draw as many groups as the original group count, with replacement. Divide the sum of the sampled F1 differences by the number of sampled tasks, allowing repeated groups. For each sign flip, assign one sign per group and divide the signed total by the original task count. Both procedures have 10,000 draws using a NumPy generator initialized to 20261224 for each contrast, bootstrap first. The two-sided sign-flip test uses a one-count correction and a tolerance of 1e-12. The percentile interval and adjusted p value answer different questions. A pointwise interval that excludes zero can accompany an adjusted p value above 0.05.

### Reading the results

`paired_f1.csv` is the manuscript's statistical record. `delta_pp`, `lo` and `hi` are in F1 percentage points. `p` is the unadjusted p value and `holm_73` is the value used in the paper. Effects are current SlotGround minus the comparator, except for `repeat,first`, which compares the second and first runs of the same method. Differences are calculated before rounding the component scores.

| Source | Comparisons | Contents |
| --- | ---: | --- |
| `sgd.json`, `groups_sgd.csv` | 33 | Eight comparisons for each of strict Test (`full`), relaxed Test (`relaxed`), and two generation runs on an overlapping 400-call strict subset (`first` and `repeat`), plus repeat minus first. |
| `transfer.json`, `groups_transfer.csv` | 28 | Seven contrasts for each of two Readers on SGD Dev and Mem2ActBench. Includes the original unnormalized controls, the previous scorer, and direct generation alternatives. |
| `mechanism.json`, `groups_mechanism.csv` | 12 | Three further contrasts per transfer setting using normalized selective Fill-S (`fill_norm`), normalized plain Fill-S (`plain_norm`), or a required-field override (`hard`). |

Individual JSONs retain within-file adjustments for traceability. The paper uses one post hoc adjustment over the combined 73 comparisons in the CSV. This is not a preregistered family. Descriptive strata, oracle calculations, feature neutralizations, tie-order checks, GLM diagnostics, and quotation repair counts are outside this testing family. They carry no additional claims of statistical significance.

`full` means the full set of **eligible strict calls**, not every frame in the official split. `same_candidates_fill_s_normalized` is plain Fill-S. `same_candidates_fill_s_with_selective_defaults_normalized` is the primary selective rule used in Figures 5 and 6. Both use the same source-preserving normalization as the learned policy. `pre_norm` is the learned selection before output normalization. Source normalization and case/number normalization for scoring are separate operations. The transfer labels `confirmation` refer to the stored SGD Dev evaluation calls.

`glm.json` accounts for all original GLM outputs. `quotations.json` gives first-failure counts, a conservative quote-repair replay, and field-level changes for each transfer setting. In the earlier analysis an empty quotation matched every source under a substring test. The new check requires a nonempty, unique span and preserves all subsequent validation. The 20 possible matches, 11 admitted records and five gold agreements refer to successively smaller sets. No final output changed.

### Model and code snapshots

`protocol/RECENCY_MODEL.json` contains the fitted logistic coefficients, intercept, means, scales, inactive dimensions, and fixed margin. The zero-based indices of the 18 active features in Table 2 order are `0, 1, 2, 5, 6, 7, 9, 20, 3, 4, 12, 13, 14, 15, 16, 17, 18, 19`. The implementation constructs 21 entries and masks indices 8, 10 and 11 before standardization, including the update-relation feature. The mask in the fitted model controls this behavior. `FROZEN.json` describes the strict replay and its historical endpoint configuration. The model route does not guarantee an immutable provider snapshot.

The Python files in `protocol/` are implementation snapshots for inspection. They use modules from the original repository. The raw task records, original generation caches, external datasets, provider models and full project environment are not distributed here. Reconstructing candidates, re-evaluating annotations or rerunning `check_*.py` requires the original project and caches. The two checks above do not require that environment or a network connection.

## Related Audit Package

The separate read-only MultiWOZ 2.2 execution study, its local freeze/amendment manifests, and its offline verification script are in [`../execution/`](../execution/). See the [repository README](../../README.md) for the full artifact map and upstream dataset revisions.
