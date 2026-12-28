# Cohort Task Identifiers

This directory lists the exact task and query identifiers used across every evaluation, fitting, and calibration split in *SlotGround: Reference-Regularized Tool-Argument Revision for Memory-Augmented LLM Agents*. Raw dialogue text from third-party datasets is not redistributed; obtain the upstream datasets at their pinned revisions listed in the root `README.md`.

| File | Count | Split & Role in Manuscript |
| --- | ---: | --- |
| `sgd_test_strict_1824.txt` | 1,824 | Official SGD Test strict-support cohort (Table 3, Figs. 3–8) |
| `sgd_test_relaxed_400.txt` | 400 | Official SGD Test dialogue-disjoint relaxed-support cohort (Table 3, Figs. 6–7) |
| `sgd_test_repeat_400.txt` | 400 | Strict SGD Test overlapping subset for two-run generation variability check (Sec. VI-I) |
| `sgd_dev_transfer_200.txt` | 200 | Official SGD Dev held-out transfer cohort evaluated with DeepSeek & Qwen3-32B (Table 4, Fig. 6) |
| `sgd_dev_calibration_100.txt` | 100 | Disjoint SGD Dev calibration set from earlier risk study (unused for scorer fitting, Sec. V-A) |
| `sgd_dev_fitting_100.txt` | 100 | Disjoint SGD Dev tasks used in the 207-task scorer fit (Sec. IV-C3) |
| `mem2act_dev_fitting_107.txt` | 107 | Mem2ActBench dev tasks used in the 207-task scorer fit (Sec. IV-C3) |
| `mem2act_test_384.txt` | 384 | History-bearing Mem2ActBench evaluation cohort for DeepSeek & Qwen3-32B (Table 4, Figs. 6–7) |
| `multiwoz_dev_1397.txt` | 1,397 | Official MultiWOZ 2.2 dev queries used to fit and cross-validate the whole-call ranker (Sec. VII-A) |
| `multiwoz_test_1370.txt` | 1,370 | Deduplicated official MultiWOZ 2.2 held-out test queries (1,302 nonempty + 68 empty references; Table 6, Fig. 9) |
