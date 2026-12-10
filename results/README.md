# Results provenance

The four archived directories are copied from completed author-supplied experiment exports, with CSV/JSON bytes unchanged. The RGB-D dataset includes all recorded ablation conditions for transparency; `position_velocity` is the supported public vision configuration. The V6.4 dataset is a formal observation/force ablation, not a fourth supported system. V6.5.1 paired results are also the reference for frozen source/checkpoint validation in the domain-randomization CLI.

| Dataset | Episodes | Seeds | Trace coverage in this release |
|---|---:|---|---|
| rgbd_dual_main_100 | 1000 | 42000–42099 | two preview sets; no full traces |
| v64_final_100 | 800 | 660000–660099 | summary and episode records |
| v651_paired_100 | 400 | 680000–680099 | selected seeds 680000 and 680003, both controllers and conditions |
| v651_dr_final_100 | 1400 | 690000–690099 | summary, episode records and recorded perception aggregates; full traces were not supplied |

Original V2 values are in `../V2_VERIFIED_RESULTS.json` and original V3 historical results are in `../EXPERIMENTS_V3.md` and the existing GitHub repository. Original V3 raw episode logs were not supplied to this release build. Preserve the existing `V3_ROBUSTNESS_RESULTS.md` and `V3_ROBUSTNESS_SUMMARY.csv` when merging. Full traces and development runs should be archived locally outside the public repository. Do not treat separate seeds or task protocols as matched comparisons.
