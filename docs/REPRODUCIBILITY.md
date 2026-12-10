# Reproduction commands

Run from repository root. All output paths below must be new/empty. Use the exact authorized checkpoint at `models/sac_pickplace_best.zip`. No training is performed by the evaluation commands. The existing recorded files remain in `results/`.

## State-based original benchmark and robustness

```powershell
python compare_dls_vs_osc.py --model models/sac_pickplace_best.zip --controller both --episodes 100 --seed 42000 --post-hold target --out evaluation/state_based_100
python run_robustness.py --model models/sac_pickplace_best.zip --scenarios all --controller both --episodes 100 --seed 42000 --out evaluation/state_dr_100
```

## RGB-D assisted (published configuration)

```powershell
python eval_rgbd_sac.py --phase eval --model models/sac_pickplace_best.zip --controller both --episodes 100 --seed 42000 --width 320 --height 240 --color blue --modes clean,position_velocity --out evaluation/rgbd_100 --save-physics-traces
```

The archived original dataset also contains the three full RGB-D-only ablations; they are not supported system stages. They are retained as experimental evidence rather than discarded.

## Formal observation/force ablation and paired return ablation

```powershell
python eval_multimodal_v64.py --controller both --episodes 100 --seed 660000 --width 320 --height 240 --color blue --modes clean,multimodal_full,clean_guarded,multimodal_guarded --out evaluation/observation_force_100 --save-physics-traces
python eval_multimodal_v65.py --controller both --episodes 100 --seed 680000 --model models/sac_pickplace_best.zip --out evaluation/return_100
```

The paired return experiment deliberately runs without and with the supervisor. It is not a separate product version. The reference in `results/v651_paired_100/` allows the final domain randomization evaluator to enforce frozen model, source and XML hashes.

## Final physical/task generalization

```powershell
python eval_domain_randomization_v651.py --controller both --scenarios all --episodes 100 --seed 690000 --reference results/v651_paired_100 --model models/sac_pickplace_best.zip --out evaluation/final_dr_100
```

For an environment-only design check (no native simulator or model required):

```powershell
python eval_domain_randomization_v651.py --scenarios all --episodes 100 --seed 690000 --out evaluation/design_only --design-only
```

## Tests and figures

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest -v test_multimodal_v6 test_multimodal_v62 test_multimodal_v63 test_multimodal_v64 test_multimodal_v65 test_domain_randomization_v651
python tools/generate_release_figures.py
```

Keep the historical source files at their current paths. `.gitattributes` prevents checkout line-ending conversion of hashed code and experiment files. Do not overwrite original model XML with old generated files; generation reproduces the four recorded XML hashes. See `hash_verification.json` for the archived source-hash checks.
