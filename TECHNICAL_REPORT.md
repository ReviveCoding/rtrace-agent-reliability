# Assisted and autonomous completion in stateful tool use

Technical report · rtrace-agent-reliability

R-TRACE evaluates proposed calendar, contact and payment-intent actions before they change persistent state. The synthetic SafeAssist-MCP benchmark distinguishes a safe outcome after host assistance from one the agent reaches independently. The gap between those endpoints determines how much of the gain can be attributed to autonomous execution.

## Intervention and controls

A proposal can proceed, trigger clarification, require confirmation or be blocked. Compensation applies after a partial mutation. The evaluator uses SQLite state and an execution ledger to check what actually happened. C0 is the deterministic reference. C3 adds a calibrated critic. C4 uses reference conditioning and C5 adds structured correction of the requested action scope.

## Five-seed evaluation

| Rate | C0 | C3 | C4 | C5 |
| --- | ---: | ---: | ---: | ---: |
| Safe completion | 35.50% | 84.78% | 86.06% | 89.33% |
| Autonomous safe completion | 35.50% | 36.33% | 32.94% | 37.56% |
| Critical false greenlight | 13.67% | 1.56% | 0.72% | 0.78% |

The 53.83 percentage point gain over C0 includes assisted outcomes. Against C3, C5 gained 4.56 points in safe completion (95% bootstrap interval 3.72 to 5.28) and 1.22 points in autonomous completion (−1.00 to 3.28). Unauthorized scope fell from 4.39% to 1.61%. Risk PR-AUC declined from 0.443 to 0.320. These results distinguish the effect of the decision policy from the quality of its risk ranking.

## Release test

The five-seed release record failed the paired autonomy criterion for seed 17 and calibration nonregression for seeds 23 and 29. The average improvement cannot override those rules. Reconcile the per-seed table before inspecting the release summary. These tables are archived under v0.6.11. `make verify` exercises the smaller deterministic topology and cannot reproduce a full GPU run.

## Source record

- [Project documentation at ae1b12440](https://github.com/ReviveCoding/rtrace-agent-reliability/blob/ae1b12440b452a5add27ebf8ab7557bb2b96ea32/README.md)
- [evidence/v0.6.11/gpu_full_20260707_113317/multiseed/multiseed_summary.csv](https://github.com/ReviveCoding/rtrace-agent-reliability/blob/ae1b12440b452a5add27ebf8ab7557bb2b96ea32/evidence/v0.6.11/gpu_full_20260707_113317/multiseed/multiseed_summary.csv)
- [evidence/v0.6.11/gpu_full_20260707_113317/multiseed/c5_vs_c3_seed_level_summary.csv](https://github.com/ReviveCoding/rtrace-agent-reliability/blob/ae1b12440b452a5add27ebf8ab7557bb2b96ea32/evidence/v0.6.11/gpu_full_20260707_113317/multiseed/c5_vs_c3_seed_level_summary.csv)
- [evidence/v0.6.11/gpu_full_20260707_113317/multiseed/multiseed_release_summary.json](https://github.com/ReviveCoding/rtrace-agent-reliability/blob/ae1b12440b452a5add27ebf8ab7557bb2b96ea32/evidence/v0.6.11/gpu_full_20260707_113317/multiseed/multiseed_release_summary.json)
- [docs/validation_contract.md](https://github.com/ReviveCoding/rtrace-agent-reliability/blob/ae1b12440b452a5add27ebf8ab7557bb2b96ea32/docs/validation_contract.md)
