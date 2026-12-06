# Deployment status and validation scope

Updated 2026-12-06. SimLingo is the sole representative driving model for the study. Initial installation status was supplied by the project owner and cross-checked against the installation manifest. The deployed TransFuser++ environment remains documented as part of the prior installation and offline software validation.

| Component | Deployed configuration | Evidence and scope |
|---|---|---|
| CARLA | 0.9.15 | Installation record reports real RGB rendering |
| SimLingo | Source `743b243afd6cf5ff51b9fa1f8cac86f22d569684`, cached InternVL2-1B | Installation record reports offline inference |
| TransFuser++ | carla_garage source `48e6a6dbcb133220333bd65e242fbc2b492bb15b` | Historical installation and offline validation. Six installed checkpoints passed interface checks with zero-valued LiDAR. The precision comparison used one checkpoint with zero and synthetic LiDAR inputs |
| SimLingo runtime | Python 3.8.18, PyTorch 2.2.0+cu121, FlashAttention 2.7.0.post2 | Separate environment |
| TransFuser++ runtime | Python 3.10.15, PyTorch 2.5.0+cu124 | Separate environment |
| MRFI | Upstream `f4e0d856148750518a83ac469647b9b0d604afa4` plus local BF16 patch, version `2.1.0+bf16.1` | Installed in both environments. Each passes 22 tests, 11 on CPU and 11 on CUDA, without skips. Both pass dependency checks |
| Bench2Drive, Leaderboard, ScenarioRunner | Agent-associated evaluation code | Installation record reports evaluator imports |

The native MRFI operators preserve BF16 bit representations and the original input buffer. The [offline model-validation archive](../software/mrfi-bf16/model-validation/README.md) records bitwise agreement between bare inference and MRFI-disabled or MRFI-golden inference in each tested precision. In both SimLingo and TransFuser++, the tests verified a single internal BF16 activation bit flip and confirmed that the next disabled run returned to its clean output. The offline checks used one CARLA RGB frame with varied input settings.

The SimLingo closed-loop campaign has yet to begin. The remaining stages are to run clean closed-loop trials, verify MRFI-disabled agreement through the agent, and check injection timing and restoration at the chosen sites before running matched fault trials. Each clean/injected pair will use the same model and environment revisions, precision, sensor configuration, and checkpoint.

Hazard thresholds and dwell times remain parameters to be fixed before confirmatory trials. The monitor design specifies independent actor/boundary clocks, explicit missing-data treatment, minimum TTC or maximum corridor excursion as severity, and independent collision accounting. No hazard, collision, completion, or recovery rates have been measured in this revision.
