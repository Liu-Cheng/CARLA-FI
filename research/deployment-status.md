# Deployment status and validation scope

Updated 2026-12-06. Initial installation status was supplied by the project owner and cross-checked against the installation manifest. The native MRFI BF16 update was implemented and tested during this revision.

| Component | Deployed configuration | Evidence and scope |
|---|---|---|
| CARLA | 0.9.15 | Installation record reports real RGB rendering |
| SimLingo | Source `743b243afd6cf5ff51b9fa1f8cac86f22d569684`, cached InternVL2-1B | Installation record reports offline inference |
| TransFuser++ | carla_garage source `48e6a6dbcb133220333bd65e242fbc2b492bb15b` | Six installed checkpoints loaded and executed, with zero-valued LiDAR used only for interface checks |
| SimLingo runtime | Python 3.8.18, PyTorch 2.2.0+cu121, FlashAttention 2.7.0.post2 | Separate environment |
| TransFuser++ runtime | Python 3.10.15, PyTorch 2.5.0+cu124 | Separate environment |
| MRFI | Upstream `f4e0d856148750518a83ac469647b9b0d604afa4` plus local BF16 patch, version `2.1.0+bf16.1` | Installed in both environments. Each passes 22 tests, 11 on CPU and 11 on CUDA, without skips. Both pass dependency checks |
| Bench2Drive, Leaderboard, ScenarioRunner | Agent-associated evaluation code | Installation record reports evaluator imports |

The native MRFI operators supersede the need to register the earlier external BF16 injector. They preserve BF16 bit representations and the original input buffer. Bit mutation and small-module hook tests are not evidence that the full driving-model integration or closed-loop safety evaluation has been completed.

Before the driving campaign, the remaining stages are real-sensor TransFuser++ preprocessing checks, clean closed-loop runs, agreement with injection disabled, target-module injection and restoration checks, and then matched fault trials. Model and environment revisions, precision, sensor configuration, and checkpoints are held fixed within each clean/injected pair. Cross-agent results describe the deployed configurations rather than a controlled experiment on architecture alone.

Hazard thresholds and dwell times remain parameters to be fixed before confirmatory trials. The monitor design specifies independent actor/boundary clocks, explicit missing-data treatment, minimum TTC or maximum corridor excursion as severity, and independent collision accounting. No hazard, collision, completion, or recovery rates have been measured in this revision.
