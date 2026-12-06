# Model-level validation of native MRFI BF16 support

Tests completed on 2026-12-06 using the installed MRFI `2.1.0+bf16.1` and two NVIDIA H100 GPUs. No external BF16 injector was registered. This is an offline functional and numerical comparison, not an evaluation of driving performance.

## Results

Within each precision setting, all 64 comparisons of MRFI-disabled or MRFI-golden execution against the unwrapped model passed bitwise equality. The 32 repeated bare-model comparisons also passed. SimLingo's decoded text matched its same-precision baseline in every control run. Actual internal BF16 activation injection was verified in both models, and the following disabled run returned to the baseline output.

BF16 and FP32 predictions were not numerically identical. Positional differences below are Euclidean distances between corresponding predictions, not errors relative to ground truth.

| Model and output | Input configurations | Predicted points | Mean difference | Maximum difference | Relative L2 difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| SimLingo route | 4 | 80 | 0.03341 m | 0.11916 m | 0.4046% |
| SimLingo speed waypoints | 4 | 40 | 0.11018 m | 0.43378 m | 1.3337% |
| TransFuser++ trajectory checkpoints | 12 | 120 | 0.01654 m | 0.08379 m | 0.3085% |

SimLingo's decoded language matched in 4/4 configurations. All four produced the same string, "Ignore instruction as it leads to a crash. Waypoints:". This is a string-agreement check, not evidence of diverse language-understanding accuracy. TransFuser++ selected speed class 3 in both precisions for all 12 configurations. Its probability-based brake gate was false in both precisions for all 12, so this only checks that no threshold crossing occurred. It does not test an actual braking action. The maximum speed-probability difference was 0.03519. All clean outputs inspected were finite. These discrete agreements do not imply equivalent control signals or driving outcomes.

The SimLingo speed-waypoint maximum difference of about 0.434 m is retained explicitly. This test defines no driving-safety acceptance threshold, so it does not establish that this difference is acceptable. The `speed_waypoints` output consists of spatial points used for speed planning. Its unit is metres, not metres per second. The [SimLingo model description](https://arxiv.org/html/2503.09594v1#S3.SS1) defines these as future vehicle positions at time intervals, and defines route points at spatial intervals. The [agent controller](https://github.com/RenzKa/simlingo/blob/743b243afd6cf5ff51b9fa1f8cac86f22d569684/team_code/agent_simlingo.py) converts differences between speed-waypoint positions into a target speed.

## Precision settings and controls

Both settings use the same checkpoint values, shared image preprocessing, navigation inputs, evaluation mode, and fixed random seed. TF32 is disabled. Attention policies are aligned within each model, although precision-specific arithmetic kernels can differ.

* **SimLingo** uses eager attention in both runs, with autocast disabled. The FP32 run has 957,195,520 FP32 parameters. The BF16 run has 939,599,104 BF16 parameters while PEFT retains 17,596,416 adapter parameters in FP32. Its 800 floating-point buffer elements remain FP32. It is therefore a BF16-dominant configuration, not an assertion that every operation uses BF16. The released checkpoint contains FP16 and FP32 tensors. Promoting their stored values to FP32 supplies an inference reference and does not reconstruct an independently trained FP32 checkpoint.
* **TransFuser++** uses one `all_towns/model_0030_0.pth` checkpoint, rather than the published three-model ensemble. It compares FP32 execution with CUDA BF16 autocast of the same FP32 weights and inputs. Operations retained in FP32 follow PyTorch's autocast policy. The trajectory output is FP32 even in this mixed-precision run, while the tested speed-head activation is BF16. SDPA uses its math backend in both cases, and the MHA fast path is disabled. This does not test unconditional conversion of the entire model to BF16.
* Upstream CUDA cumulative-sum operations lack a strict deterministic implementation in these environments. Tests enable deterministic algorithms with `warn_only=True` and explicitly verify a repeated bare forward for every input and precision. Observed repeatability applies to this run and does not prove universal determinism.
* MRFI comparisons retain the wrapper object and test its disabled and `golden_run()` controls independently. The injection checks observe the selected layer immediately before and after MRFI's hook. SimLingo flips bit 0 of one `wp_encoder.mlp.0` activation in FP32 and BF16. TransFuser++ flips bit 15 of one BF16 `target_speed_network.2` output. The raw XOR masks confirm exactly the requested bit in exactly one element. Subsequent disabled execution matches the clean baseline.

## Input scope

The image is one previously rendered CARLA RGB frame, archived as `carla-smoke-rgb.png`. SimLingo uses four constructed speed/navigation contexts on that frame. TransFuser++ uses six contexts with two LiDAR inputs, one all-zero and one seeded synthetic sparse histogram. These are 16 configurations across two models, not 16 independently sampled road scenes.

The inputs are not a synchronized driving sequence, and the simplified offline preprocessing is not a complete production sensor pipeline. No CARLA driving loop, controller rollout, fault campaign, hazard probability, task accuracy, latency, or throughput was measured. Differences in precision policies, output definitions, and conditioning also prevent using these numbers to rank the two models' reliability. MRFI's no-fault transparency passed the tested interfaces and module configuration. This does not validate every potential injection site or fused kernel. The same-precision BF16 clean run should be the reference for subsequent BF16 fault experiments, so normal precision differences are not counted as fault-induced effects.

## Reproduction and artifacts

The scripts use the two existing project environments, model bundles, and source trees under `~/carla-fi`. They require no weight downloads. `provenance.json` records the installation's source revisions, checkpoint hashes, environment versions, and artifact hashes. Source revisions identify the installation manifest and are not a claim that the extracted source directories are Git checkouts.

```sh
source ~/carla-fi/activate-simlingo.sh
CUDA_VISIBLE_DEVICES=2 python simlingo_precision.py --cases 4 --check-injection --output simlingo-results.json

source ~/carla-fi/activate-transfuser.sh
CUDA_VISIBLE_DEVICES=0 python transfuser_precision.py --output transfuser-results.json

python summarize_results.py
```

The default input location is `~/carla-fi/experiments/carla-smoke-rgb.png`. Use the archived image there to reproduce the run. SimLingo also accepts `--image`. Raw prediction arrays and comparison records are in `simlingo-results.json` and `transfuser-results.json`. `summary.json` is recomputed from those arrays by the standard-library-only `summarize_results.py`. The two `*-run.txt` files contain the successful execution logs, including deterministic-operation warnings.
