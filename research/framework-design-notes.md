# Framework revision and architecture illustration

Checked 2026-12-05. This revision expands Section III. The approved Introduction and Related Work are unchanged.

Update on 2026-12-06. The BF16 requirement identified below has now been implemented as a project-local native MRFI patch and validated on CPU and CUDA in both model environments. Offline model checks have additionally verified same-precision MRFI transparency and selected internal activation bit flips. See `software/mrfi-bf16/model-validation/` and `research/deployment-status.md`. The research evaluation now uses SimLingo as its sole driving agent. Closed-loop injection and driving outcomes remain unvalidated. The technical-source notes below retain the historical source-check context and are superseded by this status update where implementation status differs.

## Technical sources

- [SimLingo agent](https://github.com/RenzKa/simlingo/blob/main/team_code/agent_simlingo.py), particularly the driving forward call and controller path. Inputs combine RGB, navigation, and ego state. Route and speed waypoints feed original control and final command logic. Internal BF16 and the FP32 conversion before control are distinct injection representations. Commentary can condition action decoding internally but is not a direct actuator command.
- [SimLingo configuration](https://github.com/RenzKa/simlingo/blob/main/team_code/config_simlingo.py). The default agent uses a forward camera, a route target, and commentary. The illustration intentionally uses one camera view.
- [MRFI error modes](https://github.com/fffasttime/MRFI/blob/main/mrfi/error_mode.py). The existing floating-bit operators cover FP16, FP32, and FP64. BF16 requires an additional representation-preserving operator and validation. The manuscript does not claim this has been implemented.
- [MRFI hooks and restoration behavior](https://github.com/fffasttime/MRFI/blob/main/mrfi/mrfi.py). Module input/output/parameter access depends on the hook and data structure. The adapter must confirm eligible tensors. Disabling injection alone does not establish restoration of an in-place parameter edit.
- [CARLA 0.9.15 synchronization](https://carla.readthedocs.io/en/0.9.15/adv_synchrony_timestep/). Fixed-step synchronous operation, a single tick owner, reload configuration, and sensor frame alignment define the proposed execution protocol. Matched seeds alone are not a guarantee of bitwise replay.
- [CARLA 0.9.15 Traffic Manager](https://carla.readthedocs.io/en/0.9.15/adv_traffic_manager/). Synchronous operation and reseeding are required when Traffic Manager is used.

## Visual reference and provenance

The overview in [DiverseAV, Figure 2](https://saurabhjha.one/pubs/DSN22/paper.pdf), page 4, was visually inspected. Its combination of road imagery, numerical representations, grouped modules, and directional wiring informed the presentation approach. No figure panel, photograph, plotted data, or exact layout was copied. TGFI and VAP were also consulted for technical context. The resulting CARLA-FI figure is an original generated illustration.

Mode used was built-in image generation, with no external API or CLI. The complete generation prompt is in `framework-figure-prompt.txt`. The selected image is `figures/carla-fi-framework.png`.

The three bands separate modeled error effects, the original driving loop, and offline paired outcome analysis. The dashed hardware-to-MRFI connection denotes a proposed calibration target. It does not mean MRFI directly injects physical hardware faults. Road scenes, tensor cells, timelines, control icons, and outcome icons are conceptual. They do not report measured results.

## Interpretation checks

- No changed or invented experimental measurements. Result cells and panels remain blank.
- Direct error duration is distinguished from persistent controller and vehicle effects.
- Same-input replay measures immediate numerical impact. Divergent rollouts include changed observations and feedback.
- Prediction, command, and vehicle deviations have separate tolerances and units.
- TTC is restricted to an approaching same-path participant with positive separation. Collision detection is separate.
- Hazard onset, event merging, recovery dwell, competing collision termination, and incomplete observation have explicit accounting.
- Risks are conditional on the declared error distribution. Missed triggers, confirmed injections, scoreable endpoints, and inference or infrastructure failures are separate counts.
- Cross-environment standardized estimates use common error-class weights. Chip-specific rates require additional occurrence and propagation data.
