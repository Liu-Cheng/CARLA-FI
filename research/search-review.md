# Broad-search review

This appendix documents a bounded database search, not the selection of every manuscript citation. The primary-source evidence map is in [related-work-evidence.md](related-work-evidence.md).

Per-source hits before deduplication were arxiv=10, dblp=0, open_alex=0, openreview=0, semantic_scholar=0, crossref=10. There were 17 unique records, 3 duplicate records, and 8 records excluded after reading their abstracts as outside accelerator/model or driving-system fault tolerance.

Records without abstracts remain below because lack of an abstract is not evidence of irrelevance. They were not used to support manuscript claims unless separately verified. Raw records are preserved in [search-results.json](search-results.json). API failures are recorded verbatim in [search-output.txt](search-output.txt).

| Rank | Paper | Year | Venue | Returned citation count | Sources | Screening note |
|---|---|---|---|---|---|---|
| 1 | [An Approximate Fault-Tolerance Design for a Convolutional Neural Network Accelerator](https://doi.org/10.1109/mitp.2023.3264849) | 2023 | IT Professional | 11 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 2 | [Fault-free: A Fault-resilient Deep Neural Network Accelerator based on Realistic ReRAM Devices](https://doi.org/10.1109/dac18074.2021.9586286) | 2021 | 2021 58th ACM/IEEE Design Automation Conference (DAC) | 17 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 3 | [COMPUTER-AIDED DESIGN OF FAULT-TOLERANT HARDWARE ARCHITECTURES FOR AUTONOMOUS DRIVING SYSTEMS](https://doi.org/10.1017/pds.2023.105) | 2023 | Proceedings of the Design Society | 8 | crossref | Relevant architecture study. Not needed in the selected text. |
| 4 | [Artificial neural network: Framework for fault tolerance and future](https://doi.org/10.1109/iceeot.2016.7754760) | 2016 | 2016 International Conference on Electrical, Electronics, and Optimization Techniques (ICEEOT) | 7 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 5 | [Performance Optimization Technology of Fault Tolerance Mechanism in Distributed System Based on Neural Network](https://doi.org/10.38007/dps.2022.030208) | 2022 | Distributed Processing System | 0 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 6 | [Hardware Fault Tolerance](https://doi.org/10.1016/b978-0-12-818105-8.00012-7) | 2021 | Fault-Tolerant Systems | 1 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 7 | [Hardware Platform for Autonomous Driving](https://doi.org/10.1007/978-981-95-3725-9_3) | 2026 | Autonomous Driving Handbook | 0 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 8 | [Hardware Platform](https://doi.org/10.1002/9781394340828.ch04) | 2026 | Autonomous Driving | 0 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |
| 9 | [Hardware Platforms](https://doi.org/10.1007/978-3-030-81564-6_7) | 2021 | Computing Systems for Autonomous Driving | 0 | crossref | Abstract missing. Retained for recall, not used as manuscript evidence. |

## Overview and trends

Search period was 2016–2026, limited to records dated no later than 2026-12-05 when a date was available. The two broad queries returned a noisy sample. The primary-paper review therefore used targeted searches for named mechanisms and followed references from directly relevant papers. The selected evidence spans accelerator propagation and protection, operation-level verification, model adaptation, driving monitors and fallback, and vehicle-level injection studies. It supports a progression from computation-level protection toward analyses that explicitly observe the executing driving system.

## Key themes

- Hardware and numerical protection. Li et al., ThUnderVolt, and functional error correction.
- Model and operator protection. FT-CNN, Ranger, fault-aware pruning, SAVE, and FlipGuard.
- Driving-system monitoring and fallback. DiverseAV, VAP, Safety Shell, Perception Simplex, and HALO.
- Integrated evaluation. Kayotee, DriveFI, Piazzesi et al., TGFI, TIARA, and FaultGene.

## Keywords in retained broad-search titles

Counts below are title-token counts for the retained broad-search records, not evidence of field-wide trends.

| Keyword | Count |
|---|---|
| fault | 7 |
| hardware | 5 |
| tolerance | 4 |
| neural | 4 |
| network | 4 |

## Citation metadata

These values are only the counts returned by the broad-search providers at retrieval. A returned zero can also mean missing coverage. Citation counts were not used to choose papers. Publication status was not independently verified for every broad-search record, so an accepted-paper ranking is not asserted.

| Highest returned counts | Count |
|---|---|
| [Fault-free: A Fault-resilient Deep Neural Network Accelerator based on Realistic ReRAM Devices](https://doi.org/10.1109/dac18074.2021.9586286) | 17 |
| [An Approximate Fault-Tolerance Design for a Convolutional Neural Network Accelerator](https://doi.org/10.1109/mitp.2023.3264849) | 11 |
| [COMPUTER-AIDED DESIGN OF FAULT-TOLERANT HARDWARE ARCHITECTURES FOR AUTONOMOUS DRIVING SYSTEMS](https://doi.org/10.1017/pds.2023.105) | 8 |
| [Artificial neural network: Framework for fault tolerance and future](https://doi.org/10.1109/iceeot.2016.7754760) | 7 |
| [Hardware Fault Tolerance](https://doi.org/10.1016/b978-0-12-818105-8.00012-7) | 1 |

| First author | Sum of returned counts |
|---|---|
| Hyein Shin | 17 |
| Wenda Wei | 11 |
| Tim Maurice Julitz | 8 |
| Farhana Kausar | 7 |
| Israel Koren | 1 |

## Recommended primary reading

1. Li et al., SC 2017, for accelerator-to-inference propagation and protection.
2. Ranger, DSN 2021, for model-level suppression and the limits of steering-output criteria.
3. DiverseAV, DSN 2022, for temporal diversity and detection in a driving loop.
4. TGFI, SAFECOMP 2024, for CARLA hazards, scenario variation, and mitigation.
5. TIARA, ACM TIOT 2026, for model screening followed by closed-loop vehicle assessment.

All five were verified in primary sources, as linked in the evidence map. Initial remembered candidates were checked before inclusion. No unverified model-memory references are offered as evidence.
