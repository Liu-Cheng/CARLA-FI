# Related-work evidence for CARLA-FI

Reviewed on 2026-12-05. This note supports the two related-work subsections in `relatedwork.tex`. It records representative original studies and their evaluation boundaries. It is a targeted literature review, not an exhaustive review or a claim that earlier integrated driving evaluations are absent.

## AI accelerators and models

| Citation key | Verified evidence used in the manuscript | Primary source |
|---|---|---|
| designforsafety | Automotive IC safety mechanisms include error detection, error correction, and redundancy. Coverage and implementation cost depend on the mechanism. | [CICC 2019](https://doi.org/10.1109/CICC.2019.8780332) |
| acceleratorprop | Accelerator representation and data reuse affect propagation. The paper separately evaluates software symptom-based detection and selective latch hardening. | [SC 2017 author manuscript, sections 4–6](https://research.nvidia.com/sites/default/files/pubs/2017-11_Understanding-Error-Propagation/SC17_DNN_Resilience.pdf) |
| functionalecc | Protects selected weight bits according to their functional importance to inference. | [ISIT 2020 author manuscript](https://par.nsf.gov/servlets/purl/10168972) |
| thundervolt | Uses timing-error detection and recovery to support voltage underscaling. Its results concern energy and inference performance under the modeled timing faults. | [DAC 2018 author manuscript](https://arxiv.org/abs/1802.03806) |
| ftcnn | Uses algorithm-based checksums for convolution detection and correction, evaluated on classification and object detection. | [Author institution publication record](https://impact.ornl.gov/en/publications/ft-cnn-algorithm-based-fault-tolerance-for-convolutional-neural-n/) |
| save | Uses reliable memory selectively, verifies asynchronously, and re-executes from the erroneous layer. Covers vision, robotics, and decision models. | [USENIX ATC 2025 paper](https://www.usenix.org/system/files/atc25-zheng.pdf) |
| ranger | Bounds outputs of selected layers, including some pooling layers. Its driving-network experiments use steering-output thresholds rather than a vehicle trajectory criterion. TGFI later evaluates Ranger in CARLA. | [DSN 2021 paper, figures 4 and 7](https://people.ece.ubc.ca/zitaoc/files/Ranger-DSN21.pdf) |
| fap | Fault-aware pruning and retraining use known permanent processing-element faults. This differs from an unanticipated transient injection. | [VTS 2018 author institution record](https://asu.elsevierpure.com/en/publications/analyzing-and-mitigating-the-impact-of-permanent-faults-on-a-syst/) |
| flipguard | Exponent-bit protection and self-correction fine-tuning for language models. Reports task accuracy, F1, and perplexity. | [EMNLP 2025 paper](https://aclanthology.org/2025.emnlp-main.528/) |
| mrfi | Configurable numerical fault injection supports model experiments. A tensor corruption is an abstraction of an observable error, not direct physical fault injection. | [IEEE TVLSI 2024 publication](https://doi.org/10.1109/TVLSI.2024.3384404) |

## Autonomous driving systems

| Citation key | Verified evidence used in the manuscript | Primary source |
|---|---|---|
| diverseav | Uses temporal data diversity and replicated executions for control-output comparisons. Includes a CARLA Learning by Cheating agent and compute fault detection. | [DSN 2022 author paper](https://saurabhjha.one/pubs/DSN22/paper.pdf) |
| vap | Allocates protection using component vulnerability. Autoware results include propagation to final software output, while the drone study includes mission failures. The second author's name is Yiming Gan. | [CACM 2024 author manuscript](https://arxiv.org/abs/2409.19892) |
| safetyshell | Arbitrates heterogeneous driving channels using safety assessments. CARLA evaluation includes collisions and availability. Primarily targets functional insufficiencies. | [IEEE IV 2024 author paper](https://pure.tue.nl/ws/portalfiles/portal/347458420/Evaluation_of_the_Safety_Shell_Architecture_for_Automated_Driving_in_a_Realistic_Simulator.pdf) |
| perceptionsimplex | A verifiable obstacle-detection path detects specified perception failures and triggers safety intervention. Guarantees depend on explicit sensing and operating assumptions. | [Wiley 2024 original article](https://doi.org/10.1002/stvr.1879) |
| halo | Real autonomous-racing safety architecture monitors nodes, data, and behavior. Includes backup localization and controlled stopping. | [ACM TCPS 2026 article](https://doi.org/10.1145/3807774) |
| timingdiversity | Redundant executions and recovery windows address missed deadlines. This is not an arbitrary numerical-bit-flip guarantee. | [DATE 2023 paper](https://past.date-conference.com/proceedings-archive/2023/DATA/6013.pdf) |
| kayotee | Defines observations across hardware, software, vehicle dynamics, and traffic. The public paper describes DriveWorks and lists CARLA as future work. | [Authors' manuscript](https://arxiv.org/abs/1907.01024) |
| drivefi | Bayesian selection finds critical fault and scenario combinations. Random campaigns also demonstrate recovery in the tested cases. This does not establish a universal recovery probability. | [DSN 2019 author paper](https://arxiv.org/pdf/1907.01051) |
| piazzesi | Uses numerical value replacement in LBC activations or weights and reports completion, collisions, and red-light violations in CARLA NoCrash. Published in SAFECOMP 2021, with an arXiv deposit in 2022. | [Formal publication](https://doi.org/10.1007/978-3-030-83903-1_14), [author paper](https://arxiv.org/pdf/2202.12991) |
| tgfi | Taylor-guided weight-bit selection. Includes road/weather variation and Ranger in CARLA. OpenPilot handover should not be described as autonomous recovery. | [SAFECOMP 2024 author paper](https://homa-alem.github.io/papers/SafeComp_2024.pdf) |
| tiara | Screens model vulnerability then evaluates perception faults in SCANeR closed-loop scenarios. Measures steering and lateral-motion effects. Discusses control and vehicle dynamics as potential masking stages without separately quantifying each stage's contribution. | [ACM TIOT 2026 paper](https://dl.acm.org/doi/pdf/10.1145/3758327) |
| faultgene | A 2026 preprint on LLM-assisted fault-scenario generation in CARLA-based HIL. The hardware execution study uses LLFI and NVBitFI. | [Authors' full text](https://arxiv.org/html/2610.29969v1) |

## Research gap used in the paper

Prior work already includes integrated vehicle evaluation, road and weather variation, recovery observations, and vulnerability-aware protection. The manuscript therefore does not claim that these capabilities are new by themselves. It motivates comparing model-level sensitivity with driving-risk rankings using aligned inference, control, and vehicle observations. Paired trials estimate differences conditional on the selected error and scenario distributions. Controller-input probes hold the imposed error fixed while comparing downstream responses. They do not establish absolute chip failure rates or prove that hardware protection can be relaxed.

## Search provenance and limits

The broad search covered 2016–2026 with the phrases `neural network accelerator fault tolerance` and `autonomous driving hardware fault tolerance`. Targeted title searches and primary-paper reading supplied the focused evidence above. The broad API results alone were too noisy to define the bibliography.

The raw broad-search records are in `search-results.json` and the exact API output is in `search-output.txt`. arXiv and Crossref each returned ten records before deduplication. OpenReview returned none. DBLP returned non-JSON responses, while OpenAlex and Semantic Scholar returned HTTP 429 rate-limit errors. These failures were not treated as evidence that no relevant papers exist. The selected papers were checked through publisher, author, and institutional sources.

The installed search program lacked its documented `--json` command option. The same program's function interface was used to retain abstracts and other returned fields in JSON. No abstracts or citation counts were invented when a database omitted them. Official paper titles retain their punctuation in the bibliography.
