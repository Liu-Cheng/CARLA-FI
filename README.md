# CARLA-FI

LaTeX manuscript for **CARLA-FI: A CARLA-Based Fault Injection Framework for Autonomous Driving Reliability Analysis**.

Author: Cheng Liu, North China Electric Power University (liucheng@ncepu.edu.cn).

## Manuscript

`main.tex` is the entry point for the IEEE journal draft. It includes `intro.tex`, `relatedwork.tex`, `overview.tex`, `evaluation.tex`, `discussion.tex`, `conclusion.tex`, and `acknowledge.tex`. References are maintained in `refs.bib`. The main architecture illustration is `figures/carla-fi-framework.png`, included by `architecture.tex`. The trial protocol and planned result panels remain LaTeX sources.

Section III specifies the agent adapter, injection lifetime, hardware-effect correspondence, synchronized execution, hazard and recovery predicates, and paired risk accounting. These are design and validation requirements, not a claim that the SimLingo–MRFI integration has been completed. In particular, SimLingo's BF16 tensors require a representation-preserving injection adapter before internal BF16 campaigns can be run.

The main illustration was created with built-in image generation. Its final prompt is in [research/framework-figure-prompt.txt](research/framework-figure-prompt.txt), with technical source checks and visual-reference notes in [research/framework-design-notes.md](research/framework-design-notes.md).

The evaluation section describes planned experiments. Result cells and plot panels are intentionally blank; the manuscript does not report completed measurements. `CARLA-FI.pdf` is the compiled review copy.

The related-work source checks, evaluation boundaries, and search limitations are recorded in [research/related-work-evidence.md](research/related-work-evidence.md). The two subsections cover fault tolerance in AI accelerators and models, followed by fault tolerance and resilience assessment in autonomous driving systems.

## Build

With Tectonic:

```sh
tectonic main.tex
```

Or with a standard TeX distribution:

```sh
latexmk -pdf main.tex
```

Both commands produce `main.pdf`. Update `CARLA-FI.pdf` with that output after reviewing the build. `IEEEtran.cls` is included; other packages and the `IEEEtran` bibliography style are supplied by the TeX distribution or Tectonic bundle.

The original Overleaf import is preserved in Git history at `d73126c`. Its unused `motivation.tex` and original `figures/Platform.png`, `figures/metric1.png`, and `figures/metric2.png` assets remain in the repository and are not included by the current entry point.
