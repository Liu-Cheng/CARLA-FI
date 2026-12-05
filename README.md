# CARLA-FI

LaTeX manuscript for **CARLA-FI: A CARLA-Based Fault Injection Framework for Autonomous Driving Reliability Analysis**.

Author: Cheng Liu, North China Electric Power University (liucheng@ncepu.edu.cn).

## Manuscript

`main.tex` is the entry point for the IEEE journal draft. It includes `intro.tex`, `relatedwork.tex`, `overview.tex`, `evaluation.tex`, `discussion.tex`, `conclusion.tex`, and `acknowledge.tex`. References are maintained in `refs.bib`; the framework diagrams and planned result panels are LaTeX sources.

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

The original Overleaf import is preserved in Git history at `d73126c`. Its unused `motivation.tex` and `figures/` assets remain in the repository and are not included by the current entry point.
