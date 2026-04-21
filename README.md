# CoEDesign

CoEDesign is a co-evolution framework for structure-aware molecular optimization. It integrates retrosynthetic route editing, docking-based pose generation, interaction scoring, and surrogate-guided selection into a unified iterative optimization pipeline. The framework is designed to jointly evolve molecular structures and their candidate binding poses under a synthesis-aware search process.

## Overview

The core idea of CoEDesign is to start from reference molecules and iteratively optimize them through a multi-step loop. At each step, the framework predicts editable sites and editing directions, performs retrosynthetic route editing to generate candidate target molecules, evaluates these candidates with docking and scoring modules, and selects promising molecules for the next round of evolution. A surrogate model is continuously updated to improve search efficiency during later optimization stages.

The current implementation includes the following major components:

- retrosynthesis module for route generation and route editing
- docking module for generating ligand poses against a target protein
- scoring module for evaluating docked ligand-protein complexes
- surrogate models for prioritizing candidates during selection
- optional DiffDock-based conformation diffusion for pose refinement

## Repository Structure

```text
CoEDesign/
├── README.md
├── retro/
├── utils/
├── diffdock/
├── VINA/
├── DTI/
├── checkpoints/
├── data/
├── scripts/
├── configs/
├── outputs/
└── notebooks/
