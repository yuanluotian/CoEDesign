# CoEDesign

**Coevolving structure, pose and synthesis route for cross-scenario drug design**

CoEDesign is a diffusion-based framework for iterative ligand design that coordinates binding poses, molecular structures and synthesis routes. Pose-correction trajectories and protein–ligand representations guide structural modifications, which are executed through synthesis-route editing. The modified ligand is then aligned to the refined binding pose for the next design step.

This repository provides the implementation of the modification guidance network, online training and inference across different scenarios.

## Getting started

| Workflow | Notebook | Description |
| --- | --- | --- |
| Training | [training_demo.ipynb](training_demo.ipynb) | Prepare training indices, train the modification guidance network, resume training and inspect training metrics. |
| Inference | [inference_demo.ipynb](inference_demo.ipynb) | Run single- or multi-step ligand optimization and *de novo* ligand design. |

## 1. Installation

Clone the repository:

```bash
git clone https://github.com/yuanluotian/CoEDesign.git
cd CoEDesign
```

A Linux environment with Python 3.10 and a CUDA-compatible NVIDIA GPU is recommended for model execution.

### Conda environment

If the environment specification (`environment.yml`) is provided, create the environment with:

```bash
conda env create -f environment.yml
conda activate coedesign-diffdock
```

Otherwise, create a Python environment and install the runtime dependencies:

```bash
conda create -n coedesign-diffdock python=3.10 -y
conda activate coedesign-diffdock
```

The runtime depends on PyTorch, PyTorch Geometric, e3nn, RDKit, NumPy, SciPy, PyYAML, ProDy, fair-esm and Uni-Core. Install mutually compatible PyTorch, PyTorch Geometric and Uni-Core builds for your CUDA environment. The included DiffDock and Uni-Mol modules and the external trajectory loader may require additional dependencies. `requirements.txt` lists only basic dependencies and is not a complete GPU environment specification.

Install the notebook utilities and register the kernel:

```bash
python -m pip install jupyterlab ipykernel pandas matplotlib
python -m ipykernel install --user --name coedesign-diffdock --display-name "Python (CoEDesign)"
```

### Environment verification

After activating the Conda environment, run the following command
to verify the required dependencies and runtime compatibility.

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

python - <<'PY'
import importlib
import sys

packages = [
    "torch", "torch_geometric", "e3nn", "esm", "unicore",
    "numpy", "scipy", "pandas", "rdkit", "Bio", "prody",
    "spyrmsd", "networkx", "yaml", "tqdm", "joblib",
    "lmdb", "matplotlib", "IPython", "ipykernel"
]

failed = []

print("Python:", sys.version.split()[0])
print("\nDependency verification:")

for name in packages:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "")
        print(f"[OK] {name} {version}")
    except Exception as e:
        failed.append(name)
        print(f"[FAILED] {name}: {e}")

print("\nRuntime verification:")

try:
    import torch

    assert torch.cuda.is_available(), "CUDA is unavailable"

    x = torch.rand(32, 32, device="cuda")
    y = x @ x
    torch.cuda.synchronize()

    print("[OK] CUDA:", torch.version.cuda)
    print("[OK] GPU:", torch.cuda.get_device_name(0))
    print("[OK] CUDA computation")
except Exception as e:
    failed.append("CUDA")
    print(f"[FAILED] CUDA: {e}")

try:
    import torch
    from torch_geometric.nn import radius, radius_graph, knn_graph
    from torch_geometric.utils import scatter

    x = torch.rand(32, 3, device="cuda")
    batch = torch.zeros(32, dtype=torch.long, device="cuda")
    index = torch.arange(32, device="cuda") % 4

    scatter(x, index, dim=0, reduce="sum")
    scatter(x, index, dim=0, reduce="mean")
    radius(x, x, r=0.5, batch_x=batch, batch_y=batch)
    radius_graph(x, r=0.5, batch=batch)
    knn_graph(x, k=4, batch=batch)

    torch.cuda.synchronize()

    print("[OK] PyTorch Geometric scatter")
    print("[OK] PyTorch Geometric neighborhood operations")
except Exception as e:
    failed.append("PyTorch Geometric runtime")
    print(f"[FAILED] PyTorch Geometric runtime: {e}")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0

    print("[OK] RDKit conformer generation")
except Exception as e:
    failed.append("RDKit runtime")
    print(f"[FAILED] RDKit runtime: {e}")

try:
    from unicore.data import Dictionary
    from unicore.modules import LayerNorm, TransformerEncoderLayer

    print("[OK] Uni-Core components")
except Exception as e:
    failed.append("Uni-Core runtime")
    print(f"[FAILED] Uni-Core runtime: {e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.canvas.draw()
    plt.close(fig)

    print("[OK] Matplotlib rendering")
except Exception as e:
    failed.append("Matplotlib runtime")
    print(f"[FAILED] Matplotlib runtime: {e}")

if failed:
    print("\nFailed checks:", ", ".join(failed))
    sys.exit(1)

print("\nAll environment checks passed.")
PY
```

Once the environment is verified, proceed to the
[training notebook](training_demo.ipynb) or
[inference notebook](inference_demo.ipynb).

## 2. Model checkpoints and data

### Pretrained models

Download the required pretrained weights and dictionaries separately and organize them under a common checkpoint directory:

```text
checkpoints/
├── score_model/
│   ├── model_parameters.yml
│   └── best_ema_inference_epoch_model.pt
├── esm2_t33_650M_UR50D.pt
├── protein_esm/
├── unimol_docking_v2_240517.pt
├── unimol_dicts/
│   ├── dict_mol.txt
│   └── dict_pkt.txt
└── Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth
```

The directory contains resources for DiffDock-L, ESM2, Uni-Mol Docking V2 and RTMScore. `protein_esm/` is an optional embedding cache; ESM2 weights are required for uncached protein sequences. Use checkpoints from trusted sources.

Set `CHECKPOINT_ROOT` in the notebook configuration cell to the actual checkpoint directory. The CoEDesign modification guidance checkpoint is configured separately as `GUIDANCE_CHECKPOINT` in the inference notebook.

### Training and inference data

The training trajectories, external trajectory loader, receptor structures, reaction branch library and model checkpoints are not bundled with the source code.

- **Training:** compact trajectory data, a JSONL training index, the corresponding receptor PDB files and an external loader providing `load_saved_trajectory`. The training notebook can build the index from the trajectory data using `inspect_trajectory_dataset.py`.
- **Inference:** a receptor PDB file, an initial ligand SDF with a 3D conformer, a compatible synthesis route and a reaction branch library (supported JSON or SQLite format), together with a trained guidance checkpoint.

Configure `CURATION_ROOT`, `PDBBIND_ROOT` and other resource paths in the relevant notebook. The default absolute paths are examples from the original computing environment and must be adapted to your installation. See `build_reaction_library.py --help` for the branch-library construction interface.

## 3. Training

Launch JupyterLab from the repository root:

```bash
conda activate coedesign-diffdock
jupyter lab
```

Open **[training_demo.ipynb](training_demo.ipynb)** and select the `Python (CoEDesign)` kernel.

1. Set the checkpoint, trajectory, loader, protein and output paths in the configuration cell.
2. Use `MODE = 'smoke'` for an initial small-sample runtime check, or `MODE = 'full'` for full training.
3. Set `BUILD_INDEX = True` and provide `DATASET_ROOT` if a training index needs to be generated. Otherwise, use an existing index.
4. Run the notebook cells in order to train the network and inspect the losses and metrics.

DiffDock-L and Uni-Mol Docking V2 provide online features. The modification guidance network learns to predict atom-level editing sites, modification actions and incoming branch fingerprints. The current trainer uses frozen pretrained encoders and site, action and fingerprint losses.

The full-training configuration writes checkpoints to `outputs/guidance_training/online_full/` by default:

```text
outputs/guidance_training/online_full/
├── best.pt
├── last.pt
├── step_*.pt
├── history.json
└── test_metrics.json
```

Set `RESUME` to an existing checkpoint to resume training with the original data and training configuration. A checkpoint produced by the smoke-test configuration is intended for interface testing, not predictive evaluation.

## 4. Inference

Open **[inference_demo.ipynb](inference_demo.ipynb)** using the same environment. The notebook includes a configurable example based on the PDB complex `1a4m`.

1. Set `PROTEIN`, `LIGAND`, `ROUTE`, `BRANCH_LIBRARY`, `CHECKPOINT_ROOT` and `GUIDANCE_CHECKPOINT`.
2. Set `STEPS = 1` for single-step optimization or increase it for iterative optimization (default: 6).
3. Run the resource checks, execute inference and inspect the molecular structures and per-step results.

The default guided workflow performs pose correction, modification guidance prediction, synthesis-route editing, pose alignment and RTMScore validation. Accepted states are propagated to the next step. If no valid edit or acceptable pose is found, the run may stop early while retaining previously accepted states.

The default guidance checkpoint is `outputs/guidance_training/online_full/best.pt`, matching the full-training notebook. Set it to a suitable trained checkpoint if using pretrained CoEDesign parameters.

The output directory contains `inference_summary.json`, per-step artifacts and logs, and final accepted ligand and route files (`final_ligand.sdf`, `final_route.json`) when available. Multi-step runs also export atom identities in `final_atom_state.json`.

## 5. Command-line interfaces and tests

Both notebooks use the same command-line entry points available for scripted runs:

```bash
python train_guidance.py --help
python run_coedesign.py --help
```

Run the repository's unit and integration tests with:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Tests requiring external resources may be skipped when those resources are unavailable.

## Implementation scope

The current implementation supports guidance-driven ligand optimization and online training from existing forward trajectories. It does not include standalone forward-trajectory generation, Uni-Mol fine-tuning, pair-embedding contrastive training, round-trip Molecular Transformer verification or automatic ligand-free de novo initialization. Guided inference uses ranked candidate search; the optional random selection mode is an extension/replacement sampling control. Failed pose validation triggers realignment and may terminate the run, rather than resampling the entire modification. RTMScore and reaction-template validation are computational checks, not experimental measurements of binding affinity or synthesis feasibility.

## Reference and acknowledgements

Luotian Yuan, Kevin Chun Chan, Shanzhuo Zhang, Xiaonan Zhang, Yi Yang, Xiaomin Fang, Ying Wei and Fei Wu. *Coevolving structure, pose and synthesis route for cross-scenario drug design*.

CoEDesign builds on [DiffDock](https://github.com/gcorso/DiffDock), [Uni-Mol](https://github.com/dptech-corp/Uni-Mol) and RTMScore. The corresponding upstream publications, license terms and attribution notices apply to their respective components.
