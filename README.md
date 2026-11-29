# CoEDesign

**Coevolving structure, pose and synthesis route for cross-scenario drug design**

CoEDesign coordinates ligand binding-pose evolution, molecular structure modification and synthesis-route editing. Pose-correction trajectories and protein–ligand representations guide route-mediated molecular modifications, followed by alignment of the modified ligand to the refined binding pose.

## Installation

```bash
git clone https://github.com/yuanluotian/CoEDesign.git
cd CoEDesign
conda env create -f environment.yml
conda activate coedesign-diffdock
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -m ipykernel install --user --name coedesign-diffdock --display-name "Python (CoEDesign)"
```

The environment specification must be supplied separately if `environment.yml` is not present. Use Linux, Python 3.10, an NVIDIA GPU and compatible PyTorch, PyTorch Geometric and Uni-Core builds. `requirements.txt` lists the minimal dependencies only; it is not the complete GPU environment. Start Jupyter from the repository root after activating the environment and setting the library path.

### Environment verification

```bash
python - <<'PY'
import importlib
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.nn import radius, radius_graph, knn_graph
from torch_geometric.utils import scatter

for name in ('torch', 'torch_geometric', 'e3nn', 'esm', 'unicore', 'numpy',
             'scipy', 'pandas', 'rdkit', 'Bio', 'prody', 'spyrmsd', 'networkx',
             'yaml', 'tqdm', 'joblib', 'lmdb', 'matplotlib', 'IPython', 'ipykernel'):
    module = importlib.import_module(name)
    print(name, getattr(module, '__version__', 'OK'))

assert torch.cuda.is_available()
x = torch.rand(32, 3, device='cuda')
scatter(x, torch.arange(32, device='cuda') % 4, dim=0, reduce='mean')
radius(x, x, r=0.5)
radius_graph(x, r=0.5)
knn_graph(x, k=4)
torch.cuda.synchronize()
mol = Chem.AddHs(Chem.MolFromSmiles('CCO'))
assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
print('GPU:', torch.cuda.get_device_name(0))
print('Environment checks passed.')
PY
```

## Model checkpoints

Obtain the model weights and dictionaries from their respective providers or the accompanying model archive. Place the files in the following directories. Use trusted checkpoints only.

```text
checkpoints/
├── DiffDock-L/
│   ├── score_model/
│   │   ├── model_parameters.yml
│   │   └── best_ema_inference_epoch_model.pt
│   ├── .p.npy
│   ├── .score.npy
│   ├── .so3_cdf_vals4.npy
│   ├── .so3_exp_score_norms4.npy
│   ├── .so3_omegas_array4.npy
│   └── .so3_score_norms4.npy
├── ESM-2/
│   ├── esm2_t33_650M_UR50D.pt
│   ├── esm2_t33_650M_UR50D-contact-regression.pt
│   └── protein_esm/
├── Uni-Mol-Docking-V2/
│   ├── unimol_docking_v2_240517.pt
│   └── unimol_dicts/
│       ├── dict_mol.txt
│       └── dict_pkt.txt
├── RTMScore/
│   └── Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth
└── Modification-Guidance-Decoder/
    └── coedesign_guidance.pt
```

The ESM embedding cache is optional when ESM-2 weights are available. The decoder checkpoint is required for guided inference. Model weights are excluded from Git.

## Example data

The notebooks expect the following resources. Obtain the accompanying data separately if they are not included in the repository.

```text
data/demo/
├── training/
│   ├── trajectories/
│   ├── proteins/
│   └── trajectory_index.jsonl
├── inference/1a4m/
│   ├── 1a4m_protein.pdb
│   ├── 1a4m_ligand.sdf
│   └── route_0000.json
├── branch_library/
│   ├── branch_library.sqlite3
│   └── branches/
└── loader/
```

The training index must point to the corresponding trajectory directories, and the loader must provide `load_saved_trajectory`. Protein files are organized as `proteins/{pdb_id}/{pdb_id}_protein.pdb`. For larger datasets, adjust the paths in the training notebook. `inspect_trajectory_dataset.py` can construct a training index from saved trajectories.

## Training

Open [training_demo.ipynb](training_demo.ipynb), select the CoEDesign kernel and execute the cells in order. The default configuration trains the decoder on a small subset; select full mode and the full dataset for full training. DiffDock-L and Uni-Mol Docking V2 are frozen for online feature extraction in this implementation. The decoder predicts atom-level sites, actions and branch fingerprints using binary cross-entropy, cross-entropy and fingerprint MSE. Removal has no incoming branch target.

Checkpoints and metrics are written to `outputs/guidance_training/online_smoke/` or `outputs/guidance_training/online_full/`. Use `best.pt` for inference, or `last.pt` or a compatible periodic checkpoint for resumption. A checkpoint trained on the example subset is not a validated predictive model.

## Inference

Open [inference_demo.ipynb](inference_demo.ipynb) or run the following command from the repository root:

```bash
python -u run_coedesign.py \
    --protein data/demo/inference/1a4m/1a4m_protein.pdb \
    --ligand data/demo/inference/1a4m/1a4m_ligand.sdf \
    --route data/demo/inference/1a4m/route_0000.json \
    --steps 1 \
    --output outputs/inference_$(date +%Y%m%d_%H%M%S)
```

Guided inference uses the trained decoder by default. Use `--selection-mode random` for an extension/replacement workflow without trained decoder weights. The random mode is not the learned policy or a complete runtime-matched baseline experiment. Set `--steps` for iterative optimization. Each accepted step propagates the updated ligand, pose and route. Output directories contain intermediate artifacts, stage logs, `inference_summary.json`, and the final ligand and route when an edit is accepted. RTMScore is used as a pose acceptance criterion, not to rank generated candidates or measure experimental affinity.

## Implementation scope

This release provides online decoder training from saved trajectories and ligand optimization. It uses ranked guidance search, frozen Uni-Mol features and validation-loss checkpoint selection; it does not implement joint Uni-Mol fine-tuning, pair-embedding contrastive loss, full forward trajectory generation, independent round-trip Molecular Transformer verification or automatic ligand-free de novo initialization. Failed realignment stops the current run rather than resampling the entire modification. Connectivity-level reaction and route checks do not establish experimental synthetic feasibility or guarantee stereochemical correctness. The reaction-template executor may produce chemically undesirable products, including radicals; inspect generated structures before downstream evaluation. The example workflow does not by itself reproduce the reported scientific experiments.

## Third-party components

This implementation uses DiffDock-L, ESM-2, Uni-Mol Docking V2 and RTMScore. Retain the original copyright notices and applicable license terms. The corresponding upstream license documents and redistribution permissions must be verified before public distribution. Model and data resources are subject to their own licenses.

## Reference

Yuan et al. *Coevolving structure, pose and synthesis route for cross-scenario drug design*.
