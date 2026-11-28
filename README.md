# CoEDesign

CoEDesign provides a workflow for iterative ligand design through binding-pose evolution, modification guidance, synthesis-route editing and pose alignment. The repository includes online training of the modification guidance network and single- or multi-step inference on protein–ligand complexes.

## Environment

Use a Python 3.10 environment with a CUDA-compatible PyTorch installation for GPU execution. The runtime requires NumPy, SciPy, RDKit, PyYAML, PyTorch Geometric, e3nn, ProDy, fair-esm and the Uni-Mol Uni-Core framework. Additional dependencies may be needed by the included DiffDock and Uni-Mol modules and the external trajectory loader. The `requirements.txt` file lists the basic Python dependencies; it is not a complete version-locked GPU environment. Install compatible PyTorch, PyTorch Geometric and Uni-Core builds for the target CUDA environment. The notebooks also use Jupyter, pandas and matplotlib.

```bash
conda activate coedesign-diffdock
cd /data/CoEDesign
python train_guidance.py --help
python run_coedesign.py --help
```

## Data and pretrained models

The dataset, external trajectory loader, reaction branch library and pretrained model weights are not bundled. Set their locations in the notebooks or supply the corresponding CLI arguments. The checkpoint root uses the following layout:

```text
checkpoints/
  score_model/
    model_parameters.yml
    best_ema_inference_epoch_model.pt
  esm2_t33_650M_UR50D.pt
  protein_esm/                         # optional cached embeddings
  unimol_docking_v2_240517.pt
  unimol_dicts/
    dict_mol.txt
    dict_pkt.txt
  Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth
```

Use trusted checkpoints only. Uncached protein sequences require the ESM2 model. Training requires a trajectory index in JSONL format, the corresponding compact trajectory data, an external loader providing `load_saved_trajectory`, and the receptor structures. `inspect_trajectory_dataset.py` builds the index from the trajectory dataset. Inference requires a 3D ligand SDF, a receptor PDB, a compatible synthesis route and a suitable reaction branch library for extension and replacement. The branch library may be supplied as a supported JSON file or SQLite database/directory. `build_reaction_library.py --help` describes the library-building interface.

## Training

Open `training_demo.ipynb`, select the appropriate Python kernel, configure the paths and execute the cells in order. The notebook provides an initial small-sample integration check and a full-training configuration.

DiffDock-L and Uni-Mol Docking V2 are loaded once per training process, frozen in evaluation mode, and used for online feature extraction. The trainable Modification Guidance Network predicts atom-level sites, modification operations and fragment fingerprints. The training objective comprises site BCE, operation cross-entropy and fragment MSE. The index contains reverse extension and replacement targets. The three-output direction head is retained for checkpoint compatibility. The implementation does not fine-tune Uni-Mol or implement a contrastive loss.

Example full training command (adjust paths to your installation):

```bash
python -u train_guidance.py \
  --index outputs/guidance_training/trajectory_index.jsonl \
  --loader-root /data/coedesign/dataset_curation/src \
  --checkpoint-root /data/coedesign/CoEDesign/checkpoints \
  --project-root /data/CoEDesign \
  --output outputs/guidance_training/online_full \
  --epochs 20 --batch-size 4 --lr 0.0002 \
  --feature-device cuda:0 --train-device cuda:0 \
  --log-every 10 --save-every 1000 --max-checkpoints 4
```

The trainer logs JSON progress, skips unsupported oversized receptors and ESM overlength inputs, and records valid-sample metrics. Checkpoints contain model weights and training state; periodic files rotate within the configured file limit. Outputs include `best.pt`, `last.pt`, periodic `step_*.pt`, `history.json` and `test_metrics.json` when the corresponding evaluation has completed. Resume using `--resume <checkpoint>` with the same output directory, index, seed, batch size, sampling steps and sample limits. Exact mid-epoch resumption requires compatible resume metadata. CUDA operations may not be bitwise deterministic.

## Inference

Open `inference_demo.ipynb` for the 1a4m example, or use `run_coedesign.py` directly:

```bash
python run_coedesign.py \
  --protein /path/to/1a4m_protein.pdb \
  --ligand /path/to/1a4m_ligand.sdf \
  --route /path/to/1a4m_route \
  --branch-library /path/to/branch_library \
  --checkpoint-root /path/to/checkpoints \
  --guidance-checkpoint outputs/guidance_training/online_full/best.pt \
  --route-index 0 --steps 6 --device cuda:0 --seed 42 \
  --output outputs/inference_1a4m
```

Add `--check-only` to validate input resources before model execution. The CLI runs DiffDock-L, Uni-Mol and Guidance prediction, route preparation, reaction-based route editing, differential-evolution pose alignment and RTMScore in separate processes. Each accepted round propagates the ligand, aligned coordinates, synthesis route and persistent atom IDs to the next round. A run may stop early when no valid reaction is found or a previously visited molecule is generated. Previous accepted results are retained. For multi-step runs, the root output includes `inference_summary.json`, `final_ligand.sdf`, `final_route.json` and `final_atom_state.json` when available, alongside per-step artifacts and logs.

### Implementation scope

The CLI currently samples extension and replacement candidates using the `reaction_sample` strategy; it does not rank those candidates by the learned Guidance outputs. The lower-level `reaction` and `reaction_scan` modes provide prediction-directed selection. Omitting the Guidance checkpoint uses randomly initialized network weights and is not a trained-model prediction. RTMScore is reported by the CLI but is not used as an acceptance threshold. The score is not an experimental affinity measurement. Reaction-template and structure validation do not establish experimentally verified synthesizability. Standalone modules accept their own explicit input paths. The object-oriented `Step` and `CoEDesign` interfaces require real model and feature-provider inputs; de novo initialization without a ligand is not implemented, and the public CLI demonstrates ligand optimization rather than a complete patent-design pipeline.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The tests cover trajectory features, model interfaces, reaction edits, atom identities, alignment, checkpoint resumption and workflow orchestration. Synthetic fixtures and mock model calls are confined to testing and do not establish GPU execution or scientific performance. Tests requiring external example artifacts are skipped when those artifacts are unavailable.

## Third-party components

This repository includes DiffDock and Uni-Mol source modules and an RTMScore implementation. Their upstream attribution and applicable license terms must be retained and verified before redistribution. The original archive does not include the corresponding license documents; obtain the applicable notices and license texts from the upstream sources before public release.
