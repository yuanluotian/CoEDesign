from pathlib import Path
from esm import FastaBatchedDataset, pretrained
import torch
import sys

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # parser.add_argument("--device", type=int, default=0) # 0
    parser.add_argument("--esm-checkpoint", type=str) # "/home/luotian/DiffDock-main/workdir/esm2_t33_650M_UR50D.pt"
    parser.add_argument("--protein-file", type=str) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument("--diffdock-dir", type=str) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument(
        "--output-dir",
        default="checkpoints/protein_esm"
    )
    opt = parser.parse_args()

    sys.path.append(opt.diffdock_dir)

    from inference_utils import get_sequences, compute_ESM_embeddings


    model_location = opt.esm_checkpoint
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = pretrained.load_model_and_alphabet(model_location)
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()

    protein_files = [opt.protein_file]
    protein_sequences = [None]

    protein_sequences = get_sequences(protein_files, protein_sequences)

    labels, sequences = [], []
    for i in range(len(protein_sequences)):
        s = protein_sequences[i].split(':')
        sequences.extend(s)
        labels.extend([protein_files[i] + '_chain_' + str(j) for j in range(len(s))])

    lm_embeddings = compute_ESM_embeddings(model, alphabet, labels, sequences)

    tgt_lm_embeddings = []

    for i in range(len(protein_sequences)):
        s = protein_sequences[i].split(':')
        tgt_lm_embeddings.append([lm_embeddings[f'{protein_files[i]}_chain_{j}'] for j in range(len(s))])

    for i in range(len(protein_sequences)):
        embeds = tgt_lm_embeddings[i]
        # protein_files[i].replace(".pdb", "esm_embeds.pt")
        out = Path(opt.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            embeds,
            out / f"{Path(protein_files[i]).stem}_esm_embeds.pt"
        )

# print(tgt_lm_embeddings[0][0].device)