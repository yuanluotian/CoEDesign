import argparse
import json
from pathlib import Path

from rdkit import Chem

from models.rtmscore import RTMScoreScorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--protein', required=True)
    parser.add_argument('--ligand', required=True, nargs='+')
    parser.add_argument('--reference-ligand')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--pocket-cutoff', type=float, default=10.0)
    parser.add_argument('--distance-threshold', type=float, default=5.0)
    parser.add_argument('--output', default='outputs/rtmscore/scores.json')
    args = parser.parse_args()
    scorer = RTMScoreScorer(
        checkpoint_path=args.checkpoint,
        device=args.device,
        pocket_cutoff=args.pocket_cutoff,
        dist_threshold=args.distance_threshold,
        reference_ligand=args.reference_ligand,
    )
    scores = []
    for ligand in args.ligand:
        molecule = Chem.MolFromMolFile(ligand, removeHs=True)
        if molecule is None:
            raise ValueError(f'Unable to load ligand SDF: {ligand}')
        scores.append({'path': str(Path(ligand).resolve()), 'score': scorer(args.protein, molecule)})
    scores.sort(key=lambda x: x['score'], reverse=True)
    report = {
        'model': 'RTMScore',
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'distance_threshold': args.distance_threshold,
        'pocket_cutoff': args.pocket_cutoff,
        'ranking': scores,
        'best_pose': scores[0]['path'],
        'best_score': scores[0]['score'],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
