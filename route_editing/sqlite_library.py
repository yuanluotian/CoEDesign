import json
import random
import sqlite3

import numpy as np
from pathlib import Path
from contextlib import closing

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdChemReactions

from synthesis.route import SynthesisRoute
from synthesis.chemical_identity import canonical_smiles, normalize_route


REQUIRED_COLUMNS = {
    "branch_uid", "canonical_root_smiles", "branch_file", "save_status",
    "n_nodes", "reaction_steps", "is_leaf_only", "n_occurrences",
}


def resolve_library_database(path):
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        source = source / "branch_library.sqlite3"
    if not source.is_file():
        raise FileNotFoundError(f"Branch library SQLite file does not exist: {source}")
    return source


def route_payload(payload):
    if isinstance(payload, dict) and {"nodes", "root_index", "p2c", "c2p"}.issubset(payload):
        return payload
    if isinstance(payload, dict):
        for field in ("route", "branch_route", "synthesis_route", "data"):
            value = payload.get(field)
            if isinstance(value, dict):
                return route_payload(value)
    raise ValueError("Branch JSON does not contain a serialized SynthesisRoute")


def forward_templates(route):
    templates = set()
    for node in route.iter_rxn_nodes():
        template = getattr(node, "tpl", None)
        if not isinstance(template, str) or not template.strip():
            continue
        try:
            reaction = rdChemReactions.ReactionFromSmarts(template)
            if reaction is not None and reaction.GetNumReactantTemplates() == 2 and reaction.GetNumProductTemplates() >= 1:
                templates.add(template)
        except (ValueError, RuntimeError):
            continue
    return sorted(templates)


def _select_random_rows(cursor, sample_size, seed):
    rng = random.Random(seed)
    sample = []
    count = 0
    for row in cursor:
        count += 1
        if len(sample) < sample_size:
            sample.append(dict(row))
        else:
            index = rng.randrange(count)
            if index < sample_size:
                sample[index] = dict(row)
    rng.shuffle(sample)
    return sample, count


def _leaf_molecules(route):
    return [Chem.Mol(node.mol) for node in route.iter_mol_nodes() if node.is_leaf and node.get_id() != route.get_root_id()]


def _matches_template_role(molecule, templates):
    for template in templates:
        try:
            reaction = rdChemReactions.ReactionFromSmarts(template)
            if any(molecule.HasSubstructMatch(reaction.GetReactantTemplate(i), useChirality=False) for i in range(2)):
                return True
        except (ValueError, RuntimeError):
            continue
    return False


def sample_branch_library(path, source_route, *, seed=42, pool_size=4096, max_branches=32, max_reaction_steps=3, fragment_vector=None):
    database = resolve_library_database(path)
    if pool_size < 1 or max_branches < 1 or max_reaction_steps < 0:
        raise ValueError("Invalid SQLite library sampling parameters")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(selected_branches)")}
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Invalid selected_branches SQLite schema: missing {sorted(missing)}")
        rows, total = _select_random_rows(
            connection.execute(
                "SELECT branch_uid, canonical_root_smiles, branch_file, save_status, "
                "n_nodes, reaction_steps, is_leaf_only, n_occurrences "
                "FROM selected_branches "
                "WHERE save_status = 'saved' AND branch_file IS NOT NULL AND reaction_steps <= ?",
                (max_reaction_steps,),
            ),
            pool_size,
            seed,
        )
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    leaf_molecules = _leaf_molecules(source_route)
    leaf_smiles = {canonical_smiles(mol) for mol in leaf_molecules}
    leaf_fingerprints = [generator.GetFingerprint(molecule) for molecule in leaf_molecules]
    source_templates = forward_templates(source_route)
    source_smiles = canonical_smiles(source_route.get_root_mol())
    prediction = None if fragment_vector is None else np.asarray(fragment_vector, dtype=np.float64).reshape(-1)
    if prediction is not None and (prediction.shape != (2048,) or not np.isfinite(prediction).all()):
        raise ValueError("Expected 2048 finite fingerprint predictions")
    ranked = []
    invalid_smiles = 0
    for row in rows:
        mol = Chem.MolFromSmiles(str(row["canonical_root_smiles"]))
        if mol is None:
            invalid_smiles += 1
            continue
        canonical = canonical_smiles(mol)
        if canonical == source_smiles or canonical in leaf_smiles:
            continue
        fingerprint = generator.GetFingerprint(mol)
        similarity = max((DataStructs.TanimotoSimilarity(fingerprint, target) for target in leaf_fingerprints), default=0.0)
        if prediction is not None:
            similarity = -float(np.mean((prediction - np.asarray(fingerprint, dtype=np.float64)) ** 2))
        reactant_match = _matches_template_role(mol, source_templates) if prediction is None else False
        ranked.append((reactant_match, similarity, int(row["n_occurrences"]), row["branch_uid"], row))
    ranked.sort(key=lambda item: (-int(item[0]), -item[1], -item[2], item[3]))
    complex_quota = max(1, max_branches // 3)
    complex_rows = [item for item in ranked if int(item[4]["reaction_steps"]) > 0][:complex_quota] if prediction is None else []
    complex_ids = {item[3] for item in complex_rows}
    ranked = complex_rows + [item for item in ranked if item[3] not in complex_ids]
    root = database.parent.resolve()
    loaded = []
    errors = []
    desired = max_branches
    for role_match, similarity, count, uid, row in ranked:
        if len(loaded) >= desired:
            break
        try:
            relative = Path(row["branch_file"])
            if relative.is_absolute():
                raise ValueError("Absolute branch_file paths are forbidden")
            full = (root / relative).resolve()
            if not full.is_relative_to(root):
                raise ValueError("branch_file escapes branch library directory")
            payload = json.loads(full.read_text(encoding="utf-8"))
            route = normalize_route(SynthesisRoute.from_dict(route_payload(payload)))
            route.validate_topology(validate_atom_map=True)
            actual_smiles = canonical_smiles(route.get_root_mol())
            expected_smiles = canonical_smiles(str(row["canonical_root_smiles"]))
            if actual_smiles != expected_smiles:
                raise ValueError("SQLite root SMILES and branch JSON root do not match")
            loaded.append((row, route, similarity))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            if len(errors) < 10:
                errors.append({"branch_uid": uid, "error": f"{type(error).__name__}: {error}"})
    entries = []
    for row, route, similarity in loaded:
        base = {
            "name": str(row["branch_uid"]),
            "route": route.to_dict(),
            "provenance": f"{database}:{row['branch_file']}",
            "root_smiles": str(row["canonical_root_smiles"]),
            "sampling_similarity": float(similarity),
            "sampling_metric": "negative_fingerprint_mse" if prediction is not None else "leaf_tanimoto",
        }
        entries.append({**base, "operation": "replacement"})
        templates = list(dict.fromkeys(source_templates + forward_templates(route)))
        for template in templates[:3]:
            entries.append({**base, "operation": "extension", "forward_template": template,
                            "name": f"{row['branch_uid']}:extension:{templates.index(template)}"})
    report = {
        "database": str(database),
        "total_eligible_rows": total,
        "sampled_rows": len(rows),
        "ranking": "predicted_fingerprint_mse" if prediction is not None else "source_leaf_similarity",
        "loaded_branches": len(loaded),
        "candidate_records": len(entries),
        "replacement_candidates": sum(item["operation"] == "replacement" for item in entries),
        "extension_candidates": sum(item["operation"] == "extension" for item in entries),
        "source_forward_templates": len(source_templates),
        "invalid_root_smiles": invalid_smiles,
        "load_errors": errors,
        "seed": seed,
    }
    return entries, report
