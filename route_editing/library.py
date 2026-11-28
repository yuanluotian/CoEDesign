from pathlib import Path

from rdkit import Chem

from synthesis.branch import extract_branch
from synthesis.chemical_identity import canonical_smiles
from synthesis.reaction_ops import run_forward_reaction
from synthesis.route import SynthesisRoute


def _canonical(molecule):
    return canonical_smiles(molecule)


def extract_reaction_branches(route, source_name="unknown"):
    if not isinstance(route, SynthesisRoute):
        raise TypeError("Expected an existing SynthesisRoute")
    route.validate_topology(validate_atom_map=True)
    library = []
    for reaction in route.iter_rxn_nodes():
        reaction_id = reaction.get_id()
        parent_id = route.c2p.get(reaction_id)
        children_ids = route.get_children_ids(reaction_id)
        if parent_id is None or len(children_ids) != 2 or not reaction.tpl:
            continue
        if not all(route.get_node_by_id(child_id).is_mol for child_id in children_ids):
            continue
        reactants = [route.get_node_by_id(child_id).mol for child_id in children_ids]
        parent_molecule = route.get_node_by_id(parent_id).mol
        target = _canonical(parent_molecule)
        try:
            outcomes = run_forward_reaction(
                reaction.tpl, reactants, try_all_orders=True, sanitize_products=True,
                deduplicate=True, max_products=64,
            )
        except (ValueError, RuntimeError):
            continue
        if not any(_canonical(result.product) == target for result in outcomes):
            continue
        for child_id in children_ids:
            branch = extract_branch(route, child_id)
            for operation in ("extension", "replacement"):
                library.append({
                    "name": f"{Path(source_name).stem}_{reaction_id}_{child_id}_{operation}",
                    "operation": operation,
                    "route": branch.to_dict(),
                    "forward_template": reaction.tpl if operation == "extension" else None,
                    "provenance": str(source_name),
                })
    return library


def build_reaction_library(paths):
    results = []
    report = {"files_seen": 0, "valid_routes": 0, "invalid_routes": 0, "extracted_branches": 0}
    for source in sorted({str(Path(path)) for path in paths}):
        report["files_seen"] += 1
        try:
            route = SynthesisRoute.load(source)
            entries = extract_reaction_branches(route, source_name=source)
        except (ValueError, KeyError, IndexError, TypeError):
            report["invalid_routes"] += 1
            continue
        report["valid_routes"] += 1
        results.extend(entries)
    report["extracted_branches"] = len(results)
    return results, report
