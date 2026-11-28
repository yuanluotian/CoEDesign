from rdkit import Chem


def without_stereochemistry(molecule):
    if not isinstance(molecule, Chem.Mol):
        raise TypeError("Expected an RDKit molecule")
    result = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(result)
    return result


def canonical_smiles(molecule, *, clear_atom_maps=True):
    if isinstance(molecule, str):
        result = Chem.MolFromSmiles(molecule)
        if result is None:
            raise ValueError("Invalid molecular SMILES")
    else:
        result = without_stereochemistry(molecule)
    Chem.RemoveStereochemistry(result)
    if clear_atom_maps:
        for atom in result.GetAtoms():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(result, canonical=True, isomericSmiles=True)


def same_chemistry(left, right):
    return canonical_smiles(left) == canonical_smiles(right)


def normalize_route(route):
    for node in route.iter_mol_nodes():
        if node.mol is not None:
            Chem.RemoveStereochemistry(node.mol)
            node.smi = canonical_smiles(node.mol)
    route.processed_smiles = canonical_smiles(route.get_root_mol())
    route.refresh_metadata()
    return route
