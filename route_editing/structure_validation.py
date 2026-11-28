from rdkit import Chem

from synthesis.chemical_identity import canonical_smiles


def validate_product_structure(molecule, expected_smiles):
    if not isinstance(molecule, Chem.Mol):
        raise TypeError("The edited product must be an RDKit molecule")
    if not expected_smiles:
        raise ValueError("Expected product SMILES is missing")
    observed = canonical_smiles(molecule)
    expected = canonical_smiles(str(expected_smiles))
    if observed != expected:
        raise ValueError(
            "Edited ligand SDF has different connectivity from the synthesis route product: "
            f"expected={expected}; observed={observed}"
        )
    return {
        "status": "connectivity_match",
        "expected_smiles": expected,
        "observed_smiles": observed,
        "stereochemistry_considered": False,
    }
