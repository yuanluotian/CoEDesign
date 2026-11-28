from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Iterable, List, Sequence, Tuple

from .chemical_identity import without_stereochemistry

from rdkit import Chem
from rdkit.Chem import rdChemReactions


@dataclass
class ForwardReactionOutcome:
    """
    One chemically valid, deduplicated forward-reaction product.

    Attributes
    ----------
    product
        RDKit product molecule.

    product_smiles
        Canonical isomeric SMILES used for deterministic deduplication.

    reactant_order
        Mapping from the ordered tuple passed to RDKit RunReactants() back to
        the caller's original reactant indices.

        Example:
            reactant_order == (1, 0)

        means template reactant slot 0 received caller reactant 1 and template
        reactant slot 1 received caller reactant 0.

    atom_origins
        product_atom_idx -> (caller_reactant_idx, reactant_atom_idx)

        RDKit propagates `react_idx` and `react_atom_idx` onto product atoms
        originating from input reactants. We normalize the former back to the
        caller's original reactant indexing through `reactant_order`.

        Product atoms without a recoverable reactant origin are omitted.
    """

    product: Chem.Mol
    product_smiles: str
    reactant_order: Tuple[int, ...]
    atom_origins: Dict[int, Tuple[int, int]]


def parse_forward_template(
    template: str,
) -> rdChemReactions.ChemicalReaction:
    """
    Parse and initialize one forward reaction SMARTS template.
    """

    if not isinstance(template, str) or ">>" not in template:
        raise ValueError(
            "Reaction template must be a SMARTS string containing '>>'."
        )

    rxn = rdChemReactions.ReactionFromSmarts(
        template
    )

    if rxn is None:
        raise ValueError(
            f"Failed to parse reaction SMARTS: {template}"
        )

    for pattern in list(rxn.GetReactants()) + list(rxn.GetProducts()):
        Chem.RemoveStereochemistry(pattern)

    rdChemReactions.ChemicalReaction.Initialize(
        rxn
    )

    if rxn.GetNumReactantTemplates() < 1:
        raise ValueError(
            "Reaction template has no reactant templates."
        )

    if rxn.GetNumProductTemplates() < 1:
        raise ValueError(
            "Reaction template has no product templates."
        )

    return rxn


def inspect_forward_template(
    template: str,
) -> dict:
    """
    Return lightweight structural information about a reaction template.
    """

    rxn = parse_forward_template(
        template
    )

    reactant_maps = []
    product_maps = []

    for mol in rxn.GetReactants():
        reactant_maps.extend(
            atom.GetAtomMapNum()
            for atom in mol.GetAtoms()
            if atom.GetAtomMapNum() > 0
        )

    for mol in rxn.GetProducts():
        product_maps.extend(
            atom.GetAtomMapNum()
            for atom in mol.GetAtoms()
            if atom.GetAtomMapNum() > 0
        )

    return {
        "n_reactants":
            int(
                rxn.GetNumReactantTemplates()
            ),

        "n_products":
            int(
                rxn.GetNumProductTemplates()
            ),

        "reactant_atom_maps":
            tuple(
                sorted(
                    set(
                        int(x)
                        for x in reactant_maps
                    )
                )
            ),

        "product_atom_maps":
            tuple(
                sorted(
                    set(
                        int(x)
                        for x in product_maps
                    )
                )
            ),
    }


def _recover_product_atom_origins(
    product: Chem.Mol,
    reactant_order: Sequence[int],
) -> Dict[int, Tuple[int, int]]:
    """
    Recover product-atom provenance from RDKit reaction output properties.

    RDKit product atoms originating from reactants normally carry:
        - react_idx
        - react_atom_idx

    `react_idx` refers to the ordered reactant tuple supplied to RunReactants.
    We map it back to the caller's original reactant indexing.
    """

    origins: Dict[
        int,
        Tuple[int, int],
    ] = {}

    for atom in product.GetAtoms():

        if (
            not atom.HasProp(
                "react_idx"
            )
            or not atom.HasProp(
                "react_atom_idx"
            )
        ):
            continue

        ordered_reactant_idx = int(
            atom.GetProp(
                "react_idx"
            )
        )

        reactant_atom_idx = int(
            atom.GetProp(
                "react_atom_idx"
            )
        )

        if not (
            0
            <= ordered_reactant_idx
            < len(reactant_order)
        ):
            continue

        caller_reactant_idx = int(
            reactant_order[
                ordered_reactant_idx
            ]
        )

        origins[
            atom.GetIdx()
        ] = (
            caller_reactant_idx,
            reactant_atom_idx,
        )

    return origins


def _candidate_orders(
    n_reactants: int,
    try_all_orders: bool,
) -> Iterable[Tuple[int, ...]]:
    """
    Deterministic reactant-order enumeration.
    """

    base = tuple(
        range(
            n_reactants
        )
    )

    if (
        not try_all_orders
        or n_reactants <= 1
    ):
        yield base
        return

    # Current route data are overwhelmingly unary/binary. Keep a guard to
    # avoid accidental factorial explosion for unexpected templates.
    if n_reactants > 3:
        raise ValueError(
            "try_all_orders=True is limited to <=3 reactants; "
            f"got {n_reactants}."
        )

    yield from permutations(
        base
    )


def run_forward_reaction(
    template: str,
    reactant_mols: Sequence[Chem.Mol],
    *,
    try_all_orders: bool = True,
    sanitize_products: bool = True,
    deduplicate: bool = True,
    max_products: int | None = None,
) -> List[ForwardReactionOutcome]:
    """
    Execute one forward reaction template against input reactants.

    This function performs CHEMISTRY EXECUTION ONLY.

    It does not assign or modify:
        - MOL_INK
        - ROUTE_INK
        - ORIG_ATOM_IDX
        - route graph topology
        - broken_bond

    Atom provenance is exposed through `ForwardReactionOutcome.atom_origins`
    so the route-editing layer can later perform explicit identity handling.
    """

    rxn = parse_forward_template(
        template
    )

    n_required = int(
        rxn.GetNumReactantTemplates()
    )

    if len(reactant_mols) != n_required:
        raise ValueError(
            "Reactant count does not match template: "
            f"expected {n_required}, got {len(reactant_mols)}."
        )

    reactants = []

    for i, mol in enumerate(
        reactant_mols
    ):

        if mol is None:
            raise ValueError(
                f"Reactant {i} is None."
            )

        reactants.append(without_stereochemistry(mol))

    outcomes: List[
        ForwardReactionOutcome
    ] = []

    seen_smiles = set()

    for reactant_order in _candidate_orders(
        n_required,
        try_all_orders,
    ):

        ordered_reactants = tuple(
            reactants[i]
            for i in reactant_order
        )

        try:
            raw_outcomes = (
                rxn.RunReactants(
                    ordered_reactants
                )
            )

        except Exception:
            # A reactant ordering that does not match the SMARTS should not
            # prevent trying the remaining deterministic permutations.
            continue

        for product_tuple in (
            raw_outcomes
        ):

            # A forward SMARTS may contain multiple product templates,
            # e.g. the desired synthetic product plus a leaving-group or
            # salt product. SynthesisRoute still stores one product MolNode,
            # so expose EACH product component as an independent candidate.
            #
            # The route-editing layer will identify the chemically relevant
            # component using reaction-center / cross-reactant lineage.
            for product_raw in product_tuple:

                product = Chem.Mol(
                    product_raw
                )

                Chem.RemoveStereochemistry(product)

                if sanitize_products:
                    try:
                        Chem.SanitizeMol(
                            product
                        )
                    except Exception:
                        continue

                try:
                    product_smiles = (
                        Chem.MolToSmiles(
                            product,
                            canonical=True,
                            isomericSmiles=True,
                        )
                    )

                except Exception:
                    continue

                atom_origins = (
                    _recover_product_atom_origins(
                        product,
                        reactant_order,
                    )
                )

                # Product chemistry alone is not enough for route editing:
                # the same product can arise from different matched atoms.
                # Preserve provenance-distinct outcomes because ROUTE_INK
                # propagation and reaction-center anchoring depend on it.
                dedup_key = (
                    product_smiles,
                    tuple(
                        sorted(
                            (
                                int(product_atom_idx),
                                int(origin[0]),
                                int(origin[1]),
                            )
                            for product_atom_idx, origin
                            in atom_origins.items()
                        )
                    ),
                )

                if (
                    deduplicate
                    and dedup_key
                    in seen_smiles
                ):
                    continue

                outcomes.append(
                    ForwardReactionOutcome(
                        product=product,
                        product_smiles=(
                            product_smiles
                        ),
                        reactant_order=tuple(
                            int(x)
                            for x in reactant_order
                        ),
                        atom_origins=(
                            atom_origins
                        ),
                    )
                )

                seen_smiles.add(
                    dedup_key
                )

                if (
                    max_products is not None
                    and len(outcomes)
                    >= int(max_products)
                ):
                    return outcomes

    return outcomes


__all__ = [
    "ForwardReactionOutcome",
    "parse_forward_template",
    "inspect_forward_template",
    "run_forward_reaction",
]
