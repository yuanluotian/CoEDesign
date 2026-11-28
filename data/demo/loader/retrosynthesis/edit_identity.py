from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from rdkit import Chem

from .reaction_ops import ForwardReactionOutcome
from .route import (
    MOL_INK,
    ORIG_ATOM_IDX,
    ROUTE_INK,
    TMP_ROUTE_INDEX,
    clear_atom_prop,
    get_atom_int_prop,
    set_atom_prop,
)


# RDKit runtime properties produced by ChemicalReaction.RunReactants().
# They are useful during reaction execution but should not become persistent
# SynthesisRoute atom metadata.
_REACTION_RUNTIME_ATOM_PROPS = (
    "old_mapno",
    "react_atom_idx",
    "react_idx",
    "_ReactionDegreeChanged",
)



class AtomLineageError(ValueError):
    """
    Raised when RDKit reaction provenance would transfer one persistent
    ROUTE_INK between atoms of different chemical elements.

    Such an outcome cannot represent the same physical atom and must not be
    retained as a route-edit lineage.
    """
    pass


@dataclass(frozen=True)
class ProductIdentityResult:
    """
    Product molecule after explicit route-identity assignment.

    product
        A copy of the reaction product with fresh MOL_INK values and
        propagated/new ROUTE_INK values.

    product_atom_origins
        product_atom_idx -> (caller_reactant_idx, reactant_atom_idx).

    introduced_product_atoms
        Product atom indices for which RDKit exposed no reactant origin.
        These atoms receive newly allocated ROUTE_INK values.

    next_route_ink
        First unused ROUTE_INK after any newly allocated identities.
    """

    product: Chem.Mol
    product_atom_origins: Dict[int, Tuple[int, int]]
    introduced_product_atoms: Tuple[int, ...]
    next_route_ink: int


def collect_route_inks_from_mols(
    mols: Sequence[Chem.Mol],
) -> Tuple[int, ...]:
    """
    Collect unique ROUTE_INK values from molecule atoms.
    """

    values = []

    for mol_idx, mol in enumerate(mols):
        if mol is None:
            raise ValueError(
                f"Molecule {mol_idx} is None."
            )

        for atom in mol.GetAtoms():
            route_ink = get_atom_int_prop(
                atom,
                ROUTE_INK,
            )

            if route_ink is None:
                raise ValueError(
                    "Reactant atom is missing ROUTE_INK: "
                    f"mol={mol_idx}, atom={atom.GetIdx()}."
                )

            route_ink = int(route_ink)

            if route_ink not in values:
                values.append(route_ink)

    return tuple(values)


def _normalize_route_ink_overrides(
    n_reactants: int,
    route_ink_overrides: Optional[
        Sequence[
            Optional[
                Mapping[int, int]
            ]
        ]
    ],
) -> Tuple[Mapping[int, int], ...]:
    """
    Normalize per-reactant partial ROUTE_INK remapping dictionaries.

    Missing entries mean identity mapping.
    """

    if route_ink_overrides is None:
        return tuple(
            {}
            for _ in range(
                n_reactants
            )
        )

    if len(route_ink_overrides) != n_reactants:
        raise ValueError(
            "route_ink_overrides length must match reactant count: "
            f"{len(route_ink_overrides)} vs {n_reactants}."
        )

    normalized = []

    for mapping in route_ink_overrides:
        if mapping is None:
            normalized.append(
                {}
            )
        else:
            normalized.append(
                {
                    int(k): int(v)
                    for k, v
                    in mapping.items()
                }
            )

    return tuple(
        normalized
    )


def _mapped_reactant_route_ink(
    reactant_mols: Sequence[Chem.Mol],
    reactant_idx: int,
    reactant_atom_idx: int,
    overrides: Sequence[Mapping[int, int]],
) -> int:
    """
    Read one reactant atom's ROUTE_INK and apply an optional partial remap.
    """

    if not (
        0
        <= reactant_idx
        < len(reactant_mols)
    ):
        raise IndexError(
            "Invalid reactant index in atom origin: "
            f"{reactant_idx}."
        )

    reactant = reactant_mols[
        reactant_idx
    ]

    if not (
        0
        <= reactant_atom_idx
        < reactant.GetNumAtoms()
    ):
        raise IndexError(
            "Invalid reactant atom index in atom origin: "
            f"reactant={reactant_idx}, atom={reactant_atom_idx}."
        )

    atom = reactant.GetAtomWithIdx(
        reactant_atom_idx
    )

    source_route_ink = (
        get_atom_int_prop(
            atom,
            ROUTE_INK,
        )
    )

    if source_route_ink is None:
        raise ValueError(
            "Reactant atom is missing ROUTE_INK: "
            f"reactant={reactant_idx}, "
            f"atom={reactant_atom_idx}."
        )

    source_route_ink = int(
        source_route_ink
    )

    return int(
        overrides[
            reactant_idx
        ].get(
            source_route_ink,
            source_route_ink,
        )
    )


def _clear_transient_product_atom_props(
    atom: Chem.Atom,
) -> None:
    """
    Remove stale/pipeline-temporary atom properties before assigning
    persistent product identity.
    """

    for prop_name in (
        MOL_INK,
        ROUTE_INK,
        ORIG_ATOM_IDX,
        TMP_ROUTE_INDEX,
    ):
        clear_atom_prop(
            atom,
            prop_name,
        )

    for prop_name in (
        _REACTION_RUNTIME_ATOM_PROPS
    ):
        clear_atom_prop(
            atom,
            prop_name,
        )

    # Reaction atom maps are template/execution metadata rather than the
    # persistent atom-identity system used by SynthesisRoute.
    atom.SetAtomMapNum(0)


def propagate_product_identity(
    outcome: ForwardReactionOutcome,
    reactant_mols: Sequence[Chem.Mol],
    *,
    route_ink_overrides: Optional[
        Sequence[
            Optional[
                Mapping[int, int]
            ]
        ]
    ] = None,
    used_route_inks: Iterable[int] = (),
) -> ProductIdentityResult:
    """
    Assign persistent MOL_INK / ROUTE_INK identity to one reaction product.

    Rules
    -----
    1. MOL_INK is molecule-local and is reset to atom_idx + 1.

    2. If a product atom originates from a reactant atom, it inherits that
       reactant atom's ROUTE_INK, optionally transformed by a per-reactant
       partial override mapping.

    3. If RDKit cannot associate a product atom with any reactant atom,
       allocate a fresh route-wide ROUTE_INK.

    4. Two atoms within the same product MolNode are not allowed to receive
       the same ROUTE_INK. Such a collision usually means independent route
       fragments were combined without remapping one fragment's local
       ROUTE_INK namespace first.

    5. ORIG_ATOM_IDX is deliberately NOT propagated here. Original-PDBBind
       correspondence is reconstructed later at the route-edit result layer
       from the surviving ROUTE_INK lineages.

    This function does not mutate input reactants or the input outcome.
    """

    if outcome.product is None:
        raise ValueError(
            "ForwardReactionOutcome has no product."
        )

    n_reactants = len(
        reactant_mols
    )

    overrides = (
        _normalize_route_ink_overrides(
            n_reactants,
            route_ink_overrides,
        )
    )

    # Reserve all route identities already present in the surrounding route,
    # plus all identities reachable from the current reactants after override.
    reserved = {
        int(x)
        for x in used_route_inks
    }

    for reactant_idx, mol in enumerate(
        reactant_mols
    ):
        if mol is None:
            raise ValueError(
                f"Reactant {reactant_idx} is None."
            )

        for atom in mol.GetAtoms():
            source_route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if source_route_ink is None:
                raise ValueError(
                    "Reactant atom is missing ROUTE_INK: "
                    f"reactant={reactant_idx}, "
                    f"atom={atom.GetIdx()}."
                )

            source_route_ink = int(
                source_route_ink
            )

            reserved.add(
                int(
                    overrides[
                        reactant_idx
                    ].get(
                        source_route_ink,
                        source_route_ink,
                    )
                )
            )

    next_route_ink = (
        max(
            reserved,
            default=0,
        )
        + 1
    )

    product = Chem.Mol(
        outcome.product
    )

    assigned_in_product = {}
    introduced_atoms = []

    # First determine all ROUTE_INK assignments without mutating atom props.
    for atom in product.GetAtoms():
        product_atom_idx = (
            atom.GetIdx()
        )

        origin = (
            outcome.atom_origins.get(
                product_atom_idx
            )
        )

        if origin is None:
            route_ink = (
                next_route_ink
            )
            next_route_ink += 1

            while (
                route_ink
                in reserved
            ):
                route_ink = (
                    next_route_ink
                )
                next_route_ink += 1

            reserved.add(
                route_ink
            )

            introduced_atoms.append(
                product_atom_idx
            )

        else:
            (
                reactant_idx,
                reactant_atom_idx,
            ) = origin

            reactant_idx = int(
                reactant_idx
            )

            reactant_atom_idx = int(
                reactant_atom_idx
            )

            source_atom = (
                reactant_mols[
                    reactant_idx
                ]
                .GetAtomWithIdx(
                    reactant_atom_idx
                )
            )

            if (
                int(
                    source_atom.GetAtomicNum()
                )
                != int(
                    atom.GetAtomicNum()
                )
            ):
                raise AtomLineageError(
                    "Reaction provenance changes atomic number for "
                    "one persistent atom lineage: "
                    f"product_atom_idx={product_atom_idx}, "
                    f"product_Z={atom.GetAtomicNum()}, "
                    f"reactant={reactant_idx}, "
                    f"reactant_atom_idx={reactant_atom_idx}, "
                    f"reactant_Z={source_atom.GetAtomicNum()}."
                )

            route_ink = (
                _mapped_reactant_route_ink(
                    reactant_mols,
                    reactant_idx,
                    reactant_atom_idx,
                    overrides,
                )
            )

        if route_ink in (
            assigned_in_product.values()
        ):
            other_atom_idx = next(
                idx
                for idx, value
                in assigned_in_product.items()
                if value == route_ink
            )

            raise ValueError(
                "ROUTE_INK collision inside product molecule: "
                f"ROUTE_INK={route_ink} assigned to product atoms "
                f"{other_atom_idx} and {product_atom_idx}. "
                "Independent reactant/branch namespaces must be remapped "
                "before identity propagation."
            )

        assigned_in_product[
            product_atom_idx
        ] = route_ink

    # Now write the persistent identity system.
    for atom in product.GetAtoms():
        atom_idx = (
            atom.GetIdx()
        )

        _clear_transient_product_atom_props(
            atom
        )

        set_atom_prop(
            atom,
            MOL_INK,
            atom_idx + 1,
        )

        set_atom_prop(
            atom,
            ROUTE_INK,
            assigned_in_product[
                atom_idx
            ],
        )

    return ProductIdentityResult(
        product=product,
        product_atom_origins={
            int(k): (
                int(v[0]),
                int(v[1]),
            )
            for k, v
            in outcome.atom_origins.items()
        },
        introduced_product_atoms=tuple(
            introduced_atoms
        ),
        next_route_ink=int(
            next_route_ink
        ),
    )


__all__ = [
    "AtomLineageError",
    "ProductIdentityResult",
    "collect_route_inks_from_mols",
    "propagate_product_identity",
]
