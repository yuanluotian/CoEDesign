from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from rdkit import Chem

from .route import ROUTE_INK, get_atom_int_prop


_TETRAHEDRAL_TAGS = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
}


@dataclass(frozen=True)
class StereoTransferResult:
    """
    Result of conservative tetrahedral-stereo restoration.

    `restored_route_inks` lists surviving atom lineages whose tetrahedral
    stereochemistry was copied from the reference product to the newly
    generated product.
    """

    product: Chem.Mol
    restored_route_inks: Tuple[int, ...]
    skipped_route_inks: Tuple[int, ...]


def _route_ink_to_atom(
    mol: Chem.Mol,
) -> Dict[int, Chem.Atom]:
    mapping: Dict[int, Chem.Atom] = {}

    for atom in mol.GetAtoms():
        route_ink = get_atom_int_prop(
            atom,
            ROUTE_INK,
        )

        if route_ink is None:
            continue

        route_ink = int(route_ink)

        if route_ink in mapping:
            raise ValueError(
                "Duplicate ROUTE_INK inside one molecule: "
                f"{route_ink}."
            )

        mapping[route_ink] = atom

    return mapping


def _neighbor_route_ink_sequence(
    atom: Chem.Atom,
) -> Tuple[int, ...] | None:
    values = []

    for neighbor in atom.GetNeighbors():
        route_ink = get_atom_int_prop(
            neighbor,
            ROUTE_INK,
        )

        if route_ink is None:
            return None

        values.append(
            int(route_ink)
        )

    return tuple(values)


def _local_environment_signature(
    atom: Chem.Atom,
):
    """
    Conservative local environment signature in ROUTE_INK space.

    Stereo is restored only when the atom itself and its directly bonded
    lineage neighborhood are unchanged.
    """

    neighbors = []

    for bond in atom.GetBonds():
        neighbor = bond.GetOtherAtom(
            atom
        )

        route_ink = get_atom_int_prop(
            neighbor,
            ROUTE_INK,
        )

        if route_ink is None:
            return None

        neighbors.append(
            (
                int(route_ink),
                str(bond.GetBondType()),
                bool(bond.GetIsAromatic()),
            )
        )

    try:
        total_h = int(
            atom.GetTotalNumHs(
                includeNeighbors=True
            )
        )
    except Exception:
        total_h = None

    return (
        int(atom.GetAtomicNum()),
        int(atom.GetIsotope()),
        int(atom.GetFormalCharge()),
        int(atom.GetNumRadicalElectrons()),
        bool(atom.GetIsAromatic()),
        total_h,
        tuple(
            sorted(neighbors)
        ),
    )


def _permutation_is_odd(
    source_order: Tuple[int, ...],
    target_order: Tuple[int, ...],
) -> bool:
    """
    Return permutation parity needed to transform source neighbor order into
    target neighbor order.
    """

    if len(source_order) != len(
        target_order
    ):
        raise ValueError(
            "Neighbor-order lengths differ."
        )

    if set(source_order) != set(
        target_order
    ):
        raise ValueError(
            "Neighbor ROUTE_INK sets differ."
        )

    source_position = {
        value: i
        for i, value
        in enumerate(
            source_order
        )
    }

    permutation = [
        source_position[value]
        for value
        in target_order
    ]

    inversions = 0

    for i in range(
        len(permutation)
    ):
        for j in range(
            i + 1,
            len(permutation),
        ):
            if (
                permutation[i]
                > permutation[j]
            ):
                inversions += 1

    return bool(
        inversions % 2
    )


def _flip_tetrahedral_tag(
    tag: Chem.ChiralType,
) -> Chem.ChiralType:
    if (
        tag
        == Chem.ChiralType.CHI_TETRAHEDRAL_CW
    ):
        return (
            Chem.ChiralType
            .CHI_TETRAHEDRAL_CCW
        )

    if (
        tag
        == Chem.ChiralType.CHI_TETRAHEDRAL_CCW
    ):
        return (
            Chem.ChiralType
            .CHI_TETRAHEDRAL_CW
        )

    raise ValueError(
        f"Unsupported tetrahedral tag: {tag}"
    )


def restore_conserved_tetrahedral_stereo(
    reference_product: Chem.Mol,
    new_product: Chem.Mol,
) -> StereoTransferResult:
    """
    Restore tetrahedral stereochemistry for unchanged surviving atom lineages.

    Why parity correction is necessary
    ----------------------------------
    RDKit's CHI_TETRAHEDRAL_CW / CCW tags are defined relative to the atom's
    neighbor ordering.  A newly generated reaction product can contain the
    same atom and same neighbors in a different internal order.  Copying the
    raw CW/CCW tag can therefore invert the absolute configuration.

    This function:
      1. matches atoms by ROUTE_INK;
      2. requires an unchanged local chemical environment;
      3. compares source/target neighbor ordering in ROUTE_INK space;
      4. flips CW <-> CCW when the neighbor permutation is odd;
      5. keeps the restored tag only if RDKit still recognizes the target
         atom as a stereogenic center.

    It deliberately does NOT transfer stereo at atoms whose local chemistry
    changed during the edit.
    """

    reference = Chem.Mol(
        reference_product
    )

    product = Chem.Mol(
        new_product
    )

    Chem.AssignStereochemistry(
        reference,
        cleanIt=True,
        force=True,
    )

    reference_atoms = (
        _route_ink_to_atom(
            reference
        )
    )

    product_atoms = (
        _route_ink_to_atom(
            product
        )
    )

    restored = []
    skipped = []

    for (
        route_ink,
        source_atom,
    ) in reference_atoms.items():

        source_tag = (
            source_atom.GetChiralTag()
        )

        if (
            source_tag
            not in _TETRAHEDRAL_TAGS
        ):
            continue

        target_atom = (
            product_atoms.get(
                route_ink
            )
        )

        if target_atom is None:
            continue

        source_signature = (
            _local_environment_signature(
                source_atom
            )
        )

        target_signature = (
            _local_environment_signature(
                target_atom
            )
        )

        if (
            source_signature is None
            or target_signature is None
            or source_signature
            != target_signature
        ):
            skipped.append(
                route_ink
            )
            continue

        source_order = (
            _neighbor_route_ink_sequence(
                source_atom
            )
        )

        target_order = (
            _neighbor_route_ink_sequence(
                target_atom
            )
        )

        if (
            source_order is None
            or target_order is None
        ):
            skipped.append(
                route_ink
            )
            continue

        target_tag = (
            _flip_tetrahedral_tag(
                source_tag
            )
            if _permutation_is_odd(
                source_order,
                target_order,
            )
            else source_tag
        )

        target_atom.SetChiralTag(
            target_tag
        )

        # Recompute stereochemical perception after each assignment.  If the
        # edited molecule no longer regards this atom as stereogenic, do not
        # force a meaningless tetrahedral tag.
        Chem.AssignStereochemistry(
            product,
            cleanIt=True,
            force=True,
        )

        target_atom = (
            product.GetAtomWithIdx(
                target_atom.GetIdx()
            )
        )

        if not target_atom.HasProp(
            "_CIPCode"
        ):
            target_atom.SetChiralTag(
                Chem.ChiralType
                .CHI_UNSPECIFIED
            )

            skipped.append(
                route_ink
            )

            Chem.AssignStereochemistry(
                product,
                cleanIt=True,
                force=True,
            )

            continue

        restored.append(
            route_ink
        )

    Chem.AssignStereochemistry(
        product,
        cleanIt=True,
        force=True,
    )

    return StereoTransferResult(
        product=product,
        restored_route_inks=tuple(
            restored
        ),
        skipped_route_inks=tuple(
            skipped
        ),
    )


__all__ = [
    "StereoTransferResult",
    "restore_conserved_tetrahedral_stereo",
]
