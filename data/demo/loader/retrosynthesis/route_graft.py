from __future__ import annotations

from typing import Dict, Iterable, Tuple

from .route import (
    MOL_INK,
    ORIG_ATOM_IDX,
    ROUTE_INK,
    TMP_ROUTE_INDEX,
    SynthesisRoute,
    clear_atom_prop,
    get_atom_int_prop,
    set_atom_prop,
)


def remap_route_identity_namespace(
    route: SynthesisRoute,
    used_route_inks: Iterable[int],
) -> Tuple[
    SynthesisRoute,
    Dict[int, int],
]:
    """
    Copy a standalone route into a fresh ROUTE_INK namespace.

    This is used when grafting a branch-library route into another route.

    Rules
    -----
    1. Same old ROUTE_INK -> same fresh ROUTE_INK everywhere in the branch.
    2. Fresh ids start above all `used_route_inks`.
    3. MOL_INK is reset to atom_idx + 1 in every MolNode.
    4. RxnNode.broken_bond is remapped through the same identity map.
    5. ORIG_ATOM_IDX is removed because a library branch may originate from
       a different PDBBind ligand and must not carry that ligand's provenance.
    """

    route.validate_topology(
        validate_atom_map=True
    )

    copied = SynthesisRoute.from_dict(
        route.to_dict()
    )

    used = {
        int(x)
        for x in used_route_inks
    }

    old_route_inks = sorted(
        {
            int(
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )
            for node in copied.iter_mol_nodes()
            for atom in node.GetAtoms()
        }
    )

    next_route_ink = (
        max(
            used,
            default=0,
        )
        + 1
    )

    old_to_new: Dict[
        int,
        int,
    ] = {}

    for old_route_ink in (
        old_route_inks
    ):
        while (
            next_route_ink
            in used
        ):
            next_route_ink += 1

        old_to_new[
            old_route_ink
        ] = (
            next_route_ink
        )

        used.add(
            next_route_ink
        )

        next_route_ink += 1

    for node in (
        copied.iter_mol_nodes()
    ):
        for atom in node.GetAtoms():
            old_route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if old_route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} "
                    "is missing ROUTE_INK."
                )

            set_atom_prop(
                atom,
                ROUTE_INK,
                old_to_new[
                    int(
                        old_route_ink
                    )
                ],
            )

            set_atom_prop(
                atom,
                MOL_INK,
                atom.GetIdx() + 1,
            )

            clear_atom_prop(
                atom,
                ORIG_ATOM_IDX,
            )

            clear_atom_prop(
                atom,
                TMP_ROUTE_INDEX,
            )

    for node in (
        copied.iter_rxn_nodes()
    ):
        if node.broken_bond is None:
            continue

        try:
            (
                pair0,
                pair1,
            ) = node.broken_bond

            node.broken_bond = (
                (
                    old_to_new[
                        int(pair0[0])
                    ],
                    old_to_new[
                        int(pair0[1])
                    ],
                ),
                (
                    old_to_new[
                        int(pair1[0])
                    ],
                    old_to_new[
                        int(pair1[1])
                    ],
                ),
            )

        except Exception as exc:
            raise ValueError(
                "Cannot remap branch broken_bond "
                f"for {node.get_id()}: "
                f"{node.broken_bond}"
            ) from exc

    copied.refresh_metadata()

    copied.validate_topology(
        validate_atom_map=True
    )

    return (
        copied,
        old_to_new,
    )


__all__ = [
    "remap_route_identity_namespace",
]
