# /data/coedesign/dataset_curation/src/retrosynthesis/route.py

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .chemical_identity import without_stereochemistry

from rdkit import Chem
from rdkit.Geometry import Point3D


# ============================================================
# Atom property names
# ============================================================

MOL_INK = "MOL_INK"
ROUTE_INK = "ROUTE_INK"

# Used temporarily by route operations such as CAT.
TMP_ROUTE_INDEX = "TMP_ROUTE_INDEX"

# Original atom index from PDBBind ligand preparation.
ORIG_ATOM_IDX = "ORIG_ATOM_IDX"


# ============================================================
# Atom property helpers
# ============================================================

def set_atom_prop(
    atom: Chem.Atom,
    prop_name: str,
    value: Any,
) -> None:
    """
    Set an atom property as string.

    Existing property with the same name is overwritten.
    """
    if atom.HasProp(prop_name):
        atom.ClearProp(prop_name)

    atom.SetProp(
        prop_name,
        str(value),
    )


def get_atom_int_prop(
    atom: Chem.Atom,
    prop_name: str,
) -> Optional[int]:
    """
    Read an integer-valued atom property.

    Returns None if the property does not exist.
    """
    if not atom.HasProp(prop_name):
        return None

    return int(
        atom.GetProp(prop_name)
    )


def clear_atom_prop(
    atom: Chem.Atom,
    prop_name: str,
) -> None:
    """
    Remove an atom property if it exists.
    """
    if atom.HasProp(prop_name):
        atom.ClearProp(prop_name)


# ------------------------------------------------------------
# Backward-compatible names
#
# Existing code in vector.py / route-operation code uses these
# CamelCase helper names. Keep aliases during the refactor.
# ------------------------------------------------------------

SetAtomProp = set_atom_prop
GetAtomIntProp = get_atom_int_prop
ClearAtomProp = clear_atom_prop


# ============================================================
# RDKit molecule serialization
# ============================================================

def _json_safe(value: Any) -> Any:
    """
    Convert common Python / RDKit property values into JSON-safe values.
    """
    if value is None:
        return None

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ):
        return value

    if isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):
        return [
            _json_safe(x)
            for x in value
        ]

    if isinstance(
        value,
        dict,
    ):
        return {
            str(k): _json_safe(v)
            for k, v in value.items()
        }

    return str(value)


def _serialize_mol(
    mol: Chem.Mol,
) -> Dict[str, Any]:
    """
    Serialize an RDKit molecule.

    Saved information:
        1. molecular topology through mapped SMILES;
        2. atom properties;
        3. all existing conformers.

    Atom-map numbers are used only as temporary serialization identifiers.
    They are removed during deserialization.

    Important:
        This function preserves existing coordinates, but does not generate
        coordinates.
    """
    if mol is None:
        raise ValueError(
            "Cannot serialize a null molecule."
        )

    tmp_mol = deepcopy(mol)

    atom_props: Dict[
        str,
        Dict[str, Any],
    ] = {}

    # --------------------------------------------------------
    # Save atom properties and temporarily assign serialization
    # atom-map numbers.
    # --------------------------------------------------------

    for atom in tmp_mol.GetAtoms():

        serial_id = (
            atom.GetIdx()
            + 1
        )

        props = (
            atom.GetPropsAsDict(
                includePrivate=False,
                includeComputed=False,
            )
        )

        atom_props[
            str(serial_id)
        ] = {
            key: _json_safe(value)
            for key, value
            in props.items()
        }

        atom.SetAtomMapNum(
            serial_id
        )

    Chem.RemoveStereochemistry(tmp_mol)
    mapped_smiles = (
        Chem.MolToSmiles(
            tmp_mol,
            canonical=True,
            isomericSmiles=True,
        )
    )

    # --------------------------------------------------------
    # Preserve existing conformers.
    # --------------------------------------------------------

    conformers = []

    for conf in mol.GetConformers():

        positions = []

        for atom_idx in range(
            mol.GetNumAtoms()
        ):

            pos = (
                conf.GetAtomPosition(
                    atom_idx
                )
            )

            positions.append(
                [
                    float(pos.x),
                    float(pos.y),
                    float(pos.z),
                ]
            )

        conformers.append(
            {
                "id": int(
                    conf.GetId()
                ),
                "is_3d": bool(
                    conf.Is3D()
                ),
                "positions": positions,
            }
        )

    return {
        "mapped_smiles": mapped_smiles,
        "atom_props": atom_props,
        "conformers": conformers,
    }


def _deserialize_mol(
    mol_info: Dict[str, Any],
) -> Chem.Mol:
    """
    Deserialize an RDKit molecule.

    Supports both:

    New format:
        {
            "mapped_smiles": ...,
            "atom_props": ...,
            "conformers": ...
        }

    Legacy vector.py format:
        {
            "smi": ...,
            "1": {...},
            "2": {...},
            ...
        }
    """

    # --------------------------------------------------------
    # New route.py format
    # --------------------------------------------------------

    if "mapped_smiles" in mol_info:

        mapped_smiles = (
            mol_info[
                "mapped_smiles"
            ]
        )

        atom_props = (
            mol_info.get(
                "atom_props",
                {},
            )
        )

        conformers = (
            mol_info.get(
                "conformers",
                [],
            )
        )

    # --------------------------------------------------------
    # Legacy vector.py format
    # --------------------------------------------------------

    elif "smi" in mol_info:

        mapped_smiles = (
            mol_info["smi"]
        )

        atom_props = {
            str(key): value
            for key, value
            in mol_info.items()
            if str(key) != "smi"
        }

        conformers = []

    else:

        raise ValueError(
            "Invalid mol_info: missing "
            "'mapped_smiles' or legacy 'smi'."
        )

    # --------------------------------------------------------
    # Rebuild molecular topology.
    # --------------------------------------------------------

    mol = (
        Chem.MolFromSmiles(
            mapped_smiles
        )
    )

    if mol is None:
        raise ValueError(
            "Failed to reconstruct molecule "
            "from serialized SMILES."
        )

    # serialization atom id -> current RDKit atom index
    serial_to_atom_idx: Dict[
        int,
        int,
    ] = {}

    # --------------------------------------------------------
    # Restore atom properties.
    # --------------------------------------------------------

    for atom in mol.GetAtoms():

        serial_id = (
            atom.GetAtomMapNum()
        )

        if serial_id <= 0:
            raise ValueError(
                "Serialized molecule contains "
                "an atom without a positive "
                "serialization atom-map number."
            )

        serial_to_atom_idx[
            serial_id
        ] = atom.GetIdx()

        props = (
            atom_props.get(
                str(serial_id),
                {},
            )
        )

        for key, value in props.items():

            atom.SetProp(
                str(key),
                str(value),
            )

        # serialization map number is temporary
        atom.SetAtomMapNum(0)

    # --------------------------------------------------------
    # Restore conformers.
    #
    # Coordinates are restored through serial_id instead of
    # assuming RDKit preserves atom ordering during SMILES parse.
    # --------------------------------------------------------

    for conf_info in conformers:

        positions = (
            conf_info.get(
                "positions",
                [],
            )
        )

        if (
            len(positions)
            != mol.GetNumAtoms()
        ):
            raise ValueError(
                "Serialized conformer atom count "
                "does not match molecule: "
                f"{len(positions)} vs "
                f"{mol.GetNumAtoms()}."
            )

        conf = Chem.Conformer(
            mol.GetNumAtoms()
        )

        conf.Set3D(
            bool(
                conf_info.get(
                    "is_3d",
                    True,
                )
            )
        )

        for serial_id, xyz in enumerate(
            positions,
            start=1,
        ):

            if (
                serial_id
                not in serial_to_atom_idx
            ):
                raise ValueError(
                    "Missing serialization "
                    f"atom id {serial_id}."
                )

            atom_idx = (
                serial_to_atom_idx[
                    serial_id
                ]
            )

            conf.SetAtomPosition(
                atom_idx,
                Point3D(
                    float(xyz[0]),
                    float(xyz[1]),
                    float(xyz[2]),
                ),
            )

        conf.SetId(
            int(
                conf_info.get(
                    "id",
                    mol.GetNumConformers(),
                )
            )
        )

        mol.AddConformer(
            conf,
            assignId=False,
        )

    return mol


# ============================================================
# MolNode
# ============================================================

class MolNode:
    """
    Molecule node in a synthesis route.
    """

    def __init__(self) -> None:

        self.smi: Optional[str] = None
        self.mol: Optional[
            Chem.Mol
        ] = None

        self.is_mol = True
        self.is_rxn = False

        self.index: Optional[int] = None

        self.is_leaf = False
        self.is_root = False

    @classmethod
    def init_from(
        cls,
        smi: str,
        mol: Chem.Mol,
        index: int,
    ) -> "MolNode":

        node = cls()

        node.smi = smi
        node.mol = mol
        node.index = index

        return node

    def save_as_dict(
        self,
    ) -> Dict[str, Any]:

        if self.mol is None:
            raise ValueError(
                f"{self.get_id()} "
                "has no RDKit molecule."
            )

        return {
            "smi": self.smi,
            "is_mol": self.is_mol,
            "is_rxn": self.is_rxn,
            "index": self.index,
            "is_leaf": self.is_leaf,
            "is_root": self.is_root,
            "mol_info": _serialize_mol(
                self.mol
            ),
        }

    @classmethod
    def load_from_dict(
        cls,
        data: Dict[str, Any],
    ) -> "MolNode":

        node = cls()

        node.smi = data["smi"]

        node.is_mol = bool(
            data.get(
                "is_mol",
                True,
            )
        )

        node.is_rxn = bool(
            data.get(
                "is_rxn",
                False,
            )
        )

        node.index = int(
            data["index"]
        )

        node.is_leaf = bool(
            data.get(
                "is_leaf",
                False,
            )
        )

        node.is_root = bool(
            data.get(
                "is_root",
                False,
            )
        )

        node.mol = (
            _deserialize_mol(
                data["mol_info"]
            )
        )

        return node

    def copy(
        self,
        index: int,
    ) -> "MolNode":

        if self.mol is None:
            raise ValueError(
                f"{self.get_id()} "
                "has no RDKit molecule."
            )

        node = (
            MolNode.init_from(
                deepcopy(self.smi),
                deepcopy(self.mol),
                index,
            )
        )

        # These will normally be refreshed after route operations,
        # but preserving them makes copy() semantically complete.
        node.is_leaf = self.is_leaf
        node.is_root = self.is_root

        return node

    def get_id(
        self,
    ) -> str:

        if self.index is None:
            raise ValueError(
                "MolNode index has not "
                "been assigned."
            )

        return (
            f"MOL_{self.index}"
        )

    def GetAtoms(
        self,
    ):

        if self.mol is None:
            raise ValueError(
                f"{self.get_id()} "
                "has no RDKit molecule."
            )

        return self.mol.GetAtoms()

    def __str__(
        self,
    ) -> str:

        return (
            f"MolNode({self.smi})"
        )

    def __repr__(
        self,
    ) -> str:

        return self.__str__()


# ============================================================
# RxnNode
# ============================================================

class RxnNode:
    """
    Reaction node in a synthesis route.

    In the current pipeline, broken_bond is already represented
    using ROUTE_INK values.
    """

    def __init__(self) -> None:

        self.tpl: Optional[str] = None

        self.is_mol = False
        self.is_rxn = True

        self.index: Optional[int] = None

        self.is_leaf = False
        self.is_root = False

        self.broken_bond = None

    @classmethod
    def init_from(
        cls,
        tpl: str,
        index: int,
        broken_bond,
    ) -> "RxnNode":

        node = cls()

        node.index = index
        node.tpl = tpl
        node.broken_bond = (
            broken_bond
        )

        return node

    def save_as_dict(
        self,
    ) -> Dict[str, Any]:

        return {
            "tpl": self.tpl,
            "is_mol": self.is_mol,
            "is_rxn": self.is_rxn,
            "index": self.index,
            "is_leaf": self.is_leaf,
            "is_root": self.is_root,
            "broken_bond": (
                self.broken_bond
            ),
        }

    @classmethod
    def load_from_dict(
        cls,
        data: Dict[str, Any],
    ) -> "RxnNode":

        node = cls()

        node.tpl = data["tpl"]

        node.is_mol = bool(
            data.get(
                "is_mol",
                False,
            )
        )

        node.is_rxn = bool(
            data.get(
                "is_rxn",
                True,
            )
        )

        node.index = int(
            data["index"]
        )

        node.is_leaf = bool(
            data.get(
                "is_leaf",
                False,
            )
        )

        node.is_root = bool(
            data.get(
                "is_root",
                False,
            )
        )

        broken_bond = (
            data.get(
                "broken_bond",
                None,
            )
        )

        if broken_bond is None:

            node.broken_bond = None

        else:

            node.broken_bond = tuple(
                tuple(x)
                for x in broken_bond
            )

        return node

    def copy(
        self,
        index: int,
    ) -> "RxnNode":

        node = (
            RxnNode.init_from(
                deepcopy(self.tpl),
                index,
                deepcopy(
                    self.broken_bond
                ),
            )
        )

        node.is_leaf = self.is_leaf
        node.is_root = self.is_root

        return node

    def get_id(
        self,
    ) -> str:

        if self.index is None:
            raise ValueError(
                "RxnNode index has not "
                "been assigned."
            )

        return (
            f"RXN_{self.index}"
        )

    def __str__(
        self,
    ) -> str:

        return (
            f"RxnNode({self.tpl})"
        )

    def __repr__(
        self,
    ) -> str:

        return self.__str__()


RouteNode = Union[
    MolNode,
    RxnNode,
]


# ============================================================
# SynthesisRoute
# ============================================================

class SynthesisRoute:
    """
    In-memory synthesis-route representation.

    Graph direction:

        product/root
             |
          RxnNode
          /     \\
      MolNode  MolNode
         |
        ...

    Atom identity:

        MOL_INK
            Molecule-local atom identity.

        ROUTE_INK
            Route-wide atom lineage. Corresponding atoms in
            different MolNodes share the same ROUTE_INK.

    This class contains only:

        - route representation;
        - serialization;
        - graph access/query;
        - route metadata maintenance;
        - atom identity bookkeeping.

    Reaction execution and route-edit operations must remain
    outside this module.
    """

    SCHEMA_VERSION = 2

    def __init__(
        self,
    ) -> None:

        self.nodes: List[
            RouteNode
        ] = []

        self.root_index: Optional[
            int
        ] = None

        self.p2c: Dict[
            str,
            List[str],
        ] = {}

        self.c2p: Dict[
            str,
            Optional[str],
        ] = {}

        self.depth: Optional[
            int
        ] = None

        self.atom_map_info: Dict[
            int,
            List[
                Tuple[
                    str,
                    int,
                ]
            ],
        ] = {}

        self.processed_smiles: Optional[
            str
        ] = None

    # ========================================================
    # Construction
    # ========================================================

    @classmethod
    def from_smiles(
        cls,
        smi: str,
    ) -> "SynthesisRoute":
        """
        Create a one-MolNode SynthesisRoute.

        The atoms are initialized as:

            MOL_INK   = atom_idx + 1
            ROUTE_INK = atom_idx + 1
        """

        mol = (
            Chem.MolFromSmiles(
                smi
            )
        )

        if mol is None:
            raise ValueError(
                f"Cannot parse SMILES: {smi}"
            )

        root_node = (
            MolNode.init_from(
                smi=smi,
                mol=mol,
                index=0,
            )
        )

        route = cls()

        route.nodes = [
            root_node
        ]

        route.root_index = 0

        route.p2c = {
            root_node.get_id(): []
        }

        route.c2p = {
            root_node.get_id(): None
        }

        route.depth = 0
        route.processed_smiles = smi

        for atom in root_node.GetAtoms():

            identity = (
                atom.GetIdx()
                + 1
            )

            set_atom_prop(
                atom,
                ROUTE_INK,
                identity,
            )

            set_atom_prop(
                atom,
                MOL_INK,
                identity,
            )

            route.atom_map_info[
                identity
            ] = [
                (
                    root_node.get_id(),
                    identity,
                )
            ]

        route.backpropagation_node(
            route.get_root_id()
        )

        return route

    # Existing code may still call this name during migration.
    InitializeSynthesisRouteFromSmi = (
        from_smiles
    )

    # ========================================================
    # Serialization
    # ========================================================

    def to_dict(
        self,
    ) -> Dict[str, Any]:

        return {
            "schema_version": (
                self.SCHEMA_VERSION
            ),
            "nodes": [
                node.save_as_dict()
                for node
                in self.nodes
            ],
            "root_index": (
                self.root_index
            ),
            "p2c": self.p2c,
            "c2p": self.c2p,
            "depth": self.depth,
            "atom_map_info": (
                self.atom_map_info
            ),
            "processed_smiles": (
                self.processed_smiles
            ),
        }

    def save(
        self,
        path: Union[
            str,
            Path,
        ],
    ) -> None:

        path = Path(path)

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                self.to_dict(),
                f,
                indent=2,
            )

    @classmethod
    def load_node(
        cls,
        data: Dict[str, Any],
    ) -> RouteNode:

        if data["is_mol"]:

            return (
                MolNode.load_from_dict(
                    data
                )
            )

        return (
            RxnNode.load_from_dict(
                data
            )
        )

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
    ) -> "SynthesisRoute":

        route = cls()

        root_index = (
            data.get(
                "root_index",
                None,
            )
        )

        route.root_index = (
            int(root_index)
            if root_index is not None
            else None
        )

        route.p2c = {
            str(parent): [
                str(child)
                for child in children
            ]
            for parent, children
            in data.get(
                "p2c",
                {},
            ).items()
        }

        route.c2p = {
            str(child): (
                None
                if parent is None
                else str(parent)
            )
            for child, parent
            in data.get(
                "c2p",
                {},
            ).items()
        }

        route.depth = (
            data.get(
                "depth",
                None,
            )
        )

        route.atom_map_info = {
            int(route_ink): [
                (
                    str(node_id),
                    int(mol_ink),
                )
                for node_id, mol_ink
                in occurrences
            ]
            for route_ink, occurrences
            in data.get(
                "atom_map_info",
                {},
            ).items()
        }

        route.nodes = [
            cls.load_node(
                node_data
            )
            for node_data
            in data.get(
                "nodes",
                [],
            )
        ]

        # Old vector.py route files did not save this field.
        route.processed_smiles = (
            data.get(
                "processed_smiles",
                None,
            )
        )

        return route

    @classmethod
    def load(
        cls,
        path: Union[
            str,
            Path,
        ],
    ) -> "SynthesisRoute":

        path = Path(path)

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:

            data = (
                json.load(f)
            )

        return (
            cls.from_dict(
                data
            )
        )

    # ========================================================
    # Root / node access
    # ========================================================

    def get_root_node(
        self,
    ) -> RouteNode:

        if self.root_index is None:
            raise ValueError(
                "Route root_index "
                "has not been set."
            )

        if not (
            0
            <= self.root_index
            < len(self.nodes)
        ):
            raise IndexError(
                "Invalid root_index: "
                f"{self.root_index}"
            )

        return (
            self.nodes[
                self.root_index
            ]
        )

    def get_root_id(
        self,
    ) -> str:

        return (
            self.get_root_node()
            .get_id()
        )

    def get_root_mol(
        self,
    ) -> Chem.Mol:

        root_node = (
            self.get_root_node()
        )

        if not root_node.is_mol:
            raise ValueError(
                "Route root must "
                "be a MolNode."
            )

        if root_node.mol is None:
            raise ValueError(
                "Root MolNode has "
                "no RDKit molecule."
            )

        return root_node.mol

    def get_root_smi(
        self,
    ) -> str:

        root_node = (
            self.get_root_node()
        )

        if not root_node.is_mol:
            raise ValueError(
                "Route root must "
                "be a MolNode."
            )

        return root_node.smi

    def get_node_by_id(
        self,
        node_id: str,
    ) -> RouteNode:

        try:

            prefix, index_text = (
                node_id.split(
                    "_",
                    1,
                )
            )

            index = int(
                index_text
            )

        except Exception as exc:

            raise ValueError(
                "Invalid route node id: "
                f"{node_id}"
            ) from exc

        if not (
            0
            <= index
            < len(self.nodes)
        ):
            raise KeyError(
                "Route node does "
                f"not exist: {node_id}"
            )

        node = (
            self.nodes[index]
        )

        if (
            node.get_id()
            != node_id
        ):
            raise KeyError(
                "Route node id/index "
                "mismatch: "
                f"requested={node_id}, "
                f"found={node.get_id()}."
            )

        expected_prefix = (
            "MOL"
            if node.is_mol
            else "RXN"
        )

        if (
            prefix
            != expected_prefix
        ):
            raise KeyError(
                "Route node type "
                "mismatch: "
                f"requested={node_id}, "
                f"found={node.get_id()}."
            )

        return node

    def get_children_ids(
        self,
        node_id: str,
    ) -> List[str]:

        return list(
            self.p2c.get(
                node_id,
                [],
            )
        )

    def get_parent_id(
        self,
        node_id: str,
    ) -> Optional[str]:

        if (
            node_id
            not in self.c2p
        ):
            raise KeyError(
                "Unknown route node: "
                f"{node_id}"
            )

        return (
            self.c2p[
                node_id
            ]
        )

    def get_node_sibling_id(
        self,
        node_id: str,
    ) -> Optional[str]:

        parent_id = (
            self.get_parent_id(
                node_id
            )
        )

        if parent_id is None:
            return None

        siblings = [
            child_id
            for child_id
            in self.p2c.get(
                parent_id,
                [],
            )
            if (
                child_id
                != node_id
            )
        ]

        if not siblings:
            return None

        # Existing route code assumes at most one relevant sibling.
        return siblings[0]

    def iter_mol_nodes(
        self,
    ) -> Iterator[MolNode]:

        for node in self.nodes:

            if node.is_mol:
                yield node

    def iter_rxn_nodes(
        self,
    ) -> Iterator[RxnNode]:

        for node in self.nodes:

            if node.is_rxn:
                yield node

    # ========================================================
    # Graph queries
    # ========================================================

    def backpropagation_depth(
        self,
        node_id: str,
    ) -> int:

        children = (
            self.p2c.get(
                node_id,
                [],
            )
        )

        if not children:
            return 0

        return (
            max(
                self.backpropagation_depth(
                    child_id
                )
                for child_id
                in children
            )
            + 1
        )

    def node_depth(
        self,
        node_id: str,
    ) -> int:

        parent_id = (
            self.get_parent_id(
                node_id
            )
        )

        if parent_id is None:
            return 0

        return (
            self.node_depth(
                parent_id
            )
            + 1
        )

    def backpropagation_node(
        self,
        node_id: str,
    ) -> None:
        """
        Refresh is_root / is_leaf flags recursively.
        """

        node = (
            self.get_node_by_id(
                node_id
            )
        )

        node.is_root = (
            self.c2p.get(
                node_id,
                None,
            )
            is None
        )

        node.is_leaf = (
            len(
                self.p2c.get(
                    node_id,
                    [],
                )
            )
            == 0
        )

        for child_id in (
            self.p2c.get(
                node_id,
                [],
            )
        ):

            self.backpropagation_node(
                child_id
            )

    def A_is_ancestor_of_B(
        self,
        A_id: str,
        B_id: str,
    ) -> bool:

        if A_id == B_id:
            return True

        children = (
            self.p2c.get(
                A_id,
                [],
            )
        )

        if not children:
            return False

        return any(
            self.A_is_ancestor_of_B(
                child_id,
                B_id,
            )
            for child_id
            in children
        )

    def get_descendant_ids(
        self,
        node_id: str,
        include_self: bool = True,
    ) -> List[str]:
        """
        Return all nodes in the subtree rooted at node_id.

        Ordering is deterministic DFS preorder.
        """

        descendants = []
        stack = [node_id]

        while stack:

            current = (
                stack.pop()
            )

            if (
                include_self
                or current != node_id
            ):
                descendants.append(
                    current
                )

            children = (
                self.p2c.get(
                    current,
                    [],
                )
            )

            stack.extend(
                reversed(
                    children
                )
            )

        return descendants

    # ========================================================
    # Route-location helpers
    #
    # These are graph queries rather than route-edit operations,
    # so they remain in SynthesisRoute.
    # ========================================================

    def locate_reference_leaf_nodes_in_route(
        self,
        specified_RC_atom_indexs_in_root,
    ) -> List[str]:

        leaf_node_ids = []

        root_mol = (
            self.get_root_mol()
        )

        for atom_index in (
            specified_RC_atom_indexs_in_root
        ):

            atom = (
                root_mol.GetAtomWithIdx(
                    int(atom_index)
                )
            )

            route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if route_ink is None:
                raise ValueError(
                    "Root atom is missing "
                    "ROUTE_INK: "
                    f"atom_idx={atom_index}."
                )

            for (
                mol_id,
                _mol_ink,
            ) in self.atom_map_info.get(
                route_ink,
                [],
            ):

                node = (
                    self.get_node_by_id(
                        mol_id
                    )
                )

                if (
                    node.is_mol
                    and node.is_leaf
                ):
                    leaf_node_ids.append(
                        mol_id
                    )

        # deterministic de-duplication
        return list(
            dict.fromkeys(
                leaf_node_ids
            )
        )

    def locate_nodes_in_route_for_removal(
        self,
        specified_RC_atom_indexs_in_root,
    ) -> List[str]:

        leaf_node_ids = (
            self.locate_reference_leaf_nodes_in_route(
                specified_RC_atom_indexs_in_root
            )
        )

        candidate_ids = []

        for leaf_id in (
            leaf_node_ids
        ):

            if (
                leaf_id
                == self.get_root_id()
            ):
                continue

            current_id = (
                leaf_id
            )

            while (
                current_id
                != self.get_root_id()
            ):

                candidate_ids.append(
                    current_id
                )

                parent_id = (
                    self.c2p[
                        current_id
                    ]
                )

                if parent_id is None:
                    break

                current_id = (
                    parent_id
                )

        candidate_ids = [
            node_id
            for node_id
            in dict.fromkeys(
                candidate_ids
            )
            if (
                self.get_node_by_id(
                    node_id
                ).is_mol
            )
        ]

        return sorted(
            candidate_ids,
            key=lambda node_id: (
                -self.node_depth(
                    node_id
                )
            ),
        )

    def locate_nodes_in_route_for_replacement(
        self,
        specified_RC_atom_indexs_in_root,
    ) -> List[str]:

        return (
            self.locate_reference_leaf_nodes_in_route(
                specified_RC_atom_indexs_in_root
            )
        )

    # ========================================================
    # Atom identity bookkeeping
    # ========================================================

    def rebuild_atom_map_info(
        self,
        require_complete: bool = True,
    ) -> Dict[
        int,
        List[
            Tuple[
                str,
                int,
            ]
        ],
    ]:
        """
        Rebuild atom_map_info from actual MolNode atom properties.

        Important:
            This function does NOT modify or renumber ROUTE_INK.
        """

        atom_map_info = {}

        for node in (
            self.iter_mol_nodes()
        ):

            for atom in node.GetAtoms():

                route_ink = (
                    get_atom_int_prop(
                        atom,
                        ROUTE_INK,
                    )
                )

                mol_ink = (
                    get_atom_int_prop(
                        atom,
                        MOL_INK,
                    )
                )

                if (
                    route_ink is None
                    or mol_ink is None
                ):

                    if require_complete:

                        raise ValueError(
                            f"{node.get_id()} atom "
                            f"{atom.GetIdx()} "
                            "is missing ROUTE_INK "
                            "or MOL_INK."
                        )

                    continue

                atom_map_info.setdefault(
                    route_ink,
                    [],
                ).append(
                    (
                        node.get_id(),
                        mol_ink,
                    )
                )

        self.atom_map_info = (
            atom_map_info
        )

        return atom_map_info

    def refresh_metadata(
        self,
    ) -> None:
        """
        Refresh metadata after route construction or modification.

        Updates:
            - route depth;
            - node is_root / is_leaf;
            - atom_map_info.

        Does NOT alter ROUTE_INK values.
        """

        if not self.nodes:

            self.depth = None
            self.atom_map_info = {}

            return

        root_id = (
            self.get_root_id()
        )

        self.depth = (
            self.backpropagation_depth(
                root_id
            )
        )

        self.backpropagation_node(
            root_id
        )

        self.rebuild_atom_map_info(
            require_complete=True
        )

    # ========================================================
    # Basic structural validation
    # ========================================================

    def validate_topology(
        self,
        validate_atom_map: bool = True,
    ) -> None:
        """
        Validate generic SynthesisRoute invariants.

        This deliberately does not enforce reaction-specific assumptions
        such as "every RxnNode must have exactly two precursor children".
        Those checks belong in branch / retrosynthesis validation.
        """

        if not self.nodes:
            raise ValueError(
                "SynthesisRoute is empty."
            )

        if self.root_index is None:
            raise ValueError(
                "root_index has not been set."
            )

        root_node = (
            self.get_root_node()
        )

        if not root_node.is_mol:
            raise ValueError(
                "Route root must "
                "be a MolNode."
            )

        all_ids = {
            node.get_id()
            for node
            in self.nodes
        }

        if (
            set(self.p2c)
            != all_ids
        ):
            raise ValueError(
                "p2c keys do not match "
                "route node ids."
            )

        if (
            set(self.c2p)
            != all_ids
        ):
            raise ValueError(
                "c2p keys do not match "
                "route node ids."
            )

        root_id = (
            self.get_root_id()
        )

        if (
            self.c2p[
                root_id
            ]
            is not None
        ):
            raise ValueError(
                "Route root parent "
                "must be None."
            )

        # ----------------------------------------------------
        # Edge consistency + Mol/Rxn alternation.
        # ----------------------------------------------------

        for (
            parent_id,
            child_ids,
        ) in self.p2c.items():

            parent_node = (
                self.get_node_by_id(
                    parent_id
                )
            )

            for child_id in child_ids:

                if (
                    child_id
                    not in all_ids
                ):
                    raise ValueError(
                        "Unknown child id: "
                        f"{child_id}"
                    )

                if (
                    self.c2p.get(
                        child_id
                    )
                    != parent_id
                ):
                    raise ValueError(
                        "p2c / c2p mismatch: "
                        f"{parent_id} -> "
                        f"{child_id}."
                    )

                child_node = (
                    self.get_node_by_id(
                        child_id
                    )
                )

                if (
                    parent_node.is_mol
                    == child_node.is_mol
                ):
                    raise ValueError(
                        "Route edges must "
                        "alternate MolNode and "
                        "RxnNode: "
                        f"{parent_id} -> "
                        f"{child_id}."
                    )

        # ----------------------------------------------------
        # Connectivity and cycles.
        # ----------------------------------------------------

        visited = set()
        active = set()

        def dfs(
            node_id: str,
        ) -> None:

            if node_id in active:
                raise ValueError(
                    "Cycle detected in "
                    "synthesis route."
                )

            if node_id in visited:
                raise ValueError(
                    "A route node is "
                    "reachable through more "
                    "than one parent path."
                )

            active.add(
                node_id
            )

            for child_id in (
                self.p2c[
                    node_id
                ]
            ):

                dfs(
                    child_id
                )

            active.remove(
                node_id
            )

            visited.add(
                node_id
            )

        dfs(
            root_id
        )

        if (
            visited
            != all_ids
        ):

            unreachable = sorted(
                all_ids
                - visited
            )

            raise ValueError(
                "Route contains nodes "
                "unreachable from root: "
                f"{unreachable}"
            )

        # ----------------------------------------------------
        # Atom identity consistency.
        # ----------------------------------------------------

        if validate_atom_map:

            rebuilt = {}

            for node in (
                self.iter_mol_nodes()
            ):

                for atom in (
                    node.GetAtoms()
                ):

                    route_ink = (
                        get_atom_int_prop(
                            atom,
                            ROUTE_INK,
                        )
                    )

                    mol_ink = (
                        get_atom_int_prop(
                            atom,
                            MOL_INK,
                        )
                    )

                    if (
                        route_ink is None
                        or mol_ink is None
                    ):
                        raise ValueError(
                            f"{node.get_id()} "
                            f"atom {atom.GetIdx()} "
                            "is missing ROUTE_INK "
                            "or MOL_INK."
                        )

                    rebuilt.setdefault(
                        route_ink,
                        [],
                    ).append(
                        (
                            node.get_id(),
                            mol_ink,
                        )
                    )

            current_normalized = {
                int(route_ink): sorted(
                    (
                        str(node_id),
                        int(mol_ink),
                    )
                    for (
                        node_id,
                        mol_ink,
                    )
                    in occurrences
                )
                for (
                    route_ink,
                    occurrences,
                )
                in self.atom_map_info.items()
            }

            rebuilt_normalized = {
                int(route_ink): sorted(
                    occurrences
                )
                for (
                    route_ink,
                    occurrences,
                )
                in rebuilt.items()
            }

            if (
                current_normalized
                != rebuilt_normalized
            ):
                raise ValueError(
                    "atom_map_info is "
                    "inconsistent with "
                    "MolNode atom properties."
                )

    # ========================================================
    # Representation
    # ========================================================

    def __str__(
        self,
    ) -> str:

        if not self.nodes:

            return (
                "Route("
                "root=None, "
                "n_nodes=0, "
                "depth=None"
                ")"
            )

        return (
            "Route("
            f"root={self.get_root_smi()}, "
            f"n_nodes={len(self.nodes)}, "
            f"depth={self.depth}"
            ")"
        )

    def __repr__(
        self,
    ) -> str:

        return self.__str__()


# ============================================================
# Public exports
# ============================================================

__all__ = [
    "MOL_INK",
    "ROUTE_INK",
    "TMP_ROUTE_INDEX",
    "ORIG_ATOM_IDX",
    "set_atom_prop",
    "get_atom_int_prop",
    "clear_atom_prop",
    "SetAtomProp",
    "GetAtomIntProp",
    "ClearAtomProp",
    "MolNode",
    "RxnNode",
    "RouteNode",
    "SynthesisRoute",
]