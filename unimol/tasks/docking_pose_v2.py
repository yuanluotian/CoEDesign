# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import torch
import contextlib
from functools import lru_cache
from typing import Optional
from collections.abc import Iterable

import numpy as np

from unicore.data import (
    BaseWrapperDataset,
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    TokenizeDataset,
    IntTensorDataset,
    RightPadDataset2D,
    RawArrayDataset,
    RawLabelDataset,
    FromNumpyDataset,
    EpochShuffleDataset,
)
from unimol.data import (
    KeyDataset,
    LMDBDataset,
    ConformerSampleDockingPoseDataset,
    RightPadDatasetCoord,
    DistanceDataset,
    EdgeTypeDataset,
    CrossDistanceDataset,
    NormalizeDataset,
    NormalizeDockingPoseDataset,
    TTADockingPoseDataset,
    RightPadDatasetCross2D,
    CroppingPocketDataset,
    PrependAndAppend2DDataset,
    RemoveHydrogenPocketDataset,
    ReAlignLigandDataset,
)
from unicore import checkpoint_utils
from unicore.tasks import UnicoreTask, register_task
    
class CatTensorDataset(RawLabelDataset):
    @lru_cache(maxsize=16)
    def __getitem__(self, index):
        return self.labels[index]

    def __len__(self):
        return len(self.labels)

    def collater(self, samples):
        return torch.cat(samples, dim=0)

class IndexDataset(KeyDataset):
    def __init__(self, dataset):
        self.dataset = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        return (idx, )
                # len(self.dataset[idx]['atoms']) - self.dataset[idx]['atoms'].count("H"), 
                # len(self.dataset[idx]['edit_site']), 
                # len(self.dataset[idx]['edit_site_mask']), 
                # len(self.dataset[idx]['torsions']),
                # len(self.dataset[idx]['torsion_mask']),
                # len(self.dataset[idx]['torsion_arr0']),
                # )

class TensorDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        max_seq_len: int=512,
    ):
        self.dataset = dataset
        self.max_seq_len = max_seq_len

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        raw_data = self.dataset[index]
        assert len(raw_data) < self.max_seq_len and len(raw_data) > 0
        return torch.from_numpy(raw_data).unsqueeze(dim=0)
    
class FPTensorDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
    ):
        self.dataset = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        raw_data = self.dataset[index]
        return torch.from_numpy(raw_data).unsqueeze(dim=0)

class _TensorDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        max_seq_len: int=512,
    ):
        self.dataset = dataset
        self.max_seq_len = max_seq_len

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        raw_data = self.dataset[index]
        assert len(raw_data) < self.max_seq_len and len(raw_data) > 0
        return torch.from_numpy(raw_data)


def collate_tokens(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of 1d tensors into a padded 2d tensor."""
    size = max(v.size(0) for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    res = values[0].new(len(values), size).fill_(pad_idx)

    def copy_tensor(src, dst):
        assert dst.numel() == src.numel()
        dst.copy_(src)

    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v) :] if left_pad else res[i][: len(v)])
    return res

logger = logging.getLogger(__name__)

@register_task("docking_pose_v2")
class DockingPoseV2(UnicoreTask):
    """Task for training transformer auto-encoder models."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument(
            "data",
            help="downstream data path",
        )
        parser.add_argument(
            "--finetune-mol-model",
            default=None,
            type=str,
            help="pretrained molecular model path",
        )
        parser.add_argument(
            "--finetune-pocket-model",
            default=None,
            type=str,
            help="pretrained pocket model path",
        )
        parser.add_argument(
            "--conf-size",
            default=10,
            type=int,
            help='number of conformers generated with each molecule'
        )
        parser.add_argument(
            "--max-seq-len",
            default=1024,
            type=int,
            help='number of conformers generated with each molecule'
        )
        parser.add_argument(
            "--dist-threshold",
            type=float,
            default=8.0,
            help="threshold for the distance between the molecule and the pocket",
        )
        parser.add_argument(
            "--max-pocket-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a pocket",
        )  
        parser.add_argument("--activate-edit-frag", default=False, action='store_true')
        parser.add_argument("--activate-edit-direction", default=False, action='store_true')
        parser.add_argument("--activate-edit-site", default=False, action='store_true')
        parser.add_argument("--activate-rotation", default=False, action='store_true')
        parser.add_argument("--activate-translation", default=False, action='store_true')
        parser.add_argument("--activate-torsion", default=False, action='store_true')


        
    def __init__(self, args, dictionary, pocket_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.pocket_dictionary = pocket_dictionary
        self.seed = args.seed
        # add mask token
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        self.pocket_mask_idx = pocket_dictionary.add_symbol("[MASK]", is_special=True)
        self.activate_edit_direction = args.activate_edit_direction
        self.activate_edit_site = args.activate_edit_site
        self.activate_edit_frag = args.activate_edit_frag
        self.activate_rotation = args.activate_rotation
        self.activate_translation = args.activate_translation
        self.activate_torsion = args.activate_torsion

        assert self.activate_edit_direction or self.activate_edit_site or self.activate_rotation or self.activate_translation or self.activate_torsion
        
    @classmethod
    def setup_task(cls, args, **kwargs):
        mol_dictionary = Dictionary.load(os.path.join(args.data, "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(os.path.join(args.data, "dict_pkt.txt"))
        logger.info("ligand dictionary: {} types".format(len(mol_dictionary)))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, mol_dictionary, pocket_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        'smi','pocket','atoms','coordinates','pocket_atoms','pocket_coordinates','holo_coordinates','holo_pocket_coordinates','scaffold'
        Args:
            split (str): name of the data scoure (e.g., bppp)
        """
        data_path = os.path.join(self.args.data, split + '.lmdb')
        dataset = LMDBDataset(data_path)

        index_dataset = IndexDataset(dataset)
        task_dataset = KeyDataset(dataset, 'task')
        if self.activate_translation:
            translation_dataset = KeyDataset(dataset, 'translations')
        if self.activate_rotation:
            rotation_dataset = KeyDataset(dataset, 'rotations')
        if self.activate_torsion:
            torsion_dataset = KeyDataset(dataset, 'torsions')
            torsion_arr0_dataset = KeyDataset(dataset, 'torsion_arr0')
            torsion_arr1_dataset = KeyDataset(dataset, 'torsion_arr1')
            torsion_mask_dataset = KeyDataset(dataset, "torsion_mask")
        if self.activate_edit_site:
            edit_site_dataset = KeyDataset(dataset, 'edit_site')
            edit_site_mask_dataset = KeyDataset(dataset, "edit_site_mask")
        if self.activate_edit_direction:
            edit_direction_dataset = KeyDataset(dataset, 'edit_direction')
        if self.activate_edit_frag:
            edit_frag_dataset = KeyDataset(dataset, 'edit_frag')



        if split.startswith('train'):
            tgt_dataset = KeyDataset(dataset, 'target')
            smi_dataset = KeyDataset(dataset, 'smi')
            poc_dataset = KeyDataset(dataset, 'pocket')
            dataset = ConformerSampleDockingPoseDataset(dataset, self.args.seed, 'atoms', 'coordinates', 'pocket_atoms', 'pocket_coordinates', 'holo_coordinates', 'holo_pocket_coordinates', True)
        else:
            dataset = TTADockingPoseDataset(dataset, 'atoms', 'coordinates', 'pocket_atoms', 'pocket_coordinates', 'holo_coordinates', 'holo_pocket_coordinates', True, 1)
            tgt_dataset = KeyDataset(dataset, 'target')
            smi_dataset = KeyDataset(dataset, 'smi')
            poc_dataset = KeyDataset(dataset, 'pocket')


        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenPocketDataset(dataset, 'pocket_atoms', 'pocket_coordinates', 'holo_pocket_coordinates', True, True)
        dataset = CroppingPocketDataset(dataset, self.seed, 'pocket_atoms', 'pocket_coordinates', 'holo_pocket_coordinates', self.args.max_pocket_atoms)
        dataset = RemoveHydrogenPocketDataset(dataset, 'atoms', 'coordinates', 'holo_coordinates', True, True)
        
        apo_dataset = NormalizeDataset(dataset, 'coordinates')
        apo_dataset = NormalizeDataset(apo_dataset, 'pocket_coordinates')
        apo_dataset = ReAlignLigandDataset(dataset,'coordinates','pocket_coordinates')
        src_dataset = KeyDataset(apo_dataset, 'atoms')
        src_dataset = TokenizeDataset(src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len)
        coord_dataset = KeyDataset(apo_dataset, 'coordinates')
        src_dataset = PrependAndAppend(src_dataset, self.dictionary.bos(), self.dictionary.eos())


        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)

        src_pocket_dataset = KeyDataset(apo_dataset, 'pocket_atoms')
        src_pocket_dataset = TokenizeDataset(src_pocket_dataset, self.pocket_dictionary, max_seq_len=self.args.max_seq_len)
        coord_pocket_dataset = KeyDataset(apo_dataset, 'pocket_coordinates')
        src_pocket_dataset = PrependAndAppend(src_pocket_dataset, self.pocket_dictionary.bos(), self.pocket_dictionary.eos())
        pocket_edge_type = EdgeTypeDataset(src_pocket_dataset, len(self.pocket_dictionary))
        coord_pocket_dataset = FromNumpyDataset(coord_pocket_dataset)
        distance_pocket_dataset = DistanceDataset(coord_pocket_dataset)
        coord_pocket_dataset = PrependAndAppend(coord_pocket_dataset, 0.0, 0.0)
        distance_pocket_dataset = PrependAndAppend2DDataset(distance_pocket_dataset, 0.0)

        holo_dataset = NormalizeDockingPoseDataset(dataset, 'holo_coordinates', 'holo_pocket_coordinates', 'holo_center_coordinates')
        holo_coord_dataset = KeyDataset(holo_dataset, 'holo_coordinates')
        holo_coord_dataset = FromNumpyDataset(holo_coord_dataset)
        holo_coord_pocket_dataset = KeyDataset(holo_dataset, 'holo_pocket_coordinates')
        holo_coord_pocket_dataset = FromNumpyDataset(holo_coord_pocket_dataset)

        holo_cross_distance_dataset = CrossDistanceDataset(holo_coord_dataset, holo_coord_pocket_dataset)

        holo_distance_dataset = DistanceDataset(holo_coord_dataset)
        holo_coord_dataset = PrependAndAppend(holo_coord_dataset, 0.0, 0.0)
        holo_distance_dataset = PrependAndAppend2DDataset(holo_distance_dataset, 0.0)
        holo_coord_pocket_dataset = PrependAndAppend(holo_coord_pocket_dataset, 0.0, 0.0)
        holo_cross_distance_dataset = PrependAndAppend2DDataset(holo_cross_distance_dataset, 0.0)

        holo_center_coordinates = KeyDataset(holo_dataset, 'holo_center_coordinates')
        holo_center_coordinates = FromNumpyDataset(holo_center_coordinates)

        task_dataset = IntTensorDataset(task_dataset, max_seq_len=self.args.max_seq_len)


        if self.activate_translation:
            translation_dataset = TensorDataset(translation_dataset, max_seq_len=self.args.max_seq_len)
        if self.activate_rotation:
            rotation_dataset = TensorDataset(rotation_dataset, max_seq_len=self.args.max_seq_len)
        if self.activate_torsion:
            torsion_dataset = _TensorDataset(torsion_dataset, max_seq_len=self.args.max_seq_len)
            torsion_arr0_dataset = _TensorDataset(torsion_arr0_dataset, max_seq_len=self.args.max_seq_len)
            torsion_arr1_dataset = _TensorDataset(torsion_arr1_dataset, max_seq_len=self.args.max_seq_len)
            torsion_mask_dataset = _TensorDataset(torsion_mask_dataset, max_seq_len=self.args.max_seq_len)
        
        if self.activate_edit_site:
            edit_site_dataset = _TensorDataset(edit_site_dataset, max_seq_len=self.args.max_seq_len)
            edit_site_dataset = PrependAndAppend(edit_site_dataset, 0, 0)
            edit_site_mask_dataset = _TensorDataset(edit_site_mask_dataset, max_seq_len=self.args.max_seq_len)
            edit_site_mask_dataset = PrependAndAppend(edit_site_mask_dataset, 0, 0)
        if self.activate_edit_direction:
            edit_direction_dataset = IntTensorDataset(edit_direction_dataset, max_seq_len=self.args.max_seq_len)
        if self.activate_edit_frag:
            edit_frag_dataset = FPTensorDataset(edit_frag_dataset)

        _net_input = {
            "mol_src_tokens": RightPadDataset(
                src_dataset,
                pad_idx=self.dictionary.pad(),
            ),
            "mol_src_coord": RightPadDatasetCoord(
                coord_dataset,
                pad_idx=0,
            ),
            "mol_src_distance": RightPadDataset2D(
                distance_dataset,
                pad_idx=0,
            ),
            "mol_src_edge_type": RightPadDataset2D(
                edge_type,
                pad_idx=0,
            ),
            "pocket_src_tokens": RightPadDataset(
                src_pocket_dataset,
                pad_idx=self.pocket_dictionary.pad(),
            ),
            "pocket_src_coord": RightPadDatasetCoord(
                coord_pocket_dataset,
                pad_idx=0,
            ),
            "pocket_src_distance": RightPadDataset2D(
                distance_pocket_dataset,
                pad_idx=0,
            ),
            "pocket_src_edge_type": RightPadDataset2D(
                pocket_edge_type,
                pad_idx=0,
            ),
        }
        if self.activate_torsion:
            _net_input["torsion_arr0"] = RightPadDataset(
                    torsion_arr0_dataset,
                    pad_idx=0
                )
            _net_input["torsion_arr1"] = RightPadDataset(
                torsion_arr1_dataset,
                pad_idx=0
            )

        _target = {
            "distance_target": RightPadDatasetCross2D(holo_cross_distance_dataset, pad_idx=0),
            "holo_coord": RightPadDatasetCoord(holo_coord_dataset, pad_idx=0),
            "holo_distance_target": RightPadDataset2D(holo_distance_dataset, pad_idx=0),
            "task": CatTensorDataset(task_dataset),
            "indexs": RawArrayDataset(index_dataset)
        }
        if self.activate_translation: _target["translations"] = CatTensorDataset(translation_dataset)
        if self.activate_rotation: _target['rotations'] = CatTensorDataset(rotation_dataset)
        if self.activate_torsion:
            _target["torsions"] = RightPadDataset(torsion_dataset, 0)
            _target["torsion_masks"] = RightPadDataset(torsion_mask_dataset, 0)
        if self.activate_edit_site:
            _target["edit_sites"] = RightPadDataset(edit_site_dataset, 0)
            _target["edit_site_masks"] = RightPadDataset(edit_site_mask_dataset, 0)
        if self.activate_edit_direction:
            _target["edit_directions"] = CatTensorDataset(edit_direction_dataset)
        if self.activate_edit_frag: _target['edit_frags'] = CatTensorDataset(edit_frag_dataset)

        nest_dataset = NestedDictionaryDataset(
                {
                    "net_input": _net_input,


                    "target": _target,



                    "smi_name": RawArrayDataset(
                        smi_dataset
                    ),
                    "pocket_name": RawArrayDataset(
                        poc_dataset
                    ),
                    "holo_coord": RightPadDatasetCoord(
                        holo_coord_dataset,
                        pad_idx=0,
                    ),
                    "holo_coord_pocket": RightPadDatasetCoord(
                        holo_coord_pocket_dataset,
                        pad_idx=0,
                    ),
                    "holo_center_coordinates": RightPadDataset(
                        holo_center_coordinates,
                        pad_idx=0,
                    ),
                },
            )

        if split.startswith('train'):
            nest_dataset = EpochShuffleDataset(nest_dataset, len(nest_dataset), self.args.seed)
        self.datasets[split] = nest_dataset
    
    def build_model(self, args):
        from unicore import models
        model = models.build_model(args, self)
        state = checkpoint_utils.load_checkpoint_to_cpu("/home/luotian/data/CoeDesign/checkpoints/1114_unimol_without_finetune_pair_encoder/checkpoint_best.pt")
        model.load_state_dict(state["model"], strict=False)

        # if args.finetune_mol_model is not None:
        #     print("load pretrain model weight from...", args.finetune_mol_model)
        #     state = checkpoint_utils.load_checkpoint_to_cpu(
        #         args.finetune_mol_model, 
        #     )
        #     model.mol_model.load_state_dict(state["model"], strict=False)
        # if args.finetune_pocket_model is not None:
        #     print("load pretrain model weight from...", args.finetune_pocket_model)
        #     state = checkpoint_utils.load_checkpoint_to_cpu(
        #         args.finetune_pocket_model, 
        #     )
        #     model.pocket_model.load_state_dict(state["model"], strict=False)
        return model
