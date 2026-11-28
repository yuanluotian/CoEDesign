# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss


@register_loss("docking_pose_v2")
class DockingPosseV2Loss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.eos_idx = task.dictionary.eos()
        self.bos_idx = task.dictionary.bos()
        self.padding_idx = task.dictionary.pad()
        self.activate_edit_direction = task.activate_edit_direction
        self.activate_edit_site = task.activate_edit_site
        self.activate_rotation = task.activate_rotation
        self.activate_translation = task.activate_translation
        self.activate_torsion = task.activate_torsion
        self.activate_edit_frag = task.activate_edit_frag

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """

        net_output = model(**sample["net_input"])
        cross_distance_predict, holo_distance_predict, coord_predict, prmsd_predict, cross_rep, \
            direction_logits, site_logits, translation_logits, rotation_logits, torsion_logits, frag_logits = net_output
        

        # print("mol_src_tokens", sample["net_input"]["mol_src_tokens"].shape)
        # print("mol_src_tokens", sample["net_input"]["mol_src_tokens"][:3])
        
        # print("task",sample['target']["task"].shape)


        # print("pred direction",direction_logits.shape)
        # print("pred site",site_logits.shape)
        # print("pred translation",translation_logits.shape)
        # print("pred rotation",rotation_logits.shape)
        # print("pred torsion",torsion_logits.shape)

        # print("sites",sample['target']['edit_sites'].shape)
        # print("sites",sample['target']['edit_sites'][:3])
        # print("site masks",sample['target']['edit_site_masks'].shape)
        # print("site masks",sample['target']['edit_site_masks'][:3])
        # print("translations",sample['target']["translations"].shape)
        # print("rotations",sample['target']["torsions"])
        # exit()
        # print("directions",sample['target']["edit_directions"].shape)
        # print("torsions",sample['target']["torsions"])
        # print("torsion masks",sample['target']["torsion_masks"].shape)
        # print("indexs",sample['target']["indexs"])
        # exit()

        task0_index = sample['target']["task"]==0
        task1_index = sample['target']["task"]==1

        # translation
        if self.activate_translation:
            translation_loss = F.mse_loss(torch.flatten(translation_logits[task0_index]), torch.flatten(sample['target']["translations"][task0_index]).type(torch.half), reduction="sum")
            translation_loss_data = translation_loss.data
        else:
            translation_loss = 0
            translation_loss_data = 0

        # rotation
        if self.activate_rotation:
            rotation_loss = F.mse_loss(torch.flatten(rotation_logits[task0_index]), torch.flatten(sample['target']["rotations"][task0_index]).type(torch.half), reduction="sum")
            rotation_loss_data = rotation_loss.data
        else:
            rotation_loss = 0
            rotation_loss_data = 0

        # torsion
        if self.activate_torsion:
            torsion_index = torch.flatten(sample['target']["torsion_masks"][task0_index])==1
            torsion_loss = F.mse_loss(torch.flatten(torsion_logits[task0_index])[torsion_index], torch.flatten(sample['target']["torsions"][task0_index])[torsion_index].type(torch.half), reduction="sum")
            torsion_loss_data = torsion_loss.data
        else:
            torsion_loss = 0
            torsion_loss_data = 0

        ce_loss =  nn.CrossEntropyLoss(reduction="sum")

        # edit site
        if self.activate_edit_site:
            edit_site_index = torch.flatten(sample['target']['edit_site_masks'][task1_index]) == 1
            edit_site_loss = ce_loss(torch.flatten(site_logits[task1_index], end_dim=1)[edit_site_index], torch.flatten(sample['target']['edit_sites'][task1_index])[edit_site_index])
            edit_site_loss_data = edit_site_loss.data
        else:
            edit_site_loss = 0
            edit_site_loss_data = 0

        # edit direction
        if self.activate_edit_direction:
            edit_direction_loss = ce_loss(direction_logits[task1_index], sample['target']["edit_directions"][task1_index].squeeze(dim=1))
            edit_direction_loss_data = edit_direction_loss.data
        else:
            edit_direction_loss = 0
            edit_direction_loss_data = 0

        if self.activate_edit_frag:
            edit_frag_loss = F.mse_loss(torch.flatten(frag_logits[task1_index]), torch.flatten(sample['target']["edit_frags"][task1_index]).type(torch.half), reduction="sum")
            edit_frag_loss_data = edit_frag_loss.data
        else:
            edit_frag_loss = 0
            edit_frag_loss_data = 0

        loss = translation_loss + rotation_loss + torsion_loss + edit_site_loss + edit_direction_loss + edit_frag_loss * 0.1

        # translation_loss.backward()
        # rotation_loss.backward()
        # torsion_loss.backward()
        # edit_site_loss.backward()
        # edit_direction_loss.backward()

        # print(translation_loss)
        # print(rotation_loss)
        # print(torsion_loss)
        # print(edit_site_loss)
        # print(edit_direction_loss)
        # loss.backward()
        # exit()

        ### distance loss
        distance_mask = sample["target"]["distance_target"].ne(0) # 0 is padding
        if self.args.dist_threshold > 0:
            distance_mask &= sample["target"]["distance_target"] < self.args.dist_threshold
        distance_predict = cross_distance_predict[distance_mask]
        distance_target =  sample["target"]["distance_target"][distance_mask]
        distance_loss = F.mse_loss(
            distance_predict.float(), 
            distance_target.float(), 
            reduction="mean")
        
        ### holo distance loss
        token_mask = sample["net_input"]["mol_src_tokens"].ne(self.padding_idx) & \
                     sample["net_input"]["mol_src_tokens"].ne(self.eos_idx) & \
                     sample["net_input"]["mol_src_tokens"].ne(self.bos_idx)
        holo_distance_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(1)
        holo_distance_predict = holo_distance_predict[holo_distance_mask]
        holo_distance_target =  sample["target"]["holo_distance_target"][holo_distance_mask]
        holo_distance_loss = F.smooth_l1_loss(
            holo_distance_predict.float(), 
            holo_distance_target.float(),
            reduction="mean",
            beta=1.0,
            )

        ### coord loss
        coord_target = sample["target"]["holo_coord"]
        coord_mask = coord_target.ne(0)  # 0 is padding
        coord_loss = (((coord_predict - coord_target)**2).sum(dim=[1,2]) / coord_mask[:,:,0].sum(dim=-1)).sqrt().mean()

        ### prmsd loss
        tick = 0.25
        max_bins = 32 
        token_mask = coord_mask[:,:,0]
        prmsd_target = ((coord_predict - coord_target)**2 * coord_mask).sum(dim=-1).sqrt()
        prmsd_target = (prmsd_target / tick).long()
        prmsd_target[prmsd_target >= (max_bins - 1)] = max_bins - 1
        prmsd_target[prmsd_target < 0] = 0
        prmsd_logit = F.softmax(prmsd_predict.float(), dim=-1)   # BS, N, MAX_BINS
        prmsd_predict = F.log_softmax(prmsd_predict.float(), dim=-1)   # BS, N, MAX_BINS
        prmsd_loss = F.nll_loss(
            prmsd_predict[token_mask],
            prmsd_target[token_mask],
            reduction="mean",
        )

        # loss = distance_loss + holo_distance_loss + coord_loss + + prmsd_loss*0.1

        weight = torch.arange(max_bins,).type_as(prmsd_logit).unsqueeze(0) + tick / 2
        prmsd_score = (prmsd_logit * weight).sum(dim=-1).mean(dim=-1)

        sample_size = sample["target"]["holo_coord"].size(0)
        logging_output = {
            "loss": loss.data,
            "cross_distance_loss": distance_loss.data,
            "distance_loss": holo_distance_loss.data,
            "coord_loss": coord_loss.data,
            "prmsd_loss": prmsd_loss.data,
            "prmsd_score": prmsd_score.data,
            "bsz": sample_size,
            "sample_size": 1,
            "coord_predict": coord_predict.data,   # last iteration
            "coord_target": sample["target"]["holo_coord"].data,
            "translation_loss": translation_loss_data,
            "rotation_loss": rotation_loss_data,
            "torsion_loss": torsion_loss_data,
            "edit_site_loss": edit_site_loss_data,
            "edit_direction_loss": edit_direction_loss_data,
            "edit_frag_loss": edit_frag_loss_data
        }
        if not self.training:
            logging_output["smi_name"] = sample["smi_name"]
            logging_output["pocket_name"] = sample["pocket_name"]
            logging_output["coord_predict"] = coord_predict.data.detach().cpu()
            logging_output["prmsd_score"] = prmsd_score.data.detach().cpu()
            logging_output["atoms"] = sample["net_input"]["mol_src_tokens"].data.detach().cpu()
            logging_output["pocket_atoms"] = sample["net_input"]["pocket_src_tokens"].data.detach().cpu()
            logging_output["coordinates"] = sample["net_input"]["mol_src_coord"].data.detach().cpu()
            logging_output["holo_coordinates"] = sample["target"]["holo_coord"].data.detach().cpu()
            logging_output["pocket_coordinates"] = sample["net_input"]["pocket_src_coord"].data.detach().cpu()
            logging_output["holo_center_coordinates"] = sample["holo_center_coordinates"].data.detach().cpu()

        return loss, sample_size, logging_output
        

    @staticmethod
    def reduce_metrics(logging_outputs, split='valid') -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics.log_scalar(
            "loss", loss_sum / sample_size, sample_size, round=3
        )
        metrics.log_scalar(
            f"{split}_loss", loss_sum / sample_size, sample_size, round=3
        )
        cross_distance_loss = sum(log.get("cross_distance_loss", 0) for log in logging_outputs)
        if cross_distance_loss > 0:
            metrics.log_scalar(
                "cross_distance_loss", cross_distance_loss / sample_size, sample_size, round=3
            )
        distance_loss = sum(log.get("distance_loss", 0) for log in logging_outputs)
        if distance_loss > 0:
            metrics.log_scalar(
                "distance_loss", distance_loss / sample_size, sample_size, round=3
            )
        coord_loss = sum(log.get("coord_loss", 0) for log in logging_outputs)
        if coord_loss > 0:
            coord_predict = [log.get("coord_predict")[i].cpu().numpy() for log in logging_outputs for i in range(log.get("coord_predict").size(0))]
            coord_target = [log.get("coord_target")[i].cpu().numpy() for log in logging_outputs for i in range(log.get("coord_target").size(0))]
            metrics.log_scalar(
                "coord_loss", coord_loss / sample_size, sample_size, round=3
            )
            rmsd_list = [RMSD(_predict, _target) for _predict,_target in zip(coord_predict, coord_target)]
            metrics.log_scalar(
                "RMSD", np.mean(rmsd_list), sample_size, round=3
            )
        prmsd_loss = sum(log.get("prmsd_loss", 0) for log in logging_outputs)
        if prmsd_loss > 0:
            metrics.log_scalar(
                "prmsd_loss", prmsd_loss / sample_size, sample_size, round=3
            )
        translation_loss = sum(log.get("translation_loss", 0) for log in logging_outputs)
        rotation_loss = sum(log.get("rotation_loss", 0) for log in logging_outputs)
        torsion_loss = sum(log.get("torsion_loss", 0) for log in logging_outputs)
        if translation_loss>0:
            metrics.log_scalar(
                "translation_loss",  translation_loss / sample_size, sample_size, round=3
            )
        if rotation_loss>0:
            metrics.log_scalar(
                "rotation_loss",  rotation_loss / sample_size, sample_size, round=3
            )
        if torsion_loss>0:
            metrics.log_scalar(
                "torsion_loss",  torsion_loss / sample_size, sample_size, round=3
            )
        edit_site_loss = sum(log.get("edit_site_loss", 0) for log in logging_outputs)
        edit_direction_loss = sum(log.get("edit_direction_loss", 0) for log in logging_outputs)
        edit_frag_loss = sum(log.get("edit_frag_loss", 0) for log in logging_outputs)
        if edit_site_loss>0:
            metrics.log_scalar(
                "edit_site_loss",  edit_site_loss / sample_size, sample_size, round=3
            )
        if edit_direction_loss>0:
            metrics.log_scalar(
                "edit_direction_loss",  edit_direction_loss / sample_size, sample_size, round=3
            )
        if edit_frag_loss>0:
            metrics.log_scalar(
                "edit_frag_loss",  edit_frag_loss / sample_size, sample_size, round=3
            )


    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return False

@register_loss("docking_pose_v2_infer")
class DockingPosseV2LossInfer(DockingPosseV2Loss):
    def __init__(self, task):
        super().__init__(task)

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        net_output = model(**sample["net_input"])
        cross_distance_predict, holo_distance_predict, coord_predict, prmsd_predict, cross_rep, \
            direction_logits, site_logits, translation_logits, rotation_logits, torsion_logits, frag_logits = net_output
        
        direction_logits = F.softmax(direction_logits, dim=-1)
        site_logits = F.softmax(site_logits, dim=-1)

        return direction_logits, site_logits, frag_logits


def RMSD(coord_predict, coord_target):
    mask = coord_target != 0
    rmsd = np.sqrt(np.sum(((coord_predict - coord_target) ** 2) * mask) / (mask[:,0].sum()))
    return rmsd
