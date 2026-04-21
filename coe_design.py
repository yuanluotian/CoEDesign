import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import os
import csv
import json
import time
import shutil
import random
import pickle
import subprocess
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed

from retro import RetroModule, PseudoRetroModule
from vector import QueueDict, References, Evolution, OptimizationStep
from utils.surrogate import SurrogateModel
from diffdock import inference_diffdock_trajectroy
from utils.tools import load_pickle, flatten_list, fold_list, save_pickle
from rtmscore import batch_rtmscore_func
from unimol import inference_unimol
from pose_align import pose_align

L_M = {"REMOVAL": 0, "REPLACEMENT": 1, "EXTENSION": 2}
L_RM = {0: "REMOVAL", 1: "REPLACEMENT", 2: "EXTENSION"}


class CoeDesign:
    def __init__(self, opt):
        self.opt = opt
        self.num_cores = opt.num_cores
        self.device0 = opt.device0

        self.ppath = opt.ppath
        self.save_path = opt.save_path
        self.data_path = opt.data_path
        self.tmp_path = os.path.join(self.save_path, "tmp")
        self.pose_path = os.path.join(self.save_path, "poses")
        self.state_path = os.path.join(self.save_path, "states")
        self.cache_path = os.path.join(self.save_path, "cache")
        self.report_path = os.path.join(self.save_path, "reports")
        self.protein_file = opt.protein_file

        self._ensure_dirs(
            self.save_path,
            self.tmp_path,
            self.pose_path,
            self.state_path,
            self.cache_path,
            self.report_path,
        )

        if opt.pseudo_retro:
            self.retro_module = PseudoRetroModule(opt)
        else:
            self.retro_module = RetroModule(opt)
        logger.info(self.retro_module)

        self.warmup_epochs = opt.warmup_epochs
        self.total_epochs = opt.total_epochs
        self.current_epoch = 1
        self.time_horizon = opt.time_horizon

        self.diffdock_python = opt.diffdock_python
        self.diffdock_trajectory_length = opt.diffdock_trajectory_length
        self.diffdock_log_file = os.path.join(self.save_path, "diffdock.log")
        self._touch(self.diffdock_log_file)

        self.qd = QueueDict()
        self.generated_mol_file_0 = os.path.join(self.save_path, "generated_mol_file_0.csv")
        self.generated_mol_file_1 = os.path.join(self.save_path, "generated_mol_file_1.csv")
        self.epoch_summary_file = os.path.join(self.report_path, "epoch_summary.csv")
        self.final_summary_file = os.path.join(self.report_path, "final_summary.json")
        self.pose_index = 0

        self._init_csv_files()

        self.references = References.load_csv(opt.reference_path, self.pose_path)
        logger.info(self.references)

        self.batch_size = opt.batch_size
        self.bucket_size = opt.bucket_size

        self.aff_surrogate = SurrogateModel(opt.device0, opt.surrogate_batch_size)
        logger.info(self.aff_surrogate)

        self.rtmscore_log_file = os.path.join(self.save_path, "rtmscore.log")
        self.rtmscore_python = opt.rtmscore_python
        self._touch(self.rtmscore_log_file)

        self.unimol_python = opt.unimol_python
        self.unimol_log_file = os.path.join(self.save_path, "unimol.log")
        self._touch(self.unimol_log_file)
        self.unimol_model_path = opt.unimol_model_path

        self.random_seed = getattr(opt, "seed", 2025)
        self.surrogate_topk_multiplier = getattr(opt, "surrogate_topk_multiplier", 100)
        self.diffdock_inference_step = getattr(opt, "diffdock_inference_step", 25)
        self.diffdock_num_process = getattr(opt, "diffdock_num_process", 3)
        self.diffdock_n_confs = getattr(opt, "diffdock_n_confs", 10)
        self.rtmscore_batch_size = getattr(opt, "rtmscore_batch_size", 100)
        self.unimol_num_cores = getattr(opt, "unimol_num_cores", 12)
        self.keep_top_qd = getattr(opt, "keep_top_qd", None)
        self.save_every_step = getattr(opt, "save_every_step", True)
        self.save_every_epoch = getattr(opt, "save_every_epoch", True)
        self.use_cache = getattr(opt, "use_cache", False)
        self.clear_tmp_each_epoch = getattr(opt, "clear_tmp_each_epoch", False)
        self.stop_after_first_step = getattr(opt, "stop_after_first_step", False)
        self.stop_after_first_epoch = getattr(opt, "stop_after_first_epoch", False)

        self._set_seed(self.random_seed)
        self._prepare_protein_esm()

    def _ensure_dirs(self, *dirs):
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def _touch(self, path):
        open(path, "a").close()

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _run_cmd(self, cmd, shell=True, check=False, capture_output=True, text=True):
        logger.info(cmd if isinstance(cmd, str) else " ".join(cmd))
        ret = subprocess.run(cmd, shell=shell, check=False, capture_output=capture_output, text=text)
        if check and ret.returncode != 0:
            raise RuntimeError(ret.stderr if ret.stderr else str(ret))
        return ret

    def _init_csv_files(self):
        if not os.path.exists(self.generated_mol_file_0):
            with open(self.generated_mol_file_0, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["SMILES"])
        if not os.path.exists(self.generated_mol_file_1):
            with open(self.generated_mol_file_1, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["SMILES", "RTMScore", "Pose path"])
        if not os.path.exists(self.epoch_summary_file):
            with open(self.epoch_summary_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "epoch",
                    "num_evolutions",
                    "num_steps",
                    "diffdock_success",
                    "diffdock_fail",
                    "rtmscore_success",
                    "rtmscore_fail",
                    "unimol_success",
                    "unimol_fail",
                    "route_edit_success",
                    "route_edit_fail",
                    "pose_align_success",
                    "pose_align_fail",
                    "positive_rtm_count",
                    "elapsed_sec",
                ])

    def _prepare_protein_esm(self):
        esm_file = self.protein_file.replace(".pdb", "_esm_embeds.pt")
        if not os.path.exists(esm_file):
            logger.info("Generating protein esm embeddings")
            cmd = (
                f"CUDA_VISIBLE_DEVICES={self.device0} "
                f"{self.diffdock_python} "
                f"{self.ppath}/diffdock/compute_protein_esm_embeds.py "
                f"--esm-checkpoint {os.path.join(self.data_path, 'checkpoints/diffdock/esm2_t33_650M_UR50D.pt')} "
                f"--protein-file {self.protein_file} "
                f"--diffdock-dir {os.path.join(self.ppath, 'diffdock')}"
            )
            self._run_cmd(cmd, shell=True, check=True)

    def _append_generated_mol0(self, smiles):
        with open(self.generated_mol_file_0, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([smiles])

    def _append_generated_mol1(self, smiles, rtmscore, pose_path):
        with open(self.generated_mol_file_1, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([smiles, rtmscore, pose_path])

    def _append_epoch_summary(self, row):
        with open(self.epoch_summary_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def _save_json(self, obj, path):
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    def _save_pickle(self, obj, path):
        with open(path, "wb") as f:
            pickle.dump(obj, f)

    def _copy_file(self, src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    def _get_step_uid(self, epoch, t, i, j):
        return f"epoch{epoch:04d}_step{t:04d}_evo{i:04d}_bucket{j:04d}"

    def _get_state_file(self, epoch, t):
        return os.path.join(self.state_path, f"epoch_{epoch:04d}_step_{t:04d}.pkl")

    def _get_epoch_report_file(self, epoch):
        return os.path.join(self.report_path, f"epoch_{epoch:04d}.json")

    def clear_tmp_dir(self):
        if os.path.basename(self.tmp_path) != "tmp":
            raise AssertionError("tmp dir name must be tmp")
        for name in os.listdir(self.tmp_path):
            p = os.path.join(self.tmp_path, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)

    def rtmscore_inference(self, mol2_list):
        if len(mol2_list) == 0:
            return []
        return batch_rtmscore_func(
            model_pt=os.path.join(self.data_path, "checkpoints/rtmscore/Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth"),
            lig_list=mol2_list,
            protein_pdb_path=self.protein_file,
            device=self.device0,
            batch_size=self.rtmscore_batch_size,
            num_cores=self.num_cores,
            log_file=self.rtmscore_log_file,
            tmp_dir=self.tmp_path,
            rtmscore_dir=os.path.join(self.ppath, "rtmscore"),
            rtmscore_python=self.rtmscore_python,
        )

    def inference(self):
        all_epoch_reports = []
        while self.current_epoch < self.total_epochs:
            epoch_start = time.time()
            if self.clear_tmp_each_epoch:
                self.clear_tmp_dir()
            logger.info("Start epoch {}".format(self.current_epoch))
            evolutions = self.start_evolutions()
            epoch_report = {
                "epoch": self.current_epoch,
                "time_horizon": self.time_horizon,
                "num_evolutions": sum(len(bucket) for bucket in evolutions),
                "steps": [],
            }
            for t in range(self.time_horizon):
                step_report = {
                    "t": t,
                    "start_time": time.time(),
                }
                self.start_optimization_step(evolutions)
                diffdock_stats = self.diffdock_trajectory(evolutions)
                unimol_stats = self.unimol_predict_site_and_direction(evolutions)
                route_stats = self.execute_syn_route_edit(evolutions)
                align_stats = self.pose_align(evolutions)
                self.commit_ongoing_steps(evolutions)
                step_report["diffdock"] = diffdock_stats
                step_report["unimol"] = unimol_stats
                step_report["route_edit"] = route_stats
                step_report["pose_align"] = align_stats
                step_report["positive_rtm_count"] = self.count_positive_rtmscore(evolutions)
                step_report["elapsed_sec"] = time.time() - step_report["start_time"]
                epoch_report["steps"].append(step_report)
                if self.save_every_step:
                    self._save_pickle(evolutions, self._get_state_file(self.current_epoch, t))
                if self.stop_after_first_step:
                    break
            epoch_report["elapsed_sec"] = time.time() - epoch_start
            all_epoch_reports.append(epoch_report)
            self.write_epoch_report(epoch_report)
            if self.save_every_epoch:
                self._save_json(epoch_report, self._get_epoch_report_file(self.current_epoch))
            self.current_epoch += 1
            if self.stop_after_first_epoch:
                break
        self.finalize(all_epoch_reports)
        return all_epoch_reports

    def count_positive_rtmscore(self, evolutions):
        c = 0
        for bucket in evolutions:
            for evolution in bucket:
                if len(evolution) == 0:
                    continue
                step = evolution.last_step()
                v = step.optimization.get("rtmscore", None)
                if v is not None and v > 0:
                    c += 1
        return c

    def write_epoch_report(self, epoch_report):
        diffdock_success = 0
        diffdock_fail = 0
        rtmscore_success = 0
        rtmscore_fail = 0
        unimol_success = 0
        unimol_fail = 0
        route_edit_success = 0
        route_edit_fail = 0
        pose_align_success = 0
        pose_align_fail = 0
        num_steps = len(epoch_report["steps"])
        for s in epoch_report["steps"]:
            diffdock_success += s["diffdock"]["success"]
            diffdock_fail += s["diffdock"]["fail"]
            rtmscore_success += s["diffdock"]["rtmscore_success"]
            rtmscore_fail += s["diffdock"]["rtmscore_fail"]
            unimol_success += s["unimol"]["success"]
            unimol_fail += s["unimol"]["fail"]
            route_edit_success += s["route_edit"]["success"]
            route_edit_fail += s["route_edit"]["fail"]
            pose_align_success += s["pose_align"]["success"]
            pose_align_fail += s["pose_align"]["fail"]
        row = [
            epoch_report["epoch"],
            epoch_report["num_evolutions"],
            num_steps,
            diffdock_success,
            diffdock_fail,
            rtmscore_success,
            rtmscore_fail,
            unimol_success,
            unimol_fail,
            route_edit_success,
            route_edit_fail,
            pose_align_success,
            pose_align_fail,
            epoch_report["steps"][-1]["positive_rtm_count"] if num_steps > 0 else 0,
            epoch_report["elapsed_sec"],
        ]
        self._append_epoch_summary(row)

    def finalize(self, all_epoch_reports):
        summary = {
            "num_epochs": len(all_epoch_reports),
            "epochs": all_epoch_reports,
            "generated_pose_count": self.pose_index,
        }
        self._save_json(summary, self.final_summary_file)

    def commit_ongoing_steps(self, evolutions):
        for bucket in evolutions:
            for evolution in bucket:
                if hasattr(evolution, "ongoing_step") and evolution.ongoing_step is not None:
                    evolution.append(evolution.ongoing_step)
                    evolution.ongoing_step = None

    def pose_align(self, evolutions):
        ongoing_steps = []
        align_mols_list = []
        to_align_mols_list = []
        atom_map_infos_list = []

        for bucket in evolutions:
            for evolution in bucket:
                ongoing_step = evolution.ongoing_step
                if ongoing_step is None:
                    continue
                routes = ongoing_step.optimization.get('edited syn routes', None)
                atom_maps = ongoing_step.optimization.get('edited syn routes atom mapping', None)
                mol = ongoing_step.optimization.get('mol', None)
                if routes and atom_maps and mol is not None:
                    ongoing_steps.append(ongoing_step)
                    align_mols_list.append([mol] * len(routes))
                    to_align_mols_list.append([s.processed_mol for s in routes])
                    atom_map_infos_list.append(atom_maps)

        if len(ongoing_steps) == 0:
            return {"success": 0, "fail": 0, "total": 0}

        align_mols, index = flatten_list(align_mols_list)
        to_align_mols, _ = flatten_list(to_align_mols_list)
        atom_map_infos, _ = flatten_list(atom_map_infos_list)

        aligned_mols = Parallel(n_jobs=self.num_cores, backend="multiprocessing")(
            delayed(self._safe_pose_align)(to_align_mol, align_mol, atom_map_info)
            for align_mol, to_align_mol, atom_map_info in tqdm(
                zip(align_mols, to_align_mols, atom_map_infos),
                total=len(align_mols),
                desc="pose align"
            )
        )

        aligned_mols_list = fold_list(aligned_mols, index)

        success = 0
        fail = 0
        for ongoing_step, group in zip(ongoing_steps, aligned_mols_list):
            ongoing_step.optimization['pose aligned mols'] = group
            ongoing_step.optimization['pose align success flags'] = [x is not None for x in group]
            success += sum(x is not None for x in group)
            fail += sum(x is None for x in group)
        return {"success": success, "fail": fail, "total": success + fail}

    def _safe_pose_align(self, to_align_mol, align_mol, atom_map_info):
        try:
            return pose_align(to_align_mol, align_mol, atom_map_info)
        except Exception as e:
            logger.exception(e)
            return None

    def execute_syn_route_edit(self, evolutions):
        def site_topk(atom_idx2logits, k=3):
            keys = list(atom_idx2logits.keys())
            keys = sorted(keys, key=lambda x: atom_idx2logits[x][0], reverse=True)
            return keys[:k]

        ongoing_steps = []
        mols = []
        sites = []

        for bucket in evolutions:
            for evolution in bucket:
                ongoing_step = evolution.ongoing_step
                if ongoing_step is None:
                    continue
                pose_path = ongoing_step.optimization.get('pose path', None)
                mol = ongoing_step.optimization.get('mol', None)
                atom_idx2logit = ongoing_step.optimization.get('atom idx2logit', None)
                if pose_path is not None and mol is not None and atom_idx2logit is not None and len(atom_idx2logit) > 0:
                    ongoing_steps.append(ongoing_step)
                    mols.append(mol)
                    sites.append(site_topk(atom_idx2logit))

        if len(ongoing_steps) == 0:
            return {"success": 0, "fail": 0, "total": 0}

        logger.info("retrosynthesis infer")
        syn_routes = self.retro_module.batch_retrosynthesis(mols, sites)

        def prob_extract_site_and_direction(step):
            d_logits = np.asarray(step.optimization['direction logits'], dtype=float)
            d_logits = np.clip(d_logits, 0.05, None)
            d_logits = d_logits / np.sum(d_logits)
            d_idx = np.random.choice(np.arange(3), 1, p=d_logits)[0]
            direction = L_RM[int(d_idx)]
            site = [max(step.optimization['atom idx2logit'].items(), key=lambda x: x[1][0])[0]]
            fp = step.optimization['frag fp logits']
            return site, direction, fp

        new_sites = []
        directions = []
        fps = []

        for ongoing_step, syn_route in zip(ongoing_steps, syn_routes):
            ongoing_step.source['syn route'] = syn_route
            site, direction, fp = prob_extract_site_and_direction(ongoing_step)
            ongoing_step.optimization['site'] = site
            ongoing_step.optimization['direction'] = direction
            new_sites.append(site)
            directions.append(direction)
            fps.append(fp)

        logger.info("syn route editing")
        tgt_syn_routes_list = self.retro_module.batch_edit_syn_route(
            syn_routes, new_sites, directions, fps
        )

        success = 0
        fail = 0
        for ongoing_step, ret in zip(ongoing_steps, tgt_syn_routes_list):
            if ret is None:
                ongoing_step.optimization['edited syn routes'] = None
                ongoing_step.optimization['edited syn routes atom mapping'] = None
                fail += 1
                continue
            new_syn_routes, new_atom_idx_map_old_atom_idxs = ret
            ongoing_step.optimization['edited syn routes'] = new_syn_routes
            ongoing_step.optimization['edited syn routes atom mapping'] = new_atom_idx_map_old_atom_idxs
            if new_syn_routes:
                success += 1
            else:
                fail += 1

        logger.info("syn route editing: {} failed out of {}".format(fail, len(tgt_syn_routes_list)))
        return {"success": success, "fail": fail, "total": len(tgt_syn_routes_list)}

    def unimol_predict_site_and_direction(self, evolutions):
        ongoing_steps = []
        inp_mol_poses = []
        for bucket in evolutions:
            for evolution in bucket:
                ongoing_step = evolution.ongoing_step
                if ongoing_step is None:
                    continue
                if ongoing_step.optimization.get('pose path', None) is not None:
                    ongoing_steps.append(ongoing_step)
                    inp_mol_poses.append(ongoing_step.optimization['pose path'])

        if len(ongoing_steps) == 0:
            return {"success": 0, "fail": 0, "total": 0}

        unimol_ret = inference_unimol(
            unimol_dir=os.path.join(self.ppath, "unimol/unimol"),
            unimol_python=self.unimol_python,
            unimol_log_file=self.unimol_log_file,
            tmp_dir=self.tmp_path,
            ligand_file_list=inp_mol_poses,
            protein_file=self.protein_file,
            num_cores=self.unimol_num_cores,
            unimol_model_path=self.unimol_model_path,
            unimol_mol_dict_path=os.path.join(os.path.split(self.unimol_model_path)[0], "dict_mol.txt"),
            unimol_pkt_dict_path=os.path.join(os.path.split(self.unimol_model_path)[0], "dict_pkt.txt"),
            device=self.device0
        )

        success = 0
        fail = 0
        for ret, ongoing_step in zip(unimol_ret, ongoing_steps):
            if ret['mol'] is not None:
                ongoing_step.optimization['mol'] = ret['mol']
                ongoing_step.optimization['frag fp logits'] = ret['frag fp logits']
                ongoing_step.optimization['direction logits'] = ret['direction logits']
                ongoing_step.optimization['atom idx2logit'] = ret['atom idx2logit']
                success += 1
            else:
                ongoing_step.optimization['mol'] = ret['mol']
                ongoing_step.optimization['frag fp logits'] = None
                ongoing_step.optimization['direction logits'] = None
                ongoing_step.optimization['atom idx2logit'] = None
                fail += 1
        return {"success": success, "fail": fail, "total": len(ongoing_steps)}

    def start_optimization_step(self, evolutions):
        for bucket in evolutions:
            for evolution in bucket:
                if len(evolution) == 0:
                    step = OptimizationStep.init_from_reference(evolution.reference)
                else:
                    step = OptimizationStep.init_from_last_step(evolution.last_step())
                evolution.ongoing_step = step

    def diffdock_trajectory(self, evolutions):
        ongoing_steps = []
        inp_mol_poses = []
        for bucket in evolutions:
            for evolution in bucket:
                ongoing_step = evolution.ongoing_step
                if ongoing_step is None:
                    continue
                ongoing_steps.append(ongoing_step)
                inp_mol_poses.append(ongoing_step.source['pose path'])

        if len(ongoing_steps) == 0:
            return {
                "success": 0,
                "fail": 0,
                "total": 0,
                "rtmscore_success": 0,
                "rtmscore_fail": 0,
            }

        logger.info("diffdock inference trajectory")
        traj_infos = inference_diffdock_trajectroy(
            protein_file=self.protein_file,
            ligand_files=inp_mol_poses,
            ret_dir=self.tmp_path,
            diffdock_ckpt=os.path.join(self.data_path, "checkpoints/diffdock"),
            log_file=self.diffdock_log_file,
            inference_step=self.diffdock_inference_step,
            num_process=self.diffdock_num_process,
            device=self.device0,
            n_confs=self.diffdock_n_confs,
            diffdock_dir=os.path.join(self.ppath, "diffdock"),
            diffdock_python=self.diffdock_python
        )

        valid_ongoing_steps = []
        rtmscore_batch = []
        diffdock_success = 0
        diffdock_fail = 0

        for ongoing_step, inp_mol_pose, traj_info in tqdm(
            zip(ongoing_steps, inp_mol_poses, traj_infos),
            total=len(ongoing_steps),
            desc="diffdock post-process"
        ):
            if traj_info['sdf'] is not None:
                diffdock_success += 1
                diffdock_sdf_file = traj_info['sdf']
                diffdock_trajectory = load_pickle(traj_info['trajectory'])[-self.diffdock_trajectory_length:]
                diffdock_traj_features = torch.load(traj_info['feature'])[-self.diffdock_trajectory_length:, :]
                ongoing_step.optimization['trajectory'] = diffdock_trajectory
                ongoing_step.optimization['trajectory_features'] = diffdock_traj_features
                ongoing_step.optimization['pose path'] = diffdock_sdf_file
                mol2_file = diffdock_sdf_file.replace(".sdf", ".mol2")
                self._run_cmd(f"obabel {diffdock_sdf_file} -omol2 -O{mol2_file}", shell=True, check=False)
                if os.path.isfile(mol2_file):
                    valid_ongoing_steps.append(ongoing_step)
                    rtmscore_batch.append(mol2_file)
                else:
                    ongoing_step.optimization['rtmscore'] = None
            else:
                diffdock_fail += 1
                ongoing_step.optimization['trajectory'] = None
                ongoing_step.optimization['trajectory_features'] = None
                ongoing_step.optimization['pose path'] = None
                ongoing_step.optimization['rtmscore'] = None

        logger.info("diffdock: {} failed out of {}".format(diffdock_fail, len(ongoing_steps)))
        logger.info("rtmscore inference")

        rtmscores = self.rtmscore_inference(rtmscore_batch)

        rtmscore_success = 0
        rtmscore_fail = 0

        for ongoing_step, rtmscore in zip(valid_ongoing_steps, rtmscores):
            ongoing_step.optimization['rtmscore'] = rtmscore
            if rtmscore is not None and rtmscore >= 0:
                rtmscore_success += 1
            else:
                rtmscore_fail += 1
            if rtmscore is not None and rtmscore > 0:
                pose_save_path = os.path.join(self.pose_path, "{}.sdf".format(self.pose_index))
                self._copy_file(ongoing_step.optimization['pose path'], pose_save_path)
                self.qd.append(ongoing_step.source['smiles'], (rtmscore, pose_save_path))
                self._append_generated_mol1(ongoing_step.source['smiles'], rtmscore, pose_save_path)
                self.pose_index += 1

        logger.info("rtmscore: {} failed out of {}".format(rtmscore_fail, len(valid_ongoing_steps)))

        return {
            "success": diffdock_success,
            "fail": diffdock_fail,
            "total": len(ongoing_steps),
            "rtmscore_success": rtmscore_success,
            "rtmscore_fail": rtmscore_fail,
        }

    def start_evolutions(self):
        random_ratio = max(1 - (self.current_epoch - 1) / self.warmup_epochs, 0.1)
        n_random = min(int(random_ratio * self.batch_size), int(self.batch_size))
        random_references = self.references.sample(n_random)

        n_prior = max(0, self.batch_size - n_random)
        p_references = self.references.sample(self.batch_size * self.surrogate_topk_multiplier)

        if n_prior > 0:
            _, _, indexs_1 = self.aff_surrogate.estimate(
                smiles_list=[r['smiles'] for r in p_references],
                topk=n_prior
            )
            prior_references = [p_references[i] for i in indexs_1]
        else:
            prior_references = []

        batch_references = random_references + prior_references
        assert len(batch_references) == self.batch_size

        vector = []
        for i in range(len(batch_references)):
            reference = batch_references[i]
            bucket = []
            for j in range(self.bucket_size):
                e = Evolution(reference)
                bucket.append(e)
                self._append_generated_mol0(reference['smiles'])
            vector.append(bucket)
        return vector

    def summarize_evolutions(self, evolutions):
        ret = []
        for i, bucket in enumerate(evolutions):
            for j, evolution in enumerate(bucket):
                item = {
                    "i": i,
                    "j": j,
                    "num_steps": len(evolution),
                }
                if len(evolution) > 0:
                    step = evolution.last_step()
                    item["smiles"] = step.source.get("smiles", None)
                    item["pose_path"] = step.optimization.get("pose path", None)
                    item["rtmscore"] = step.optimization.get("rtmscore", None)
                else:
                    item["smiles"] = evolution.reference.get("smiles", None)
                    item["pose_path"] = evolution.reference.get("pose path", None)
                    item["rtmscore"] = None
                ret.append(item)
        return ret

    def export_ranked_results(self, topk=None):
        items = []
        for smiles, vals in self.qd.items():
            if isinstance(vals, (list, tuple)) and len(vals) > 0:
                if isinstance(vals[0], (list, tuple)):
                    for v in vals:
                        if len(v) >= 2:
                            items.append({"smiles": smiles, "rtmscore": v[0], "pose_path": v[1]})
                elif len(vals) >= 2:
                    items.append({"smiles": smiles, "rtmscore": vals[0], "pose_path": vals[1]})
        items = sorted(items, key=lambda x: x["rtmscore"], reverse=True)
        if topk is not None:
            items = items[:topk]
        out_file = os.path.join(self.report_path, "ranked_results.csv")
        with open(out_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rank", "smiles", "rtmscore", "pose_path"])
            for rank, item in enumerate(items, start=1):
                writer.writerow([rank, item["smiles"], item["rtmscore"], item["pose_path"]])
        return out_file

    def load_state(self, path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def save_state(self, evolutions, epoch, step):
        self._save_pickle(evolutions, self._get_state_file(epoch, step))

    def infer_one_epoch(self):
        if self.clear_tmp_each_epoch:
            self.clear_tmp_dir()
        logger.info("Start epoch {}".format(self.current_epoch))
        epoch_start = time.time()
        evolutions = self.start_evolutions()
        epoch_report = {
            "epoch": self.current_epoch,
            "time_horizon": self.time_horizon,
            "num_evolutions": sum(len(bucket) for bucket in evolutions),
            "steps": [],
        }
        for t in range(self.time_horizon):
            step_report = {
                "t": t,
                "start_time": time.time(),
            }
            self.start_optimization_step(evolutions)
            diffdock_stats = self.diffdock_trajectory(evolutions)
            unimol_stats = self.unimol_predict_site_and_direction(evolutions)
            route_stats = self.execute_syn_route_edit(evolutions)
            align_stats = self.pose_align(evolutions)
            self.commit_ongoing_steps(evolutions)
            step_report["diffdock"] = diffdock_stats
            step_report["unimol"] = unimol_stats
            step_report["route_edit"] = route_stats
            step_report["pose_align"] = align_stats
            step_report["positive_rtm_count"] = self.count_positive_rtmscore(evolutions)
            step_report["elapsed_sec"] = time.time() - step_report["start_time"]
            epoch_report["steps"].append(step_report)
            if self.save_every_step:
                self.save_state(evolutions, self.current_epoch, t)
            if self.stop_after_first_step:
                break
        epoch_report["elapsed_sec"] = time.time() - epoch_start
        self.write_epoch_report(epoch_report)
        self._save_json(epoch_report, self._get_epoch_report_file(self.current_epoch))
        self.current_epoch += 1
        return evolutions, epoch_report

    def infer_and_export(self):
        reports = self.inference()
        ranked_file = self.export_ranked_results(topk=self.keep_top_qd)
        return {
            "reports": reports,
            "ranked_file": ranked_file,
            "summary_file": self.final_summary_file,
        }