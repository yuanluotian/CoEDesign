import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import os
import json
import time
import copy
import random
import shutil
import pickle
import subprocess
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from joblib import Parallel, delayed

from retro import RetroModule, PseudoRetroModule
from VINA import batch_VINA_dock_func
from utils.surrogate import SurrogateModel
from DTI import batch_DTI_func
from utils.tools import flatten_list, fold_list
from diffdock import diffdock_inference


def subp_run(cmd, logger=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if logger is None:
        if not r.stderr.startswith("1 molecule converted"):
            if r.stdout.strip() != "":
                print(r.stdout.strip())
            if r.stderr.strip() != "":
                print(r.stderr.strip())
    else:
        if not r.stderr.startswith("1 molecule converted"):
            if r.stdout.strip() != "":
                logger.debug(r.stdout.strip())
            if r.stderr.strip() != "":
                logger.error(r.stderr.strip())
    return r.returncode


def process_pdbqts_to_mol2s(ret):
    _ret = []
    for i in range(1, 10):
        try:
            _pdbqt = os.path.join(ret['dir'], f"pocket_user_defined_docking{i}.pdbqt")
            _mol2 = _pdbqt.replace(".pdbqt", ".mol2")
            if os.path.isfile(_pdbqt):
                subp_run(f"/usr/bin/obabel -ipdbqt {_pdbqt} -omol2 -O{_mol2}")
            if os.path.isfile(_mol2):
                _ret.append(_mol2)
        except Exception:
            continue
    return _ret


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


class References:
    def __init__(self):
        self.library = []

    @classmethod
    def load_csv(cls, csv_path):
        rs = cls()
        lines = open(csv_path, "r").read().splitlines()
        for line in lines[1:]:
            smi, site = line.split(",")
            site = tuple(map(int, site.split()))
            _d = {
                "index": len(rs.library),
                "smiles": smi,
                "site": site,
                "n visit": 0,
                "rtmscore": None,
                "pose path": None
            }
            rs.library.append(_d)
        return rs

    def __str__(self):
        return "{} reference molecules".format(len(self.library))

    def __repr__(self):
        return self.__str__()

    def __len__(self):
        return len(self.library)

    def sample(self, _n):
        _indexs = np.arange(len(self))
        np.random.shuffle(_indexs)
        __indexs = _indexs[:_n]
        return [copy.deepcopy(self.library[__i]) for __i in __indexs]


class QueueDict:
    def __init__(self, max_len=50000):
        self._dict = {}
        self.length = 0
        self.max_len = max_len

    def append(self, k, v):
        if k in self._dict:
            self._dict[k] = v
            return
        if self.length >= self.max_len:
            _k = min(self._dict.keys(), key=lambda x: self._dict[x][0])
            self._dict.pop(_k)
            self.length -= 1
        self._dict[k] = v
        self.length += 1

    def __getitem__(self, _k):
        if _k in self._dict:
            return self._dict[_k]
        return None

    def reset(self):
        self._dict = {}
        self.length = 0

    def to_train_data(self):
        smis, scores = [], []
        for smi, (score, path) in self._dict.items():
            smis.append(smi)
            scores.append(score)
        return smis, scores

    def to_sorted_list(self, reverse=True):
        ret = []
        for smi, (score, path) in self._dict.items():
            ret.append((smi, score, path))
        ret = sorted(ret, key=lambda x: x[1], reverse=reverse)
        return ret

    def save_csv(self, path):
        lines = ["SMILES,Score,Pose path\n"]
        for smi, score, pose_path in self.to_sorted_list():
            lines.append(f"{smi},{score},{pose_path}\n")
        open(path, "w").writelines(lines)


class Evolution:
    def __init__(self, reference):
        self.trace = {}
        self.length = 0
        self.reference = reference
        self.ongoing_step = None

    def __len__(self):
        return self.length

    def last_step(self):
        if self.length == 0:
            return None
        return self.trace[self.length - 1]

    def append_step(self, _step):
        self.trace[self.length] = _step
        self.length += 1

    def reset_buffer(self):
        self.ongoing_step = None

    def to_dict(self):
        return {
            "length": self.length,
            "reference": self.reference,
            "trace": {k: v.to_dict() for k, v in self.trace.items()}
        }


class OptimizationStep:
    def __init__(self):
        self.source = {}
        self.target = {}
        self.optimization = {
            "site": [],
            "direction": None,
            "edited syn routes": [],
            "selected syn routes": None,
            "selected syn route score": None,
            "diffdock pose path": None,
            "diffdock raw output": None,
        }

    @classmethod
    def init_from_reference(cls, reference):
        _step = cls()
        _step.source['smiles'] = reference['smiles']
        _step.source['pose path'] = reference['pose path']
        _step.source['rtmscore'] = reference['rtmscore']
        _step.optimization['site'] = reference['site']
        return _step

    @classmethod
    def init_from_last_step(cls, _step):
        __step = cls()
        __step.source['smiles'] = _step.target['smiles']
        __step.source['pose path'] = _step.target['pose path']
        __step.source['rtmscore'] = _step.target['rtmscore']
        return __step

    def to_dict(self):
        return {
            "source": self.source,
            "target": self.target,
            "optimization": self._serialize_optimization()
        }

    def _serialize_optimization(self):
        ret = {}
        for k, v in self.optimization.items():
            if k == "edited syn routes":
                _tmp = []
                for x in v:
                    _tmp.append({
                        "processed_smiles": getattr(x, "processed_smiles", None),
                        "repr": str(x)
                    })
                ret[k] = _tmp
            elif k == "selected syn routes":
                if v is None:
                    ret[k] = None
                else:
                    ret[k] = {
                        "processed_smiles": getattr(v, "processed_smiles", None),
                        "repr": str(v)
                    }
            else:
                ret[k] = v
        return ret


class coedesign:
    def __init__(self, opt):
        self.opt = opt
        self.num_cores = opt.num_cores
        self.save_path = opt.save_path
        self.tmp_path = opt.tmp_path
        ensure_dir(self.save_path)
        ensure_dir(self.tmp_path)
        ensure_dir(os.path.join(self.save_path, "poses"))
        ensure_dir(os.path.join(self.save_path, "states"))
        ensure_dir(os.path.join(self.save_path, "reports"))
        if opt.pseudo_retro:
            self.retro_module = PseudoRetroModule(opt)
        else:
            self.retro_module = RetroModule(opt)
        self.protein_pdb_path = opt.protein_pdb_path
        self.protein_pocket = opt.protein_pocket
        logger.info(self.retro_module)
        self.batch_size = opt.batch_size
        self.bucket_size = opt.bucket_size
        self.beam_size = getattr(opt, "beam_size", 1)
        self.device0 = opt.device0
        self.aff_surrogate = SurrogateModel(opt.device0, opt.surrogate_batch_size)
        self.pot_surrogate = SurrogateModel(opt.device0, opt.surrogate_batch_size)
        logger.info(self.aff_surrogate)
        logger.info(self.pot_surrogate)
        self.qd = QueueDict(max_len=getattr(opt, "queue_max_len", 50000))
        self.generated_mol_file_0 = os.path.join(self.save_path, "generated_mol_file_0.csv")
        self.generated_mol_file_1 = os.path.join(self.save_path, "generated_mol_file_1.csv")
        open(self.generated_mol_file_0, "w").writelines("SMILES\n")
        open(self.generated_mol_file_1, "w").writelines("SMILES,RTMScore,Pose path\n")
        self.pose_index = 0
        self.rtmscore_batch_size = opt.rtmscore_batch_size
        self.rtmscore_model_pt = opt.rtmscore_model_path
        self.references = References.load_csv(opt.reference_path)
        logger.info(self.references)
        self.warmup_epochs = opt.warmup_epochs
        self.total_epochs = opt.total_epochs
        self.current_epoch = 1
        self.time_horizon = opt.time_horizon
        self.random_site_and_direction = opt.random_site_and_direction
        self.use_diffdock = getattr(opt, "use_diffdock", True)
        self.diffdock_samples_per_complex = getattr(opt, "diffdock_samples_per_complex", 10)
        self.diffdock_inference_steps = getattr(opt, "diffdock_inference_steps", 20)
        self.train_surrogate_every = getattr(opt, "train_surrogate_every", 1)
        self.max_reference_factor = getattr(opt, "max_reference_factor", 100)
        self.state_dir = os.path.join(self.save_path, "states")
        self.report_dir = os.path.join(self.save_path, "reports")
        self.pose_dir = os.path.join(self.save_path, "poses")
        if not os.path.exists(self.protein_pdb_path.replace(".pdb", "_esm_embeds.pt")):
            _cmd = "CUDA_VISIBLE_DEVICES={device} /home/anaconda3/envs/diffdock/bin/python /home/luotian/coedesign_v2/diffdock/compute_protein_esm_embeds.py --esm-checkpoint {esm_ckpt} --protein-file {pkt_file}".format(
                device=self.device0,
                esm_ckpt=opt.esm_ckpt,
                pkt_file=self.protein_pdb_path
            )
            os.system(_cmd)
        self.vina_log_file = os.path.join(self.save_path, "poses/vina.log")
        self.diffdock_log_file = os.path.join(self.save_path, "poses/diffdock.log")
        self.rtmscore_log_file = os.path.join(self.save_path, "poses/rtmscore.log")
        open(self.vina_log_file, "w")
        open(self.diffdock_log_file, "w")
        open(self.rtmscore_log_file, "w")
        self.global_stats = {
            "epochs": [],
            "num_generated_smiles": 0,
            "num_success_pose_cache_hits": 0,
            "num_success_new_docks": 0,
            "num_failed_docks": 0,
            "num_surrogate_trains": 0
        }

    def save_state(self, evolutions, epoch, step=None):
        if step is None:
            path = os.path.join(self.state_dir, f"epoch_{epoch}.pkl")
        else:
            path = os.path.join(self.state_dir, f"epoch_{epoch}_step_{step}.pkl")
        save_pkl(evolutions, path)
        return path

    def export_epoch_report(self, epoch, evolutions):
        report = {
            "epoch": epoch,
            "num_buckets": len(evolutions),
            "bucket_size": self.bucket_size,
            "evolutions": [[e.to_dict() for e in bucket] for bucket in evolutions],
            "queue_size": self.qd.length,
            "top_queue": self.qd.to_sorted_list()[:50]
        }
        path = os.path.join(self.report_dir, f"epoch_{epoch}.json")
        dump_json(report, path)
        return path

    def batch_docking_func(self, smiles_list):
        results = batch_VINA_dock_func(
            smiles_list=smiles_list,
            protein_file_path_list=[self.protein_pdb_path for _ in smiles_list],
            protein_pocket_info_list=[self.protein_pocket for _ in smiles_list],
            num_cores=1,
            save_docked_file_path=self.pose_dir,
            log_file=self.vina_log_file
        )
        return results

    def batch_rtmscore_func(self, lig_list):
        return batch_DTI_func(
            self.rtmscore_model_pt,
            lig_list,
            self.protein_pdb_path,
            self.device0,
            batch_size=self.rtmscore_batch_size,
            num_cores=self.num_cores,
            log_file=self.rtmscore_log_file
        )

    def batch_docking_align_rtmscore_func(self, smiles_list):
        if len(smiles_list) == 0:
            return []
        dock_rets = self.batch_docking_func(smiles_list)
        mol2_files_list = Parallel(n_jobs=self.num_cores)(
            delayed(process_pdbqts_to_mol2s)(ret) for ret in tqdm(dock_rets, desc="process pdbqt")
        )
        _mol2_batch, _index = flatten_list(mol2_files_list)
        if len(_mol2_batch) == 0:
            return [(None, None, None, smiles) for smiles in smiles_list]
        _rtmscore_batch = self.batch_rtmscore_func(_mol2_batch)
        rtmscores_list = fold_list(_rtmscore_batch, _index)

        def _rank(smiles, mol2_files, rtmscores, dock_ret):
            _tmp = [
                (mol2_file, rtmscore, dock_ret['dir'], smiles)
                for mol2_file, rtmscore in zip(mol2_files, rtmscores)
                if rtmscore is not None
            ]
            if len(_tmp) > 0:
                return max(_tmp, key=lambda x: x[1])
            return (None, None, None, smiles)

        return [
            _rank(smiles, mol2_files, rtmscores, dock_ret)
            for smiles, mol2_files, rtmscores, dock_ret in zip(smiles_list, mol2_files_list, rtmscores_list, dock_rets)
        ]

    def batch_retrosynthesis(self, smiles_list, sites):
        mols = [Chem.MolFromSmiles(smi) for smi in smiles_list]
        return self.retro_module.batch_retrosynthesis(mols, sites)

    def score_and_cache_smiles_batch(self, smiles_list):
        ret = {}
        uncached = []
        for smi in smiles_list:
            pose_info = self.qd[smi]
            if pose_info is not None:
                ret[smi] = pose_info
                self.global_stats["num_success_pose_cache_hits"] += 1
            else:
                uncached.append(smi)
        if len(uncached) > 0:
            dti_infos = self.batch_docking_align_rtmscore_func(uncached)
            for pose_path, rtmscore, dir_path, __smiles in dti_infos:
                if pose_path is None:
                    self.global_stats["num_failed_docks"] += 1
                    continue
                reference_pose_path = os.path.join(self.pose_dir, f"{self.pose_index}.mol2")
                open(self.generated_mol_file_1, "a").writelines("{},{},{}\n".format(__smiles, rtmscore, reference_pose_path))
                subprocess.run(f"mv {pose_path} {reference_pose_path} && rm {dir_path} -rf", shell=True, capture_output=True, text=True)
                self.pose_index += 1
                self.qd.append(__smiles, (rtmscore, reference_pose_path))
                ret[__smiles] = (rtmscore, reference_pose_path)
                self.global_stats["num_success_new_docks"] += 1
        return ret

    def select_references(self):
        _random_ratio = max(1 - (self.current_epoch - 1) / self.warmup_epochs, 0.1)
        n_random = min(int(_random_ratio * self.batch_size), int(self.batch_size))
        random_references = self.references.sample(n_random)
        n_prior = max(0, self.batch_size - n_random)
        p_references = self.references.sample(self.batch_size * self.max_reference_factor)

        if n_prior > 0:
            _, _, __indexs_0 = self.pot_surrogate.estimate(
                smiles_list=[_r['smiles'] for _r in p_references],
                topk=n_prior // 2
            )
            _, _, __indexs_1 = self.aff_surrogate.estimate(
                smiles_list=[_r['smiles'] for _r in p_references],
                topk=n_prior - n_prior // 2
            )
            _ids = list(dict.fromkeys(__indexs_0 + __indexs_1))
            prior_references = [copy.deepcopy(p_references[i]) for i in _ids[:n_prior]]
            while len(prior_references) < n_prior:
                prior_references.append(copy.deepcopy(random.choice(p_references)))
        else:
            prior_references = []

        batch_references = random_references + prior_references
        assert len(batch_references) == self.batch_size

        dock_dti_batch, _index = [], []
        for _i, _reference in enumerate(batch_references):
            if _reference['pose path'] is None or _reference['rtmscore'] is None:
                _index.append(_i)
                dock_dti_batch.append(_reference['smiles'])

        if len(dock_dti_batch) > 0:
            dti_infos = self.batch_docking_align_rtmscore_func(dock_dti_batch)
            for _i, dti_info in zip(_index, dti_infos):
                pose_path, rtmscore, dir_path, __smiles = dti_info
                if pose_path is None:
                    continue
                assert batch_references[_i]['smiles'] == __smiles
                reference_pose_path = os.path.join(self.pose_dir, f"{batch_references[_i]['index']}_reference.mol2")
                subprocess.run(f"mv {pose_path} {reference_pose_path} && rm {dir_path} -rf", shell=True, capture_output=True, text=True)
                batch_references[_i]['pose path'] = reference_pose_path
                batch_references[_i]['rtmscore'] = rtmscore
                self.qd.append(batch_references[_i]['smiles'], (rtmscore, reference_pose_path))
                open(self.generated_mol_file_1, "a").writelines("{},{},{}\n".format(batch_references[_i]['smiles'], rtmscore, reference_pose_path))

        batch_references = [
            _r for _r in batch_references
            if _r['pose path'] is not None and _r['rtmscore'] is not None
        ]

        while len(batch_references) < self.batch_size:
            extra = copy.deepcopy(random.choice(self.references.library))
            if extra['pose path'] is not None and extra['rtmscore'] is not None:
                batch_references.append(extra)
            else:
                dti_infos = self.batch_docking_align_rtmscore_func([extra['smiles']])
                if len(dti_infos) > 0:
                    pose_path, rtmscore, dir_path, __smiles = dti_infos[0]
                    if pose_path is not None:
                        reference_pose_path = os.path.join(self.pose_dir, f"{self.pose_index}_reference_fill.mol2")
                        subprocess.run(f"mv {pose_path} {reference_pose_path} && rm {dir_path} -rf", shell=True, capture_output=True, text=True)
                        self.pose_index += 1
                        extra['pose path'] = reference_pose_path
                        extra['rtmscore'] = rtmscore
                        batch_references.append(extra)
                        self.qd.append(extra['smiles'], (rtmscore, reference_pose_path))
                        open(self.generated_mol_file_1, "a").writelines("{},{},{}\n".format(extra['smiles'], rtmscore, reference_pose_path))

        for _r in batch_references:
            _r['n visit'] += 1

        return batch_references[:self.batch_size]

    def start_evolution(self):
        references = self.select_references()
        _vector = []
        for i in range(len(references)):
            reference = references[i]
            _bucket = []
            for j in range(self.bucket_size):
                _e = Evolution(reference)
                _bucket.append(_e)
            _vector.append(_bucket)
        return _vector

    def start_optimization_step(self, evolutions):
        for _bucket in evolutions:
            for _evolution in _bucket:
                if len(_evolution) == 0:
                    _step = OptimizationStep.init_from_reference(_evolution.reference)
                else:
                    _step = OptimizationStep.init_from_last_step(_evolution.last_step())
                _evolution.ongoing_step = _step

    def inference_diff_dock_for_conformation_diffusion(self, evolutions):
        if not self.use_diffdock:
            return
        step_refs = []
        smiles_batch = []
        for _bucket in evolutions:
            for _evolution in _bucket:
                _step = _evolution.ongoing_step
                if _step is None:
                    continue
                smiles = _step.source.get("smiles", None)
                if smiles is None:
                    continue
                step_refs.append(_step)
                smiles_batch.append(smiles)
        if len(smiles_batch) == 0:
            return
        try:
            diffdock_results = diffdock_inference(
                smiles_list=smiles_batch,
                protein_file=self.protein_pdb_path,
                save_dir=self.tmp_path,
                log_file=self.diffdock_log_file,
                samples_per_complex=self.diffdock_samples_per_complex,
                inference_steps=self.diffdock_inference_steps,
            )
        except TypeError:
            diffdock_results = diffdock_inference(
                smiles_batch,
                self.protein_pdb_path,
                self.tmp_path
            )
        except Exception as e:
            logger.error(str(e))
            return

        if diffdock_results is None:
            return

        for _step, ret in zip(step_refs, diffdock_results):
            _step.optimization["diffdock raw output"] = str(ret)
            if isinstance(ret, dict):
                for k in ["pose_path", "sdf_path", "mol2_path", "ligand_path"]:
                    if k in ret and ret[k] is not None:
                        _step.optimization["diffdock pose path"] = ret[k]
                        break

    def predict_the_sites_and_directions(self, evolutions):
        _ongoing_steps = []
        for _bucket in evolutions:
            for _evolution in _bucket:
                _ongoing_steps.append(_evolution.ongoing_step)

        if self.random_site_and_direction:
            for _step in _ongoing_steps:
                mol = Chem.MolFromSmiles(_step.source['smiles'])
                if mol is None or mol.GetNumAtoms() == 0:
                    _step.optimization['site'] = [0]
                    _step.optimization['direction'] = "REPLACEMENT"
                else:
                    _step.optimization['site'] = [random.randint(0, mol.GetNumAtoms() - 1)]
                    _step.optimization['direction'] = random.choices(
                        ["REPLACEMENT", "REMOVAL", "EXTENSION"],
                        weights=[0.8, 0.1, 0.1],
                        k=1
                    )[0]
        else:
            for _step in _ongoing_steps:
                mol = Chem.MolFromSmiles(_step.source['smiles'])
                if mol is None or mol.GetNumAtoms() == 0:
                    _step.optimization['site'] = [0]
                    _step.optimization['direction'] = "REPLACEMENT"
                    continue
                cand_sites = list(range(mol.GetNumAtoms()))
                random.shuffle(cand_sites)
                _step.optimization['site'] = [cand_sites[0]]
                _step.optimization['direction'] = "REPLACEMENT"

    def batch_edit_syn_routes(self, syn_routes, sites, directions):
        return self.retro_module.batch_edit_syn_route(syn_routes, sites, directions)

    def execute_the_syn_route_edit(self, evolutions):
        _ongoing_steps, _source_smiles, _sites, _directions = [], [], [], []
        for _bucket in evolutions:
            for _evolution in _bucket:
                _ongoing_steps.append(_evolution.ongoing_step)
                _source_smiles.append(_evolution.ongoing_step.source['smiles'])
                _sites.append(_evolution.ongoing_step.optimization['site'])
                _directions.append(_evolution.ongoing_step.optimization['direction'])

        _source_syn_routes = self.batch_retrosynthesis(_source_smiles, _sites)

        _src_syn_routes, _src_sites, _src_directions = [], [], []
        for _ongoing_step, _source_syn_route in zip(_ongoing_steps, _source_syn_routes):
            _ongoing_step.source['syn route'] = _source_syn_route
            _src_syn_routes.append(_source_syn_route)
            _src_sites.append(_ongoing_step.optimization['site'])
            _src_directions.append(_ongoing_step.optimization['direction'])

        tgt_syn_routes_list = self.retro_module.batch_edit_syn_route(
            _src_syn_routes,
            _src_sites,
            _src_directions
        )

        for _ongoing_step, tgt_syn_routes in zip(_ongoing_steps, tgt_syn_routes_list):
            if tgt_syn_routes is None:
                _ongoing_step.optimization['edited syn routes'] = []
            else:
                _ongoing_step.optimization['edited syn routes'] = tgt_syn_routes

    def select_tgt_syn_routes(self, tgt_syn_routes, beam_size=1):
        if len(tgt_syn_routes) <= beam_size:
            return tgt_syn_routes
        _random_ratio = max(1 - (self.current_epoch - 1) / self.warmup_epochs, 0.1)
        if np.random.uniform() < _random_ratio:
            _smis = [getattr(_x, "processed_smiles", None) for _x in tgt_syn_routes]
            _smis = [x for x in _smis if x is not None]
            if len(_smis) == 0:
                return random.sample(tgt_syn_routes, beam_size)
            _, _, __indexs_0 = self.pot_surrogate.estimate(smiles_list=_smis, topk=max(beam_size // 2, 0))
            _, _, __indexs_1 = self.aff_surrogate.estimate(smiles_list=_smis, topk=max(beam_size - beam_size // 2, 1))
            selected_ids = list(dict.fromkeys(__indexs_0 + __indexs_1))
            selected = []
            for _i in selected_ids:
                if _i < len(tgt_syn_routes):
                    selected.append(tgt_syn_routes[_i])
            if len(selected) == 0:
                return random.sample(tgt_syn_routes, beam_size)
            return selected[:beam_size]
        return random.sample(tgt_syn_routes, beam_size)

    def transform_source_pose_towards_target_pose(self, evolutions):
        dock_dti_batch = []
        _tgt_syn_routes_map = {}
        dock_dti_map = {}

        for i, _bucket in enumerate(evolutions):
            for j, _evolution in enumerate(_bucket):
                tgt_syn_routes = [
                    x for x in _evolution.ongoing_step.optimization['edited syn routes']
                    if getattr(x, "processed_smiles", None) is not None
                ]
                for tgt_syn_route in tgt_syn_routes:
                    open(self.generated_mol_file_0, "a").writelines("{}\n".format(tgt_syn_route.processed_smiles))
                    self.global_stats["num_generated_smiles"] += 1
                _tgt_syn_routes = self.select_tgt_syn_routes(tgt_syn_routes, beam_size=self.beam_size)
                for _tgt_syn_route in _tgt_syn_routes:
                    pose_info = self.qd[_tgt_syn_route.processed_smiles]
                    if pose_info is None:
                        dock_dti_batch.append(_tgt_syn_route.processed_smiles)
                    else:
                        dock_dti_map[_tgt_syn_route.processed_smiles] = pose_info
                _tgt_syn_routes_map[(i, j)] = _tgt_syn_routes

        if len(dock_dti_batch) > 0:
            dti_infos = self.batch_docking_align_rtmscore_func(dock_dti_batch)
            for dti_info in dti_infos:
                pose_path, rtmscore, dir_path, __smiles = dti_info
                if pose_path is None:
                    continue
                reference_pose_path = os.path.join(self.pose_dir, f"{self.pose_index}.mol2")
                open(self.generated_mol_file_1, "a").writelines("{},{},{}\n".format(__smiles, rtmscore, reference_pose_path))
                subprocess.run(f"mv {pose_path} {reference_pose_path} && rm {dir_path} -rf", shell=True, capture_output=True, text=True)
                self.pose_index += 1
                dock_dti_map[__smiles] = (rtmscore, reference_pose_path)
                self.qd.append(__smiles, (rtmscore, reference_pose_path))

        for i, _bucket in enumerate(evolutions):
            for j, _evolution in enumerate(_bucket):
                _tgt_syn_routes = _tgt_syn_routes_map[(i, j)]
                _tgt_syn_routes = [x for x in _tgt_syn_routes if x.processed_smiles in dock_dti_map]
                if len(_tgt_syn_routes) > 0:
                    max_tgt_syn_route = max(_tgt_syn_routes, key=lambda x: dock_dti_map[x.processed_smiles][0])
                    _score, _pose_path = dock_dti_map[max_tgt_syn_route.processed_smiles]
                    _evolution.ongoing_step.optimization['selected syn routes'] = max_tgt_syn_route
                    _evolution.ongoing_step.optimization['selected syn route score'] = _score
                    _evolution.ongoing_step.target['smiles'] = max_tgt_syn_route.processed_smiles
                    _evolution.ongoing_step.target['syn route'] = str(max_tgt_syn_route)
                    _evolution.ongoing_step.target['pose path'] = _pose_path
                    _evolution.ongoing_step.target['rtmscore'] = _score
                    _evolution.append_step(_evolution.ongoing_step)
                    _evolution.reset_buffer()
                else:
                    _evolution.ongoing_step.optimization['selected syn routes'] = None
                    _evolution.ongoing_step.optimization['selected syn route score'] = None

    def train_surrogate(self):
        smis, scores = self.qd.to_train_data()
        if len(smis) == 0:
            return None
        l0, l1 = self.aff_surrogate.train(smis, scores)
        logger.info(f"Surrogate loss: {l0}, {l1}")
        self.global_stats["num_surrogate_trains"] += 1
        return l0, l1

    def summarize_epoch(self, evolutions, epoch):
        valid_scores = []
        unique_smiles = set()
        path_exists = 0
        for _bucket in evolutions:
            for _evolution in _bucket:
                if len(_evolution) == 0:
                    continue
                _step = _evolution.last_step()
                if _step is None:
                    continue
                smi = _step.target.get("smiles", None)
                pose = _step.target.get("pose path", None)
                score = _step.target.get("rtmscore", None)
                if smi is not None:
                    unique_smiles.add(smi)
                if pose is not None and os.path.exists(pose):
                    path_exists += 1
                if score is not None:
                    valid_scores.append(score)

        summary = {
            "epoch": epoch,
            "num_unique_smiles": len(unique_smiles),
            "num_valid_scores": len(valid_scores),
            "num_valid_pose_paths": path_exists,
            "best_score": max(valid_scores) if len(valid_scores) > 0 else None,
            "mean_score": float(np.mean(valid_scores)) if len(valid_scores) > 0 else None,
            "median_score": float(np.median(valid_scores)) if len(valid_scores) > 0 else None,
            "queue_size": self.qd.length,
        }
        return summary

    def save_final_outputs(self):
        self.qd.save_csv(os.path.join(self.report_dir, "queue_ranked.csv"))
        dump_json(self.global_stats, os.path.join(self.report_dir, "global_stats.json"))

    def inference(self):
        while self.current_epoch < self.total_epochs:
            t0 = time.time()
            logger.info(f"Start epoch {self.current_epoch}")
            evolutions = self.start_evolution()

            for t in range(self.time_horizon):
                logger.info(f"Epoch {self.current_epoch} Step {t}")
                self.start_optimization_step(evolutions)
                self.inference_diff_dock_for_conformation_diffusion(evolutions)
                self.predict_the_sites_and_directions(evolutions)
                self.execute_the_syn_route_edit(evolutions)
                self.transform_source_pose_towards_target_pose(evolutions)
                self.save_state(evolutions, self.current_epoch, t)

            if self.current_epoch % self.train_surrogate_every == 0:
                self.train_surrogate()

            epoch_summary = self.summarize_epoch(evolutions, self.current_epoch)
            epoch_summary["elapsed_time_sec"] = time.time() - t0
            self.global_stats["epochs"].append(epoch_summary)
            self.export_epoch_report(self.current_epoch, evolutions)
            self.save_state(evolutions, self.current_epoch)

            logger.info(f"Epoch summary: {epoch_summary}")
            self.current_epoch += 1

        self.save_final_outputs()