from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np


DEFAULT_TEMPERATURE = {
    "sampling": (1.170050527854316, 2.06391612594481, 7.044261621607846),
    "psi": (0.727287304570729, 0.9022615585677628, 0.5946212391366862),
    "sigma_data": (0.9299802531572672, 0.7464326999906034, 0.6943254174849822),
}


def calculate_pose_rmsd(previous_xyz, proposed_xyz):
    previous = np.asarray(previous_xyz, dtype=np.float64)
    proposed = np.asarray(proposed_xyz, dtype=np.float64)
    if previous.shape != proposed.shape or previous.ndim != 2 or previous.shape[1] != 3:
        raise ValueError("Pose RMSD requires matching [N, 3] coordinate arrays")
    if previous.shape[0] == 0 or not np.isfinite(previous).all() or not np.isfinite(proposed).all():
        raise ValueError("Pose RMSD requires finite, nonempty coordinates")
    return float(np.sqrt(np.mean(np.sum((previous - proposed) ** 2, axis=1))))


def evaluate_pose_update(previous_xyz, proposed_xyz, *, upper_rmsd=1.5, lower_rmsd=0.2):
    if not 0 <= lower_rmsd < upper_rmsd:
        raise ValueError("RMSD thresholds must satisfy 0 <= lower < upper")
    rmsd = calculate_pose_rmsd(previous_xyz, proposed_xyz)
    if rmsd > upper_rmsd:
        return {"accepted": False, "stop": False, "rmsd": rmsd, "reason": "above_upper_threshold"}
    if rmsd < lower_rmsd:
        return {"accepted": True, "stop": True, "rmsd": rmsd, "reason": "converged"}
    return {"accepted": True, "stop": False, "rmsd": rmsd, "reason": "accepted"}


def calculate_torsion_statistics(torsion_updates):
    values = np.asarray(torsion_updates, dtype=np.float32).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Torsion updates must be finite")
    if values.size == 0:
        return np.zeros(5, dtype=np.float32)
    return np.asarray(
        [np.log1p(values.size), values.mean(), np.sqrt(np.mean(values ** 2)), np.abs(values).mean(), np.abs(values).max()],
        dtype=np.float32,
    )


def assemble_trajectory_features(
    records,
    *,
    atom_count,
    feature_dim=12,
    required_steps=5,
    rotatable_bond_indices=None,
    rotation_mask=None,
    initial_pose_xyz=None,
    allow_partial=False,
):
    if required_steps < 1 or len(records) > required_steps or (len(records) < required_steps and not allow_partial):
        raise ValueError(f"Expected {required_steps} accepted pose updates, received {len(records)}")
    accepted_count = len(records)
    ordered = list(records)
    if accepted_count == 0:
        if initial_pose_xyz is None:
            raise ValueError("Zero accepted updates require initial_pose_xyz")
        starting_pose = np.asarray(initial_pose_xyz, dtype=np.float32)
        if starting_pose.shape != (atom_count, 3) or not np.isfinite(starting_pose).all():
            raise ValueError("Invalid initial ligand coordinates")
        torsion_count = 0 if rotatable_bond_indices is None else len(rotatable_bond_indices)
        ordered = [{
            "step_index": -1,
            "time": 0.0,
            "translation": np.zeros(3, dtype=np.float32),
            "rotation": np.zeros(3, dtype=np.float32),
            "torsion": np.zeros(torsion_count, dtype=np.float32),
            "score_head_features": np.zeros(feature_dim, dtype=np.float32),
            "previous_pose_xyz": starting_pose.copy(),
            "pose_xyz": starting_pose.copy(),
        }]
    record_count = len(ordered)
    padding_count = required_steps - record_count
    times = [float(record["time"]) for record in ordered]
    if not np.isfinite(times).all() or any(times[index] <= times[index + 1] for index in range(len(times) - 1)):
        raise ValueError("Accepted pose updates must be ordered by decreasing diffusion time")
    translation = np.stack([np.asarray(item["translation"], dtype=np.float32) for item in ordered])
    rotation = np.stack([np.asarray(item["rotation"], dtype=np.float32) for item in ordered])
    torsion_vectors = [np.asarray(item["torsion"], dtype=np.float32).reshape(-1) for item in ordered]
    torsion_count = len(torsion_vectors[0])
    if any(len(vector) != torsion_count for vector in torsion_vectors):
        raise ValueError("Rotatable bond count or ordering changed during one pose trajectory")
    torsion_updates = np.stack(torsion_vectors, axis=0)
    torsion_stats = np.stack([calculate_torsion_statistics(vector) for vector in torsion_vectors])
    if accepted_count == 0:
        torsion_stats[:] = 0
    learned = np.stack([np.asarray(item["score_head_features"], dtype=np.float32) for item in ordered])
    positions = np.stack([np.asarray(item["pose_xyz"], dtype=np.float32) for item in ordered])
    final_pose = positions[-1].copy()
    expected_shapes = {
        "translation": ((record_count, 3), translation),
        "rotation": ((record_count, 3), rotation),
        "torsion_updates": ((record_count, torsion_count), torsion_updates),
        "torsion_statistics": ((record_count, 5), torsion_stats),
        "score_head_features": ((record_count, feature_dim), learned),
        "poses": ((record_count, atom_count, 3), positions),
    }
    for name, (expected, value) in expected_shapes.items():
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} shape or values: expected {expected}, received {value.shape}")

    if any("previous_pose_xyz" in item for item in ordered) and not all("previous_pose_xyz" in item for item in ordered):
        raise ValueError("All accepted pose updates must have previous_pose_xyz when any does")
    if all("previous_pose_xyz" in item for item in ordered):
        previous = np.stack([np.asarray(item["previous_pose_xyz"], dtype=np.float32) for item in ordered])
    elif initial_pose_xyz is not None:
        starting_pose = np.asarray(initial_pose_xyz, dtype=np.float32)
        previous = np.concatenate((starting_pose[None], positions[:-1]), axis=0)
    else:
        previous = None
    if previous is not None and (previous.shape != positions.shape or not np.isfinite(previous).all()):
        raise ValueError("Invalid pre-update ligand coordinates")

    def pad_repeat(values):
        if not padding_count:
            return values[None].copy()
        repeated = np.repeat(values[-1:], padding_count, axis=0)
        return np.concatenate((values, repeated), axis=0)[None]

    translation = pad_repeat(translation)
    rotation = pad_repeat(rotation)
    torsion_updates = pad_repeat(torsion_updates)
    torsion_stats = pad_repeat(torsion_stats)
    learned = pad_repeat(learned)
    valid_step_mask = np.asarray([[True] * accepted_count + [False] * (required_steps - accepted_count)], dtype=bool)
    feature_sequence = np.concatenate((translation, rotation, torsion_stats, learned), axis=-1)
    global_feature_sequence = np.concatenate((translation, rotation, learned), axis=-1)
    result = {
        "feature_sequence": feature_sequence,
        "global_feature_sequence": global_feature_sequence,
        "translation": translation,
        "rotation": rotation,
        "torsion_updates": torsion_updates,
        "torsion_statistics": torsion_stats,
        "score_head_features": learned,
        "torsion_features": torsion_stats,
        "learned_features": learned,
        "final_pose_xyz": final_pose[None],
        "atom_mask": np.ones((1, atom_count), dtype=bool),
        "step_indices": np.asarray([int(item["step_index"]) for item in ordered] + [-1] * padding_count, dtype=np.int64),
        "diffusion_times": np.asarray(times + [0.0] * padding_count, dtype=np.float32),
        "valid_step_mask": valid_step_mask,
        "accepted_feature_steps": np.asarray([accepted_count], dtype=np.int64),
    }

    if (rotatable_bond_indices is None) != (rotation_mask is None):
        raise ValueError("rotatable_bond_indices and rotation_mask must be provided together")
    if rotatable_bond_indices is not None:
        bonds = np.asarray(rotatable_bond_indices)
        masks = np.asarray(rotation_mask, dtype=bool)
        if bonds.shape != (torsion_count, 2) or not np.issubdtype(bonds.dtype, np.integer):
            raise ValueError("Rotatable bond indices disagree with raw torsion update count")
        if masks.shape != (torsion_count, atom_count):
            raise ValueError("Rotatable bond rotation mask disagrees with atom count")
        if bonds.size and ((bonds < 0).any() or (bonds >= atom_count).any()):
            raise ValueError("Rotatable bond indices reference an invalid atom")
        result["rotatable_bond_indices"] = bonds.astype(np.int64, copy=True)[None]
        result["rotation_mask"] = masks.copy()[None]
        result["bond_mask"] = np.ones((1, torsion_count), dtype=bool)

    if previous is not None:
        displacement = positions - previous
        result["atom_displacements"] = pad_repeat(displacement)
        result["previous_pose_xyz"] = pad_repeat(previous)

    return result


def _pose_model_output(model, graph):
    import torch

    captured = []
    if not hasattr(model, "final_conv"):
        raise ValueError("DiffDock-L model must expose final_conv to extract intermediate features")
    handle = model.final_conv.register_forward_hook(lambda _m, _a, output: captured.append(output.detach()))
    try:
        raw = model(graph)
    finally:
        handle.remove()
    if not isinstance(raw, (tuple, list)) or len(raw) not in (4, 5) or len(captured) != 1:
        raise ValueError("Unexpected DiffDock-L score output or missing final_conv features")
    translation, rotation, torsion = raw[:3]
    feature = raw[4] if len(raw) == 5 else captured[0]
    if feature.shape != captured[0].shape:
        raise ValueError("DiffDock-L output feature and final_conv feature disagree")
    if translation.shape != (1, 3) or rotation.shape != (1, 3) or torsion.ndim != 1:
        raise ValueError("Unexpected DiffDock-L translation, rotation or torsion dimensions")
    if feature.ndim != 2 or feature.shape[0] != 1:
        raise ValueError("Invalid DiffDock-L intermediate feature dimensions")
    return translation, rotation, torsion, feature


def recover_diffdock_model_output(translation, rotation, torsion, feature):
    import torch

    report = {}
    recovered_scores = []
    for name, value in (("translation", translation), ("rotation", rotation), ("torsion", torsion)):
        finite = torch.isfinite(value)
        count = int((~finite).sum().item())
        report[name] = count
        if count:
            finite_values = value[finite].detach().abs().to(torch.float64)
            epsilon = float(0.01 * finite_values.mean().item()) if finite_values.numel() else 1e-6
            if not math.isfinite(epsilon):
                epsilon = 1e-6
            value = torch.nan_to_num(value, nan=epsilon, posinf=epsilon, neginf=-epsilon)
        recovered_scores.append(value)
    feature_finite = torch.isfinite(feature)
    report["feature"] = int((~feature_finite).sum().item())
    if report["feature"]:
        feature = torch.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0)
    if not all(bool(torch.isfinite(value).all()) for value in (*recovered_scores, feature)):
        raise ValueError("DiffDock-L NaN recovery produced non-finite outputs")
    report["total"] = sum(report.values())
    return (*recovered_scores, feature), report


def _sampling_update(score, *, sigma, minimum, maximum, dt, sample_noise, sampling, psi, sigma_data, ode):
    import torch

    if minimum <= 0 or maximum <= minimum or dt <= 0:
        raise ValueError("Invalid DiffDock-L noise schedule")
    diffusion = sigma * math.sqrt(2.0 * math.log(maximum / minimum))
    if ode:
        if sampling != 1.0:
            raise ValueError("Temperature-adjusted ODE sampling is unsupported")
        return 0.5 * diffusion ** 2 * dt * score
    noise = torch.randn_like(score) if sample_noise else torch.zeros_like(score)
    if sampling == 1.0:
        return diffusion ** 2 * dt * score + diffusion * math.sqrt(dt) * noise
    baseline = math.exp(sigma_data * math.log(maximum) + (1 - sigma_data) * math.log(minimum))
    lam = (baseline + sigma) / (baseline + sigma / sampling)
    return diffusion ** 2 * dt * (lam + sampling * psi / 2) * score + diffusion * math.sqrt(dt * (1 + psi)) * noise


def _evolve_with_diffdock(
    state,
    *,
    model,
    graph,
    config,
    device="cpu",
    seed=42,
    sampling_steps=20,
    feature_steps=5,
    upper_rmsd=1.5,
    lower_rmsd=0.2,
    temperature=None,
    ode=False,
    no_final_step_noise=True,
):
    if model is None or graph is None or config is None:
        raise ValueError("DiffDock-L mode requires a loaded model, a pose-preserving graph and model config")
    if feature_steps != 5 or sampling_steps < feature_steps:
        raise ValueError("DiffDock-L requires at least five sampling steps and exactly five trajectory updates")

    try:
        import torch
        from torch_geometric.data import Batch
        from diffdock.utils.diffusion_utils import get_t_schedule, modify_conformer_batch, set_time, t_to_sigma
        from diffdock.utils.utils import crop_beyond
    except ImportError as exc:
        raise RuntimeError("The PyG-native DiffDock-L and its Python dependencies are not installed correctly") from exc

    destination = torch.device(device)
    model_device = next(model.parameters()).device
    if model_device != destination:
        raise ValueError(f"DiffDock-L model is on {model_device}, requested {destination}")
    origin = getattr(graph, "original_center", None)
    if origin is None:
        raise ValueError("Graph needs original_center in the protein coordinate frame")
    origin = torch.as_tensor(origin, device=destination, dtype=torch.float32).reshape(1, 3)
    expected = np.asarray(state["pose_xyz"], dtype=np.float32)
    if expected.ndim != 2 or expected.shape[1] != 3 or not np.isfinite(expected).all():
        raise ValueError("Initial pose must be a finite [N, 3] array")
    if int(graph["ligand"].pos.shape[0]) != len(expected):
        raise ValueError("DiffDock ligand graph atom ordering/count must match the input pose")
    if hasattr(graph, "atom_ids") and list(graph.atom_ids) != list(state["atom_ids"]):
        raise ValueError("DiffDock ligand graph atom identities differ from the current state")
    if config.no_torsion and graph["ligand"].edge_mask.sum().item() > 0:
        raise ValueError("A no_torsion model is incompatible with a torsion-enabled ligand graph")
    times = [float(t) for t in get_t_schedule(sigma_schedule="expbeta", inference_steps=sampling_steps)]
    if len(times) != sampling_steps or any(times[index] <= times[index + 1] for index in range(len(times) - 1)):
        raise ValueError("Invalid DiffDock-L denoising schedule")
    params = [
        (float(config.tr_sigma_min), float(config.tr_sigma_max)),
        (float(config.rot_sigma_min), float(config.rot_sigma_max)),
        (float(config.tor_sigma_min), float(config.tor_sigma_max)),
    ]
    temps = DEFAULT_TEMPERATURE if temperature is None else temperature
    for field in ("sampling", "psi", "sigma_data"):
        if field not in temps or len(temps[field]) != 3:
            raise ValueError(f"Invalid temperature configuration: {field}")
    if ode and any(float(x) != 1.0 for x in temps["sampling"]):
        raise ValueError("ODE sampling needs unit sampling temperatures")

    local_graph = copy.deepcopy(graph)
    local_graph["ligand"].pos = torch.as_tensor(expected, device=local_graph["ligand"].pos.device) - origin.to(local_graph["ligand"].pos.device)
    batch = Batch.from_data_list([local_graph]).to(destination)
    from pose.diffdock_runtime import extract_rotatable_bond_metadata

    torsion_metadata = extract_rotatable_bond_metadata(graph)
    mask = torch.as_tensor(torsion_metadata["rotation_mask"], device=destination, dtype=torch.bool)
    n_torsion = len(torsion_metadata["rotatable_bond_indices"])
    accepted = deque(maxlen=feature_steps)
    history = []
    stop_reason = "schedule_exhausted"
    model.eval()
    random_devices = [destination.index if destination.index is not None else torch.cuda.current_device()] if destination.type == "cuda" else []

    with torch.random.fork_rng(devices=random_devices), torch.inference_mode():
        torch.manual_seed(int(seed))
        for index, time in enumerate(times):
            dt = time - times[index + 1] if index + 1 < len(times) else time
            sigma = [float(x) for x in t_to_sigma(time, time, time, args=config)]
            score_graph = batch
            if getattr(config, "crop_beyond", None) is not None:
                cropped = copy.deepcopy(batch).to_data_list()
                for item in cropped:
                    crop_beyond(item, sigma[0] * 3.0 + float(config.crop_beyond), bool(config.all_atoms))
                score_graph = Batch.from_data_list(cropped).to(destination)
            set_time(score_graph, None, time, time, time, 1, bool(config.all_atoms), destination)
            raw_output = _pose_model_output(model, score_graph)
            (translation_score, rotation_score, torsion_score, feature), recovery = recover_diffdock_model_output(*raw_output)
            if torsion_score.numel() != n_torsion:
                raise ValueError("DiffDock-L torsion score count differs from ligand graph")
            score_values = (translation_score, rotation_score, torsion_score)
            updates = [
                _sampling_update(
                    score_values[j],
                    sigma=sigma[j],
                    minimum=params[j][0],
                    maximum=params[j][1],
                    dt=dt,
                    sample_noise=not (no_final_step_noise and index == len(times) - 1),
                    sampling=float(temps["sampling"][j]),
                    psi=float(temps["psi"][j]),
                    sigma_data=float(temps["sigma_data"][j]),
                    ode=ode,
                )
                for j in range(3)
            ]
            translation, rotation, torsion = updates
            if not all(bool(torch.isfinite(value).all()) for value in updates):
                history.append({"step_index": index, "time": time, "accepted": False, "stop": False, "rmsd": None, "reason": "invalid_update_after_recovery", "nan_recovery": recovery})
                continue
            current = batch["ligand"].pos
            proposed = modify_conformer_batch(
                current,
                batch,
                translation,
                rotation,
                torsion if n_torsion else None,
                mask,
            )
            if proposed.shape != current.shape:
                raise RuntimeError("DiffDock-L proposed unexpected pose coordinate shape")
            if not bool(torch.isfinite(proposed).all()):
                history.append({"step_index": index, "time": time, "accepted": False, "stop": False, "rmsd": None, "reason": "invalid_pose_after_recovery", "nan_recovery": recovery})
                continue
            decision = evaluate_pose_update(current.detach().cpu().numpy(), proposed.detach().cpu().numpy(), upper_rmsd=upper_rmsd, lower_rmsd=lower_rmsd)
            history.append({"step_index": index, "time": time, "nan_recovery": recovery, **decision})
            if not decision["accepted"]:
                continue
            batch["ligand"].pos = proposed
            accepted.append({
                "step_index": index,
                "time": time,
                "translation": translation[0].detach().cpu().numpy().copy(),
                "rotation": rotation[0].detach().cpu().numpy().copy(),
                "torsion": torsion.detach().cpu().numpy().copy(),
                "score_head_features": feature[0].detach().cpu().numpy().copy(),
                "previous_pose_xyz": (current + origin).detach().cpu().numpy().copy(),
                "pose_xyz": (proposed + origin).detach().cpu().numpy().copy(),
            })
            if decision["stop"]:
                stop_reason = "converged"
                break

    features = assemble_trajectory_features(
        list(accepted),
        atom_count=len(expected),
        feature_dim=12,
        required_steps=feature_steps,
        allow_partial=True,
        initial_pose_xyz=expected,
        rotatable_bond_indices=torsion_metadata["rotatable_bond_indices"],
        rotation_mask=torsion_metadata["rotation_mask"],
    )
    return {
        "atom_ids": list(state["atom_ids"]),
        "pose_xyz": features["final_pose_xyz"][0].copy(),
        "trajectory_features": features,
        "sampling_history": history,
        "accepted_updates": sum(item["accepted"] for item in history),
        "stop_reason": stop_reason if accepted else "no_accepted_updates",
        "trajectory_quality": "complete" if len(accepted) == feature_steps else ("repeated_accepted_updates" if accepted else "masked_no_accepted_updates"),
        "validation_status": "not_applicable",
    }


def evolve_binding_pose(
    state,
    *,
    mode="diffdock",
    seed=42,
    model=None,
    graph=None,
    config=None,
    device="cpu",
    sampling_steps=20,
    feature_steps=5,
    upper_rmsd=1.5,
    lower_rmsd=0.2,
    temperature=None,
    ode=False,
):
    if mode != "diffdock":
        raise ValueError(f"Unknown pose evolution mode: {mode}")
    return _evolve_with_diffdock(
        state,
        model=model,
        graph=graph,
        config=config,
        device=device,
        seed=seed,
        sampling_steps=sampling_steps,
        feature_steps=feature_steps,
        upper_rmsd=upper_rmsd,
        lower_rmsd=lower_rmsd,
        temperature=temperature,
        ode=ode,
    )
