from __future__ import annotations

import numpy as np


def validate_binding_pose(pose_alignment, *, receptor=None, ligand=None, scorer=None, threshold=None):
    if not pose_alignment.get("accepted", False):
        return {"accepted": False, "validation_status": "not_run", "rtmscore": None, "reason": pose_alignment.get("reason")}
    coordinates = np.asarray(pose_alignment["pose_xyz"], dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.isfinite(coordinates).all():
        return {"accepted": False, "validation_status": "invalid_geometry", "rtmscore": None, "reason": "Invalid aligned coordinates"}
    if scorer is None:
        return {"accepted": True, "validation_status": "skipped", "rtmscore": None, "reason": None}
    if threshold is None:
        raise ValueError("RTMScore threshold is required when an RTMScore scorer is supplied")
    score = float(scorer(receptor, ligand, coordinates))
    if not np.isfinite(score):
        return {"accepted": False, "validation_status": "invalid_score", "rtmscore": score, "reason": "RTMScore returned a nonfinite value"}
    accepted = score >= float(threshold)
    return {
        "accepted": bool(accepted),
        "validation_status": "validated" if accepted else "rejected",
        "rtmscore": score,
        "reason": None if accepted else "Aligned pose is below the RTMScore threshold",
    }


def evaluate_score_thresholds(score, reference_score, *, floor=10.0, max_drop=15.0):
    if not np.isfinite([score, reference_score, floor, max_drop]).all() or max_drop < 0:
        return {"accepted": False, "reason": "invalid_rtmscore"}
    if score < floor:
        return {"accepted": False, "reason": "below_rtmscore_floor"}
    if reference_score - score > max_drop:
        return {"accepted": False, "reason": "excessive_rtmscore_drop"}
    return {"accepted": True, "reason": None}
