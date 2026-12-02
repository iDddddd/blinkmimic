"""Named F1 reference motions: portable NPZ input and conversion from GMR PKL."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np


def _joint_indices(names, target_names):
    names = list(names)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate joint names in the source motion")
    missing = set(target_names) - set(names)
    if missing:
        raise ValueError(f"Missing training joints: {sorted(missing)}")
    return [names.index(name) for name in target_names]


def _validate_arrays(p, quat, q, fps, num_joints):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] != 3:
        raise ValueError("root_pos must have shape (T, 3), with at least 2 frames")
    if quat.shape != (len(p), 4) or q.shape != (len(p), num_joints):
        raise ValueError("root quaternion or joint position dimensions disagree with frames/joint names")
    if not all(np.isfinite(a).all() for a in (p, quat, q)):
        raise ValueError("Motion arrays must contain only finite values")
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1., atol=1e-3, rtol=0):
        raise ValueError("Root quaternions must have unit length")


def load_npz_motion(path, joint_names):
    """Read named root-schema or body-state NPZ (MuJoCo wxyz), without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        body_format = "schema_version" not in archive and "body_pos_w" in archive
        required = {"fps", "joint_pos", "joint_names"}
        required |= ({"body_pos_w", "body_quat_w", "body_names"} if body_format else
                     {"schema_version", "root_pos", "root_quat", "quaternion_order"})
        if not required.issubset(archive.files):
            raise ValueError(f"{path}: missing NPZ fields {sorted(required - set(archive.files))}")
        if not body_format and archive["schema_version"].item() != 1:
            raise ValueError("Unsupported motion NPZ schema_version")
        if "quaternion_order" in archive and archive["quaternion_order"].item() != "wxyz":
            raise ValueError("Training NPZ root_quat must explicitly use quaternion order wxyz")
        names = archive["joint_names"].tolist()
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError("joint_names must be a one-dimensional string array")
        indices = _joint_indices(names, joint_names)
        q = np.asarray(archive["joint_pos"], dtype=np.float64)
        if body_format:
            bodies = archive["body_names"].tolist()
            if not isinstance(bodies, list) or not all(isinstance(n, str) for n in bodies):
                raise ValueError("body_names must be a one-dimensional string array")
            if len(bodies) != len(set(bodies)) or "pelvis" not in bodies:
                raise ValueError("body_names must be unique and contain pelvis")
            positions = np.asarray(archive["body_pos_w"], dtype=np.float64)
            rotations = np.asarray(archive["body_quat_w"], dtype=np.float64)
            if positions.shape != (len(q), len(bodies), 3) or rotations.shape != (len(q), len(bodies), 4):
                raise ValueError("body position/quaternion dimensions disagree with frames/body_names")
            root = bodies.index("pelvis")
            p, quat = positions[:, root], rotations[:, root]
        else:
            p, quat = (np.asarray(archive[key], dtype=np.float64) for key in ("root_pos", "root_quat"))
        fps = float(archive["fps"].item())
    _validate_arrays(p, quat, q, fps, len(names))
    return p, quat, q[:, indices], fps


def convert_pickle(source, destination, robot, *, quat_order="xyzw", clip_joint_limits=True, overwrite=False):
    """Convert a trusted GMR PKL, preserving source angles and original sample rate.

    Training arrays use robot.joint_names and wxyz. All original joint columns
    remain in source_joint_pos/source_joint_names, including omitted fixed joints.
    """
    source, destination = Path(source), Path(destination)
    if destination.suffix.lower() != ".npz":
        raise ValueError("Destination must have .npz extension")
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError("quat_order must be xyzw or wxyz")
    with source.open("rb") as stream:
        motion = pickle.load(stream)
    required = {"root_pos", "root_rot", "dof_pos", "dof_names", "fps"}
    if not isinstance(motion, dict) or not required.issubset(motion):
        raise ValueError("PKL must contain root_pos, root_rot, dof_pos, dof_names and fps")
    names = list(motion["dof_names"])
    if not all(isinstance(name, str) for name in names):
        raise ValueError("dof_names must contain joint name strings")
    indices = _joint_indices(names, robot.joint_names)
    p, quat, source_q = (np.asarray(motion[key], dtype=np.float64)
                         for key in ("root_pos", "root_rot", "dof_pos"))
    fps = float(motion["fps"])
    _validate_arrays(p, quat, source_q, fps, len(names))
    if quat_order == "xyzw":
        quat = quat[:, [3, 0, 1, 2]]
    q = source_q[:, indices].copy()

    import mujoco

    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    joints = [model.joint(name).id for name in robot.joint_names]
    lo, hi = model.jnt_range[joints].T
    limited = model.jnt_limited[joints].astype(bool)
    clipped = q.copy()
    clipped[:, limited] = np.clip(q[:, limited], lo[limited], hi[limited])
    excess = np.abs(q - clipped)
    report = {
        "source": source.name, "source_pickle_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output": destination.name, "frames": len(p), "fps": fps, "duration_s": (len(p) - 1) / fps,
        "source_joints": len(names), "training_joints": robot.num_joints,
        "omitted_joints": [name for name in names if name not in robot.joint_names],
        "joint_limit_values_outside_tolerance": int((excess > 1e-6).sum()),
        "max_joint_limit_excess_rad": float(excess.max()),
        "clipped_values": int((excess > 0).sum()) if clip_joint_limits else 0,
        "clip_joint_limits": clip_joint_limits, "source_quaternion_order": quat_order,
        "training_quaternion_order": "wxyz",
    }
    metadata = {"source": {k: v for k, v in motion.items() if not isinstance(v, np.ndarray)},
                "conversion": report}
    payload = dict(
        schema_version=np.array(1, dtype=np.int64), robot=np.array(robot.name), fps=np.array(fps),
        root_pos=p, root_quat=quat, joint_pos=clipped if clip_joint_limits else q,
        joint_names=np.array(robot.joint_names), quaternion_order=np.array("wxyz"),
        source_joint_pos=source_q, source_joint_names=np.array(names),
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb" if overwrite else "xb") as stream:
        np.savez_compressed(stream, **payload)
    return report
