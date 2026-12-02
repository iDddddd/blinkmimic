"""Calibrate standing leg clearance once; sample positions with GPU tensor lookups."""
from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from .chairs import (_chair_height_intervals, _reference_collision_geometry, chair_pose, chair_table,
                     solid_chairs, set_native_chair_size)


def leg_collision_geoms(model, seat):
    """Use the same collision-filtered leg geometry for training and playback."""
    legs = np.array([i for i in range(model.ngeom)
                     if ((model.geom_contype[i] & model.geom_conaffinity[seat]) or
                         (model.geom_conaffinity[i] & model.geom_contype[seat]))
                     and any(model.geom(i).name.startswith('robot/' + side + '_' + part)
                             for side in ('left', 'right') for part in ('hip_', 'knee_', 'ankle_'))], dtype=int)
    if not len(legs):
        raise ValueError('Chair distance requires named leg collision geometry')
    return legs


def place_native_chair(model, qpos, pose, distance, root_xy):
    """Solve one exact standing gap at the supplied height, without changing qpos.

    The caller supplies the already limit-clamped/linkage-projected first pose.
    Unlike training's height/distance lookup, playback needs only one solve.
    """
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError('chair distance must be finite and positive')
    seat = model.geom('chair/seat_collision').id
    mid = int(model.body('chair/seat').mocapid[0])
    legs = leg_collision_geoms(model, seat)
    out = np.asarray(pose, dtype=np.float64).copy()
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, out[3:])
    direction = matrix.reshape(3, 3)[:2, 0]
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.mocap_pos[mid], data.mocap_quat[mid] = out[:3], out[3:]

    def gap_at(shift):
        data.mocap_pos[mid, :2] = out[:2] + shift * direction
        mujoco.mj_kinematics(model, data)
        return min(mujoco.mj_geomDistance(model, data, seat, int(g), max(5., distance + 2.), None)
                   for g in legs)

    lo = -max(1., distance + .5)
    if gap_at(lo) <= distance:
        raise ValueError('Cannot bracket chair distance behind the robot')
    ahead = float((np.asarray(root_xy) - out[:2]) @ direction) + model.geom_size[seat, 0]
    hi = next((float(x) for x in np.linspace(0., max(.1, ahead), 65) if gap_at(x) <= distance), None)
    if hi is None:
        raise ValueError('Requested chair distance is unreachable at this height and lateral position')
    for _ in range(30):
        x = (lo + hi) / 2
        if gap_at(x) > distance:
            lo = x
        else:
            hi = x
    shift = (lo + hi) / 2
    if abs(gap_at(shift) - distance) > 1e-5:
        raise ValueError('Could not calibrate requested chair distance within 0.01 mm')
    out[:2] += shift * direction
    return out


class ChairDistanceSampler:
    """Move the seat along its heading to a sampled nearest-leg surface gap.

    The metric is native MuJoCo's shortest 3D geom distance to either leg at the
    clip's projected first reference frame. Bilinear height/gap interpolation
    approximates the exact calibration; midpoint error must stay below 1 mm.
    The first pose is conservatively certified across the entire swept volume.
    """
    def __init__(self, robot, motion, model, device, *, _fraction=None, _geometry=None,
                 _shifts=None, _raise_error=True):
        values = chair_table(robot.chairs, motion.names, 'cpu')
        heights = np.array([robot.chairs[n].get('seat_height_range', [robot.chairs[n]['seat_height']] * 2)
                            if n in robot.chairs else [0., 0.] for n in motion.names])
        distances = np.array([robot.chairs[n]['seat_distance_range'] if n in robot.chairs else [0., 0.]
                              for n in motion.names])
        nh = max(1, math.ceil(float(np.max(heights[:, 1] - heights[:, 0])) / .005) + 1)
        nd = max(1, math.ceil(float(np.max(distances[:, 1] - distances[:, 0])) / .01) + 1)
        qpos, centers, radii = (_reference_collision_geometry(robot, motion, model)
                                  if _geometry is None else _geometry)
        first_frames = motion.clip_start.cpu().numpy()
        seat = model.geom('chair/seat_collision').id
        mid = int(model.body('chair/seat').mocapid[0])
        legs = leg_collision_geoms(model, seat)
        shifts = (np.zeros((len(motion.names), nh, nd), dtype=np.float32)
                  if _shifts is None else _shifts.copy())
        data = mujoco.MjData(model)
        max_error = 0.
        solid = solid_chairs(robot.chairs)
        original_size = model.geom_size[seat].copy()
        for clip, name in enumerate(motion.names):
            if name not in robot.chairs:
                continue
            c = values[clip].numpy()
            base = c[:2].copy()
            direction = c[3:5].copy()
            data.qpos[:] = qpos[first_frames[clip]]
            pose = chair_pose(values[clip:clip + 1])[0].numpy()
            data.mocap_pos[mid], data.mocap_quat[mid] = pose[:3], pose[3:]
            mujoco.mj_kinematics(model, data)
            leg_centers = data.geom_xpos[legs].copy()
            leg_radii = model.geom_rbound[legs]
            half_size = model.geom_size[seat]
            rotate = np.array([[direction[0], -direction[1]], [direction[1], direction[0]]])

            def gap_at(shift, height):
                data.mocap_pos[mid, :2] = base + shift * direction
                thickness = height if solid else c[7]
                if _fraction is not None:
                    minimum = robot.chairs[name]['seat_thickness_min']
                    thickness = minimum + _fraction * (height - minimum)
                set_native_chair_size(model, np.array([c[5], c[6], thickness]) / 2)
                data.mocap_pos[mid, 2] = height - thickness / 2
                mujoco.mj_kinematics(model, data)
                delta = leg_centers - data.mocap_pos[mid]
                delta[:, :2] = delta[:, :2] @ rotate
                lower = np.linalg.norm(np.maximum(np.abs(delta) - half_size, 0.), axis=1) - leg_radii
                best = max(5., float(distances[clip, 1]) + 2.)
                for k in np.argsort(lower):
                    if lower[k] > best:
                        break
                    best = min(best, mujoco.mj_geomDistance(model, data, seat, int(legs[k]), best, None))
                return best

            hs = np.linspace(*heights[clip], nh)
            ds = np.linspace(*distances[clip], nd)
            if _shifts is None:
                for ih, h in enumerate(hs):
                    back = -max(1., float(ds[-1]) + .5)
                    if gap_at(back, h) <= ds[-1]:
                        raise ValueError(f'{name}: cannot bracket chair distance behind the robot')
                    ahead = float((data.qpos[:2] - base) @ direction) + c[5] / 2
                    candidates = np.linspace(0., max(.1, ahead), 65)
                    front = next((float(x) for x in candidates if gap_at(x, h) <= ds[0]), None)
                    if front is None:
                        raise ValueError(f'{name}: requested minimum leg gap is unreachable at height {h:g}')
                    for ig, target in enumerate(ds):
                        lo, hi = back, front
                        for _ in range(21):
                            x = (lo + hi) / 2
                            if gap_at(x, h) > target:
                                lo = x
                            else:
                                hi = x
                        shifts[clip, ih, ig] = (lo + hi) / 2
            # Independent exact geometry checks between table nodes, including
            # boundary rows/columns. This catches active-geom changes in the gap.
            for ih in range(max(1, 2 * nh - 1)):
                h0, h1 = ih // 2, min(ih // 2 + 1, nh - 1)
                wh = .5 if ih % 2 else 0.
                h = hs[h0] * (1 - wh) + hs[h1] * wh
                for ig in range(max(1, 2 * nd - 1)):
                    if _shifts is None and not (ih % 2 or ig % 2):
                        continue
                    g0, g1 = ig // 2, min(ig // 2 + 1, nd - 1)
                    wg = .5 if ig % 2 else 0.
                    target = ds[g0] * (1 - wg) + ds[g1] * wg
                    row = shifts[clip, h0] * (1 - wh) + shifts[clip, h1] * wh
                    shift = row[g0] * (1 - wg) + row[g1] * wg
                    max_error = max(max_error, abs(gap_at(shift, h) - target))
            if _raise_error and max_error > .001:
                raise ValueError(f'{name}: distance interpolation error {max_error:g} m exceeds 1 mm')
        set_native_chair_size(model, original_size)
        self.height_ranges = torch.tensor(heights, dtype=torch.float32, device=device)
        self.distance_ranges = torch.tensor(distances, dtype=torch.float32, device=device)
        self.shifts = torch.tensor(shifts, device=device)
        self.centers = torch.tensor(centers, device=device)
        self.radii = torch.tensor(radii, dtype=torch.float32, device=device)
        self.clip_start = motion.clip_start.to(device)
        self.clip_id = motion.clip_id.to(device)
        self.max_calibration_error = max_error
        # Every interpolated shift is inside the min/max table envelope. Cover
        # that envelope with one longer seat and test every height in the range.
        swept = values.to(device)
        low = self.shifts.amin(dim=(1, 2)); high = self.shifts.amax(dim=(1, 2))
        swept[:, :2] += (low + high)[:, None] / 2 * swept[:, 3:5]
        swept[:, 5] += high - low
        if _fraction is None:
            intervals = _chair_height_intervals(self.centers[self.clip_start], self.radii, swept)
            unsafe = ((self.height_ranges[:, None, 1] >= intervals[..., 0]) &
                      (self.height_ranges[:, None, 0] <= intervals[..., 1])).any(-1)
            if unsafe.any():
                names = [n for n, bad in zip(motion.names, unsafe.tolist()) if bad]
                raise ValueError(f'First reference frames cannot certify randomized chair swept volume: {names}')
        if _fraction is None:
            print(f'Chair distance calibration: {sum(n in robot.chairs for n in motion.names)} seated clips, {nh}x{nd} grid; '
              f'max checked interpolation error {1000 * max_error:.3f} mm', flush=True)

    def place(self, values, clips, gaps):
        h = self.height_ranges[clips]; d = self.distance_ranges[clips]
        nh, nd = self.shifts.shape[1:]
        u = ((values[:, 2] - h[:, 0]) / (h[:, 1] - h[:, 0]).clamp(min=1e-9) * (nh - 1)).clamp(0, nh - 1)
        v = ((gaps - d[:, 0]) / (d[:, 1] - d[:, 0]).clamp(min=1e-9) * (nd - 1)).clamp(0, nd - 1)
        i, j = u.floor().long(), v.floor().long()
        i1, j1 = (i + 1).clamp(max=nh - 1), (j + 1).clamp(max=nd - 1)
        wh, wg = u - i, v - j
        a = self.shifts[clips, i, j] * (1 - wg) + self.shifts[clips, i, j1] * wg
        b = self.shifts[clips, i1, j] * (1 - wg) + self.shifts[clips, i1, j1] * wg
        shift = a * (1 - wh) + b * wh
        out = values.clone()
        out[:, :2] += shift[:, None] * out[:, 3:5]
        return out

    def safe_frames(self, frames, values):
        intervals = _chair_height_intervals(self.centers[frames], self.radii, values)
        h = values[:, None, 2]
        unsafe = ((h >= intervals[..., 0]) & (h <= intervals[..., 1])).any(-1)
        return torch.where(unsafe, self.clip_start[self.clip_id[frames]], frames)


class ThicknessChairDistanceSampler(ChairDistanceSampler):
    """Height / thickness fraction / gap interpolation of exact MuJoCo distances.

    Fraction is (thickness-minimum)/(height-minimum); its full range always
    covers the thin seat and grounded block. All grid edges/faces/cell midpoints
    are checked independently, with refinement of the thickness axis as needed.
    """
    def __init__(self, robot, motion, model, device):
        self.minimum = next(iter(robot.chairs.values()))['seat_thickness_min']
        geometry = _reference_collision_geometry(robot, motion, model)
        cache, checked = {}, {}
        fractions = list(np.linspace(0., 1., 9))
        for refinement in range(8):
            tables = []
            max_error = 0.
            print(f'Chair thickness calibration: {len(fractions)} adaptive slices', flush=True)
            for f in fractions:
                if f not in cache:
                    sample = ChairDistanceSampler(robot, motion, model, 'cpu',
                                                  _fraction=float(f), _geometry=geometry)
                    cache[f] = (sample.shifts.numpy(), sample.max_calibration_error)
                tables.append(cache[f][0])
                max_error = max(max_error, cache[f][1])
            refine = []
            for i, (left, right) in enumerate(zip(fractions, fractions[1:])):
                pair = (left, right)
                if pair not in checked:
                    sample = ChairDistanceSampler(robot, motion, model, 'cpu',
                        _fraction=float((left + right) / 2), _geometry=geometry,
                        _shifts=(tables[i] + tables[i+1]) / 2, _raise_error=False)
                    checked[pair] = sample.max_calibration_error
                error = checked[pair]
                max_error = max(max_error, error)
                if error > .001:
                    refine.append((left + right) / 2)
            if not refine:
                break
            print(f'  refining {len(refine)} intervals; max error {max_error*1000:.3f} mm', flush=True)
            fractions = sorted(fractions + refine)
        else:
            raise ValueError(f'Thickness distance interpolation error {max_error:g} m exceeds 1 mm')
        count = len(fractions)
        self.fractions = torch.tensor(fractions, dtype=torch.float32, device=device)
        self.height_ranges = sample.height_ranges.to(device)
        self.distance_ranges = sample.distance_ranges.to(device)
        self.shifts = torch.tensor(np.stack(tables, axis=1), device=device)
        self.centers = torch.tensor(geometry[1], device=device)
        self.radii = torch.tensor(geometry[2], dtype=torch.float32, device=device)
        self.clip_start = motion.clip_start.to(device)
        self.clip_id = motion.clip_id.to(device)
        self.max_calibration_error = max_error
        self._certify_cells(robot, motion, device)
        print(f'Chair thickness calibration complete: {count} slices; '
              f'max checked error {1000*max_error:.3f} mm', flush=True)

    def _certify_cells(self, robot, motion, device):
        # Enclose each height/fraction cell and the full distance range in a
        # box. Trilinear shifts lie inside its XY envelope; top and bottom
        # extrema occur at cell corners. Thus certification covers interiors.
        values = chair_table(robot.chairs, motion.names, device)
        _, nf, nh, _ = self.shifts.shape
        for f in range(nf - 1):
            for h in range(max(1, nh - 1)):
                h1 = min(h + 1, nh - 1)
                shifts = self.shifts[:, f:f+2, h:h1+1]
                low = shifts.amin(dim=(1,2,3)); high = shifts.amax(dim=(1,2,3))
                bottom_height = self.height_ranges[:,0] + h / max(1,nh-1) * (self.height_ranges[:,1]-self.height_ranges[:,0])
                top = self.height_ranges[:,0] + h1 / max(1,nh-1) * (self.height_ranges[:,1]-self.height_ranges[:,0])
                bottom = (1 - self.fractions[f+1]) * (bottom_height - self.minimum)
                swept = values.clone()
                swept[:,:2] += (low+high)[:,None]/2 * swept[:,3:5]
                swept[:,5] += high-low
                swept[:,2] = top
                swept[:,7] = torch.where(values[:,5]>0, top-bottom, 0.)
                intervals = _chair_height_intervals(self.centers[self.clip_start],self.radii,swept)
                unsafe = ((top[:,None] >= intervals[...,0]) & (top[:,None] <= intervals[...,1])).any(-1)
                if unsafe.any():
                    names = [n for n,bad in zip(motion.names,unsafe.tolist()) if bad]
                    raise ValueError(f'Cannot certify thickness-randomized chair first frames: {names}')

    def place(self, values, clips, gaps):
        _, nf, nh, nd = self.shifts.shape
        h = self.height_ranges[clips]; d = self.distance_ranges[clips]
        u = ((values[:,2]-h[:,0])/(h[:,1]-h[:,0]).clamp(min=1e-9)*(nh-1)).clamp(0,nh-1)
        v = ((gaps-d[:,0])/(d[:,1]-d[:,0]).clamp(min=1e-9)*(nd-1)).clamp(0,nd-1)
        fraction = ((values[:,7]-self.minimum)/(values[:,2]-self.minimum).clamp(min=1e-9)).clamp(0,1)
        k = (torch.searchsorted(self.fractions, fraction, right=True)-1).clamp(0,nf-2)
        weight_f = (fraction-self.fractions[k])/(self.fractions[k+1]-self.fractions[k])
        i,j = u.floor().long(),v.floor().long()
        shift = torch.zeros_like(u)
        for df in (0,1):
            for dh in (0,1):
                for dg in (0,1):
                    weight = (weight_f if df else 1-weight_f)*(u-i if dh else 1-u+i)*(v-j if dg else 1-v+j)
                    shift += weight*self.shifts[clips,(k+df).clamp(max=nf-1),
                                                 (i+dh).clamp(max=nh-1),(j+dg).clamp(max=nd-1)]
        out = values.clone()
        out[:,:2] += shift[:,None]*out[:,3:5]
        return out
