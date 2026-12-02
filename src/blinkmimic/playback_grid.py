"""Shared, lightweight display geometry for synchronized native playback."""

import mujoco
import numpy as np


def _display_vertices(model, mesh):
    # Extreme points in evenly spaced directions retain the silhouette of each
    # link without drawing the full CAD mesh a hundred times per frame.
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    if len(vertices) <= 128:
        return vertices
    i = np.arange(128)
    z = 1 - 2 * (i + .5) / len(i)
    angle = np.pi * (3 - np.sqrt(5)) * i
    r = np.sqrt(1 - z*z)
    directions = np.column_stack((r*np.cos(angle), r*np.sin(angle), z)).astype('f')
    # Chunk the directions to bound temporary storage on high-resolution meshes.
    ids = np.concatenate([(vertices @ block.T).argmax(axis=0) for block in np.split(directions, 16)])
    return vertices[np.unique(ids)]


class GridLayout:
    def __init__(self, source, shape, spacing):
        rows, cols = shape
        y, x = np.indices((rows, cols)).reshape(2, -1)
        self.offsets = np.column_stack((x - (cols-1)/2, y - (rows-1)/2, 0*x)) * spacing
        self.reference_offset = self.offsets[np.argmin(np.linalg.norm(self.offsets, axis=1))]
        span = (max(shape) - 1) * spacing
        self.distance = 1.35 * (span + source.stat.extent * 2)


class OriginalMeshGrid(GridLayout):
    """Draw translated instances using the native viewer’s existing mesh and material IDs."""

    def __init__(self, model, shape, spacing):
        super().__init__(model, shape, spacing)
        # The native scene already draws one robot. Use it as the central cell
        # and move the camera by half a cell for even-sized grids.
        self.camera_offset = -self.reference_offset
        offsets = self.offsets + self.camera_offset
        self.extra_offsets = offsets[np.any(offsets != 0, axis=1)].astype(np.float32)
        self.model = model
        self.perturb = mujoco.MjvPerturb()

    def append_copies(self, data, opts, scene):
        # MuJoCo creates render descriptors pointing at the original assets;
        # only their world positions differ. Static scenery is already drawn.
        for i, offset in enumerate(self.extra_offsets):
            first = scene.ngeom
            mujoco.mjv_addGeoms(self.model, data, opts, self.perturb,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            if i == 0 and first + len(self.extra_offsets) * (scene.ngeom - first) > scene.maxgeom:
                raise ValueError("Grid exceeds the MuJoCo viewer's geometry capacity")
            for geom in scene.geoms[first:scene.ngeom]:
                geom.pos[:] += offset


class PlaybackGrid(GridLayout):
    """Optional simplified display model for machines with a limited rendering budget."""

    def __init__(self, source, shape, spacing):
        super().__init__(source, shape, spacing)
        spec = mujoco.MjSpec.from_string('''<mujoco><visual><quality shadowsize="1024"/></visual>
          <worldbody><light pos="0 0 10" dir="0 0 -1" directional="true"/>
          <geom type="plane" size="0 0 .05" rgba=".22 .26 .30 1"/></worldbody></mujoco>''')
        # The passive viewer calls mj_forward on this display-only model.
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        spec.stat.extent = max(source.stat.extent, np.ptp(self.offsets, axis=0).max())
        opts = mujoco.MjvOption()
        visible = [g for g in range(source.ngeom) if opts.geomgroup[source.geom_group[g]]
                   and source.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        self.body_ids = np.unique(source.geom_bodyid[visible])
        meshes = {}
        parts = {b: [] for b in self.body_ids}
        for g in visible:
            typ = source.geom_type[g]
            mat = source.geom_matid[g]
            rgba = source.geom_rgba[g]
            if mat >= 0 and np.allclose(rgba, [.5, .5, .5, 1]):
                rgba = source.mat_rgba[mat]
            part = dict(type=typ, pos=source.geom_pos[g], quat=source.geom_quat[g],
                        size=source.geom_size[g], rgba=rgba, contype=0, conaffinity=0)
            if typ == mujoco.mjtGeom.mjGEOM_MESH:
                mid = source.geom_dataid[g]
                if mid not in meshes:
                    meshes[mid] = f'link{mid}'
                    spec.add_mesh(name=meshes[mid], uservert=_display_vertices(source, mid).ravel())
                part['meshname'] = meshes[mid]
            parts[source.geom_bodyid[g]].append(part)
        for offset in self.offsets:
            for b in self.body_ids:
                body = spec.worldbody.add_body(mocap=True, pos=offset)
                for part in parts[b]:
                    body.add_geom(**part)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

    def update(self, source_data):
        self.data.mocap_pos.reshape(len(self.offsets), -1, 3)[:] = (
            source_data.xpos[self.body_ids] + self.offsets[:, None, :])
        self.data.mocap_quat.reshape(len(self.offsets), -1, 4)[:] = source_data.xquat[self.body_ids]
        self.data.time = source_data.time
        mujoco.mj_kinematics(self.model, self.data)
