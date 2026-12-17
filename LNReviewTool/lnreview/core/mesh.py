"""Surface meshes from masks for the 3D view.

World coordinates are mm in patient LPS axes: X = x * sx (+ patient left), Y = y * sy (+ posterior),
Z = -z * sz (+ superior). VNS z points inferior; flipping it keeps the frame right-handed, so the
3D rendering is not mirrored.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure


def mask_to_mesh(sub, offset_zyx, spacing_xyz, step=1, smooth_sigma=0.8):
    """Marching cubes on a boolean sub-block. Returns (verts (N,3) mm as X,Y,Z, faces (M,3)) or None.

    step > 1 downsamples first (big structures such as the airway tree or lungs)."""
    if sub is None or not sub.any():
        return None
    sz, sy, sx = spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]
    m = sub[::step, ::step, ::step] if step > 1 else sub
    vol = np.pad(m.astype(np.float32), 1)
    if smooth_sigma and smooth_sigma > 0:
        vol = ndi.gaussian_filter(vol, smooth_sigma)
    if vol.max() < 0.5:
        # tiny object: smoothing flattened it, fall back to the raw mask
        vol = np.pad(m.astype(np.float32), 1)
    try:
        verts, faces, _n, _v = measure.marching_cubes(vol, level=0.5)
    except (ValueError, RuntimeError):
        return None
    verts = (verts - 1.0) * step                       # undo padding, back to sub-block voxels (z, y, x)
    verts += np.asarray(offset_zyx, float)
    xyz = np.stack([verts[:, 2] * sx, verts[:, 1] * sy, -verts[:, 0] * sz], axis=1)
    # (z,y,x)->(x,y,-z) is a proper rotation (det +1), so skimage's face winding is kept
    return xyz.astype(np.float32), faces.astype(np.int64)


def auto_step(sub, max_vox=4_000_000):
    """Pick a downsampling step so marching cubes stays fast."""
    if sub is None:
        return 1
    n = sub.size
    step = 1
    while n / (step ** 3) > max_vox:
        step += 1
    return step


def voxel_to_world(zyx, spacing_xyz):
    """(z, y, x) voxel -> world mm (X, Y, Z) as used by mask_to_mesh."""
    return (zyx[2] * spacing_xyz[0], zyx[1] * spacing_xyz[1], -zyx[0] * spacing_xyz[2])
