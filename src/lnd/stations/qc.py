"""QC figures for a station map."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from .pipeline import STATIONS, STATION_IDS

_COL = ["#e6194b", "#f58231", "#3cb44b", "#bcf60c", "#4363d8", "#46f0f0", "#911eb4", "#f032e6",
        "#ffe119", "#fabebe", "#008080", "#e6beff", "#9a6324", "#800000", "#aaffc3", "#808000"]
CMAP = ListedColormap(["none"] + _COL)


def _overlay(ax, ct, lab, ln, aspect, title):
    ax.imshow(ct, cmap="gray", vmin=-1000, vmax=400, aspect=aspect, interpolation="nearest")
    ax.imshow(np.ma.masked_where(lab == 0, lab), cmap=CMAP, vmin=0, vmax=len(STATIONS), alpha=0.55,
              aspect=aspect, interpolation="nearest")
    if ln is not None and ln.any():
        ax.contour(ln.astype(float), levels=[0.5], colors="white", linewidths=1.2)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def _legend(fig, present):
    hs = [Patch(color=_COL[STATION_IDS[s] - 1], label=s) for s in STATIONS if STATION_IDS[s] in present]
    hs.append(Patch(facecolor="none", edgecolor="black", label="LN (white contour)"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=10, frameon=False)


def axial_figure(res, z_levels=None, path=None):
    """Axial slices at landmark levels."""
    c, lab, L = res["case"], res["labels"], res["landmarks"]
    ln = c.get("ln")
    if z_levels is None:
        z_levels = [("2R/2L", (L["z_apex"] + L["z_2R_bottom"]) // 2),
                    ("arch: 4R / 6", (L["z_arch_top"] + (L["z_arch_bottom"] or L["z_arch_top"])) // 2),
                    ("AP window: 4L / 5", min(L["z_4L_bottom"], L["z_carina"]) - 3),
                    ("main bronchi: 10R/10L", (L["z_carina"] + L["z_4R_bottom"]) // 2 + 6),
                    ("subcarinal: 7 / 11", (L["z_4R_bottom"] + L["z_7_bottom"]) // 2),
                    ("paraoesophageal: 8", L["z_7_bottom"] + c.mm(30, 0))]
    asp = c.sp[1] / c.sp[0]
    # crop to the mediastinum region for legibility
    med = c.get("mediastinum") | (lab > 0)
    yy, xx = np.nonzero(med.any(axis=0))
    y0, y1 = max(0, yy.min() - 20), yy.max() + 20
    x0, x1 = max(0, xx.min() - 40), xx.max() + 40
    fig, axs = plt.subplots(2, 3, figsize=(16, 11))
    for a, (name, z) in zip(axs.ravel(), z_levels):
        z = int(np.clip(z, 0, lab.shape[0] - 1))
        _overlay(a, c.ct[z, y0:y1, x0:x1], lab[z, y0:y1, x0:x1], ln[z, y0:y1, x0:x1], asp,
                 "%s  (z=%d)" % (name, z + c.bbox[0][0]))
    fig.suptitle("%s - station map, axial (patient left on the right)" % c.case_id, fontsize=13)
    _legend(fig, set(np.unique(lab)) - {0})
    plt.tight_layout(rect=(0, 0.04, 1, 0.97))
    if path:
        fig.savefig(path, dpi=110)
    return fig


def coronal_sagittal_figure(res, path=None):
    """Coronal slice through the carina, sagittal through the left tracheal wall, and a
    coronal projection of all stations; landmark levels drawn as lines."""
    c, lab, L = res["case"], res["labels"], res["landmarks"]
    ln = c.get("ln")
    zc, yc, xc = L["carina"]
    asp_cor = c.sp[2] / c.sp[0]
    asp_sag = c.sp[2] / c.sp[1]
    zz = np.nonzero((lab > 0).any(axis=(1, 2)))[0]
    z0, z1 = max(0, zz.min() - 40), min(lab.shape[0], zz.max() + 40)
    fig, axs = plt.subplots(1, 3, figsize=(17, 9))
    _overlay(axs[0], c.ct[z0:z1, yc, :], lab[z0:z1, yc, :], ln[z0:z1, yc, :], asp_cor, "coronal through the carina")
    # projection: station seen from the front (first non-zero label along y)
    proj = np.zeros((z1 - z0, lab.shape[2]), np.uint8)
    for z in range(z0, z1):
        s = lab[z]
        has = s.any(axis=0)
        first = np.argmax(s > 0, axis=0)
        proj[z - z0, has] = s[first[has], np.nonzero(has)[0]]
    lnp = ln[z0:z1].any(axis=1)
    axs[1].imshow(np.full(proj.shape, 0.85), cmap="gray", vmin=0, vmax=1, aspect=asp_cor)
    axs[1].imshow(np.ma.masked_where(proj == 0, proj), cmap=CMAP, vmin=0, vmax=len(STATIONS), aspect=asp_cor,
                  interpolation="nearest")
    axs[1].contour(lnp.astype(float), levels=[0.5], colors="black", linewidths=1)
    axs[1].set_title("all stations, coronal projection (front view)\nblack = LN projection", fontsize=10)
    axs[1].axis("off")
    sag_x = int(L.get("x_trachea_left_wall", xc + 8)) + 3
    _overlay(axs[2], c.ct[z0:z1, :, sag_x], lab[z0:z1, :, sag_x], ln[z0:z1, :, sag_x], asp_sag,
             "sagittal at x=%d (left tracheal wall)" % (sag_x + c.bbox[2][0]))
    for name, key, col in (("apex", "z_apex", "w"), ("arch top", "z_arch_top", "y"), ("arch bottom", "z_arch_bottom", "y"),
                           ("2R bottom", "z_2R_bottom", "c"), ("carina", "z_carina", "r"),
                           ("RUL takeoff (4R bottom)", "z_4R_bottom", "m"), ("7 bottom", "z_7_bottom", "orange")):
        z = L.get(key)
        if z is None:
            continue
        for a in (axs[0], axs[1]):
            a.axhline(z - z0, color=col, lw=0.8, ls="--")
        axs[0].text(2, z - z0 - 2, name, color=col, fontsize=8)
    fig.suptitle("%s - station map, coronal / sagittal (superior at top)" % c.case_id, fontsize=13)
    _legend(fig, set(np.unique(lab)) - {0})
    plt.tight_layout(rect=(0, 0.04, 1, 0.96))
    if path:
        fig.savefig(path, dpi=110)
    return fig


def node_table(res):
    """Station of every LN component (majority vote) and the share of its voxels inside a station."""
    c, lab = res["case"], res["labels"]
    ln = c.get("ln")
    inv = {v: k for k, v in STATION_IDS.items()}
    cc, n = ndi.label(ln, np.ones((3, 3, 3)))
    vv = float(np.prod(c.sp)) / 1000.0
    rows = []
    for k in range(1, n + 1):
        m = cc == k
        v = lab[m]
        vin = v[v > 0]
        ctr = np.argwhere(m).mean(0) + [b[0] for b in c.bbox]
        rows.append({"node": k, "volume_ml": round(m.sum() * vv, 2), "centroid_zyx": [int(round(x)) for x in ctr],
                     "station": inv[int(np.bincount(vin).argmax())] if vin.size else "-",
                     "covered": round(vin.size / float(m.sum()), 2)})
    return rows
