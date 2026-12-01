"""Render the reviewed manuscript Fig. 2 with cell-aligned temperature and humidity hatching."""
import json
from pathlib import Path
import pickle
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS / "physical_units_figures_20261021/fig2"))
import physical_fig2 as physical
sys.path.insert(0, str(physical.REVISION))
import render_paired_figures as paired


def update_map(ax, source, fields, tests):
    lon, lat = fields["longitude"], fields["latitude"]
    np.testing.assert_array_equal(lon, tests["lon"])
    np.testing.assert_array_equal(lat, tests["lat"])
    np.testing.assert_allclose(np.diff(lon), 2.)
    np.testing.assert_allclose(np.diff(lat), 2.)
    land = fields["land"].astype(bool)
    masks = [(tests[k] < .1) & land for k in ("t", "q")]
    np.testing.assert_array_equal(masks[1], fields["humidity_significant"])
    old_hatch, = [obj for obj in ax.collections if getattr(obj, "hatches", None) or obj.get_hatch()]
    old_hatch.remove()
    old_image, = ax.images
    old_image.remove()
    # Put the outer pixel edges one half-cell beyond the outer grid centers.
    tx = np.where(land, fields["temperature_K_decade"] / .15 * source.VMAX_C, np.nan)
    qx = np.where(land, fields["humidity_gkg_decade"] / .15 * source.VMAX_C, np.nan)
    rgba = source.r7sd.bivariate_rgb(tx, qx, source.VMAX_C)
    x, y = np.meshgrid(lon, lat)
    xmin, xmax = source.EXTENT_LON
    ymin, ymax = source.EXTENT_LAT
    visible = (x+1>xmin) & (x-1<xmax) & (y+1>ymin) & (y-1<ymax)
    rows, cols = np.where(visible)
    selection = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
    mesh = ax.pcolormesh(x[selection], y[selection], rgba[selection], shading="nearest",
                         rasterized=True, zorder=1.5, transform=source.PR)
    np.testing.assert_array_equal(mesh.get_array(), rgba[selection])
    for mask, dy in zip(masks, (1., -1.)):
        cx, cy = x[visible & mask], y[visible & mask]
        start = np.column_stack((cx-1., cy-dy))
        end = np.column_stack((cx+1., cy+dy))
        lines = LineCollection(np.stack((start, end), axis=1), colors="#262626",
                               linewidths=.48, alpha=.80, capstyle="butt",
                               transform=source.PR, zorder=3)
        ax.add_collection(lines, autolim=False)
    ea = land & (x>=95) & (x<=133) & (y>=20) & (y<=53)
    t, q = masks
    print("EA land, T only, q only, both:",
          *[int((ea&m).sum()) for m in (land, t&~q, q&~t, t&q)], flush=True)


def main(*, check_pixels=False):
    with (physical.REVISION / "revised_payload.pkl").open("rb") as f:
        original = pickle.load(f)
    regional = physical.physical_regional(json.loads(physical.A1.read_text()))
    with plt.rc_context(plt.rcParamsDefault), np.load(physical.HERE/"physical_fields.npz") as fields:
        source = physical.source_module()
        source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = "sigma", 1.
        if "figure_bounds" in original:
            bbox = Bbox.from_bounds(*original["figure_bounds"])
        else:
            baseline = source.make_figure(original)
            paired.remove_outlines(baseline)
            baseline.set_dpi(source.DPI)
            baseline.canvas.draw()
            bbox = baseline.get_tightbbox(baseline.canvas.get_renderer()).padded(.1)
            plt.close(baseline)
        payload = original["payload"].copy()
        payload.update(bt_std=fields["temperature_K_decade"], bq_std=fields["humidity_gkg_decade"])
        for i, axis in enumerate(("T", "Q")):
            payload["pts_"+axis] = regional["points"][:,i]
            payload["pts_"+axis+"_err"] = regional["sd"][:,i]
            payload["mmm_"+axis+"_v"] = regional["mmm"][i]
            payload["inter_"+axis+"_sig"] = regional["mmm_sd"][i]
        fig = source.make_figure(dict(original,payload=payload), physical_scales=[.15,.15], scenario_summary=None)
        paired.remove_outlines(fig)
        fig.axes[0].plot([95,133,133,95,95],[20,20,53,53,20], color="k", lw=1.1, transform=source.PR, zorder=5)
        fig.set_dpi(source.DPI)
        if check_pixels:
            before = paired.pixels(fig,source.DPI,.1,bbox)
            with Image.open(ANALYSIS/"figure_revision_preview_v6_20261104/fig02_ramip.png") as reference:
                np.testing.assert_array_equal(before, np.asarray(reference))
        ax = fig.axes[1]
        with np.load(HERE/"ramip_paired_pvalues.npz") as tests:
            update_map(ax, source, fields, tests)
        if check_pixels:
            after = paired.pixels(fig,source.DPI,.1,bbox)
            ys, xs = np.where(np.any(after!=before, axis=2))
            assert xs.min() >= ax.bbox.x0-bbox.x0*source.DPI-2 and xs.max() <= ax.bbox.x1-bbox.x0*source.DPI+2
            assert ys.min() >= bbox.y1*source.DPI-ax.bbox.y1-2 and ys.max() <= bbox.y1*source.DPI-ax.bbox.y0+2
        for ext in ("png","pdf"):
            fig.savefig(HERE/f"fig02_variable_hatching.{ext}", dpi=source.DPI, bbox_inches=bbox)
        renderer = fig.canvas.get_renderer()
        label, = [text for text in fig.texts if text.get_text() == "c"]
        panel = Bbox.union([ax.get_tightbbox(renderer),label.get_window_extent(renderer)])
        fig.savefig(HERE/"fig02c_variable_hatching.png", dpi=180,
                    bbox_inches=panel.transformed(fig.dpi_scale_trans.inverted()).padded(.045))
        plt.close(fig)


if __name__ == "__main__":
    main()
