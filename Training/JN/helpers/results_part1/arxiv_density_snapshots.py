#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Density heatmap + scatter snapshot utilities.

Contains:
    - make_density_heatmap_and_scatter_snapshots
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple, Union, Literal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Project paths
sys.path.append("../")
sys.path.append("../../")

# Project-specific imports
from data.python.Modules.dataClass import * 
from data.python.Modules.dataClass_plotter import *
from binn.python.Modules.Models.BuildBINNs_2D import *

from helpers.utils import (
    _get_species_u,
    build_save_path,
    build_save_base,
    should_skip_all,
    save_figure,
    to_torch,
    hist_properties,
)


from pathlib import Path
from typing import Optional, Tuple, Union, Literal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def make_density_heatmap_and_scatter_snapshots(
    data_obj,
    out_dir: Union[str, Path],
    *,
    t_index: Optional[int] = None,     # time index to plot (0 .. nt-1); default: final time
    ix: Optional[int] = None,          # x1 index for vertical slice (0 .. nx1-1)
    iy: Optional[int] = None,          # x2 index for horizontal slice (0 .. nx2-1)
    species: Literal["red", "green", "total"] = "green",
    cmap: Optional[str] = None,        # override colormap for heatmap
    overwrite_existing: bool = True,
    psize: float = 10.0,
    col_parental: str = "tab:green",
    col_resistant: str = "tab:red",
    show_slice_lines_on_scatter: bool = True,
    figsizes: Tuple[Tuple[float, float], Tuple[float, float]] = ((7, 5), (7, 5)),  # (heatmap, scatter)

    # -------- NEW: shared styling inputs --------
    axis_label_fontsize: float = 10.0,
    axis_tick_fontsize: float = 9.0,
    legend_fontsize: float = 9.0,
    legend_loc_heatmap: str = "upper right",
    legend_loc_scatter: str = "upper right",
    legend_kwargs: Optional[dict] = None,  # applied to BOTH legends (after loc/fontsize are set)

    # ---------- COLORBAR OPTIONS (HEATMAP ONLY) ----------
    show_colorbar: bool = True,
    cbar_label: str = "cell density [mm$^{-2}$]",
    cbar_label_fontsize: Optional[float] = None,
    cbar_tick_fontsize: Optional[float] = None,
    cbar_fraction: float = 0.046,
    cbar_pad: float = 0.04,
    cbar_shrink: float = 1.0,
    cbar_aspect: float = 20,
    cbar_ticks: Optional[np.ndarray] = None,
    cbar_format: Optional[str] = None,
    cbar_extend: str = "neither",
) -> Tuple[Path, Path]:
    """
    Creates:
      1) Density heatmap with optional slice lines
      2) Scatter plot of positions (parental/resistant) with optional slice lines

    If ix is None, no vertical slice line is plotted.
    If iy is None, no horizontal slice line is plotted.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if species not in {"red", "green", "total"}:
        raise ValueError("`species` must be 'red', 'green', or 'total'.")

    figsize_heatmap, figsize_scatter = figsizes

    u_red = np.asarray(data_obj.u_red) * data_obj.u_red_max * 1e6
    u_green = np.asarray(data_obj.u_green) * data_obj.u_green_max * 1e6
    x1 = np.asarray(data_obj.x1)
    x2 = np.asarray(data_obj.x2)
    t = np.asarray(data_obj.hoursRange, dtype=float)

    nx1, nx2, nt = u_red.shape

    if t_index is None:
        k = nt - 1
    else:
        k = t_index % nt

    # validate optional indices
    if ix is not None and not (0 <= ix < nx1):
        raise IndexError(f"`ix` must be in [0, {nx1 - 1}] or None.")
    if iy is not None and not (0 <= iy < nx2):
        raise IndexError(f"`iy` must be in [0, {nx2 - 1}] or None.")

    x0 = None if ix is None else float(x1[ix])
    y0 = None if iy is None else float(x2[iy])
    hour_T = float(t[k])

    # ---------- extents ----------
    if nx1 > 1:
        dx1 = float((x1[-1] - x1[0]) / (nx1 - 1))
    else:
        dx1 = 1.0
    if nx2 > 1:
        dx2 = float((x2[-1] - x2[0]) / (nx2 - 1))
    else:
        dx2 = 1.0

    x1_lo = x1[0] - dx1 / 2
    x1_hi = x1[-1] + dx1 / 2
    x2_lo = x2[0] - dx2 / 2
    x2_hi = x2[-1] + dx2 / 2

    x1_edges = x1_lo + np.arange(nx1 + 1) * dx1
    x2_edges = x2_lo + np.arange(nx2 + 1) * dx2

    extent = [x1_lo, x1_hi, x2_lo, x2_hi]

    # ---------- scales ----------
    vmax_red = float(np.nanmax(u_red))
    vmax_grn = float(np.nanmax(u_green))
    vmax_total = float(np.nanmax(u_red + u_green))

    if species == "red":
        hm_vmax = max(vmax_red, 1e-12)
        default_cmap = "Reds"
        hm_field = lambda k_: u_red[:, :, k_]
    elif species == "green":
        hm_vmax = max(vmax_grn, 1e-12)
        default_cmap = "Greens"
        hm_field = lambda k_: u_green[:, :, k_]
    else:
        hm_vmax = max(vmax_total, 1e-12)
        default_cmap = "viridis"
        hm_field = lambda k_: (u_red[:, :, k_] + u_green[:, :, k_])

    cmap = cmap or default_cmap

    # -------- scatter positions --------
    cdg = None
    cdr = None
    if hasattr(data_obj, "cdgs") and hasattr(data_obj, "cdrs"):
        keys = list(data_obj.cdgs.keys())
        if keys:
            arr = np.asarray(keys, dtype=float)
            best = keys[int(np.argmin(np.abs(arr - hour_T)))]
            cdg = np.asarray(data_obj.cdgs[best]) / 1000.0
            if best in data_obj.cdrs:
                cdr = np.asarray(data_obj.cdrs[best]) / 1000.0

    # -------- output paths --------
    tag = species
    heat_png = out_dir / f"density_heatmap_slice_{tag}_t{k:04d}.png"
    scatter_png = out_dir / f"positions_scatter_t{k:04d}.png"

    # -------- shared legend kwargs --------
    legend_kwargs = dict(legend_kwargs or {})
    legend_kwargs.setdefault("frameon", True)
    legend_kwargs.setdefault("facecolor", "white")

    # ==========================================================
    # 1) HEATMAP FIGURE
    # ==========================================================
    if (not heat_png.exists()) or overwrite_existing:
        norm = Normalize(vmin=0, vmax=hm_vmax, clip=True)

        fig_hm, ax_hm = plt.subplots(figsize=figsize_heatmap)

        im = ax_hm.imshow(
            hm_field(k).T,
            origin="lower",
            extent=extent,
            norm=norm,
            cmap=cmap,
        )

        # slice lines: only plot if requested
        if x0 is not None:
            ax_hm.axvline(
                x=x0, lw=2, ls="-", alpha=0.85,
                label=fr"$x_1 = {x0:g}$", color="r"
            )
        if y0 is not None:
            ax_hm.axhline(
                y=y0, lw=2, ls="--", alpha=0.85,
                label=fr"$x_2 = {y0:g}$", color="r"
            )

        ax_hm.set_xlabel(r"$x_1$ [mm]", fontsize=axis_label_fontsize)
        ax_hm.set_ylabel(r"$x_2$ [mm]", fontsize=axis_label_fontsize)
        ax_hm.tick_params(axis="both", which="both", labelsize=axis_tick_fontsize)

        ax_hm.grid(False)

        ax_hm.set_xticks(x1_edges, minor=True)
        ax_hm.set_yticks(x2_edges, minor=True)
        ax_hm.grid(which="minor", color="0.7", linestyle="-", linewidth=2)

        # only show legend if there is something in it
        handles_hm, labels_hm = ax_hm.get_legend_handles_labels()
        if handles_hm:
            leg = ax_hm.legend(
                loc=legend_loc_heatmap,
                fontsize=legend_fontsize,
                **legend_kwargs,
            )
            leg.set_zorder(10)

        # ---------- COLORBAR ----------
        if show_colorbar:
            _label_fs = cbar_label_fontsize or axis_label_fontsize
            _tick_fs = cbar_tick_fontsize or axis_tick_fontsize

            cbar = fig_hm.colorbar(
                im,
                ax=ax_hm,
                fraction=cbar_fraction,
                pad=cbar_pad,
                shrink=cbar_shrink,
                aspect=cbar_aspect,
                extend=cbar_extend,
            )

            cbar.set_label(cbar_label, fontsize=_label_fs)
            cbar.ax.tick_params(labelsize=_tick_fs)

            if cbar_ticks is not None:
                cbar.set_ticks(cbar_ticks)

            if cbar_format is not None:
                cbar.ax.yaxis.set_major_formatter(
                    FormatStrFormatter(cbar_format)
                )

        fig_hm.tight_layout()
        fig_hm.savefig(heat_png, dpi=100, bbox_inches="tight")
        plt.show()
        plt.close(fig_hm)

    # ==========================================================
    # 2) SCATTER FIGURE
    # ==========================================================
    if (not scatter_png.exists()) or overwrite_existing:
        fig_sc, ax_sc = plt.subplots(figsize=figsize_scatter)

        legend_handles = []
        legend_labels = []

        # parental
        if cdg is not None and cdg.size:
            scg = ax_sc.scatter(
                cdg[:, 0], cdg[:, 1],
                s=psize, c=col_parental,
                alpha=0.9, edgecolors="none", zorder=3
            )
            legend_handles.append(scg)
            legend_labels.append("cells")

        # resistant
        if cdr is not None and cdr.size:
            scr = ax_sc.scatter(
                cdr[:, 0], cdr[:, 1],
                s=psize, c=col_resistant,
                alpha=0.9, edgecolors="none", zorder=3
            )
            legend_handles.append(scr)
            legend_labels.append("resistant")

        if show_slice_lines_on_scatter:
            if x0 is not None:
                lx = ax_sc.axvline(x=x0, lw=2, ls="-", alpha=1, color="r")
                legend_handles.append(lx)
                legend_labels.append(fr"$x_1 = {x0:g}$")
            if y0 is not None:
                ly = ax_sc.axhline(y=y0, lw=2, ls="--", alpha=1, color="r")
                legend_handles.append(ly)
                legend_labels.append(fr"$x_2 = {y0:g}$")

        ax_sc.set_xlim(x1_lo, x1_hi)
        ax_sc.set_ylim(x2_lo, x2_hi)
        ax_sc.set_aspect("equal")

        ax_sc.set_xlabel(r"$x_1$ [mm]", fontsize=axis_label_fontsize)
        ax_sc.set_ylabel(r"$x_2$ [mm]", fontsize=axis_label_fontsize)
        ax_sc.tick_params(axis="both", which="both", labelsize=axis_tick_fontsize)

        ax_sc.grid(False)

        ax_sc.set_xticks(x1_edges, minor=True)
        ax_sc.set_yticks(x2_edges, minor=True)
        ax_sc.grid(which="minor", color="0.7", linestyle="-", linewidth=0.5)

        if legend_handles:
            leg_sc = ax_sc.legend(
                legend_handles,
                legend_labels,
                loc=legend_loc_scatter,
                fontsize=legend_fontsize,
                **legend_kwargs,
            )
            leg_sc.set_zorder(10)

        fig_sc.tight_layout()
        fig_sc.savefig(scatter_png, dpi=100, bbox_inches="tight")
        plt.show()
        plt.close(fig_sc)

    return heat_png, scatter_png


from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt


def make_green_cell_scatter_snapshots_5_times(
    data_obj,
    out_dir: Union[str, Path],
    *,
    overwrite_existing: bool = True,
    psize: float = 10.0,
    alpha: float = 0.8,
    col_parental: str = "tab:green",
    figsize_per_panel: Tuple[float, float] = (4.0, 4.0),

    # styling
    axis_label_fontsize: float = 10.0,
    axis_tick_fontsize: float = 9.0,
    title_fontsize: float = 10.0,

    # optional slice lines
    ix: Optional[int] = None,
    iy: Optional[int] = None,
    show_slice_lines: bool = False,
) -> Path:
    """
    Create a 1x5 series of subplots showing only green/parental cell positions
    at 5 equally spaced time points.

    Assumes:
      - `data_obj.x1`, `data_obj.x2` define the spatial grid
      - `data_obj.hoursRange` contains times in hours
      - `data_obj.cdgs[time]` contains Nx2 arrays of green-cell positions in microns
        and is divided by 1000 here to plot in mm
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x1 = np.asarray(data_obj.x1, dtype=float)
    x2 = np.asarray(data_obj.x2, dtype=float)
    t = np.asarray(data_obj.hoursRange, dtype=float)

    if t.size == 0:
        raise ValueError("`data_obj.hoursRange` is empty.")
    if not hasattr(data_obj, "cdgs"):
        raise AttributeError("`data_obj` must have a `cdgs` attribute.")

    nx1 = len(x1)
    nx2 = len(x2)

    if ix is not None and not (0 <= ix < nx1):
        raise IndexError(f"`ix` must be in [0, {nx1 - 1}] or None.")
    if iy is not None and not (0 <= iy < nx2):
        raise IndexError(f"`iy` must be in [0, {nx2 - 1}] or None.")

    x0 = None if ix is None else float(x1[ix])
    y0 = None if iy is None else float(x2[iy])

    # domain extents
    if nx1 > 1:
        dx1 = float((x1[-1] - x1[0]) / (nx1 - 1))
    else:
        dx1 = 1.0
    if nx2 > 1:
        dx2 = float((x2[-1] - x2[0]) / (nx2 - 1))
    else:
        dx2 = 1.0

    x1_lo = x1[0] - dx1 / 2
    x1_hi = x1[-1] + dx1 / 2
    x2_lo = x2[0] - dx2 / 2
    x2_hi = x2[-1] + dx2 / 2

    x1_edges = x1_lo + np.arange(nx1 + 1) * dx1
    x2_edges = x2_lo + np.arange(nx2 + 1) * dx2

    # choose 5 equally spaced time indices
    time_indices = np.linspace(0, len(t) - 1, 5, dtype=int)
    time_indices = np.unique(time_indices)
    chosen_times = t[time_indices]

    # available snapshot keys
    cdg_keys = list(data_obj.cdgs.keys())
    if len(cdg_keys) == 0:
        raise ValueError("`data_obj.cdgs` is empty.")

    cdg_keys_arr = np.asarray(cdg_keys, dtype=float)

    scatter_png = out_dir / "green_cell_scatter_5_times.png"

    if (not scatter_png.exists()) or overwrite_existing:
        n_panels = len(chosen_times)
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(figsize_per_panel[0] * n_panels, figsize_per_panel[1]),
            squeeze=False,
        )
        axes = axes.ravel()

        for ax, hour_T in zip(axes, chosen_times):
            best_key = cdg_keys[int(np.argmin(np.abs(cdg_keys_arr - hour_T)))]
            cdg = np.asarray(data_obj.cdgs.get(best_key, []), dtype=float)

            if cdg.size:
                cdg = cdg / 1000.0
                ax.scatter(
                    cdg[:, 0],
                    cdg[:, 1],
                    s=psize,
                    c=col_parental,
                    alpha=alpha,
                    edgecolors="none",
                    zorder=3,
                )

            if show_slice_lines:
                if x0 is not None:
                    ax.axvline(x=x0, lw=2, ls="-", alpha=1, color="r")
                if y0 is not None:
                    ax.axhline(y=y0, lw=2, ls="--", alpha=1, color="r")

            ax.set_xlim(x1_lo, x1_hi)
            ax.set_ylim(x2_lo, x2_hi)
            ax.set_aspect("equal")

            ax.set_title(f"t = {best_key:g} h", fontsize=title_fontsize)
            ax.set_xlabel(r"$x_1$ [mm]", fontsize=axis_label_fontsize)
            ax.set_ylabel(r"$x_2$ [mm]", fontsize=axis_label_fontsize)
            ax.tick_params(axis="both", which="both", labelsize=axis_tick_fontsize)

            ax.grid(False)
            ax.set_xticks(x1_edges, minor=True)
            ax.set_yticks(x2_edges, minor=True)
            ax.grid(which="minor", color="0.7", linestyle="-", linewidth=0.5)

        fig.tight_layout()
        fig.savefig(scatter_png, dpi=100, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    return scatter_png