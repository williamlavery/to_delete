#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mid-slice evaluation line plots for 2D BINN outputs vs data.

Contains:
    - plot_eval2_midline_only
"""

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize  # not used here, but harmless if shared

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


def plot_eval2_midline_only(
    modelWrappers_dic,
    dataobj,
    save_dic=None,
    save_name: Optional[str] = None,
    base_dir: str = "plots",
    speciesLabel: str = "green",
    IC: int = 0,
    device: str = "cpu",
    num_bins: int = 10,
    label: str = "",
    clean: bool = True,
    K: float = 1.0,
    overwrite: bool = False,
    colors=None,
    tplot: int = 0,
    show_pde_maps: bool = True,
    twoStepBool: int = 0,
    legend_ncols = 2,
    legend_fontsize = 10,
):
    """
    Mid-slice line plots (ensemble mean + min–max) at time endpoints t=0 and t=T.

    Two separate plots are produced:
      1. x2 varying, x1 fixed at mid-slice (u(x2) at x1 = mid)
      2. x1 varying, x2 fixed at mid-slice (u(x1) at x2 = mid)

    Labels use 'data' instead of 'u truth', and there is NO title.
    Min–max bands are shown but not included in the legend.
    Arguments are kept compatible with plot_eval2_with_pde_loss.
    """
    # Respect same save/overwrite workflow
    target = build_save_path(save_dic, save_name, base_dir) if save_dic is not None else None
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    if not colors:
        colors = ['#9013FE', '#5E239D', '#B580FF', '#E5D5FF']

    green_colors = [
        '#003300',  # very dark green
        '#006600',  # dark green
        '#009933',  # medium green
        '#66CC66',  # light green
        '#CCFFCC',  # very light green
    ]

    ulabel = "dn" if twoStepBool else "c"

    # Data
    u = _get_species_u(dataobj, speciesLabel)* dataobj.u_green_max * 10**6
    t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
    Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

    # ---------- Ensemble predictions (u_pred) ----------
    u_pred_list = []
    for mw in modelWrappers_dic.values():
        model = mw.model
        model.eval()
        with torch.no_grad():
            up_flat = model(to_torch(dataobj.inputs, device)) * K
            up = up_flat.reshape(Nx1, Nx2, Nt).cpu().numpy()
        u_pred_list.append(up)

    U = np.stack(u_pred_list, axis=0) * dataobj.u_green_max * 10**6  # [M, Nx1, Nx2, Nt]
    u_pred_mean = U.mean(axis=0)
    u_pred_min = U.min(axis=0)
    u_pred_max = U.max(axis=0)

    # Time endpoints
    t0_idx = 0
    tT_idx = -1  # last time index

    # Mid indices for x1 and x2
    mid_x1 = Nx1 // 2
    mid_x2 = Nx2 // 2

    # =========================================================================
    # 1) Plot: x2 varying, x1 fixed (mid in x1)  -> u(x2) at x1 = mid_x1
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(6, 5))

    # Predictions: t=0
    line_pred_0_x2, = ax1.plot(
        x2, u_pred_mean[mid_x1, :, t0_idx],
        "-", lw=2, alpha=0.9, color=colors[0], marker='.',
        label=rf"$u(0,x)$"
    )
    # Min–max band (no legend entry)
    ax1.fill_between(
        x2, u_pred_min[mid_x1, :, t0_idx], u_pred_max[mid_x1, :, t0_idx],
        alpha=0.25, color=colors[0], label="_nolegend_"
    )

    # Predictions: t=T
    line_pred_T_x2, = ax1.plot(
        x2, u_pred_mean[mid_x1, :, tT_idx],
        "-", lw=2, alpha=0.9, color=colors[1], marker='.',
        label=rf"$u(T,x)$"
    )
    # Min–max band (no legend entry)
    ax1.fill_between(
        x2, u_pred_min[mid_x1, :, tT_idx], u_pred_max[mid_x1, :, tT_idx],
        alpha=0.25, color=colors[1], label="_nolegend_"
    )

    # Data (truth) curves — labelled as "data"
    line_data_0_x2, = ax1.plot(
        x2, u[mid_x1, :, t0_idx],
        marker='.', color=green_colors[2], lw=2,
        label="data (t=0)"
    )
    line_data_T_x2, = ax1.plot(
        x2, u[mid_x1, :, tT_idx],
        marker='.', color=green_colors[0], lw=2,
        label="data (t=T)"
    )

    ax1.set_xlabel("x2 [mm]", fontsize=11)
    ax1.set_ylabel("Cell density [cells mm$^{-2}$]", fontsize=11)
    ax1.set_facecolor("white")

    # Legend: one row, top-left, title with fixed x1
    ax1.legend(
        handles=[line_pred_0_x2, line_pred_T_x2, line_data_0_x2, line_data_T_x2],
        loc="upper left",
        ncol=legend_ncols,
        fontsize=legend_fontsize,
        #title=rf"$x_1 = {x1[mid_x1]:.3g}$",
       # title_fontsize=8,
        framealpha=1,
    )

    plt.tight_layout()

    # =========================================================================
    # 2) Plot: x1 varying, x2 fixed (mid in x2) -> u(x1) at x2 = mid_x2
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(6, 5))

    # Predictions: t=0
    line_pred_0_x1, = ax2.plot(
        x1, u_pred_mean[:, mid_x2, t0_idx],
        "-", lw=2, alpha=0.9, color=colors[0], marker='.',
        label=rf"$u(0,y)$"
    )
    # Min–max band (no legend entry)
    ax2.fill_between(
        x1, u_pred_min[:, mid_x2, t0_idx], u_pred_max[:, mid_x2, t0_idx],
        alpha=0.25, color=colors[0], label="_nolegend_"
    )

    # Predictions: t=T
    line_pred_T_x1, = ax2.plot(
        x1, u_pred_mean[:, mid_x2, tT_idx],
        "-", lw=2, alpha=0.9, color=colors[1], marker='.',
        label=rf"$u(T,y)$"
    )
    # Min–max band (no legend entry)
    ax2.fill_between(
        x1, u_pred_min[:, mid_x2, tT_idx], u_pred_max[:, mid_x2, tT_idx],
        alpha=0.25, color=colors[1], label="_nolegend_"
    )

    # Data (truth) curves — labelled as "data"
    line_data_0_x1, = ax2.plot(
        x1, u[:, mid_x2, t0_idx],
        marker='.', color=green_colors[2], lw=2,
        label="data (t=0)"
    )
    line_data_T_x1, = ax2.plot(
        x1, u[:, mid_x2, tT_idx],
        marker='.', color=green_colors[0], lw=2,
        label="data (t=T)"
    )

    ax2.set_xlabel("x1 [mm]", fontsize=11)
    ax2.set_ylabel("Cell density [cells mm$^{-2}$]", fontsize=11)
    ax2.set_facecolor("white")

    # Legend: one row, top-left, title with fixed x2
    ax2.legend(
        handles=[line_pred_0_x1, line_pred_T_x1, line_data_0_x1, line_data_T_x1],
        loc="upper left",
        ncol=legend_ncols,
        fontsize=legend_fontsize,
        framealpha=1,
        #title=rf"$x_2 = {x2[mid_x2]:.3g}$",
        #title_fontsize=8,
    )

    plt.tight_layout()

    # =========================================================================
    # Saving
    # =========================================================================
    if save_name:
        base = target if target else save_name
        root, ext = os.path.splitext(base)
        if not ext:
            ext = ".png"

        fig1.savefig(root + "_x2mid" + ext, dpi=100,
                     bbox_inches="tight", facecolor="None")
        fig2.savefig(root + "_x1mid" + ext, dpi=100,
                     bbox_inches="tight", facecolor="None")

    plt.show()

    return u_pred_mean

def plot_eval2_midline_only_fwd(
    modelWrappers_dic,
    binn_exts_key,              # <- this is binn_exts[ES][key], dict over split seeds
    dataobj,
    save_dic=None, save_name=None, base_dir="plots",
    speciesLabel="green", IC=0,
    device="cpu", num_bins=10, label="", clean=True, K=1, overwrite=False,
    colors=None, tplot=0, show_pde_maps=True, twoStepBool=0,
    init_type="pred",           # how u_fwd files were saved: ufwd_init{init_type}.npy
    legend_loc_x2="upper left", # legend location for x2-varying plot
    legend_loc_x1="upper left", # legend location for x1-varying plot
    figsize=(7,5),
    legend_ncols=6,
    legend_fontsize=10,
    plot_u_fwd=True             # <--- NEW: toggle forward-sim plotting
):
    """
    Mid-slice line plots (ensemble mean + min–max) at time endpoints t=0 and t=T.

    Now:
      * Uses binn_exts_key (dict over split seeds) to load forward solutions u_fwd.
      * Predictions (BINN) are plotted in blue (with blue shading).
      * Forward sims (Fwd) are plotted in brown (with brown shading), unless plot_u_fwd=False.
      * Data is plotted in green.

    Two separate plots are produced:
      1. x2 varying, x1 fixed at mid-slice (u(x2) at x1 = mid)
      2. x1 varying, x2 fixed at mid-slice (u(x1) at x2 = mid)

    Labels use 'data' instead of 'u truth', and there is NO title.
    Min–max bands are shown but not included in the legend.
    Arguments are kept compatible with plot_eval2_with_pde_loss.

    Additional parameters:
      legend_loc_x2 : str or int
          Matplotlib legend loc for the x2-varying plot (fig1/ax1).
      legend_loc_x1 : str or int
          Matplotlib legend loc for the x1-varying plot (fig2/ax2).
      plot_u_fwd : bool
          If True, plot forward simulations and their min-max bands.
          If False, do not load or plot forward simulations.
    """
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    import os
    import copy

    # Respect same save/overwrite workflow
    target = build_save_path(save_dic, save_name, base_dir) if save_dic is not None else None
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    # Colors
    # BINN predictions (blue tones)
    pred_colors = [
        "#1f77b4",  # t=0
        "#4f9fd8",  # t=T
    ]
    # Fwd sims (brown tones)
    fwd_colors = [
        "#8B4513",  # t=0
        "#C19A6B",  # t=T
    ]
    # Data / truth (greens)
    green_colors = [
        "#003300",  # dark
        "#006600",  # mid-dark
        "#009933",  # mid
        "#66CC66",  # light
        "#CCFFCC",  # very light
    ]

    # ------------------------------------------------------------------
    # Data (truth)
    # ------------------------------------------------------------------
    u = _get_species_u(dataobj, speciesLabel) * dataobj.u_green_max * 10**6
    t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
    Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

    # ------------------------------------------------------------------
    # Ensemble predictions (u_pred) and optional forward sims (u_fwd)
    # ------------------------------------------------------------------
    u_pred_list = []
    u_fwd_list = [] if plot_u_fwd else None

    # iterate over split seeds in a stable order
    for split_seed in sorted(modelWrappers_dic.keys()):
        mw = modelWrappers_dic[split_seed]
        model = mw.model
        model.eval()

        # ----- BINN prediction for this seed -----
        with torch.no_grad():
            up_flat = model(to_torch(dataobj.inputs, device)) * K
            up = up_flat.reshape(Nx1, Nx2, Nt).cpu().numpy()
        u_pred_list.append(up)

        # ----- Forward sim for this seed (load from file) -----
        if plot_u_fwd:
            binn_ext = copy.deepcopy(binn_exts_key[split_seed])
            # Ensure binnTVsplitSeed is consistent
            binn_ext["binnTVsplitSeed"] = split_seed

            filename = build_save_base(
                binn_ext,
                f"ufwd_init{init_type}.npy",
                base_dir="plots",
            )
            u_fwd_seed = np.load(filename) * dataobj.K * dataobj.u_green_max * 10**6
            u_fwd_list.append(u_fwd_seed)

    # Stack ensembles: [M, Nx1, Nx2, Nt]
    U_pred = np.stack(u_pred_list, axis=0) * dataobj.u_green_max * 10**6

    if plot_u_fwd:
        U_fwd = np.stack(u_fwd_list, axis=0)

    # Stats for predictions
    u_pred_mean = U_pred.mean(axis=0)
    u_pred_min  = U_pred.min(axis=0)
    u_pred_max  = U_pred.max(axis=0)

    # Stats for forward sims
    if plot_u_fwd:
        u_fwd_mean = U_fwd.mean(axis=0)
        u_fwd_min  = U_fwd.min(axis=0)
        u_fwd_max  = U_fwd.max(axis=0)
    else:
        u_fwd_mean = None
        u_fwd_min = None
        u_fwd_max = None

    # Time endpoints
    t0_idx = 0
    tT_idx = -1  # last time index

    # Mid indices for x1 and x2
    mid_x1 = Nx1 // 2
    mid_x2 = Nx2 // 2

    # -------------------------------------------------------------------------
    # 1) Plot: x2 varying, x1 fixed (mid in x1)  -> u(x2) at x1 = mid_x1
    # -------------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=figsize)

    # ---------- Predictions (BINN) ----------
    # t = 0
    line_pred_0_x2, = ax1.plot(
        x2, u_pred_mean[mid_x1, :, t0_idx],
        "-", lw=2, alpha=0.9, color=pred_colors[0], marker='.',
        label=r"$\hat{u}(t=0)$"
    )
    ax1.fill_between(
        x2,
        u_pred_min[mid_x1, :, t0_idx],
        u_pred_max[mid_x1, :, t0_idx],
        alpha=0.25, color=pred_colors[0],
        label="_nolegend_",
    )

    # t = T
    line_pred_T_x2, = ax1.plot(
        x2, u_pred_mean[mid_x1, :, tT_idx],
        "-", lw=2, alpha=0.9, color=pred_colors[1], marker='.',
        label=r"$\hat{u}(t=T)$"
    )
    ax1.fill_between(
        x2,
        u_pred_min[mid_x1, :, tT_idx],
        u_pred_max[mid_x1, :, tT_idx],
        alpha=0.25, color=pred_colors[1],
        label="_nolegend_",
    )

    # ---------- Forward sims (Fwd) ----------
    if plot_u_fwd:
        # t = 0
        line_fwd_0_x2, = ax1.plot(
            x2, u_fwd_mean[mid_x1, :, t0_idx],
            marker='s',
            markersize=3,
            linestyle="--", lw=2, alpha=0.9, color=fwd_colors[0],
            label=r"$u_{fwd}(t=0)$",
        )
        ax1.fill_between(
            x2,
            u_fwd_min[mid_x1, :, t0_idx],
            u_fwd_max[mid_x1, :, t0_idx],
            alpha=0.25, color=fwd_colors[0],
            label="_nolegend_",
        )

        # t = T
        line_fwd_T_x2, = ax1.plot(
            x2, u_fwd_mean[mid_x1, :, tT_idx],
            marker='s',
            markersize=3,
            linestyle="--", lw=2, alpha=0.9, color=fwd_colors[1],
            label=r"$u_{fwd}(t=T)$",
        )
        ax1.fill_between(
            x2,
            u_fwd_min[mid_x1, :, tT_idx],
            u_fwd_max[mid_x1, :, tT_idx],
            alpha=0.25, color=fwd_colors[1],
            label="_nolegend_",
        )

    # ---------- Data (truth) ----------
    line_data_0_x2, = ax1.plot(
        x2, u[mid_x1, :, t0_idx],
        marker='.', color=green_colors[2], lw=2,
        label="data(t=0)",
    )
    line_data_T_x2, = ax1.plot(
        x2, u[mid_x1, :, tT_idx],
        marker='.', color=green_colors[0], lw=2,
        label="data(t=T)",
    )

    ax1.set_xlabel("x2 [mm]", fontsize=11)
    ax1.set_ylabel("Cell density [cells mm$^{-2}$]", fontsize=11)
    ax1.set_facecolor("white")

    handles1 = [line_pred_0_x2, line_pred_T_x2]
    if plot_u_fwd:
        handles1 += [line_fwd_0_x2, line_fwd_T_x2]
    handles1 += [line_data_0_x2, line_data_T_x2]

    ax1.legend(
        handles=handles1,
        loc=legend_loc_x2,
        ncol=legend_ncols,
        fontsize=legend_fontsize,
        framealpha=1,
    )

    fig1.tight_layout()

    # -------------------------------------------------------------------------
    # 2) Plot: x1 varying, x2 fixed (mid in x2) -> u(x1) at x2 = mid_x2
    # -------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=figsize)

    # ---------- Predictions (BINN) ----------
    # t = 0
    line_pred_0_x1, = ax2.plot(
        x1, u_pred_mean[:, mid_x2, t0_idx],
        "-", lw=2, alpha=0.9, color=pred_colors[0], marker='.',
        label=r"$\hat{u}(t=0)$"
    )
    ax2.fill_between(
        x1,
        u_pred_min[:, mid_x2, t0_idx],
        u_pred_max[:, mid_x2, t0_idx],
        alpha=0.25, color=pred_colors[0],
        label="_nolegend_",
    )

    # t = T
    line_pred_T_x1, = ax2.plot(
        x1, u_pred_mean[:, mid_x2, tT_idx],
        "-", lw=2, alpha=0.9, color=pred_colors[1], marker='.',
        label=r"$\hat{u}(t=T)$"
    )
    ax2.fill_between(
        x1,
        u_pred_min[:, mid_x2, tT_idx],
        u_pred_max[:, mid_x2, tT_idx],
        alpha=0.25, color=pred_colors[1],
        label="_nolegend_",
    )

    # ---------- Forward sims (Fwd) ----------
    if plot_u_fwd:
        # t = 0
        line_fwd_0_x1, = ax2.plot(
            x1, u_fwd_mean[:, mid_x2, t0_idx],
            marker='s',
            markersize=3,
            linestyle="--", lw=2, alpha=0.9, color=fwd_colors[0],
            label=r"$u_{fwd}(t=0)$",
        )
        ax2.fill_between(
            x1,
            u_fwd_min[:, mid_x2, t0_idx],
            u_fwd_max[:, mid_x2, t0_idx],
            alpha=0.25, color=fwd_colors[0],
            label="_nolegend_",
        )

        # t = T
        line_fwd_T_x1, = ax2.plot(
            x1, u_fwd_mean[:, mid_x2, tT_idx],
            marker='s',
            markersize=3,
            linestyle="--", lw=2, alpha=0.9, color=fwd_colors[1],
            label=r"$u_{fwd}(t=T)$",
        )
        ax2.fill_between(
            x1,
            u_fwd_min[:, mid_x2, tT_idx],
            u_fwd_max[:, mid_x2, tT_idx],
            alpha=0.25, color=fwd_colors[1],
            label="_nolegend_",
        )

    # ---------- Data (truth) ----------
    line_data_0_x1, = ax2.plot(
        x1, u[:, mid_x2, t0_idx],
        marker='.', color=green_colors[2], lw=2,
        label="data(t=0)",
    )
    line_data_T_x1, = ax2.plot(
        x1, u[:, mid_x2, tT_idx],
        marker='.', color=green_colors[0], lw=2,
        label="data(t=T)",
    )

    ax2.set_xlabel("x1 [mm]", fontsize=11)
    ax2.set_ylabel("Cell density [cells mm$^{-2}$]", fontsize=11)
    ax2.set_facecolor("white")

    handles2 = [line_pred_0_x1, line_pred_T_x1]
    if plot_u_fwd:
        handles2 += [line_fwd_0_x1, line_fwd_T_x1]
    handles2 += [line_data_0_x1, line_data_T_x1]

    ax2.legend(
        handles=handles2,
        loc=legend_loc_x1,
        ncol=legend_ncols,
        fontsize=legend_fontsize,
        framealpha=1,
    )

    fig2.tight_layout()

    # -------------------------------------------------------------------------
    # Saving
    # -------------------------------------------------------------------------
    if save_name:
        base = target if target else save_name
        root, ext = os.path.splitext(base)
        if not ext:
            ext = ".png"

        fig1.savefig(
            root + "_x2mid" + ext,
            dpi=100,
            bbox_inches="tight",
            facecolor="None"
        )
        print("saved first fig", root + "_x2mid" + ext)

        fig2.savefig(
            root + "_x1mid" + ext,
            dpi=100,
            bbox_inches="tight",
            facecolor="None"
        )
        print("saved second fig", root + "_x1mid" + ext)

    plt.show()

    return u_pred_mean, u_fwd_mean