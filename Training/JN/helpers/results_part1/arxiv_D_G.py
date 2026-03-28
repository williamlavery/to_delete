#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Growth and diffusion vs density plots across epochs.

Contains:
    - plot_eval_GD_multi_epochs_gif
    - plot_eval_GD_multi_epochs_single_model
"""

import os
import sys
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D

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
    hist_properties_wrapper
)

def plot_eval_G_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1700,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None
):
    """
    Plot mean/min–max bands of G(u) per group (analogous to plot_eval_D_multi),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).
    Prints each group's histogram area (should be ~1 if densities).
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: G(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    # collect histogram results to plot later:
    # (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group)
    hist_results = []
    sizes = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        G_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        for i, wrapper in enumerate(wrappers):
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            # per-wrapper u-scale by species
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                grow_pred = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()

            # group reference grid for G(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                G_pred_np_sorted = grow_pred.detach().cpu().numpy()[sort_idx_ref]
                G_ensemble.append(G_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                G_sorted = grow_pred.detach().cpu().numpy()[sort_idx]
                G_on_ref = np.interp(u_ref_np, u_sorted, G_sorted)
                G_ensemble.append(G_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # Use MASS (sum of counts); keeps same convention as D()
            total = hist_counts.sum()
            mass = hist_counts  # (hist_counts / total) if you want probability mass

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # percentile vlines on G plot (per wrapper; now with fixed blue and NO labels)
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            if i == 0:
                labels = ["5% percentile", "95% percentile"]
            else:
                labels = [None, None]
 
            ax.axvline(low_u  * K * u_sf, color=color, ls="-.", lw=1, alpha=0.7, label=labels[0])
            ax.axvline(high_u * K * u_sf, color=color, ls="--", lw=1, alpha=0.7, label=labels[1])

        if not G_ensemble:
            continue

        # store per-group scale
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))

        # aggregate G(u)
        G_ensemble = np.concatenate(G_ensemble, axis=0)  # [runs, N_ref]
        G_mean = G_ensemble.mean(axis=0)
        G_min  = G_ensemble.min(axis=0)
        G_max  = G_ensemble.max(axis=0)
        results.append((label, color, u_ref_np, G_mean, G_min, G_max))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # normalize group weights (for histogram mixing)
    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    # plot G(u) ensembles
    for i, (label, color, u_ref_np, G_mean, G_min, G_max) in enumerate(results):
        u_scale = float(u_sf_all[i][0]) if u_sf_all[i] else 1.0
        ax.plot(u_ref_np * K * u_scale, G_mean, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(u_ref_np * K * u_scale, G_min, G_max, alpha=0.4, color=color)

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    if x_lim: ax.set_xlim(x_lim)
    if y_lim: ax.set_ylim(y_lim)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
    plt.show()
    plt.close(fig)

    # ---------- Figure 2: averaged data histogram per group (overlaid bars) ----------
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group) in enumerate(hist_results):
            widths = np.diff(edges_ref)  # in "u" units

            # Weight by group contribution (sizes[j]) to mix groups, like D()
            density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

            # Scale x by K and group scale factor; scale widths likewise to preserve area
            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1],
                density,
                width=widths_scaled,
                align="edge",
                alpha=0.5,
                color=color,
                edgecolor="none",
                label=label
            )

        ax_h.set_facecolor("white")
        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("Frequency", fontsize=11)

        if legend_pos is not None:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            print(by_lab)  # optional: echo unique legend entries
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="lower right", bbox_to_anchor=legend_pos,
                        ncols=legend_ncols, fontsize=legend_fontsize)

        if x_lim: ax_h.set_xlim(x_lim)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite, dpi=100)
            if save_dir2:
                save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)
        plt.show()
        plt.close(fig_h)
def plot_eval_D_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None
):
    """
    Plot mean/min–max bands of D(u) per group (Figure 1),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).
    Prints each group's histogram area (should be ~1).
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: D(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    # collect histogram results to plot later:
    # (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group)
    hist_results = []
    sizes = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        D_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        for i, wrapper in enumerate(wrappers):
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                diff_pred = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()

            # group reference grid for D(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                D_pred_np_sorted = diff_pred.detach().cpu().numpy()[sort_idx_ref]
                D_ensemble.append(D_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                D_sorted = diff_pred.detach().cpu().numpy()[sort_idx]
                D_on_ref = np.interp(u_ref_np, u_sorted, D_sorted)
                D_ensemble.append(D_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # Normalize this wrapper's histogram to probability MASS (sum=1)
            total = hist_counts.sum()
            mass = hist_counts  # (hist_counts / total) if total > 0 else hist_counts

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # percentile vlines on D plot
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            # use same blue as in GD-epochs plots and NO legend labels
            if i == 0:
                labels = ["5% percentile", "95% percentile"]
            else:
                labels = [None, None]
            ax.axvline(low_u  * K * u_sf, color=color, ls="-.", lw=1, alpha=0.7, label=labels[0])
            ax.axvline(high_u * K * u_sf, color=color, ls="--", lw=1, alpha=0.7, label=labels[1])

        if not D_ensemble:
            continue

        # store per-group scale
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))

        # aggregate D(u)
        D_ensemble = np.concatenate(D_ensemble, axis=0)  # [runs, N_ref]
        D_mean = D_ensemble.mean(axis=0)
        D_min  = D_ensemble.min(axis=0)
        D_max  = D_ensemble.max(axis=0)
        results.append((label, color, u_ref_np, D_mean, D_min, D_max))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # plot D(u) ensembles
    for i, (label, color, u_ref_np, D_mean, D_min, D_max) in enumerate(results):
        u_scale = float(u_sf_all[i][0]) if u_sf_all[i] else 1.0
        ax.plot(u_ref_np * K * u_scale, D_mean, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(u_ref_np * K * u_scale, D_min, D_max, alpha=0.4, color=color)

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    if legend_pos is not None:
        ax.legend(loc="lower right", bbox_to_anchor=legend_pos, ncols=legend_ncols, fontsize=legend_fontsize)

    if x_lim: ax.set_xlim(x_lim)
    if y_lim: ax.set_ylim(y_lim)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2:  
            save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)

    plt.show()
    plt.close(fig)

    sizes = np.array(sizes)
    sizes = sizes/np.sum(sizes)

    # ---------- Figure 2: averaged data histogram per group (overlaid bars) ----------
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group) in enumerate(hist_results):
            # Convert averaged MASS to DENSITY using bin widths (so integral ≈ 1)
            widths = np.diff(edges_ref)                                  # in "u" units
            # len(mass_mean_ref) == len(widths) for torch.histogram outputs

            density = mass_mean_ref * sizes[j]  # / np.maximum(widths, 1e-12)

            # Scale x by K and group scale factor; scale widths likewise to preserve area
            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            # ---- BAR PLOT (overlaid) ----
            ax_h.bar(
                edges_scaled[:-1],
                density,
                width=widths_scaled,
                align="edge",
                alpha=0.5,
                color=color,
                edgecolor="none",
                label=label
            )

        ax_h.set_facecolor("white")
        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("Frequency", fontsize=11)

        # keep a single legend entry per label (in case of duplicate labels/colors)
        if legend_pos is not None:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            print(by_lab)
            ax_h.legend(by_lab.values(), by_lab.keys(),
                        loc="lower right", bbox_to_anchor=legend_pos,
                        ncols=legend_ncols, fontsize=legend_fontsize)

        if x_lim: ax_h.set_xlim(x_lim)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite, dpi=100)
        plt.show()
        plt.close(fig_h)





def plot_eval_GD_multi_epochs_single_model(
    modelWrapper_dics_nested,
    dataobj,
    speciesLabel,
    save_dic,
    save_name,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    base_dir="plots",
    fill=True,               # kept in signature but not used
    overwrite=False,
    legend_pos_D=(0.5, 0.5), # unused
    legend_pos_G=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(8, 8),
    x_lim=None,
    y_lim_G=None,
    y_lim_D=None,
    axis_labels=True,
    epoch_step=1,
    fps=6,                   # unused
    dpi=100,
    epochs_sf=100,           # sampling: stored preds every `epochs_sf` training epochs
    save_dir2=None,
    model_index=0,           # which repeat/model to use within each group,
    # --- NEW ARGS: base colours ---
    diffusion_base_color="#d35400",
    diffusion_best_color="#a04000",
    growth_base_color="#2e7d32",
    growth_best_color="#006400",
    gray_base_color="#808080",
):
    """
    Static growth & diffusion plots across epochs for a *single model* per group.

    Differences vs `plot_eval_GD_multi_epochs_gif`:
      - For each group, we select exactly ONE wrapper (model) using `model_index`
        from that group's inner dict (keys sorted for determinism).
      - All curves, y-limits, and colouring (incl. last_improved / best epoch)
        are computed from this single selected model, not the mean across repeats.

    Behaviour:
      - For each group, create its own figure for growth and its own figure for diffusion.
      - Within each figure, all stored epochs of the selected model are plotted.
      - Colour scheme PER GROUP using that model's last_improved (raw training epoch).
      - Legends:
          * 3 example coloured epochs
          * one grey exemplar if any post-best epochs
          * evaluated best model as thick black line
          * percentile reference lines
    """
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D

    # ---- output "base" path
    out_base = build_save_base(save_dic, save_name, base_dir=base_dir)
    base_root, _ = os.path.splitext(out_base)

    # ---- groups / labels
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = outer_keys[:]

    if len(outer_keys) == 0:
        raise ValueError("No groups in modelWrapper_dics_nested.")

    # ---- choose ONE wrapper (model) per group based on model_index
    selected_wrappers = {}
    for gkey, group_dic in modelWrapper_dics_nested.items():
        if not group_dic:
            raise ValueError(f"Group '{gkey}' has no models/wrappers.")
        inner_keys = sorted(group_dic.keys())
        if model_index < 0 or model_index >= len(inner_keys):
            raise IndexError(
                f"model_index={model_index} out of range for group '{gkey}' "
                f"(has {len(inner_keys)} models)."
            )
        chosen_key = inner_keys[model_index]
        selected_wrappers[gkey] = group_dic[chosen_key]

    # ---- histogram percentiles (x-refs; returned in normalized u)
    h_props = hist_properties(dataobj, speciesLabel=speciesLabel, num_bins=num_bins)
    low_u, high_u = h_props["low_count"], h_props["high_count"]

    # ---- helper to get scale factor sf from a wrapper/model
    def _get_sf(wrapper, species):
        mdl = wrapper.model
        val = None
        if species.lower() == "red" and hasattr(mdl, "u_red_max"):
            val = float(mdl.u_red_max) * 1e6
        elif species.lower() == "green" and hasattr(mdl, "u_green_max"):
            val = float(mdl.u_green_max) * 1e6
        elif hasattr(mdl, "u_max"):
            val = float(mdl.u_max) * 1e6

        if val is None or not np.isfinite(val) or val <= 0:
            val = 1.0
        return val

    # ---- make x-grid PER GROUP in PHYSICAL UNITS (using the selected model)
    x_vals_by_group = {}
    sf_by_group = {}
    for gkey, wrapper in selected_wrappers.items():
        u_vals_np = np.asarray(wrapper.model.u_vals).flatten()  # normalized u in [0,1]
        sf = _get_sf(wrapper, speciesLabel)                     # cells/mm^2 per 1.0 of u
        sf_by_group[gkey] = sf
        x_vals_by_group[gkey] = (u_vals_np * sf * K)            # physical density: cells/mm^2

    # ---- utility to get global MAX stored epochs over selected models only
    def _max_epochs_selected(selected, attr):
        m = 0
        for w in selected.values():
            m = max(m, len(getattr(w, attr)))
        return m

    max_epochs_G = _max_epochs_selected(selected_wrappers, "growth_preds")
    max_epochs_D = _max_epochs_selected(selected_wrappers, "diffusion_preds")
    max_epochs_all = max(max_epochs_G, max_epochs_D)
    if max_epochs_all <= 0:
        raise ValueError("No epochs available (growth/diffusion preds missing).")

    # ---- epoch indices
    epochs = list(range(0, max_epochs_all, max(1, int(epoch_step))))
    if epochs[-1] != (max_epochs_all - 1):
        epochs.append(max_epochs_all - 1)

    def _as_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().flatten().numpy()
        return np.asarray(x).flatten()

    def _get_pred_or_zeros(wrapper, attr, ep, target_len):
        seq = getattr(wrapper, attr)
        if ep < len(seq):
            arr = _as_numpy(seq[ep])
            if arr.size < target_len:
                out = np.zeros(target_len, dtype=float)
                out[:arr.size] = arr
                return out
            elif arr.size > target_len:
                return arr[:target_len]
            else:
                return arr
        else:
            return np.zeros(target_len, dtype=float)

    # ---- precompute global y-limits across ALL epochs for selected models
    def _global_y_limits_selected(selected, attr):
        y_min, y_max = np.inf, -np.inf
        for ep in epochs:
            for gkey, w in selected.items():
                xg = x_vals_by_group[gkey]
                arr = _get_pred_or_zeros(w, attr, ep, target_len=len(xg))
                y_min = min(y_min, float(arr.min()))
                y_max = max(y_max, float(arr.max()))
        return (y_min if np.isfinite(y_min) else 0.0,
                y_max if np.isfinite(y_max) else 1.0)

    g_ymin, g_ymax = _global_y_limits_selected(selected_wrappers, "growth_preds")
    d_ymin, d_ymax = _global_y_limits_selected(selected_wrappers, "diffusion_preds")
    if y_lim_G is not None:
        g_ymin, g_ymax = y_lim_G
    if y_lim_D is not None:
        d_ymin, d_ymax = y_lim_D

    # ---- per-group last_improved in RAW TRAINING EPOCHS (single model)
    last_improved_raw_by_group = {}
    for gkey, w in selected_wrappers.items():
        if hasattr(w, "last_improved"):
            last_improved_raw_by_group[gkey] = int(w.last_improved)
        else:
            last_improved_raw_by_group[gkey] = (max_epochs_all - 1) * epochs_sf

    # ---- colour helpers
    def _blend_with_white(base_color, t):
        br, bg, bb, ba = to_rgba(base_color)
        r = (1 - t) * 1.0 + t * br
        g = (1 - t) * 1.0 + t * bg
        b = (1 - t) * 1.0 + t * bb
        return (r, g, b, ba)

    # use user-provided base/best colours
    gray_base = gray_base_color
    base_orange = growth_base_color
    dark_orange = growth_best_color
    base_green = diffusion_base_color
    dark_green = diffusion_best_color

    def _gray_color(ep, gray_epochs):
        if not gray_epochs:
            return to_rgba(gray_base)

        gray_sorted = sorted(gray_epochs)
        idx = gray_sorted.index(ep)

        if len(gray_sorted) == 1:
            frac = 1.0
        else:
            frac = 1.0 - (idx / (len(gray_sorted) - 1))

        t = 0.4 + 0.6 * frac
        r, g, b, _ = _blend_with_white(gray_base, t)
        alpha = 0.3 + 0.6 * frac

        return (r, g, b, alpha)

    def _growth_color(ep, colored_epochs, gray_epochs):
        if ep in colored_epochs:
            colored_sorted = sorted(colored_epochs)
            best_ep = max(colored_sorted)
            if ep == best_ep:
                return to_rgba(dark_orange)

            idx = colored_sorted.index(ep)
            if len(colored_sorted) == 1:
                t_raw = 0.0
            else:
                t_raw = idx / (len(colored_sorted) - 1)
            t = 0.2 + 0.7 * t_raw
            return _blend_with_white(base_orange, t)

        if ep in gray_epochs:
            return _gray_color(ep, gray_epochs)

        return to_rgba(gray_base)

    def _diffusion_color(ep, colored_epochs, gray_epochs):
        if ep in colored_epochs:
            colored_sorted = sorted(colored_epochs)
            best_ep = max(colored_sorted)
            if ep == best_ep:
                return to_rgba(dark_green)

            idx = colored_sorted.index(ep)
            if len(colored_sorted) == 1:
                t_raw = 0.0
            else:
                t_raw = idx / (len(colored_sorted) - 1)
            t = 0.2 + 0.7 * t_raw
            return _blend_with_white(base_green, t)

        if ep in gray_epochs:
            return _gray_color(ep, gray_epochs)

        return to_rgba(gray_base)

    # =========================================================
    # 1) GROWTH: one figure per group
    # =========================================================
    for gkey, label in zip(outer_keys, labels):
        xg = x_vals_by_group[gkey]
        sf = sf_by_group[gkey]
        wrapper = selected_wrappers[gkey]
        last_best_raw = last_improved_raw_by_group[gkey]

        colored_epochs = [ep for ep in epochs if (ep * epochs_sf) <= last_best_raw + 1e-9]
        gray_epochs = [ep for ep in epochs if (ep * epochs_sf) > last_best_raw + 1e-9]

        out_png_growth = f"{base_root}_growth_{gkey}_model{model_index}.png"

        if (not overwrite) and os.path.isfile(out_png_growth):
            print(f"Growth file exists and overwrite=False; skipping: {out_png_growth}")
        else:
            figG, ax = plt.subplots(figsize=figsize)

            best_model_handle = None
            for ep in epochs:
                arr = _get_pred_or_zeros(wrapper, "growth_preds", ep, target_len=len(xg))
                col = _growth_color(ep, colored_epochs, gray_epochs)
                z = 1 if ep in gray_epochs else 2
                ax.plot(xg, arr, lw=3, color=col, zorder=z)

            sample_model = wrapper.model
            u_vals_torch = getattr(sample_model, "u_vals_torch", None)

            if u_vals_torch is not None and hasattr(sample_model, "growth"):
                sample_model.eval()
                with torch.no_grad():
                    if hasattr(sample_model, "G_scale"):
                        growth_eval = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()
                    else:
                        growth_eval = sample_model.growth(u_vals_torch).flatten()

                growth_eval_np = _as_numpy(growth_eval)
                ax.plot(
                    xg,
                    growth_eval_np,
                    lw=3,
                    ls="-",
                    color="k",
                    zorder=5,
                    label="_nolegend_",
                )

                best_model_handle = Line2D(
                    [0], [0],
                    lw=3,
                    ls="-",
                    color="k",
                    label=f"best model (epoch = {last_best_raw})",
                )

            # --- shaded 5–95% percentile region ---

            # --- shade OUTSIDE 5–95% percentile region ---
            low_x = low_u * sf * K
            high_x = high_u * sf * K

            # get current x-limits (after set_xlim if used)
            xmax, xmin = h_props["max_count"]* sf * K,h_props["min_count"]* sf * K

            # left tail
            if low_x > xmin:
                ax.axvspan(
                    xmin,
                    low_x,
                    color="gray",
                    alpha=0.12,
                    zorder=0,
                )

            # right tail
            if high_x < xmax:
                ax.axvspan(
                    high_x,
                    xmax,
                    color="gray",
                    alpha=0.12,
                    zorder=0,
                )

            print(
                f"{label} — Growth vs density (single model #{model_index}, epochs coloured by best epoch)"
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(g_ymin, g_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cells/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)

            legend_handles = []

            if colored_epochs:
                colored_sorted = sorted(colored_epochs)
                n_col = len(colored_sorted)
                num_demo = min(3, n_col)
                demo_positions = sorted(
                    {int(round(x)) for x in np.linspace(0, n_col - 1, num_demo)}
                )
                for pos in demo_positions:
                    ep_demo = colored_sorted[pos]
                    train_ep_demo = ep_demo * epochs_sf
                    color_demo = _growth_color(ep_demo, colored_epochs, gray_epochs)
                    legend_handles.append(
                        Line2D(
                            [0], [0],
                            color=color_demo,
                            lw=3,
                            label=f"epoch = {train_ep_demo}",
                        )
                    )

            if gray_epochs:
                gray_sorted = sorted(gray_epochs)
                ep_demo = gray_sorted[0]
                train_ep_demo = ep_demo * epochs_sf
                color_demo = _gray_color(ep_demo, gray_epochs)
                legend_handles.append(
                    Line2D(
                        [0], [0],
                        color=color_demo,
                        lw=3,
                        label=f"> best (≥ epoch {train_ep_demo})",  # 
                    )
                )

            if best_model_handle is not None:
                legend_handles.append(best_model_handle)

            # perc5_handle = Line2D(
            #     [0], [0],
            #     color="#1e6bb8",
            #     ls="-.",
            #     lw=1,
            #     label="5 % percentile",
            # )
            # perc95_handle = Line2D(
            #     [0], [0],
            #     color="#1e6bb8",
            #     ls="--",
            #     lw=1,
            #     label="95 % percentile",
            # )
            # legend_handles.extend([perc5_handle, perc95_handle])

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                    frameon=False,
                    facecolor="white",     # solid background color
                    framealpha=1.0,        # fully opaque (solid)
                    loc=legend_pos_G,
                )
            ax.grid(False)
            figG.tight_layout()
            os.makedirs(os.path.dirname(out_png_growth), exist_ok=True)
            figG.savefig(out_png_growth, dpi=dpi, bbox_inches="tight")
            plt.show()
            plt.close(figG)
            print(f"Saved growth plot for {gkey}, model_index={model_index}: {out_png_growth}")

            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_growth_2 = os.path.join(save_dir2, os.path.basename(out_png_growth))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_growth)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
                fig_copy.tight_layout()
                fig_copy.savefig(out_png_growth_2, dpi=dpi, bbox_inches="tight")
                plt.close(fig_copy)
                print(f"Also saved second copy of growth plot for {gkey}: {out_png_growth_2}")

    # =========================================================
    # 2) DIFFUSION: one figure per group
    # =========================================================
    for gkey, label in zip(outer_keys, labels):
        xg = x_vals_by_group[gkey]
        sf = sf_by_group[gkey]
        wrapper = selected_wrappers[gkey]
        last_best_raw = last_improved_raw_by_group[gkey]

        colored_epochs = [ep for ep in epochs if (ep * epochs_sf) <= last_best_raw + 1e-9]
        gray_epochs = [ep for ep in epochs if (ep * epochs_sf) > last_best_raw + 1e-9]

        out_png_diffusion = f"{base_root}_diffusion_{gkey}_model{model_index}.png"

        if (not overwrite) and os.path.isfile(out_png_diffusion):
            print(f"Diffusion file exists and overwrite=False; skipping: {out_png_diffusion}")
        else:
            figD, ax = plt.subplots(figsize=figsize)

            best_model_handle = None
            for ep in epochs:
                arr = _get_pred_or_zeros(wrapper, "diffusion_preds", ep, target_len=len(xg))
                col = _diffusion_color(ep, colored_epochs, gray_epochs)
                z = 1 if ep in gray_epochs else 2
                ax.plot(xg, arr, lw=3, color=col, zorder=z)

            sample_model = wrapper.model
            u_vals_torch = getattr(sample_model, "u_vals_torch", None)

            if u_vals_torch is not None and hasattr(sample_model, "diffusion"):
                sample_model.eval()
                with torch.no_grad():
                    if hasattr(sample_model, "D_scale"):
                        diff_eval = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()
                    else:
                        diff_eval = sample_model.diffusion(u_vals_torch).flatten()

                diff_eval_np = _as_numpy(diff_eval)
                ax.plot(
                    xg,
                    diff_eval_np,
                    lw=3,
                    ls="-",
                    color="k",
                    zorder=5,
                    label="_nolegend_",
                )

                best_model_handle = Line2D(
                    [0], [0],
                    lw=3,
                    ls="-",
                    color="k",
                    label=f"best model (epoch = {last_best_raw})",
                )


            # --- shade OUTSIDE 5–95% percentile region ---
            low_x = low_u * sf * K
            high_x = high_u * sf * K

            # get current x-limits (after set_xlim if used)
            xmax, xmin = h_props["max_count"]* sf * K,h_props["min_count"]* sf * K

            print("high_x", high_x)
            print("low_x", low_x)
            print("xmax",xmax)
            print("xmin",xmin)

            # left tail
            if low_x > xmin:
                ax.axvspan(
                    xmin,
                    low_x,
                    color="gray",
                    alpha=0.12,
                    zorder=0,
                )

            # right tail
            if high_x < xmax:
                ax.axvspan(
                    high_x,
                    xmax,
                    color="gray",
                    alpha=0.12,
                    zorder=0,
                )
            print(
                f"{label} — Diffusion vs density (single model #{model_index}, epochs coloured by best epoch)"
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(d_ymin, d_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cells/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)

            legend_handles = []

            if colored_epochs:
                colored_sorted = sorted(colored_epochs)
                n_col = len(colored_sorted)
                num_demo = min(3, n_col)
                demo_positions = sorted(
                    {int(round(x)) for x in np.linspace(0, n_col - 1, num_demo)}
                )
                for pos in demo_positions:
                    ep_demo = colored_sorted[pos]
                    train_ep_demo = ep_demo * epochs_sf
                    color_demo = _diffusion_color(ep_demo, colored_epochs, gray_epochs)
                    legend_handles.append(
                        Line2D(
                            [0], [0],
                            color=color_demo,
                            lw=3,
                            label=f"epoch = {train_ep_demo}",
                        )
                    )

            if gray_epochs:
                gray_sorted = sorted(gray_epochs)
                ep_demo = gray_sorted[0]
                train_ep_demo = ep_demo * epochs_sf
                color_demo = _gray_color(ep_demo, gray_epochs)
                legend_handles.append(
                    Line2D(
                        [0], [0],
                        color=color_demo,
                        lw=3,
                        label=f"> best (≥ epoch {train_ep_demo})",
                    )
                )

            if best_model_handle is not None:
                legend_handles.append(best_model_handle)

            # perc5_handle = Line2D(
            #     [0], [0],
            #     color="#1e6bb8",
            #     ls="-.",
            #     lw=1,
            #     label="5 % percentile",
            # )
            # perc95_handle = Line2D(
            #     [0], [0],
            #     color="#1e6bb8",
            #     ls="--",
            #     lw=1,
            #     label="95 % percentile",
            # )
            # legend_handles.extend([perc5_handle, perc95_handle])

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                        frameon=False,
                        facecolor="white",     # solid background color
                        framealpha=1.0,        # fully opaque (solid)
                        loc=legend_pos_D,
                )
            ax.grid(False)
            figD.tight_layout()

            os.makedirs(os.path.dirname(out_png_diffusion), exist_ok=True)
            figD.savefig(out_png_diffusion, dpi=dpi, bbox_inches="tight")
            plt.show()
            plt.close(figD)
            print(f"Saved diffusion plot for {gkey}, model_index={model_index}: {out_png_diffusion}")

            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_diffusion_2 = os.path.join(save_dir2, os.path.basename(out_png_diffusion))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_diffusion)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
                fig_copy.tight_layout()
                fig_copy.savefig(out_png_diffusion_2, dpi=dpi, bbox_inches="tight")
                plt.show()
                plt.close(fig_copy)
                print(f"Also saved second copy of diffusion plot for {gkey}: {out_png_diffusion_2}")


def plot_eval_G_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1700,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None
):
    """
    Plot mean/min–max bands of G(u) per group (analogous to plot_eval_D_multi),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).
    Prints each group's histogram area (should be ~1 if densities).
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: G(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    # collect histogram results to plot later:
    # (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group)
    hist_results = []
    sizes = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        G_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        for i, wrapper in enumerate(wrappers):
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            # per-wrapper u-scale by species
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                grow_pred = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()

            # group reference grid for G(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                G_pred_np_sorted = grow_pred.detach().cpu().numpy()[sort_idx_ref]
                G_ensemble.append(G_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                G_sorted = grow_pred.detach().cpu().numpy()[sort_idx]
                G_on_ref = np.interp(u_ref_np, u_sorted, G_sorted)
                G_ensemble.append(G_on_ref[None, :])

            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # Use MASS (sum of counts); keeps same convention as D()
            total = hist_counts.sum()
            mass = hist_counts  # (hist_counts / total) if you want probability mass

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # -------- percentiles per WRAPPER --------
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])

            # Only the FIRST wrapper in the group contributes legend labels;
            # subsequent wrappers use the same colour but no label.
            if i == 0:
                label_low = "5% percentile"
                label_high = "95% percentile"
            else:
                label_low = None
                label_high = None

            ax.axvline(
                low_u * K * u_sf,
                color=color,
                ls="-.",
                lw=1,
                alpha=0.7,
                label=label_low,
            )
            ax.axvline(
                high_u * K * u_sf,
                color=color,
                ls="--",
                lw=1,
                alpha=0.7,
                label=label_high,
            )

        if not G_ensemble:
            continue

        # store per-group scale
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))

        # aggregate G(u)
        G_ensemble = np.concatenate(G_ensemble, axis=0)  # [runs, N_ref]
        G_mean = G_ensemble.mean(axis=0)
        G_min  = G_ensemble.min(axis=0)
        G_max  = G_ensemble.max(axis=0)
        results.append((label, color, u_ref_np, G_mean, G_min, G_max))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # normalize group weights (for histogram mixing)
    if len(sizes) > 0:
        sizes = np.array(sizes, dtype=float)
        sizes = sizes / np.sum(sizes)
    else:
        sizes = np.array([])

    # plot G(u) ensembles
    for i, (label, color, u_ref_np, G_mean, G_min, G_max) in enumerate(results):
        u_scale = float(u_sf_all[i][0]) if u_sf_all[i] else 1.0
        ax.plot(u_ref_np * K * u_scale, G_mean, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(u_ref_np * K * u_scale, G_min, G_max, alpha=0.4, color=color)

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    if legend_pos is not None:
        # Deduplicate legend entries so percentiles appear only once
        handles, lbls = ax.get_legend_handles_labels()
        by_lab = dict(zip(lbls, handles))
        ax.legend(
            by_lab.values(),
            by_lab.keys(),
            loc="lower right",
            bbox_to_anchor=legend_pos,
            ncols=legend_ncols,
            fontsize=legend_fontsize,
        )

    if x_lim: ax.set_xlim(x_lim)
    if y_lim: ax.set_ylim(y_lim)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
    plt.show()
    plt.close(fig)

    # ---------- Figure 2: averaged data histogram per group (overlaid bars) ----------
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group) in enumerate(hist_results):
            widths = np.diff(edges_ref)  # in "u" units

            # Weight by group contribution (sizes[j]) to mix groups, like D()
            density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

            # Scale x by K and group scale factor; scale widths likewise to preserve area
            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            ax_h.bar(
                edges_scaled[:-1],
                density,
                width=widths_scaled,
                align="edge",
                alpha=0.5,
                color=color,
                edgecolor="none",
                label=label
            )

        ax_h.set_facecolor("white")
        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("Frequency", fontsize=11)

        if legend_pos is not None:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            print(by_lab)  # optional: echo unique legend entries
            ax_h.legend(
                by_lab.values(),
                by_lab.keys(),
                loc="lower right",
                bbox_to_anchor=legend_pos,
                ncols=legend_ncols,
                fontsize=legend_fontsize,
            )

        if x_lim: ax_h.set_xlim(x_lim)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite, dpi=100)
            if save_dir2:
                save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)
        plt.show()
        plt.close(fig_h)


def plot_eval_D_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    name=None,
    fill=True,
    legend_pos=(0.5, 0.5),
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(7, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    save_dir2=None
):
    """
    Plot mean/min–max bands of D(u) per group (Figure 1),
    plus a second figure with wrapper-averaged data histograms per group (as overlaid bars).
    Prints each group's histogram area (should be ~1).
    """
    # Build target path (prefer structured inputs)
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # Prepare labels/colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    # Linestyles
    if linestyles is None:
        linestyles = itertools.cycle(['-', ':', '-.', (0, (3, 1, 1, 1)), (0, (1, 1))])

    # ---------- Figure 1: D(u) ensembles ----------
    fig, ax = plt.subplots(figsize=figsize)

    results = []
    u_sf_all = []
    # collect histogram results to plot later:
    # (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group)
    hist_results = []
    sizes = []

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_ref_np = None
        D_ensemble = []
        u_sfs = []

        # histogram accumulation (per group)
        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        for i, wrapper in enumerate(wrappers):
            print(f"Processing wrapper {i+1}/{len(wrappers)} for group '{group_key}'")
            # --- per-wrapper model + grids (inside inner loop) ---
            sample_model = wrapper.model
            u_vals_np    = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                diff_pred = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()

            # group reference grid for D(u)
            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                D_pred_np_sorted = diff_pred.detach().cpu().numpy()[sort_idx_ref]
                D_ensemble.append(D_pred_np_sorted[None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                D_sorted = diff_pred.detach().cpu().numpy()[sort_idx]
                D_on_ref = np.interp(u_ref_np, u_sorted, D_sorted)
                D_ensemble.append(D_on_ref[None, :])

         
            # --- histogram via hist_properties_wrapper (per wrapper) ---
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # Normalize this wrapper's histogram to probability MASS (sum=1)
            total = hist_counts.sum()
            mass = hist_counts  # (hist_counts / total) if total > 0 else hist_counts

            # interpolate MASS to the group's reference centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                mass[sort_idx_bins],
                left=0.0, right=0.0
            )
            mass_on_ref_list.append(mass_on_ref)

            # -------- percentiles per WRAPPER --------
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])

            print(f"Wrapper {i+1} percentiles: 5%={low_u}, 95%={high_u}")

            if i == 0:
                label_low = "5% percentile"
                label_high = "95% percentile"
            else:
                label_low = None
                label_high = None

            ax.axvline(
                low_u * K * u_sf,
                color=color,
                ls="-.",
                lw=1,
                alpha=0.7,
                label=label_low,
            )
            ax.axvline(
                high_u * K * u_sf,
                color=color,
                ls="--",
                lw=1,
                alpha=0.7,
                label=label_high,
            )

        if not D_ensemble:
            continue

        # store per-group scale
        u_sf_all.append(u_sfs)
        u_sf_group = float(np.mean(u_sfs))

        # aggregate D(u)
        D_ensemble = np.concatenate(D_ensemble, axis=0)  # [runs, N_ref]
        D_mean = D_ensemble.mean(axis=0)
        D_min  = D_ensemble.min(axis=0)
        D_max  = D_ensemble.max(axis=0)
        results.append((label, color, u_ref_np, D_mean, D_min, D_max))

        # aggregate histogram MASS over wrappers (mean mass at reference centers)
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)   # [runs, num_bins]
            mass_mean_ref     = mass_on_ref_stack.mean(axis=0)
            hist_results.append((label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group))

        size = wrapper.y_train.size
        sizes.append(size)

    # plot D(u) ensembles
    for i, (label, color, u_ref_np, D_mean, D_min, D_max) in enumerate(results):
        u_scale = float(u_sf_all[i][0]) if u_sf_all[i] else 1.0
        ax.plot(u_ref_np * K * u_scale, D_mean, lw=2, color=color, linestyle='-', label=label)
        if fill:
            ax.fill_between(u_ref_np * K * u_scale, D_min, D_max, alpha=0.4, color=color)

    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
    ax.set_facecolor("white")

    if legend_pos is not None:
        # Deduplicate legend entries so percentiles appear only once
        handles, lbls = ax.get_legend_handles_labels()
        by_lab = dict(zip(lbls, handles))
        ax.legend(
            by_lab.values(),
            by_lab.keys(),
            loc="lower right",
            bbox_to_anchor=legend_pos,
            ncols=legend_ncols,
            fontsize=legend_fontsize,
        )

    if x_lim: ax.set_xlim(x_lim)
    if y_lim: ax.set_ylim(y_lim)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
        if save_dir2:  
            save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=overwrite, dpi=100, mkdir_dir=True)

    plt.show()
    plt.close(fig)

    sizes = np.array(sizes)
    sizes = sizes/np.sum(sizes)

    # ---------- Figure 2: averaged data histogram per group (overlaid bars) ----------
    if hist_results:
        fig_h, ax_h = plt.subplots(figsize=figsize)

        for j, (label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group) in enumerate(hist_results):
            # Convert averaged MASS to DENSITY using bin widths (so integral ≈ 1)
            widths = np.diff(edges_ref)                                  # in "u" units
            # len(mass_mean_ref) == len(widths) for torch.histogram outputs

            density = mass_mean_ref * sizes[j]  # / np.maximum(widths, 1e-12)

            # Scale x by K and group scale factor; scale widths likewise to preserve area
            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            # ---- BAR PLOT (overlaid) ----
            ax_h.bar(
                edges_scaled[:-1],
                density,
                width=widths_scaled,
                align="edge",
                alpha=0.5,
                color=color,
                edgecolor="none",
                label=label
            )

        ax_h.set_facecolor("white")
        if axis_labels:
            ax_h.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("Frequency", fontsize=11)

        # keep a single legend entry per label (in case of duplicate labels/colors)
        if legend_pos is not None:
            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            print(by_lab)
            ax_h.legend(
                by_lab.values(),
                by_lab.keys(),
                loc="lower right",
                bbox_to_anchor=legend_pos,
                ncols=legend_ncols,
                fontsize=legend_fontsize,
            )

        if x_lim: ax_h.set_xlim(x_lim)

        plt.tight_layout()
        if target:
            base, ext = os.path.splitext(target)
            target_hist = f"{base}-hist{ext or '.png'}"
            save_figure(fig_h, target_hist, overwrite=overwrite, dpi=100)
        plt.show()
        plt.close(fig_h)

import os

def plot_eval_hist_multi(
    modelWrapper_dics_nested,
    speciesLabel,
    colors,
    labels=None,
    num_bins=50,
    K=1,
    figsize=(7, 5),
    axis_labels=True,
    legend_pos="best",
    legend_ncols=1,
    legend_fontsize=10,
    base_dir=".",
    save_name="histogram_comparison.png",
):
    """
    Updated behaviour:
    - If modelWrapper_dics_nested has MORE THAN ONE group,
      bar heights are NOT rescaled (no group weighting).
    - For a single group, the old size-weighting is kept.
    - Prints the sum of histogram frequencies per group.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    outer_keys = list(modelWrapper_dics_nested.keys())

    # labels + colors
    if labels is None:
        labels = [str(k) for k in outer_keys]
    colors = colors[:len(outer_keys)]

    hist_results = []    # (label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group)
    group_low_high = []  # per-group (low_u_group, high_u_group)
    sizes = []           # for weighting (only used if n_groups == 1)

    for group_key, color, label in zip(outer_keys, colors, labels):
        group_dic = modelWrapper_dics_nested[group_key]
        wrappers = list(group_dic.values())
        if not wrappers:
            continue

        u_sfs = []
        mass_on_ref_list = []
        bin_centers_ref = None
        bin_edges_ref = None
        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            sample_model = wrapper.model

            # u scale
            if speciesLabel == "red":
                u_sf = sample_model.u_red_max * 1e6
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max * 1e6
            else:
                u_sf = 1.0
            u_sfs.append(float(u_sf))

            # wrapper-specific histogram
            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)

            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref   = np.asarray(h_props["bin_edges"],   dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            # interpolate to reference bin centers
            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                hist_counts[sort_idx_bins],
                left=0.0,
                right=0.0,
            )
            mass_on_ref_list.append(mass_on_ref)

            # low/high percentiles for reference lines
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            group_low_us.append(low_u)
            group_high_us.append(high_u)

        # combine wrappers:
        mass_on_ref_stack = np.vstack(mass_on_ref_list)
        mass_mean_ref = mass_on_ref_stack.mean(axis=0)

        # summarize percentiles
        low_u_group  = float(np.mean(group_low_us))
        high_u_group = float(np.mean(group_high_us))

        # store group info
        u_sf_group = float(np.mean(u_sfs))
        hist_results.append(
            (label, color, bin_edges_ref, bin_centers_ref, mass_mean_ref, u_sf_group)
        )
        group_low_high.append((low_u_group, high_u_group))

        # group sizes for weighting if needed
        size = wrapper.y_train.size
        sizes.append(size)

    # number of groups actually used
    n_groups = len(hist_results)

    # normalize sizes only for single-group case
    sizes = np.array(sizes, dtype=float)
    if n_groups == 1 and sizes.sum() > 0:
        sizes = sizes / sizes.sum()

    # -------------------------------------
    # PLOTTING
    # -------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    for j, ((label, color, edges_ref, centers_ref, mass_mean_ref, u_sf_group),
            (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):

        # --- HEIGHTS ---
        if n_groups > 1:
            density = mass_mean_ref
        else:
            density = mass_mean_ref * sizes[j]

        # ---- PRINT SUMMARY ----
        total_mass = float(np.sum(density))
        print(f"Group '{label}': total histogram mass = {total_mass:.4f}")

        # ---- SCALE X ----
        edges_scaled = edges_ref * K * u_sf_group
        widths_scaled = np.diff(edges_scaled)

        # ---- BARS ----
        ax.bar(
            edges_scaled[:-1],
            density,
            width=widths_scaled,
            align="edge",
            alpha=0.5,
            color=color,
            edgecolor="none",
            label=label,
        )

        # ---- ENVELOPE ----
        if density.size > 0 and np.any(density > 0):
            verts = []
            verts.append((edges_scaled[0], 0.0))
            verts.append((edges_scaled[0], float(density[0])))

            for i in range(len(density)):
                verts.append((edges_scaled[i+1], float(density[i])))
                if i < len(density)-1 and density[i+1] != density[i]:
                    verts.append((edges_scaled[i+1], float(density[i+1])))

            verts.append((edges_scaled[-1], 0.0))

            poly = Polygon(
                verts,
                closed=True,
                fill=False,
                edgecolor="black",
                linewidth=1.2,
                joinstyle="miter",
                zorder=5,
            )
            ax.add_patch(poly)

        # ---- PERCENTILE LINES ----
        ax.axvline(
            low_u_group * K * u_sf_group,
            color=color, ls="-.", lw=2, alpha=1,
            label="5% percentile" if j == 0 else None,
        )
        ax.axvline(
            high_u_group * K * u_sf_group,
            color=color, ls="--", lw=2, alpha=1,
            label="95% percentile" if j == 0 else None,
        )

    # ---- AXIS LABELS ----
    if axis_labels:
        ax.set_xlabel("Cell density [cells mm$^{-2}$]",fontsize=12)
        ax.set_ylabel("Frequency",fontsize=11)
    ax.grid(False, which='both')
    # ---- LEGEND ----
    handles, lbls = ax.get_legend_handles_labels()
    by_lab = dict(zip(lbls, handles))
    ax.legend(
        by_lab.values(),
        by_lab.keys(),
        loc=legend_pos,
        ncols=legend_ncols,
        fontsize=legend_fontsize,
    )

    ax.tick_params(axis='both', which='major', labelsize=11)

    # ---- SAVE ----
    plt.tight_layout()
    os.makedirs(base_dir, exist_ok=True)
    plt.savefig(os.path.join(base_dir, save_name), dpi=100, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    
def plot_pred_G_multi(
    modelWrapper_dics_nested_or_list,
    speciesLabel,
    labels=None,                # group labels (outer_keys) within each nested dict
    device="cpu",
    num_bins=50,
    K=1700,
    name=None,
    figsize=(14, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    nested_labels=None,         # labels for each element when a LIST is passed; used in legend prefix
    linestyles=None,            # per-nested-dict linestyle cycle
):
    """
    Per-wrapper G(u) predictions in two side-by-side axes (full + central 90%).
    - If input is a SINGLE dict: behaves as before (default linestyles = solid).
    - If input is a LIST of dicts: overlays all of them; distinguishes which dict by linestyle.

    Colors remain default Matplotlib cycle (per line). Lines are labeled as:
      - single dict:      "{group}: repeat{i}" (or "repeat{i}" if only one group)
      - list of dicts:    "{nested}: {group}: repeat{i}" (or "{nested}: repeat{i}")
    """
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # normalize input to list
    if isinstance(modelWrapper_dics_nested_or_list, (list, tuple)):
        nested_list = list(modelWrapper_dics_nested_or_list)
    else:
        nested_list = [modelWrapper_dics_nested_or_list]

    n_nested = len(nested_list)

    if nested_labels is None:
        nested_labels = [f"set{j}" for j in range(n_nested)]
    else:
        if len(nested_labels) != n_nested:
            raise ValueError("nested_labels must have same length as list of modelWrapper_dics_nested.")

    if linestyles is None:
        linestyles = itertools.cycle(["-", "--", ":", "-.", (0, (3, 1, 1, 1)), (0, (1, 1))])
    else:
        linestyles = itertools.cycle(linestyles)

    # Prepare figure
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=figsize, sharey=True)

    # For consistent zoom x-lims across *all* wrappers in *all* nested dicts
    x_lows_all, x_highs_all = [], []

    for j, (modelWrapper_dics_nested, nested_lab) in enumerate(zip(nested_list, nested_labels)):
        ls = next(linestyles)

        outer_keys = list(modelWrapper_dics_nested.keys())
        if labels is None:
            group_labels = [str(k) for k in outer_keys]
        else:
            group_labels = labels
            if len(group_labels) != len(outer_keys):
                raise ValueError("labels must have same length as outer_keys in modelWrapper_dics_nested.")

        repeat_idx = 0  # repeats restart per nested dict (usually what you want)

        for group_key, group_label in zip(outer_keys, group_labels):
            group_dic = modelWrapper_dics_nested[group_key]
            wrappers = list(group_dic.values())
            if not wrappers:
                continue

            for wrapper in wrappers:
                m = wrapper.model
                u_vals_np = np.asarray(m.u_vals).flatten()
                u_vals_torch = m.u_vals_torch

                if speciesLabel == "red":
                    u_sf = float(m.u_red_max) * 1e6
                elif speciesLabel == "green":
                    u_sf = float(m.u_green_max) * 1e6
                else:
                    u_sf = 1.0

                # histogram-based central 90% range
                h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
                low_u = float(h_props["low_count"])
                high_u = float(h_props["high_count"])
                x_low = low_u * K * u_sf
                x_high = high_u * K * u_sf
                x_lows_all.append(x_low)
                x_highs_all.append(x_high)

                m.eval()
                with torch.no_grad():
                    G_pred = (m.G_scale * m.growth(u_vals_torch).flatten()).detach().cpu().numpy()

                sidx = np.argsort(u_vals_np)
                x = u_vals_np[sidx] * K * u_sf
                y = G_pred[sidx]

                # label
                if len(outer_keys) > 1:
                    line_label = f"{nested_lab}: {group_label}: repeat{repeat_idx}" if n_nested > 1 else f"{group_label}: repeat{repeat_idx}"
                else:
                    line_label = f"{nested_lab}: repeat{repeat_idx}" if n_nested > 1 else f"repeat{repeat_idx}"

                ax_full.plot(x, y, linestyle=ls, label=line_label)

                mask = (x >= x_low) & (x <= x_high)
                if np.any(mask):
                    ax_zoom.plot(x[mask], y[mask], linestyle=ls, label=line_label)
                else:
                    ax_zoom.plot(x, y, linestyle=ls, label=line_label)

                repeat_idx += 1

    # cosmetics
    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("white")
        if y_lim:
            ax.set_ylim(y_lim)

    if axis_labels:
        ax_full.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax_zoom.set_xlabel("Cell density [cells mm$^{-2}$] (central 90%)", fontsize=11)
        ax_full.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)

    ax_full.set_title("Full range")
    ax_zoom.set_title("Central 90% (5–95% by histogram)")

    if x_lim:
        ax_full.set_xlim(x_lim)

    if x_lows_all and x_highs_all:
        ax_zoom.set_xlim(min(x_lows_all), max(x_highs_all))

    ax_zoom.legend(loc="best", fontsize=9)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
    plt.show()
    plt.close(fig)


def plot_pred_D_multi(
    modelWrapper_dics_nested_or_list,
    speciesLabel,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    name=None,
    figsize=(14, 5),
    x_lim=None,
    y_lim=None,
    axis_labels=True,
    save_dic=None,
    save_name=None,
    base_dir="plots",
    overwrite=False,
    nested_labels=None,
    linestyles=None,
):
    """
    Per-wrapper D(u) predictions in two side-by-side axes (full + central 90%).
    Accepts either a single dict or a list of dicts; list elements are distinguished by linestyle.
    """
    target = build_save_path(save_dic, save_name, base_dir) if save_name is not None else name
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    import itertools
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    if isinstance(modelWrapper_dics_nested_or_list, (list, tuple)):
        nested_list = list(modelWrapper_dics_nested_or_list)
    else:
        nested_list = [modelWrapper_dics_nested_or_list]

    n_nested = len(nested_list)

    if nested_labels is None:
        nested_labels = [f"set{j}" for j in range(n_nested)]
    else:
        if len(nested_labels) != n_nested:
            raise ValueError("nested_labels must have same length as list of modelWrapper_dics_nested.")

    if linestyles is None:
        linestyles = itertools.cycle(["-", "--", ":", "-.", (0, (3, 1, 1, 1)), (0, (1, 1))])
    else:
        linestyles = itertools.cycle(linestyles)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=figsize, sharey=True)

    x_lows_all, x_highs_all = [], []

    for modelWrapper_dics_nested, nested_lab in zip(nested_list, nested_labels):
        ls = next(linestyles)

        outer_keys = list(modelWrapper_dics_nested.keys())
        if labels is None:
            group_labels = [str(k) for k in outer_keys]
        else:
            group_labels = labels
            if len(group_labels) != len(outer_keys):
                raise ValueError("labels must have same length as outer_keys in modelWrapper_dics_nested.")

        repeat_idx = 0

        for group_key, group_label in zip(outer_keys, group_labels):
            group_dic = modelWrapper_dics_nested[group_key]
            wrappers = list(group_dic.values())
            if not wrappers:
                continue

            for wrapper in wrappers:
                m = wrapper.model
                u_vals_np = np.asarray(m.u_vals).flatten()
                u_vals_torch = m.u_vals_torch

                if speciesLabel == "red":
                    u_sf = float(m.u_red_max) * 1e6
                elif speciesLabel == "green":
                    u_sf = float(m.u_green_max) * 1e6
                else:
                    u_sf = 1.0

                h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)
                low_u = float(h_props["low_count"])
                high_u = float(h_props["high_count"])
                x_low = low_u * K * u_sf
                x_high = high_u * K * u_sf
                x_lows_all.append(x_low)
                x_highs_all.append(x_high)

                m.eval()
                with torch.no_grad():
                    D_pred = (m.D_scale * m.diffusion(u_vals_torch).flatten()).detach().cpu().numpy()

                sidx = np.argsort(u_vals_np)
                x = u_vals_np[sidx] * K * u_sf
                y = D_pred[sidx]

                if len(outer_keys) > 1:
                    line_label = f"{nested_lab}: {group_label}: repeat{repeat_idx}" if n_nested > 1 else f"{group_label}: repeat{repeat_idx}"
                else:
                    line_label = f"{nested_lab}: repeat{repeat_idx}" if n_nested > 1 else f"repeat{repeat_idx}"

                ax_full.plot(x, y, linestyle=ls, label=line_label)

                mask = (x >= x_low) & (x <= x_high)
                if np.any(mask):
                    ax_zoom.plot(x[mask], y[mask], linestyle=ls, label=line_label)
                else:
                    ax_zoom.plot(x, y, linestyle=ls, label=line_label)

                repeat_idx += 1

    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("white")
        if y_lim:
            ax.set_ylim(y_lim)

    if axis_labels:
        ax_full.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax_zoom.set_xlabel("Cell density [cells mm$^{-2}$] (central 90%)", fontsize=11)
        ax_full.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)

    ax_full.set_title("Full range")
    ax_zoom.set_title("Central 90% (5–95% by histogram)")

    if x_lim:
        ax_full.set_xlim(x_lim)

    if x_lows_all and x_highs_all:
        ax_zoom.set_xlim(min(x_lows_all), max(x_highs_all))

    ax_zoom.legend(loc="best", fontsize=9)

    plt.tight_layout()
    if target:
        save_figure(fig, target, overwrite=overwrite, dpi=100)
    plt.show()
    plt.close(fig)