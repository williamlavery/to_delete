#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D_G_final.py

Utilities for plotting ensemble diffusion/growth curves from nested
model-wrapper dictionaries.

This module provides a single `SRPlotter` class focused on the plotting
functionality you use:

    - plot_eval_D_multi_std
    - plot_eval_G_multi_std

The histogram functionality is integrated into those methods and is optional:
    - histograms can be shown or not
    - histograms can be saved or not
    - histogram colours default to `uMLP_colours`
    - histogram colours can be overridden via `hist_colors=...`

Notes
-----
- The shaded band is mean ± std.
- When `range5_95=True`, the main curve plots are clipped to each group's
  average [5%, 95%] interval.
- Histograms can also optionally be clipped to the same interval.
- Saving uses your existing helper utilities when possible.
"""

from __future__ import division, print_function

import os
import itertools
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from helpers.utils import (
    build_save_path,
    should_skip_all,
    save_figure,
    hist_properties_wrapper,
)

# ---------------------------------------------------------------------
# Default histogram colours
# ---------------------------------------------------------------------
uMLP_colours = [
    "#0033A0",
    "#1E90FF",
    "#6699CC",
    "#A4C8E1",
    "#D6EAF8",
]

ArrayLike = Union[np.ndarray, Sequence[float]]
CallableOrList = Optional[
    Union[Callable[[ArrayLike], ArrayLike], Sequence[Callable[[ArrayLike], ArrayLike]]]
]
StringOrList = Optional[Union[str, Sequence[Optional[str]]]]


class SRPlotter:
    """
    Plotter for ensemble diffusion/growth curves and optional histograms.

    Parameters
    ----------
    base_dir : str, default="plots"
        Default base directory used when saving figures.
    overwrite : bool, default=False
        Whether to overwrite existing saved files.
    dpi : int, default=100
        Default figure save DPI.
    """

    def __init__(
        self,
        base_dir: str = "plots",
        overwrite: bool = False,
        dpi: int = 100,
    ) -> None:
        self.base_dir = base_dir
        self.overwrite = overwrite
        self.dpi = dpi

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot_eval_D_multi_std(
        self,
        modelWrapper_dics_nested: Dict[Any, Dict[Any, Any]],
        speciesLabel: str,
        colors: Sequence[str],
        labels: Optional[Sequence[str]] = None,
        device: str = "cpu",
        num_bins: int = 50,
        K: float = 1.0,
        name: Optional[str] = None,
        fill: bool = True,
        legend_pos: Optional[Tuple[float, float]] = (0.5, 0.5),
        legend_ncols: int = 1,
        legend_fontsize: int = 10,
        linestyles: Optional[Sequence[Any]] = None,
        figsize: Tuple[float, float] = (7, 5),
        x_lim: Optional[Tuple[float, float]] = None,
        y_lim: Optional[Tuple[float, float]] = None,
        axis_labels: bool = True,
        save_dic: Optional[dict] = None,
        save_name: Optional[str] = None,
        base_dir: Optional[str] = None,
        overwrite: Optional[bool] = None,
        save_dir2: Optional[str] = None,
        f_lambdas: CallableOrList = None,
        D_sym_simp_list: StringOrList = None,
        u_scale_SRs: Optional[Union[float, Sequence[float]]] = None,
        range5_95: bool = True,
        show_hist: bool = True,
        save_hist: bool = True,
        hist_clip_5_95: bool = True,
        hist_figsize: Optional[Tuple[float, float]] = None,
        hist_colors: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Plot diffusion ensembles with mean ± std shading and optional histograms.
        """
        self._plot_eval_multi_std(
            modelWrapper_dics_nested=modelWrapper_dics_nested,
            speciesLabel=speciesLabel,
            colors=colors,
            labels=labels,
            device=device,
            num_bins=num_bins,
            K=K,
            name=name,
            fill=fill,
            legend_pos=legend_pos,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
            linestyles=linestyles,
            figsize=figsize,
            x_lim=x_lim,
            y_lim=y_lim,
            axis_labels=axis_labels,
            save_dic=save_dic,
            save_name=save_name,
            base_dir=base_dir,
            overwrite=overwrite,
            save_dir2=save_dir2,
            f_lambdas=f_lambdas,
            sym_simp_list=D_sym_simp_list,
            u_scale_SRs=u_scale_SRs,
            range5_95=range5_95,
            show_hist=show_hist,
            save_hist=save_hist,
            hist_clip_5_95=hist_clip_5_95,
            hist_figsize=hist_figsize,
            hist_colors=hist_colors,
            mode="diff",
        )

    def plot_eval_G_multi_std(
        self,
        modelWrapper_dics_nested: Dict[Any, Dict[Any, Any]],
        speciesLabel: str,
        colors: Sequence[str],
        labels: Optional[Sequence[str]] = None,
        device: str = "cpu",
        num_bins: int = 50,
        K: float = 1700.0,
        name: Optional[str] = None,
        fill: bool = True,
        legend_pos: Optional[Tuple[float, float]] = (0.5, 0.5),
        legend_ncols: int = 1,
        legend_fontsize: int = 10,
        linestyles: Optional[Sequence[Any]] = None,
        figsize: Tuple[float, float] = (7, 5),
        x_lim: Optional[Tuple[float, float]] = None,
        y_lim: Optional[Tuple[float, float]] = None,
        axis_labels: bool = True,
        save_dic: Optional[dict] = None,
        save_name: Optional[str] = None,
        base_dir: Optional[str] = None,
        overwrite: Optional[bool] = None,
        save_dir2: Optional[str] = None,
        f_lambdas: CallableOrList = None,
        G_sym_simp_list: StringOrList = None,
        u_scale_SRs: Optional[Union[float, Sequence[float]]] = None,
        range5_95: bool = True,
        show_hist: bool = True,
        save_hist: bool = True,
        hist_clip_5_95: bool = True,
        hist_figsize: Optional[Tuple[float, float]] = None,
        hist_colors: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Plot growth ensembles with mean ± std shading and optional histograms.
        """
        self._plot_eval_multi_std(
            modelWrapper_dics_nested=modelWrapper_dics_nested,
            speciesLabel=speciesLabel,
            colors=colors,
            labels=labels,
            device=device,
            num_bins=num_bins,
            K=K,
            name=name,
            fill=fill,
            legend_pos=legend_pos,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
            linestyles=linestyles,
            figsize=figsize,
            x_lim=x_lim,
            y_lim=y_lim,
            axis_labels=axis_labels,
            save_dic=save_dic,
            save_name=save_name,
            base_dir=base_dir,
            overwrite=overwrite,
            save_dir2=save_dir2,
            f_lambdas=f_lambdas,
            sym_simp_list=G_sym_simp_list,
            u_scale_SRs=u_scale_SRs,
            range5_95=range5_95,
            show_hist=show_hist,
            save_hist=save_hist,
            hist_clip_5_95=hist_clip_5_95,
            hist_figsize=hist_figsize,
            hist_colors=hist_colors,
            mode="grow",
        )

    # ------------------------------------------------------------------
    # Core implementation
    # ------------------------------------------------------------------

    def _plot_eval_multi_std(
        self,
        modelWrapper_dics_nested: Dict[Any, Dict[Any, Any]],
        speciesLabel: str,
        colors: Sequence[str],
        labels: Optional[Sequence[str]],
        device: str,
        num_bins: int,
        K: float,
        name: Optional[str],
        fill: bool,
        legend_pos: Optional[Tuple[float, float]],
        legend_ncols: int,
        legend_fontsize: int,
        linestyles: Optional[Sequence[Any]],
        figsize: Tuple[float, float],
        x_lim: Optional[Tuple[float, float]],
        y_lim: Optional[Tuple[float, float]],
        axis_labels: bool,
        save_dic: Optional[dict],
        save_name: Optional[str],
        base_dir: Optional[str],
        overwrite: Optional[bool],
        save_dir2: Optional[str],
        f_lambdas: CallableOrList,
        sym_simp_list: StringOrList,
        u_scale_SRs: Optional[Union[float, Sequence[float]]],
        range5_95: bool,
        show_hist: bool,
        save_hist: bool,
        hist_clip_5_95: bool,
        hist_figsize: Optional[Tuple[float, float]],
        hist_colors: Optional[Sequence[str]],
        mode: str,
    ) -> None:
        """
        Shared implementation for diffusion/growth std plots.
        """
        plot_base_dir = base_dir if base_dir is not None else self.base_dir
        plot_overwrite = overwrite if overwrite is not None else self.overwrite

        target = self._build_target_path_std(
            save_dic=save_dic,
            save_name=save_name,
            base_dir=plot_base_dir,
            fallback_name=name,
        )

        out_paths = [target] if target else []
        if should_skip_all(out_paths, plot_overwrite):
            return

        f_list, sym_texts, u_scale_SRs = self._normalize_symbolic_inputs(
            f_lambdas=f_lambdas,
            sym_simp_list=sym_simp_list,
            u_scale_SRs=u_scale_SRs,
        )

        sr_linestyles = ["-", "--", "-.", ":", (0, (1, 1))]

        outer_keys = list(modelWrapper_dics_nested.keys())
        if labels is None:
            labels = [str(k) for k in outer_keys]

        colors = list(colors[: len(outer_keys)])

        if hist_colors is None:
            hist_colors = uMLP_colours

        if len(hist_colors) < len(outer_keys):
            hist_colors = list(itertools.islice(itertools.cycle(hist_colors), len(outer_keys)))
        else:
            hist_colors = list(hist_colors[: len(outer_keys)])

        if linestyles is None:
            linestyles = itertools.cycle(
                ["-", ":", "-.", (0, (3, 1, 1, 1)), (0, (1, 1))]
            )

        # --------------------------------------------------------------
        # Gather all per-group results
        # --------------------------------------------------------------
        results = []
        hist_results = []
        sizes = []
        group_low_high = []
        u_sf_groups = []

        for group_key, color, hist_color, label in zip(
            outer_keys, colors, hist_colors, labels
        ):
            group_dic = modelWrapper_dics_nested[group_key]
            wrappers = list(group_dic.values())
            if not wrappers:
                continue

            group_result = self._collect_group_data(
                wrappers=wrappers,
                speciesLabel=speciesLabel,
                num_bins=num_bins,
                mode=mode,
                device=device,
            )

            if group_result is None:
                continue

            u_ref_np = group_result["u_ref_np"]
            ensemble = group_result["ensemble"]
            u_sf_group = group_result["u_sf_group"]
            low_u_group = group_result["low_u_group"]
            high_u_group = group_result["high_u_group"]

            mean_curve = ensemble.mean(axis=0)
            std_curve = ensemble.std(axis=0)

            results.append(
                {
                    "label": label,
                    "color": color,
                    "u_ref_np": u_ref_np,
                    "mean": mean_curve,
                    "std": std_curve,
                }
            )
            group_low_high.append((low_u_group, high_u_group))
            u_sf_groups.append(u_sf_group)

            if group_result["hist_mass_mean_ref"] is not None:
                hist_results.append(
                    {
                        "label": label,
                        "color": hist_color,
                        "edges_ref": group_result["bin_edges_ref"],
                        "centers_ref": group_result["bin_centers_ref"],
                        "mass_mean_ref": group_result["hist_mass_mean_ref"],
                        "u_sf_group": u_sf_group,
                    }
                )

            sizes.append(wrappers[-1].y_train.size)

        n_groups = len(hist_results)

        if len(sizes) > 0:
            sizes = np.asarray(sizes, dtype=float)
            if n_groups == 1 and np.sum(sizes) > 0:
                sizes = sizes / np.sum(sizes)
        else:
            sizes = np.array([])

        # --------------------------------------------------------------
        # Main figure
        # --------------------------------------------------------------
        fig, ax = plt.subplots(figsize=figsize)
        x_max_dom = -np.inf

        for i, (res, (low_u_group, high_u_group)) in enumerate(zip(results, group_low_high)):
            label = res["label"]
            color = res["color"]
            u_ref_np = res["u_ref_np"]
            curve_mean = res["mean"]
            curve_std = res["std"]

            u_sf_group = u_sf_groups[i]
            u_scale = float(u_sf_group)

            if range5_95 and (low_u_group is not None) and (high_u_group is not None):
                lo = min(low_u_group, high_u_group)
                hi = max(low_u_group, high_u_group)
                mask = (u_ref_np >= lo) & (u_ref_np <= hi)
            else:
                mask = slice(None)

            u_ref_clip = u_ref_np[mask]
            mean_clip = curve_mean[mask]
            std_clip = curve_std[mask]

            x_phys = u_ref_clip * K * u_scale
            if len(x_phys) > 0:
                x_max_dom = max(x_max_dom, float(x_phys[-1]))

            ax.plot(x_phys, mean_clip, lw=2, color=color, linestyle="-", label=label)

            if fill and len(x_phys) > 0:
                ax.fill_between(
                    x_phys,
                    mean_clip - std_clip,
                    mean_clip + std_clip,
                    alpha=0.4,
                    color=color,
                )

            if (low_u_group is not None) and (high_u_group is not None) and (not range5_95):
                if i == 0:
                    labels_v = ["5% percentile", "95% percentile"]
                else:
                    labels_v = [None, None]

                ax.axvline(
                    low_u_group * K * u_scale,
                    color=color,
                    ls="-.",
                    lw=1,
                    alpha=0.7,
                    label=labels_v[0],
                )
                ax.axvline(
                    high_u_group * K * u_scale,
                    color=color,
                    ls="--",
                    lw=1,
                    alpha=0.7,
                    label=labels_v[1],
                )

            if i < len(f_list) and len(u_ref_clip) > 0:
                rep = i + 1
                sym_text = sym_texts[i] if i < len(sym_texts) else None

                quantity_symbol = "D" if mode == "diff" else "G"
                if sym_text is not None:
                    if len(labels) == 1:
                        sym_label = rf"${quantity_symbol}_{{SR}}(u) = {sym_text}$"
                    else:
                        sym_label = rf"${quantity_symbol}_{{SR,{rep}}}(u) = {sym_text}$"
                else:
                    sym_label = rf"${quantity_symbol}_{{SR,{rep}}}(u)$"

                u_scale_SR = u_scale_SRs[i]
                sym_vals = f_list[i](u_ref_clip * u_scale_SR)

                ax.plot(
                    x_phys,
                    sym_vals,
                    color="red",
                    lw=1,
                    linestyle=sr_linestyles[i % len(sr_linestyles)],
                    label=sym_label,
                )

        if axis_labels:
            ax.set_xlabel("Cell density [cells mm$^{-2}$]", fontsize=11)
            if mode == "diff":
                ax.set_ylabel(r"Diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
            else:
                ax.set_ylabel(r"Growth [days$^{-1}$]", fontsize=11)

        ax.set_facecolor("white")

        if not range5_95:
            if x_lim:
                ax.set_xlim(x_lim)
            elif np.isfinite(x_max_dom):
                ax.set_xlim(left=None, right=x_max_dom)
        else:
            if x_lim is not None:
                ax.set_xlim(x_lim)

        if y_lim:
            ax.set_ylim(y_lim)

        if legend_pos is not None:
            ax.legend(
                loc="lower right",
                bbox_to_anchor=legend_pos,
                ncols=legend_ncols,
                fontsize=legend_fontsize,
            )

        ax.grid(False)
        plt.tight_layout()

        if target:
            save_figure(fig, target, overwrite=plot_overwrite, dpi=self.dpi)
            if save_dir2 and save_name is not None:
                base_sn, ext_sn = os.path.splitext(save_name)
                save_name_std = f"{base_sn}_std{ext_sn or '.png'}"
                save_figure(
                    fig,
                    f"present/{save_dir2}/{save_name_std}",
                    overwrite=plot_overwrite,
                    dpi=self.dpi,
                    mkdir_dir=True,
                )

        plt.show()
        plt.close(fig)

        # --------------------------------------------------------------
        # Optional histogram figure
        # --------------------------------------------------------------
        if show_hist and hist_results:
            hist_size = hist_figsize if hist_figsize is not None else figsize
            fig_h, ax_h = plt.subplots(figsize=hist_size)

            for j, (hist_res, (low_u_group, high_u_group)) in enumerate(zip(hist_results, group_low_high)):
                edges_ref = np.asarray(hist_res["edges_ref"], dtype=float).copy()
                centers_ref = np.asarray(hist_res["centers_ref"], dtype=float).copy()
                mass_mean_ref = np.asarray(hist_res["mass_mean_ref"], dtype=float).copy()

                label = hist_res["label"]
                color = hist_res["color"]
                u_sf_group = float(hist_res["u_sf_group"])

                if hist_clip_5_95 and (low_u_group is not None) and (high_u_group is not None):
                    lo = min(low_u_group, high_u_group)
                    hi = max(low_u_group, high_u_group)

                    mask = (centers_ref >= lo) & (centers_ref <= hi)
                    idx = np.where(mask)[0]

                    if len(idx) == 0:
                        continue

                    centers_ref = centers_ref[mask]
                    mass_mean_ref = mass_mean_ref[mask]

                    e0, e1 = idx[0], idx[-1] + 1
                    edges_ref = edges_ref[e0 : e1 + 1]

                if n_groups > 1:
                    density = mass_mean_ref
                else:
                    density = mass_mean_ref * (sizes[j] if len(sizes) > j else 1.0)

                edges_scaled = edges_ref * K * u_sf_group
                widths_scaled = np.diff(edges_scaled)

                ax_h.bar(
                    edges_scaled[:-1],
                    density,
                    width=widths_scaled,
                    align="edge",
                    alpha=0.5,
                    color=color,
                    edgecolor="none",
                    label=label,
                )

                if density.size > 0 and np.any(density > 0):
                    verts = []
                    verts.append((edges_scaled[0], 0.0))
                    verts.append((edges_scaled[0], float(density[0])))

                    for ii in range(len(density)):
                        verts.append((edges_scaled[ii + 1], float(density[ii])))
                        if ii < len(density) - 1 and density[ii + 1] != density[ii]:
                            verts.append((edges_scaled[ii + 1], float(density[ii + 1])))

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
                    ax_h.add_patch(poly)

                if (low_u_group is not None) and (high_u_group is not None):
                    ax_h.axvline(
                        low_u_group * K * u_sf_group,
                        color=color,
                        ls="-.",
                        lw=2,
                        alpha=1.0,
                        label="5% percentile" if j == 0 else None,
                    )
                    ax_h.axvline(
                        high_u_group * K * u_sf_group,
                        color=color,
                        ls="--",
                        lw=2,
                        alpha=1.0,
                        label="95% percentile" if j == 0 else None,
                    )

            if axis_labels:
                ax_h.set_xlabel("Cell density [cells mm$^{-2}$]")
                ax_h.set_ylabel("Frequency")

            handles, lbls = ax_h.get_legend_handles_labels()
            by_lab = dict(zip(lbls, handles))
            if by_lab:
                ax_h.legend(
                    by_lab.values(),
                    by_lab.keys(),
                    loc="best",
                    ncols=legend_ncols,
                    fontsize=legend_fontsize,
                )

            ax_h.grid(False)
            plt.tight_layout()

            if target and save_hist:
                base, ext = os.path.splitext(target)
                target_hist = f"{base}_hist{ext or '.png'}"
                target_hist = target_hist.replace("_hist", "_std-hist")
                save_figure(fig_h, target_hist, overwrite=plot_overwrite, dpi=self.dpi)

            plt.show()
            plt.close(fig_h)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_group_data(
        self,
        wrappers: List[Any],
        speciesLabel: str,
        num_bins: int,
        mode: str,
        device: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Collect ensemble curve data and histogram data for one group.
        """
        u_ref_np = None
        ensemble_list = []
        u_sfs = []

        bin_centers_ref = None
        bin_edges_ref = None
        mass_on_ref_list = []

        group_low_us = []
        group_high_us = []

        for i, wrapper in enumerate(wrappers):
            sample_model = wrapper.model
            u_vals_np = np.asarray(sample_model.u_vals).flatten()
            u_vals_torch = sample_model.u_vals_torch

            u_sf = self._get_u_scale(sample_model, speciesLabel)
            u_sfs.append(float(u_sf))

            sample_model.eval()
            with torch.no_grad():
                if mode == "diff":
                    pred = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()
                elif mode == "grow":
                    pred = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()
                else:
                    raise ValueError(f"Unknown mode '{mode}'. Expected 'diff' or 'grow'.")

            pred_np = pred.detach().cpu().numpy()

            if i == 0:
                sort_idx_ref = np.argsort(u_vals_np)
                u_ref_np = u_vals_np[sort_idx_ref]
                ensemble_list.append(pred_np[sort_idx_ref][None, :])
            else:
                sort_idx = np.argsort(u_vals_np)
                u_sorted = u_vals_np[sort_idx]
                pred_sorted = pred_np[sort_idx]
                pred_on_ref = np.interp(u_ref_np, u_sorted, pred_sorted)
                ensemble_list.append(pred_on_ref[None, :])

            h_props = hist_properties_wrapper(wrapper, num_bins=num_bins)

            if i == 0:
                bin_centers_ref = np.asarray(h_props["bin_centers"], dtype=float)
                bin_edges_ref = np.asarray(h_props["bin_edges"], dtype=float)

            hist_counts = np.asarray(h_props["hist"].detach().cpu().numpy(), dtype=float)
            bin_centers_w = np.asarray(h_props["bin_centers"], dtype=float)

            sort_idx_bins = np.argsort(bin_centers_w)
            mass_on_ref = np.interp(
                bin_centers_ref,
                bin_centers_w[sort_idx_bins],
                hist_counts[sort_idx_bins],
                left=0.0,
                right=0.0,
            )
            mass_on_ref_list.append(mass_on_ref)

            group_low_us.append(float(h_props["low_count"]))
            group_high_us.append(float(h_props["high_count"]))

        if not ensemble_list:
            return None

        ensemble = np.concatenate(ensemble_list, axis=0)
        u_sf_group = float(np.mean(u_sfs))

        low_u_group = float(np.mean(group_low_us)) if group_low_us else None
        high_u_group = float(np.mean(group_high_us)) if group_high_us else None

        hist_mass_mean_ref = None
        if mass_on_ref_list and (bin_centers_ref is not None) and (bin_edges_ref is not None):
            mass_on_ref_stack = np.vstack(mass_on_ref_list)
            hist_mass_mean_ref = mass_on_ref_stack.mean(axis=0)

        return {
            "u_ref_np": u_ref_np,
            "ensemble": ensemble,
            "u_sf_group": u_sf_group,
            "low_u_group": low_u_group,
            "high_u_group": high_u_group,
            "bin_centers_ref": bin_centers_ref,
            "bin_edges_ref": bin_edges_ref,
            "hist_mass_mean_ref": hist_mass_mean_ref,
        }

    @staticmethod
    def _get_u_scale(sample_model: Any, speciesLabel: str) -> float:
        """
        Get per-wrapper u scale from the model and species label.
        """
        if speciesLabel == "red":
            return float(sample_model.u_red_max) * 1e6
        if speciesLabel == "green":
            return float(sample_model.u_green_max) * 1e6
        return 1.0

    @staticmethod
    def _normalize_symbolic_inputs(
        f_lambdas: CallableOrList,
        sym_simp_list: StringOrList,
        u_scale_SRs: Optional[Union[float, Sequence[float]]],
    ) -> Tuple[List[Callable[[ArrayLike], ArrayLike]], List[Optional[str]], List[float]]:
        """
        Normalize symbolic-regression inputs to lists.
        """
        if f_lambdas is None:
            f_list = []
        elif callable(f_lambdas):
            f_list = [f_lambdas]
        else:
            f_list = list(f_lambdas)

        if sym_simp_list is None:
            sym_texts = [None] * len(f_list)
        elif isinstance(sym_simp_list, (list, tuple)):
            sym_texts = list(sym_simp_list)
        else:
            sym_texts = [sym_simp_list] + [None] * max(0, len(f_list) - 1)

        if u_scale_SRs is None:
            scales = [1.0] * len(f_list)
        elif not isinstance(u_scale_SRs, (list, tuple)):
            scales = [float(u_scale_SRs)]
        else:
            scales = [float(v) for v in u_scale_SRs]

        if len(scales) < len(f_list):
            scales = list(scales) + [1.0] * (len(f_list) - len(scales))

        return f_list, sym_texts, scales

    @staticmethod
    def _build_target_path_std(
        save_dic: Optional[dict],
        save_name: Optional[str],
        base_dir: str,
        fallback_name: Optional[str],
    ) -> Optional[str]:
        """
        Build output path and append `_std` before the extension.
        """
        if save_name is not None:
            target_base = build_save_path(save_dic, save_name, base_dir)
        else:
            target_base = fallback_name

        if target_base:
            base, ext = os.path.splitext(target_base)
            return f"{base}_std{ext or '.png'}"
        return None


__all__ = ["SRPlotter", "uMLP_colours"]