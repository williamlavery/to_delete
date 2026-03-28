"""
density_plots.py

Fixed x1 & x2 line-plot utilities for comparing 2D BINN outputs against observed data
and, optionally, against forward simulations.

This module provides a small plotting class for extracting and visualizing
slices through 2D spatiotemporal predictions. It is intended for cases
where you want a simple, interpretable comparison along the two principal
cross-sections of a field:

1. x2 varies while x1 is fixed at the spatial midpoint
2. x1 varies while x2 is fixed at the spatial midpoint

The class supports two common comparison modes:
- BINN prediction vs data
- BINN prediction vs forward simulation vs data

For each replicate the plotted curve is the mean (across training-validation (TV) splits)
and the shaded band shows the min-max range (across TV splits).
"""

from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from helpers.utils import (
    _get_species_u,
    build_save_base,
    build_save_path,
    should_skip_all,
    to_torch,
)


class MidlinePlotter:
    """Plot mid-slice line comparisons for average BINN predictions."""

    def __init__(
        self,
        device: str = "cpu",
        pred_colors: Optional[Sequence[str]] = None,
        data_colors: Optional[Sequence[str]] = None,
        fwd_colors: Optional[Sequence[str]] = None,
    ) -> None:
        self.device = device

        self.pred_colors = list(pred_colors) if pred_colors is not None else [
            "#1f77b4",  # t=0
            "#4f9fd8",  # t=T
        ]
        self.data_colors = list(data_colors) if data_colors is not None else [
            "#003300",
            "#006600",
            "#009933",
            "#66CC66",
            "#CCFFCC",
        ]
        self.fwd_colors = list(fwd_colors) if fwd_colors is not None else [
            "#8B4513",  # t=0
            "#C19A6B",  # t=T
        ]

        
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_save_target(
        save_dic: Optional[Dict[str, Any]],
        save_name: Optional[str],
        base_dir: str,
        overwrite: bool,
    ) -> Optional[str]:
        """Resolve save path and respect overwrite rules."""
        target = build_save_path(save_dic, save_name, base_dir) if save_dic is not None else None
        out_paths = [target] if target else []
        if should_skip_all(out_paths, overwrite):
            return None
        return target

    @staticmethod
    def _save_two_figures(
        fig1: plt.Figure,
        fig2: plt.Figure,
        save_name: Optional[str],
        target: Optional[str],
    ) -> None:
        """Save the x2-mid and x1-mid figures with consistent suffixes."""
        if not save_name:
            return

        base = target if target else save_name
        root, ext = os.path.splitext(base)
        if not ext:
            ext = ".png"

        fig1.savefig(
            root + "_x2mid" + ext,
            dpi=100,
            bbox_inches="tight",
            facecolor="None",
        )
        fig2.savefig(
            root + "_x1mid" + ext,
            dpi=100,
            bbox_inches="tight",
            facecolor="None",
        )

    def _get_scaled_data_field(
        self,
        dataobj: Any,
        species_label: str,
    ) -> np.ndarray:
        """Get the reference data field in physical units."""
        return _get_species_u(dataobj, species_label) * dataobj.u_green_max * 10**6

    def _collect_prediction_average(
        self,
        model_wrappers: Dict[Any, Any],
        dataobj: Any,
        K: float,
    ) -> np.ndarray:
        """Collect average BINN predictions as [M, Nx1, Nx2, Nt] in physical units."""
        t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
        Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

        preds = []
        for wrapper in model_wrappers.values():
            model = wrapper.model
            model.eval()
            with torch.no_grad():
                pred_flat = model(to_torch(dataobj.inputs, self.device)) * K
                pred = pred_flat.reshape(Nx1, Nx2, Nt).cpu().numpy()
            preds.append(pred)

        return np.stack(preds, axis=0) * dataobj.u_green_max * 10**6

    def _collect_forward_average(
        self,
        model_wrappers: Dict[Any, Any],
        binn_exts_key: Dict[Any, Dict[str, Any]],
        dataobj: Any,
        init_type: str,
    ) -> np.ndarray:
        """Load average forward simulations as [M, Nx1, Nx2, Nt] in physical units."""
        u_fwd_list = []

        for split_seed in sorted(model_wrappers.keys()):
            binn_ext = copy.deepcopy(binn_exts_key[split_seed])
            binn_ext["binnTVsplitSeed"] = split_seed

            filename = build_save_base(
                binn_ext,
                f"ufwd_init{init_type}.npy",
                base_dir="plots",
            )
            u_fwd_seed = np.load(filename) * dataobj.K * dataobj.u_green_max * 10**6
            u_fwd_list.append(u_fwd_seed)

        return np.stack(u_fwd_list, axis=0)

    @staticmethod
    def _average_stats(U: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return mean, min, max across average axis."""
        return U.mean(axis=0), U.min(axis=0), U.max(axis=0)

    def _plot_single_midline(
        self,
        ax: plt.Axes,
        axis_values: np.ndarray,
        pred_mean_t0: np.ndarray,
        pred_min_t0: np.ndarray,
        pred_max_t0: np.ndarray,
        pred_mean_tT: np.ndarray,
        pred_min_tT: np.ndarray,
        pred_max_tT: np.ndarray,
        data_t0: np.ndarray,
        data_tT: np.ndarray,
        xlabel: str,
        legend_loc: str,
        legend_ncols: int,
        legend_fontsize: int,
        fwd_mean_t0: Optional[np.ndarray] = None,
        fwd_min_t0: Optional[np.ndarray] = None,
        fwd_max_t0: Optional[np.ndarray] = None,
        fwd_mean_tT: Optional[np.ndarray] = None,
        fwd_min_tT: Optional[np.ndarray] = None,
        fwd_max_tT: Optional[np.ndarray] = None,
        figsize_label_prefix: str = "x",
    ) -> None:
        """Draw one midline plot with prediction, optional forward sim, and data."""
        line_pred_0, = ax.plot(
            axis_values,
            pred_mean_t0,
            "-",
            lw=2,
            alpha=0.9,
            color=self.pred_colors[0],
            marker=".",
            label=rf"$\hat{{u}}(t=0)$",
        )
        ax.fill_between(
            axis_values,
            pred_min_t0,
            pred_max_t0,
            alpha=0.25,
            color=self.pred_colors[0],
            label="_nolegend_",
        )

        line_pred_T, = ax.plot(
            axis_values,
            pred_mean_tT,
            "-",
            lw=2,
            alpha=0.9,
            color=self.pred_colors[1],
            marker=".",
            label=rf"$\hat{{u}}(t=T)$",
        )
        ax.fill_between(
            axis_values,
            pred_min_tT,
            pred_max_tT,
            alpha=0.25,
            color=self.pred_colors[1],
            label="_nolegend_",
        )

        handles = [line_pred_0, line_pred_T]

        if fwd_mean_t0 is not None and fwd_mean_tT is not None:
            line_fwd_0, = ax.plot(
                axis_values,
                fwd_mean_t0,
                marker="s",
                markersize=3,
                linestyle="--",
                lw=2,
                alpha=0.9,
                color=self.fwd_colors[0],
                label=rf"$u_{{fwd}}(t=0)$",
            )
            ax.fill_between(
                axis_values,
                fwd_min_t0,
                fwd_max_t0,
                alpha=0.25,
                color=self.fwd_colors[0],
                label="_nolegend_",
            )

            line_fwd_T, = ax.plot(
                axis_values,
                fwd_mean_tT,
                marker="s",
                markersize=3,
                linestyle="--",
                lw=2,
                alpha=0.9,
                color=self.fwd_colors[1],
                label=rf"$u_{{fwd}}(t=T)$",
            )
            ax.fill_between(
                axis_values,
                fwd_min_tT,
                fwd_max_tT,
                alpha=0.25,
                color=self.fwd_colors[1],
                label="_nolegend_",
            )

            handles.extend([line_fwd_0, line_fwd_T])

        line_data_0, = ax.plot(
            axis_values,
            data_t0,
            marker=".",
            color=self.data_colors[2],
            lw=2,
            label="data (t=0)",
        )
        line_data_T, = ax.plot(
            axis_values,
            data_tT,
            marker=".",
            color=self.data_colors[0],
            lw=2,
            label="data (t=T)",
        )
        handles.extend([line_data_0, line_data_T])

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_facecolor("white")
        ax.legend(
            handles=handles,
            loc=legend_loc,
            ncol=legend_ncols,
            fontsize=legend_fontsize,
            framealpha=1,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def plot_midline_prediction_vs_data(
        self,
        model_wrappers: Dict[Any, Any],
        dataobj: Any,
        save_dic: Optional[Dict[str, Any]] = None,
        save_name: Optional[str] = None,
        base_dir: str = "plots",
        species_label: str = "green",
        K: float = 1.0,
        overwrite: bool = False,
        legend_ncols: int = 2,
        legend_fontsize: int = 10,
        figsize: Tuple[float, float] = (6, 5),
        legend_loc_x2: str = "upper left",
        legend_loc_x1: str = "upper left",
        x1_idx: Optional[int] = None,
        x2_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Plot average BINN prediction vs data along the two spatial midlines.

        Produces:
        1. x2-varying midline at fixed x1 midpoint
        2. x1-varying midline at fixed x2 midpoint

        Returns
        -------
        np.ndarray
            average mean prediction field with shape [Nx1, Nx2, Nt].
        """
        target = self._resolve_save_target(save_dic, save_name, base_dir, overwrite)
        if save_dic is not None and save_name is not None and target is None:
            return None

        u_data = self._get_scaled_data_field(dataobj, species_label)
        U_pred = self._collect_prediction_average(model_wrappers, dataobj, K)
        u_pred_mean, u_pred_min, u_pred_max = self._average_stats(U_pred)

        t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
        Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

        t0_idx = 0
        tT_idx = -1
        
        x1_idx = x1_idx if x1_idx is not None else Nx1 // 2
        x2_idx = x2_idx if x2_idx is not None else Nx2 // 2

        fig1, ax1 = plt.subplots(figsize=figsize)
        self._plot_single_midline(
            ax=ax1,
            axis_values=x2,
            pred_mean_t0=u_pred_mean[x1_idx, :, t0_idx],
            pred_min_t0=u_pred_min[x1_idx, :, t0_idx],
            pred_max_t0=u_pred_max[x1_idx, :, t0_idx],
            pred_mean_tT=u_pred_mean[x1_idx, :, tT_idx],
            pred_min_tT=u_pred_min[x1_idx, :, tT_idx],
            pred_max_tT=u_pred_max[x1_idx, :, tT_idx],
            data_t0=u_data[x1_idx, :, t0_idx],
            data_tT=u_data[x1_idx, :, tT_idx],
            xlabel="x2 [mm]",
            legend_loc=legend_loc_x2,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
        )
        fig1.tight_layout()

        fig2, ax2 = plt.subplots(figsize=figsize)
        self._plot_single_midline(
            ax=ax2,
            axis_values=x1,
            pred_mean_t0=u_pred_mean[:, x2_idx, t0_idx],
            pred_min_t0=u_pred_min[:, x2_idx, t0_idx],
            pred_max_t0=u_pred_max[:, x2_idx, t0_idx],
            pred_mean_tT=u_pred_mean[:, x2_idx, tT_idx],
            pred_min_tT=u_pred_min[:, x2_idx, tT_idx],
            pred_max_tT=u_pred_max[:, x2_idx, tT_idx],
            data_t0=u_data[:, x2_idx, t0_idx],
            data_tT=u_data[:, x2_idx, tT_idx],
            xlabel="x1 [mm]",
            legend_loc=legend_loc_x1,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
        )
        fig2.tight_layout()

        self._save_two_figures(fig1, fig2, save_name, target)
        plt.show()

        return u_pred_mean

    def plot_midline_prediction_forward_data(
        self,
        model_wrappers: Dict[Any, Any],
        binn_exts_key: Dict[Any, Dict[str, Any]],
        dataobj: Any,
        save_dic: Optional[Dict[str, Any]] = None,
        save_name: Optional[str] = None,
        base_dir: str = "plots",
        species_label: str = "green",
        K: float = 1.0,
        overwrite: bool = False,
        init_type: str = "pred",
        legend_loc_x2: str = "upper left",
        legend_loc_x1: str = "upper left",
        figsize: Tuple[float, float] = (7, 5),
        legend_ncols: int = 6,
        legend_fontsize: int = 10,
        plot_forward: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Plot average BINN prediction vs optional forward simulation vs data
        along the two spatial midlines.

        Produces:
        1. x2-varying midline at fixed x1 midpoint
        2. x1-varying midline at fixed x2 midpoint

        Returns
        -------
        (u_pred_mean, u_fwd_mean)
            average mean prediction and average mean forward simulation.
            If plot_forward=False, u_fwd_mean is None.
        """
        target = self._resolve_save_target(save_dic, save_name, base_dir, overwrite)
        if save_dic is not None and save_name is not None and target is None:
            return None, None

        u_data = self._get_scaled_data_field(dataobj, species_label)

        U_pred = self._collect_prediction_average(model_wrappers, dataobj, K)
        u_pred_mean, u_pred_min, u_pred_max = self._average_stats(U_pred)

        if plot_forward:
            U_fwd = self._collect_forward_average(
                model_wrappers=model_wrappers,
                binn_exts_key=binn_exts_key,
                dataobj=dataobj,
                init_type=init_type,
            )
            u_fwd_mean, u_fwd_min, u_fwd_max = self._average_stats(U_fwd)
        else:
            u_fwd_mean = u_fwd_min = u_fwd_max = None

        t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
        Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

        t0_idx = 0
        tT_idx = -1
        x1_idx = Nx1 // 2
        x2_idx = Nx2 // 2
        
        x1_idx = x1_idx if x1_idx is not None else Nx1 // 2
        x2_idx = x2_idx if x2_idx is not None else Nx2 // 2

        fig1, ax1 = plt.subplots(figsize=figsize)
        self._plot_single_midline(
            ax=ax1,
            axis_values=x2,
            pred_mean_t0=u_pred_mean[x1_idx, :, t0_idx],
            pred_min_t0=u_pred_min[x1_idx, :, t0_idx],
            pred_max_t0=u_pred_max[x1_idx, :, t0_idx],
            pred_mean_tT=u_pred_mean[x1_idx, :, tT_idx],
            pred_min_tT=u_pred_min[x1_idx, :, tT_idx],
            pred_max_tT=u_pred_max[x1_idx, :, tT_idx],
            data_t0=u_data[x1_idx, :, t0_idx],
            data_tT=u_data[x1_idx, :, tT_idx],
            fwd_mean_t0=None if u_fwd_mean is None else u_fwd_mean[x1_idx, :, t0_idx],
            fwd_min_t0=None if u_fwd_min is None else u_fwd_min[x1_idx, :, t0_idx],
            fwd_max_t0=None if u_fwd_max is None else u_fwd_max[x1_idx, :, t0_idx],
            fwd_mean_tT=None if u_fwd_mean is None else u_fwd_mean[x1_idx, :, tT_idx],
            fwd_min_tT=None if u_fwd_min is None else u_fwd_min[x1_idx, :, tT_idx],
            fwd_max_tT=None if u_fwd_max is None else u_fwd_max[x1_idx, :, tT_idx],
            xlabel="x2 [mm]",
            legend_loc=legend_loc_x2,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
        )
        fig1.tight_layout()

        fig2, ax2 = plt.subplots(figsize=figsize)
        self._plot_single_midline(
            ax=ax2,
            axis_values=x1,
            pred_mean_t0=u_pred_mean[:, x2_idx, t0_idx],
            pred_min_t0=u_pred_min[:, x2_idx, t0_idx],
            pred_max_t0=u_pred_max[:, x2_idx, t0_idx],
            pred_mean_tT=u_pred_mean[:, x2_idx, tT_idx],
            pred_min_tT=u_pred_min[:, x2_idx, tT_idx],
            pred_max_tT=u_pred_max[:, x2_idx, tT_idx],
            data_t0=u_data[:, x2_idx, t0_idx],
            data_tT=u_data[:, x2_idx, tT_idx],
            fwd_mean_t0=None if u_fwd_mean is None else u_fwd_mean[:, x2_idx, t0_idx],
            fwd_min_t0=None if u_fwd_min is None else u_fwd_min[:, x2_idx, t0_idx],
            fwd_max_t0=None if u_fwd_max is None else u_fwd_max[:, x2_idx, t0_idx],
            fwd_mean_tT=None if u_fwd_mean is None else u_fwd_mean[:, x2_idx, tT_idx],
            fwd_min_tT=None if u_fwd_min is None else u_fwd_min[:, x2_idx, tT_idx],
            fwd_max_tT=None if u_fwd_max is None else u_fwd_max[:, x2_idx, tT_idx],
            xlabel="x1 [mm]",
            legend_loc=legend_loc_x1,
            legend_ncols=legend_ncols,
            legend_fontsize=legend_fontsize,
        )
        fig2.tight_layout()

        self._save_two_figures(fig1, fig2, save_name, target)
        plt.show()

        return u_pred_mean, u_fwd_mean