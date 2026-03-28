"""
loss_plotter.py

Plotting utilities for training and evaluation losses.

This module provides a compact class for visualizing:
1. Ensemble training/validation data losses
2. Ensemble training/validation PDE losses
3. Spatial evaluation plots with ensemble prediction summaries and PDE residuals

The class is intended for workflows where multiple models or wrappers are trained
for the same problem and you want to inspect:
- mean performance across runs
- uncertainty bands via min-max shading
- prediction-vs-truth comparisons
- PDE residual summaries

The implementation removes repeated plotting and aggregation logic by centralizing:
- ensemble stacking with length alignment
- mean/min/max aggregation
- common axis styling
- model prediction and PDE residual extraction
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt

from helpers.utils import (
    _get_species_u,
    build_save_path,
    save_figure,
    should_skip_all,
    to_torch,
    hist_properties,
)
from binn.python.Modules.Models.BuildBINNs_2D import pde_loss_without_bc_2d


class LossPlotter:
    """Utility class for ensemble loss and evaluation plotting."""

    def __init__(
        self,
        device: str = "cpu",
        colors: Optional[Sequence[str]] = None,
        grayscale_colors: Optional[Sequence[str]] = None,
    ) -> None:
        self.device = device
        self.colors = list(colors) if colors is not None else [
            "#9013FE", "#5E239D", "#B580FF", "#E5D5FF"
        ]
        self.grayscale_colors = list(grayscale_colors) if grayscale_colors is not None else [
            "#111111", "#444444", "#888888", "#BBBBBB", "#EEEEEE"
        ]

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _stack_min_common_len(arrs: Iterable[Optional[Sequence[float]]]) -> Optional[np.ndarray]:
        """Truncate 1D arrays to the shortest common length and stack."""
        clean = [np.asarray(a, dtype=float) for a in arrs if a is not None and len(a) > 0]
        if not clean:
            return None
        nmin = min(len(a) for a in clean)
        return np.stack([a[:nmin] for a in clean], axis=0)

    @staticmethod
    def _mean_min_max(arr: np.ndarray, clip_min: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return mean, min, max across ensemble axis 0."""
        if clip_min is not None:
            arr = np.clip(arr, clip_min, None)
        return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)

    @staticmethod
    def _setup_log_axis(ax: plt.Axes, xlabel: str = "epoch", ylabel: str = "Loss") -> None:
        """Apply common log-log styling to a loss axis."""
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", ls="--", alpha=0.3)

    @staticmethod
    def _plot_band(
        ax: plt.Axes,
        x: np.ndarray,
        mean: np.ndarray,
        vmin: np.ndarray,
        vmax: np.ndarray,
        color: str,
        label_mean: str,
        label_band: str,
        alpha_line: float = 0.9,
        alpha_band: float = 0.25,
    ) -> None:
        """Plot a mean curve with min-max shading."""
        ax.plot(x, mean, color=color, alpha=alpha_line, label=label_mean)
        ax.fill_between(x, vmin, vmax, color=color, alpha=alpha_band, label=label_band)

    @staticmethod
    def _extract_loss_arrays(
        models: Sequence[Any],
        train_attr: str,
        val_attr: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract stacked train/validation loss arrays from a model list."""
        train = LossPlotter._stack_min_common_len(getattr(m, train_attr, None) for m in models)
        if train is None:
            raise ValueError(f"No non-empty {train_attr} found in models.")
        val = None
        if val_attr is not None:
            val = LossPlotter._stack_min_common_len(getattr(m, val_attr, None) for m in models)
        return train, val

    def _collect_eval_predictions_and_pde(
        self,
        model_wrappers: Dict[Any, Any],
        dataobj: Any,
        K: float,
    ) -> Tuple[np.ndarray, List[float], Optional[np.ndarray]]:
        """Compute ensemble predictions and PDE residual summaries."""
        t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
        Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

        preds = []
        pde_losses = []
        pde_grids = []

        for wrapper in model_wrappers.values():
            model = wrapper.model
            model.eval()

            with torch.no_grad():
                pred_flat = model(to_torch(dataobj.inputs, self.device)) * K
                pred = pred_flat.reshape(Nx1, Nx2, Nt).cpu().numpy()
            preds.append(pred)

            inputs_for_pde = getattr(model, "inputs", None)
            if inputs_for_pde is None:
                inputs_for_pde = to_torch(dataobj.inputs, self.device)
            else:
                inputs_for_pde = inputs_for_pde.to(self.device)

            inputs_for_pde = inputs_for_pde.requires_grad_(True)
            outputs_for_pde = model(inputs_for_pde)
            pde_sq = pde_loss_without_bc_2d(model, inputs_for_pde, outputs_for_pde)

            pde_losses.append(float(pde_sq.mean().detach().cpu().item()))
            try:
                pde_grids.append(pde_sq.detach().cpu().numpy().reshape(Nx1, Nx2, Nt))
            except Exception:
                pass

        U = np.stack(preds, axis=0)
        pde_grid_mean = None
        if pde_grids:
            pde_grid_mean = np.mean(np.stack(pde_grids, axis=0), axis=0)

        return U, pde_losses, pde_grid_mean

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def rough_data_loss(
        self,
        models: Sequence[Any],
        show: bool = True,
        title_ext: str = "",
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Plot ensemble train loss and optional validation loss with min-max shading.
        """
        if not models:
            raise ValueError("models must be a non-empty list.")

        train_arr, val_arr = self._extract_loss_arrays(
            models,
            train_attr="train_loss_list",
            val_attr="val_loss_list",
        )

        tr_mean, tr_min, tr_max = self._mean_min_max(train_arr, clip_min=1e-12)
        x_tr = np.arange(1, len(tr_mean) + 1)

        fig, ax = plt.subplots(figsize=(8, 6))
        self._plot_band(
            ax, x_tr, tr_mean, tr_min, tr_max,
            color="orange",
            label_mean="train_loss (mean)",
            label_band="train_loss (min-max)",
        )

        has_val = val_arr is not None
        if has_val:
            va_mean, va_min, va_max = self._mean_min_max(val_arr, clip_min=1e-12)
            x_va = np.arange(1, len(va_mean) + 1)
            self._plot_band(
                ax, x_va, va_mean, va_min, va_max,
                color="red",
                label_mean="val_loss (mean)",
                label_band="val_loss (min-max)",
                alpha_line=0.6,
                alpha_band=0.18,
            )

        self._setup_log_axis(ax)
        title = "Data loss" if has_val else "Data loss (no validation)"
        if title_ext:
            title += f" {title_ext}"
        ax.set_title(title)
        ax.legend()

        plt.tight_layout()
        if show:
            plt.show()

        return fig, ax

    def rough_data_pde_loss(
        self,
        models: Sequence[Any],
        show: bool = True,
        title_ext: str = "",
        save_dir2: Optional[str] = None,
        save_name: Optional[str] = None,
    ) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes, plt.Axes]]:
        """
        Plot ensemble train/validation data and PDE losses with min-max shading.
        """
        if not models:
            raise ValueError("models must be a non-empty list.")

        train_data, val_data = self._extract_loss_arrays(
            models,
            train_attr="train_data_loss_list",
            val_attr="val_data_loss_list",
        )
        train_pde, val_pde = self._extract_loss_arrays(
            models,
            train_attr="train_pde_loss_list",
            val_attr="val_pde_loss_list",
        )

        td_mean, td_min, td_max = self._mean_min_max(train_data, clip_min=1e-12)
        tp_mean, tp_min, tp_max = self._mean_min_max(train_pde, clip_min=1e-12)

        has_val_data = val_data is not None
        has_val_pde = val_pde is not None

        if has_val_data:
            vd_mean, vd_min, vd_max = self._mean_min_max(val_data, clip_min=1e-12)
        if has_val_pde:
            vp_mean, vp_min, vp_max = self._mean_min_max(val_pde, clip_min=1e-12)

        x_td = np.arange(1, len(td_mean) + 1)
        x_tp = np.arange(1, len(tp_mean) + 1)

        fig, (ax_data, ax_pde, ax_combined) = plt.subplots(3, 1, figsize=(8, 12))

        # Data panel
        self._plot_band(
            ax_data, x_td, td_mean, td_min, td_max,
            color="orange",
            label_mean="train_data (mean)",
            label_band="train_data (min-max)",
        )
        if has_val_data:
            x_vd = np.arange(1, len(vd_mean) + 1)
            self._plot_band(
                ax_data, x_vd, vd_mean, vd_min, vd_max,
                color="red",
                label_mean="val_data (mean)",
                label_band="val_data (min-max)",
                alpha_line=0.65,
                alpha_band=0.2,
            )

        self._setup_log_axis(ax_data, xlabel="", ylabel="Loss")
        title_data = "Data loss" if has_val_data else "Data loss (no validation)"
        if title_ext:
            title_data += f" {title_ext}"
        ax_data.set_title(title_data)
        ax_data.legend()

        # PDE panel
        self._plot_band(
            ax_pde, x_tp, tp_mean, tp_min, tp_max,
            color="purple",
            label_mean="train_pde (mean)",
            label_band="train_pde (min-max)",
        )
        if has_val_pde:
            x_vp = np.arange(1, len(vp_mean) + 1)
            self._plot_band(
                ax_pde, x_vp, vp_mean, vp_min, vp_max,
                color="blue",
                label_mean="val_pde (mean)",
                label_band="val_pde (min-max)",
                alpha_line=0.65,
                alpha_band=0.2,
            )

        self._setup_log_axis(ax_pde)
        title_pde = "PDE loss" if has_val_pde else "PDE loss (no validation)"
        if title_ext:
            title_pde += f" {title_ext}"
        ax_pde.set_title(title_pde)
        ax_pde.legend()

        # Combined panel
        use_val_combo = has_val_data and has_val_pde
        if use_val_combo:
            n = min(len(vd_mean), len(vp_mean))
            x = np.arange(1, n + 1)
            self._plot_band(
                ax_combined, x, vd_mean[:n], vd_min[:n], vd_max[:n],
                color="red",
                label_mean="val_data (mean)",
                label_band="val_data (min-max)",
                alpha_line=1.0,
                alpha_band=0.2,
            )
            self._plot_band(
                ax_combined, x, vp_mean[:n], vp_min[:n], vp_max[:n],
                color="blue",
                label_mean="val_pde (mean)",
                label_band="val_pde (min-max)",
                alpha_line=1.0,
                alpha_band=0.2,
            )
            title_combined = "Data vs PDE (validation, mean ± min-max)"
        else:
            n = min(len(td_mean), len(tp_mean))
            x = np.arange(1, n + 1)
            self._plot_band(
                ax_combined, x, td_mean[:n], td_min[:n], td_max[:n],
                color="orange",
                label_mean="train_data (mean)",
                label_band="train_data (min-max)",
                alpha_line=1.0,
                alpha_band=0.2,
            )
            self._plot_band(
                ax_combined, x, tp_mean[:n], tp_min[:n], tp_max[:n],
                color="blue",
                label_mean="train_pde (mean)",
                label_band="train_pde (min-max)",
                alpha_line=1.0,
                alpha_band=0.2,
            )
            title_combined = "Data vs PDE (training, mean ± min-max)"

        if title_ext:
            title_combined += f" {title_ext}"

        self._setup_log_axis(ax_combined, xlabel="epoch", ylabel="Loss")
        ax_combined.set_title(title_combined)
        ax_combined.legend()

        plt.tight_layout()
        if save_dir2 and save_name:
            save_figure(
                fig,
                f"present/{save_dir2}/{save_name}",
                overwrite=True,
                dpi=100,
                mkdir_dir=True,
            )
        if show:
            plt.show()

        return fig, (ax_data, ax_pde, ax_combined)

    def plot_eval2_with_pde_loss(
        self,
        model_wrappers: Dict[Any, Any],
        dataobj: Any,
        save_dic: Dict[str, Any],
        save_name: Optional[str],
        base_dir: str = "plots",
        species_label: str = "green",
        num_bins: int = 10,
        label: str = "",
        K: float = 1.0,
        overwrite: bool = False,
        tplot: int = 0,
        show_pde_maps: bool = True,
        two_step: bool = False,
    ) -> np.ndarray:
        """
        Plot ensemble prediction summaries against truth, plus PDE loss summaries.
        Returns the ensemble mean prediction field.
        """
        target = build_save_path(save_dic, save_name, base_dir)
        if should_skip_all([target] if target else [], overwrite):
            return None

        ulabel = "dn" if two_step else "c"

        ref_wrapper = next(iter(model_wrappers.values()))
        u_val = np.array([k for (_, _, _), k in zip(ref_wrapper.x_val, ref_wrapper.y_val)])
        u_train = np.array([k for (_, _, _), k in zip(ref_wrapper.x_train, ref_wrapper.y_train)])

        u = _get_species_u(dataobj, species_label)
        t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
        Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

        # Histogram
        h_props = hist_properties(dataobj, speciesLabel=species_label, num_bins=num_bins)
        bin_edges = h_props["bin_edges"] * K
        bin_centers = h_props["bin_centers"] * K
        bar_width = bin_edges[1] - bin_edges[0]

        hist_train, _ = np.histogram(u_train * K, bins=num_bins)
        hist_val, _ = np.histogram(u_val * K, bins=num_bins)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(
            bin_centers, hist_val, width=bar_width, alpha=0.7, label="Validation",
            color=self.colors[1], edgecolor="black", linewidth=0.5,
        )
        ax.bar(
            bin_centers, hist_train, width=bar_width, alpha=0.7, bottom=hist_val, label="Train",
            color=self.colors[0], edgecolor="black", linewidth=0.5,
        )
        ax.set_xlabel("cell density [cells mm$^{-2}]$", fontsize=11)
        ax.set_ylabel("frequency", fontsize=11)
        ax.legend()
        plt.tight_layout()
        plt.show()

        # Ensemble predictions and PDE
        U, pde_losses, pde_grid_mean = self._collect_eval_predictions_and_pde(
            model_wrappers, dataobj, K
        )
        u_pred_mean = U.mean(axis=0)
        u_pred_min = U.min(axis=0)
        u_pred_max = U.max(axis=0)

        pde_loss_mean = float(np.mean(pde_losses)) if pde_losses else float("nan")
        pde_loss_std = float(np.std(pde_losses)) if pde_losses else float("nan")

        # Mid-slice line plot
        mid = Nx1 // 2
        fig, ax1 = plt.subplots(figsize=(5, 4))

        ax1.plot(
            x2, u_pred_mean[mid, :, 0], "-", lw=2, alpha=0.9, color=self.colors[0], marker=".",
            label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(0,x)$",
        )
        ax1.plot(
            x2, u_pred_mean[mid, :, -1], "-", lw=2, alpha=0.9, color=self.colors[1], marker=".",
            label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(T,x)$",
        )

        ax1.fill_between(
            x2, u_pred_min[mid, :, 0], u_pred_max[mid, :, 0],
            alpha=0.25, color=self.colors[0], label="min-max @ t=0",
        )
        ax1.fill_between(
            x2, u_pred_min[mid, :, -1], u_pred_max[mid, :, -1],
            alpha=0.25, color=self.colors[1], label="min-max @ t=T",
        )

        ax1.plot(
            x2, u[mid, :, 0], label="u truth (t=0)",
            marker=".", color=self.grayscale_colors[0], lw=1,
        )
        ax1.plot(
            x2, u[mid, :, -1], label="u truth (t=T)",
            marker=".", color=self.grayscale_colors[3], lw=1,
        )

        ax1.set_xlabel("x [mm]", fontsize=11)
        ax1.set_ylabel("cell density [cells mm$^{-2}]$", fontsize=11)
        ax1.set_facecolor("white")
        ax1.legend(loc="lower right", fontsize=8)

        mse_mean = np.mean((u_pred_mean[mid, :, :] - u[mid, :, :]) ** 2)
        ax1.set_title(
            f"{label} y={x1[mid]:.1f} mm | "
            f"MSE(mean)={mse_mean:.3e} | "
            f"PDE loss(mean±std)={pde_loss_mean:.3e}±{pde_loss_std:.3e}"
        )

        plt.tight_layout()
        if save_name:
            plt.savefig(save_name, dpi=100, bbox_inches="tight", facecolor="None")
        plt.show()

        # 2x2 field comparison
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        extent = [x2.min(), x2.max(), x1.min(), x1.max()]
        vmin = min(u_pred_mean.min(), u.min())
        vmax = max(u_pred_mean.max(), u.max())
        t0 = int(np.clip(tplot, 0, Nt - 1))

        panels = [
            (axs[0, 0], u_pred_mean[:, :, t0], rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(t={t[t0]:.3g})$"),
            (axs[0, 1], u[:, :, t0], rf"$u(t={t[t0]:.3g})$ (truth)"),
            (axs[1, 0], u_pred_mean[:, :, -1], rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(t=T)$"),
            (axs[1, 1], u[:, :, -1], r"$u(t=T)$ (truth)"),
        ]

        for ax_i, arr, title in panels:
            im = ax_i.imshow(
                arr, extent=extent, origin="lower", aspect="auto",
                cmap="viridis", vmin=vmin, vmax=vmax,
            )
            ax_i.set_title(title)
            ax_i.set_xlabel("x [mm]")
            ax_i.set_ylabel("y [mm]")
            plt.colorbar(im, ax=ax_i, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()

        # PDE maps
        if show_pde_maps and pde_grid_mean is not None:
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            vmax_pde = (
                np.percentile(pde_grid_mean, 99.5)
                if np.isfinite(pde_grid_mean).all()
                else pde_grid_mean.max()
            )
            vmax_pde = max(vmax_pde, 1e-12)

            pde_panels = [
                (axs[0], pde_grid_mean[:, :, t0], rf"mean PDE residual$^2$ at $t={t[t0]:.3g}$"),
                (axs[1], pde_grid_mean[:, :, -1], r"mean PDE residual$^2$ at $t=T$"),
            ]

            for ax_i, arr, title in pde_panels:
                im = ax_i.imshow(
                    arr, extent=extent, origin="lower", aspect="auto",
                    cmap="magma", vmin=0.0, vmax=vmax_pde,
                )
                ax_i.set_title(title)
                ax_i.set_xlabel("x [mm]")
                ax_i.set_ylabel("y [mm]")
                plt.colorbar(im, ax=ax_i, fraction=0.046, pad=0.04)

            plt.suptitle(f"PDE loss (mean ± std) = {pde_loss_mean:.3e} ± {pde_loss_std:.3e}")
            plt.tight_layout()
            plt.show()

        return u_pred_mean