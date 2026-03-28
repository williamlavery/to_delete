#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
density_snapshot_plotter.py
===========================

Utilities for creating snapshot visualizations from 2D density fields and
cell-position data.

This module provides the ``DensitySnapshotPlotter`` class, which creates:

    1. density heatmaps with optional slice lines
    2. scatter plots of cell positions with optional slice lines
    3. a 1x5 panel figure of green/parental cell positions at 5 time points

The class is designed to work with project data objects containing:
    - u_red, u_green
    - u_red_max, u_green_max
    - x1, x2
    - hoursRange
    - optionally cdgs, cdrs for scatter snapshots

Typical usage
-------------
plotter = DensitySnapshotPlotter(out_dir="figures/snapshots")

heat_png, scatter_png = plotter.make_density_heatmap_and_scatter_snapshots(
    data_obj=data_obj,
    t_index=-1,
    ix=20,
    iy=25,
    species="green",
)

green_5_png = plotter.make_green_cell_scatter_snapshots_5_times(
    data_obj=data_obj,
    ix=20,
    iy=25,
    show_slice_lines=True,
)

Notes
-----
- Density fields are converted to cells / mm^2 using the corresponding max
  scaling values and a factor of 1e6.
- Scatter coordinates are assumed to be stored in microns and are converted
  to millimeters by dividing by 1000.
- If ``ix`` or ``iy`` is None, the corresponding slice line is omitted.
"""

from __future__ import annotations

# =========================
# Imports
# =========================
import sys
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter

# Project paths
sys.path.append("../")
sys.path.append("../../")

# Project-specific imports
from data.python.Modules.dataClass import *  # noqa: F401,F403
from data.python.Modules.dataClass_plotter import *  # noqa: F401,F403
from binn.python.Modules.Models.BuildBINNs_2D import *  # noqa: F401,F403


class DensitySnapshotPlotter:
    """
    Plot density heatmaps and scatter snapshots from a project data object.

    Parameters
    ----------
    out_dir : str or Path
        Output directory where figures will be saved.
    overwrite_existing : bool, default=True
        Whether to overwrite existing output files.
    show : bool, default=True
        Whether to display figures with ``plt.show()``.
    save_dpi : int, default=100
        DPI used when saving figures.
    """

    def __init__(
        self,
        out_dir: Union[str, Path],
        *,
        overwrite_existing: bool = True,
        show: bool = True,
        save_dpi: int = 100,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.overwrite_existing = overwrite_existing
        self.show = show
        self.save_dpi = save_dpi

    # ------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------
    @staticmethod
    def _validate_species(species: str) -> None:
        valid = {"red", "green", "total"}
        if species not in valid:
            raise ValueError(f"`species` must be one of {sorted(valid)}.")

    @staticmethod
    def _resolve_time_index(nt: int, t_index: Optional[int]) -> int:
        if t_index is None:
            return nt - 1
        return int(t_index) % nt

    @staticmethod
    def _validate_optional_index(idx: Optional[int], n: int, name: str) -> None:
        if idx is not None and not (0 <= idx < n):
            raise IndexError(f"`{name}` must be in [0, {n - 1}] or None.")

    @staticmethod
    def _compute_grid_geometry(
        x1: np.ndarray,
        x2: np.ndarray,
    ) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, list]:
        nx1 = len(x1)
        nx2 = len(x2)

        dx1 = float((x1[-1] - x1[0]) / (nx1 - 1)) if nx1 > 1 else 1.0
        dx2 = float((x2[-1] - x2[0]) / (nx2 - 1)) if nx2 > 1 else 1.0

        x1_lo = float(x1[0] - dx1 / 2)
        x1_hi = float(x1[-1] + dx1 / 2)
        x2_lo = float(x2[0] - dx2 / 2)
        x2_hi = float(x2[-1] + dx2 / 2)

        x1_edges = x1_lo + np.arange(nx1 + 1) * dx1
        x2_edges = x2_lo + np.arange(nx2 + 1) * dx2
        extent = [x1_lo, x1_hi, x2_lo, x2_hi]

        return x1_lo, x1_hi, x2_lo, x2_hi, x1_edges, x2_edges, extent

    @staticmethod
    def _resolve_heatmap_field(
        u_red: np.ndarray,
        u_green: np.ndarray,
        species: Literal["red", "green", "total"],
    ):
        vmax_red = float(np.nanmax(u_red))
        vmax_green = float(np.nanmax(u_green))
        vmax_total = float(np.nanmax(u_red + u_green))

        if species == "red":
            hm_vmax = max(vmax_red, 1e-12)
            default_cmap = "Reds"

            def hm_field(k: int) -> np.ndarray:
                return u_red[:, :, k]

        elif species == "green":
            hm_vmax = max(vmax_green, 1e-12)
            default_cmap = "Greens"

            def hm_field(k: int) -> np.ndarray:
                return u_green[:, :, k]

        else:
            hm_vmax = max(vmax_total, 1e-12)
            default_cmap = "viridis"

            def hm_field(k: int) -> np.ndarray:
                return u_red[:, :, k] + u_green[:, :, k]

        return hm_field, hm_vmax, default_cmap

    @staticmethod
    def _get_scatter_positions(data_obj, hour_t: float):
        """
        Resolve nearest-time scatter positions from data_obj.cdgs / data_obj.cdrs.

        Returns
        -------
        tuple
            (cdg, cdr), each either None or a numpy array in millimeters.
        """
        cdg = None
        cdr = None

        if hasattr(data_obj, "cdgs") and hasattr(data_obj, "cdrs"):
            keys = list(data_obj.cdgs.keys())
            if keys:
                arr = np.asarray(keys, dtype=float)
                best = keys[int(np.argmin(np.abs(arr - hour_t)))]
                cdg = np.asarray(data_obj.cdgs[best]) / 1000.0
                if best in data_obj.cdrs:
                    cdr = np.asarray(data_obj.cdrs[best]) / 1000.0

        return cdg, cdr

    def _maybe_show_and_close(self, fig: plt.Figure) -> None:
        if self.show:
            plt.show()
        plt.close(fig)

    def _resolve_overwrite(self, overwrite_existing: Optional[bool]) -> bool:
        return self.overwrite_existing if overwrite_existing is None else overwrite_existing

    # ------------------------------------------------------------
    # Plotting methods
    # ------------------------------------------------------------
    def make_density_heatmap(
        self,
        data_obj,
        *,
        t_index: Optional[int] = None,
        ix: Optional[int] = None,
        iy: Optional[int] = None,
        species: Literal["red", "green", "total"] = "green",
        cmap: Optional[str] = None,
        figsize: Tuple[float, float] = (7, 5),
        axis_label_fontsize: float = 10.0,
        axis_tick_fontsize: float = 9.0,
        legend_fontsize: float = 9.0,
        legend_loc: str = "upper right",
        legend_kwargs: Optional[dict] = None,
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
        overwrite_existing: Optional[bool] = None,
    ) -> Path:
        """
        Create and save a density heatmap snapshot.
        """
        self._validate_species(species)
        overwrite = self._resolve_overwrite(overwrite_existing)

        u_red = np.asarray(data_obj.u_red) * data_obj.u_red_max * 1e6
        u_green = np.asarray(data_obj.u_green) * data_obj.u_green_max * 1e6
        x1 = np.asarray(data_obj.x1)
        x2 = np.asarray(data_obj.x2)

        nx1, nx2, nt = u_red.shape
        k = self._resolve_time_index(nt, t_index)

        self._validate_optional_index(ix, nx1, "ix")
        self._validate_optional_index(iy, nx2, "iy")

        x0 = None if ix is None else float(x1[ix])
        y0 = None if iy is None else float(x2[iy])

        x1_lo, x1_hi, x2_lo, x2_hi, x1_edges, x2_edges, extent = self._compute_grid_geometry(x1, x2)
        hm_field, hm_vmax, default_cmap = self._resolve_heatmap_field(u_red, u_green, species)
        cmap = cmap or default_cmap

        heat_png = self.out_dir / f"density_heatmap_slice_{species}_t{k:04d}.png"
        if heat_png.exists() and not overwrite:
            return heat_png

        legend_kwargs = dict(legend_kwargs or {})
        legend_kwargs.setdefault("frameon", True)
        legend_kwargs.setdefault("facecolor", "white")

        norm = Normalize(vmin=0, vmax=hm_vmax, clip=True)

        fig, ax = plt.subplots(figsize=figsize)

        im = ax.imshow(
            hm_field(k).T,
            origin="lower",
            extent=extent,
            norm=norm,
            cmap=cmap,
        )

        if x0 is not None:
            ax.axvline(
                x=x0,
                lw=2,
                ls="-",
                alpha=0.85,
                label=fr"$x_1 = {x0:g}$",
                color="r",
            )
        if y0 is not None:
            ax.axhline(
                y=y0,
                lw=2,
                ls="--",
                alpha=0.85,
                label=fr"$x_2 = {y0:g}$",
                color="r",
            )

        ax.set_xlabel(r"$x_1$ [mm]", fontsize=axis_label_fontsize)
        ax.set_ylabel(r"$x_2$ [mm]", fontsize=axis_label_fontsize)
        ax.tick_params(axis="both", which="both", labelsize=axis_tick_fontsize)

        ax.grid(False)
        ax.set_xticks(x1_edges, minor=True)
        ax.set_yticks(x2_edges, minor=True)
        ax.grid(which="minor", color="0.7", linestyle="-", linewidth=2)

        handles, _ = ax.get_legend_handles_labels()
        if handles:
            leg = ax.legend(
                loc=legend_loc,
                fontsize=legend_fontsize,
                **legend_kwargs,
            )
            leg.set_zorder(10)

        if show_colorbar:
            label_fs = cbar_label_fontsize or axis_label_fontsize
            tick_fs = cbar_tick_fontsize or axis_tick_fontsize

            cbar = fig.colorbar(
                im,
                ax=ax,
                fraction=cbar_fraction,
                pad=cbar_pad,
                shrink=cbar_shrink,
                aspect=cbar_aspect,
                extend=cbar_extend,
            )
            cbar.set_label(cbar_label, fontsize=label_fs)
            cbar.ax.tick_params(labelsize=tick_fs)

            if cbar_ticks is not None:
                cbar.set_ticks(cbar_ticks)

            if cbar_format is not None:
                cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(cbar_format))

        fig.tight_layout()
        fig.savefig(heat_png, dpi=self.save_dpi, bbox_inches="tight")
        self._maybe_show_and_close(fig)

        return heat_png

    def make_positions_scatter(
        self,
        data_obj,
        *,
        t_index: Optional[int] = None,
        ix: Optional[int] = None,
        iy: Optional[int] = None,
        figsize: Tuple[float, float] = (7, 5),
        psize: float = 10.0,
        col_parental: str = "tab:green",
        col_resistant: str = "tab:red",
        show_slice_lines: bool = True,
        axis_label_fontsize: float = 10.0,
        axis_tick_fontsize: float = 9.0,
        legend_fontsize: float = 9.0,
        legend_loc: str = "upper right",
        legend_kwargs: Optional[dict] = None,
        overwrite_existing: Optional[bool] = None,
    ) -> Path:
        """
        Create and save a scatter plot snapshot of cell positions.
        """
        overwrite = self._resolve_overwrite(overwrite_existing)

        x1 = np.asarray(data_obj.x1)
        x2 = np.asarray(data_obj.x2)
        t = np.asarray(data_obj.hoursRange, dtype=float)

        nx1 = len(x1)
        nx2 = len(x2)
        nt = len(t)

        k = self._resolve_time_index(nt, t_index)

        self._validate_optional_index(ix, nx1, "ix")
        self._validate_optional_index(iy, nx2, "iy")

        x0 = None if ix is None else float(x1[ix])
        y0 = None if iy is None else float(x2[iy])
        hour_t = float(t[k])

        x1_lo, x1_hi, x2_lo, x2_hi, x1_edges, x2_edges, _ = self._compute_grid_geometry(x1, x2)
        cdg, cdr = self._get_scatter_positions(data_obj, hour_t)

        scatter_png = self.out_dir / f"positions_scatter_t{k:04d}.png"
        if scatter_png.exists() and not overwrite:
            return scatter_png

        legend_kwargs = dict(legend_kwargs or {})
        legend_kwargs.setdefault("frameon", True)
        legend_kwargs.setdefault("facecolor", "white")

        fig, ax = plt.subplots(figsize=figsize)

        legend_handles = []
        legend_labels = []

        if cdg is not None and cdg.size:
            scg = ax.scatter(
                cdg[:, 0],
                cdg[:, 1],
                s=psize,
                c=col_parental,
                alpha=0.9,
                edgecolors="none",
                zorder=3,
            )
            legend_handles.append(scg)
            legend_labels.append("cells")

        if cdr is not None and cdr.size:
            scr = ax.scatter(
                cdr[:, 0],
                cdr[:, 1],
                s=psize,
                c=col_resistant,
                alpha=0.9,
                edgecolors="none",
                zorder=3,
            )
            legend_handles.append(scr)
            legend_labels.append("resistant")

        if show_slice_lines:
            if x0 is not None:
                lx = ax.axvline(x=x0, lw=2, ls="-", alpha=1, color="r")
                legend_handles.append(lx)
                legend_labels.append(fr"$x_1 = {x0:g}$")
            if y0 is not None:
                ly = ax.axhline(y=y0, lw=2, ls="--", alpha=1, color="r")
                legend_handles.append(ly)
                legend_labels.append(fr"$x_2 = {y0:g}$")

        ax.set_xlim(x1_lo, x1_hi)
        ax.set_ylim(x2_lo, x2_hi)
        ax.set_aspect("equal")

        ax.set_xlabel(r"$x_1$ [mm]", fontsize=axis_label_fontsize)
        ax.set_ylabel(r"$x_2$ [mm]", fontsize=axis_label_fontsize)
        ax.tick_params(axis="both", which="both", labelsize=axis_tick_fontsize)

        ax.grid(False)
        ax.set_xticks(x1_edges, minor=True)
        ax.set_yticks(x2_edges, minor=True)
        ax.grid(which="minor", color="0.7", linestyle="-", linewidth=0.5)

        if legend_handles:
            leg = ax.legend(
                legend_handles,
                legend_labels,
                loc=legend_loc,
                fontsize=legend_fontsize,
                **legend_kwargs,
            )
            leg.set_zorder(10)

        fig.tight_layout()
        fig.savefig(scatter_png, dpi=self.save_dpi, bbox_inches="tight")
        self._maybe_show_and_close(fig)

        return scatter_png

    def make_green_cell_scatter_snapshots_5_times(
        self,
        data_obj,
        *,
        overwrite_existing: Optional[bool] = None,
        psize: float = 10.0,
        alpha: float = 0.8,
        col_parental: str = "tab:green",
        figsize_per_panel: Tuple[float, float] = (4.0, 4.0),
        axis_label_fontsize: float = 10.0,
        axis_tick_fontsize: float = 9.0,
        title_fontsize: float = 10.0,
        ix: Optional[int] = None,
        iy: Optional[int] = None,
        show_slice_lines: bool = False,
    ) -> Path:
        """
        Create a 1x5 series of subplots showing only green/parental cell positions
        at 5 equally spaced time points.

        Assumes
        -------
        - `data_obj.x1`, `data_obj.x2` define the spatial grid
        - `data_obj.hoursRange` contains times in hours
        - `data_obj.cdgs[time]` contains Nx2 arrays of green-cell positions in microns
          and is divided by 1000 here to plot in mm

        Returns
        -------
        Path
            Saved figure path.
        """
        overwrite = self._resolve_overwrite(overwrite_existing)

        x1 = np.asarray(data_obj.x1, dtype=float)
        x2 = np.asarray(data_obj.x2, dtype=float)
        t = np.asarray(data_obj.hoursRange, dtype=float)

        if t.size == 0:
            raise ValueError("`data_obj.hoursRange` is empty.")
        if not hasattr(data_obj, "cdgs"):
            raise AttributeError("`data_obj` must have a `cdgs` attribute.")

        nx1 = len(x1)
        nx2 = len(x2)

        self._validate_optional_index(ix, nx1, "ix")
        self._validate_optional_index(iy, nx2, "iy")

        x0 = None if ix is None else float(x1[ix])
        y0 = None if iy is None else float(x2[iy])

        x1_lo, x1_hi, x2_lo, x2_hi, x1_edges, x2_edges, _ = self._compute_grid_geometry(x1, x2)

        time_indices = np.linspace(0, len(t) - 1, 5, dtype=int)
        time_indices = np.unique(time_indices)
        chosen_times = t[time_indices]

        cdg_keys = list(data_obj.cdgs.keys())
        if len(cdg_keys) == 0:
            raise ValueError("`data_obj.cdgs` is empty.")

        cdg_keys_arr = np.asarray(cdg_keys, dtype=float)

        scatter_png = self.out_dir / "green_cell_scatter_5_times.png"
        if scatter_png.exists() and not overwrite:
            return scatter_png

        n_panels = len(chosen_times)
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(figsize_per_panel[0] * n_panels, figsize_per_panel[1]),
            squeeze=False,
        )
        axes = axes.ravel()

        for ax, hour_t in zip(axes, chosen_times):
            best_key = cdg_keys[int(np.argmin(np.abs(cdg_keys_arr - hour_t)))]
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
        fig.savefig(scatter_png, dpi=self.save_dpi, bbox_inches="tight")
        self._maybe_show_and_close(fig)

        return scatter_png

    def make_density_heatmap_and_scatter_snapshots(
        self,
        data_obj,
        *,
        t_index: Optional[int] = None,
        ix: Optional[int] = None,
        iy: Optional[int] = None,
        species: Literal["red", "green", "total"] = "green",
        cmap: Optional[str] = None,
        overwrite_existing: Optional[bool] = None,
        psize: float = 10.0,
        col_parental: str = "tab:green",
        col_resistant: str = "tab:red",
        show_slice_lines_on_scatter: bool = True,
        figsizes: Tuple[Tuple[float, float], Tuple[float, float]] = ((7, 5), (7, 5)),
        axis_label_fontsize: float = 10.0,
        axis_tick_fontsize: float = 9.0,
        legend_fontsize: float = 9.0,
        legend_loc_heatmap: str = "upper right",
        legend_loc_scatter: str = "upper right",
        legend_kwargs: Optional[dict] = None,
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
        Create:
          1. a density heatmap with optional slice lines
          2. a scatter plot of positions with optional slice lines

        Returns
        -------
        tuple
            (heat_png, scatter_png)
        """
        figsize_heatmap, figsize_scatter = figsizes

        heat_png = self.make_density_heatmap(
            data_obj=data_obj,
            t_index=t_index,
            ix=ix,
            iy=iy,
            species=species,
            cmap=cmap,
            figsize=figsize_heatmap,
            axis_label_fontsize=axis_label_fontsize,
            axis_tick_fontsize=axis_tick_fontsize,
            legend_fontsize=legend_fontsize,
            legend_loc=legend_loc_heatmap,
            legend_kwargs=legend_kwargs,
            show_colorbar=show_colorbar,
            cbar_label=cbar_label,
            cbar_label_fontsize=cbar_label_fontsize,
            cbar_tick_fontsize=cbar_tick_fontsize,
            cbar_fraction=cbar_fraction,
            cbar_pad=cbar_pad,
            cbar_shrink=cbar_shrink,
            cbar_aspect=cbar_aspect,
            cbar_ticks=cbar_ticks,
            cbar_format=cbar_format,
            cbar_extend=cbar_extend,
            overwrite_existing=overwrite_existing,
        )

        scatter_png = self.make_positions_scatter(
            data_obj=data_obj,
            t_index=t_index,
            ix=ix,
            iy=iy,
            figsize=figsize_scatter,
            psize=psize,
            col_parental=col_parental,
            col_resistant=col_resistant,
            show_slice_lines=show_slice_lines_on_scatter,
            axis_label_fontsize=axis_label_fontsize,
            axis_tick_fontsize=axis_tick_fontsize,
            legend_fontsize=legend_fontsize,
            legend_loc=legend_loc_scatter,
            legend_kwargs=legend_kwargs,
            overwrite_existing=overwrite_existing,
        )

        return heat_png, scatter_png