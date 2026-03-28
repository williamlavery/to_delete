"""
dataClass_plotter.py
====================

Description
-----------
Plotting and visualization utilities for 2D cell-density and position data stored
in custom experiment/data objects. The functions support quick inspection plots,
multi-panel experiment summaries, and animated GIF generation for both positions
and density heatmaps with 1D slices.

Contents
--------
Functions
---------
- plot_2d_data(x1, x2, t, u_red, u_green, max_panels=4)
    Quick 3×N panel heatmaps of red, green, and total densities for selected
    time slices.

- plot_positions_panels(exp, *, psize=10, col_parental="tab:green",
                        col_resistant="tab:red", figsize=(10, 8))
    Multi-panel 2D scatter plots of parental vs resistant cell positions at up
    to 4 evenly spaced times for a single experiment.

- plot_positions_gif(exp, gif_path, *, psize=10, col_parental="tab:green",
                     col_resistant="tab:red", figsize=(6, 6),
                     gif_name="positions.gif", interval=500)
    Animated GIF of 2D scatter plots for all available times in an experiment.

- plot_experiment_panels(exp, *, max_panels=4, psize=10,
                         col_parental="tab:green", col_resistant="tab:red",
                         figsize_heat=None, figsize_scatter=None)
    Two separate figures for an experiment:
      (A) Density heatmaps (red, green, total) at up to 4 times.
      (B) Position scatter plots at up to 4 times.

- plot_experiment_panels_single_figure(exp, *, max_panels=4, psize=10,
                                       col_parental="tab:green",
                                       col_resistant="tab:red", figsize=None)
    Single figure containing, for each selected time column:
      Row 1: u_red heatmap
      Row 2: u_green heatmap
      Row 3: u_total heatmap
      Row 4: position scatter (parental + resistant).

- make_density_heatmap_slices_gif(data, out_dir, *, duration=0.8,
                                  overwrite=True, x0=100.0, y0=100.0,
                                  species="green", cmap=None,
                                  overwrite_existing=True)
    Animated GIF combining density heatmaps and 1D orthogonal slices at fixed
    x and y positions across time.

Helpers
-------
- _get_species_u(dataobj, speciesLabel)
    Select the correct species density array (green/red) from a data object.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, Optional, Union, List

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec


# ---------------------------------------------------------------------------
# Basic 2D density plotting
# ---------------------------------------------------------------------------


def plot_2d_data(
    x1: np.ndarray,
    x2: np.ndarray,
    t: np.ndarray,
    u_red: np.ndarray,
    u_green: np.ndarray,
    max_panels: int = 4,
) -> None:
    """
    Plot quick heatmap panels for red, green, and total densities at selected times.

    Densities are assumed to be given on a 2D spatial grid (x1, x2) over
    time t with shapes (nx1, nx2, nt). For up to ``max_panels`` time points
    evenly spread across the time axis, the function shows:

    - Row 0: u_red
    - Row 1: u_green
    - Row 2: u_total = u_red + u_green

    Parameters
    ----------
    x1 : np.ndarray
        1D array of x1 (horizontal) coordinates, length nx1.
    x2 : np.ndarray
        1D array of x2 (vertical) coordinates, length nx2.
    t : np.ndarray
        1D array of time points, length nt.
    u_red : np.ndarray
        Red cell-density array of shape (nx1, nx2, nt).
    u_green : np.ndarray
        Green cell-density array of shape (nx1, nx2, nt).
    max_panels : int, optional
        Maximum number of time panels to display (default is 4).

    Raises
    ------
    ValueError
        If time array is empty or the density arrays do not match the expected
        shapes based on x1, x2, and t.
    """
    nt = len(t)
    if nt == 0:
        raise ValueError("t is empty; nothing to plot.")

    u_total = u_red + u_green

    # basic shape checks
    if not (u_red.shape == u_green.shape == u_total.shape == (len(x1), len(x2), nt)):
        raise ValueError(
            "Input arrays must have shapes (len(x1), len(x2), len(t)) "
            "matching x1, x2, and t."
        )

    nt_show = min(nt, max_panels)

    # 3 rows: red, green, total
    fig, axes = plt.subplots(3, nt_show, figsize=(4 * nt_show, 9), squeeze=False)

    for k in range(nt_show):
        tk = k * nt // nt_show  # spread across time

        red = u_red[:, :, tk].T   # transpose so x1->x-axis, x2->y-axis in imshow
        green = u_green[:, :, tk].T
        total = u_total[:, :, tk].T

        # Row 0: red
        im0 = axes[0, k].imshow(
            red,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes[0, k].set_title(f"u_red @ t={t[tk]:.3g}")
        axes[0, k].set_xlabel("x1")
        axes[0, k].set_ylabel("x2")

        # Row 1: green
        im1 = axes[1, k].imshow(
            green,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes[1, k].set_title(f"u_green @ t={t[tk]:.3g}")
        axes[1, k].set_xlabel("x1")
        axes[1, k].set_ylabel("x2")

        # Row 2: total
        im2 = axes[2, k].imshow(
            total,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes[2, k].set_title(f"u_total @ t={t[tk]:.3g}")
        axes[2, k].set_xlabel("x1")
        axes[2, k].set_ylabel("x2")

        # Colorbars
        fig.colorbar(im0, ax=axes[0, k], fraction=0.046, pad=0.04)
        fig.colorbar(im1, ax=axes[1, k], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=axes[2, k], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Position scatter panels and GIFs
# ---------------------------------------------------------------------------


def plot_positions_panels(
    exp,
    *,
    psize: int = 10,
    col_parental: str = "tab:green",
    col_resistant: str = "tab:red",
    figsize: tuple[float, float] = (10, 8),
) -> List[plt.Figure]:
    """
    Plot 2D scatter panels at up to 4 times for a single experiment.

    For each selected time, parental (green) and resistant (red) cells are
    plotted together on the same spatial domain. Times are chosen as up to four
    evenly spaced entries from ``exp.hours_range``.

    Parameters
    ----------
    exp :
        Experiment/data object with attributes:
        - x2_opt, x3_opt, x4_opt, x5_opt, x7 : identifiers for dose / IC / reps / plate
        - xmax, ymax : spatial domain maxima
        - hours_range : iterable of available hours
        - cdgs, cdrs : dict-like mapping hour -> (N, 2) positions
        - data_root (optional) : root directory for CSVs (not used directly here).
    psize : int, optional
        Marker size for scatter points (default is 10).
    col_parental : str, optional
        Color for parental population (default is "tab:green").
    col_resistant : str, optional
        Color for resistant population (default is "tab:red").
    figsize : tuple of float, optional
        Figure size for the panels grid (default is (10, 8)).

    Returns
    -------
    List[matplotlib.figure.Figure]
        A list containing a single figure with the scatter panels.
    """
    # Resolve data root (exp may or may not store it; default to "split_csvs")
    root = Path.cwd() / getattr(exp, "data_root", "split_csvs")

    # Unpack what we need
    x2, x3, x4, x5, x7 = exp.x2_opt, exp.x3_opt, exp.x4_opt, exp.x5_opt, exp.x7
    xmax, ymax = float(exp.xmax), float(exp.ymax)
    hours_all = list(exp.hours_range)
    if not hours_all:
        raise ValueError("exp.hours_range is empty.")

    # Pick 4 evenly spaced times (or fewer if not available)
    n_panels = min(4, len(hours_all))
    idxs = np.round(np.linspace(0, len(hours_all) - 1, n_panels)).astype(int)

    # preserve order & uniqueness
    seen = set()
    times = [
        h for i, h in zip(idxs, (hours_all[i] for i in idxs))
        if (h not in seen and not seen.add(h))
    ]

    # Layout
    if n_panels == 1:
        nrows, ncols = 1, 1
    elif n_panels == 2:
        nrows, ncols = 1, 2
    else:
        nrows, ncols = 1, 4

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for ax_idx, (ax, t_h) in enumerate(zip(axes, times)):
        suffix = (
            f"_dose_{x2}_ic_{x3}_rep1_{x4}_rep2_{x5}_hours_{t_h}_plate_{x7}.csv"
        )
        path_green = root / f"color_green{suffix}"
        path_red = root / f"color_red{suffix}"

        # positions from experiment (assumed pre-loaded)
        cdg = exp.cdgs[t_h]
        cdr = exp.cdrs[t_h]

        # Scatter both on the SAME axes/domain
        if cdg.size:
            ax.scatter(
                cdg[:, 0],
                cdg[:, 1],
                s=psize,
                c=[col_parental],
                label="parental",
            )
        if cdr.size:
            ax.scatter(
                cdr[:, 0],
                cdr[:, 1],
                s=psize,
                c=[col_resistant],
                label="resistant",
            )

        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"t = {t_h} h", fontsize=11)
        ax.set_xticks([0, xmax / 2, xmax])
        ax.set_yticks([0, ymax / 2, ymax])

        if ax_idx == 0:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, -0.22),
                ncol=2,
                fontsize=9,
            )

    # Hide any unused axes (when len(times) < 4)
    for ax in axes[len(times) :]:
        ax.axis("off")

    fig.suptitle(
        f"Positions | dose={x2}, ic={x3}, rep1={x4}, rep2={x5}, plate={x7} | "
        f"times {times} h",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    return [fig]


def plot_positions_gif(
    exp,
    gif_path: Union[str, Path],
    *,
    psize: int = 10,
    col_parental: str = "tab:green",
    col_resistant: str = "tab:red",
    figsize: tuple[float, float] = (6, 6),
    gif_name: str = "positions.gif",
    interval: int = 500,  # ms per frame
) -> Path:
    """
    Create an animated GIF of 2D scatter plots of positions over time.

    The animation shows parental and resistant positions in each frame, using
    the full spatial domain of the experiment. Time frames are taken from
    ``exp.hoursRange``.

    Parameters
    ----------
    exp :
        Experiment/data object with attributes:
        - x2_opt, x3_opt, x4_opt, x5_opt, x7 : identifiers
        - xmax, ymax, xmin, ymin : spatial domain limits
        - hoursRange : iterable of time points
        - cdgs, cdrs : mappings time -> (N, 2) positions
    gif_path : str or pathlib.Path
        Directory in which to save the GIF file.
    psize : int, optional
        Marker size for scatter points (default is 10).
    col_parental : str, optional
        Color for parental population (default is "tab:green").
    col_resistant : str, optional
        Color for resistant population (default is "tab:red").
    figsize : tuple of float, optional
        Size of the matplotlib figure (default is (6, 6)).
    gif_name : str, optional
        File name of the output GIF (default is "positions.gif").
    interval : int, optional
        Delay between frames in milliseconds (default is 500).

    Returns
    -------
    pathlib.Path
        Full path to the saved GIF file.

    Raises
    ------
    ValueError
        If ``exp.hoursRange`` is empty.
    """

    def _to_offsets(arr: Optional[np.ndarray]) -> np.ndarray:
        """Convert arbitrary array-like input to an (N, 2) float array for set_offsets."""
        if arr is None:
            return np.empty((0, 2), dtype=float)
        arr = np.asarray(arr)
        if arr.size == 0:
            return np.empty((0, 2), dtype=float)
        if arr.ndim == 1:
            # If a flat array is given, try to reshape to pairs
            n = arr.size // 2
            if n == 0:
                return np.empty((0, 2), dtype=float)
            arr = arr[: 2 * n].reshape(n, 2)
        else:
            arr = arr[:, :2]
        return arr.astype(float, copy=False)

    gif_full_path = Path(gif_path) / gif_name

    # Unpack experiment metadata
    x2, x3, x4, x5, x7 = exp.x2_opt, exp.x3_opt, exp.x4_opt, exp.x5_opt, exp.x7
    xmax, ymax = float(exp.xmax), float(exp.ymax)
    xmin, ymin = float(exp.xmin), float(exp.ymin)

    hours_all = list(exp.hoursRange)
    if not hours_all:
        raise ValueError("exp.hoursRange is empty.")

    # Set up figure & axis
    fig, ax = plt.subplots(figsize=figsize)
    empty_offsets = np.empty((0, 2), dtype=float)

    scat_parental = ax.scatter(
        empty_offsets[:, 0],
        empty_offsets[:, 1],
        s=psize,
        c=[col_parental],
        label="parental",
    )
    scat_resistant = ax.scatter(
        empty_offsets[:, 0],
        empty_offsets[:, 1],
        s=psize,
        c=[col_resistant],
        label="resistant",
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")

    # optional boundary lines
    plt.axvline(x=-10, color="k", linestyle="--", linewidth=0.5)
    plt.axhline(y=-10, color="k", linestyle="--", linewidth=0.5)
    plt.axvline(x=1410, color="k", linestyle="--", linewidth=0.5)
    plt.axhline(y=1050, color="k", linestyle="--", linewidth=0.5)

    ax.set_xticks(np.linspace(xmin, xmax, 10))
    ax.set_yticks(np.linspace(ymin, ymax, 10))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=9,
    )

    title = ax.set_title("", fontsize=11)

    def update(frame_idx: int):
        """Update function for FuncAnimation."""
        t_h = hours_all[frame_idx]
        cdg = _to_offsets(getattr(exp, "cdgs", {}).get(t_h, np.empty((0, 2))))
        cdr = _to_offsets(getattr(exp, "cdrs", {}).get(t_h, np.empty((0, 2))))

        scat_parental.set_offsets(cdg if cdg.size else empty_offsets)
        scat_resistant.set_offsets(cdr if cdr.size else empty_offsets)

        title.set_text(
            f"t = {t_h} h | dose={x2}, ic={x3}, rep1={x4}, "
            f"rep2={x5}, plate={x7}"
        )
        return scat_parental, scat_resistant, title

    anim = FuncAnimation(
        fig,
        update,
        frames=len(hours_all),
        interval=interval,
        blit=False,
        repeat=True,
    )

    # Save GIF (requires Pillow installed)
    fps = max(1, int(1000 // interval))
    anim.save(gif_full_path, writer=PillowWriter(fps=fps))
    plt.close(fig)

    print(f"GIF saved to {gif_full_path}")
    return gif_full_path


# ---------------------------------------------------------------------------
# Combined density + position panels
# ---------------------------------------------------------------------------


def plot_experiment_panels(
    exp,
    *,
    max_panels: int = 4,
    psize: int = 10,
    col_parental: str = "tab:green",
    col_resistant: str = "tab:red",
    figsize_heat: Optional[tuple[float, float]] = None,
    figsize_scatter: Optional[tuple[float, float]] = None,
) -> List[plt.Figure]:
    """
    Create two figures summarising an experiment's densities and positions.

    Figure A (heatmaps)
        Heatmap panels for u_red, u_green, and u_total at up to max_panels
        evenly spaced time points.

    Figure B (scatter)
        2D position scatter plots (parental + resistant) at up to max_panels
        evenly spaced hours from ``exp.hours_range``.

    Parameters
    ----------
    exp :
        Experiment/data object with fields:
        - x1, x2, t, u_red, u_green
        - xmax, ymax
        - x2_opt, x3_opt, x4_opt, x5_opt, x7
        - hours_range (preferred) or hoursRange
        - cdgs, cdrs (optional) for in-memory positions
        - data_root (optional) CSV root directory.
    max_panels : int, optional
        Maximum number of time / hour panels (default is 4).
    psize : int, optional
        Marker size for scatter points (default is 10).
    col_parental : str, optional
        Color for parental population (default is "tab:green").
    col_resistant : str, optional
        Color for resistant population (default is "tab:red").
    figsize_heat : tuple of float, optional
        Figure size for the heatmap panel figure. Defaults to (4 * nt_show, 9).
    figsize_scatter : tuple of float, optional
        Figure size for the scatter panel figure. Defaults to (4 * ns, 4).

    Returns
    -------
    List[matplotlib.figure.Figure]
        List containing [fig_heat, fig_scatter].

    Raises
    ------
    ValueError
        If u_red/u_green are missing or shapes do not match x1, x2, t.
    """

    # --------------------------
    # helpers
    # --------------------------
    def _evenly_spaced_indices(n: int, k: int) -> List[int]:
        k = int(min(max(k, 1), n))
        idxs = np.round(np.linspace(0, n - 1, k)).astype(int)
        # ensure stable uniqueness and order
        out: List[int] = []
        seen = set()
        for i in idxs:
            if i not in seen:
                out.append(i)
                seen.add(i)
        return out

    def _read_points_csv(p: Path) -> np.ndarray:
        if not p.exists():
            return np.empty((0, 2), dtype=float)
        try:
            arr = np.loadtxt(p, delimiter=",", dtype=float)
        except Exception:
            return np.empty((0, 2), dtype=float)
        arr = np.atleast_2d(arr)
        return arr[:, :2]

    # --------------------------
    # Unpack experiment fields
    # --------------------------
    x1 = np.asarray(exp.x1)
    x2 = np.asarray(exp.x2)
    t = np.asarray(exp.t)  # in hours
    u_red = np.asarray(exp.u_red)
    u_green = np.asarray(exp.u_green)
    xmax, ymax = float(exp.xmax), float(exp.ymax)

    # IDs for CSV fallback
    x2_opt, x3_opt, x4_opt, x5_opt, x7 = (
        exp.x2_opt,
        exp.x3_opt,
        exp.x4_opt,
        exp.x5_opt,
        exp.x7,
    )
    hours_all = list(exp.hours_range)
    root = Path.cwd() / getattr(exp, "data_root", "split_csvs")

    figs: List[plt.Figure] = []

    # ==========================================================
    # (A) Heatmaps of u_red, u_green, u_total at evenly spaced t
    # ==========================================================
    if u_red is None or u_green is None:
        raise ValueError(
            "exp.u_red and exp.u_green must be present for heatmap panels."
        )

    nt = u_red.shape[-1]
    if nt == 0 or len(t) == 0:
        raise ValueError("exp.t is empty; nothing to plot.")

    # basic shape checks
    if not (u_red.shape == u_green.shape == (len(x1), len(x2), nt)):
        raise ValueError(
            "u_red/u_green must have shape (len(x1), len(x2), len(t))."
        )

    u_total = u_red + u_green
    nt_show = min(nt, max_panels)
    t_idxs = _evenly_spaced_indices(nt, nt_show)

    if figsize_heat is None:
        figsize_heat = (4 * nt_show, 9)

    fig_heat, axes_heat = plt.subplots(
        3, nt_show, figsize=figsize_heat, squeeze=False
    )

    for col, tk in enumerate(t_idxs):
        red = u_red[:, :, tk].T  # transpose so x1 -> x-axis, x2 -> y-axis
        green = u_green[:, :, tk].T
        total = u_total[:, :, tk].T

        # Row 0: red
        im0 = axes_heat[0, col].imshow(
            red,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes_heat[0, col].set_title(f"u_red @ t={t[tk]:.3g} h")
        axes_heat[0, col].set_xlabel("x1")
        axes_heat[0, col].set_ylabel("x2")
        fig_heat.colorbar(im0, ax=axes_heat[0, col], fraction=0.046, pad=0.04)

        # Row 1: green
        im1 = axes_heat[1, col].imshow(
            green,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes_heat[1, col].set_title(f"u_green @ t={t[tk]:.3g} h")
        axes_heat[1, col].set_xlabel("x1")
        axes_heat[1, col].set_ylabel("x2")
        fig_heat.colorbar(im1, ax=axes_heat[1, col], fraction=0.046, pad=0.04)

        # Row 2: total
        im2 = axes_heat[2, col].imshow(
            total,
            origin="lower",
            extent=[x1.min(), x1.max(), x2.min(), x2.max()],
            aspect="auto",
        )
        axes_heat[2, col].set_title(f"u_total @ t={t[tk]:.3g} h")
        axes_heat[2, col].set_xlabel("x1")
        axes_heat[2, col].set_ylabel("x2")
        fig_heat.colorbar(im2, ax=axes_heat[2, col], fraction=0.046, pad=0.04)

    fig_heat.suptitle("Density heatmaps (u_red, u_green, u_total)", fontsize=12)
    fig_heat.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    figs.append(fig_heat)

    # ==========================================================
    # (B) Scatter of positions at evenly spaced HOURS
    # ==========================================================
    if not hours_all:
        # If hours_range wasn't provided, map t (assumed hours) to floats
        hours_all = list(np.asarray(t, dtype=float))

    ns = min(len(hours_all), max_panels)
    h_idxs = _evenly_spaced_indices(len(hours_all), ns)
    times_hours = [hours_all[i] for i in h_idxs]

    if figsize_scatter is None:
        figsize_scatter = (4 * ns, 4)

    # layout: 1 x ns panels (or fewer)
    nrows, ncols = 1, ns
    fig_scatter, axes_scatter = plt.subplots(
        nrows, ncols, figsize=figsize_scatter
    )
    axes_scatter = np.atleast_1d(axes_scatter).ravel()

    for ax_idx, (ax, t_h) in enumerate(zip(axes_scatter, times_hours)):
        # positions from exp if available, else CSV
        have_in_memory = (
            hasattr(exp, "cdgs")
            and hasattr(exp, "cdrs")
            and (t_h in exp.cdgs)
            and (t_h in exp.cdrs)
        )
        if have_in_memory:
            cdg = np.asarray(exp.cdgs[t_h])
            cdr = np.asarray(exp.cdrs[t_h])
        else:
            suffix = (
                f"_dose_{x2_opt}_ic_{x3_opt}_rep1_{x4_opt}_rep2_{x5_opt}"
                f"_hours_{t_h}_plate_{x7}.csv"
            )
            cdg = _read_points_csv(root / f"color_green{suffix}")  # parental
            cdr = _read_points_csv(root / f"color_red{suffix}")    # resistant

        # same domain for both
        if cdg.size:
            ax.scatter(
                cdg[:, 0],
                cdg[:, 1],
                s=psize,
                c=[col_parental],
                label="parental",
            )
        if cdr.size:
            ax.scatter(
                cdr[:, 0],
                cdr[:, 1],
                s=psize,
                c=[col_resistant],
                label="resistant",
            )

        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"t = {t_h} h", fontsize=11)
        ax.set_xticks([0, xmax / 2, xmax])
        ax.set_yticks([0, ymax / 2, ymax])

        if ax_idx == 0:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, -0.22),
                ncol=2,
                fontsize=9,
            )

    fig_scatter.suptitle(
        f"Positions | dose={x2_opt}, ic={x3_opt}, rep1={x4_opt}, "
        f"rep2={x5_opt}, plate={x7} | times {times_hours} h",
        fontsize=12,
    )
    fig_scatter.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    figs.append(fig_scatter)

    return figs


def plot_experiment_panels_single_figure(
    exp,
    *,
    max_panels: int = 4,
    psize: int = 10,
    col_parental: str = "tab:green",
    col_resistant: str = "tab:red",
    figsize: Optional[tuple[float, float]] = None,
) -> plt.Figure:
    """
    Create a single summary figure with heatmaps and positions per time column.

    For each selected time slice (column), the figure shows:

      Row 1: Heatmap of u_red
      Row 2: Heatmap of u_green
      Row 3: Heatmap of u_total = u_red + u_green
      Row 4: 2D scatter of positions (parental + resistant on same axes)

    Parameters
    ----------
    exp :
        Experiment/data object with attributes:
        - x1, x1_orig, x2, x2_orig, t, u_red, u_green, hoursRange
        - cdgs, cdrs : mappings hour -> (N, 2) positions
    max_panels : int, optional
        Maximum number of time columns to show (default is 4).
    psize : int, optional
        Marker size for scatter points (default is 10).
    col_parental : str, optional
        Color of the parental population (default is "tab:green").
    col_resistant : str, optional
        Color of the resistant population (default is "tab:red").
    figsize : tuple of float, optional
        Figure size; defaults to (4 * nt_show, 12) if not provided.

    Returns
    -------
    matplotlib.figure.Figure
        The generated summary figure.

    Raises
    ------
    ValueError
        If u_red/u_green are missing or shapes do not match.
    """

    # ---------- helpers ----------
    def _evenly_spaced_indices(n: int, k: int) -> List[int]:
        k = int(min(max(k, 1), n))
        idxs = np.round(np.linspace(0, n - 1, k)).astype(int)
        out: List[int] = []
        seen = set()
        for i in idxs:
            if i not in seen:
                out.append(i)
                seen.add(i)
        return out

    # ---------- unpack experiment ----------
    x1 = np.asarray(exp.x1)
    x1_orig = np.asarray(exp.x1_orig)
    x2 = np.asarray(exp.x2)
    x2_orig = np.asarray(exp.x2_orig)
    t = np.asarray(exp.t, dtype=float)  # hours
    u_red = np.asarray(exp.u_red)
    u_green = np.asarray(exp.u_green)

    if u_red is None or u_green is None:
        raise ValueError("exp.u_red and exp.u_green must be present for heatmap rows.")
    if u_red.ndim != 3 or u_green.ndim != 3:
        raise ValueError(
            "u_red and u_green must be 3D arrays shaped (len(x1), len(x2), len(t))."
        )
    nx1, nx2, nt = u_red.shape
    if (nx1, nx2, nt) != (len(x1), len(x2), len(t)) or u_green.shape != u_red.shape:
        raise ValueError(
            "Shape mismatch: expect u_red/u_green with "
            "(len(x1), len(x2), len(t))."
        )
    if nt == 0:
        raise ValueError("exp.t is empty; nothing to plot.")

    # compute total
    u_total = u_red + u_green

    # choose evenly spaced time indices
    nt_show = min(nt, max_panels)
    t_idxs = _evenly_spaced_indices(nt, nt_show)
    times = [float(t[i]) for i in t_idxs]
    hoursRange = list(exp.hoursRange)

    # figure layout
    if figsize is None:
        figsize = (4 * nt_show, 12)  # wide enough for columns, tall for 4 rows
    fig, axes = plt.subplots(4, nt_show, figsize=figsize, squeeze=False)

    # spatial extent (shared for all panels)
    extent = [x1_orig.min(), x1_orig.max(), x2_orig.min(), x2_orig.max()]

    # ---------- heatmap rows (rows 0..2) ----------
    row_titles = ("u_red", "u_green", "u_total")
    for col, tk in enumerate(t_idxs):
        # Row 0: u_red
        im0 = axes[0, col].imshow(
            u_red[:, :, tk].T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="Reds",
        )
        axes[0, col].set_title(f"{row_titles[0]} @ t={times[col]:.3g} h")
        axes[0, col].set_xlabel("x1")
        axes[0, col].set_ylabel("x2")
        fig.colorbar(im0, ax=axes[0, col], fraction=0.046, pad=0.04)

        # Row 1: u_green
        im1 = axes[1, col].imshow(
            u_green[:, :, tk].T,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="Greens",
        )
        axes[1, col].set_title(f"{row_titles[1]} @ t={times[col]:.3g} h")
        axes[1, col].set_xlabel("x1")
        axes[1, col].set_ylabel("x2")
        fig.colorbar(im1, ax=axes[1, col], fraction=0.046, pad=0.04)

        # Row 2: u_total
        im2 = axes[2, col].imshow(
            u_total[:, :, tk].T,
            origin="lower",
            extent=extent,
            aspect="auto",
        )
        axes[2, col].set_title(f"{row_titles[2]} @ t={times[col]:.3g} h")
        axes[2, col].set_xlabel("x1")
        axes[2, col].set_ylabel("x2")
        fig.colorbar(im2, ax=axes[2, col], fraction=0.046, pad=0.04)

    # ---------- scatter row (row 3) ----------
    # ensure we use the same times (columns) as heatmaps; for each, fetch positions
    for col, tk in enumerate(t_idxs):
        t_h = hoursRange[tk]
        ax = axes[3, col]

        cdg = exp.cdgs[t_h]
        cdr = exp.cdrs[t_h]

        # scatter both populations on same axes/domain
        if cdg.size:
            ax.scatter(
                cdg[:, 0],
                cdg[:, 1],
                s=psize,
                c=[col_parental],
                label="parental",
            )
        if cdr.size:
            ax.scatter(
                cdr[:, 0],
                cdr[:, 1],
                s=psize,
                c=[col_resistant],
                label="resistant",
            )

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"positions @ t={t_h:.3g} h")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")

        if col == 0:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, -0.28),
                ncol=2,
                fontsize=9,
            )

    fig.suptitle(
        "Experiment summary: densities (rows 1–3) + positions (row 4)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Density heatmap + slice GIF
# ---------------------------------------------------------------------------


def make_density_heatmap_slices_gif(
    data,
    out_dir: Union[str, Path],
    *,
    duration: float = 0.8,  # seconds per frame
    overwrite: bool = True,
    x0: float = 100.0,  # vertical slice at x = x0
    y0: float = 100.0,  # horizontal slice at y = y0
    species: Literal["red", "green", "total"] = "green",
    cmap: Optional[str] = None,  # override colormap for heatmap
    overwrite_existing: bool = True,
) -> Path:
    """
    Create a GIF combining heatmaps and 1D orthogonal slices of density over time.

    Each frame shows:
    - Left panel: 2D density heatmap (for the chosen species or total).
    - Top-right: 1D density(x) slice at y = y0, for green and red.
    - Bottom-right: 1D density(y) slice at x = x0, for green and red.

    Normalization (colorbar range and 1D y-limits) is kept fixed across frames
    for consistent comparison over time.

    Parameters
    ----------
    data :
        Data object with attributes:
        - u_red, u_green : (nx1, nx2, nt) density arrays
        - x1, x2 : 1D coordinate arrays
        - hoursRange or hours_range : iterable of time values
        - x2_opt, x3_opt, x4_opt, x5_opt, x7 (optional) : identifiers for title
    out_dir : str or pathlib.Path
        Output directory where the GIF file will be saved.
    duration : float, optional
        Duration of each frame in seconds (for imageio; default is 0.8).
    overwrite : bool, optional
        Present but not enforced (historical; kept for API compatibility).
    x0 : float, optional
        x-coordinate for the vertical slice used in 1D plots (default is 100.0).
    y0 : float, optional
        y-coordinate for the horizontal slice used in 1D plots (default is 100.0).
    species : {"red", "green", "total"}, optional
        Which species/field to use for the main heatmap. The 1D slices always
        show both red and green for comparison.
    cmap : str, optional
        Matplotlib colormap for the heatmap. If None, a default based on
        ``species`` is chosen.
    overwrite_existing : bool, optional
        Present for API compatibility; actual overwrite behavior is unconditional.

    Returns
    -------
    pathlib.Path
        Path to the created GIF file.

    Raises
    ------
    ValueError
        If species is invalid or if shapes of u_red/u_green/x1/x2/t are inconsistent.
    """
    # ---------- validate & unpack ----------
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if species not in {"red", "green", "total"}:
        raise ValueError("`species` must be 'red', 'green', or 'total'.")

    u_red = np.asarray(data.u_red)     # (nx1, nx2, nt)
    u_green = np.asarray(data.u_green)  # (nx1, nx2, nt)
    x1 = np.asarray(data.x1)           # (nx1,)
    x2 = np.asarray(data.x2)           # (nx2,)
    t = np.asarray(data.hoursRange, dtype=float)

    nx1, nx2, nt = u_red.shape
    if u_green.shape != (nx1, nx2, nt):
        raise ValueError("u_green must have the same shape as u_red.")
    if x1.shape != (nx1,) or x2.shape != (nx2,) or t.shape != (nt,):
        raise ValueError(
            "x1, x2, and t must match the spatial/time dimensions of u_*."
        )

    hours_range = getattr(data, "hours_range", getattr(data, "hoursRange", None))
    hours_range = list(range(nt)) if hours_range is None else list(hours_range)
    if not hours_range:
        raise ValueError("No time points to render (hours_range is empty).")

    tag = species
    gif_path = out_dir / f"density_heatmap_slices_{tag}.gif"

    # ---------- global scales ----------
    nanmax = np.nanmax
    vmax_red = float(nanmax(u_red)) if u_red.size else 0.0
    vmax_grn = float(nanmax(u_green)) if u_green.size else 0.0
    vmax_total = (
        float(nanmax(u_red + u_green))
        if (u_red.size and u_green.size)
        else max(vmax_red, vmax_grn)
    )

    if species == "red":
        hm_vmax = max(vmax_red, 1e-12)
        default_cmap = "Reds"
        heatmap_title = "Red density"
        hm_field = lambda k: u_red[:, :, k]
    elif species == "green":
        hm_vmax = max(vmax_grn, 1e-12)
        default_cmap = "Greens"
        heatmap_title = "Green density"
        hm_field = lambda k: u_green[:, :, k]
    else:
        hm_vmax = max(vmax_total, 1e-12)
        default_cmap = "viridis"
        heatmap_title = "Total density (red + green)"
        hm_field = lambda k: (u_red[:, :, k] + u_green[:, :, k])

    cmap = cmap or default_cmap
    slice_ymax = max(vmax_red, vmax_grn, 1e-12)

    # index helpers
    def nearest_index(arr: np.ndarray, val: float) -> int:
        return int(np.nanargmin(np.abs(arr - val))) if arr.size else 0

    ix = nearest_index(x1, float(x0))
    iy = nearest_index(x2, float(y0))

    def time_to_index(hour_val: float) -> int:
        return int(np.nanargmin(np.abs(t - float(hour_val))))

    # ---------- fixed normalization & ticks (same for all frames) ----------
    norm = Normalize(vmin=0.0, vmax=hm_vmax, clip=True)
    n_ticks = 6
    cbar_ticks = np.linspace(0.0, hm_vmax, n_ticks)

    # ---------- render ----------
    print(f"Writing GIF: {gif_path}")
    start_time = time.time()
    n_frames = len(hours_range)

    with imageio.get_writer(gif_path, mode="I", duration=float(duration)) as writer:
        for i, hour in enumerate(hours_range, start=1):
            k = time_to_index(hour)

            g2 = u_green[:, :, k]
            r2 = u_red[:, :, k]
            densx_g = g2[:, iy]   # density(x) @ y = y0
            densx_r = r2[:, iy]
            densy_g = g2[ix, :]   # density(y) @ x = x0
            densy_r = r2[ix, :]

            # Use constrained layout to prevent overlaps
            fig = plt.figure(figsize=(8, 4), constrained_layout=True)

            fig.suptitle(
                (
                    f"t = {hour} h | dose={getattr(data, 'x2_opt', '?')}, "
                    f"ic={getattr(data, 'x3_opt', '?')}, rep1={getattr(data, 'x4_opt', '?')}, "
                    f"rep2={getattr(data, 'x5_opt', '?')}, plate={getattr(data, 'x7', '?')} | "
                    f"slices: x0={x0:g}, y0={y0:g} | heatmap vmax={hm_vmax:g}"
                ),
                fontsize=10,
            )
            gs = GridSpec(
                2,
                2,
                figure=fig,
                width_ratios=[2.0, 1.0],
                height_ratios=[1.0, 1.0],
                wspace=0.1,
                hspace=0.1,
            )

            # Heatmap
            ax_hm = fig.add_subplot(gs[:, 0])
            im = ax_hm.imshow(
                hm_field(k).T,
                origin="lower",
                extent=[x1.min(), x1.max(), x2.min(), x2.max()],
                aspect="equal",
                norm=norm,  # fixed normalization across frames
                cmap=cmap,
            )
            ax_hm.axhline(y=y0, color="white", linewidth=1, linestyle="--", alpha=0.85)
            ax_hm.axvline(x=x0, color="white", linewidth=1, linestyle="--", alpha=0.85)
            ax_hm.set_xlabel("x", fontsize=11, labelpad=0)
            ax_hm.set_ylabel("y", fontsize=11, labelpad=0)
            ax_hm.set_title(heatmap_title, fontsize=12, pad=0.5)
            ax_hm.tick_params(labelsize=9)

            # Consistent colorbar
            cbar = fig.colorbar(im, ax=ax_hm, fraction=0.045, pad=0.06)
            cbar.set_label("cells / unit area", fontsize=10, labelpad=0)
            cbar.ax.tick_params(labelsize=9)
            cbar.set_ticks(cbar_ticks)
            # Optional formatting:
            # cbar.formatter = ticker.ScalarFormatter(useMathText=True)
            # cbar.formatter.set_powerlimits((-2, 3))
            # cbar.update_ticks()

            # Top-right: density(x) @ y = y0
            ax_x = fig.add_subplot(gs[0, 1])
            ax_x.plot(
                x1,
                densx_g,
                linewidth=1.6,
                marker=".",
                label="green",
                color="tab:green",
            )
            ax_x.plot(
                x1,
                densx_r,
                linewidth=1.6,
                marker=".",
                label="red",
                color="tab:red",
            )
            ax_x.set_xlim(x1.min(), x1.max())
            ax_x.set_ylim(0.0, slice_ymax)
            ax_x.set_xlabel("x", fontsize=11, labelpad=0)
            ax_x.set_ylabel("density", fontsize=11, labelpad=0)
            ax_x.set_title(f"density(x) @ y={y0:g}", fontsize=12, pad=0.5)
            ax_x.tick_params(labelsize=9)
            ax_x.legend(loc="upper right", fontsize=9)

            # Bottom-right: density(y) @ x = x0
            ax_y = fig.add_subplot(gs[1, 1])
            ax_y.plot(
                x2,
                densy_g,
                linewidth=1.6,
                marker=".",
                label="green",
                color="tab:green",
            )
            ax_y.plot(
                x2,
                densy_r,
                linewidth=1.6,
                marker=".",
                label="red",
                color="tab:red",
            )
            ax_y.set_xlim(x2.min(), x2.max())
            ax_y.set_ylim(0.0, slice_ymax)
            ax_y.set_xlabel("y", fontsize=11, labelpad=0)
            ax_y.set_ylabel("density", fontsize=11, labelpad=0)
            ax_y.set_title(f"density(y) @ x={x0:g}", fontsize=12, pad=0.5)
            ax_y.tick_params(labelsize=9)
            ax_y.legend(loc="upper right", fontsize=9)

            # Write frame
            fig.canvas.draw()
            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frame = frame.reshape(
                fig.canvas.get_width_height()[::-1] + (3,)
            )
            writer.append_data(frame)
            plt.close(fig)

            # progress output
            elapsed = time.time() - start_time
            pct = 100.0 * i / n_frames
            avg = elapsed / max(1, i)
            eta = int(round(avg * (n_frames - i)))
            hh, rem = divmod(eta, 3600)
            mm, ss = divmod(rem, 60)
            print(
                f"Progress {pct:5.1f}% | frame {i}/{n_frames} "
                f"| ETA {hh:02d}:{mm:02d}:{ss:02d}",
                end="\r",
            )

    print(" " * 120, end="\r")
    print(f"Saved GIF: {gif_path}")
    return gif_path


# ---------------------------------------------------------------------------
# Small helper
# ---------------------------------------------------------------------------


def _get_species_u(dataobj, speciesLabel: str) -> np.ndarray:
    """
    Select the density array for the requested species from a data object.

    Parameters
    ----------
    dataobj :
        Object containing `u_green` and `u_red` attributes.
    speciesLabel : {"green", "red"}
        Label indicating which species to return.

    Returns
    -------
    np.ndarray
        The corresponding density array.

    Raises
    ------
    ValueError
        If an unknown species label is given.
    """
    if speciesLabel == "green":
        return dataobj.u_green
    elif speciesLabel == "red":
        return dataobj.u_red
    else:
        raise ValueError(
            f"Unknown speciesLabel '{speciesLabel}', expected 'green' or 'red'."
        )
