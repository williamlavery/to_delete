from __future__ import annotations

import time
from pathlib import Path
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import imageio.v2 as imageio  # single imageio import

from typing import Literal, Optional, Union


# -----------------------------
# Helper functions
# -----------------------------

def read_points_csv(path: Path) -> np.ndarray:
    """
    Reads a CSV of (x, y[, ...]) into an Nx2 float array.
    If the file is missing, returns an empty (0x2) array.
    """
    if not path.exists():
        return np.empty((0, 2), dtype=float)
    # Use pandas to be robust to extra columns; take first two.
    df = pd.read_csv(path, header=None)
    if df.shape[1] < 2:
        return np.empty((0, 2), dtype=float)
    pts = df.iloc[:, :2].to_numpy(dtype=float)
    return pts


def fft_cross_covariance_radial(grid_a: np.ndarray,
                                grid_b: np.ndarray,
                                bin_size: float,
                                max_r_bins: int) -> np.ndarray:
    """
    Cross-covariance between two 2D count grids, radially averaged.

    Steps:
    1) subtract means -> zero-mean fields
    2) compute circular cross-correlation via FFT
    3) normalize by number of pixels
    4) radially average into integer radius bins (in pixels)
    5) return first max_r_bins values (0..max_r_bins-1)
    """
    fa = grid_a - grid_a.mean()
    fb = grid_b - grid_b.mean()

    # FFT-based circular correlation: ifft2(Fa * conj(Fb))
    Fa = np.fft.rfft2(fa)
    Fb = np.fft.rfft2(fb)
    corr = np.fft.irfft2(Fa * np.conj(Fb), s=fa.shape)
    corr = np.fft.fftshift(corr)  # center the zero-lag

    # Normalize by number of pixels so magnitudes aren't grid-size-dependent
    corr /= (fa.size if fa.size > 0 else 1.0)

    # Radial bins
    ny, nx = corr.shape
    y = np.arange(-ny // 2, ny // 2 + (ny % 2))
    x = np.arange(-nx // 2, nx // 2 + (nx % 2))
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X * X + Y * Y)

    # Bin edges at integer radii; we only need up to max_r_bins-1
    rbins = np.arange(0, max_r_bins + 1, 1)  # edges: 0,1,2,...,max_r_bins
    # Digitize R into bins [k, k+1)
    which = np.digitize(R, rbins) - 1  # => 0..max_r_bins-1 or >= max

    profile = np.zeros(max_r_bins, dtype=float)
    for k in range(max_r_bins):
        mask = which == k
        if np.any(mask):
            profile[k] = corr[mask].mean()
        else:
            profile[k] = 0.0

    return profile


def clip_to_domain(pts: np.ndarray,
                   xmin: float, xmax: float,
                   ymin: float, ymax: float) -> np.ndarray:
    """Remove points outside [xmin,xmax] × [ymin,ymax]."""
    if pts.size == 0:
        return pts
    mask = (
        (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) &
        (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
    )
    return pts[mask]


def rasterize(points: np.ndarray,
              xmin: float, xmax: float,
              ymin: float, ymax: float,
              bin_size: float) -> np.ndarray:
    """
    Converts (x,y) points to a 2D count grid of shape (ny, nx), honoring arbitrary domain.
    """
    width = max(0.0, xmax - xmin)
    height = max(0.0, ymax - ymin)

    nx = int(np.ceil(width / bin_size)) if bin_size > 0 else 1
    ny = int(np.ceil(height / bin_size)) if bin_size > 0 else 1

    nx = max(1, nx)
    ny = max(1, ny)

    grid = np.zeros((ny, nx), dtype=float)
    if points.size == 0 or width == 0 or height == 0:
        return grid

    # Shift coordinates so (xmin, ymin) -> (0,0), then bin
    shifted_x = points[:, 0] - xmin
    shifted_y = points[:, 1] - ymin

    ix = np.floor(shifted_x / bin_size).astype(int)
    iy = np.floor(shifted_y / bin_size).astype(int)

    # Guard: points on max boundary should fall just inside
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    # Accumulate
    for xbin, ybin in zip(ix, iy):
        grid[ybin, xbin] += 1.0

    return grid


def generate_loop_combinations(
    x2_opts, x3_opts, x4_opts, x5_opts, x7_opts,
    plate_hours={1: range(0, 97, 4), 2: range(0, 93, 4)}
) -> pd.DataFrame:
    """
    Generate a pandas DataFrame listing all loop combinations
    of experimental settings, similar to the MATLAB nested loops.
    """
    rows = []
    for x2, x3, x4, x5, x7 in itertools.product(x2_opts, x3_opts, x4_opts, x5_opts, x7_opts):
        hours = plate_hours[x7]
        for x6 in hours:
            rows.append({
                "dose": x2,
                "ic": x3,
                "rep1": x4,
                "rep2": x5,
                "hours": x6,
                "plate": x7
            })
    return pd.DataFrame(rows)


# -----------------------------
# Discrete points -> density grid on regular lattice
# -----------------------------
def points_to_density(points: np.ndarray,
                      xmin: float, xmax: float,
                      ymin: float, ymax: float,
                      dx: float,
                      dy: float) -> tuple:
    """
    Convert discrete (x,y) points into a 2D density grid using a regular lattice.

    Returns:
        density   : (ny, nx) grid with units 'cells per unit area' (counts / (dx*dy))
        x_centers : (nx,) x-bin centers
        y_centers : (ny,) y-bin centers
    """
    width = max(0.0, xmax - xmin)
    height = max(0.0, ymax - ymin)

    nx = max(1, int(np.ceil(width / dx))) if dx > 0 else 1
    ny = max(1, int(np.ceil(height / dy))) if dy > 0 else 1

    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)

    if points.size == 0 or width == 0 or height == 0:
        H = np.zeros((ny, nx), dtype=float)
    else:
        pts = clip_to_domain(points, xmin, xmax, ymin, ymax)
        if pts.size == 0:
            H = np.zeros((ny, nx), dtype=float)
        else:
            # Note: np.histogram2d expects x first then y; bins list is [x_edges, y_edges]
            Hxy, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[x_edges, y_edges])
            H = Hxy.T  # rows=y, cols=x

    cell_area = dx * dy if dx > 0 and dy > 0 else 1.0
    density = H / cell_area

    x_centers = (x_edges[:-1] + x_edges[1:]) * 0.5
    y_centers = (y_edges[:-1] + y_edges[1:]) * 0.5

    return density, x_centers, y_centers


# -----------------------------
# New: pre-pass to compute global max density across all frames for one combo
# -----------------------------
def _compute_global_density_max(x2, x3, x4, x5, x7, hoursRange,
                                data_root: Path,
                                xmin: float, xmax: float,
                                ymin: float, ymax: float,
                                dx: float, dy: float) -> float:
    """
    For the given (x2,x3,x4,x5) combo and plate x7, scan all timepoints and return
    the maximum value of total density (parental + resistant) over the grid.
    """
    global_max = 0.0
    for x6 in hoursRange:
        suffix = f"_dose_{x2}_ic_{x3}_rep1_{x4}_rep2_{x5}_hours_{x6}_plate_{x7}.csv"
        path_green = data_root / f"color_green{suffix}"
        path_red   = data_root / f"color_red{suffix}"

        cdg = read_points_csv(path_green)
        cdr = read_points_csv(path_red)

        cdg = clip_to_domain(cdg, xmin, xmax, ymin, ymax)
        cdr = clip_to_domain(cdr, xmin, xmax, ymin, ymax)

        dens_g, _, _ = points_to_density(cdg, xmin, xmax, ymin, ymax, dx, dy)
        dens_r, _, _ = points_to_density(cdr, xmin, xmax, ymin, ymax, dx, dy)
        dens_total = dens_g + dens_r

        if dens_total.size:
            m = float(np.max(dens_total))
            if m > global_max:
                global_max = m

    # avoid degenerate 0 scale
    return global_max if global_max > 0 else 1.0


def run_density_stack(
    x2_opts,
    x3_opts,
    x4_opts,
    x5_opts,
    *,
    x7=1,                                   # plate number
    hoursRange=range(0, 97, 4),
    # Lattice spacings
    dx=10.0,
    dy=10.0,
    # Domain
    xmin=0.0, xmax=1000.0,               # x-range
    ymin=0.0, ymax=1000.0,               # y-range
    # I/O
    data_root="split_csvs",
    # Options
    return_components=True,                # also return parental/resistant stacks
    compute_vmax=False,                    # optionally compute global vmax like the GIF pass
):
    """
    For each (x2, x3, x4, x5) combination and each time in hoursRange:
      - read green/red CSV point clouds
      - clip to domain [xmin,xmax] x [ymin,ymax]
      - rasterize to densities on the (dx, dy) grid
      - sum to total density

    Returns a dict mapping (x2,x3,x4,x5,x7) -> payload where payload contains:
      - 'times'           : list[int] hours
      - 'x_centers'       : np.ndarray (Nx,)
      - 'y_centers'       : np.ndarray (Ny,)
      - 'density_total'   : np.ndarray (T, Ny, Nx)
      - (optional) 'density_parental' : np.ndarray (T, Ny, Nx)
      - (optional) 'density_resistant' : np.ndarray (T, Ny, Nx)
      - (optional) 'vmax' : float (global max across T for total density), if compute_vmax=True
    """

    data_root = Path(data_root)

    tasks = [
        (x2, x3, x4, x5)
        for x2 in x2_opts
        for x3 in x3_opts
        for x4 in x4_opts
        for x5 in x5_opts
    ]
    total_outer = len(tasks)

    out = {}
    start_time = time.time()

    for outer_idx, (x2, x3, x4, x5) in enumerate(tasks, start=1):
        total_inner = len(hoursRange)

        dens_tot_frames = []
        dens_g_frames = [] if return_components else None
        dens_r_frames = [] if return_components else None
        x_centers = None
        y_centers = None
        cdgs = {}
        cdrs = {}

        for inner_idx, x6 in enumerate(hoursRange, start=1):
            suffix = f"_dose_{x2}_ic_{x3}_rep1_{x4}_rep2_{x5}_hours_{x6}_plate_{x7}.csv"

            path_green = data_root / f"color_green{suffix}"
            path_red   = data_root / f"color_red{suffix}"

            cdg = read_points_csv(path_green)
            cdr = read_points_csv(path_red)

            cdg = clip_to_domain(cdg, xmin, xmax, ymin, ymax)
            cdgs[x6] = cdg
            cdr = clip_to_domain(cdr, xmin, xmax, ymin, ymax)
            cdrs[x6] = cdr

            dens_g, xc, yc = points_to_density(cdg, xmin, xmax, ymin, ymax, dx, dy)
            dens_r, _, _   = points_to_density(cdr, xmin, xmax, ymin, ymax, dx, dy)
            dens_total = dens_g + dens_r

            if x_centers is None:
                x_centers = xc
                y_centers = yc

            # Transpose to (Nx, Ny, 1) so later concatenate gives (Nx, Ny, Nt)
            dens_tot_frames.append(dens_total.T[..., np.newaxis])
            if return_components:
                dens_g_frames.append(dens_g.T[..., np.newaxis])
                dens_r_frames.append(dens_r.T[..., np.newaxis])

            done = ((outer_idx - 1) * total_inner) + inner_idx
            total = total_outer * total_inner
            pct = 100.0 * done / max(1, total)
            print(f"[{pct:5.1f}%] dose={x2} ic={x3} rep1={x4} rep2={x5} plate={x7} | t={x6:3d}h", end="\r")

        # Concatenate along time axis -> (Nx, Ny, Nt)
        density_total = np.concatenate(dens_tot_frames, axis=2)
        payload = {
            "times": list(hoursRange),
            "x_centers": x_centers,
            "y_centers": y_centers,
            "density_total": density_total,
            "cdgs": cdgs,
            "cdrs": cdrs,
        }

        if return_components:
            payload["density_parental"] = np.concatenate(dens_g_frames, axis=2)
            payload["density_resistant"] = np.concatenate(dens_r_frames, axis=2)

        if compute_vmax:
            payload["vmax"] = float(np.nanmax(density_total))

        out[(x2, x3, x4, x5, x7)] = payload

    print(" " * 120, end="\r")
    print(f"Built density stacks for {total_outer} combo(s) in {time.time() - start_time:.1f}s.")
    return out


class Data_experiment:
    def __init__(self, 
                x2_opt,
                x3_opt,
                x4_opt,
                x5_opt,
                *,
                x7=1,                                   # plate number
                hoursRange=range(0, 97, 4),
                # Lattice spacings
                dx=10.0,
                dy=10.0,
                # Domain
                xmin=0.0, xmax=1000.0,               # x-range
                ymin=0.0, ymax=1000.0,               # y-range
                gamma=0,
                # I/O
                data_root="split_csvs",
                # Options
                return_components=True,                # also return parental/resistant stacks
                compute_vmax=False,                    # optionally compute global vmax like the GIF pass
        ):

        outputs = run_density_stack(
            x2_opts=[x2_opt],
            x3_opts=[x3_opt],
            x4_opts=[x4_opt],
            x5_opts=[x5_opt],
            x7=x7,
            hoursRange=hoursRange,
            dx=dx,
            dy=dy,
            xmin=xmin, xmax=xmax,
            ymin=ymin, ymax=ymax,
            data_root=data_root,
            return_components=return_components,
            compute_vmax=compute_vmax
        )

        key = (x2_opt, x3_opt, x4_opt, x5_opt, x7)

        self.x2_opt = x2_opt
        self.x3_opt = x3_opt
        self.x4_opt = x4_opt
        self.x5_opt = x5_opt
        self.x7 = x7
        self.dx = dx
        self.dy = dy
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
      
        self.hoursRange = np.array(hoursRange)

        # Stacks (note: shapes are (Nx, Ny, T) after our transposes above)
        self.u_red = outputs[key]["density_resistant"] if return_components else None
        self.u_green = outputs[key]["density_parental"] if return_components else None
        self.u_total = outputs[key]["density_total"]  # shape (Nx, Ny, T)

        self.cdgs = outputs[key]["cdgs"]
        self.cdrs = outputs[key]["cdrs"]
        self.x1_orig = outputs[key]["x_centers"]  # physical coords
        self.x2_orig = outputs[key]["y_centers"]  # physical coords
        self.t = np.array(hoursRange)/24 

        # Normalize stacks by their own maxima (if desired)
        if self.u_red is not None:
            self.u_red_max = float(np.max(self.u_red)) if self.u_red.size else 0.0
            if self.u_red_max > 0:
                self.u_red = self.u_red / self.u_red_max
        else:
            self.u_red_max = None

        if self.u_green is not None:
            self.u_green_max = float(np.max(self.u_green)) if self.u_green.size else 0.0
            if self.u_green_max > 0:
                self.u_green = self.u_green / self.u_green_max
        else:
            self.u_green_max = None
                
        if self.u_total is not None:
            self.u_total_max = float(np.max(self.u_total)) if self.u_total.size else 0.0
            if self.u_total_max > 0:
                self.u_total = self.u_total / self.u_total_max
        else:
            self.u_total_max = None

        # Normalize inputs to [0,1] relative to [xmin,xmax] and [ymin,ymax]
        # (Keeps downstream code that assumes [0,1] happy)

        self.x1 = self.x1_orig/ 1000
        self.x2 = self.x2_orig/ 1000

        self.x1min = float(np.min(self.x1))
        self.x1max = float(np.max(self.x1))
        self.L1 = self.x1max - self.x1min
        self.nx1 = len(self.x1)

        self.x2min = float(np.min(self.x2))
        self.x2max = float(np.max(self.x2))
        self.L2 = self.x2max - self.x2min
        self.nx2 = len(self.x2)

        self.inputs = generate_inputs_2d(self.x1, self.x2, self.t)

        self.gamma = gamma
        self.K = 1



def generate_inputs_2d(x1, x2, t):
    """
    Generate (x1, x2, t) triplets on the full tensor grid.

    Returns
    -------
    inputs : (len(x1)*len(x2)*len(t), 3) array
    """
    X1, X2, T = np.meshgrid(x1, x2, t, indexing='ij')
    return np.column_stack([X1.ravel(), X2.ravel(), T.ravel()])


class Data_experiment_manual:
    def __init__(self, 
                x2_opt,
                x3_opt,
                x4_opt,
                x5_opt,
                *,
                x7=1,                                   # plate number
                hoursRange=range(0, 97, 4),
                # Lattice spacings
                dx=10.0,
                dy=10.0,
                # Domain
                xmin=0.0, xmax=1000.0,               # x-range
                ymin=0.0, ymax=1000.0,               # y-range
                gamma=0,
                u_red=None,
                u_green=None,
                u_total=None,
                x1=None,
                x2=None,
                t=None,
                # I/O
                # Options
                return_components=True,                # also return parental/resistant stacks
                compute_vmax=False,                    # optionally compute global vmax like the GIF pass
        ):


        key = (x2_opt, x3_opt, x4_opt, x5_opt, x7)

        self.x2_opt = x2_opt
        self.x3_opt = x3_opt
        self.x4_opt = x4_opt
        self.x5_opt = x5_opt
        self.x7 = x7
        self.dx = dx
        self.dy = dy
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
      
        self.hoursRange = np.array(hoursRange)
        self.u_red = u_red
        self.u_green = u_green
        self.u_total = u_total
        self.x1 = x1
        self.x2 = x2
        self.t = t

        # Normalize stacks by their own maxima (if desired)
        if self.u_red is not None:
            self.u_red_max = float(np.max(self.u_red)) if self.u_red.size else 0.0
            if self.u_red_max > 0:
                self.u_red = self.u_red / self.u_red_max
        else:
            self.u_red_max = None

        if self.u_green is not None:
            self.u_green_max = float(np.max(self.u_green)) if self.u_green.size else 0.0
            if self.u_green_max > 0:
                self.u_green = self.u_green / self.u_green_max
        else:
            self.u_green_max = None
                
        if self.u_total is not None:
            self.u_total_max = float(np.max(self.u_total)) if self.u_total.size else 0.0
            if self.u_total_max > 0:
                self.u_total = self.u_total / self.u_total_max
        else:
            self.u_total_max = None

        # Normalize inputs to [0,1] relative to [xmin,xmax] and [ymin,ymax]
        # (Keeps downstream code that assumes [0,1] happy)
        self.x1min = float(np.min(self.x1))
        self.x1max = float(np.max(self.x1))
        self.L1 = self.x1max - self.x1min
        self.nx1 = len(self.x1)

        self.x2min = float(np.min(self.x2))
        self.x2max = float(np.max(self.x2))
        self.L2 = self.x2max - self.x2min
        self.nx2 = len(self.x2)

        self.inputs = generate_inputs_2d(self.x1, self.x2, self.t)

        self.gamma = gamma
        self.K = 1

