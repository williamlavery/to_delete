import os, sys
import itertools
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from typing import Union, Literal, Optional, Tuple
from pathlib import Path
from matplotlib.colors import Normalize


sys.path.append('../')
sys.path.append('../../')

# Add to main
from data.python.Modules.dataClass import * 
from data.python.Modules.dataClass_plotter import *
from binn.python.Modules.Models.BuildBINNs_2D import *



from helpers.utils import  (_get_species_u, build_save_path, should_skip_all, 
                             save_figure, to_torch, hist_properties, build_save_base)




def plot_eval2_midline_only(
    modelWrappers_dic, dataobj,
    save_dic=None, save_name=None, base_dir="plots",
    speciesLabel="green", IC=0,
    device="cpu", num_bins=10, label="", clean=True, K=1, overwrite=False,
    colors=None, tplot=0, show_pde_maps=True, twoStepBool=0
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
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    import os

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
    '#CCFFCC'   # very light green
]


    ulabel = "dn" if twoStepBool else "c"

    # Data
    u = _get_species_u(dataobj, speciesLabel)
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

    U = np.stack(u_pred_list, axis=0)  * dataobj.u_green_max * 10**6   # [M, Nx1, Nx2, Nt]
    u_pred_mean = U.mean(axis=0)
    u_pred_min  = U.min(axis=0)
    u_pred_max  = U.max(axis=0)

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
        label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(0,x)$"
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
        label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(T,x)$"
    )
    # Min–max band (no legend entry)
    ax1.fill_between(
        x2, u_pred_min[mid_x1, :, tT_idx], u_pred_max[mid_x1, :, tT_idx],
        alpha=0.25, color=colors[1], label="_nolegend_"
    )

    # Data (truth) curves — labelled as "data"
    line_data_0_x2, = ax1.plot(
        x2, u[mid_x1, :, t0_idx],
        marker='.', color=green_colors[2], lw=1,
        label="data (t=0)"
    )
    line_data_T_x2, = ax1.plot(
        x2, u[mid_x1, :, tT_idx],
        marker='.', color=green_colors[0], lw=1,
        label="data (t=T)"
    )

    ax1.set_xlabel("x2 [mm]", fontsize=11)
    ax1.set_ylabel("cell density [cells mm$^{-2}$]", fontsize=11)
    ax1.set_facecolor("white")

    # Legend: one row, top-left, title with fixed x1
    legend1 = ax1.legend(
        handles=[line_pred_0_x2, line_pred_T_x2, line_data_0_x2, line_data_T_x2],
        loc="upper left",
        ncol=2,
        fontsize=8,
        title=rf"$x_1 = {x1[mid_x1]:.3g}$",
        title_fontsize=8,
        framealpha=0.2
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
        label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(0,y)$"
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
        label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(T,y)$"
    )
    # Min–max band (no legend entry)
    ax2.fill_between(
        x1, u_pred_min[:, mid_x2, tT_idx], u_pred_max[:, mid_x2, tT_idx],
        alpha=0.25, color=colors[1], label="_nolegend_"
    )

    # Data (truth) curves — labelled as "data"
    line_data_0_x1, = ax2.plot(
        x1, u[:, mid_x2, t0_idx],
        marker='.', color=green_colors[2], lw=1,
        label="data (t=0)"
    )
    line_data_T_x1, = ax2.plot(
        x1, u[:, mid_x2, tT_idx],
        marker='.', color=green_colors[0], lw=1,
        label="data (t=T)"
    )

    ax2.set_xlabel("x1 [mm]", fontsize=11)
    ax2.set_ylabel("cell density [cells mm$^{-2}$]", fontsize=11)
    ax2.set_facecolor("white")

    # Legend: one row, top-left, title with fixed x2
    legend2 = ax2.legend(
        handles=[line_pred_0_x1, line_pred_T_x1, line_data_0_x1, line_data_T_x1],
        loc="upper left",
        ncol=2,
        fontsize=8,
        framealpha=0.2,
        title=rf"$x_2 = {x2[mid_x2]:.3g}$",
        title_fontsize=8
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
) -> Tuple[Path, Path]:
    """
    Create TWO PNGs at a specified time index:

      1) Heatmap of density with dashed lines at x1 = x1[ix], x2 = x2[iy].
      2) Scatter of cells (data_obj.cdgs / data_obj.cdrs) at nearest time key,
         with optional slice lines.

    Returns:
        (heatmap_png_path, scatter_png_path)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if species not in {"red", "green", "total"}:
        raise ValueError("`species` must be 'red', 'green', or 'total'.")

    u_red   = np.asarray(data_obj.u_red)   * data_obj.u_red_max   * 1e6  # (nx1, nx2, nt)
    u_green = np.asarray(data_obj.u_green) * data_obj.u_green_max * 1e6  # (nx1, nx2, nt)
    x1 = np.asarray(data_obj.x1)           # (nx1,)
    x2 = np.asarray(data_obj.x2)           # (nx2,)
    t  = np.asarray(data_obj.hoursRange, dtype=float)

    nx1, nx2, nt = u_red.shape
    if u_green.shape != (nx1, nx2, nt):
        raise ValueError("u_green must have the same shape as u_red.")
    if x1.shape != (nx1,) or x2.shape != (nx2,) or t.shape != (nt,):
        raise ValueError("x1, x2, and t must match the spatial/time dimensions of u_*.")

    # --- choose indices ---
    if t_index is None:
        k = nt - 1
    else:
        if not (-nt <= t_index < nt):
            raise IndexError(f"t_index {t_index} out of range for nt={nt}")
        k = t_index % nt

    if ix is None:
        ix = nx1 // 2
    if iy is None:
        iy = nx2 // 2

    if not (0 <= ix < nx1):
        raise IndexError(f"ix {ix} out of range for nx1={nx1}")
    if not (0 <= iy < nx2):
        raise IndexError(f"iy {iy} out of range for nx2={nx2}")

    x0 = float(x1[ix])
    y0 = float(x2[iy])
    hour_T = float(t[k])

    # ---------- grid-aligned extent (edge-based) ----------
    # assume x1, x2 are cell centres; build edges so imshow pixels match grid squares
    if nx1 > 1:
        dx1 = float((x1[-1] - x1[0]) / (nx1 - 1))
    else:
        dx1 = 1.0
    if nx2 > 1:
        dx2 = float((x2[-1] - x2[0]) / (nx2 - 1))
    else:
        dx2 = 1.0

    x1_lo = x1[0] - dx1 / 2.0
    x1_hi = x1[-1] + dx1 / 2.0
    x2_lo = x2[0] - dx2 / 2.0
    x2_hi = x2[-1] + dx2 / 2.0

    extent = [x1_lo, x1_hi, x2_lo, x2_hi]

    # grid lines at cell *edges* (minor ticks)
    x1_edges = x1_lo + np.arange(nx1 + 1) * dx1
    x2_edges = x2_lo + np.arange(nx2 + 1) * dx2

    # ---------- global scales ----------
    nanmax = np.nanmax
    vmax_red   = float(nanmax(u_red)) if u_red.size else 0.0
    vmax_grn   = float(nanmax(u_green)) if u_green.size else 0.0
    vmax_total = float(nanmax(u_red + u_green)) if (u_red.size and u_green.size) else max(vmax_red, vmax_grn)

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

    # ---------- get scatter positions from data_obj.cdgs / data_obj.cdrs ----------
    cdg = None
    cdr = None
    if hasattr(data_obj, "cdgs") and hasattr(data_obj, "cdrs"):
        cdg_keys = list(data_obj.cdgs.keys())
        if len(cdg_keys) > 0:
            keys_arr = np.asarray(cdg_keys, dtype=float)
            idx_best = int(np.argmin(np.abs(keys_arr - hour_T)))
            key_best = cdg_keys[idx_best]
            cdg = np.asarray(data_obj.cdgs[key_best]) / 1000.0
            if key_best in data_obj.cdrs:
                cdr = np.asarray(data_obj.cdrs[key_best]) / 1000.0

    extent = [data_obj.x1.min()- dx1 / 2.0, data_obj.x1.max()+ dx1 / 2.0, 
             data_obj.x2.min()- dx2 / 2.0, data_obj.x2.max()+ dx2 / 2.0]
    
    # ---------- output paths ----------
    tag = species
    heat_png = out_dir / f"density_heatmap_slice_{tag}_t{k:04d}.png"
    scatter_png = out_dir / f"positions_scatter_t{k:04d}.png"

    # ---------- 1) HEATMAP FIGURE (no scatter) ----------
    if (not heat_png.exists()) or overwrite_existing:
        norm = Normalize(vmin=0.0, vmax=hm_vmax, clip=True)

        fig_hm, ax_hm = plt.subplots(figsize=(7, 5), constrained_layout=True)

        im = ax_hm.imshow(
            hm_field(k).T,
            origin="lower",
            extent=extent,
            norm=norm,
            cmap=cmap,
        )

        # slice lines
        line_x1 = ax_hm.axvline(
            x=x0,
            linewidth=2,
            linestyle="--",
            alpha=0.85,
            label=fr"$x_1 = {x0:g}$"
        )
        line_x2 = ax_hm.axhline(
            y=y0,
            linewidth=2,
            linestyle="--",
            alpha=0.85,
            label=fr"$x_2 = {y0:g}$"
        )

        ax_hm.set_xlabel(r"$x_1$ [mm]", fontsize=11, labelpad=0)
        ax_hm.set_ylabel(r"$x_2$ [mm]", fontsize=11, labelpad=0)
        ax_hm.tick_params(labelsize=9)

        # grid lines exactly on cell edges (minor ticks)
        ax_hm.set_xticks(x1_edges, minor=True)
        ax_hm.set_yticks(x2_edges, minor=True)
        ax_hm.grid(which="minor", color="0.7", linestyle="-", linewidth=2)

        leg = ax_hm.legend(loc="upper right", fontsize=9)
        leg.get_frame().set_alpha(0.9)

        cbar = fig_hm.colorbar(im, ax=ax_hm, fraction=0.0375)
        cbar.set_label("cell density [mm$^{-2}$]", fontsize=10, labelpad=0)
        cbar.ax.tick_params(labelsize=9)

        fig_hm.savefig(heat_png, dpi=120, bbox_inches="tight")
        plt.show()
        plt.close(fig_hm)

    # ---------- 2) SCATTER FIGURE (cells only, optional slice lines) ----------
    if (not scatter_png.exists()) or overwrite_existing:
        fig_sc, ax_sc = plt.subplots(figsize=(6, 5), constrained_layout=True)

        legend_handles = []
        legend_labels = []

        # scatter parental
        if cdg is not None and cdg.size:
            scg = ax_sc.scatter(
                cdg[:, 0], cdg[:, 1],
                s=psize,
                c=col_parental,
                marker="o",
                alpha=0.9,
                edgecolors="none",
                zorder=3,
            )
            legend_handles.append(scg)
            #legend_labels.append("parental")

        # scatter resistant
        if cdr is not None and cdr.size:
            scr = ax_sc.scatter(
                cdr[:, 0], cdr[:, 1],
                s=psize,
                c=col_resistant,
                marker="o",
                alpha=0.9,
                edgecolors="none",
                zorder=3,
            )
            legend_handles.append(scr)
            legend_labels.append("resistant")

        # optional slice lines for reference
        if show_slice_lines_on_scatter:
            line_x1_s = ax_sc.axvline(
                x=x0,
                linewidth=2,
                linestyle="--",
                alpha=0.85,
            )
            line_x2_s = ax_sc.axhline(
                y=y0,
                linewidth=2,
                linestyle="--",
                alpha=0.85,
            )
            legend_handles.extend([line_x1_s, line_x2_s])
            legend_labels.extend([
                fr"$x_1 = {x0:g}$",
                fr"$x_2 = {y0:g}$",
            ])

        ax_sc.set_xlim(x1_lo, x1_hi)
        ax_sc.set_ylim(x2_lo, x2_hi)
        ax_sc.set_aspect("equal", adjustable="box")
        ax_sc.set_xlabel(r"$x_1$ [mm]", fontsize=11, labelpad=0)
        ax_sc.set_ylabel(r"$x_2$ [mm]", fontsize=11, labelpad=0)
        ax_sc.tick_params(labelsize=9)

        # same grid as heatmap, on edges
        ax_sc.set_xticks(x1_edges, minor=True)
        ax_sc.set_yticks(x2_edges, minor=True)
        ax_sc.grid(which="minor", color="0.7", linestyle="-", linewidth=0.5)

        if legend_handles:
            leg_sc = ax_sc.legend(legend_handles, legend_labels, loc="upper right", fontsize=9)
            leg_sc.get_frame().set_alpha(0.9)

        fig_sc.savefig(scatter_png, dpi=120, bbox_inches="tight")
        plt.show()
        plt.close(fig_sc)

    return heat_png, scatter_png



def plot_eval_GD_multi_epochs_gif(
    modelWrapper_dics_nested,
    dataobj,
    speciesLabel,
    colors_D,
    colors_G,
    save_dic,
    save_name,
    labels=None,
    device="cpu",
    num_bins=50,
    K=1,
    base_dir="plots",
    fill=True,                # kept in signature but not used
    overwrite=False,
    legend_pos_D=(0.5, 0.5),  # unused
    legend_pos_G=(0.5, 0.5),  # unused
    legend_ncols=1,
    legend_fontsize=10,
    linestyles=None,
    figsize=(8, 8),
    x_lim=None,
    y_lim_G=None,
    y_lim_D=None,
    axis_labels=True,
    epoch_step=1,
    fps=6,                    # unused
    dpi=100,
    epochs_sf=100,            # sampling: stored preds every `epochs_sf` training epochs
    save_dir2=None
):
    """
    Static growth & diffusion plots across epochs.

    Behaviour:
      - For each group, create its own figure for growth and its own figure for diffusion.
      - Within each figure, all stored epochs are plotted simultaneously (mean across repeats).
      - Colour scheme PER GROUP using that group's last_improved (raw training epoch):
          * Training epoch for stored index `ep` is `ep * epochs_sf`.
          * Growth   : orange scheme
          * Diffusion: green scheme

        For each group:
          - Let `E_best_raw = max(wrapper.last_improved)` over models in the group.
          - For an index `ep` with training epoch `E = ep * epochs_sf`:
                E <= E_best_raw:
                    early epochs  -> light orange/green
                    epoch closest to E_best_raw (<= E_best_raw) -> dark orange/green
                E >  E_best_raw:
                    grey (also shaded: later epochs = lighter + more transparent)

      - Legends:
          - For each group & plot, pick up to 3 evenly spaced stored epochs among the
            *coloured* ones (using indices in `epochs`) and show them in the legend.
            Labels reflect *training* epochs: ep_idx * epochs_sf.
          - If there are any grey epochs, add one additional legend entry for “post-best”.
      - X-axis is in physical density units (cell/mm^2) per group as before.
    """
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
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

    # ---- histogram percentiles (x-refs; returned in normalized u)
    h_props = hist_properties(dataobj, speciesLabel=speciesLabel, num_bins=num_bins)
    low_u, high_u = h_props["low_count"], h_props["high_count"]

    # ---- helper to get scale factor sf from a wrapper/model
    def _get_sf(wrapper, species):
        mdl = wrapper.model
        val = None
        if species.lower() == "red" and hasattr(mdl, "u_red_max"):
            val = float(mdl.u_red_max)
        elif species.lower() == "green" and hasattr(mdl, "u_green_max"):
            val = float(mdl.u_green_max)
        elif hasattr(mdl, "u_max"):
            val = float(mdl.u_max)

        print("VAL:", val)

        # Robust fallback
        if val is None or not np.isfinite(val) or val <= 0:
            val = 1.0
        return val

    # ---- make x-grid PER GROUP in PHYSICAL UNITS
    x_vals_by_group = {}
    sf_by_group = {}
    for gkey, group_dic in modelWrapper_dics_nested.items():
        first_wrapper = next(iter(group_dic.values()))
        u_vals_np = np.asarray(first_wrapper.model.u_vals).flatten()  # normalized u in [0,1]
        sf = _get_sf(first_wrapper, speciesLabel)                     # cells/mm^2 per 1.0 of u
        sf_by_group[gkey] = sf
        x_vals_by_group[gkey] = (u_vals_np * sf * K)                  # physical density: cell/mm^2

    # ---- utility to get global MAX stored epochs (not min)
    def _max_epochs_in_nested(nested, attr):
        m = 0
        for group_dic in nested.values():
            for w in group_dic.values():
                m = max(m, len(getattr(w, attr)))
        return m

    max_epochs_G = _max_epochs_in_nested(modelWrapper_dics_nested, "growth_preds")
    max_epochs_D = _max_epochs_in_nested(modelWrapper_dics_nested, "diffusion_preds")
    max_epochs_all = max(max_epochs_G, max_epochs_D)
    if max_epochs_all <= 0:
        raise ValueError("No epochs available (growth/diffusion preds missing).")

    # ---- indices into stored prediction sequences (0, 1, 2, ...) with step
    epochs = list(range(0, max_epochs_all, max(1, int(epoch_step))))
    if epochs[-1] != (max_epochs_all - 1):
        epochs.append(max_epochs_all - 1)

    # ---- helpers to fetch predictions or zeros if epoch missing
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

    # ---- precompute global y-limits across ALL epochs (zero padded)
    def _global_y_limits_nested(nested, attr):
        y_min, y_max = np.inf, -np.inf
        for ep in epochs:
            for gkey, group_dic in nested.items():
                xg = x_vals_by_group[gkey]
                preds = []
                for w in group_dic.values():
                    arr = _get_pred_or_zeros(w, attr, ep, target_len=len(xg))
                    preds.append(arr)
                if preds:
                    ens = np.stack(preds, axis=0)
                    y_min = min(y_min, float(ens.mean(axis=0).min()))
                    y_max = max(y_max, float(ens.mean(axis=0).max()))
        return (y_min if np.isfinite(y_min) else 0.0,
                y_max if np.isfinite(y_max) else 1.0)

    g_ymin, g_ymax = _global_y_limits_nested(modelWrapper_dics_nested, "growth_preds")
    d_ymin, d_ymax = _global_y_limits_nested(modelWrapper_dics_nested, "diffusion_preds")
    if y_lim_G is not None:
        g_ymin, g_ymax = y_lim_G
    if y_lim_D is not None:
        d_ymin, d_ymax = y_lim_D

    # ---- per-group last_improved in RAW TRAINING EPOCHS
    # last_improved is assumed to be a training epoch index (0..N_train)
    last_improved_raw_by_group = {}
    for gkey, group_dic in modelWrapper_dics_nested.items():
        vals = []
        for w in group_dic.values():
            if hasattr(w, "last_improved"):
                vals.append(int(w.last_improved))
        if vals:
            last_improved_raw_by_group[gkey] = max(vals)
        else:
            # fallback: treat highest training epoch as best
            last_improved_raw_by_group[gkey] = (max_epochs_all - 1) * epochs_sf

    # ---- colour helpers
    def _blend_with_white(base_color, t):
        """
        Blend base_color with white.
        t=0 -> pure white, t=1 -> base_color.
        """
        br, bg, bb, ba = to_rgba(base_color)
        r = (1 - t) * 1.0 + t * br
        g = (1 - t) * 1.0 + t * bg
        b = (1 - t) * 1.0 + t * bb
        return (r, g, b, ba)

    gray_base   = "#808080"   # base gray
    dark_orange = "#a04000"
    base_orange = "#d35400"
    dark_green  = "#006400"
    base_green  = "#2e7d32"

    def _gray_color(ep, gray_epochs):
        """
        Grey colour for epochs beyond best, shaded & transparent:
        - closest to best: darker & more opaque  (frac = 1)
        - farthest: lighter & more transparent  (frac = 0)
        """
        if not gray_epochs:
            return to_rgba(gray_base)

        gray_sorted = sorted(gray_epochs)

        # position from 0..N-1
        idx = gray_sorted.index(ep)

        if len(gray_sorted) == 1:
            # single grey epoch = treat as "closest"
            frac = 1.0
        else:
            # OLD: frac = idx / (len-1)
            # NEW: invert so closest = 1, farthest = 0
            frac = 1.0 - (idx / (len(gray_sorted) - 1))

        # t controls blend with white:
        # frac = 1 → t = 1.0 → dark
        # frac = 0 → t = 0.4 → light
        t = 0.4 + 0.6 * frac
        r, g, b, _ = _blend_with_white(gray_base, t)

        # alpha: closest = 0.9, farthest = 0.3
        alpha =  0.2 * frac

        return (r, g, b, alpha)


    def _growth_color(ep, colored_epochs, gray_epochs):
        """
        Orange scheme for growth:
        - ep in colored_epochs:
              earliest -> light orange
              best     -> dark orange
        - ep in gray_epochs:
              grey with shading
        """
        if ep in colored_epochs:
            colored_sorted = sorted(colored_epochs)
            best_ep = max(colored_sorted)
            if ep == best_ep:
                return to_rgba(dark_orange)

            idx = colored_sorted.index(ep)
            if len(colored_sorted) == 1:
                t_raw = 0.0
            else:
                t_raw = idx / (len(colored_sorted) - 1)  # 0..1
            t = 0.2 + 0.7 * t_raw  # avoid extremes
            return _blend_with_white(base_orange, t)

        if ep in gray_epochs:
            return _gray_color(ep, gray_epochs)

        # Fallback (shouldn't really happen)
        return to_rgba(gray_base)

    def _diffusion_color(ep, colored_epochs, gray_epochs):
        """
        Green scheme for diffusion:
        - ep in colored_epochs:
              earliest -> light green
              best     -> dark green
        - ep in gray_epochs:
              grey with shading
        """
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
        last_best_raw = last_improved_raw_by_group[gkey]  # training epoch

        # classify epochs using TRAINING epochs (ep_idx * epochs_sf)
        colored_epochs = [ep for ep in epochs if (ep * epochs_sf) <= last_best_raw + 1e-9]
        gray_epochs    = [ep for ep in epochs if (ep * epochs_sf) >  last_best_raw + 1e-9]

        # build output filename for this group
        out_png_growth = f"{base_root}_growth_{gkey}.png"

        if (not overwrite) and os.path.isfile(out_png_growth):
            print(f"Growth file exists and overwrite=False; skipping: {out_png_growth}")
        else:
            figG, ax = plt.subplots(figsize=figsize)

            # plot one line per epoch (mean only), colour encodes epoch
            for ep in epochs:
                group_dic = modelWrapper_dics_nested[gkey]
                preds = []
                for w in group_dic.values():
                    preds.append(_get_pred_or_zeros(w, "growth_preds", ep, target_len=len(xg)))
                if not preds:
                    continue
                ens = np.stack(preds, axis=0)
                mean = ens.mean(axis=0)

                col = _growth_color(ep, colored_epochs, gray_epochs)
                ax.plot(xg, mean, lw=2, color=col)

            # percentile guides in physical units
            ax.axvline(low_u * sf * K,  color="#666666", ls="-.", lw=1)
            ax.axvline(high_u * sf * K, color="#BBBBBB", ls="--",  lw=1)

            # title & labels
            ax.set_title(
                f"{label} — Growth vs density (epochs coloured by best epoch)",
                fontsize=10
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(g_ymin, g_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cell/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"cell growth [days$^{-1}$]", fontsize=11)

            # ------- Legend: 3 evenly spaced coloured epochs (if available) + 1 grey exemplar
            legend_handles = []

            if colored_epochs:
                colored_sorted = sorted(colored_epochs)
                n_col = len(colored_sorted)
                num_demo = min(3, n_col)
                # positions in the *index* space, evenly spaced and rounded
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
                            lw=2,
                            label=f"epoch  = {train_ep_demo}"
                        )
                    )

            # grey exemplar (if any epochs beyond best)
            if gray_epochs:
                gray_sorted = sorted(gray_epochs)
                ep_demo = gray_sorted[0]  # earliest beyond best
                train_ep_demo = ep_demo * epochs_sf
                color_demo = _gray_color(ep_demo, gray_epochs)
                legend_handles.append(
                    Line2D(
                        [0], [0],
                        color=color_demo,
                        lw=2,
                        label=f"> best (≥ epoch {train_ep_demo})"
                    )
                )

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                    frameon=False
                )

            figG.tight_layout()
            plt.show()

            os.makedirs(os.path.dirname(out_png_growth), exist_ok=True)
            figG.savefig(out_png_growth, dpi=dpi, bbox_inches="tight")
            plt.close(figG)
            print(f"Saved growth plot for {gkey}: {out_png_growth}")

            # optional second copy per group
            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_growth_2 = os.path.join(save_dir2, os.path.basename(out_png_growth))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_growth)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
                fig_copy.savefig(out_png_growth_2, dpi=dpi, bbox_inches="tight")
                plt.close(fig_copy)
                print(f"Also saved second copy of growth plot for {gkey}: {out_png_growth_2}")

    # =========================================================
    # 2) DIFFUSION: one figure per group
    # =========================================================
    for gkey, label in zip(outer_keys, labels):
        xg = x_vals_by_group[gkey]
        sf = sf_by_group[gkey]
        last_best_raw = last_improved_raw_by_group[gkey]

        colored_epochs = [ep for ep in epochs if (ep * epochs_sf) <= last_best_raw + 1e-9]
        gray_epochs    = [ep for ep in epochs if (ep * epochs_sf) >  last_best_raw + 1e-9]

        out_png_diffusion = f"{base_root}_diffusion_{gkey}.png"

        if (not overwrite) and os.path.isfile(out_png_diffusion):
            print(f"Diffusion file exists and overwrite=False; skipping: {out_png_diffusion}")
        else:
            figD, ax = plt.subplots(figsize=figsize)

            # one line per epoch (mean only), colour encodes epoch
            for ep in epochs:
                group_dic = modelWrapper_dics_nested[gkey]
                preds = []
                for w in group_dic.values():
                    preds.append(_get_pred_or_zeros(w, "diffusion_preds", ep, target_len=len(xg)))
                if not preds:
                    continue
                ens = np.stack(preds, axis=0)
                mean = ens.mean(axis=0)

                col = _diffusion_color(ep, colored_epochs, gray_epochs)
                ax.plot(xg, mean, lw=2, color=col)

            # percentile guides in physical units
            ax.axvline(low_u * sf * K,  color="#666666", ls="-.", lw=1)
            ax.axvline(high_u * sf * K, color="#BBBBBB", ls="--",  lw=1)

            ax.set_title(
                f"{label} — Diffusion vs density (epochs coloured by best epoch)",
                fontsize=10
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(d_ymin, d_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cell/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"cell diffusion [mm$^2$ days$^{-1}$]", fontsize=11)

            # ------- Legend: 3 evenly spaced coloured epochs + optional grey exemplar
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
                            lw=2,
                            label=f"epoch {ep_demo} × {epochs_sf} = {train_ep_demo}"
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
                        lw=2,
                        label=f"> best (≥ epoch {train_ep_demo})"
                    )
                )

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                    frameon=False
                )

            figD.tight_layout()

            os.makedirs(os.path.dirname(out_png_diffusion), exist_ok=True)
            figD.savefig(out_png_diffusion, dpi=dpi, bbox_inches="tight")
            plt.show()
            plt.close(figD)
            print(f"Saved diffusion plot for {gkey}: {out_png_diffusion}")

            # optional second copy per group
            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_diffusion_2 = os.path.join(save_dir2, os.path.basename(out_png_diffusion))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_diffusion)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
                fig_copy.savefig(out_png_diffusion_2, dpi=dpi, bbox_inches="tight")
                plt.close(fig_copy)
                print(f"Also saved second copy of diffusion plot for {gkey}: {out_png_diffusion_2}")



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
    legend_pos_G=(0.5, 0.5), # unused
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
    model_index=0            # which repeat/model to use within each group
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
      - Colour scheme PER GROUP using that model's last_improved (raw training epoch):
          * Training epoch for stored index `ep` is `ep * epochs_sf`.
          * Growth   : orange scheme
          * Diffusion: green scheme

        For each group:
          - Let `E_best_raw = wrapper.last_improved` (for the selected model).
          - For an index `ep` with training epoch `E = ep * epochs_sf`:
                E <= E_best_raw:
                    early epochs  -> light orange/green
                    epoch closest to E_best_raw (<= E_best_raw) -> dark orange/green
                E >  E_best_raw:
                    grey (also shaded: later epochs = lighter + more transparent)

      - Legends:
          - For each group & plot, pick up to 3 evenly spaced stored epochs among the
            *coloured* ones (using indices in `epochs`) and show them in the legend.
            Labels reflect *training* epochs: ep_idx * epochs_sf.
          - If there are any grey epochs, add one additional legend entry for “post-best”.
          - Overlay evaluated model as a black thick line “evaluated best model”.
          - Add vertical percentile reference lines (5% & 95%) to the legend.

      - X-axis is in physical density units (cells/mm^2) per group as before.
    """
    import os
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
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
            val = float(mdl.u_red_max)*1e6
        elif species.lower() == "green" and hasattr(mdl, "u_green_max"):
            val = float(mdl.u_green_max)*1e6
        elif hasattr(mdl, "u_max"):
            val = float(mdl.u_max)*1e6

        print("VAL:", val)

        # Robust fallback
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

    # ---- indices into stored prediction sequences (0, 1, 2, ...) with step
    epochs = list(range(0, max_epochs_all, max(1, int(epoch_step))))
    if epochs[-1] != (max_epochs_all - 1):
        epochs.append(max_epochs_all - 1)

    # ---- helpers to fetch predictions or zeros if epoch missing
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
        import numpy as np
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
            # fallback: treat highest training epoch as best
            last_improved_raw_by_group[gkey] = (max_epochs_all - 1) * epochs_sf

    # ---- colour helpers
    def _blend_with_white(base_color, t):
        """
        Blend base_color with white.
        t=0 -> pure white, t=1 -> base_color.
        """
        br, bg, bb, ba = to_rgba(base_color)
        r = (1 - t) * 1.0 + t * br
        g = (1 - t) * 1.0 + t * bg
        b = (1 - t) * 1.0 + t * bb
        return (r, g, b, ba)

    gray_base   = "#808080"   # base gray
    dark_orange = "#a04000"
    base_orange = "#d35400"
    dark_green  = "#006400"
    base_green  = "#2e7d32"

    def _gray_color(ep, gray_epochs):
        """
        Grey colour for epochs beyond best, shaded & transparent:
        - closest to best: darker & more opaque  (frac = 1)
        - farthest: lighter & more transparent  (frac = 0)
        """
        import numpy as np

        if not gray_epochs:
            return to_rgba(gray_base)

        gray_sorted = sorted(gray_epochs)

        # position from 0..N-1
        idx = gray_sorted.index(ep)

        if len(gray_sorted) == 1:
            # single grey epoch = treat as "closest"
            frac = 1.0
        else:
            # invert so closest = 1, farthest = 0
            frac = 1.0 - (idx / (len(gray_sorted) - 1))

        # t controls blend with white:
        # frac = 1 → t = 1.0 → dark
        # frac = 0 → t = 0.4 → light
        t = 0.4 + 0.6 * frac
        r, g, b, _ = _blend_with_white(gray_base, t)

        # alpha: closest = 0.9, farthest = 0.3
        alpha = 0.3 + 0.6 * frac

        return (r, g, b, alpha)

    def _growth_color(ep, colored_epochs, gray_epochs):
        """
        Orange scheme for growth:
        - ep in colored_epochs:
              earliest -> light orange
              best     -> dark orange
        - ep in gray_epochs:
              grey with shading
        """
        import numpy as np

        if ep in colored_epochs:
            colored_sorted = sorted(colored_epochs)
            best_ep = max(colored_sorted)
            if ep == best_ep:
                return to_rgba(dark_orange)

            idx = colored_sorted.index(ep)
            if len(colored_sorted) == 1:
                t_raw = 0.0
            else:
                t_raw = idx / (len(colored_sorted) - 1)  # 0..1
            t = 0.2 + 0.7 * t_raw  # avoid extremes
            return _blend_with_white(base_orange, t)

        if ep in gray_epochs:
            return _gray_color(ep, gray_epochs)

        return to_rgba(gray_base)

    def _diffusion_color(ep, colored_epochs, gray_epochs):
        """
        Green scheme for diffusion:
        - ep in colored_epochs:
              earliest -> light green
              best     -> dark green
        - ep in gray_epochs:
              grey with shading
        """
        import numpy as np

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
        last_best_raw = last_improved_raw_by_group[gkey]  # training epoch

        # classify epochs using TRAINING epochs (ep_idx * epochs_sf)
        colored_epochs = [ep for ep in epochs if (ep * epochs_sf) <= last_best_raw + 1e-9]
        gray_epochs    = [ep for ep in epochs if (ep * epochs_sf) >  last_best_raw + 1e-9]

        # build output filename for this group
        out_png_growth = f"{base_root}_growth_{gkey}_model{model_index}.png"

        if (not overwrite) and os.path.isfile(out_png_growth):
            print(f"Growth file exists and overwrite=False; skipping: {out_png_growth}")
        else:
            figG, ax = plt.subplots(figsize=figsize)

            # plot one line per epoch (single model), colour encodes epoch
            best_model_handle = None
            for ep in epochs:
                arr = _get_pred_or_zeros(wrapper, "growth_preds", ep, target_len=len(xg))
                col = _growth_color(ep, colored_epochs, gray_epochs)

                # lower z-order for grey (post-best) epochs
                z = 1 if ep in gray_epochs else 2

                ax.plot(xg, arr, lw=1.5, color=col, zorder=z)

            # --- evaluated "best" model curve (growth) on top of stored predictions
            sample_model = wrapper.model
            u_vals_torch = getattr(sample_model, "u_vals_torch", None)

            if u_vals_torch is not None and hasattr(sample_model, "growth"):
                sample_model.eval()
                with torch.no_grad():
                    # If there is a growth scaling factor, use it; otherwise use raw output
                    if hasattr(sample_model, "G_scale"):
                        growth_eval = sample_model.G_scale * sample_model.growth(u_vals_torch).flatten()
                    else:
                        growth_eval = sample_model.growth(u_vals_torch).flatten()

                growth_eval_np = _as_numpy(growth_eval)
                ax.plot(
                    xg,
                    growth_eval_np,
                    lw=1,
                    ls="-",
                    color="k",
                    zorder=5,          # above all stored curves
                    label="_nolegend_" # avoid automatic legend entry
                )

                best_model_handle = Line2D(
                    [0], [0],
                    lw=1,
                    ls="-",
                    color="k",
                    label="evaluated best model"
                )

            # percentile guides in physical units (no labels here; legend uses custom handles)
            ax.axvline(low_u * sf * K,  color="#1e6bb8", ls="-.", lw=1, zorder=3)
            ax.axvline(high_u * sf * K, color="#1e6bb8", ls="--",  lw=1, zorder=3)

            # title & labels
            ax.set_title(
                f"{label} — Growth vs density (single model #{model_index}, epochs coloured by best epoch)",
                fontsize=10
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(g_ymin, g_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cells/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"cell growth [days$^{-1}$]", fontsize=11)

            # ------- Legend: 3 evenly spaced coloured epochs (if available)
            #                + 1 grey exemplar (if any)
            #                + evaluated model
            #                + percentile lines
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
                            lw=1.5,
                            label=f"epoch = {train_ep_demo}"
                        )
                    )

            # grey exemplar (if any epochs beyond best)
            if gray_epochs:
                gray_sorted = sorted(gray_epochs)
                ep_demo = gray_sorted[0]  # earliest beyond best
                train_ep_demo = ep_demo * epochs_sf
                color_demo = _gray_color(ep_demo, gray_epochs)
                legend_handles.append(
                    Line2D(
                        [0], [0],
                        color=color_demo,
                        lw=1.5,
                        label=f"> best (≥ epoch {train_ep_demo})"
                    )
                )

            # evaluated best model entry
            if best_model_handle is not None:
                legend_handles.append(best_model_handle)

            # percentile entries (5% and 95%)
            perc5_handle = Line2D(
                [0], [0],
                color="#1e6bb8",
                ls="-.",
                lw=1,
                label="5 % percentile"
            )
            perc95_handle = Line2D(
                [0], [0],
                color="#1e6bb8",
                ls="--",
                lw=1,
                label="95 % percentile"
            )
            legend_handles.extend([perc5_handle, perc95_handle])

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                    frameon=False,
                    loc=legend_pos_G
                )

            figG.tight_layout()
            plt.show()

            os.makedirs(os.path.dirname(out_png_growth), exist_ok=True)
            figG.savefig(out_png_growth, dpi=dpi, bbox_inches="tight")
            plt.close(figG)
            print(f"Saved growth plot for {gkey}, model_index={model_index}: {out_png_growth}")

            # optional second copy per group
            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_growth_2 = os.path.join(save_dir2, os.path.basename(out_png_growth))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_growth)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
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
        gray_epochs    = [ep for ep in epochs if (ep * epochs_sf) >  last_best_raw + 1e-9]

        out_png_diffusion = f"{base_root}_diffusion_{gkey}_model{model_index}.png"

        if (not overwrite) and os.path.isfile(out_png_diffusion):
            print(f"Diffusion file exists and overwrite=False; skipping: {out_png_diffusion}")
        else:
            figD, ax = plt.subplots(figsize=figsize)

            # one line per epoch (single model), colour encodes epoch
            best_model_handle = None
            for ep in epochs:
                arr = _get_pred_or_zeros(wrapper, "diffusion_preds", ep, target_len=len(xg))
                col = _diffusion_color(ep, colored_epochs, gray_epochs)

                # lower z-order for grey (post-best) epochs
                z = 1 if ep in gray_epochs else 2

                ax.plot(xg, arr, lw=1.5, color=col, zorder=z)

            # --- evaluated "best" model curve (diffusion) on top of stored predictions
            sample_model = wrapper.model
            u_vals_torch = getattr(sample_model, "u_vals_torch", None)

            if u_vals_torch is not None and hasattr(sample_model, "diffusion"):
                sample_model.eval()
                with torch.no_grad():
                    # your snippet: D_scale * diffusion(u_vals_torch)
                    if hasattr(sample_model, "D_scale"):
                        diff_eval = sample_model.D_scale * sample_model.diffusion(u_vals_torch).flatten()
                    else:
                        diff_eval = sample_model.diffusion(u_vals_torch).flatten()

                diff_eval_np = _as_numpy(diff_eval)
                ax.plot(
                    xg,
                    diff_eval_np,
                    lw=1,
                    ls="-",
                    color="k",
                    zorder=5,          # above all stored curves
                    label="_nolegend_"
                )

                best_model_handle = Line2D(
                    [0], [0],
                    lw=1,
                    ls="-",
                    color="k",
                    label="evaluated best model"
                )

            # percentile guides in physical unitsbase_blue  = "#1e6bb8"
            ax.axvline(low_u * sf * K,  color="#1e6bb8", ls="-.", lw=1, zorder=3)
            ax.axvline(high_u * sf * K, color="#1e6bb8", ls="--",  lw=1, zorder=3)

            ax.set_title(
                f"{label} — Diffusion vs density (single model #{model_index}, epochs coloured by best epoch)",
                fontsize=10
            )
            ax.set_facecolor("white")
            if x_lim:
                ax.set_xlim(x_lim)
            ax.set_ylim(d_ymin, d_ymax)

            if axis_labels:
                ax.set_xlabel(r"Cell density [cells/mm$^2$]", fontsize=11)
                ax.set_ylabel(r"cell diffusion [mm$^2$ days$^{-1}$]", fontsize=11)

            # ------- Legend: 3 evenly spaced coloured epochs + optional grey exemplar
            #                + evaluated model + percentile lines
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
                            lw=1.5,
                            label=f"epoch = {train_ep_demo}"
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
                        lw=1.5,
                        label=f"> best (≥ epoch {train_ep_demo})"
                    )
                )

            # evaluated best model entry
            if best_model_handle is not None:
                legend_handles.append(best_model_handle)

            # percentile entries (5% and 95%)
            perc5_handle = Line2D(
                [0], [0],
                color="#1e6bb8",
                ls="-.",
                lw=1,
                label="5 % percentile"
            )
            perc95_handle = Line2D(
                [0], [0],
                color="#1e6bb8",
                ls="--",
                lw=1,
                label="95 % percentile"
            )
            legend_handles.extend([perc5_handle, perc95_handle])

            if legend_handles:
                ax.legend(
                    handles=legend_handles,
                    fontsize=legend_fontsize,
                    ncol=legend_ncols,
                    frameon=False,
                    loc=legend_pos_D
                )

            figD.tight_layout()

            os.makedirs(os.path.dirname(out_png_diffusion), exist_ok=True)
            figD.savefig(out_png_diffusion, dpi=dpi, bbox_inches="tight")
            plt.show()
            plt.close(figD)
            print(f"Saved diffusion plot for {gkey}, model_index={model_index}: {out_png_diffusion}")

            # optional second copy per group
            if save_dir2:
                os.makedirs(save_dir2, exist_ok=True)
                out_png_diffusion_2 = os.path.join(save_dir2, os.path.basename(out_png_diffusion))
                import matplotlib.image as mpimg
                img = mpimg.imread(out_png_diffusion)
                fig_copy, ax_copy = plt.subplots(figsize=figsize)
                ax_copy.imshow(img)
                ax_copy.axis("off")
                fig_copy.savefig(out_png_diffusion_2, dpi=dpi, bbox_inches="tight")
                plt.close(fig_copy)
                print(f"Also saved second copy of diffusion plot for {gkey}: {out_png_diffusion_2}")
