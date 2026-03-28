
import itertools,sys,os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.append('../')
sys.path.append('../../')

# Add to main
from data.python.Modules.dataClass import * 
from data.python.Modules.dataClass_plotter import *
from binn.python.Modules.Models.BuildBINNs_2D import *


from helpers.utils import  (_get_species_u, build_save_path, should_skip_all, 
 save_figure, to_torch, hist_properties, hist_properties_wrapper, build_save_base)



def pde_loss_without_bc_2d(self, inputs, outputs):
    """
    inputs:  (N,3) -> [x1, x2, t]
    outputs: (N,1) -> u
    """
    x1 = inputs[:, 0:1]
    x2 = inputs[:, 1:2]
    t  = inputs[:, 2:3]

    u  = outputs.clone()
    d1 = Gradient(u, inputs, order=1)            # (N,3): [ux1, ux2, ut]
    ux1, ux2, ut = d1[:, 0:1], d1[:, 1:2], d1[:, 2:3]

    # D(u) or D(u,t)
    D = self.diffusion(u) if self.diffusion.inputs == 1 else self.diffusion(u, t)

    # ∇·(D ∇u) = ∂/∂x1(D*ux1) + ∂/∂x2(D*ux2)
    div = Gradient(D * ux1, inputs)[:, 0:1] + Gradient(D * ux2, inputs)[:, 1:2]

    LHS = ut
    if self.growth:
        G = self.growth(u) if self.growth.inputs == 1 else self.growth(u, t)
        RHS = self.D_max * div + self.G_max * G * u
    else:
        RHS = self.D_max * div
        G = None

    pde = (LHS - RHS).pow(2)

    apply_constraints(self, D, G, t, u)

    #print(torch.mean(self.D_loss), torch.mean(self.G_loss)  )
    return pde + self.D_loss + self.G_loss

def plot_eval2_with_pde_loss(
    modelWrappers_dic, dataobj,
    save_dic, save_name, base_dir="plots",
    speciesLabel="green", IC=0,
    device="cpu", num_bins=10, label="", clean=True, K=1, overwrite=False,
    colors=None, tplot=0, show_pde_maps=True, twoStepBool=0
):
    """
    Ensemble version:
      - Compute u_pred for every modelWrapper, then stack to get
        mean/min/max across the ensemble.
      - Mid-slice line plot shows mean curve with min–max shading.
      - 2x2 imshow uses mean predictions.
      - PDE loss reported as the mean of per-model PDE losses.
      - If available for all (or some) models, PDE residual map is the mean.
    """


    # Respect your existing save/overwrite helpers (as in your current code)
    target = build_save_path(save_dic, save_name, base_dir)
    out_paths = [target] if target else []
    if should_skip_all(out_paths, overwrite):
        return

    if not colors:
        colors = ['#9013FE', '#5E239D', '#B580FF', '#E5D5FF']
    grayscale_colors = ['#111111', '#444444', '#888888', '#BBBBBB', '#EEEEEE']
    ulabel = "dn" if twoStepBool else "c"

    # Reference wrapper for hist-only arrays (unchanged)
    ref_wrapper = next(iter(modelWrappers_dic.values()))
    u_val = np.array([k for (_, _, _), k in zip(ref_wrapper.x_val, ref_wrapper.y_val)])
    u_train = np.array([k for (_, _, _), k in zip(ref_wrapper.x_train, ref_wrapper.y_train)])
    plt.plot(u_train, marker='.', lw=0)
    plt.plot(u_val, marker='.', lw=0)

    # Data fields
    u = _get_species_u(dataobj, speciesLabel)
    t, x1, x2 = dataobj.t, dataobj.x1, dataobj.x2
    Nt, Nx1, Nx2 = len(t), len(x1), len(x2)

    # ---------- Histogram (same as before) ----------
    h_props = hist_properties(dataobj, speciesLabel=speciesLabel, num_bins=num_bins)
    _, bin_edges, bin_centers = h_props["hist"], h_props["bin_edges"] * K, h_props["bin_centers"] * K
    bar_width = bin_edges[1] - bin_edges[0]
    hist_train, _ = np.histogram(u_train * K, bins=num_bins)
    hist_val, _   = np.histogram(u_val   * K, bins=num_bins)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(bin_centers, hist_val,   width=bar_width, alpha=0.7, label="Validation",
           color=colors[1], edgecolor="black", linewidth=0.5)
    ax.bar(bin_centers, hist_train, width=bar_width, alpha=0.7, bottom=hist_val, label="Train",
           color=colors[0], edgecolor="black", linewidth=0.5)
    ax.set_xlabel("cell density [cells mm$^{-2}]$", fontsize=11)
    ax.set_ylabel("frequency", fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.show()

    # ---------- Ensemble predictions (u_pred) ----------
    u_pred_list = []
    pde_losses  = []
    pde_grids   = []  # collect only when reshape works

    for mw in modelWrappers_dic.values():
        model = mw.model
        model.eval()
        with torch.no_grad():
            up_flat = model(to_torch(dataobj.inputs, device)) * K
            up = up_flat.reshape(Nx1, Nx2, Nt).cpu().numpy()
        u_pred_list.append(up)

        # PDE residual (NO K scaling)
        inputs_for_pde = getattr(model, "inputs", None)
        inputs_for_pde = inputs_for_pde.to(device) if inputs_for_pde is not None else to_torch(dataobj.inputs, device)
        inputs_for_pde = inputs_for_pde.requires_grad_(True)
        outputs_for_pde = model(inputs_for_pde)
        pde_sq = pde_loss_without_bc_2d(model, inputs_for_pde, outputs_for_pde)
        pde_losses.append(pde_sq.mean().detach().cpu().item())
        try:
            pde_grids.append(pde_sq.detach().cpu().numpy().reshape(Nx1, Nx2, Nt))
        except Exception:
            # skip if shape/order incompatible
            pass

    # Stack ensemble: shape [M, Nx1, Nx2, Nt]
    U = np.stack(u_pred_list, axis=0)
    u_pred_mean = U.mean(axis=0)
    u_pred_min  = U.min(axis=0)
    u_pred_max  = U.max(axis=0)

    # PDE loss summary
    pde_loss_mean = float(np.mean(pde_losses)) if len(pde_losses) else float("nan")
    pde_loss_std  = float(np.std(pde_losses))  if len(pde_losses) else float("nan")

    # Mean PDE grid (if any collected)
    pde_grid_mean = np.mean(np.stack(pde_grids, axis=0), axis=0) if len(pde_grids) > 0 else None

    # ---------- Mid-slice line plot with min–max shading ----------
    mid = Nx1 // 2
    fig, ax1 = plt.subplots(figsize=(5, 4))

    # t=0 and t=T mean curves
    ax1.plot(x2, u_pred_mean[mid, :, 0],  "-", lw=2, alpha=0.9, color=colors[0], marker='.',
             label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(0,x)$")
    ax1.plot(x2, u_pred_mean[mid, :, -1], "-", lw=2, alpha=0.9, color=colors[1], marker='.',
             label=rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(T,x)$")

    # Min–max shading for t=0 and t=T
    ax1.fill_between(x2, u_pred_min[mid, :, 0],  u_pred_max[mid, :, 0],  alpha=0.25, color=colors[0], label="min–max @ t=0")
    ax1.fill_between(x2, u_pred_min[mid, :, -1], u_pred_max[mid, :, -1], alpha=0.25, color=colors[1], label="min–max @ t=T")

    # Truth
    ax1.plot(x2, u[mid, :, 0],   label="u truth (t=0)", marker='.', color=grayscale_colors[0], lw=1)
    ax1.plot(x2, u[mid, :, -1],  label="u truth (t=T)", marker='.', color=grayscale_colors[3], lw=1)

    ax1.set_xlabel("x [mm]", fontsize=11)
    ax1.set_ylabel("cell density [cells mm$^{-2}]$", fontsize=11)
    ax1.set_facecolor("white")
    ax1.legend(loc="lower right", fontsize=8, ncol=1)

    # MSE of mean prediction vs truth (over the whole mid-slice × time)
    mse_mean = np.mean((u_pred_mean[mid, :, :] - u[mid, :, :])**2)
    ax1.set_title(f"{label} y={x1[mid]:.1f} mm | MSE(mean)={mse_mean:.3e} | PDE loss(mean±std)={pde_loss_mean:.3e}±{pde_loss_std:.3e}")

    plt.tight_layout()
    if save_name:
        plt.savefig(save_name, dpi=100, bbox_inches="tight", facecolor="None")
    plt.show()

    # ---------- 2×2 imshow panel: use ensemble MEAN predictions ----------
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    extent = [x2.min(), x2.max(), x1.min(), x1.max()]
    vmin = min(u_pred_mean.min(), u.min())
    vmax = max(u_pred_mean.max(), u.max())

    t0 = int(np.clip(tplot, 0, Nt - 1))

    im0 = axs[0, 0].imshow(u_pred_mean[:, :, t0], extent=extent,
                           origin="lower", aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax)
    axs[0, 0].set_title(rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(t={t[t0]:.3g})$")
    axs[0, 0].set_xlabel("x [mm]"); axs[0, 0].set_ylabel("y [mm]")
    plt.colorbar(im0, ax=axs[0, 0], fraction=0.046, pad=0.04)

    im1 = axs[0, 1].imshow(u[:, :, t0], extent=extent,
                           origin="lower", aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax)
    axs[0, 1].set_title(rf"$u(t={t[t0]:.3g})$ (truth)")
    axs[0, 1].set_xlabel("x [mm]"); axs[0, 1].set_ylabel("y [mm]")
    plt.colorbar(im1, ax=axs[0, 1], fraction=0.046, pad=0.04)

    im2 = axs[1, 0].imshow(u_pred_mean[:, :, -1], extent=extent,
                           origin="lower", aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax)
    axs[1, 0].set_title(rf"$\overline{{\hat{{u}}}}_{{{ulabel}}}(t=T)$")
    axs[1, 0].set_xlabel("x [mm]"); axs[1, 0].set_ylabel("y [mm]")
    plt.colorbar(im2, ax=axs[1, 0], fraction=0.046, pad=0.04)

    im3 = axs[1, 1].imshow(u[:, :, -1], extent=extent,
                           origin="lower", aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax)
    axs[1, 1].set_title(r"$u(t=T)$ (truth)")
    axs[1, 1].set_xlabel("x [mm]"); axs[1, 1].set_ylabel("y [mm]")
    plt.colorbar(im3, ax=axs[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

    # ---------- Optional: mean PDE residual maps (if available) ----------
    if show_pde_maps and (pde_grid_mean is not None):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        vmax_pde = np.percentile(pde_grid_mean, 99.5) if np.isfinite(pde_grid_mean).all() else pde_grid_mean.max()
        vmax_pde = max(vmax_pde, 1e-12)

        imA = axs[0].imshow(pde_grid_mean[:, :, t0], extent=extent,
                            origin="lower", aspect="auto", cmap="magma",
                            vmin=0.0, vmax=vmax_pde)
        axs[0].set_title(rf"mean PDE residual$^2$ at $t={t[t0]:.3g}$")
        axs[0].set_xlabel("x [mm]"); axs[0].set_ylabel("y [mm]")
        plt.colorbar(imA, ax=axs[0], fraction=0.046, pad=0.04)

        imB = axs[1].imshow(pde_grid_mean[:, :, -1], extent=extent,
                            origin="lower", aspect="auto", cmap="magma",
                            vmin=0.0, vmax=vmax_pde)
        axs[1].set_title("mean PDE residual$^2$ at $t=T$")
        axs[1].set_xlabel("x [mm]"); axs[1].set_ylabel("y [mm]")
        plt.colorbar(imB, ax=axs[1], fraction=0.046, pad=0.04)

        plt.suptitle(f"PDE loss (mean ± std) = {pde_loss_mean:.3e} ± {pde_loss_std:.3e}")
        plt.tight_layout()
        plt.show()
    return u_pred_mean

import numpy as np
import matplotlib.pyplot as plt

# ---------- helpers ----------
def _stack_min_common_len(arrs):
    """Given a list of 1D arrays (possibly different lengths), truncate to the
    minimum length and stack to shape [M, N_min]. Skips empty/None."""
    arrs = [np.asarray(a, dtype=float) for a in arrs if a is not None and len(a) > 0]
    if not arrs:
        return None
    nmin = min(len(a) for a in arrs)
    arrs_trim = [a[:nmin] for a in arrs]
    return np.stack(arrs_trim, axis=0)  # [M, nmin]

def _mean_min_max(A, eps=1e-12, clip_pos=False):
    """Return (mean, min, max) across axis=0. If clip_pos=True, clip to eps+."""
    if clip_pos:
        A = np.clip(A, eps, None)
    return A.mean(axis=0), A.min(axis=0), A.max(axis=0)

# ============================================================
# Ensemble rough_data_pde_loss
# ============================================================
def rough_data_pde_loss(ms, grid_key=4, model_idx=0, show=True, title_ext="", save_dir2=None, save_name=None):
    """
    Ensemble version. Each m in ms can have:
      - train_data_loss_list (required in at least one m)
      - train_pde_loss_list  (required in at least one m)
      - val_data_loss_list   (optional)
      - val_pde_loss_list    (optional)

    Plots mean curves with min–max shading. Uses log-log axes.
    """
    if not isinstance(ms, (list, tuple)) or len(ms) == 0:
        raise ValueError("ms must be a non-empty list of model objects.")

    # Gather series from all models (some may not have val series)
    train_data_list = [getattr(m, "train_data_loss_list", None) for m in ms]
    train_pde_list  = [getattr(m, "train_pde_loss_list",  None) for m in ms]
    val_data_list   = [getattr(m, "val_data_loss_list",   None) for m in ms]
    val_pde_list    = [getattr(m, "val_pde_loss_list",    None) for m in ms]

    A_train_data = _stack_min_common_len(train_data_list)
    A_train_pde  = _stack_min_common_len(train_pde_list)
    A_val_data   = _stack_min_common_len(val_data_list)
    A_val_pde    = _stack_min_common_len(val_pde_list)

    if A_train_data is None:
        raise ValueError("No non-empty train_data_loss_list found in ms.")
    if A_train_pde is None:
        raise ValueError("No non-empty train_pde_loss_list found in ms.")

    # Compute aggregates
    td_mean, td_min, td_max = _mean_min_max(np.clip(A_train_data, 1e-12, None), clip_pos=False)
    tp_mean, tp_min, tp_max = _mean_min_max(np.clip(A_train_pde,  1e-12, None), clip_pos=False)

    has_val_data = A_val_data is not None
    has_val_pde  = A_val_pde  is not None
    if has_val_data:
        vd_mean, vd_min, vd_max = _mean_min_max(np.clip(A_val_data, 1e-12, None))
    if has_val_pde:
        vp_mean, vp_min, vp_max = _mean_min_max(np.clip(A_val_pde,  1e-12, None))

    # X axes
    x_td = np.arange(1, len(td_mean) + 1)
    x_tp = np.arange(1, len(tp_mean) + 1)
    if has_val_data:
        x_vd = np.arange(1, len(vd_mean) + 1)
    if has_val_pde:
        x_vp = np.arange(1, len(vp_mean) + 1)

    # --- Figure ---
    fig, (ax_data, ax_pde, ax_combined) = plt.subplots(3, 1, figsize=(8, 12), sharex=False)

    # Top: DATA losses
    ax_data.plot(x_td, td_mean, label="train_data (mean)", color='orange')
    ax_data.fill_between(x_td, td_min, td_max, color='orange', alpha=0.25, label="train_data (min–max)")
    if has_val_data:
        ax_data.plot(x_vd, vd_mean, label="val_data (mean)", color='r', alpha=0.65)
        ax_data.fill_between(x_vd, vd_min, vd_max, color='r', alpha=0.2, label="val_data (min–max)")
        title_data = "Data loss"
    else:
        title_data = "Data loss (no validation)"
    
    if title_ext:
        title_data     += " " + title_ext

    ax_data.set_xscale('log'); ax_data.set_yscale('log')
    ax_data.set_ylabel("Loss"); ax_data.grid(True, which="both", ls="--", alpha=0.3)
    ax_data.legend(); ax_data.set_title(title_data)

    # Middle: PDE losses
    ax_pde.plot(x_tp, tp_mean, label="train_pde (mean)", color='purple')
    ax_pde.fill_between(x_tp, tp_min, tp_max, color='purple', alpha=0.25, label="train_pde (min–max)")
    if has_val_pde:
        ax_pde.plot(x_vp, vp_mean, label="val_pde (mean)", color='b', alpha=0.65)
        ax_pde.fill_between(x_vp, vp_min, vp_max, color='b', alpha=0.2, label="val_pde (min–max)")
        title_pde = "PDE loss"
    else:
        title_pde = "PDE loss (no validation)"
    if title_ext:
        title_pde += " " + title_ext

    ax_pde.set_xscale('log'); ax_pde.set_yscale('log')
    ax_pde.set_xlabel("Iteration"); ax_pde.set_ylabel("Loss")
    ax_pde.grid(True, which="both", ls="--", alpha=0.3)
    ax_pde.legend(); ax_pde.set_title(title_pde)

    # Bottom: combined comparison
    use_val_combo = has_val_data and has_val_pde
    if use_val_combo:
        n_c = min(len(vd_mean), len(vp_mean))
        x_c = np.arange(1, n_c + 1)
        ax_combined.plot(x_c, vd_mean[:n_c], label="val_data (mean)", color='r')
        ax_combined.fill_between(x_c, vd_min[:n_c], vd_max[:n_c], color='r', alpha=0.2)
        ax_combined.plot(x_c, vp_mean[:n_c],  label="val_pde (mean)",  color='b')
        ax_combined.fill_between(x_c, vp_min[:n_c], vp_max[:n_c], color='b', alpha=0.2)
        title_combined = "Data vs PDE (validation, mean ± min–max)"
    else:
        n_c = min(len(td_mean), len(tp_mean))
        x_c = np.arange(1, n_c + 1)
        ax_combined.plot(x_c, td_mean[:n_c], label="train_data (mean)", color='orange')
        ax_combined.fill_between(x_c, td_min[:n_c], td_max[:n_c], color='orange', alpha=0.2)
        ax_combined.plot(x_c, tp_mean[:n_c],  label="train_pde (mean)",  color='b')
        ax_combined.fill_between(x_c, tp_min[:n_c], tp_max[:n_c], color='b', alpha=0.2)
        title_combined = "Data vs PDE (training, mean ± min–max)"

    if title_ext:
        title_combined += " " + title_ext

    ax_combined.set_xscale('log'); ax_combined.set_yscale('log')
    ax_combined.set_ylabel("Loss"); ax_combined.grid(True, which="both", ls="--", alpha=0.3)
    ax_combined.legend(); ax_combined.set_title(title_combined)

    plt.tight_layout()
    if save_dir2 and save_name:
        save_figure(fig, f"present/{save_dir2}/{save_name}", overwrite=True, dpi=100, mkdir_dir=True)
    if show:
        plt.show()

    return fig, (ax_data, ax_pde, ax_combined)

# ============================================================
# Ensemble rough_data_loss
# ============================================================
def rough_data_loss(ms, grid_key=4, model_idx=0, show=True, title_ext=""):
    """
    Ensemble version of rough_data_loss:
    Plots mean train (and val if present) loss with min–max shading.
    """
    if not isinstance(ms, (list, tuple)) or len(ms) == 0:
        raise ValueError("ms must be a non-empty list of model objects.")

    train_list = [getattr(m, "train_loss_list", None) for m in ms]
    A_train = _stack_min_common_len(train_list)
    if A_train is None:
        raise ValueError("train_loss_list is missing or empty in all models.")

    val_list = [getattr(m, "val_loss_list", None) for m in ms]
    A_val = _stack_min_common_len(val_list)

    # aggregates
    tr_mean, tr_min, tr_max = _mean_min_max(np.clip(A_train, 1e-12, None))
    has_val = A_val is not None
    if has_val:
        va_mean, va_min, va_max = _mean_min_max(np.clip(A_val, 1e-12, None))

    # x
    x_tr = np.arange(1, len(tr_mean) + 1)
    if has_val:
        x_va = np.arange(1, len(va_mean) + 1)

    # plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    ax.plot(x_tr, tr_mean, label="train_loss (mean)", color='orange', alpha=0.9)
    ax.fill_between(x_tr, tr_min, tr_max, color='orange', alpha=0.25, label="train_loss (min–max)")

    if has_val:
        ax.plot(x_va, va_mean, label="val_loss (mean)", color='r', alpha=0.6)
        ax.fill_between(x_va, va_min, va_max, color='r', alpha=0.18, label="val_loss (min–max)")

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel("Iteration"); ax.set_ylabel("Loss")
    ax.grid(True, which="both", ls="--", alpha=0.3)
    title = "Data loss." if has_val else "Data loss (no validation)."
    title += title_ext
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    if show:
        plt.show()

    return fig, ax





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
    fill=True,
    overwrite=False,
    legend_pos_D=(0.5, 0.5),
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
    fps=6,
    dpi=100,
    epochs_sf=100,
    save_dir2=None
):
    """
    Changes vs. previous:
      - x-grid is computed PER GROUP and scaled to physical units by that group's sf:
          x_vals_by_group[group_key] = (u_vals * sf * K)
      - low/high u percentile guide-lines are drawn in physical units (multiplied by sf)
      - x-axis label shows physical units: Cell density [cell/mm^2]
      - still animates ALL epochs up to the global max; missing epochs are zero-padded
    """
    import os, itertools
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    # ---- output path
    out_gif = build_save_base(save_dic, save_name, base_dir=base_dir)
    if os.path.isfile(out_gif) and not overwrite:
        print(f"File exists and overwrite=False; skipping GIF creation: {out_gif}")
        return

    # ---- groups / labels / colors
    outer_keys = list(modelWrapper_dics_nested.keys())
    if labels is None:
        labels = outer_keys[:]
    colors_D = colors_D[:len(outer_keys)]
    colors_G = colors_G[:len(outer_keys)]

    # ---- histogram percentiles (x-refs; returned in normalized u)
    h_props = hist_properties(dataobj, speciesLabel=speciesLabel, num_bins=num_bins)
    low_u, high_u = h_props["low_count"], h_props["high_count"]

    # ---- helper to get scale factor sf from a wrapper/model
    def _get_sf(wrapper, species):
        # Try common attribute names; fallback to 1.0 if absent
        mdl = wrapper.model
        if species.lower() == "red" and hasattr(mdl, "u_red_max"):
            return float(mdl.u_red_max)
        if species.lower() == "green" and hasattr(mdl, "u_green_max"):
            return float(mdl.u_green_max)
        # generic fallback (in case model stores a single max)
        if hasattr(mdl, "u_max"):
            return float(mdl.u_max)
        return 1.0

    # ---- make x-grid PER GROUP in PHYSICAL UNITS
    x_vals_by_group = {}
    sf_by_group = {}
    for gkey, group_dic in modelWrapper_dics_nested.items():
        first_wrapper = next(iter(group_dic.values()))
        u_vals_np = np.asarray(first_wrapper.model.u_vals).flatten()  # normalized u in [0,1]
        sf = _get_sf(first_wrapper, speciesLabel)                     # cells/mm^2 per 1.0 of u
        sf_by_group[gkey] = sf
        x_vals_by_group[gkey] = (u_vals_np * sf * K)                  # physical density: cell/mm^2

    # ---- utility to get global MAX epochs (not min)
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
        raise ValueError("No epochs available to animate (growth/diffusion preds missing).")

    # ---- epoch indices to animate (all epochs)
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
                    y_min = min(y_min, float(ens.min()))
                    y_max = max(y_max, float(ens.max()))
        return (y_min if np.isfinite(y_min) else 0.0,
                y_max if np.isfinite(y_max) else 1.0)

    g_ymin, g_ymax = _global_y_limits_nested(modelWrapper_dics_nested, "growth_preds")
    d_ymin, d_ymax = _global_y_limits_nested(modelWrapper_dics_nested, "diffusion_preds")
    if y_lim_G is not None: g_ymin, g_ymax = y_lim_G
    if y_lim_D is not None: d_ymin, d_ymax = y_lim_D

    # ---- figure + animation
    fig, (axG, axD) = plt.subplots(2, 1, figsize=figsize, sharex=False)

    def draw_frame(frame_idx):
        ep = epochs[frame_idx]
        axG.clear(); axD.clear()

        # ---------- Growth panel ----------
        for group_key, color_G, label in zip(outer_keys, colors_G, labels):
            group_dic = modelWrapper_dics_nested[group_key]
            xg = x_vals_by_group[group_key]           # cell/mm^2
            preds = []
            for w in group_dic.values():
                preds.append(_get_pred_or_zeros(w, "growth_preds", ep, target_len=len(xg)))
            if not preds:
                continue
            ens = np.stack(preds, axis=0)             # [runs, N_group]
            mean, vmin, vmax = ens.mean(axis=0), ens.min(axis=0), ens.max(axis=0)
            axG.plot(xg, mean, lw=2, color=color_G, linestyle='-', label=str(label))
            if fill:
                axG.fill_between(xg, vmin, vmax, alpha=0.35, color=color_G)

        # percentile guides in physical units (multiply by sf per group)
        for gkey in outer_keys:
            sf = sf_by_group[gkey]
            axG.axvline(low_u * sf * K,  color="#666666", ls="-.", lw=1)
            axG.axvline(high_u * sf * K, color="#BBBBBB", ls="--",  lw=1)

        if axis_labels:
            axG.set_ylabel(r"cell growth [days$^{-1}$]", fontsize=11)
        axG.set_facecolor("white")
        if x_lim: axG.set_xlim(x_lim)
        axG.set_ylim(g_ymin, g_ymax)
        axG.set_title(
            f"Epoch {ep*epochs_sf}/{epochs_sf*(max_epochs_all-1)} — Growth (top) & Diffusion (bottom)"
        )
        if legend_pos_G is not None:
            axG.legend(loc="lower right", bbox_to_anchor=legend_pos_G,
                       ncols=legend_ncols, fontsize=legend_fontsize)

        # ---------- Diffusion panel ----------
        for group_key, color_D, label in zip(outer_keys, colors_D, labels):
            group_dic = modelWrapper_dics_nested[group_key]
            xg = x_vals_by_group[group_key]           # cell/mm^2
            preds = []
            for w in group_dic.values():
                preds.append(_get_pred_or_zeros(w, "diffusion_preds", ep, target_len=len(xg)))
            if not preds:
                continue
            ens = np.stack(preds, axis=0)
            mean, vmin, vmax = ens.mean(axis=0), ens.min(axis=0), ens.max(axis=0)
            axD.plot(xg, mean, lw=2, color=color_D, linestyle='-', label=str(label))
            if fill:
                axD.fill_between(xg, vmin, vmax, alpha=0.35, color=color_D)

        # percentile guides in physical units for diffusion axis as well
        for gkey in outer_keys:
            sf = sf_by_group[gkey]
            axD.axvline(low_u * sf * K,  color="#666666", ls="-.", lw=1)
            axD.axvline(high_u * sf * K, color="#BBBBBB", ls="--",  lw=1)

        if axis_labels:
            axD.set_xlabel("Cell density [cell/mm^2]", fontsize=11)
            axD.set_ylabel(r"cell diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
        axD.set_facecolor("white")
        if x_lim: axD.set_xlim(x_lim)
        axD.set_ylim(d_ymin, d_ymax)
        if legend_pos_D is not None:
            axD.legend(loc="lower right", bbox_to_anchor=legend_pos_D,
                       ncols=legend_ncols, fontsize=legend_fontsize)

        fig.tight_layout()

    anim = FuncAnimation(fig, draw_frame, frames=len(epochs),
                         interval=1000//max(1, fps), blit=False)
    os.makedirs(os.path.dirname(out_gif), exist_ok=True)
    anim.save(out_gif, writer=PillowWriter(fps=fps), dpi=dpi)

    if save_dir2:

        os.makedirs(save_dir2, exist_ok=True)
        out_gif2 = os.path.join(save_dir2, save_name)
        anim.save(out_gif2, writer=PillowWriter(fps=fps), dpi=dpi)
        print(f"Also saved second copy of GIF: {out_gif2}")
    plt.close(fig)
    print(f"Saved in-sync GIF (growth+diffusion): {out_gif}")


# ==============================
# Diffusion across groups (nested)
# ==============================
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
                u_sf = sample_model.u_red_max
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max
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
            mass = hist_counts#(hist_counts / total) if total > 0 else hist_counts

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
            lbl_low  = "5% $u$-perc."  if i == 0 else None
            lbl_high = "95% $u$-perc." if i == 0 else None
            ax.axvline(low_u  * K * u_sf, color=color, ls="-.", lw=1, alpha=0.7, label=lbl_low)
            ax.axvline(high_u * K * u_sf, color=color, ls="--", lw=1, alpha=0.7, label=lbl_high)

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
        ax.set_xlabel("cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"cell diffusion [mm$^2$ days$^{-1}$]", fontsize=11)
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

            density = mass_mean_ref * sizes[j]#/ np.maximum(widths, 1e-12)

            # Scale x by K and group scale factor; scale widths likewise to preserve area
            edges_scaled  = edges_ref * K * u_sf_group
            widths_scaled = np.diff(edges_scaled)

            # ---- BAR PLOT (overlaid) ----
            # Bars are placed at left edge with 'align="edge"' so they cover each bin span.
            ax_h.bar(
                edges_scaled[:-1],
                density,
                width=widths_scaled,
                align="edge",
                alpha=0.5,             # translucent so bars can stack visually
                color=color,
                edgecolor="none",
                label=label
            )


        ax_h.set_facecolor("white")
        if axis_labels:
            ax_h.set_xlabel("cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("frequency", fontsize=11)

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
                u_sf = sample_model.u_red_max
            elif speciesLabel == "green":
                u_sf = sample_model.u_green_max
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

            # percentile vlines on G plot (per wrapper; label only once)
            low_u  = float(h_props["low_count"])
            high_u = float(h_props["high_count"])
            lbl_low  = "5% $u$-perc."  if i == 0 else None
            lbl_high = "95% $u$-perc." if i == 0 else None
            ax.axvline(low_u  * K * u_sf, color=color, ls="-.", lw=1, alpha=0.7, label=lbl_low)
            ax.axvline(high_u * K * u_sf, color=color, ls="--", lw=1, alpha=0.7, label=lbl_high)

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
        ax.set_xlabel("cell density [cells mm$^{-2}$]", fontsize=11)
        ax.set_ylabel(r"cell growth [days$^{-1}$]", fontsize=11)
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
            ax_h.set_xlabel("cell density [cells mm$^{-2}$]", fontsize=11)
            ax_h.set_ylabel("frequency", fontsize=11)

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