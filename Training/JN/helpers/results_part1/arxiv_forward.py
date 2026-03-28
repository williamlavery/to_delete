"""
Analysis and plotting of BINN vs forward simulation counts across different ES values.

This module provides:
  - Helper metrics for percentage differences.
  - Plotting functions for counts and differences across ES values.
  - A driver function `run_counts_and_difference_analysis` that ties everything together.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import shutil


from helpers.utils import (
    _get_species_u,
    build_save_path,
    build_save_base,
    should_skip_all,
    save_figure,
    to_torch,
    hist_properties,
    predict_u_pred
)

# ---------------------------------------------------------------------
# Plotting style / colors
# ---------------------------------------------------------------------

# Different blue/green combos for different ES values
COLORS = {
    "true": "#111111",   # solid black
}

BINN_COLORS = [
    "#1f77b4",  # classic blue
    "#4a90d9",  # medium blue
    "#76b7eb",  # light blue
    "#0b3c6d",  # dark navy blue
]

FWD_COLORS = [
    "#8c564b",  # classic medium brown
    "#a97463",  # softer warm brown
    "#c8a68c",  # light beige-brown
    "#5c4033",  # dark chocolate brown
]

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})

# ---------------------------------------------------------------------
# Metric + stats helpers
# ---------------------------------------------------------------------
def mean_percentage_difference(arr: np.ndarray, u_true: np.ndarray) -> float:
    """
    Compute mean absolute percentage difference across seeds.

    Parameters
    ----------
    arr : np.ndarray
        Shape (S, T) per-seed time series.
    u_true : np.ndarray
        Shape (T,) ground truth time series.

    Returns
    -------
    float
        Mean absolute percentage difference (in %) across all seeds.
    """
    pe_per_seed = np.mean(
        np.abs(arr - u_true) / np.maximum(u_true, 1e-12),
        axis=1,
    ) * 100.0
    return float(pe_per_seed.mean())


def summarize_pe(pe_t: np.ndarray):
    """
    Summarize per-time absolute percentage difference.

    Parameters
    ----------
    pe_t : np.ndarray
        Shape (T,) array of per-time absolute percentage differences.

    Returns
    -------
    mean_pe : float
    plus : float
        max(pe_t) - mean_pe
    minus : float
        mean_pe - min(pe_t)
    """
    mean_pe = float(pe_t.mean())
    min_pe  = float(pe_t.min())
    max_pe  = float(pe_t.max())
    plus  = max_pe - mean_pe
    minus = mean_pe - min_pe
    return mean_pe, plus, minus


# ---------------------------------------------------------------------
# Counts plot: multi-ES (one axis per ES)
# ---------------------------------------------------------------------
def plot_counts_figure(
    hoursRange: np.ndarray,
    u_true: np.ndarray,
    stats_per_es: dict,   # ES_val -> dict with binn_mean, binn_std, fwd_mean, fwd_std, pe_binn, pe_fwd
    speciesLabel: str,
    key: str,
    save_dir2: str,
):
    """
    Main figure: counts over time with uncertainty bands.
    Includes: True (black), and for each ES on its own axis:
      BINN (blue variant), Fwd Sim (brown variant).

    Parameters
    ----------
    hoursRange : np.ndarray
        Time vector (T,).
    u_true : np.ndarray
        True counts (T,).
    stats_per_es : dict
        Dictionary mapping ES value -> stats dict:
            {
                "binn_mean": (T,),
                "binn_std":  (T,),
                "fwd_mean":  (T,),
                "fwd_std":   (T,),
                "pe_binn":   (T,),
                "pe_fwd":    (T,),
            }
    speciesLabel : str
        Species label (e.g. "green" or "red").
    key : str
        Experiment key.
    save_dir2 : str
        Directory where figures will be saved (relative to "present/").
    """
    es_items = list(stats_per_es.items())
    n_es = len(es_items)

    # one row per ES, shared x
    fig, axes = plt.subplots(
        n_es, 1, figsize=(8, 4 + 3 * (n_es - 1)), sharex=True
    )
    if n_es == 1:
        axes = [axes]

    for ax, (idx, (es_val, stats)) in zip(axes, enumerate(es_items)):
        binn_mean = stats["binn_mean"]
        binn_std  = stats["binn_std"]
        fwd_mean  = stats["fwd_mean"]
        fwd_std   = stats["fwd_std"]
        pe_binn   = stats["pe_binn"]
        pe_fwd    = stats["pe_fwd"]

        binn_color = BINN_COLORS[idx % len(BINN_COLORS)]
        fwd_color  = FWD_COLORS[idx % len(FWD_COLORS)]

        # ground truth counts (solid black)
        ax.plot(
            hoursRange,
            u_true,
            marker="o",
            lw=1,
            ms=5,
            color=COLORS["true"],
            label="True",
        )

        # BINN
        ax.plot(
            hoursRange,
            binn_mean,
            lw=1.5,
            color=binn_color,
            label=f"BINN (mean) | ES={es_val}",
        )
        ax.fill_between(
            hoursRange,
            np.clip(binn_mean - binn_std, 1e-12, None),
            np.clip(binn_mean + binn_std, 1e-12, None),
            alpha=0.20,
            color=binn_color,
            linewidth=0,
        )

        # Fwd Sim (PDE stochastic seeds)
        ax.plot(
            hoursRange,
            fwd_mean,
            lw=1.5,
            color=fwd_color,
            label=f"Fwd Sim | ES={es_val}",
        )
        ax.fill_between(
            hoursRange,
            np.clip(fwd_mean - fwd_std, 1e-12, None),
            np.clip(fwd_mean + fwd_std, 1e-12, None),
            alpha=0.20,
            color=fwd_color,
            linewidth=0,
        )

        # ---- PE summaries for this ES (in the axis title) ----
        binn_mean_pe, binn_plus, binn_minus = summarize_pe(pe_binn)
        fwd_mean_pe,  fwd_plus,  fwd_minus  = summarize_pe(pe_fwd)

        title_lines = [
            f"Species counts comparison for {speciesLabel}{key}",
            (
                f"ES={es_val} | BINN Mean PD: {binn_mean_pe:.2f}% "
                f"(+{binn_plus:.2f} / -{binn_minus:.2f}), "
                f"Fwd Mean PD: {fwd_mean_pe:.2f}% "
                f"(+{fwd_plus:.2f} / -{fwd_minus:.2f})"
            ),
        ]
        print("\n".join(title_lines))
        ax.set_ylabel("Counts")
        ax.set_yscale("log")
        ax.legend()

    axes[-1].set_xlabel("Time [hours]")

    os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
    out_path = os.path.join("present", save_dir2, f"{key}_count.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()


# ---------------------------------------------------------------------
# difference plot: one column per ES, two rows (abs difference / % difference)
# ---------------------------------------------------------------------
def plot_difference_figure(
    hoursRange: np.ndarray,
    difference_stats_per_es: dict,  # ES_val -> dict with err_binn_m, err_binn_s, err_fwd_m, err_fwd_s, pe_binn, pe_fwd
    speciesLabel: str,
    key: str,
    save_dir2: str,
):
    """
    Figure layout:
        - Columns: different ES values (one axis per ES)
        - Row 0: absolute count difference over time (mean ± std where applicable)
        - Row 1: absolute percentage difference of the mean prediction over time.

    Parameters
    ----------
    hoursRange : np.ndarray
        Time vector (T,).
    difference_stats_per_es : dict
        Dictionary mapping ES value -> stats dict:
            {
                "err_binn_m": (T,),
                "err_binn_s": (T,),
                "err_fwd_m":  (T,),
                "err_fwd_s":  (T,),
                "pe_binn":    (T,),
                "pe_fwd":     (T,),
            }
    speciesLabel : str
        Species label (e.g. "green" or "red").
    key : str
        Experiment key.
    save_dir2 : str
        Directory where figures will be saved (relative to "present/").
    """
    es_items = list(difference_stats_per_es.items())
    n_es = len(es_items)

    fig, axes = plt.subplots(
        2, n_es, figsize=(4 * n_es + 2, 8), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # normalize axes shape
    if n_es == 1:
        axes = np.array(axes).reshape(2, 1)

    for idx, (es_val, stats) in enumerate(es_items):
        err_binn_m = stats["err_binn_m"]
        err_binn_s = stats["err_binn_s"]
        err_fwd_m  = stats["err_fwd_m"]
        err_fwd_s  = stats["err_fwd_s"]
        pe_binn    = stats["pe_binn"]
        pe_fwd     = stats["pe_fwd"]

        binn_color = BINN_COLORS[idx % len(BINN_COLORS)]
        fwd_color  = FWD_COLORS[idx % len(FWD_COLORS)]

        ax1 = axes[0, idx]
        ax2 = axes[1, idx]

        # ---------------- TOP: absolute difference ----------------
        # BINN abs difference
        ax1.plot(
            hoursRange,
            err_binn_m,
            lw=2,
            color=binn_color,
            label=f"BINN | ES={es_val}",
        )
        ax1.fill_between(
            hoursRange,
            np.clip(err_binn_m - err_binn_s, 1e-12, None),
            np.clip(err_binn_m + err_binn_s, 1e-12, None),
            alpha=0.20,
            color=binn_color,
            linewidth=0,
        )

        # Fwd sim abs difference (stochastic)
        ax1.plot(
            hoursRange,
            err_fwd_m,
            lw=2,
            color=fwd_color,
            label=f"Fwd Sim | ES={es_val}",
        )
        ax1.fill_between(
            hoursRange,
            np.clip(err_fwd_m - err_fwd_s, 1e-12, None),
            np.clip(err_fwd_m + err_fwd_s, 1e-12, None),
            alpha=0.20,
            color=fwd_color,
            linewidth=0,
        )

        ax1.grid(alpha=0.3)
        if idx == 0:
            ax1.set_ylabel("Absolute count difference")
        #ax1.set_title(f"ES = {es_val}")
        ax1.legend()

        # ---------------- BOTTOM: absolute percentage difference of the mean ----------------
        ax2.plot(
            hoursRange,
            pe_binn,
            lw=2,
            color=binn_color,
            label=f"BINN | ES={es_val}",
        )
        ax2.plot(
            hoursRange,
            pe_fwd,
            lw=2,
            color=fwd_color,
            label=f"Fwd Sim | ES={es_val}",
        )

        ax2.grid(alpha=0.3)
        if idx == 0:
            ax2.set_ylabel("Absolute % difference")
        ax2.set_xlabel("time (hours)")
        ax2.legend()

    print(f"Count differences for {speciesLabel}{key}")
    os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
    out_path = os.path.join("present", save_dir2, f"{key}_count_difference.png")
    plt.tight_layout()
    fig.subplots_adjust(top=0.9)
    plt.savefig(out_path, dpi=300)
    plt.show()



def run_counts_and_difference_analysis(
    keys,
    dataInfo_dict,
    dataObj_dict,
    speciesLabels,
    binn_ES_list,
    binn_models_dics_ES,
    binn_exts,
    binnSplitSeeds,
    init_type,
    save_dir,
    save_dir2,
    diff_legend_params = [(0.5,0.5), 2,10]
):
    """
    Run BINN vs forward-simulation counts and difference analysis across ES values,
    and save *separate*, same-sized plots (no grid plotting).
    """

    # single, consistent figure size for all plots
    fig_size = (6, 4)

    for key in keys:
        xmin = dataInfo_dict[key]["xmin"]
        xmax = dataInfo_dict[key]["xmax"]
        ymin = dataInfo_dict[key]["ymin"]
        ymax = dataInfo_dict[key]["ymax"]

        print("=" * 20)
        print(key)
        print("xmin, xmax:", xmin, xmax)
        print("ymin, ymax:", ymin, ymax)
        print("=" * 20)

        data_obj   = dataObj_dict[key]
        hoursRange = np.asarray(dataInfo_dict[key]["hoursRange"], dtype=float)

        # Resolve species label
        if isinstance(speciesLabels, dict):
            speciesLabel = speciesLabels[key]
        else:
            speciesLabel = speciesLabels  # assume single string for all

        # counts truth (from parental population positions)
        counts = {dkey: dval.shape[0] for dkey, dval in data_obj.cdgs.items()}
        u_true = np.array(list(counts.values()), dtype=float)

        print("True counts:", len(u_true))

        # scale factor: PDE density → counts
        area = data_obj.dx * data_obj.dy  # microns^2
        sf = area / 1e6                   # convert (cells / mm^2) to counts in the FOV

        # Loop over ES values (outermost key)
        for es_idx, es_val in enumerate(binn_ES_list):
            print(f"\n--- ES = {es_val} ---")

            # Containers per ES
            u_binn_list, u_fwd_list = [], []

            for binnSplitSeed in binnSplitSeeds:
                # BINN prediction (density in cells/mm^2)
                u_pred_seed = (
                    predict_u_pred(
                        binn_models_dics_ES[es_val][key][binnSplitSeed],
                        dataobj=data_obj,
                        device="cpu",
                    )
                    * data_obj.u_green_max
                    * 1e6
                )

                # Forward sim for this seed (density in K * cells/mm^2)
                binn_ext = binn_exts[es_val][key][binnSplitSeed].copy()
                binn_ext["binnTVsplitSeed"] = binnSplitSeed
                filename = build_save_base(
                    binn_ext,
                    f"ufwd_init{init_type}.npy",
                    base_dir="plots",
                )
                u_fwd_seed = (
                    np.load(filename)
                    * data_obj.K
                    * data_obj.u_green_max
                    * 1e6
                )

                # sum spatial dims → time series
                u_binn_t = u_pred_seed.sum(axis=(0, 1))
                u_fwd_t  = u_fwd_seed.sum(axis=(0, 1))

                u_binn_list.append(u_binn_t)
                u_fwd_list.append(u_fwd_t)

            # stack & scale: (S, T)
            u_binn_arr = np.vstack(u_binn_list) * sf
            u_fwd_arr  = np.vstack(u_fwd_list)  * sf

            # mean ± std across seeds
            binn_mean, binn_std = (
                u_binn_arr.mean(axis=0),
                u_binn_arr.std(axis=0, ddof=1),
            )
            fwd_mean, fwd_std = (
                u_fwd_arr.mean(axis=0),
                u_fwd_arr.std(axis=0, ddof=1),
            )

            # scalar metrics (just print)
            PE_binn_scalar = mean_percentage_difference(u_binn_arr, u_true)
            PE_fwd_scalar  = mean_percentage_difference(u_fwd_arr,  u_true)
            print(f"ES={es_val}: PE_binn={PE_binn_scalar:.2f}%, PE_fwd={PE_fwd_scalar:.2f}%")

            # per-seed absolute differences
            err_binn = np.abs(u_binn_arr - u_true)
            err_fwd  = np.abs(u_fwd_arr  - u_true)

            err_binn_m, err_binn_s = (
                err_binn.mean(axis=0),
                err_binn.std(axis=0, ddof=1),
            )
            err_fwd_m, err_fwd_s = (
                err_fwd.mean(axis=0),
                err_fwd.std(axis=0, ddof=1),
            )

            # absolute percentage difference (for the mean) per time point
            denom = np.maximum(u_true, 1e-12)
            pe_binn = np.abs(binn_mean - u_true) / denom * 100.0
            pe_fwd  = np.abs(fwd_mean  - u_true) / denom * 100.0

            # ==================================================================
            # 1) COUNTS PLOT (data vs BINN vs forward), single figure, fixed size
            # ==================================================================
            fig_c, ax_c = plt.subplots(figsize=fig_size)

            ax_c.plot(hoursRange, u_true, marker="o", linestyle="-", label=r"$N_{data}$", color="k", lw=1)

            ax_c.plot(hoursRange, binn_mean, linestyle="-", label="BINN (mean)", color="#1f77b4")
            ax_c.fill_between(
                hoursRange,
                binn_mean - binn_std,
                binn_mean + binn_std,
                alpha=0.3,
                label="BINN ± std"
            )
            ax_c.plot(hoursRange, fwd_mean, linestyle="--", label="forward (mean)",color="#8B4513")
            ax_c.fill_between(
                hoursRange,
                fwd_mean - fwd_std,
                fwd_mean + fwd_std,
                alpha=0.3,
                label="forward ± std"
            )

            ax_c.set_xlabel("Time [hours]")
            ax_c.set_ylabel("Cell counts")
            print(f"{key} — counts vs time (ES={es_val})")


            [diff_leg_loc, diff_leg_ncols,diff_leg_fontsize] = diff_legend_params
            ax_d1.legend(h1 + h2, l1 + l2, frameon=False, loc="best", ncols=diff_leg_ncols, fontsize=diff_leg_fontsize)

            ax_c.legend(frameon=False, ncols=diff_leg_ncols, fontsize=diff_leg_fontsize)
            ax_c.set_facecolor("white")
            fig_c.tight_layout()

            # filename for counts plot
            os.makedirs(save_dir, exist_ok=True)
            counts_fname = os.path.join(
                save_dir, f"{key}_ES{es_val}_counts.png"
            )
            fig_c.savefig(counts_fname, dpi=100, bbox_inches="tight")
            plt.show();plt.close(fig_c)
            print(f"Saved counts plot: {counts_fname}")

            # optional second copy in present/save_dir2
            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                counts_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_counts.png"
                )
                shutil.copyfile(counts_fname, counts_fname2)
                print(f"Saved counts plot copy: {counts_fname2}")

            # ==================================================================
            # 2) DIFFERENCE PLOT (absolute + percentage errors), single figure
            # ==================================================================
            fig_d, ax_d1 = plt.subplots(figsize=fig_size)

            # absolute difference
            ax_d1.errorbar(
                hoursRange, err_binn_m, yerr=err_binn_s,
                fmt="-o", capsize=3, label="|BINN - data|", color="#1f77b4", lw=0.5
            )
            ax_d1.errorbar(
                hoursRange, err_fwd_m, yerr=err_fwd_s,
                fmt="--s", capsize=3, label="|forward - data|",color="#8B4513", lw=0.5
            )
            ax_d1.set_xlabel("time [hours]")
            ax_d1.set_ylabel("absolute difference (counts)")
            ax_d1.set_facecolor("white")

            # percentage difference on secondary axis
            ax_d2 = ax_d1.twinx()
            ax_d2.plot(hoursRange, pe_binn, linestyle="", marker="o", label="BINN", color="#1f77b4", lw=0.5, alpha=0.5)
            ax_d2.plot(hoursRange, pe_fwd, linestyle="", marker="s", label="forward",color="#8B4513", lw=0.5, alpha=0.5)
            ax_d2.set_ylabel("percentage difference [%]")

            # build combined legend
            h1, l1 = ax_d1.get_legend_handles_labels()
            h2, l2 = ax_d2.get_legend_handles_labels()

            [diff_leg_loc, diff_leg_ncols,diff_leg_fontsize] = diff_legend_params
            ax_d1.legend(h1 + h2, l1 + l2, frameon=False, loc="best", ncols=diff_leg_ncols, fontsize=diff_leg_fontsize)

            print(f"{key} — difference vs time (ES={es_val})")
            fig_d.tight_layout()

            diff_fname = os.path.join(
                save_dir, f"{key}_ES{es_val}_diffs.png"
            )
            fig_d.savefig(diff_fname, dpi=100, bbox_inches="tight")
            ax_d1.grid(False);ax_d2.grid(False)
            plt.show();plt.close(fig_d)
            print(f"Saved difference plot: {diff_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                diff_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_diffs.png"
                )
                shutil.copyfile(diff_fname, diff_fname2)
                print(f"Saved difference plot copy: {diff_fname2}")

def run_counts_and_difference_analysis_SR(
    keys,
    dataInfo_dict,
    dataObj_dict,
    speciesLabels,
    binn_ES_list,
    binn_models_dics_ES,
    binn_exts,
    binnSplitSeeds,
    init_type,
    save_dir,
    save_dir2,
    diff_legend_params = [(0.5, 0.5), 2, 10],
    fig_size = (7, 5),
    save_params = {"population_size": 1000, "u_scale_type": "dimensionless", "percentiles": [5, 95]},
):
    """
    Run BINN vs forward-simulation counts and difference analysis across ES values,
    and save *separate*, same-sized plots (no grid plotting).

    Behaviour:
    - Per-key counts plot: data vs BINN vs forward vs forward-SR (if available).
    - SR files ufwd_init{init_type}_SR.npy are loaded per seed (analogous to ufwd_init{init_type}.npy).
    - Difference plots (absolute & percentage) include SR curves with error bars (SR in red).
    - Additionally, for each ES, a final "all-keys" counts plot is produced that overlays
      all keys on the same axes (data, BINN, forward, forward-SR if available).
    """


    # --- container to build final "all keys" plot for each ES ---
    # Structure: all_counts[es_val][key] = dict(...)
    all_counts = {es_val: {} for es_val in binn_ES_list}

    for key in keys:
        xmin = dataInfo_dict[key]["xmin"]
        xmax = dataInfo_dict[key]["xmax"]
        ymin = dataInfo_dict[key]["ymin"]
        ymax = dataInfo_dict[key]["ymax"]

        print("=" * 20)
        print(key)
        print("xmin, xmax:", xmin, xmax)
        print("ymin, ymax:", ymin, ymax)
        print("=" * 20)

        data_obj   = dataObj_dict[key]
        hoursRange = np.asarray(dataInfo_dict[key]["hoursRange"], dtype=float)

        # Resolve species label
        if isinstance(speciesLabels, dict):
            speciesLabel = speciesLabels[key]
        else:
            speciesLabel = speciesLabels  # assume single string for all

        # counts truth (from parental population positions)
        counts = {dkey: dval.shape[0] for dkey, dval in data_obj.cdgs.items()}
        u_true = np.array(list(counts.values()), dtype=float)

        print("True counts:", len(u_true))

        # scale factor: PDE density → counts
        area = data_obj.dx * data_obj.dy  # microns^2
        sf = area / 1e6                   # convert (cells / mm^2) to counts in the FOV

        pop = save_params.get("population_size", 1000)
        u_scale_type = save_params.get("u_scale_type", "dimensionless")
        percentiles = save_params.get("percentiles", [5, 95])


         # common legend params
        [diff_leg_loc, diff_leg_ncols, diff_leg_fontsize] = diff_legend_params

        # Loop over ES values (outermost key)
        for es_idx, es_val in enumerate(binn_ES_list):
            print(f"\n--- ES = {es_val} ---")

            # Containers per ES
            u_binn_list   = []
            u_fwd_list    = []
            u_fwd_SR_list = []  # forward-SR container

            # ----------------------------------------------------------
            # Loop over seeds: BINN, forward, and forward-SR (if files exist)
            # ----------------------------------------------------------
            for binnSplitSeed in binnSplitSeeds:
                # BINN prediction (density in cells/mm^2)
                u_pred_seed = (
                    predict_u_pred(
                        binn_models_dics_ES[es_val][key][binnSplitSeed],
                        dataobj=data_obj,
                        device="cpu",
                    )
                    * data_obj.u_green_max
                    * 1e6
                )

                # Forward sim for this seed (density in K * cells/mm^2)
                binn_ext = binn_exts[es_val][key][binnSplitSeed].copy()
                binn_ext["binnTVsplitSeed"] = binnSplitSeed

                filename = build_save_base(
                    binn_ext,
                    f"ufwd_init{init_type}.npy",
                    base_dir="plots",
                )
                u_fwd_seed = (
                    np.load(filename)
                    * data_obj.K
                    * data_obj.u_green_max
                    * 1e6
                )

                # Optional SR forward sim for this seed (analogous to u_fwd)
                sr_filename = build_save_base(
                    binn_ext,
                    f"ufwdSR_init{init_type}_pop{pop}_uscale{u_scale_type}_{percentiles}_updated_mean.npy",
                    base_dir="plots",
                )
                if os.path.exists(sr_filename):
                    u_fwd_SR_seed = (
                        np.load(sr_filename)
                        * data_obj.K
                        * data_obj.u_green_max
                        * 1e6
                    )
                else:
                    print(f"SR file missing for ES={es_val}, seed={binnSplitSeed}: {sr_filename}")
                    u_fwd_SR_seed = None

                # sum spatial dims → time series
                u_binn_t = u_pred_seed.sum(axis=(0, 1))
                u_fwd_t  = u_fwd_seed.sum(axis=(0, 1))

                u_binn_list.append(u_binn_t)
                u_fwd_list.append(u_fwd_t)

                if u_fwd_SR_seed is not None:
                    u_fwd_SR_t = u_fwd_SR_seed.sum(axis=(0, 1))
                    u_fwd_SR_list.append(u_fwd_SR_t)

            # stack & scale: (S, T)
            u_binn_arr = np.vstack(u_binn_list) * sf
            u_fwd_arr  = np.vstack(u_fwd_list)  * sf

            sr_available = len(u_fwd_SR_list) > 0
            if sr_available:
                u_fwd_SR_arr = np.vstack(u_fwd_SR_list) * sf  # (S_SR, T)
                print(f"SR available for ES={es_val} with {u_fwd_SR_arr.shape[0]} seeds.")
            else:
                print(f"No SR data available for ES={es_val} (no SR files found).")

            # mean ± std across seeds (counts)
            binn_mean, binn_std = (
                u_binn_arr.mean(axis=0),
                u_binn_arr.std(axis=0, ddof=1),
            )
            fwd_mean, fwd_std = (
                u_fwd_arr.mean(axis=0),
                u_fwd_arr.std(axis=0, ddof=1),
            )

            if sr_available:
                fwd_SR_mean, fwd_SR_std = (
                    u_fwd_SR_arr.mean(axis=0),
                    u_fwd_SR_arr.std(axis=0, ddof=1),
                )

            # scalar metrics (just print)
            PE_binn_scalar = mean_percentage_difference(u_binn_arr, u_true)
            PE_fwd_scalar  = mean_percentage_difference(u_fwd_arr,  u_true)
            print(f"ES={es_val}: PE_binn={PE_binn_scalar:.2f}%, PE_fwd={PE_fwd_scalar:.2f}%")

            if sr_available:
                PE_fwd_SR_scalar = mean_percentage_difference(u_fwd_SR_arr, u_true)
                print(f"ES={es_val}: PE_forward_SR={PE_fwd_SR_scalar:.2f}%")

            # per-seed absolute differences
            err_binn = np.abs(u_binn_arr - u_true)
            err_fwd  = np.abs(u_fwd_arr  - u_true)

            err_binn_m, err_binn_s = (
                err_binn.mean(axis=0),
                err_binn.std(axis=0, ddof=1),
            )
            err_fwd_m, err_fwd_s = (
                err_fwd.mean(axis=0),
                err_fwd.std(axis=0, ddof=1),
            )

            if sr_available:
                err_fwd_SR = np.abs(u_fwd_SR_arr - u_true)
                err_fwd_SR_m, err_fwd_SR_s = (
                    err_fwd_SR.mean(axis=0),
                    err_fwd_SR.std(axis=0, ddof=1),
                )

            # per-seed percentage differences
            denom = np.maximum(u_true, 1e-12)  # (T,)
            pe_binn_arr = np.abs(u_binn_arr - u_true) / denom * 100.0  # (S,T)
            pe_fwd_arr  = np.abs(u_fwd_arr  - u_true) / denom * 100.0

            pe_binn_m, pe_binn_s = (
                pe_binn_arr.mean(axis=0),
                pe_binn_arr.std(axis=0, ddof=1),
            )
            pe_fwd_m, pe_fwd_s = (
                pe_fwd_arr.mean(axis=0),
                pe_fwd_arr.std(axis=0, ddof=1),
            )

            if sr_available:
                pe_fwd_SR_arr = np.abs(u_fwd_SR_arr - u_true) / denom * 100.0
                pe_fwd_SR_m, pe_fwd_SR_s = (
                    pe_fwd_SR_arr.mean(axis=0),
                    pe_fwd_SR_arr.std(axis=0, ddof=1),
                )

            # ==============================================================
            # 1) COUNTS PLOT (data vs BINN vs forward vs forward-SR), single figure
            # ==============================================================

            fig_c, ax_c = plt.subplots(figsize=fig_size)

            # data
            ax_c.plot(
                hoursRange, u_true,
                marker="o", linestyle="-", color="k",
                label=r"$N_{data}$", lw=1.0
            )

            # BINN (thicker)
            ax_c.plot(
                hoursRange, binn_mean,
                linestyle="-",
                label="$N_u$",
                color="#1f77b4",
                lw=1.5,
            )
            ax_c.fill_between(
                hoursRange,
                binn_mean - binn_std,
                binn_mean + binn_std,
                alpha=0.3,
                #label="BINN ± std",
                color="#1f77b4"
            )


            # forward-SR in RED (also a bit thicker)
            if sr_available:
                ax_c.plot(
                    hoursRange, fwd_SR_mean,
                    linestyle="-.",
                    color="red",
                    lw=1.5,
                    label=r"$N_{SR}$",
                )
                ax_c.fill_between(
                    hoursRange,
                    fwd_SR_mean - fwd_SR_std,
                    fwd_SR_mean + fwd_SR_std,
                    alpha=0.25,
                    color="red",
                    #label="forward SR ± std"
                )
                
            # forward (thicker)
            ax_c.plot(
                hoursRange, fwd_mean,
                linestyle="--",
                label=r"$N_{fwd}$",
                color="#8B4513",
                lw=1.5,
            )
            ax_c.fill_between(
                hoursRange,
                fwd_mean - fwd_std,
                fwd_mean + fwd_std,
                alpha=0.3,
               # label="forward ± std",
                color="#CD853F"
            )

            ax_c.set_xlabel("Time [hours]")
            ax_c.set_ylabel("Cell counts")
            print(f"{key} — counts vs time (ES={es_val})")
            leg = ax_c.legend(frameon=False,
                            ncols=diff_leg_ncols,
                            fontsize=diff_leg_fontsize)
            leg.set_zorder(10)
            ax_c.set_facecolor("white")
            fig_c.tight_layout()

            # filename for counts plot
            os.makedirs(save_dir, exist_ok=True)
            counts_fname = os.path.join(
                save_dir, f"{key}_ES{es_val}_counts.png"
            )
            fig_c.savefig(counts_fname, dpi=100, bbox_inches="tight")
            plt.show(); plt.close(fig_c)
            print(f"Saved counts plot: {counts_fname}")

            # optional second copy in present/save_dir2
            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                counts_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_counts.png"
                )
                shutil.copyfile(counts_fname, counts_fname2)
                print(f"Saved counts plot copy: {counts_fname2}")

            # --------------------------------------------------------------
            # Store for FINAL all-keys counts plot (data/BINN/fwd + fwd_SR if available)
            # --------------------------------------------------------------
            d = {
                "hoursRange": hoursRange.copy(),
                "u_true": u_true.copy(),
                "binn_mean": binn_mean.copy(),
                "fwd_mean": fwd_mean.copy(),
            }
            if sr_available:
                d["fwd_SR_mean"] = fwd_SR_mean.copy()

            all_counts.setdefault(es_val, {})
            all_counts[es_val][key] = d


            # ==============================================================
            # 2a) DIFFERENCE PLOT — ABSOLUTE DIFFERENCE, single figure
            # ==============================================================

            fig_da, ax_da = plt.subplots(figsize=fig_size)

            ax_da.errorbar(
                hoursRange, err_binn_m, yerr=err_binn_s,
                fmt="-o", capsize=3,
                label="|BINN - data|",
                color="#1f77b4",
                lw=1.0,   # thicker
            )
            ax_da.errorbar(
                hoursRange, err_fwd_m, yerr=err_fwd_s,
                fmt="--s", capsize=3,
                label="|forward - data|",
                color="#8B4513",
                lw=1.0,   # thicker
            )
            if sr_available:
                ax_da.errorbar(
                    hoursRange, err_fwd_SR_m, yerr=err_fwd_SR_s,
                    fmt="-.^", capsize=3,
                    label="|forward SR - data|",
                    color="red",
                    lw=1.0,
                )

            ax_da.set_xlabel("time [hours]")
            ax_da.set_ylabel("absolute difference (counts)")
            ax_da.set_facecolor("white")

            leg = ax_da.legend(
                frameon=False,
                loc="best",
                #bbox_to_anchor=diff_leg_loc,
                ncols=diff_leg_ncols,
                fontsize=diff_leg_fontsize
            )
            leg.set_zorder(10)

            print(f"{key} — absolute difference vs time (ES={es_val})")
            fig_da.tight_layout()

            diff_abs_fname = os.path.join(
                save_dir, f"{key}_ES{es_val}_diffs_abs.png"
            )
            fig_da.savefig(diff_abs_fname, dpi=100, bbox_inches="tight")
            ax_da.grid(False)
            plt.show(); plt.close(fig_da)
            print(f"Saved absolute difference plot: {diff_abs_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                diff_abs_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_diffs_abs.png"
                )
                shutil.copyfile(diff_abs_fname, diff_abs_fname2)
                print(f"Saved absolute difference plot copy: {diff_abs_fname2}")

            # ==============================================================
            # 2b) DIFFERENCE PLOT — PERCENTAGE DIFFERENCE (with error bars)
            # ==============================================================

            fig_dp, ax_dp = plt.subplots(figsize=fig_size)

            ax_dp.errorbar(
                hoursRange, pe_binn_m, yerr=pe_binn_s,
                fmt="-o", capsize=3,
                label="BINN",
                color="#1f77b4",
                lw=1.0,   # thicker
            )
            ax_dp.errorbar(
                hoursRange, pe_fwd_m, yerr=pe_fwd_s,
                fmt="--s", capsize=3,
                label="forward",
                color="#8B4513",
                lw=1.0,   # thicker
            )
            if sr_available:
                ax_dp.errorbar(
                    hoursRange, pe_fwd_SR_m, yerr=pe_fwd_SR_s,
                    fmt="-.^", capsize=3,
                    label="forward SR",
                    color="red",
                    lw=1.0,
                )

            ax_dp.set_xlabel("time [hours]")
            ax_dp.set_ylabel("percentage difference [%]")
            ax_dp.set_facecolor("white")

            leg =ax_dp.legend(
                frameon=False,
                loc="best",
                #bbox_to_anchor=diff_leg_loc,
                ncols=diff_leg_ncols,
                fontsize=diff_leg_fontsize
            )

            leg.set_zorder(10)

            print(f"{key} — percentage difference vs time (ES={es_val})")
            fig_dp.tight_layout()

            diff_pct_fname = os.path.join(
                save_dir, f"{key}_ES{es_val}_diffs_pct.png"
            )
            fig_dp.savefig(diff_pct_fname, dpi=100, bbox_inches="tight")
            ax_dp.grid(False)
            plt.show(); plt.close(fig_dp)
            print(f"Saved percentage difference plot: {diff_pct_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                diff_pct_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_diffs_pct.png"
                )
                shutil.copyfile(diff_pct_fname, diff_pct_fname2)
                print(f"Saved percentage difference plot copy: {diff_pct_fname2}")

    # ======================================================================
    # FINAL PLOTS: COUNTS ACROSS KEYS (for each ES), ALL ON SAME AXIS
    # ======================================================================

    # Use same colour scheme as the per-key plots:
    # data = black, BINN = blue, forward = brown, forward SR = red
    color_data   = "k"
    color_binn   = "#1f77b4"
    color_fwd    = "#8B4513"
    color_fwd_SR = "red"

    for es_val in binn_ES_list:
        if es_val not in all_counts:
            continue

        fig_all, ax_all = plt.subplots(figsize=fig_size)

        # For the legend, we only need one handle per method
        legend_handles = {}
        legend_labels  = {}

        for k_idx, key in enumerate(keys):
            if key not in all_counts[es_val]:
                continue

            dct = all_counts[es_val][key]
            t   = dct["hoursRange"]

            # Different keys: vary transparency but keep method colours fixed
            #if len(keys) > 1:
             #   alpha = 0.4 + 0.5 * (k_idx / max(len(keys) - 1, 1))
            #else:
             #   alpha = 0.9
            alpha = 1

            # data
            h_data, = ax_all.plot(
                t, dct["u_true"],
                marker="o", linestyle="-",
                markersize = 3,
                color=color_data,
                alpha=alpha,
                lw=1,
            )
            # BINN (thicker)
            h_binn, = ax_all.plot(
                t, dct["binn_mean"],
                linestyle="-",
                color=color_binn,
                alpha=alpha,
                lw=1,
            )
            # forward (thicker)
            h_fwd, = ax_all.plot(
                t, dct["fwd_mean"],
                linestyle="--",
                color=color_fwd,
                alpha=alpha,
                lw=1,
            )

            # forward SR, if stored for this key/ES
            h_fwd_SR = None
            if "fwd_SR_mean" in dct:
                h_fwd_SR, = ax_all.plot(
                    t, dct["fwd_SR_mean"],
                    linestyle="-.",
                    color=color_fwd_SR,
                    alpha=alpha,
                    lw=1,
                )

            # Store one handle per method for the legend
            if "data" not in legend_handles:
                legend_handles["data"] = h_data
                legend_labels["data"]  = r"$N_{data}$"
            if "BINN" not in legend_handles:
                legend_handles["BINN"] = h_binn
                legend_labels["BINN"]  = r"$N_{u}$"
            if "forward" not in legend_handles:
                legend_handles["forward"] = h_fwd
                legend_labels["forward"]  = r"$N_{fwd}$"
            if h_fwd_SR is not None and "forward SR" not in legend_handles:
                legend_handles["forward SR"] = h_fwd_SR
                legend_labels["forward SR"]  = r"$N_{SR}$"

            # --------------------------------------------------------------
            # Add per-key label near the LAST TIME POINT
            # --------------------------------------------------------------
            x_last = t[-1]
            y_last = dct["u_true"][-1]

            key_split = key.split('_')

            ax_all.text(
                x_last - 5.25,  # slight right shift
                y_last,
                f"Rep {k_idx}", #f"({key_split[0]}, {key_split[1]})",
                fontsize=10,
                ha="left",
                va="center",
                color="black",
                alpha=1,
            )

        ax_all.set_xlabel("Time [hours]")
        ax_all.set_ylabel("Cell counts")
        #ax_all.set_title(f"Counts vs time across keys (ES={es_val})")
        ax_all.set_facecolor("white")

        # Legend: methods only, in a fixed order if present
        order = ["data", "BINN", "forward", "forward SR"]
        handles = [legend_handles[m] for m in order if m in legend_handles]
        labels  = [legend_labels[m]  for m in order if m in legend_labels]

        ax_all.legend(
            handles,
            labels,
            frameon=False,
            fontsize=diff_leg_fontsize,
            ncol=diff_leg_ncols,
        )

        fig_all.tight_layout()

        os.makedirs(save_dir, exist_ok=True)
        all_counts_fname = os.path.join(
            save_dir, f"ALLKEYS_ES{es_val}_counts.png"
        )
        fig_all.savefig(all_counts_fname, dpi=100, bbox_inches="tight")
        plt.show(); plt.close(fig_all)
        print(f"Saved all-keys counts plot: {all_counts_fname}")

        if save_dir2 is not None:
            os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
            all_counts_fname2 = os.path.join(
                "present", save_dir2, f"ALLKEYS_ES{es_val}_counts.png"
            )
            shutil.copyfile(all_counts_fname, all_counts_fname2)
            print(f"Saved all-keys counts plot copy: {all_counts_fname2}")



def run_counts_and_difference_analysis_SR(
    keys,
    dataInfo_dict,
    dataObj_dict,
    speciesLabels,
    binn_ES_list,
    binn_models_dics_ES,
    binn_exts,
    binnSplitSeeds,
    init_type,
    save_dir,
    save_dir2,
    diff_legend_params=[(0.5, 0.5), 2, 10],
    fig_size=(7, 5),
    save_params={"population_size": 1000, "u_scale_type": "dimensionless", "percentiles": [5, 95]},
):
    """
    Run BINN vs forward-simulation counts and difference analysis across ES values,
    and save separate, same-sized plots (no grid plotting).

    Behaviour:
    - Per-key counts plot: data vs BINN vs forward vs forward-SR (if available).
    - SR files ufwdSR_init{init_type}_pop{pop}_uscale{u_scale_type}_{percentiles}.npy
      are loaded per seed when available.
    - Difference plots (absolute & percentage) include SR curves with error bars (SR in red).
    - For each ES, a final "all-keys" counts plot is produced that overlays all keys on the
      same axes (data, BINN, forward, forward-SR if available).
    - In the ALLKEYS plot, BINN / forward / forward-SR are shown as mean curves with shaded
      fill bands spanning the seed range (min to max).
    """

    # --- container to build final "all keys" plot for each ES ---
    # Structure: all_counts[es_val][key] = dict(...)
    all_counts = {es_val: {} for es_val in binn_ES_list}

    for key in keys:
        xmin = dataInfo_dict[key]["xmin"]
        xmax = dataInfo_dict[key]["xmax"]
        ymin = dataInfo_dict[key]["ymin"]
        ymax = dataInfo_dict[key]["ymax"]

        print("=" * 20)
        print(key)
        print("xmin, xmax:", xmin, xmax)
        print("ymin, ymax:", ymin, ymax)
        print("=" * 20)

        data_obj = dataObj_dict[key]
        hoursRange = np.asarray(dataInfo_dict[key]["hoursRange"], dtype=float)

        # Resolve species label
        if isinstance(speciesLabels, dict):
            speciesLabel = speciesLabels[key]
        else:
            speciesLabel = speciesLabels  # assume single string for all

        # counts truth (from parental population positions)
        counts = {dkey: dval.shape[0] for dkey, dval in data_obj.cdgs.items()}
        u_true = np.array(list(counts.values()), dtype=float)

        print("True counts:", len(u_true))

        # scale factor: PDE density → counts
        area = data_obj.dx * data_obj.dy  # microns^2
        sf = area / 1e6                   # convert (cells / mm^2) to counts in the FOV

        pop = save_params.get("population_size", 100)
        u_scale_type = save_params.get("u_scale_type", "dimensionless")
        percentiles = save_params.get("percentiles", [5, 95])
        niter = save_params.get("niter", 10)

        # common legend params
        [diff_leg_loc, diff_leg_ncols, diff_leg_fontsize] = diff_legend_params

        # Loop over ES values (outermost key)
        for es_idx, es_val in enumerate(binn_ES_list):
            print(f"\n--- ES = {es_val} ---")

            # Containers per ES
            u_binn_list = []
            u_fwd_list = []
            u_fwd_SR_list = []

            # ----------------------------------------------------------
            # Loop over seeds: BINN, forward, and forward-SR (if files exist)
            # ----------------------------------------------------------
            for binnSplitSeed in binnSplitSeeds:
                # BINN prediction (density in cells/mm^2)
                u_pred_seed = (
                    predict_u_pred(
                        binn_models_dics_ES[es_val][key][binnSplitSeed],
                        dataobj=data_obj,
                        device="cpu",
                    )
                    * data_obj.u_green_max
                    * 1e6
                )

                # Forward sim for this seed (density in K * cells/mm^2)
                binn_ext = binn_exts[es_val][key][binnSplitSeed].copy()
                binn_ext["binnTVsplitSeed"] = binnSplitSeed

                filename = build_save_base(
                    binn_ext,
                    f"ufwd_init{init_type}.npy",
                    base_dir="plots",
                )
                u_fwd_seed = (
                    np.load(filename)
                    * data_obj.K
                    * data_obj.u_green_max
                    * 1e6
                )

                # Optional SR forward sim for this seed
                sr_filename = build_save_base(
                    binn_ext,
                    f"ufwdSR_init{init_type}_pop{pop}_niter{niter}_uscale{u_scale_type}_{percentiles}_updated.npy",
                    base_dir="plots",
                )
                if os.path.exists(sr_filename):
                    u_fwd_SR_seed = (
                        np.load(sr_filename)
                        * data_obj.K
                        * data_obj.u_green_max
                        * 1e6
                    )
                else:
                    print(f"SR file missing for ES={es_val}, seed={binnSplitSeed}: {sr_filename}")
                    u_fwd_SR_seed = None

                # sum spatial dims → time series
                u_binn_t = u_pred_seed.sum(axis=(0, 1))
                u_fwd_t = u_fwd_seed.sum(axis=(0, 1))

                u_binn_list.append(u_binn_t)
                u_fwd_list.append(u_fwd_t)

                if u_fwd_SR_seed is not None:
                    u_fwd_SR_t = u_fwd_SR_seed.sum(axis=(0, 1))
                    u_fwd_SR_list.append(u_fwd_SR_t)

            # stack & scale: (S, T)
            u_binn_arr = np.vstack(u_binn_list) * sf
            u_fwd_arr = np.vstack(u_fwd_list) * sf

            sr_available = len(u_fwd_SR_list) > 0
            if sr_available:
                u_fwd_SR_arr = np.vstack(u_fwd_SR_list) * sf
                print(f"SR available for ES={es_val} with {u_fwd_SR_arr.shape[0]} seeds.")
            else:
                print(f"No SR data available for ES={es_val} (no SR files found).")

            # mean ± std across seeds (counts)
            binn_mean, binn_std = (
                u_binn_arr.mean(axis=0),
                u_binn_arr.std(axis=0, ddof=1),
            )
            fwd_mean, fwd_std = (
                u_fwd_arr.mean(axis=0),
                u_fwd_arr.std(axis=0, ddof=1),
            )

            if sr_available:
                fwd_SR_mean, fwd_SR_std = (
                    u_fwd_SR_arr.mean(axis=0),
                    u_fwd_SR_arr.std(axis=0, ddof=1),
                )

            # scalar metrics (just print)
            PE_binn_scalar = mean_percentage_difference(u_binn_arr, u_true)
            PE_fwd_scalar = mean_percentage_difference(u_fwd_arr, u_true)
            print(f"ES={es_val}: PE_binn={PE_binn_scalar:.2f}%, PE_fwd={PE_fwd_scalar:.2f}%")

            if sr_available:
                PE_fwd_SR_scalar = mean_percentage_difference(u_fwd_SR_arr, u_true)
                print(f"ES={es_val}: PE_forward_SR={PE_fwd_SR_scalar:.2f}%")

            # per-seed absolute differences
            err_binn = np.abs(u_binn_arr - u_true)
            err_fwd = np.abs(u_fwd_arr - u_true)

            err_binn_m, err_binn_s = (
                err_binn.mean(axis=0),
                err_binn.std(axis=0, ddof=1),
            )
            err_fwd_m, err_fwd_s = (
                err_fwd.mean(axis=0),
                err_fwd.std(axis=0, ddof=1),
            )

            if sr_available:
                err_fwd_SR = np.abs(u_fwd_SR_arr - u_true)
                err_fwd_SR_m, err_fwd_SR_s = (
                    err_fwd_SR.mean(axis=0),
                    err_fwd_SR.std(axis=0, ddof=1),
                )

            # per-seed percentage differences
            denom = np.maximum(u_true, 1e-12)
            pe_binn_arr = np.abs(u_binn_arr - u_true) / denom * 100.0
            pe_fwd_arr = np.abs(u_fwd_arr - u_true) / denom * 100.0

            pe_binn_m, pe_binn_s = (
                pe_binn_arr.mean(axis=0),
                pe_binn_arr.std(axis=0, ddof=1),
            )
            pe_fwd_m, pe_fwd_s = (
                pe_fwd_arr.mean(axis=0),
                pe_fwd_arr.std(axis=0, ddof=1),
            )

            if sr_available:
                pe_fwd_SR_arr = np.abs(u_fwd_SR_arr - u_true) / denom * 100.0
                pe_fwd_SR_m, pe_fwd_SR_s = (
                    pe_fwd_SR_arr.mean(axis=0),
                    pe_fwd_SR_arr.std(axis=0, ddof=1),
                )

            # ==============================================================
            # 1) COUNTS PLOT (data vs BINN vs forward vs forward-SR), single figure
            # ==============================================================

            fig_c, ax_c = plt.subplots(figsize=fig_size)

            # data
            ax_c.plot(
                hoursRange,
                u_true,
                marker="o",
                linestyle="-",
                color="k",
                label=r"$N_{data}$",
                lw=1.0,
            )

            # BINN
            ax_c.plot(
                hoursRange,
                binn_mean,
                linestyle="-",
                label=r"$N_u$",
                color="#1f77b4",
                lw=1.5,
            )
            ax_c.fill_between(
                hoursRange,
                binn_mean - binn_std,
                binn_mean + binn_std,
                alpha=0.3,
                color="#1f77b4",
            )

            # forward
            ax_c.plot(
                hoursRange,
                fwd_mean,
                linestyle="--",
                label=r"$N_{fwd}$",
                color="#8B4513",
                lw=1.5,
            )
            ax_c.fill_between(
                hoursRange,
                fwd_mean - fwd_std,
                fwd_mean + fwd_std,
                alpha=0.3,
                color="#CD853F",
            )

            # forward-SR
            if sr_available:
                ax_c.plot(
                    hoursRange,
                    fwd_SR_mean,
                    linestyle="-.",
                    color="red",
                    lw=1.5,
                    label=r"$N_{SR}$",
                )
                ax_c.fill_between(
                    hoursRange,
                    fwd_SR_mean - fwd_SR_std,
                    fwd_SR_mean + fwd_SR_std,
                    alpha=0.25,
                    color="red",
                )

            ax_c.set_xlabel("Time [hours]")
            ax_c.set_ylabel("Cell counts")
            print(f"{key} — counts vs time (ES={es_val})")
            leg = ax_c.legend(
                frameon=False,
                ncols=diff_leg_ncols,
                fontsize=diff_leg_fontsize,
            )
            leg.set_zorder(10)
            ax_c.set_facecolor("white")
            fig_c.tight_layout()

            os.makedirs(save_dir, exist_ok=True)
            counts_fname = os.path.join(save_dir, f"{key}_ES{es_val}_counts.png")
            fig_c.savefig(counts_fname, dpi=100, bbox_inches="tight")
            plt.show()
            plt.close(fig_c)
            print(f"Saved counts plot: {counts_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                counts_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_counts.png"
                )
                shutil.copyfile(counts_fname, counts_fname2)
                print(f"Saved counts plot copy: {counts_fname2}")

            # --------------------------------------------------------------
            # Store for FINAL all-keys counts plot
            # mean curves + min/max range bands across seeds
            # --------------------------------------------------------------
            d = {
                "hoursRange": hoursRange.copy(),
                "u_true": u_true.copy(),

                # mean curves
                "binn_mean": binn_mean.copy(),
                "fwd_mean": fwd_mean.copy(),

                # seed-range bands
                "binn_low": u_binn_arr.min(axis=0).copy(),
                "binn_high": u_binn_arr.max(axis=0).copy(),
                "fwd_low": u_fwd_arr.min(axis=0).copy(),
                "fwd_high": u_fwd_arr.max(axis=0).copy(),
            }
            if sr_available:
                d["fwd_SR_mean"] = fwd_SR_mean.copy()
                d["fwd_SR_low"] = u_fwd_SR_arr.min(axis=0).copy()
                d["fwd_SR_high"] = u_fwd_SR_arr.max(axis=0).copy()

            all_counts.setdefault(es_val, {})
            all_counts[es_val][key] = d

            # ==============================================================
            # 2a) DIFFERENCE PLOT — ABSOLUTE DIFFERENCE
            # ==============================================================

            fig_da, ax_da = plt.subplots(figsize=fig_size)

            ax_da.errorbar(
                hoursRange,
                err_binn_m,
                yerr=err_binn_s,
                fmt="-o",
                capsize=3,
                label="|BINN - data|",
                color="#1f77b4",
                lw=1.0,
            )
            ax_da.errorbar(
                hoursRange,
                err_fwd_m,
                yerr=err_fwd_s,
                fmt="--s",
                capsize=3,
                label="|forward - data|",
                color="#8B4513",
                lw=1.0,
            )
            if sr_available:
                ax_da.errorbar(
                    hoursRange,
                    err_fwd_SR_m,
                    yerr=err_fwd_SR_s,
                    fmt="-.^",
                    capsize=3,
                    label="|forward SR - data|",
                    color="red",
                    lw=1.0,
                )

            ax_da.set_xlabel("time [hours]")
            ax_da.set_ylabel("absolute difference (counts)")
            ax_da.set_facecolor("white")

            leg = ax_da.legend(
                frameon=False,
                loc="best",
                ncols=diff_leg_ncols,
                fontsize=diff_leg_fontsize,
            )
            leg.set_zorder(10)

            print(f"{key} — absolute difference vs time (ES={es_val})")
            fig_da.tight_layout()

            diff_abs_fname = os.path.join(save_dir, f"{key}_ES{es_val}_diffs_abs.png")
            fig_da.savefig(diff_abs_fname, dpi=100, bbox_inches="tight")
            ax_da.grid(False)
            plt.show()
            plt.close(fig_da)
            print(f"Saved absolute difference plot: {diff_abs_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                diff_abs_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_diffs_abs.png"
                )
                shutil.copyfile(diff_abs_fname, diff_abs_fname2)
                print(f"Saved absolute difference plot copy: {diff_abs_fname2}")

            # ==============================================================
            # 2b) DIFFERENCE PLOT — PERCENTAGE DIFFERENCE
            # ==============================================================

            fig_dp, ax_dp = plt.subplots(figsize=fig_size)

            ax_dp.errorbar(
                hoursRange,
                pe_binn_m,
                yerr=pe_binn_s,
                fmt="-o",
                capsize=3,
                label="BINN",
                color="#1f77b4",
                lw=1.0,
            )
            ax_dp.errorbar(
                hoursRange,
                pe_fwd_m,
                yerr=pe_fwd_s,
                fmt="--s",
                capsize=3,
                label="forward",
                color="#8B4513",
                lw=1.0,
            )
            if sr_available:
                ax_dp.errorbar(
                    hoursRange,
                    pe_fwd_SR_m,
                    yerr=pe_fwd_SR_s,
                    fmt="-.^",
                    capsize=3,
                    label="forward SR",
                    color="red",
                    lw=1.0,
                )

            ax_dp.set_xlabel("time [hours]")
            ax_dp.set_ylabel("percentage difference [%]")
            ax_dp.set_facecolor("white")

            leg = ax_dp.legend(
                frameon=False,
                loc="best",
                ncols=diff_leg_ncols,
                fontsize=diff_leg_fontsize,
            )
            leg.set_zorder(10)

            print(f"{key} — percentage difference vs time (ES={es_val})")
            fig_dp.tight_layout()

            diff_pct_fname = os.path.join(save_dir, f"{key}_ES{es_val}_diffs_pct.png")
            fig_dp.savefig(diff_pct_fname, dpi=100, bbox_inches="tight")
            ax_dp.grid(False)
            plt.show()
            plt.close(fig_dp)
            print(f"Saved percentage difference plot: {diff_pct_fname}")

            if save_dir2 is not None:
                os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
                diff_pct_fname2 = os.path.join(
                    "present", save_dir2, f"{key}_ES{es_val}_diffs_pct.png"
                )
                shutil.copyfile(diff_pct_fname, diff_pct_fname2)
                print(f"Saved percentage difference plot copy: {diff_pct_fname2}")

    # ======================================================================
    # FINAL PLOTS: COUNTS ACROSS KEYS (for each ES), ALL ON SAME AXIS
    # ======================================================================

    color_data = "k"
    color_binn = "#1f77b4"
    color_fwd = "#8B4513"
    color_fwd_SR = "red"

    for es_val in binn_ES_list:
        if es_val not in all_counts:
            continue

        fig_all, ax_all = plt.subplots(figsize=fig_size)

        # For the legend, only keep one handle per method
        legend_handles = {}
        legend_labels = {}

        for k_idx, key in enumerate(keys):
            if key not in all_counts[es_val]:
                continue

            dct = all_counts[es_val][key]
            t = dct["hoursRange"]

            alpha = 1

            # data
            h_data, = ax_all.plot(
                t,
                dct["u_true"],
                marker="o",
                linestyle="-",
                markersize=3,
                color=color_data,
                alpha=alpha,
                lw=1,
            )

            # BINN mean + range band
            h_binn, = ax_all.plot(
                t,
                dct["binn_mean"],
                linestyle="-",
                color=color_binn,
                alpha=alpha,
                lw=1,
            )
            ax_all.fill_between(
                t,
                dct["binn_low"],
                dct["binn_high"],
                color=color_binn,
                alpha=0.12,
                linewidth=0,
            )


            # forward SR mean + range band
            h_fwd_SR = None
            if "fwd_SR_mean" in dct:
                h_fwd_SR, = ax_all.plot(
                    t,
                    dct["fwd_SR_mean"],
                    linestyle="-.",
                    color=color_fwd_SR,
                    alpha=alpha,
                    lw=1,
                )
                ax_all.fill_between(
                    t,
                    dct["fwd_SR_low"],
                    dct["fwd_SR_high"],
                    color=color_fwd_SR,
                    alpha=0.10,
                    linewidth=0,
                )
                
            # forward mean + range band
            h_fwd, = ax_all.plot(
                t,
                dct["fwd_mean"],
                linestyle="--",
                color=color_fwd,
                alpha=alpha,
                lw=1,
            )
            ax_all.fill_between(
                t,
                dct["fwd_low"],
                dct["fwd_high"],
                color=color_fwd,
                alpha=0.12,
                linewidth=0,
            )

            # Store one handle per method for the legend
            if "data" not in legend_handles:
                legend_handles["data"] = h_data
                legend_labels["data"] = r"$N_{data}$"
            if "BINN" not in legend_handles:
                legend_handles["BINN"] = h_binn
                legend_labels["BINN"] = r"$N_{u}$"
            if "forward" not in legend_handles:
                legend_handles["forward"] = h_fwd
                legend_labels["forward"] = r"$N_{fwd}$"
            if h_fwd_SR is not None and "forward SR" not in legend_handles:
                legend_handles["forward SR"] = h_fwd_SR
                legend_labels["forward SR"] = r"$N_{SR}$"

            # label near final time point
            x_last = t[-1]
            y_last = dct["u_true"][-1]

            key_split = key.split("_")

            ax_all.text(
                x_last - 5.25,
                y_last,
                f"Rep {k_idx+1}",
                fontsize=10,
                ha="left",
                va="center",
                color="black",
                alpha=1,
            )

        ax_all.set_xlabel("Time [hours]")
        ax_all.set_ylabel("Cell counts")
        ax_all.set_facecolor("white")
        
        ax_all.grid(False)

        order = ["data", "BINN", "forward", "forward SR"]
        handles = [legend_handles[m] for m in order if m in legend_handles]
        labels = [legend_labels[m] for m in order if m in legend_labels]

        ax_all.legend(
            handles,
            labels,
            frameon=False,
            fontsize=diff_leg_fontsize,
            ncol=diff_leg_ncols,
        )

        fig_all.tight_layout()

        os.makedirs(save_dir, exist_ok=True)
        all_counts_fname = os.path.join(save_dir, f"ALLKEYS_ES{es_val}_counts.png")
        fig_all.savefig(all_counts_fname, dpi=100, bbox_inches="tight")
        plt.show()
        plt.close(fig_all)
        print(f"Saved all-keys counts plot: {all_counts_fname}")

        if save_dir2 is not None:
            os.makedirs(os.path.join("present", save_dir2), exist_ok=True)
            all_counts_fname2 = os.path.join(
                "present", save_dir2, f"ALLKEYS_ES{es_val}_counts.png"
            )
            shutil.copyfile(all_counts_fname, all_counts_fname2)
            print(f"Saved all-keys counts plot copy: {all_counts_fname2}")