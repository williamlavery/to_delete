import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import os
tableau_colors = [
    "#1F77B4",  # strong blue
    "#FF7F0E",  # vivid orange
    "#2CA02C",  # green
    "#D62728",  # red
    "#9467BD",  # purple
    "#8C564B",  # brown
    "#E377C2",  # pink
    "#7F7F7F",  # gray
    "#BCBD22",  # yellow/green
    "#17BECF",  # teal
]


def plot_repeats_across_ES(
    dn_models_dics_list,
    ES_list,
    use_val_loss=True,
    yscale="log",
    xscale=None,
    ylim_total=(1e-2, 1e2),
    ylim_data=(1e-2, 1e2),
    ylim_pde=(1e-2, 1e2),
    figsize=(9, 5),
    base_cmap="Blues",
    es_marker_map=None,
    title=None,
    xlim_left=(1, 300),
    xlim_right=(800, 2000),
    base_dir = None,
):
    """
    Makes THREE broken-axis figures:
      1) Total validation loss (val_loss_list or train_loss_list)
      2) Validation data loss (val_data_loss_list)
      3) Validation PDE loss (val_pde_loss_list)

    dn_models_dics_list: list of dn_models_dics, one per ES
        [
          {'green_...': {0: ModelWrapper, 1: ..., 4: ...}},   # ES_list[0]
          {'green_...': {0: ModelWrapper, 1: ..., 4: ...}},   # ES_list[1]
          ...
        ]
    ES_list: list of ES values, e.g. [500, 1000, 2000]
    """

    assert len(dn_models_dics_list) == len(ES_list), "ES_list must match dn_models_dics_list length"

    # ---------- ES → marker mapping ----------
    if es_marker_map is None:
        default_markers = ["o", "s", "^", "D", "v"]
        es_marker_map = {
            ES: default_markers[i % len(default_markers)]
            for i, ES in enumerate(ES_list)
        }

    # ---------- ES → marker mapping ----------
    if es_marker_map is None:
        default_markers = ["o", "s", "^", "D", "v"]
        es_marker_map = {
            ES: default_markers[i % len(default_markers)]
            for i, ES in enumerate(ES_list)
        }

    # ---------- NEW: Marker sizes based on SHAPE ----------
    # You can modify these as needed
    marker_size_by_shape = {
        "o": 100,   # circle
        "s": 50,    # square
        "^": 40,    # triangle up
        "v": 40,    # triangle down
        "D": 60,    # diamond
    }

    # Construct ES → size mapping from ES → marker mapping
    es_marker_size = {
        ES: marker_size_by_shape.get(es_marker_map[ES], 60)   # default size if shape missing
        for ES in ES_list
    }


    # ---------- Single label assumption ----------
    first_dic = dn_models_dics_list[0]
    if len(first_dic) != 1:
        raise ValueError("Expected each dn_models_dics to contain one label.")
    base_label = list(first_dic.keys())[0]

    # ---------- Repeats ----------
    repeat_indices = sorted(first_dic[base_label].keys())
    n_repeats = len(repeat_indices)

    # consistent colours per repeat
    cmap = cm.get_cmap(base_cmap, n_repeats + 2)
    #repeat_colors = {r: cmap(r + 1) for r in repeat_indices}

    repeat_colors = {
    r: tableau_colors[r % len(tableau_colors)]
    for r in repeat_indices
    }



    # ----------------------------------------------------------------------
    # Helper to create a broken x-axis figure and return (fig, axL, axR)
    # ----------------------------------------------------------------------
    def _make_broken_axes(figsize_local):
        fig, (axL, axR) = plt.subplots(
            1, 2, figsize=figsize_local, sharey=True,
            gridspec_kw={"wspace": 0.05}
        )

        # hide right spine on left axis and left spine on right axis
        axL.spines["right"].set_visible(False)
        axR.spines["left"].set_visible(False)
        axR.yaxis.set_tick_params(labelleft=False)

        # diagonal cut marks
        d = .012
        kwargs_L = dict(transform=axL.transAxes, color='k', clip_on=False)
        axL.plot((1-d, 1+d), (0-d, 0+d), **kwargs_L)
        axL.plot((1-d, 1+d), (1-d, 1+d), **kwargs_L)

        kwargs_R = dict(transform=axR.transAxes, color='k', clip_on=False)
        axR.plot((-d, +d), (1-d, 1+d), **kwargs_R)
        axR.plot((-d, +d), (0-d, 0+d), **kwargs_R)

        return fig, axL, axR

    # ----------------------------------------------------------------------
    # Shared legend handles (same for all three figures)
    # ----------------------------------------------------------------------
    repeat_handles = [
        Line2D([0], [0], color=repeat_colors[r], lw=2, label=f"{r}")
        for r in repeat_indices
    ]

    es_handles = [
        Line2D(
            [0], [0],
            marker=es_marker_map[ES],
            linestyle="",
            markeredgecolor="k",
            markerfacecolor="gray",
            markersize=np.sqrt(es_marker_size[ES]),  # legend approx
            label=f"{ES}",
        )
        for ES in ES_list
    ]

    # ----------------------------------------------------------------------
    # 1) TOTAL LOSS FIGURE
    # ----------------------------------------------------------------------
    fig1, axL1, axR1 = _make_broken_axes(figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]

            # total (val or train) loss
            if use_val_loss and len(wrapper.val_loss_list):
                losses = np.array(wrapper.val_loss_list, float)
            else:
                losses = np.array(wrapper.train_loss_list, float)

            epochs = np.arange(len(losses))
            color = repeat_colors[r]

            # plot lines (low alpha to make markers stand out)
            for ax in (axL1, axR1):
                ax.plot(
                    epochs, losses,
                    lw=1, alpha=0.5,
                    color=color
                )

            # early stopping index based on total validation loss
            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(losses - best_loss)))

            for ax in (axL1, axR1):
                ax.scatter(
                    epochs[idx_es], losses[idx_es],
                    marker=marker,
                    s=msize,
                    edgecolor="k",
                    linewidth=0.75,
                    color=color,
                    zorder=4
                )

    # style
    axL1.set_xlim(*xlim_left)
    axR1.set_xlim(*xlim_right)
    if yscale:
        axL1.set_yscale(yscale)
    if xscale:
        axL1.set_xscale(xscale)
        axR1.set_xscale(xscale)
    if ylim_total:
        axL1.set_ylim(ylim_total)

    axL1.set_xlabel("Epoch")
    axR1.set_xlabel("Epoch")
    axL1.set_ylabel("Total loss")
    axL1.grid(True, ls="--", alpha=0.3)
    axR1.grid(True, ls="--", alpha=0.3)

    ttl_total = title if title is not None else f"Total loss trajectories for {base_label}"
    print(ttl_total)

    R1a = axR1.legend(
        handles=repeat_handles,
        title="TV split",
        loc="upper right",
        fontsize=9,
        title_fontsize=10
    )
    axR1.add_artist(R1a)

    axL1.legend(
        handles=es_handles,
        title="ES",
        loc="lower left",
        fontsize=10,
        title_fontsize=10.5
    )

    fig1.tight_layout()

    if base_dir:
        plt.savefig(os.path.join(base_dir, "total_loss.png"), dpi=100, bbox_inches='tight', facecolor='None')
    plt.show()

    # ----------------------------------------------------------------------
    # 2) DATA LOSS FIGURE
    # ----------------------------------------------------------------------
    fig2, axL2, axR2 = _make_broken_axes(figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]

            if not hasattr(wrapper, "val_data_loss_list") or len(wrapper.val_data_loss_list) == 0:
                continue  # skip if not present

            data_losses = np.array(wrapper.val_data_loss_list, float)

            # epochs length should match; but recompute to be safe
            epochs = np.arange(len(data_losses))
            color = repeat_colors[r]

            for ax in (axL2, axR2):
                ax.plot(
                    epochs, data_losses,
                    lw=1, alpha=0.5,
                    color=color
                )

            # ES index reused from total loss definition
            if use_val_loss and len(wrapper.val_loss_list):
                total_losses = np.array(wrapper.val_loss_list, float)
            else:
                total_losses = np.array(wrapper.train_loss_list, float)
            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(total_losses - best_loss)))

            # guard for different lengths
            idx_es = min(idx_es, len(data_losses) - 1)

            for ax in (axL2, axR2):
                ax.scatter(
                    epochs[idx_es], data_losses[idx_es],
                    marker=marker,
                    s=msize,
                    edgecolor="k",
                    linewidth=0.75,
                    color=color,
                    zorder=4
                )

    axL2.set_xlim(*xlim_left)
    axR2.set_xlim(*xlim_right)
    if yscale:
        axL2.set_yscale(yscale)
    if xscale:
        axL2.set_xscale(xscale)
        axR2.set_xscale(xscale)
    if ylim_data:
        axL2.set_ylim(ylim_data)

    axL2.set_xlabel("Epoch")
    axR2.set_xlabel("Epoch")
    axL2.set_ylabel("Data loss [a.u.]")
    axL2.grid(True, ls="--", alpha=0.3)
    axR2.grid(True, ls="--", alpha=0.3)

    ttl_data = f"Data loss trajectories for {base_label}"
    print(ttl_data)

    R2a = axR2.legend(
        handles=repeat_handles,
        title="TV split",
        loc="upper right",
        fontsize=10,
        title_fontsize=10.5
    )
    axR2.add_artist(R2a)

    axL2.legend(
        handles=es_handles,
        title="ES",
        loc="lower left",
        fontsize=10,
        title_fontsize=10.5
    )

    fig2.tight_layout()
    if base_dir:
        plt.savefig(os.path.join(base_dir, "data_loss.png"), dpi=100, bbox_inches='tight', facecolor='None')
    plt.show()

    # ----------------------------------------------------------------------
    # 3) PDE LOSS FIGURE
    # ----------------------------------------------------------------------
    fig3, axL3, axR3 = _make_broken_axes(figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]

            if not hasattr(wrapper, "val_pde_loss_list") or len(wrapper.val_pde_loss_list) == 0:
                continue  # skip if not present

            pde_losses = np.array(wrapper.val_pde_loss_list, float)

            epochs = np.arange(len(pde_losses))
            color = repeat_colors[r]

            for ax in (axL3, axR3):
                ax.plot(
                    epochs, pde_losses,
                    lw=1, alpha=0.5,
                    color=color
                )

            # ES index from total loss
            if use_val_loss and len(wrapper.val_loss_list):
                total_losses = np.array(wrapper.val_loss_list, float)
            else:
                total_losses = np.array(wrapper.train_loss_list, float)
            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(total_losses - best_loss)))
            idx_es = min(idx_es, len(pde_losses) - 1)

            for ax in (axL3, axR3):
                ax.scatter(
                    epochs[idx_es], pde_losses[idx_es],
                    marker=marker,
                    s=msize,
                    edgecolor="k",
                    linewidth=0.75,
                    color=color,
                    zorder=4
                )

    axL3.set_xlim(*xlim_left)
    axR3.set_xlim(*xlim_right)
    if yscale:
        axL3.set_yscale(yscale)
    if xscale:
        axL3.set_xscale(xscale)
        axR3.set_xscale(xscale)
    if ylim_pde:
        axL3.set_ylim(ylim_pde)

    axL3.set_xlabel("Epoch")
    axR3.set_xlabel("Epoch")
    axL3.set_ylabel("PDE loss [a.u.]")
    axL3.grid(True, ls="--", alpha=0.3)
    axR3.grid(True, ls="--", alpha=0.3)

    ttl_pde = f"PDE loss trajectories for {base_label}"
    print(ttl_pde)

    R3a = axR3.legend(
        handles=repeat_handles,
        title="TV split",
        loc="lower right",
        fontsize=10,
        title_fontsize=10.5
    )
    axR3.add_artist(R3a)

    axL3.legend(
        handles=es_handles,
        title="ES",
        loc="lower left",
        fontsize=10,
        title_fontsize=10.5
    )

    fig3.tight_layout()
    if base_dir:
        plt.savefig(os.path.join(base_dir, "pde_loss.png"), dpi=100, bbox_inches='tight', facecolor='None')
    plt.show()


def plot_repeats_across_ES_no_break(
    dn_models_dics_list,
    ES_list,
    use_val_loss=True,
    yscale="log",
    xscale=None,
    ylim_total=(1e-2, 1e2),
    ylim_data=(1e-2, 1e2),
    ylim_pde=(1e-2, 1e2),
    figsize=(9, 5),
    base_cmap="Blues",
    es_marker_map=None,
    title=None,
    xlim=(1, 2000),
    base_dir=None,
):
    """
    Makes THREE standard (no axis break) figures:
      1) Total validation loss (val_loss_list or train_loss_list)
      2) Validation data loss (val_data_loss_list)
      3) Validation PDE loss (val_pde_loss_list)

    dn_models_dics_list: list of dn_models_dics, one per ES
        [
          {'green_...': {0: ModelWrapper, 1: ..., 4: ...}},   # ES_list[0]
          {'green_...': {0: ModelWrapper, 1: ..., 4: ...}},   # ES_list[1]
          ...
        ]
    ES_list: list of ES values, e.g. [500, 1000, 2000]
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.lines import Line2D

    assert len(dn_models_dics_list) == len(ES_list), "ES_list must match dn_models_dics_list length"

    # ---------- ES → marker mapping ----------
    if es_marker_map is None:
        default_markers = ["o", "s", "^", "D", "v"]
        es_marker_map = {
            ES: default_markers[i % len(default_markers)]
            for i, ES in enumerate(ES_list)
        }

    # ---------- Marker sizes based on shape ----------
    marker_size_by_shape = {
        "o": 100,  # circle
        "s": 50,   # square
        "^": 40,   # triangle up
        "v": 40,   # triangle down
        "D": 60,   # diamond
    }
    es_marker_size = {
        ES: marker_size_by_shape.get(es_marker_map[ES], 60)
        for ES in ES_list
    }

    # ---------- Single label assumption ----------
    first_dic = dn_models_dics_list[0]
    if len(first_dic) != 1:
        raise ValueError("Expected each dn_models_dics to contain one label.")
    base_label = list(first_dic.keys())[0]

    # ---------- Repeats ----------
    repeat_indices = sorted(first_dic[base_label].keys())
    n_repeats = len(repeat_indices)

    # Colors per repeat (fallback if tableau_colors not in scope)
    if "tableau_colors" in globals():
        repeat_colors = {r: tableau_colors[r % len(tableau_colors)] for r in repeat_indices}
    else:
        cmap = cm.get_cmap(base_cmap, n_repeats + 2)
        repeat_colors = {r: cmap(r + 1) for r in repeat_indices}

    # ---------- Shared legend handles ----------
    repeat_handles = [
        Line2D([0], [0], color=repeat_colors[r], lw=2, label=f"{r}")
        for r in repeat_indices
    ]
    es_handles = [
        Line2D(
            [0], [0],
            marker=es_marker_map[ES],
            linestyle="",
            markeredgecolor="k",
            markerfacecolor="gray",
            markersize=np.sqrt(es_marker_size[ES]),  # legend approx
            label=f"{ES}",
        )
        for ES in ES_list
    ]

    def _style_axes(ax, ylabel, ylim):
        if yscale:
            ax.set_yscale(yscale)
        if xscale:
            ax.set_xscale(xscale)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, ls="--", alpha=0.3)

        # two-part legend like your original
        Lrep = ax.legend(
            handles=repeat_handles,
            title="TV split",
            loc="upper right",
            fontsize=10,
            title_fontsize=10.5,
        )
        ax.add_artist(Lrep)
        ax.legend(
            handles=es_handles,
            title="ES",
            loc="lower left",
            fontsize=10,
            title_fontsize=10.5,
        )

    # ----------------------------------------------------------------------
    # 1) TOTAL LOSS FIGURE
    # ----------------------------------------------------------------------
    fig1, ax1 = plt.subplots(1, 1, figsize=figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]

            if use_val_loss and getattr(wrapper, "val_loss_list", None) is not None and len(wrapper.val_loss_list):
                losses = np.array(wrapper.val_loss_list, float)
            else:
                losses = np.array(wrapper.train_loss_list, float)

            epochs = np.arange(len(losses))
            color = repeat_colors[r]

            ax1.plot(epochs, losses, lw=1, alpha=0.5, color=color)

            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(losses - best_loss)))

            ax1.scatter(
                epochs[idx_es], losses[idx_es],
                marker=marker,
                s=msize,
                edgecolor="k",
                linewidth=0.75,
                color=color,
                zorder=4,
            )

    ttl_total = title if title is not None else f"Total loss trajectories for {base_label}"
    ax1.set_title(ttl_total)
    print(ttl_total)
    _style_axes(ax1, ylabel="Total loss [a.u]", ylim=ylim_total)
    fig1.tight_layout()
    if base_dir:
        plt.savefig(os.path.join(base_dir, "total_loss.png"), dpi=100, bbox_inches="tight", facecolor="None")
    plt.show()

    # ----------------------------------------------------------------------
    # 2) DATA LOSS FIGURE
    # ----------------------------------------------------------------------
    fig2, ax2 = plt.subplots(1, 1, figsize=figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]
            if not hasattr(wrapper, "val_data_loss_list") or len(wrapper.val_data_loss_list) == 0:
                continue

            data_losses = np.array(wrapper.val_data_loss_list, float)
            epochs = np.arange(len(data_losses))
            color = repeat_colors[r]

            ax2.plot(epochs, data_losses, lw=1, alpha=0.5, color=color)

            # ES index from total loss definition
            if use_val_loss and hasattr(wrapper, "val_loss_list") and len(wrapper.val_loss_list):
                total_losses = np.array(wrapper.val_loss_list, float)
            else:
                total_losses = np.array(wrapper.train_loss_list, float)
            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(total_losses - best_loss)))
            idx_es = min(idx_es, len(data_losses) - 1)

            ax2.scatter(
                epochs[idx_es], data_losses[idx_es],
                marker=marker,
                s=msize,
                edgecolor="k",
                linewidth=0.75,
                color=color,
                zorder=4,
            )

    ttl_data = f"Data loss trajectories for {base_label}"
    ax2.set_title(ttl_data)
    print(ttl_data)
    _style_axes(ax2, ylabel="Data loss", ylim=ylim_data)
    fig2.tight_layout()
    if base_dir:
        plt.savefig(os.path.join(base_dir, "data_loss.png"), dpi=100, bbox_inches="tight", facecolor="None")
    plt.show()

    # ----------------------------------------------------------------------
    # 3) PDE LOSS FIGURE
    # ----------------------------------------------------------------------
    fig3, ax3 = plt.subplots(1, 1, figsize=figsize)

    for dn_models_dics, ES in zip(dn_models_dics_list, ES_list):
        model_dic = dn_models_dics[base_label]
        marker = es_marker_map[ES]
        msize = es_marker_size[ES]

        for r in repeat_indices:
            wrapper = model_dic[r]
            if not hasattr(wrapper, "val_pde_loss_list") or len(wrapper.val_pde_loss_list) == 0:
                continue

            pde_losses = np.array(wrapper.val_pde_loss_list, float)
            epochs = np.arange(len(pde_losses))
            color = repeat_colors[r]

            ax3.plot(epochs, pde_losses, lw=1, alpha=0.5, color=color)

            # ES index from total loss
            if use_val_loss and hasattr(wrapper, "val_loss_list") and len(wrapper.val_loss_list):
                total_losses = np.array(wrapper.val_loss_list, float)
            else:
                total_losses = np.array(wrapper.train_loss_list, float)
            best_loss = wrapper.best_val_loss
            idx_es = int(np.argmin(np.abs(total_losses - best_loss)))
            idx_es = min(idx_es, len(pde_losses) - 1)

            ax3.scatter(
                epochs[idx_es], pde_losses[idx_es],
                marker=marker,
                s=msize,
                edgecolor="k",
                linewidth=0.75,
                color=color,
                zorder=4,
            )

    ttl_pde = f"PDE loss trajectories for {base_label}"
    ax3.set_title(ttl_pde)
    print(ttl_pde)
    _style_axes(ax3, ylabel="PDE loss", ylim=ylim_pde)
    fig3.tight_layout()
    if base_dir:
        plt.savefig(os.path.join(base_dir, "pde_loss.png"), dpi=100, bbox_inches="tight", facecolor="None")
    plt.show()