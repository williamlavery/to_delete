import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch



def prepare_model_run_data(dn_models_dics, plot_params=None):
    import numpy as np

    if plot_params is None:
        plot_params = {}

    run_data = []
    raw_timing_data = []
    model_keys = list(dn_models_dics.keys())
    dic_values = list(dn_models_dics.values())



    for i, (key, model_dic) in enumerate(zip(model_keys, dic_values)):
        modelWrappers = list(model_dic.values())

        sample_model = modelWrappers[0]
        #sf = sample_model.print_freq if len(sample_model.train_loss_list)- 3 > len(sample_model.epoch_times) else 1
        sf = 1
        # Extract individual plot parameters or use defaults
        color, linestyle, markerstyle, label = plot_params.get(
            key,
            ['C{}'.format(i), '-', '.', f'Run {i+1}']
        )
        val_losses_raw = []

        for m in modelWrappers:

            if len(m.val_loss_list):
                losses = np.array(m.val_loss_list, dtype=np.float64)
            else:
                losses = np.array(m.train_loss_list, dtype=np.float64)
            val_losses_raw.append(losses)

        epoch_times_arr = []
        for m in modelWrappers:
            arr = np.array(m.epoch_times, dtype=np.float64)
            p95 = np.percentile(arr, 80)
            clipped = arr[arr <= p95]
            epoch_times_arr.append(clipped)

        max_len_val = max(len(v) for v in val_losses_raw)
        val_losses = [
            np.pad(v, (0, max_len_val - len(v)), constant_values=np.nan)
            for v in val_losses_raw
        ]
        val_losses = np.vstack(val_losses)

        running_mins = np.full_like(val_losses, np.nan)
        for j in range(val_losses.shape[0]):
            v = val_losses[j]
            running_mins[j] = np.minimum.accumulate(np.nan_to_num(v, nan=np.inf))

        running_min_min = np.nanmin(running_mins, axis=0)
        
        running_min_max = np.nanmax(running_mins, axis=0)
        best_epoch_idx = np.nanargmin(running_min_min)
        epochs = np.arange(max_len_val)

        last_valid_vals = np.array([
            row[~np.isnan(row)][-1] if np.any(~np.isnan(row)) else np.nan
            for row in val_losses
        ])
        mean_final = np.nanmean(last_valid_vals)
        std_final = np.nanstd(last_valid_vals)

        hticks = []
        best_epochs_lst = []

        for idx, m in enumerate(modelWrappers):
            best_val_epoch  = np.argmin(np.abs(val_losses_raw[idx]-m.best_val_loss) )
            best_epochs_lst.append(best_val_epoch)
            hticks.append(m.best_val_loss)
        hticks = np.mean(hticks)

        final_loss = [m.best_val_loss for m in modelWrappers]


        label_with_stats = f"{label}"# ({mean_final:.2e} ± {std_final:.1e})"

        total_num_epochs = [len(m.epoch_times) for m in modelWrappers]

        mean_epoch_times = [np.mean(times) for times in epoch_times_arr]
        avg_epoch_time = np.mean(mean_epoch_times)
        std_epoch_time = np.std(mean_epoch_times)
        min_epoch_time = np.min(mean_epoch_times)
        max_epoch_time = np.max(mean_epoch_times)

        total_time_arr = [np.mean(times) * epoch_num * sf for times,epoch_num in zip(epoch_times_arr, total_num_epochs)]
        run_time_mean = np.mean(total_time_arr)
        run_time_min = np.min(total_time_arr)
        run_time_max = np.max(total_time_arr)
        run_time_std = np.std(total_time_arr)

        mean_str = f"{mean_final:.2e}"
        std_str = f"{std_final:.1e}"
        label_with_stats = f"{label} ({mean_str} ± {std_str})"

        run_data.append({
            'label': label,
            'mean_final_loss': np.mean(final_loss),
            'std_final_loss': np.std(final_loss),
            'min_final_loss': np.min(final_loss),
            'max_final_loss': np.max(final_loss),
            'mean_final': mean_final,
            'hticks': hticks,
            'best_epochs_lst': best_epochs_lst,
            'epochs': epochs,
            'running_min_min': running_min_min,
            'running_min_max': running_min_max,
            'best_epoch_idx': best_epoch_idx,
            'label_with_stats': label_with_stats,
            'label': label,
            'color': color,
            'linestyle': linestyle,
            'markerstyle': markerstyle
        })

        raw_timing_data.append({
            'label': label,
            'avg_epoch_time': avg_epoch_time,
            'std_epoch_time': std_epoch_time,
            'min_epoch_time': min_epoch_time,
            'max_epoch_time': max_epoch_time,
            'run_time_mean': run_time_mean,
            'run_time_min': run_time_min,
            'run_time_max': run_time_max,
            'run_time_std': run_time_std,
            'color': color
        })

    return run_data, raw_timing_data



def plot_runtime_across_ES(
    dn_models_dics_list,
    ES_list,
    plot_params=None,
    name=None,
    hatch_patterns=('', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*'),
    legend_col="white",
    figsize=(9, 5),
    yscale='log'
):
    """
    Plot total run time and average epoch time across different ES settings.

    dn_models_dics_list: list of dn_models_dics, one per ES
        [
          dn_models_dics_for_ES_0,
          dn_models_dics_for_ES_1,
          dn_models_dics_for_ES_2,
        ]
    ES_list: list of ES values (same length as dn_models_dics_list)
    """

    assert len(dn_models_dics_list) == len(ES_list), "ES_list must match dn_models_dics_list length"

    num_es = len(ES_list)

    # --- collect timing stats per ES ---
    run_time_means = []
    run_time_mins  = []
    run_time_maxs  = []
    run_time_stds  = []

    avg_epoch_times = []
    min_epoch_times = []
    max_epoch_times = []
    std_epoch_times = []

    bar_colors = []

    for dn_models_dics in dn_models_dics_list:
        # Use your existing helper: this aggregates over repeats already
        _, raw_data = prepare_model_run_data(dn_models_dics, plot_params=plot_params)

        # Assume single label per dn_models_dics (like 'green_...')
        d = raw_data[0]

        run_time_means.append(d['run_time_mean'])
        run_time_mins.append(d['run_time_min'])
        run_time_maxs.append(d['run_time_max'])
        run_time_stds.append(d['run_time_std'])

        avg_epoch_times.append(d['avg_epoch_time'])
        min_epoch_times.append(d['min_epoch_time'])
        max_epoch_times.append(d['max_epoch_time'])
        std_epoch_times.append(d['std_epoch_time'])

        bar_colors.append("lightgray")

        #bar_colors.append(d.get('color', 'gray'))

    run_time_means = np.asarray(run_time_means, dtype=float)
    run_time_mins  = np.asarray(run_time_mins, dtype=float)
    run_time_maxs  = np.asarray(run_time_maxs, dtype=float)
    run_time_stds  = np.asarray(run_time_stds, dtype=float)

    avg_epoch_times = np.asarray(avg_epoch_times, dtype=float)
    min_epoch_times = np.asarray(min_epoch_times, dtype=float)
    max_epoch_times = np.asarray(max_epoch_times, dtype=float)
    std_epoch_times = np.asarray(std_epoch_times, dtype=float)

    # --- x positions ---
    x = np.arange(num_es)

    # --- asymmetric yerr for run time bars (shape (2, n_es)) ---
    rt_yerr_lower = np.clip(run_time_means - run_time_mins, 0, None)
    rt_yerr_upper = np.clip(run_time_maxs - run_time_means, 0, None)
    rt_yerr = np.vstack([rt_yerr_lower, rt_yerr_upper])  # (2, num_es)

    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    # --- bars: total run time ---
    ax1.bar(
        x,
        run_time_means,
        yerr=rt_yerr,
        width=0.6,
        capsize=5,
        color=bar_colors,
        edgecolor='gray',
        hatch=[hatch_patterns[i % len(hatch_patterns)] for i in range(num_es)],
        alpha=0.6,
        error_kw=dict(ecolor="gray", alpha=1, linewidth=2),
    )

    # --- points: avg epoch time (symmetric yerr = std) ---
    ax2.errorbar(
        x,
        avg_epoch_times,
        yerr=std_epoch_times,
        fmt='o',
        capsize=6,
        color='black',
        markersize=7,
        label='Avg Epoch Time',
        lw=0.5
    )

    # --- axes styling ---
    if yscale:
        ax1.set_yscale(yscale)

    ax1.set_ylabel("Total Run Time [s]", fontsize=12, color=legend_col)
    ax2.set_ylabel("Avg Epoch Time [s]", fontsize=12, color='black')

    ax1.tick_params(axis='y', which='major', length=8)
    ax1.tick_params(axis='y', which='minor', length=4)
    ax1.tick_params(axis='y', labelcolor=legend_col, labelsize=11)
    ax2.tick_params(axis='y', labelcolor='black', labelsize=11)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"ES={es}" for es in ES_list], rotation=0, ha='center', fontsize=11)

    ax1.grid(True, which='major', axis='y', linestyle='--', linewidth=0.7, alpha=0.6)

    # --- legend: bars per ES + avg epoch time marker ---
    bar_handles = [
        Patch(
            facecolor=bar_colors[i],
            edgecolor='gray',
            hatch=hatch_patterns[i % len(hatch_patterns)],
            label=f"ES = {ES_list[i]}"
        ) for i in range(num_es)
    ]

    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        bar_handles + handles2,
        [h.get_label() for h in bar_handles] + labels2,
        loc='upper left',
        fontsize=10,
    )

    fig.tight_layout()
    if name:
        plt.savefig(name, dpi=100, bbox_inches='tight', facecolor='None')
        print("saved plot:", name)
    plt.show()


