### Visualization for IPSC kinetics classification ###
#
# Parallel to plot_animator.py: kept as its own module rather than folded into
# functions.py/kinetics.py.
#
# NOTE ON INTERPRETATION: plots labeled "fast-kinetics"/"slow-kinetics" reflect
# descriptive clustering only. Any PV/SST framing shown in titles/captions is an
# interpretive caveat, not a claim of cell-type identification.

import numpy as np
import matplotlib.pyplot as plt

CLUSTER_COLORS = {'fast-kinetics': '#1f77b4', 'slow-kinetics': '#d62728'}
PV_SST_CAVEAT = ("fast-kinetics ≈ PV-like (perisomatic), slow-kinetics ≈ SST-like "
                 "(dendritic) per IPSC kinetics literature -- inferred, not genetically confirmed")


def plot_rise_decay_scatter(kinetics_df, cluster_col='GMM_Kinetic_Cluster', log_scale=True, ax=None):
    """Scatter of rise time vs decay tau for clean events, colored by cluster assignment."""
    mask = (kinetics_df['Include_In_Kinetics'] == True) & kinetics_df[cluster_col].notna()  # noqa: E712
    sub = kinetics_df.loc[mask]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    for cluster_name, color in CLUSTER_COLORS.items():
        grp = sub[sub[cluster_col] == cluster_name]
        if len(grp) == 0:
            continue
        ax.scatter(grp['Rise_10_90_ms'], grp['Decay_Tau_ms'], s=12, alpha=0.5,
                   color=color, label=f"{cluster_name} (n={len(grp)})")

    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')
    ax.set_xlabel('Rise time, 10-90% (ms)')
    ax.set_ylabel('Decay tau (ms)')
    ax.set_title(f'IPSC kinetics by cluster ({cluster_col})\n{PV_SST_CAVEAT}', fontsize=8)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return ax


def plot_example_waveforms_by_cluster(kinetics_df, waveform_cache, cluster_col='GMM_Kinetic_Cluster',
                                       n_examples=15, grid_n=200, random_state=0, ax=None):
    """
    Overlay a sample of individual peak-aligned, baseline-subtracted waveforms per cluster,
    plus each cluster's mean waveform (interpolated onto a common time grid since individual
    windows can differ in length when truncated at a neighboring event).
    """
    rng = np.random.RandomState(random_state)
    mask = (kinetics_df['Include_In_Kinetics'] == True) & kinetics_df[cluster_col].notna()  # noqa: E712
    sub = kinetics_df.loc[mask]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    for cluster_name, color in CLUSTER_COLORS.items():
        grp = sub[sub[cluster_col] == cluster_name]
        if len(grp) == 0:
            continue
        sample_idx = rng.choice(grp.index, size=min(n_examples, len(grp)), replace=False)
        common_t = np.linspace(-5, 30, grid_n)
        interpolated = []

        for i in sample_idx:
            row = kinetics_df.loc[i]
            key = (row['Cell_Name'], row['File_Name'])
            wf = waveform_cache.get(key, {}).get(int(row['Peak_Index']))
            if wf is None:
                continue
            ax.plot(wf['t_ms'], wf['value'], color=color, alpha=0.15, linewidth=0.7)
            interpolated.append(np.interp(common_t, wf['t_ms'], wf['value'], left=np.nan, right=np.nan))

        if interpolated:
            mean_wave = np.nanmean(np.vstack(interpolated), axis=0)
            ax.plot(common_t, mean_wave, color=color, linewidth=2.5, label=f"{cluster_name} mean (n={len(interpolated)})")

    ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
    ax.set_xlabel('Time relative to peak (ms)')
    ax.set_ylabel('Baseline-subtracted amplitude (pA)')
    ax.set_title(f'Example waveforms by cluster\n{PV_SST_CAVEAT}', fontsize=8)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return ax


def plot_condition_summary(per_cell_df, value_col='pct_fast_kinetics', group_col='Condition', ax=None):
    """Per-cell summary value compared across conditions: boxplot + jittered points, one dot per cell."""
    groups = per_cell_df[group_col].dropna().unique().tolist()
    data = [per_cell_df.loc[per_cell_df[group_col] == g, value_col].dropna().values for g in groups]

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(groups)), 5))

    ax.boxplot(data, tick_labels=groups, showfliers=False)
    rng = np.random.RandomState(0)
    for i, vals in enumerate(data, start=1):
        jitter = rng.normal(0, 0.05, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color='black', s=18, alpha=0.6, zorder=3)

    ax.set_ylabel(value_col)
    ax.set_title(f'{value_col} by condition (one point per cell)')
    plt.tight_layout()
    return ax
