### Fast/slow kinetics classification and per-cell statistics ###
#
# Two independent ways to split IPSC events into fast-kinetics / slow-kinetics groups
# (data-driven GMM, and a literature-cutoff threshold), plus per-cell aggregation so
# condition comparisons never treat individual events (non-independent within a cell)
# as the statistical sample size.
#
# NOTE ON INTERPRETATION: "fast-kinetics" / "slow-kinetics" are descriptive labels only.
# Treat any PV/SST framing as an interpretive discussion point, not a result of this
# classification — this dataset has no genetic/optogenetic cell-type identification.

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from sklearn.mixture import GaussianMixture

FAST_LABEL = 'fast-kinetics'
SLOW_LABEL = 'slow-kinetics'


def classify_events_gmm(kinetics_df, features=('Rise_10_90_ms', 'Decay_Tau_ms'),
                         log_transform=True, random_state=0, n_init=10):
    """
    Unsupervised 2-component GMM classification of clean events (Include_In_Kinetics==True)
    into fast-kinetics / slow-kinetics, using the requested feature columns.

    Fits both a 1-component and 2-component GMM and reports the BIC/AIC delta as explicit
    bimodality evidence — a 2-cluster story is never assumed silently.

    Returns (kinetics_df, bimodality_report). Adds 'GMM_Kinetic_Cluster' and
    'GMM_Cluster_Prob' columns (NaN for excluded events).
    """
    kinetics_df = kinetics_df.copy()
    kinetics_df['GMM_Kinetic_Cluster'] = np.nan
    kinetics_df['GMM_Cluster_Prob'] = np.nan

    mask = kinetics_df['Include_In_Kinetics'] == True  # noqa: E712
    sub = kinetics_df.loc[mask, list(features)]
    valid = np.isfinite(sub.values).all(axis=1)
    mask_idx = sub.index[valid]

    if len(mask_idx) < 10:
        print(f"Only {len(mask_idx)} clean events available for GMM classification; "
              f"need at least 10. Skipping.")
        return kinetics_df, {'n_events_used': len(mask_idx), 'skipped': True}

    X = kinetics_df.loc[mask_idx, list(features)].values.astype(float)
    if log_transform:
        X = np.log(X)
    X_mean, X_std = X.mean(axis=0), X.std(axis=0)
    X_std[X_std == 0] = 1.0
    Xz = (X - X_mean) / X_std

    gmm1 = GaussianMixture(n_components=1, random_state=random_state, n_init=n_init).fit(Xz)
    gmm2 = GaussianMixture(n_components=2, random_state=random_state, n_init=n_init).fit(Xz)

    bic1, bic2 = gmm1.bic(Xz), gmm2.bic(Xz)
    aic1, aic2 = gmm1.aic(Xz), gmm2.aic(Xz)
    delta_bic = bic1 - bic2

    labels = gmm2.predict(Xz)
    probs = gmm2.predict_proba(Xz).max(axis=1)

    decay_col_pos = list(features).index('Decay_Tau_ms') if 'Decay_Tau_ms' in features else 1
    raw_decay = kinetics_df.loc[mask_idx, list(features)].values[:, decay_col_pos]
    mean_decay_0 = raw_decay[labels == 0].mean() if np.any(labels == 0) else np.inf
    mean_decay_1 = raw_decay[labels == 1].mean() if np.any(labels == 1) else np.inf
    fast_cluster_id = 0 if mean_decay_0 <= mean_decay_1 else 1

    cluster_names = np.where(labels == fast_cluster_id, FAST_LABEL, SLOW_LABEL)
    kinetics_df.loc[mask_idx, 'GMM_Kinetic_Cluster'] = cluster_names
    kinetics_df.loc[mask_idx, 'GMM_Cluster_Prob'] = probs

    report = {
        'n_events_used': int(len(mask_idx)),
        'bic_k1': float(bic1), 'bic_k2': float(bic2), 'delta_bic': float(delta_bic),
        'aic_k1': float(aic1), 'aic_k2': float(aic2),
        'fast_cluster_mean_decay_tau_ms': float(min(mean_decay_0, mean_decay_1)),
        'slow_cluster_mean_decay_tau_ms': float(max(mean_decay_0, mean_decay_1)),
        'skipped': False,
    }

    print(f"GMM bimodality check ({len(mask_idx)} clean events): "
          f"BIC(k=1)={bic1:.1f}, BIC(k=2)={bic2:.1f}, delta_BIC={delta_bic:.1f} "
          f"({'supports' if delta_bic > 0 else 'does NOT support'} 2 clusters over 1)")
    print(f"  fast-kinetics cluster mean decay tau = {report['fast_cluster_mean_decay_tau_ms']:.2f} ms, "
          f"slow-kinetics cluster mean decay tau = {report['slow_cluster_mean_decay_tau_ms']:.2f} ms")

    try:
        from diptest import diptest
        dip_stat, dip_p = diptest(raw_decay.astype(float))
        report['dip_stat'] = float(dip_stat)
        report['dip_p'] = float(dip_p)
        print(f"  Hartigan's dip test on decay tau: stat={dip_stat:.4f}, p={dip_p:.4f}")
    except ImportError:
        print("  (optional) 'diptest' package not installed; skipping dip-test bimodality check.")

    return kinetics_df, report


def classify_events_threshold(kinetics_df, decay_tau_cutoff_ms, rise_time_cutoff_ms=None,
                               cutoff_citation=None):
    """
    Fixed-cutoff classification into fast-kinetics / slow-kinetics.

    decay_tau_cutoff_ms is required and must come from your own literature review for
    PV vs SST IPSC decay kinetics under your recording conditions — no default is
    provided here since this is not a validated universal constant.
    """
    if decay_tau_cutoff_ms is None:
        raise ValueError(
            "decay_tau_cutoff_ms is required. Supply a literature-derived decay tau cutoff "
            "(ms) appropriate to your recording conditions (temperature, Cl- driving force, "
            "species/region) -- do not use a value from this codebase as a validated constant."
        )

    kinetics_df = kinetics_df.copy()
    kinetics_df['Threshold_Kinetic_Cluster'] = np.nan
    mask = kinetics_df['Include_In_Kinetics'] == True  # noqa: E712

    cond = kinetics_df.loc[mask, 'Decay_Tau_ms'] <= decay_tau_cutoff_ms
    if rise_time_cutoff_ms is not None:
        cond = cond & (kinetics_df.loc[mask, 'Rise_10_90_ms'] <= rise_time_cutoff_ms)

    kinetics_df.loc[mask, 'Threshold_Kinetic_Cluster'] = np.where(cond, FAST_LABEL, SLOW_LABEL)

    print(f"Threshold classification: decay_tau_cutoff_ms={decay_tau_cutoff_ms}"
          + (f", rise_time_cutoff_ms={rise_time_cutoff_ms}" if rise_time_cutoff_ms is not None else "")
          + (f" (source: {cutoff_citation})" if cutoff_citation else " (source: unspecified -- record where this cutoff came from)"))
    return kinetics_df


def compare_classifications(kinetics_df):
    """
    Cross-tabulate GMM vs threshold classifications and report percent agreement,
    overall and per condition, so disagreement is visible before either is trusted.
    """
    mask = kinetics_df['GMM_Kinetic_Cluster'].notna() & kinetics_df['Threshold_Kinetic_Cluster'].notna()
    sub = kinetics_df.loc[mask]

    if len(sub) == 0:
        print("No events have both GMM and threshold classifications; nothing to compare.")
        return {'crosstab': None, 'pct_agreement': np.nan, 'per_condition': {}}

    crosstab = pd.crosstab(sub['GMM_Kinetic_Cluster'], sub['Threshold_Kinetic_Cluster'])
    pct_agreement = float((sub['GMM_Kinetic_Cluster'] == sub['Threshold_Kinetic_Cluster']).mean() * 100)

    print("GMM vs threshold classification agreement:")
    print(crosstab)
    print(f"Overall agreement: {pct_agreement:.1f}% ({len(sub)} events)")

    per_condition = {}
    if 'Condition' in sub.columns:
        for cond, grp in sub.groupby('Condition'):
            agree = float((grp['GMM_Kinetic_Cluster'] == grp['Threshold_Kinetic_Cluster']).mean() * 100)
            per_condition[cond] = {'pct_agreement': agree, 'n_events': len(grp)}
            print(f"  {cond}: {agree:.1f}% agreement ({len(grp)} events)")

    return {'crosstab': crosstab, 'pct_agreement': pct_agreement, 'per_condition': per_condition}


def aggregate_kinetics_per_cell(kinetics_df, cluster_col, cell_col='Cell_Name',
                                 condition_col='Condition', min_n_events=20):
    """
    Collapse event-level kinetics to one row per cell: pct_fast_kinetics, median rise/decay,
    and n_events_included. Cells below min_n_events are flagged (Meets_Min_N=False) rather
    than silently included with an unstable per-cell estimate.

    This per-cell table -- not the raw event table -- is the correct unit for any
    across-condition statistical comparison (see compare_conditions).
    """
    mask = kinetics_df['Include_In_Kinetics'] == True  # noqa: E712
    sub = kinetics_df.loc[mask].copy()

    rows = []
    for cell_name, grp in sub.groupby(cell_col):
        n_events = len(grp)
        condition = grp[condition_col].iloc[0] if condition_col in grp.columns and n_events else 'Unknown'
        pct_fast = np.nan
        if cluster_col in grp.columns and grp[cluster_col].notna().any():
            labeled = grp[cluster_col].dropna()
            pct_fast = 100.0 * (labeled == FAST_LABEL).mean() if len(labeled) else np.nan
        rows.append({
            cell_col: cell_name,
            condition_col: condition,
            'n_events_included': n_events,
            'pct_fast_kinetics': pct_fast,
            'median_rise_ms': float(grp['Rise_10_90_ms'].median()) if n_events else np.nan,
            'median_decay_tau_ms': float(grp['Decay_Tau_ms'].median()) if n_events else np.nan,
            'Meets_Min_N': n_events >= min_n_events,
        })

    per_cell_df = pd.DataFrame(rows)
    n_flagged = int((~per_cell_df['Meets_Min_N']).sum()) if len(per_cell_df) else 0
    if n_flagged:
        print(f"Warning: {n_flagged}/{len(per_cell_df)} cells have fewer than {min_n_events} "
              f"clean events; their per-cell estimates (Meets_Min_N=False) are unstable.")
    return per_cell_df


def compare_conditions(per_cell_df, value_col, group_col='Condition', require_min_n=True):
    """
    Compare a per-cell summary value (e.g. pct_fast_kinetics, median_decay_tau_ms) across
    experimental conditions using Mann-Whitney U (2 groups) or Kruskal-Wallis (>2 groups).

    Intentionally takes the per-cell aggregate table (from aggregate_kinetics_per_cell), not
    the event-level table -- IPSC events from one cell are not independent samples, so
    treating N=events as the sample size would inflate significance.
    """
    df = per_cell_df
    if require_min_n and 'Meets_Min_N' in df.columns:
        n_before = len(df)
        df = df[df['Meets_Min_N']]
        if len(df) < n_before:
            print(f"Excluding {n_before - len(df)} cell(s) below the min-N-events threshold from comparison.")

    groups = df[group_col].dropna().unique().tolist()
    group_values = [df.loc[df[group_col] == g, value_col].dropna().values for g in groups]

    if len(groups) < 2:
        print(f"Need at least 2 conditions to compare; found {len(groups)}. Skipping test.")
        return {'test': None, 'stat': np.nan, 'p': np.nan, 'groups': groups}

    if len(groups) == 2:
        stat, p = mannwhitneyu(group_values[0], group_values[1], alternative='two-sided')
        test_name = 'mann-whitney-u'
    else:
        stat, p = kruskal(*group_values)
        test_name = 'kruskal-wallis'

    print(f"{test_name} on '{value_col}' across {groups} (per-cell, N={[len(v) for v in group_values]}): "
          f"stat={stat:.3f}, p={p:.4g}")
    return {'test': test_name, 'stat': float(stat), 'p': float(p), 'groups': groups,
            'n_per_group': [len(v) for v in group_values]}


def mixed_effects_event_level(kinetics_df, formula, groups='Cell_Name'):
    """
    Optional advanced alternative: event-level mixed-effects model with cell as a random
    effect (e.g. formula="Decay_Tau_ms ~ C(Condition)"), for when per-cell aggregation
    loses resolution you want to preserve. Requires statsmodels.
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError as e:
        raise ImportError(
            "mixed_effects_event_level requires statsmodels (pip install statsmodels)."
        ) from e

    mask = kinetics_df['Include_In_Kinetics'] == True  # noqa: E712
    model = smf.mixedlm(formula, kinetics_df.loc[mask], groups=kinetics_df.loc[mask, groups])
    result = model.fit()
    print(result.summary())
    return result
