### Per-event IPSC/EPSC kinetics extraction (rise time, decay tau) ###
#
# Adds per-event rise time (10-90%) and single-exponential decay tau on top of the
# existing mini_detect pipeline, which only reports peak amplitude/timing per event.
#
# NOTE ON INTERPRETATION: this module labels events "fast-kinetics" / "slow-kinetics"
# only as descriptive kinetic categories. Any mapping to PV- vs SST-mediated inhibition
# is an inference based on published IPSC kinetics literature, not a ground-truth cell-type
# identification (no genetic/optogenetic tagging exists in this dataset). Keep that caveat
# attached whenever these labels are reported or plotted.

import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter

from functions import (
    mat_to_arr, bandpass_filter, _get_mat_header, parse_control_pulse_window,
    get_cell_names, _load_parameters_json, _sanitize_parameters_keep_sets,
    _map_modes_for_group,
)

KINETICS_COLUMNS = [
    'Cell_Name', 'File_Name', 'Condition', 'Mode', 'Peak_Index', 'Peak_Time_ms',
    'Amplitude', 'Rise_10_90_ms', 'Decay_Tau_ms', 'Fit_R2',
    'Rise_Flag', 'Decay_Flag', 'Include_In_Kinetics',
]


def _sign_for_mode(mode):
    """+1 for positive-going events (IPSC), -1 for negative-going (EPSC, IPSC_high_Cl)."""
    mode_key = str(mode).lower()
    return -1.0 if mode_key in ('epsc', 'ipsc_high_cl') else 1.0


def _exp_decay(t, A, tau, C):
    return A * np.exp(-t / tau) + C


def find_onset_and_rise_10_90(trace, baseline, peak_idx, prior_peak_idx, fs, mode='IPSC', search_back_ms=10):
    """
    Locate the 10% and 90% amplitude crossings on the rising phase of an event by
    searching backward from its peak, bounded by the previous event's peak (so an
    incompletely-decayed prior event can't contaminate the rise) and by `search_back_ms`.

    Returns (rise_ms, flag). flag is None on a clean measurement, otherwise one of:
      'overlap_prior'      - search hit the previous event's peak before finding a 10% crossing
      'insufficient_window' - search hit search_back_ms / start-of-trace instead
    """
    sign = _sign_for_mode(mode)
    diff = sign * (trace - baseline)
    amplitude = diff[peak_idx]

    search_back_samples = int(round(search_back_ms * fs / 1000.0))
    lower_bound = max(peak_idx - search_back_samples, 0)
    bounded_by_prior = False
    if prior_peak_idx is not None and prior_peak_idx + 1 > lower_bound:
        lower_bound = prior_peak_idx + 1
        bounded_by_prior = True

    if amplitude <= 0 or lower_bound >= peak_idx:
        return np.nan, ('overlap_prior' if bounded_by_prior else 'insufficient_window')

    window = diff[lower_bound:peak_idx + 1]
    n = len(window)
    thr10 = 0.10 * amplitude
    thr90 = 0.90 * amplitude

    t10_rel = None
    for k in range(n - 1, -1, -1):
        if window[k] <= thr10:
            t10_rel = k
            break

    if t10_rel is None:
        # Never dropped below 10% within the searchable window.
        return np.nan, ('overlap_prior' if bounded_by_prior else 'insufficient_window')

    t90_rel = None
    for k in range(t10_rel, n):
        if window[k] >= thr90:
            t90_rel = k
            break
    if t90_rel is None:
        t90_rel = n - 1

    t10_idx = lower_bound + t10_rel
    t90_idx = lower_bound + t90_rel
    rise_ms = (t90_idx - t10_idx) * 1000.0 / fs

    flag = None
    if t10_rel == 0:
        flag = 'overlap_prior' if bounded_by_prior else 'insufficient_window'

    return rise_ms, flag


def fit_decay_tau(trace, baseline, peak_idx, next_peak_idx, fs, mode='IPSC',
                   max_fit_ms=40, min_fit_ms=5, overlap_policy='truncate',
                   r2_threshold=0.8, tau_bounds_ms=(0.2, 300)):
    """
    Fit a single exponential (A*exp(-t/tau)+C) to the decay phase from the peak to
    whichever comes first: max_fit_ms, the next event's onset, or the end of trace.

    overlap_policy:
      'truncate' - always fit up to the next peak if closer than max_fit_ms; only flag
                   'overlap_next' if the resulting window is shorter than min_fit_ms.
      'reject'   - if the gap to the next peak is shorter than min_fit_ms, skip fitting
                   entirely and flag 'rejected_overlap'.

    Returns (tau_ms, r2, flag, popt). flag is None on a good fit, otherwise one of:
      'rejected_overlap', 'overlap_next', 'fit_failed', 'poor_fit'
    """
    sign = _sign_for_mode(mode)
    diff = sign * (trace - baseline)
    amplitude = diff[peak_idx]

    max_fit_samples = int(round(max_fit_ms * fs / 1000.0))
    upper_bound = min(peak_idx + max_fit_samples, len(trace))

    overlap_flag = None
    if next_peak_idx is not None:
        gap_ms = (next_peak_idx - peak_idx) * 1000.0 / fs
        if gap_ms < min_fit_ms:
            if overlap_policy == 'reject':
                return np.nan, np.nan, 'rejected_overlap', None
            overlap_flag = 'overlap_next'
        upper_bound = min(upper_bound, next_peak_idx)

    fit_window = diff[peak_idx:upper_bound]
    n_fit = len(fit_window)
    if n_fit < 3 or amplitude <= 0:
        return np.nan, np.nan, (overlap_flag or 'fit_failed'), None

    t = np.arange(n_fit) * 1000.0 / fs
    p0 = [amplitude, 5.0, 0.0]
    bounds = ([0, 0.1, -abs(amplitude)], [np.inf, 500, abs(amplitude)])

    try:
        popt, _ = curve_fit(_exp_decay, t, fit_window, p0=p0, bounds=bounds, maxfev=2000)
    except (RuntimeError, ValueError):
        return np.nan, np.nan, (overlap_flag or 'fit_failed'), None

    predicted = _exp_decay(t, *popt)
    residuals = fit_window - predicted
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((fit_window - np.mean(fit_window)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    tau_ms = float(popt[1])

    flag = overlap_flag
    if flag is None:
        if np.isnan(r2) or r2 < r2_threshold:
            flag = 'poor_fit'
        elif not (tau_bounds_ms[0] <= tau_ms <= tau_bounds_ms[1]):
            flag = 'poor_fit'

    return tau_ms, r2, flag, popt


def extract_kinetics_single_file(mat_file, peak_values, peak_indices, mode, fs=10000,
                                  search_back_ms=10, max_fit_ms=40, min_fit_ms=5,
                                  overlap_policy='truncate', r2_threshold=0.8,
                                  tau_bounds_ms=(0.2, 300)):
    """
    Extract per-event rise time and decay tau for a single .mat file's detected peaks.

    Returns (events_df, waveform_cache) where waveform_cache maps peak_idx -> dict with
    't_ms' (time relative to peak) and 'value' (baseline-subtracted trace), for plotting.
    """
    file_name = os.path.basename(mat_file)
    name_without_ext = os.path.splitext(file_name)[0]
    mat_arr = mat_to_arr(mat_file, name_without_ext)
    header = _get_mat_header(mat_file)
    control_pulse_window = parse_control_pulse_window(header)
    filtered_mat = bandpass_filter(mat_arr, 1, 3000, fs=fs, order=2)
    baseline = median_filter(filtered_mat, size=1000)
    sign = _sign_for_mode(mode)

    order = np.argsort(peak_indices)
    sorted_indices = np.array(peak_indices)[order]
    sorted_values = np.array(peak_values)[order]

    rows = []
    waveform_cache = {}
    n_events = len(sorted_indices)

    for i in range(n_events):
        peak_idx = int(sorted_indices[i])
        amplitude = float(sorted_values[i])
        prior_idx = int(sorted_indices[i - 1]) if i > 0 else None
        next_idx = int(sorted_indices[i + 1]) if i < n_events - 1 else None

        rise_ms, rise_flag = find_onset_and_rise_10_90(
            filtered_mat, baseline, peak_idx, prior_idx, fs, mode, search_back_ms
        )
        tau_ms, r2, decay_flag, _popt = fit_decay_tau(
            filtered_mat, baseline, peak_idx, next_idx, fs, mode,
            max_fit_ms, min_fit_ms, overlap_policy, r2_threshold, tau_bounds_ms
        )

        if control_pulse_window is not None:
            cp_start, cp_end = control_pulse_window
            back_samples = int(round(search_back_ms * fs / 1000.0))
            fwd_samples = int(round(max_fit_ms * fs / 1000.0))
            if (peak_idx - back_samples) <= cp_end and (peak_idx + fwd_samples) >= cp_start:
                decay_flag = decay_flag or 'control_pulse_overlap'
                rise_flag = rise_flag or 'control_pulse_overlap'

        include = (rise_flag is None) and (decay_flag is None)

        rows.append({
            'File_Name': file_name,
            'Peak_Index': peak_idx,
            'Peak_Time_ms': peak_idx * 1000.0 / fs,
            'Amplitude': amplitude,
            'Rise_10_90_ms': rise_ms,
            'Decay_Tau_ms': tau_ms,
            'Fit_R2': r2,
            'Rise_Flag': rise_flag,
            'Decay_Flag': decay_flag,
            'Include_In_Kinetics': include,
        })

        pre_samples = int(round(search_back_ms * fs / 1000.0))
        post_samples = int(round(max_fit_ms * fs / 1000.0))
        w_start = max(peak_idx - pre_samples, 0)
        w_end = min(peak_idx + post_samples, len(filtered_mat))
        waveform_cache[peak_idx] = {
            't_ms': (np.arange(w_start, w_end) - peak_idx) * 1000.0 / fs,
            'value': sign * (filtered_mat[w_start:w_end] - baseline[w_start:w_end]),
        }

    events_df = pd.DataFrame(rows, columns=[c for c in KINETICS_COLUMNS if c in
                              ['File_Name', 'Peak_Index', 'Peak_Time_ms', 'Amplitude',
                               'Rise_10_90_ms', 'Decay_Tau_ms', 'Fit_R2', 'Rise_Flag',
                               'Decay_Flag', 'Include_In_Kinetics']])
    print(f"  {file_name}: extracted kinetics for {n_events} events "
          f"({int(events_df['Include_In_Kinetics'].sum()) if n_events else 0} clean)")
    return events_df, waveform_cache


def extract_kinetics_per_cell(detected_data, cell_name, mode, fs=10000, **kwargs):
    """Extract kinetics for every file belonging to a single cell."""
    mat_files, detection_results = detected_data
    file_dfs = []
    waveform_cache = {}

    for j, (peak_values, peak_indices) in enumerate(detection_results):
        if peak_indices is None or len(peak_indices) == 0:
            continue
        events_df, wf = extract_kinetics_single_file(mat_files[j], peak_values, peak_indices, mode, fs, **kwargs)
        file_dfs.append(events_df)
        waveform_cache[os.path.basename(mat_files[j])] = wf

    if file_dfs:
        cell_df = pd.concat(file_dfs, ignore_index=True)
    else:
        cell_df = pd.DataFrame(columns=[c for c in KINETICS_COLUMNS
                                         if c not in ('Cell_Name', 'Condition', 'Mode')])
    cell_df.insert(0, 'Cell_Name', cell_name)
    return cell_df, waveform_cache


def extract_kinetics_all_cells(detected_data_list, parameters_dict=None, metadata=None,
                                cell_id_col='Cell', group_col='Condition', fs=10000, **kwargs):
    """
    Extract per-event kinetics for every cell in detected_data_list.

    Mode is resolved per-cell the same way the rest of the pipeline resolves it
    (via parameters_dict), defaulting to 'IPSC' since this module targets IPSC kinetics.

    Returns (kinetics_df, waveform_cache) where waveform_cache is keyed by
    (cell_name, file_name) -> {peak_idx: {'t_ms':..., 'value':...}}.
    """
    if parameters_dict is not None:
        parameters_dict = _sanitize_parameters_keep_sets(parameters_dict)
    mode_info = _map_modes_for_group(detected_data_list, parameters_dict, default_mode='IPSC')

    cell_names = get_cell_names(detected_data_list)
    metadata_dict = {}
    if metadata is not None:
        metadata_dict = dict(zip(metadata[cell_id_col], metadata[group_col]))

    cell_dfs = []
    waveform_cache = {}

    for i, (detected_data, cell_name) in enumerate(zip(detected_data_list, cell_names)):
        mode_str = mode_info[i][0] if i < len(mode_info) else 'IPSC'
        print(f"Extracting kinetics for cell {i + 1}/{len(detected_data_list)}: {cell_name} (mode={mode_str})")
        cell_df, wf = extract_kinetics_per_cell(detected_data, cell_name, mode_str, fs, **kwargs)
        cell_df['Mode'] = mode_str
        cell_df['Condition'] = metadata_dict.get(cell_name, 'Unknown')
        cell_dfs.append(cell_df)
        for file_name, file_wf in wf.items():
            waveform_cache[(cell_name, file_name)] = file_wf

    kinetics_df = pd.concat(cell_dfs, ignore_index=True) if cell_dfs else pd.DataFrame(columns=KINETICS_COLUMNS)
    kinetics_df = kinetics_df[[c for c in KINETICS_COLUMNS if c in kinetics_df.columns]]

    n_total = len(kinetics_df)
    n_clean = int(kinetics_df['Include_In_Kinetics'].sum()) if n_total else 0
    if n_total:
        print(f"\nKinetics extraction complete: {n_total} events across {len(cell_dfs)} cells, "
              f"{n_clean} ({100.0 * n_clean / n_total:.1f}%) clean (Include_In_Kinetics=True)")
    else:
        print("\nKinetics extraction complete: no events found")
    if n_total:
        print("Flag breakdown (Rise_Flag / Decay_Flag counts):")
        print(kinetics_df['Rise_Flag'].value_counts(dropna=False))
        print(kinetics_df['Decay_Flag'].value_counts(dropna=False))

    return kinetics_df, waveform_cache


def export_kinetics_events(kinetics_df, output_dir, date):
    """Export the per-event kinetics table to CSV, following the existing export naming convention."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{output_dir}/IPSC_kinetics_events_{date}.csv"
    kinetics_df.to_csv(filename, index=False)
    n_total = len(kinetics_df)
    n_clean = int(kinetics_df['Include_In_Kinetics'].sum()) if n_total else 0
    print(f"Exported {n_total} events ({n_clean} clean) to {filename}")
    return filename
