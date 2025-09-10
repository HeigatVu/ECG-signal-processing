import numpy as np
from define import *
import wfdb
import os


def clustering(data):
    positive_point = np.where(data == 1)[0]
    beat = []
    if len(positive_point) > 5:
        cluster = np.array([positive_point[0]])
        for i in range(1, len(positive_point)):
            if positive_point[i] - cluster[-1] > 0.08 * FREQUENCY_SAMPLING or i == len(positive_point) - 1:
                if i == len(positive_point) - 1:
                    cluster = np.append(cluster, positive_point[i])
                if cluster.shape[0] > 5:
                    beat.append(int(np.mean(cluster)))
                cluster = np.array([positive_point[i]])
            else:
                cluster = np.append(cluster, positive_point[i])

    return np.asarray(beat)


def evaluate(file, predicted, dataset, ec57=False):
    header = wfdb.rdheader(dataset + file)
    signal_length = header.sig_len
    annotation = wfdb.rdann(dataset + file, 'atr')
    # if file.split('.')[1] == '1':
    #     annotation = wfdb.rdann(LTDB_DIR + file, 'atr', )
    # else:
    #     annotation = wfdb.rdann(LTDB_DIR + file, 'atr', )

    fs = header.fs
    if fs != FREQUENCY_SAMPLING:
        signal_length = int(FREQUENCY_SAMPLING / fs * signal_length)
        annotation.sample = annotation.sample * FREQUENCY_SAMPLING / fs
        annotation.sample = annotation.sample.astype('int')

    # condition = np.isin(annotation.symbol, ['+', '~', '|', '[', '!', ']', '"', 's', 'x'], invert=True)
    condition = np.isin(annotation.symbol,
                        ['[', '!', ']', 'x', '(', ')', 'p', 't', 'u', '`', '\'',
                         '^', '|', '~', '+', 's', 'T', '*', 'D', '=', '"', '@'], invert=True)
    sample = np.extract(condition, annotation.sample)
    cluster = clustering(np.expand_dims(predicted[0:, 1], axis=1)) + int(0.1 * FREQUENCY_SAMPLING)
    window = int(0.075 * FREQUENCY_SAMPLING)

    if ec57:
        ann_dir = TEMP_DIR + dataset.split('/')[-2] + '/'
        symbol = ['N' for _ in range(sample.shape[0])]
        symbol = np.asarray(symbol)
        wfdb.wrann(file, extension='atr', sample=sample, symbol=symbol, write_dir=ann_dir, fs=250)
        symbol = ['N' for _ in range(cluster.shape[0])]
        symbol = np.asarray(symbol)
        wfdb.wrann(file, extension='pred', sample=cluster, symbol=symbol, write_dir=ann_dir, fs=250)
        return

    recording = np.zeros(signal_length, dtype='int32')
    detection = np.zeros(signal_length, dtype='int32')

    np.put(recording, sample, 1)
    np.put(detection, cluster, 1)

    true_positive = 0
    false_positive = 0
    false_negative = 0

    for i in range(len(sample)):
        if sum(detection[sample[i] - window:sample[i] + window + 1]) > 0:
            true_positive = true_positive + 1
        else:
            false_negative = false_negative + 1
    for i in range(len(cluster)):
        if sum(recording[cluster[i] - window:cluster[i] + window + 1]) == 0:
            false_positive = false_positive + 1

    sensitivity = true_positive / (true_positive + false_negative)
    positive_value = true_positive / (true_positive + false_positive)

    return true_positive, false_negative, false_positive, sensitivity, positive_value


# -----------------------------
# Heart rate utilities
# -----------------------------

def _extract_ground_truth_samples(file: str, dataset: str):
    header = wfdb.rdheader(dataset + file)
    annotation = wfdb.rdann(dataset + file, 'atr')
    fs = header.fs
    if fs != FREQUENCY_SAMPLING:
        annotation.sample = annotation.sample * FREQUENCY_SAMPLING / fs
        annotation.sample = annotation.sample.astype('int')
    condition = np.isin(annotation.symbol,
                        ['[', '!', ']', 'x', '(', ')', 'p', 't', 'u', '`', '\'',
                         '^', '|', '~', '+', 's', 'T', '*', 'D', '=', '"', '@'], invert=True)
    return np.extract(condition, annotation.sample)


def _extract_predicted_clusters(predicted: np.ndarray) -> np.ndarray:
    # predicted: [N, 2] softmax-rounded; use channel 1 as positive class
    return clustering(np.expand_dims(predicted[0:, 1], axis=1)) + int(0.1 * FREQUENCY_SAMPLING)


def heart_rate_series_from_peaks(peak_samples: np.ndarray, fs: int = FREQUENCY_SAMPLING) -> np.ndarray:
    """Compute instantaneous heart rate (bpm) from R-peak sample indices.

    Returns an array of bpm values aligned with the intervals between consecutive peaks:
    bpm[i] corresponds to interval (peak[i] -> peak[i+1]).
    """
    if peak_samples is None or peak_samples.shape[0] < 2:
        return np.asarray([])
    rr_intervals_samples = np.diff(peak_samples).astype('float64')
    rr_intervals_seconds = rr_intervals_samples / float(fs)
    bpm = 60.0 / rr_intervals_seconds
    return bpm


def heart_rate_summary(bpm_series: np.ndarray) -> dict:
    if bpm_series.size == 0:
        return {
            'mean_bpm': np.nan,
            'median_bpm': np.nan,
            'std_bpm': np.nan,
            'min_bpm': np.nan,
            'max_bpm': np.nan,
        }
    return {
        'mean_bpm': float(np.mean(bpm_series)),
        'median_bpm': float(np.median(bpm_series)),
        'std_bpm': float(np.std(bpm_series)),
        'min_bpm': float(np.min(bpm_series)),
        'max_bpm': float(np.max(bpm_series)),
    }


def match_predicted_to_true(true_peaks: np.ndarray, pred_peaks: np.ndarray, window_samples: int) -> tuple:
    """Match predicted peaks to closest true peaks within a window.

    Returns
    - matched_true_indices: indices in true_peaks that have a matched prediction
    - matched_pred_indices: indices in pred_peaks matched to the above
    """
    if true_peaks.size == 0 or pred_peaks.size == 0:
        return np.asarray([], dtype=int), np.asarray([], dtype=int)

    true_used = np.zeros(true_peaks.shape[0], dtype=bool)
    matched_true = []
    matched_pred = []
    # For each prediction, find nearest true within window
    for j, p in enumerate(pred_peaks):
        # binary search neighborhood could be used; for simplicity, linear scan within window
        # restrict to candidates within window
        left = p - window_samples
        right = p + window_samples
        candidates = np.where((true_peaks >= left) & (true_peaks <= right))[0]
        if candidates.size == 0:
            continue
        # choose closest unused true
        distances = np.abs(true_peaks[candidates] - p)
        order = np.argsort(distances)
        selected = None
        for k in order:
            idx = candidates[k]
            if not true_used[idx]:
                selected = idx
                break
        if selected is None:
            continue
        true_used[selected] = True
        matched_true.append(selected)
        matched_pred.append(j)
    return np.asarray(matched_true, dtype=int), np.asarray(matched_pred, dtype=int)


def evaluate_heart_rate(file: str, predicted: np.ndarray, dataset: str, within_bpm: float = 5.0) -> dict:
    """Compute heart rate metrics comparing prediction vs ground truth.

    Metrics include:
    - mean/median BPM (true and predicted)
    - MAE (bpm) between instantaneous BPM series (on matched intervals)
    - MAPE (%) between instantaneous BPM series (on matched intervals)
    - accuracy_within_X_bpm: percent intervals with abs error <= within_bpm
    """
    true_peaks = _extract_ground_truth_samples(file, dataset)
    pred_peaks = _extract_predicted_clusters(predicted)
    window = int(0.075 * FREQUENCY_SAMPLING)

    # Compute BPM series
    true_bpm = heart_rate_series_from_peaks(true_peaks, FREQUENCY_SAMPLING)
    pred_bpm = heart_rate_series_from_peaks(pred_peaks, FREQUENCY_SAMPLING)

    # To fairly compare instantaneous HR, align intervals via peak matching.
    # Align on peaks, then derive intervals for matched consecutive true peaks
    matched_true_idx, matched_pred_idx = match_predicted_to_true(true_peaks, pred_peaks, window)

    # Use matched intervals where both consecutive peaks exist
    # Build indices for intervals ending at matched peaks (i -> i+1) when both endpoints matched in order.
    def intervals_from_matches(peak_indices: np.ndarray, matched_indices: np.ndarray) -> np.ndarray:
        if matched_indices.size < 2:
            return np.asarray([])
        # take consecutive matched peaks to form intervals
        consecutive_mask = (np.diff(matched_indices) == 1)
        starts = matched_indices[:-1][consecutive_mask]
        ends = matched_indices[1:][consecutive_mask]
        intervals = peak_indices[ends] - peak_indices[starts]
        return intervals.astype('float64')

    true_rr = intervals_from_matches(true_peaks, matched_true_idx)
    pred_rr = intervals_from_matches(pred_peaks, matched_pred_idx)

    # Convert to BPM series on the aligned intervals
    if true_rr.size == 0 or pred_rr.size == 0:
        aligned_true_bpm = np.asarray([])
        aligned_pred_bpm = np.asarray([])
    else:
        # Ensure equal length (should be by construction)
        m = min(true_rr.size, pred_rr.size)
        true_rr = true_rr[:m]
        pred_rr = pred_rr[:m]
        aligned_true_bpm = 60.0 / (true_rr / float(FREQUENCY_SAMPLING))
        aligned_pred_bpm = 60.0 / (pred_rr / float(FREQUENCY_SAMPLING))

    # Error metrics
    if aligned_true_bpm.size == 0:
        mae_bpm = np.nan
        mape = np.nan
        acc_within = np.nan
    else:
        errors = np.abs(aligned_pred_bpm - aligned_true_bpm)
        mae_bpm = float(np.mean(errors))
        # Avoid division by zero in MAPE (exclude near-zero bpm which is physiologically implausible)
        valid = aligned_true_bpm > 1e-6
        if np.any(valid):
            mape = float(np.mean(errors[valid] / aligned_true_bpm[valid]) * 100.0)
        else:
            mape = np.nan
        acc_within = float(np.mean(errors <= within_bpm))

    true_summary = heart_rate_summary(true_bpm)
    pred_summary = heart_rate_summary(pred_bpm)

    return {
        'true_mean_bpm': true_summary['mean_bpm'],
        'true_median_bpm': true_summary['median_bpm'],
        'pred_mean_bpm': pred_summary['mean_bpm'],
        'pred_median_bpm': pred_summary['median_bpm'],
        'mae_bpm': mae_bpm,
        'mape_percent': mape,
        'accuracy_within_{}_bpm'.format(int(within_bpm)): acc_within,
        'num_true_peaks': int(true_peaks.size),
        'num_pred_peaks': int(pred_peaks.size),
    }
