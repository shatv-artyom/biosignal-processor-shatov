"""Фильтрация и анализ одного равномерно дискретизированного отведения ЭКГ."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfilt

from config import (
    BANDPASS_ORDER, DEFAULT_FS_HZ, ENERGY_FRACTION, HIGH_CUT_HZ, LOW_CUT_HZ,
    MIN_RR_SECONDS, PEAK_ENERGY_QUANTILE, QRS_WINDOW_SECONDS, R_SEARCH_SECONDS,
)


def filter_signal(raw_data: np.ndarray, fs: float) -> np.ndarray:
    """Полосовой фильтр Баттерворта суммарного четвёртого порядка."""
    data = np.asarray(raw_data, dtype=float)
    if not np.isfinite(fs) or fs <= 2 * HIGH_CUT_HZ:
        raise ValueError("Для верхней границы 100 Гц требуется конечная fs > 200 Гц.")
    if data.ndim != 1 or data.size < 3 or not np.isfinite(data).all():
        raise ValueError("Ожидается одномерная запись минимум из трёх конечных чисел.")
    # Полосовое преобразование удваивает порядок низкочастотного прототипа.
    sos = butter(BANDPASS_ORDER // 2, [LOW_CUT_HZ, HIGH_CUT_HZ],
                 btype="bandpass", fs=fs, output="sos")
    centered = data - data[0]
    return sosfilt(sos, centered)


def detect_events(filtered_data: np.ndarray, fs: float) -> list[int]:
    """Найти комплексы по энергии наклона и уточнить вершины положительных R."""
    width = max(1, round(QRS_WINDOW_SECONDS * fs))
    if filtered_data.size <= width or np.ptp(filtered_data) == 0:
        return []
    slope = np.diff(filtered_data, prepend=filtered_data[0])
    energy = uniform_filter1d(slope ** 2, size=width, mode="constant")
    spacing = max(1, round(MIN_RR_SECONDS * fs))
    candidates, _ = find_peaks(energy, distance=spacing)
    if not candidates.size:
        return []
    floor = np.median(energy)
    reference = np.quantile(energy[candidates], PEAK_ENERGY_QUANTILE)
    threshold = floor + ENERGY_FRACTION * max(0.0, reference - floor)
    radius = max(1, round(R_SEARCH_SECONDS * fs))
    peaks = []
    for candidate in candidates[energy[candidates] > threshold]:
        start = max(0, candidate - radius)
        stop = min(filtered_data.size, candidate + radius + 1)
        peak = int(start + np.argmax(filtered_data[start:stop]))
        if not (0 < peak < filtered_data.size - 1 and
                filtered_data[peak] >= filtered_data[peak - 1] and
                filtered_data[peak] >= filtered_data[peak + 1]):
            continue
        if peaks and peak - peaks[-1] < spacing:
            if filtered_data[peak] > filtered_data[peaks[-1]]:
                peaks[-1] = peak
        else:
            peaks.append(peak)
    return peaks


def extract_features(filtered_data: np.ndarray, event_indices: list[int], fs: float) -> dict:
    """ЧСС по среднему RR и среднее значение фильтрованной ЭКГ в R-пиках."""
    rr = np.diff(event_indices) / fs
    return {
        "mean_hr_bpm": float(60 / rr.mean()) if rr.size else None,
        "mean_r_amplitude": float(np.mean(filtered_data[event_indices])) if event_indices else None,
    }


def process_biosignal(raw_signal_list, fs: float = DEFAULT_FS_HZ) -> dict:
    raw = np.asarray(raw_signal_list, dtype=float)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            filtered = filter_signal(raw, fs)
            if not np.isfinite(filtered).all():
                raise ValueError("Фильтр неустойчив для заданных данных и fs.")
            events = detect_events(filtered, fs)
            features = extract_features(filtered, events, fs)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Числа слишком велики для вычислений.") from exc
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
