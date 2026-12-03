"""Сквозная проверка API на контрольной ЭКГ 75 уд/мин и построение графиков."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/analyze")
    parser.add_argument("--save", type=Path, help="Сохранить графики в файл")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "test_data" / "raw_signal.txt"
    fs = 250
    with path.open("rb") as stream:
        response = requests.post(args.url, params={"fs": fs}, files={"file": stream}, timeout=30)
    response.raise_for_status()
    data = response.json()
    assert data["status"] == "success" and data["fs"] == fs
    raw = np.asarray(data["raw_signal"])
    filtered = np.asarray(data["filtered_signal"])
    peaks = np.asarray(data["detected_events"], dtype=int)
    features = data["calculated_features"]

    np.testing.assert_array_equal(raw, np.loadtxt(path))
    assert filtered.shape == raw.shape and np.isfinite(filtered).all()
    np.testing.assert_allclose(peaks, np.arange(125, 2500, 200), atol=2, rtol=0)
    np.testing.assert_allclose(features["mean_hr_bpm"], 75.0, atol=0.15, rtol=0)
    np.testing.assert_allclose(features["mean_r_amplitude"], filtered[peaks].mean())
    print(f"Найдено R-пиков: {peaks.size}. ЧСС: {features['mean_hr_bpm']:.2f} уд/мин. "
          f"Средняя амплитуда R: {features['mean_r_amplitude']:.4f} мВ.")

    time = np.arange(raw.size) / fs
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 6), constrained_layout=True)
    for ax, signal, title in zip(axes, [raw, filtered], ["Исходная ЭКГ", "ЭКГ после фильтрации"]):
        ax.plot(time, signal, linewidth=1.1, color="#195774")
        ax.scatter(time[peaks], signal[peaks], color="#ba472b", s=18, label="R-пики", zorder=3)
        ax.set(title=title, ylabel="Амплитуда, мВ")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Время, с")
    if args.save:
        fig.savefig(args.save, dpi=150)
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
