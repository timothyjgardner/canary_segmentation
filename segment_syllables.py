"""Segment repeated syllables via FFT-derived periodicity + bandpassed power minima.

Pipeline (per song `row`):
  1. Build a uniformly sampled pitch & power trace (interpolate the few NaNs).
  2. FFT the (detrended) pitch contour and pick the spectral peak in the
     plausible syllable-rate band -> fundamental repetition frequency f0.
  3. Bandpass the total-power trace around f0.
  4. Minima of the filtered power define the syllable boundaries.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "USA5288_label17_early_post_pitch_derivative_wiener_entropy.csv"
# plausible syllable repetition rate (Hz). Canary syllables span a wide tempo
# range; fast trills can exceed 30 Hz, so allow up to 50 Hz.
RATE_BAND = (2.0, 50.0)


def interp_nans(y):
    y = y.astype(float).copy()
    nan = np.isnan(y)
    if nan.any():
        idx = np.arange(len(y))
        y[nan] = np.interp(idx[nan], idx[~nan], y[~nan])
    return y


def dominant_freq(sig, fs, band):
    """Return (f0, freqs, amp) of the strongest FFT component inside `band`."""
    sig = sig - np.mean(sig)
    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    f0 = freqs[mask][np.argmax(spec[mask])]
    return f0, freqs, spec


def bandpass(sig, fs, f0, frac=0.5, pad_periods=3.0):
    """Zero-phase Butterworth bandpass centered on f0 (+/- frac*f0).

    Edge-transient guard: reflection-pad the signal by `pad_periods` cycles
    before filtering, then trim. The filtfilt start/end transients then fall
    in the discarded padding rather than in the real data. `padtype=None`
    disables filtfilt's own (shorter) internal padding so the reflection pad
    is the only one in play.
    """
    lo = max(f0 * (1 - frac), 0.1)
    hi = min(f0 * (1 + frac), fs / 2 * 0.99)
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")

    npad = min(int(pad_periods * fs / f0), len(sig) - 1)
    padded = np.pad(sig, npad, mode="reflect")
    filt = filtfilt(b, a, padded, padtype=None)
    return filt[npad: npad + len(sig)]


def segment_row(sub, band=RATE_BAND, frac=0.5, edge_guard_periods=0.5,
                pad_periods=3.0, snap=True, snap_periods=0.5):
    sub = sub.sort_values("time_s")
    t = sub["time_s"].values
    fs = 1.0 / np.median(np.diff(t))
    pitch = interp_nans(sub["pitch_khz"].values)
    power = interp_nans(sub["total_power"].values)

    f0, freqs, spec = dominant_freq(pitch, fs, band)
    filt = bandpass(power, fs, f0, frac=frac, pad_periods=pad_periods)

    # minima of filtered power = boundaries; enforce min spacing ~ 0.6 period
    min_dist = int(0.6 * fs / f0)
    troughs, _ = find_peaks(-filt, distance=min_dist)

    # edge guard: discard boundaries within `edge_guard_periods` of either end,
    # where even the reflection-padded filter and the FFT estimate are least
    # trustworthy.
    guard = int(edge_guard_periods * fs / f0)
    troughs = troughs[(troughs >= guard) & (troughs < len(filt) - guard)]

    presnap = troughs.copy()  # filtered-power minima, before snapping

    # The narrowband filter is zero-phase (filtfilt), but it symmetrizes the
    # asymmetric power bursts, so its minima sit a few tens of ms off the true
    # (sharp) power troughs. Snap each boundary to the nearest raw-power minimum
    # within +/- snap_periods of f0 to remove that offset.
    if snap and len(troughs):
        half = int(snap_periods * fs / f0)
        snapped = []
        for bi in troughs:
            a = max(0, bi - half)
            b = min(len(power), bi + half + 1)
            snapped.append(a + int(np.argmin(power[a:b])))
        troughs = np.unique(snapped)

    return {
        "t": t, "fs": fs, "pitch": pitch, "power": power,
        "f0": f0, "period_ms": 1000.0 / f0, "freqs": freqs, "spec": spec,
        "filt": filt, "boundaries_idx": troughs, "boundaries_t": t[troughs],
        "presnap_idx": presnap, "presnap_t": t[presnap],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--frac", type=float, default=0.5,
                    help="bandpass half-width as fraction of f0")
    ap.add_argument("--pad-periods", type=float, default=3.0,
                    help="reflection-pad length (in f0 periods) before filtering")
    ap.add_argument("--edge-guard", type=float, default=0.5,
                    help="drop boundaries within this many periods of either end")
    ap.add_argument("--no-snap", action="store_true",
                    help="disable snapping boundaries to the nearest raw-power trough")
    ap.add_argument("--snap-periods", type=float, default=0.5,
                    help="snap search half-window, in f0 periods")
    ap.add_argument("--out-fig", default="syllable_segmentation.png")
    ap.add_argument("--out-csv", default="syllable_boundaries.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    rows = sorted(df["row"].unique())

    fig, axes = plt.subplots(len(rows), 2, figsize=(16, 2.2 * len(rows)),
                             gridspec_kw={"width_ratios": [1, 3]})
    all_bounds = []

    for i, r in enumerate(rows):
        res = segment_row(df[df["row"] == r], frac=args.frac,
                          edge_guard_periods=args.edge_guard,
                          pad_periods=args.pad_periods,
                          snap=not args.no_snap, snap_periods=args.snap_periods)
        f0 = res["f0"]

        # --- left: pitch FFT spectrum with picked peak ---
        axfft = axes[i, 0]
        m = res["freqs"] <= 30
        axfft.plot(res["freqs"][m], res["spec"][m], color="purple", lw=1)
        axfft.axvline(f0, color="red", ls="--", lw=1)
        axfft.set_title(f"row {r}: f0={f0:.2f} Hz ({res['period_ms']:.0f} ms)",
                        fontsize=9)
        axfft.set_ylabel("|FFT| pitch")
        if i == len(rows) - 1:
            axfft.set_xlabel("frequency (Hz)")

        # --- right: pitch + filtered power + boundaries (first 2 s) ---
        axt = axes[i, 1]
        t_ms = res["t"] * 1000
        win = res["t"] <= 2.0
        axt.plot(t_ms[win], res["pitch"][win], color="steelblue", lw=1,
                 label="pitch (kHz)")
        axt.set_ylabel("pitch (kHz)", color="steelblue")
        axt.tick_params(axis="y", labelcolor="steelblue")
        ax2 = axt.twinx()
        f = res["filt"]
        # raw (unsmoothed) power for debugging boundary placement
        rawn = res["power"] - np.mean(res["power"])
        ax2.plot(t_ms[win], rawn[win], color="gray", lw=0.7, alpha=0.55,
                 label="raw power (mean-sub)")
        ax2.plot(t_ms[win], f[win], color="darkorange", lw=1,
                 label="bandpassed power")
        ax2.set_ylabel("power", color="darkorange")
        ax2.tick_params(axis="y", labelcolor="darkorange")
        for bt in res["presnap_t"]:
            if bt <= 2.0:
                axt.axvline(bt * 1000, color="purple", lw=0.7, ls=":",
                            alpha=0.6)  # filtered-power minima (pre-snap)
        for bt in res["boundaries_t"]:
            if bt <= 2.0:
                axt.axvline(bt * 1000, color="green", lw=0.8,
                            alpha=0.7)  # snapped to raw trough
        axt.set_title(f"row {r}: {len(res['boundaries_t'])} syllables "
                      "(green=snapped, dotted=filtered min)", fontsize=8)
        if i == len(rows) - 1:
            axt.set_xlabel("time (ms)  [showing first 2 s]")

        for bt in res["boundaries_t"]:
            all_bounds.append({"row": r, "f0_hz": f0,
                               "period_ms": res["period_ms"], "boundary_s": bt})

    fig.suptitle("FFT-guided syllable segmentation (green = boundaries)", y=1.0)
    plt.tight_layout()
    plt.savefig(args.out_fig, dpi=130, bbox_inches="tight")

    bounds_df = pd.DataFrame(all_bounds)
    bounds_df.to_csv(args.out_csv, index=False)
    print(f"saved {args.out_fig} and {args.out_csv}")
    print(bounds_df.groupby("row").agg(
        n_boundaries=("boundary_s", "size"),
        f0_hz=("f0_hz", "first"),
        period_ms=("period_ms", "first")))


if __name__ == "__main__":
    main()
