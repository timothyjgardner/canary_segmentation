"""Segment every syllable across all rows and overlay their pitch contours.

Uses the FFT-guided, zero-phase-bandpass + raw-trough-snap segmentation from
`segment_syllables.py`. Each pair of consecutive boundaries delimits one
syllable; we extract its pitch contour and overlay all of them, both aligned
to onset and time-normalized.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import segment_syllables as ss

N_NORM = 100  # resample points for the time-normalized view


def collect_syllables(df, snap=True):
    """Return list of dicts: one per syllable with pitch contour + timing."""
    sylls = []
    for r in sorted(df["row"].unique()):
        res = ss.segment_row(df[df["row"] == r], snap=snap)
        b = res["boundaries_idx"]
        pitch = res["pitch"]
        fs = res["fs"]
        for k in range(len(b) - 1):
            i0, i1 = b[k], b[k + 1]
            if i1 - i0 < 3:
                continue
            p = pitch[i0:i1]
            sylls.append({
                "row": r, "idx_in_row": k,
                "pitch": p,
                "t_ms": np.arange(len(p)) / fs * 1000.0,
                "dur_ms": (i1 - i0) / fs * 1000.0,
            })
    return sylls


def plot_overlay(df, sylls, fname, label, fs):
    durs = np.array([s["dur_ms"] for s in sylls])
    print(f"[{label}] n={len(sylls)}  dur mean={durs.mean():.1f} ms "
          f"sd={durs.std():.1f} min={durs.min():.1f} max={durs.max():.1f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # --- onset-aligned overlay ---
    for s in sylls:
        ax1.plot(s["t_ms"], s["pitch"], color="steelblue", alpha=0.08, lw=0.7)
    Lmin = min(len(s["pitch"]) for s in sylls)
    stack = np.vstack([s["pitch"][:Lmin] for s in sylls])
    tcom = np.arange(Lmin) / fs * 1000.0
    ax1.plot(tcom, stack.mean(0), color="crimson", lw=2.2, label="mean")
    ax1.set_title(f"Pitch contours, onset-aligned ({len(sylls)} syllables) - {label}")
    ax1.set_xlabel("time from onset (ms)")
    ax1.set_ylabel("pitch (kHz)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # --- time-normalized overlay (0-100% of syllable) ---
    xn = np.linspace(0, 1, N_NORM)
    norm = np.vstack([
        np.interp(xn, np.linspace(0, 1, len(s["pitch"])), s["pitch"])
        for s in sylls
    ])
    for row in norm:
        ax2.plot(xn * 100, row, color="seagreen", alpha=0.08, lw=0.7)
    m, sd = norm.mean(0), norm.std(0)
    ax2.plot(xn * 100, m, color="crimson", lw=2.2, label="mean")
    ax2.fill_between(xn * 100, m - sd, m + sd, color="crimson", alpha=0.2,
                     label="±1 SD")
    ax2.set_title(f"Pitch contours, time-normalized - {label}")
    ax2.set_xlabel("syllable phase (%)")
    ax2.set_ylabel("pitch (kHz)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname, dpi=130, bbox_inches="tight")
    print(f"saved {fname}")


def main():
    df = pd.read_csv(ss.CSV)
    fs = ss.segment_row(df[df["row"] == 1])["fs"]

    snapped = collect_syllables(df, snap=True)
    plot_overlay(df, snapped, "syllable_pitch_overlay.png",
                 "snapped to raw troughs", fs)

    unsnapped = collect_syllables(df, snap=False)
    plot_overlay(df, unsnapped, "syllable_pitch_overlay_nosnap.png",
                 "filtered-power troughs (no snap)", fs)


if __name__ == "__main__":
    main()
