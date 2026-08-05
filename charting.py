"""
matplotlib chart rendering + simple per-point anomaly flagging. Trusted
server-side code (not the LLM sandbox in analysis.py). Dataset-agnostic:
everything here works off whatever DataFrame/columns it's handed, with
optional/best-effort labeling from a couple of conventional column names
(tool_number, cycle_idx, ts_utc/ts_epoch) rather than requiring them - a
datasource without those columns still gets a working, just less-labeled,
chart.

Shared by the generic agent-level tools (run_analysis, run_custom_code,
compare_periods, make_chart in agent.py) and by any datasource's own tools
(e.g. the SMT datasource's run_sql/check_cycle_anomaly).
"""
import base64
import io

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from analysis import flag_point_outliers

ANOMALY_Z_THRESH = 3.0  # per-point outlier threshold used to mark raw charts


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    if fig._suptitle is not None:
        fig.tight_layout(rect=[0, 0, 1, 0.90])  # reserve space so suptitle isn't clipped
    else:
        fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def chart_label(df: pd.DataFrame) -> str:
    """Best-effort 'Tool 301, Cycle 42 (2026-04-15 03:00:00)' fragment for
    chart titles. Degrades gracefully if tool_number/cycle_idx/ts_* weren't
    selected (or don't exist in this dataset at all), and doesn't claim a
    single tool/cycle if the query spans more than one."""
    if df is None or df.empty:
        return ""
    parts = []

    if "tool_number" in df.columns:
        tools = df["tool_number"].dropna().unique()
        if len(tools) == 1:
            parts.append(f"Tool {int(tools[0])}")
        elif len(tools) > 1:
            parts.append(f"Tools {', '.join(str(int(t)) for t in sorted(tools))}")

    if "cycle_idx" in df.columns:
        cycles = df["cycle_idx"].dropna().unique()
        if len(cycles) == 1:
            parts.append(f"Cycle {int(cycles[0])}")
        elif len(cycles) > 1:
            parts.append(f"Cycles {int(min(cycles))}\u2013{int(max(cycles))}")

    ts_part = None
    if "ts_utc" in df.columns and df["ts_utc"].notna().any():
        ts_part = str(df["ts_utc"].dropna().iloc[0])[:19]
    elif "ts_epoch" in df.columns and df["ts_epoch"].notna().any():
        ts_part = pd.to_datetime(df["ts_epoch"].dropna().iloc[0], unit="s").strftime("%Y-%m-%d %H:%M:%S")
    if ts_part:
        parts.append(ts_part)

    return ", ".join(parts)


def numeric_stats(df: pd.DataFrame, columns: list) -> dict:
    out = {}
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        out[col] = {
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
            "count": int(series.count()),
        }
    return out


def point_anomaly_mask_and_summary(df: pd.DataFrame, columns: list, z_thresh: float = ANOMALY_Z_THRESH):
    """Per-point z-score outlier check across the given columns. Returns
    (combined boolean mask or None, {col: flagged_count})."""
    if df.empty or not columns:
        return None, {}
    combined = np.zeros(len(df), dtype=bool)
    summary = {}
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        valid = series.notna().to_numpy()
        if not valid.any():
            continue
        col_mask = np.zeros(len(df), dtype=bool)
        col_mask[valid] = flag_point_outliers(series.to_numpy()[valid], z_thresh)
        if col_mask.any():
            summary[col] = int(col_mask.sum())
        combined |= col_mask
    return (combined if combined.any() else None), summary


def _highlight_anomalies(ax, ts, df: pd.DataFrame, columns: list, mask: np.ndarray):
    """Recolor the flagged points/segments red directly on each column's own
    line (instead of a background band), so it's obvious which trace and
    which exact points are anomalous. Isolated single-point anomalies get an
    explicit marker too, since a lone flagged point has no adjacent segment
    to color."""
    ts_arr = pd.DatetimeIndex(ts)
    labeled = False
    for col in columns:
        if col not in df.columns:
            continue
        values = df[col].to_numpy(dtype=float)
        highlighted = np.where(mask, values, np.nan)
        ax.plot(ts_arr, highlighted, color="#e63946", linewidth=0.8, zorder=3,
                label=f"flagged (|z| \u2265 {ANOMALY_Z_THRESH:g})" if not labeled else None)
        labeled = True
        ax.scatter(ts_arr[mask], values[mask], color="#e63946", s=12, zorder=4)


def make_chart(df: pd.DataFrame, columns: list, anomaly_mask: np.ndarray = None) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ts = pd.to_datetime(df["ts_utc"]) if "ts_utc" in df.columns else pd.to_datetime(df["ts_epoch"], unit="s")
    for col in columns:
        if col in df.columns:
            ax.plot(ts, df[col], label=col, linewidth=1.0)

    if anomaly_mask is not None and anomaly_mask.any():
        _highlight_anomalies(ax, ts, df, columns, anomaly_mask)

    label = chart_label(df)
    title = f"{label} \u2014 {', '.join(columns)}" if label else ", ".join(columns)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(", ".join(columns))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _fig_to_b64(fig)


def make_envelope_chart(env_result: dict, column: str, label: str = "") -> str:
    fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(9, 6.5))

    n = len(env_result["envelope"])
    t = np.arange(n) / env_result["sample_rate_hz"]
    ax_wave.plot(t, env_result["envelope"], linewidth=0.8, color="#8ecae6")

    band = env_result.get("band_applied_hz")
    band_note = f" ({band[0]:.0f}-{band[1]:.0f} Hz bandpass)" if band else " (unfiltered)"
    prefix = f"{label} \u2014 " if label else ""
    ax_wave.set_title(f"{prefix}{column} \u2014 envelope{band_note}")
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Envelope amplitude")
    ax_wave.grid(alpha=0.3)

    ax_spec.plot(env_result["env_freqs"], env_result["env_magnitude"], linewidth=1.0, color="#e63946")
    if env_result.get("dominant_envelope_frequency_hz") is not None:
        ax_spec.axvline(env_result["dominant_envelope_frequency_hz"], color="#e63946", linestyle="--", alpha=0.6,
                        label=f"repetition rate: {env_result['dominant_envelope_frequency_hz']:.2f} Hz")
        ax_spec.legend()
    ax_spec.set_title(f"{column} \u2014 envelope spectrum")
    ax_spec.set_xlabel("Frequency (Hz)")
    ax_spec.set_ylabel("Magnitude")
    ax_spec.grid(alpha=0.3)

    return _fig_to_b64(fig)


def make_fft_chart(fft_result: dict, column: str, label: str = "") -> str:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.plot(fft_result["freqs"], fft_result["magnitude"], linewidth=1.0)
    if fft_result.get("dominant_frequency_hz") is not None:
        ax.axvline(fft_result["dominant_frequency_hz"], color="red", linestyle="--", alpha=0.6,
                   label=f"dominant: {fft_result['dominant_frequency_hz']:.2f} Hz")
        ax.legend()
    prefix = f"{label} \u2014 " if label else ""
    ax.set_title(f"{prefix}{column} \u2014 frequency spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(alpha=0.3)
    return _fig_to_b64(fig)


def make_boxplot_chart(values, column: str, label: str = "") -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.boxplot(values, vert=True, patch_artist=True,
               boxprops=dict(facecolor="#8ecae6", alpha=0.7),
               medianprops=dict(color="#e63946", linewidth=1.5),
               flierprops=dict(marker="o", markersize=3, alpha=0.5))
    prefix = f"{label} \u2014 " if label else ""
    ax.set_title(f"{prefix}{column} \u2014 boxplot")
    ax.set_ylabel(column)
    ax.set_xticks([])
    ax.grid(alpha=0.3, axis="y")
    return _fig_to_b64(fig)


def make_histogram_chart(values, column: str, label: str = "") -> str:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.hist(values, bins=min(50, max(10, len(values) // 20)), color="#8ecae6", edgecolor="white")
    prefix = f"{label} \u2014 " if label else ""
    ax.set_title(f"{prefix}{column} \u2014 histogram")
    ax.set_xlabel(column)
    ax.set_ylabel("count")
    ax.grid(alpha=0.3, axis="y")
    return _fig_to_b64(fig)


def make_comparison_chart(a_vals, b_vals, sr_a: float, sr_b: float, column: str,
                          title_a: str, title_b: str, suptitle: str,
                          color_a: str = "#4f8cff", color_b: str = "#2a9d8f",
                          marker_color: str = "#e63946") -> str:
    """Side-by-side panels (not an overlay) since the two periods can be
    entirely different entities - the point is 'how does each actually
    look', not 'did one drift from the other'. Statistically flagged points
    (within that panel's own window) are always marked in red regardless of
    panel color, so red consistently means 'flagged point', not 'this whole
    panel is the anomaly' - titles/colors are the caller's call on what each
    panel actually represents."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)

    t_a = np.arange(len(a_vals)) / sr_a if sr_a else np.arange(len(a_vals))
    t_b = np.arange(len(b_vals)) / sr_b if sr_b else np.arange(len(b_vals))

    ax_a.plot(t_a, a_vals, linewidth=0.9, color=color_a)
    mask_a = flag_point_outliers(a_vals, ANOMALY_Z_THRESH)
    if mask_a.any():
        ax_a.scatter(t_a[mask_a], a_vals[mask_a], color=marker_color, s=16, zorder=3,
                     label=f"flagged points (|z| \u2265 {ANOMALY_Z_THRESH:g})")
        ax_a.legend(fontsize=8)
    ax_a.set_title(title_a)
    ax_a.set_xlabel("Seconds from period start")
    ax_a.set_ylabel(column)
    ax_a.grid(alpha=0.3)

    ax_b.plot(t_b, b_vals, linewidth=0.9, color=color_b)
    mask_b = flag_point_outliers(b_vals, ANOMALY_Z_THRESH)
    if mask_b.any():
        ax_b.scatter(t_b[mask_b], b_vals[mask_b], color=marker_color, s=16, zorder=3,
                     label=f"flagged points (|z| \u2265 {ANOMALY_Z_THRESH:g})")
        ax_b.legend(fontsize=8)
    ax_b.set_title(title_b)
    ax_b.set_xlabel("Seconds from period start")
    ax_b.grid(alpha=0.3)

    fig.suptitle(f"{column} \u2014 {suptitle}")
    return _fig_to_b64(fig)


def make_fft_comparison_chart(fft_a: dict, fft_b: dict, column: str,
                              title_a: str, title_b: str, suptitle: str,
                              color_a: str = "#4f8cff", color_b: str = "#2a9d8f") -> str:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.0), sharex=True, sharey=True)

    ax_a.plot(fft_a["freqs"], fft_a["magnitude"], linewidth=1.0, color=color_a)
    if fft_a.get("dominant_frequency_hz") is not None:
        ax_a.axvline(fft_a["dominant_frequency_hz"], color=color_a, linestyle="--", alpha=0.5,
                     label=f"peak: {fft_a['dominant_frequency_hz']:.2f} Hz")
        ax_a.legend(fontsize=8)
    ax_a.set_title(title_a)
    ax_a.set_xlabel("Frequency (Hz)")
    ax_a.set_ylabel("Magnitude")
    ax_a.grid(alpha=0.3)

    ax_b.plot(fft_b["freqs"], fft_b["magnitude"], linewidth=1.0, color=color_b)
    if fft_b.get("dominant_frequency_hz") is not None:
        ax_b.axvline(fft_b["dominant_frequency_hz"], color=color_b, linestyle="--", alpha=0.5,
                     label=f"peak: {fft_b['dominant_frequency_hz']:.2f} Hz")
        ax_b.legend(fontsize=8)
    ax_b.set_title(title_b)
    ax_b.set_xlabel("Frequency (Hz)")
    ax_b.grid(alpha=0.3)

    fig.suptitle(f"{column} \u2014 frequency spectrum: {suptitle}")
    return _fig_to_b64(fig)


def find_new_peaks(fft_a: dict, fft_b: dict, freq_tol_hz: float = 5.0, mag_ratio: float = 0.15) -> list:
    """Frequencies with a significant peak in b's spectrum but no comparable
    energy there in a's spectrum - a stronger signal than 'the dominant
    frequency moved', since a new peak (e.g. a bearing defect frequency) can
    sit well below the dominant frequency."""
    freqs_b, mags_b = fft_b["freqs"], fft_b["magnitude"]
    freqs_a, mags_a = fft_a["freqs"], fft_a["magnitude"]
    if len(mags_b) < 3 or len(mags_a) < 3:
        return []

    peak_idx, _ = find_peaks(mags_b)
    if len(peak_idx) == 0:
        return []

    threshold = mag_ratio * float(np.max(mags_b))
    new_peaks = []
    for i in peak_idx:
        if mags_b[i] < threshold:
            continue
        f = float(freqs_b[i])
        close_mask = np.abs(freqs_a - f) <= freq_tol_hz
        a_energy = float(np.max(mags_a[close_mask])) if np.any(close_mask) else 0.0
        if a_energy < threshold * 0.5:  # "new" = negligible energy in a, not just less
            new_peaks.append(round(f, 2))
    return sorted(new_peaks)[:8]


def compare_dataframes(df_a: pd.DataFrame, df_b: pd.DataFrame, columns: list, turn_state: dict,
                       mode: str = "neutral") -> dict:
    """Core of compare_periods/check_cycle_anomaly: time-domain + FFT
    comparison and overlay charts for any two raw row-level DataFrames.

    mode="neutral": a plain, non-judgmental comparison of two periods - used
    by compare_periods, where the caller picked two periods with no implied
    claim that either one is faulty. Panels are titled/colored as "Period A"/
    "Period B" in distinct-but-equal colors (blue/teal), and result keys are
    "period_a"/"period_b".

    mode="baseline_anomaly": used only by anomaly-baseline tools (e.g. the
    SMT datasource's check_cycle_anomaly), where b really is an entity that
    was already statistically flagged against a's population - so calling
    it "anomaly" and coloring it red is earned by the data, not assumed.
    Result keys are "baseline"/"anomaly" to match.

    Either way, individual statistically-flagged points within a panel are
    always marked in red - that convention means "this point is an outlier
    within its own window", independent of which mode picked the panel
    titles/colors."""
    from analysis import infer_sample_rate_hz, fft_analysis

    sr_a = infer_sample_rate_hz(df_a["ts_epoch"].to_numpy())
    sr_b = infer_sample_rate_hz(df_b["ts_epoch"].to_numpy())
    label_a, label_b = chart_label(df_a), chart_label(df_b)

    if mode == "baseline_anomaly":
        key_a, key_b = "baseline", "anomaly"
        title_a = f"baseline (normal)\n{label_a}" if label_a else "baseline (normal)"
        title_b = f"anomaly\n{label_b}" if label_b else "anomaly"
        suptitle, fft_suptitle = "baseline vs anomaly", "baseline vs anomaly"
        color_a, color_b = "#4f8cff", "#e63946"
    else:
        key_a, key_b = "period_a", "period_b"
        title_a = label_a or "Period A"
        title_b = label_b or "Period B"
        suptitle = fft_suptitle = f"{title_a} vs {title_b}"
        color_a, color_b = "#4f8cff", "#2a9d8f"

    _COMPARISON_STATS = ["mean", "std", "rms", "crest_factor", "kurtosis", "skewness", "peak_to_peak"]
    from analysis import run_registered_analysis

    comparisons = {}
    any_chart = False
    for col in columns:
        a_vals = pd.to_numeric(df_a[col], errors="coerce").dropna().to_numpy()
        b_vals = pd.to_numeric(df_b[col], errors="coerce").dropna().to_numpy()
        if len(a_vals) < 4 or len(b_vals) < 4:
            comparisons[col] = {"error": "Not enough numeric samples in one or both periods for this column."}
            continue

        time_domain = {}
        for name in _COMPARISON_STATS:
            a_val = run_registered_analysis(name, a_vals)
            b_val = run_registered_analysis(name, b_vals)
            if not isinstance(a_val, (int, float)) or not isinstance(b_val, (int, float)):
                continue
            pct_change = ((b_val - a_val) / a_val * 100) if a_val else None
            time_domain[name] = {
                key_a: round(a_val, 4),
                key_b: round(b_val, 4),
                "pct_change": round(pct_change, 1) if pct_change is not None else None,
            }

        fft_a = fft_analysis(a_vals, sr_a)
        fft_b = fft_analysis(b_vals, sr_b)

        freq_summary = None
        new_peaks = []
        if fft_a and fft_b:
            freq_summary = {
                f"{key_a}_dominant_hz": fft_a["dominant_frequency_hz"],
                f"{key_b}_dominant_hz": fft_b["dominant_frequency_hz"],
            }
            new_peaks = find_new_peaks(fft_a, fft_b)

            turn_state["charts"].append({
                "title": f"{col} \u2014 time series: {title_a.splitlines()[0]} vs {title_b.splitlines()[0]}",
                "base64": make_comparison_chart(a_vals, b_vals, sr_a, sr_b, col, title_a, title_b, suptitle,
                                                color_a=color_a, color_b=color_b),
            })
            turn_state["charts"].append({
                "title": f"{col} \u2014 frequency spectrum: {title_a.splitlines()[0]} vs {title_b.splitlines()[0]}",
                "base64": make_fft_comparison_chart(fft_a, fft_b, col, title_a, title_b, fft_suptitle,
                                                    color_a=color_a, color_b=color_b),
            })
            any_chart = True

        point_mask = flag_point_outliers(b_vals, ANOMALY_Z_THRESH)
        comparisons[col] = {
            "time_domain": time_domain,
            "frequency_domain": freq_summary,
            f"new_frequency_peaks_in_{key_b}_hz": new_peaks,
            f"flagged_points_in_{key_b}": int(point_mask.sum()),
        }

    return {"comparison": comparisons, "chart_added": any_chart}