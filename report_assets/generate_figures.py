#!/usr/bin/env python3
"""Generate reproducible publication-quality figures from saved SUMO test results.

Reads read-only source CSVs in ``SUMO Simulation/results/`` and writes four PNG
figures to ``report_assets/`` without modifying any upstream simulation outputs.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Ensure Matplotlib uses a writable cache directory in sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_cogs188"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "SUMO Simulation" / "results"
TEST_CSV = RESULTS_DIR / "test.csv"
SUMMARY_CSV = RESULTS_DIR / "summary.csv"
OUT_DIR = Path(__file__).resolve().parent

METHODS = ["static", "traffic_aware", "epsilon_greedy"]
METHOD_LABELS = {
    "static": "Static A*",
    "traffic_aware": "Traffic-aware A*",
    "epsilon_greedy": "ε-greedy (frozen)",
}
METHOD_COLORS = {
    "static": "#4C72B0",
    "traffic_aware": "#DD8452",
    "epsilon_greedy": "#55A868",
}
TIMEOUT_COLOR = "#C44E52"

CONTEXT_LABELS = {
    "laguardia-wooster": "LaGuardia → Wooster",
    "waverly-bleecker": "Waverly → Bleecker",
    "spring-bleecker": "Spring → Bleecker",
}


def load_and_verify() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load test.csv and verify recalculated aggregates match summary.csv."""
    df = pd.read_csv(TEST_CSV)
    summary_df = pd.read_csv(SUMMARY_CSV)

    for _, row in summary_df.iterrows():
        cond = row["traffic_condition"]
        method = row["method"]
        sub = df[df["method"] == method]
        if cond != "all":
            sub = sub[sub["traffic_condition"] == cond]
        comp = sub[sub["status"] == "completed"]
        assert len(sub) == int(row["requests"]), f"Count mismatch for {cond}/{method}"
        assert len(comp) == int(row["completed"]), f"Completed mismatch for {cond}/{method}"
        assert np.isclose(comp["pickup_wait_s"].mean(), row["mean_pickup_wait_s"], atol=1e-6)
        assert np.isclose(comp["drive_s"].mean(), row["mean_drive_s"], atol=1e-6)
        assert np.isclose(comp["stopped_in_traffic_s"].mean(), row["mean_stopped_in_traffic_s"], atol=1e-6)
        assert np.isclose(sub["planning_ms"].mean(), row["mean_planning_ms"], atol=1e-5)

    return df, summary_df


def configure_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 8.8,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def make_fig1_completion(df: pd.DataFrame) -> Path:
    """Figure 1: Pickup completion rate and timeouts overall and by traffic condition."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Left panel: Overall (N = 48 per method)
    ax = axes[0]
    x = np.arange(len(METHODS))
    comp_rates, comp_counts, timeout_counts = [], [], []
    for m in METHODS:
        sub = df[df["method"] == m]
        c = int((sub["status"] == "completed").sum())
        t = int((sub["status"] == "timeout").sum())
        comp_counts.append(c)
        timeout_counts.append(t)
        comp_rates.append(100.0 * c / len(sub))

    ax.axhline(100, color="#999999", linestyle=":", linewidth=1.0, zorder=1)
    bars = ax.bar(
        x, comp_rates, width=0.54, color=[METHOD_COLORS[m] for m in METHODS],
        edgecolor="#222222", linewidth=0.8, zorder=2,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_ylim(0, 122)
    ax.set_ylabel("Completion Rate (% of all 48 requests)")
    ax.set_title("A. Overall Completion Rate (N = 48 / method)")

    for idx, bar in enumerate(bars):
        c, t, pct = comp_counts[idx], timeout_counts[idx], comp_rates[idx]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 2.5,
            f"{pct:.2f}%\n({c}/48, {t} TO)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=4,
        )

    # Right panel: By traffic condition (n = 24 per method & condition)
    ax2 = axes[1]
    conditions = ["light_demand", "slow_corridor"]
    cond_names = {
        "light_demand": "Light Demand\n(n = 24 / method)",
        "slow_corridor": "Slow Corridor\n(n = 24 / method)",
    }
    xc = np.arange(len(conditions))
    width = 0.25

    ax2.axhline(100, color="#999999", linestyle=":", linewidth=1.0, zorder=1)
    for i, m in enumerate(METHODS):
        rates, counts = [], []
        for cond in conditions:
            sub = df[(df["method"] == m) & (df["traffic_condition"] == cond)]
            c = int((sub["status"] == "completed").sum())
            rates.append(100.0 * c / len(sub))
            counts.append((c, len(sub)))
        offset = (i - 1) * width
        b = ax2.bar(
            xc + offset, rates, width=width, label=METHOD_LABELS[m],
            color=METHOD_COLORS[m], edgecolor="#222222", linewidth=0.8, zorder=2,
        )
        for j, rect in enumerate(b):
            c, n = counts[j]
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                rates[j] + 2.2,
                f"{rates[j]:.1f}%\n({c}/{n})",
                ha="center",
                va="bottom",
                fontsize=8.0,
                bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
                zorder=4,
            )

    ax2.set_xticks(xc)
    ax2.set_xticklabels([cond_names[c] for c in conditions])
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Completion Rate (% of requests)")
    ax2.set_title("B. Completion Rate by Traffic Condition")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle("SUMO Pickup Completion Reliability Across Held-Out Test Scenarios (450 s Timeout)")
    fig.text(
        0.5,
        0.01,
        "Source: SUMO Simulation/results/test.csv (N = 144 test runs). All non-completions were 450 s timeouts ('TO').",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = OUT_DIR / "fig1_completion_reliability.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig2_wait_time(df: pd.DataFrame) -> Path:
    """Figure 2: Completed-only pickup wait distributions, means/medians, and time decomposition."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Left panel: Completed-only pickup waiting time
    ax = axes[0]
    comp_groups = [df[(df["method"] == m) & (df["status"] == "completed")]["pickup_wait_s"].values for m in METHODS]
    positions = np.arange(1, len(METHODS) + 1)

    bp = ax.boxplot(
        comp_groups, positions=positions, widths=0.42, patch_artist=True, showfliers=False,
        medianprops={"color": "#111111", "linewidth": 2.0},
        whiskerprops={"color": "#444444", "linewidth": 1.1},
        capprops={"color": "#444444", "linewidth": 1.1},
    )
    for patch, m in zip(bp["boxes"], METHODS):
        patch.set_facecolor(METHOD_COLORS[m])
        patch.set_alpha(0.35)
        patch.set_edgecolor("#222222")

    rng = np.random.default_rng(188)
    for pos, m, vals in zip(positions, METHODS, comp_groups):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            np.full_like(vals, pos, dtype=float) + jitter, vals,
            color=METHOD_COLORS[m], edgecolor="#222222", linewidth=0.4, s=26, alpha=0.82, zorder=3,
        )
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        ax.scatter([pos], [mean_v], marker="D", s=58, color="#FFD700", edgecolor="#111111", linewidth=1.0, zorder=5)
        ax.text(
            pos, 464, f"n = {len(vals)}/48\nMean: {mean_v:.2f} s\nMed: {med_v:.1f} s",
            ha="center", va="bottom", fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )

    ax.axhline(450, color=TIMEOUT_COLOR, linestyle="--", linewidth=1.2, label="Timeout limit (450 s)")
    ax.scatter([], [], marker="D", s=55, color="#FFD700", edgecolor="#111111", label="Completed-only mean")
    ax.plot([], [], color="#111111", linewidth=2.0, label="Completed-only median")
    ax.set_xticks(positions)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_ylim(0, 555)
    ax.set_ylabel("Passenger Pickup Waiting Time (s)")
    ax.set_title("A. Completed-Only Wait Distribution & Summary")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), frameon=True, facecolor="white", framealpha=0.94, fontsize=8.3)

    # Right panel: Time decomposition among completed pickups
    ax2 = axes[1]
    x = np.arange(len(METHODS))
    moving_means, stopped_means, insert_means, total_means = [], [], [], []
    for m in METHODS:
        comp = df[(df["method"] == m) & (df["status"] == "completed")]
        insert_delay = comp["departure_s"] - comp["request_s"]
        stopped = comp["stopped_in_traffic_s"]
        moving = comp["drive_s"] - stopped
        insert_means.append(float(insert_delay.mean()))
        stopped_means.append(float(stopped.mean()))
        moving_means.append(float(moving.mean()))
        total_means.append(float(comp["pickup_wait_s"].mean()))

    w = 0.50
    ax2.bar(x, moving_means, width=w, label="Moving drive time (drive_s − stopped)", color="#4C72B0", edgecolor="#222222", linewidth=0.7)
    ax2.bar(x, stopped_means, bottom=moving_means, width=w, label="Stopped in traffic (SUMO waitingTime)", color="#DD8452", edgecolor="#222222", linewidth=0.7)
    bottom2 = np.array(moving_means) + np.array(stopped_means)
    ax2.bar(x, insert_means, bottom=bottom2, width=w, label="Insertion delay (departure_s − request_s)", color="#8172B3", edgecolor="#222222", linewidth=0.7)

    for idx in range(len(METHODS)):
        ax2.text(
            x[idx], total_means[idx] + 4.0,
            f"Total: {total_means[idx]:.2f} s\n({100.0 * stopped_means[idx] / total_means[idx]:.1f}% stopped)",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax2.set_ylim(0, 275)
    ax2.set_ylabel("Mean Time Among Completed Requests (s)")
    ax2.set_title("B. Decomposition of Completed Pickup Wait")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    fig.suptitle("Completed-Only Pickup Waiting Time and Traffic Delay Breakdown")
    fig.text(
        0.5,
        0.01,
        "Note: Means/medians exclude timed-out requests (>450 s): 5 for Static A*, 8 for Traffic-aware A*, and 2 for ε-greedy.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = OUT_DIR / "fig2_wait_time_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig3_conditions(df: pd.DataFrame) -> Path:
    """Figure 3: Comparison across light_demand and slow_corridor conditions."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.0, 1.35]})

    conditions = ["light_demand", "slow_corridor"]
    cond_titles = {
        "light_demand": "Light Demand\n(6–10 background vehicles)",
        "slow_corridor": "Slow Corridor\n(0.23–0.49x speed, 13–20 bg)",
    }
    xc = np.arange(len(conditions))
    width = 0.25

    # Panel A: Completed-only mean pickup wait by condition
    ax = axes[0]
    for i, m in enumerate(METHODS):
        means, counts = [], []
        for cond in conditions:
            sub = df[(df["method"] == m) & (df["traffic_condition"] == cond)]
            comp = sub[sub["status"] == "completed"]
            means.append(float(comp["pickup_wait_s"].mean()))
            counts.append((len(comp), len(sub)))
        offset = (i - 1) * width
        bars = ax.bar(
            xc + offset, means, width=width, label=METHOD_LABELS[m],
            color=METHOD_COLORS[m], edgecolor="#222222", linewidth=0.8,
        )
        for j, rect in enumerate(bars):
            c, n = counts[j]
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                means[j] + 4.5,
                f"{means[j]:.2f} s\n(n={c}/{n})",
                ha="center", va="bottom", fontsize=7.8,
            )

    ax.set_xticks(xc)
    ax.set_xticklabels([cond_titles[c] for c in conditions], fontsize=8.8)
    ax.set_ylim(0, 295)
    ax.set_ylabel("Completed-Only Mean Pickup Wait (s)")
    ax.set_title("A. Completed-Only Mean Wait by Condition")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)

    # Panel B: Context-level mean pickup wait (completed)
    ax2 = axes[1]
    contexts = ["laguardia-wooster", "waverly-bleecker", "spring-bleecker"]
    short_ctx = {
        "laguardia-wooster": "LaGuardia",
        "waverly-bleecker": "Waverly",
        "spring-bleecker": "Spring",
    }
    sub_labels, bar_positions = [], []
    pos_cursor = 0.0
    for ctx_prefix in contexts:
        for cond in conditions:
            sub_labels.append(f"{short_ctx[ctx_prefix]}\n({'Light' if cond == 'light_demand' else 'Slow'})")
            bar_positions.append(pos_cursor)
            pos_cursor += 1.05
        pos_cursor += 0.40

    xp = np.array(bar_positions)
    w2 = 0.27
    for i, m in enumerate(METHODS):
        vals, comp_labels = [], []
        for ctx_prefix in contexts:
            for cond in conditions:
                sub = df[(df["method"] == m) & (df["context"] == f"{ctx_prefix}/{cond}")]
                comp = sub[sub["status"] == "completed"]
                if len(comp) > 0:
                    vals.append(float(comp["pickup_wait_s"].mean()))
                    comp_labels.append(f"{len(comp)}/8" if len(comp) < 8 else "")
                else:
                    vals.append(0.0)
                    comp_labels.append("0/8")
        offset = (i - 1) * w2
        bars = ax2.bar(
            xp + offset, vals, width=w2, label=METHOD_LABELS[m],
            color=METHOD_COLORS[m], edgecolor="#222222", linewidth=0.7,
        )
        for j, rect in enumerate(bars):
            lbl = comp_labels[j]
            if lbl:
                is_zero = lbl == "0/8"
                ax2.text(
                    rect.get_x() + rect.get_width() / 2,
                    12.0 if is_zero else vals[j] + 7.0,
                    "0/8\nTO" if is_zero else lbl,
                    ha="center", va="bottom", fontsize=7.0,
                    color=TIMEOUT_COLOR if is_zero else "#222222",
                    fontweight="bold" if is_zero else "normal",
                    bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.85} if is_zero else None,
                )

    ax2.axhline(450, color=TIMEOUT_COLOR, linestyle="--", linewidth=1.0, label="Timeout (450 s)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(sub_labels, fontsize=8.3)
    ax2.set_ylim(0, 505)
    ax2.set_ylabel("Completed-Only Mean Pickup Wait (s)")
    ax2.set_title("B. Mean Wait by Pickup Location & Condition (n ≤ 8 each)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    fig.suptitle("Traffic-Condition Effects and Scenario-Level Heterogeneity (Survivorship Bias Explained)")
    fig.text(
        0.5,
        0.01,
        "In slow_corridor, Static A* (3/8) and Traffic-aware A* (0/8) frequently timed out on Spring→Bleecker, lowering their aggregate completed-only means.",
        ha="center",
        fontsize=8.4,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = OUT_DIR / "fig3_traffic_condition_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig4_paired(df: pd.DataFrame) -> Path:
    """Figure 4: Paired waiting-time differences vs. Static A* and outcome concordance."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    piv_status = df.pivot(index="request_id", columns="method", values="status")
    piv_wait = df.pivot(index="request_id", columns="method", values="pickup_wait_s")
    meta = df.drop_duplicates("request_id").set_index("request_id")[["context", "traffic_condition"]]

    # Left panel: Paired differences (Method - Static A*) for jointly completed requests
    ax = axes[0]
    comparisons = [
        ("traffic_aware", "Traffic-aware A* − Static A*"),
        ("epsilon_greedy", "ε-greedy − Static A*"),
    ]
    ctx_colors = {
        "laguardia-wooster": "#C44E52",
        "waverly-bleecker": "#4C72B0",
        "spring-bleecker": "#55A868",
    }

    y_positions, y_labels = [], []
    y_cursor = 0.0
    for comp_method, comp_label in comparisons:
        for cond, cond_short in [("light_demand", "Light Demand"), ("slow_corridor", "Slow Corridor")]:
            both = (piv_status[comp_method] == "completed") & (piv_status["static"] == "completed") & (meta["traffic_condition"] == cond)
            diffs = piv_wait.loc[both, comp_method] - piv_wait.loc[both, "static"]
            ctxs = meta.loc[both, "context"].str.split("/").str[0]

            rng = np.random.default_rng(42)
            for ctx_key in ["laguardia-wooster", "waverly-bleecker", "spring-bleecker"]:
                mask = ctxs == ctx_key
                if mask.any():
                    vals = diffs[mask].values
                    jitter = rng.uniform(-0.10, 0.10, size=len(vals))
                    ax.scatter(
                        vals, np.full_like(vals, y_cursor, dtype=float) + jitter,
                        color=ctx_colors[ctx_key], edgecolor="#222222", linewidth=0.5, s=36, alpha=0.88, zorder=3,
                    )
            mean_d = float(diffs.mean())
            ax.scatter([mean_d], [y_cursor], marker="D", s=64, color="#FFD700", edgecolor="#111111", linewidth=1.0, zorder=5)
            # Place mean label cleanly above the row (smaller y in inverted axis)
            ax.text(
                mean_d, y_cursor - 0.24,
                f"mean {mean_d:+.2f} s (n={len(diffs)}/24)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "#DDDDDD", "alpha": 0.9},
                zorder=6,
            )
            y_positions.append(y_cursor)
            y_labels.append(f"{comp_label}\n[{cond_short}]")
            y_cursor += 1.05
        y_cursor += 0.35

    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.2, zorder=2)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.8)
    ax.set_ylim(y_cursor - 0.55, -0.75)
    ax.set_xlim(-225, 305)
    ax.set_xlabel("Paired Pickup Wait Difference vs. Static A* (s)\n← Faster than Static A*  |  Slower than Static A* →")
    ax.set_title("A. Paired Differences on Jointly Completed Requests")

    for ctx_key, label in CONTEXT_LABELS.items():
        ax.scatter([], [], color=ctx_colors[ctx_key], edgecolor="#222222", s=36, label=label)
    ax.scatter([], [], marker="D", s=55, color="#FFD700", edgecolor="#111111", label="Paired mean")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    # Right panel: Stacked outcome concordance vs Static A* (all 48 matched scenarios)
    ax2 = axes[1]
    pair_names = ["Traffic-aware A*\nvs. Static A*", "ε-greedy\nvs. Static A*"]
    categories = [
        ("Both completed", lambda m: (piv_status[m] == "completed") & (piv_status["static"] == "completed"), "#4C72B0"),
        ("Only method completed", lambda m: (piv_status[m] == "completed") & (piv_status["static"] != "completed"), "#55A868"),
        ("Only Static A* completed", lambda m: (piv_status[m] != "completed") & (piv_status["static"] == "completed"), "#DD8452"),
        ("Both timed out", lambda m: (piv_status[m] != "completed") & (piv_status["static"] != "completed"), "#C44E52"),
    ]
    xp = np.arange(2)
    bottoms = np.zeros(2)
    for cat_label, fn, color in categories:
        counts = np.array([int(fn("traffic_aware").sum()), int(fn("epsilon_greedy").sum())])
        ax2.bar(xp, counts, bottom=bottoms, width=0.46, label=cat_label, color=color, edgecolor="#222222", linewidth=0.8)
        for idx, count in enumerate(counts):
            if count >= 3:
                ax2.text(
                    xp[idx], bottoms[idx] + count / 2, f"{count}/48",
                    ha="center", va="center",
                    color="white" if color in ("#4C72B0", "#C44E52") else "#111111",
                    fontsize=8.8, fontweight="bold",
                )
        bottoms += counts

    # Annotate the thin 1/48 slices on epsilon_greedy vs Static cleanly to the right
    ax2.annotate(
        "1/48 Only Static\n1/48 Both timed out\n4/48 Only ε-greedy",
        xy=(1.23, 45.5), xytext=(1.32, 43.0),
        fontsize=7.7, va="center",
        arrowprops={"arrowstyle": "-", "color": "#444444", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )

    ax2.set_xticks(xp)
    ax2.set_xticklabels(pair_names, fontsize=9.2)
    ax2.set_xlim(-0.48, 1.88)
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("Matched Test Scenarios (count out of 48)")
    ax2.set_title("B. Matched-Scenario Outcome Concordance")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.9)

    fig.suptitle("Matched-Scenario Paired Comparison Against Static A* Baseline (N = 48 Scenarios)")
    fig.text(
        0.5,
        0.01,
        "Negative differences indicate shorter pickup waits than Static A*. Panel B includes all 48 scenarios so timeouts are never hidden.",
        ha="center",
        fontsize=8.4,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = OUT_DIR / "fig4_paired_differences_by_scenario.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    df, _ = load_and_verify()
    configure_style()
    paths = [
        make_fig1_completion(df),
        make_fig2_wait_time(df),
        make_fig3_conditions(df),
        make_fig4_paired(df),
    ]
    for path in paths:
        print(f"Generated {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
