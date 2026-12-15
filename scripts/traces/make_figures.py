"""Figures and tables for the final results, from results/summary.csv.

Run on the HOST (venv), from ~/cs2430/LLMServingSim, after analyze_results.py:
    python scripts/traces/make_figures.py
Writes to results/figures/:
  fig_E1_latency_vs_rate.png   E1: program-level token latency vs arrival rate,
                               one row per workload, columns avg / P95 / P99
                               (the layout of Agentix's Fig. 14)
  fig_E2_straggler.png         E2: EFT's improvement over LEAST vs slowdown
  fig_E3_length_info.png       E3: EFT with no / predicted / oracle lengths
  tables.md                    the same numbers as tables (mean over seeds)
Every value is the mean over the seeds present; seed counts are in tables.md.
"""
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "results/figures"
# Fixed categorical order (validated palette); our router takes slot 1.
POLICIES = ["EFT", "LEAST", "AGENTIX", "LLMD", "RR"]
COLOR = dict(zip(POLICIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARKER = dict(zip(POLICIES, ["o", "s", "^", "D", "v"]))   # shapes: identity without color
LENINFO = ["none", "pred", "oracle"]
LEN_LABEL = {"none": "no length info", "pred": "predicted lengths", "oracle": "oracle lengths"}
LEN_COLOR = dict(zip(LENINFO, ["#257de0", "#f47230", "#00b894"]))
LEN_MARKER = dict(zip(LENINFO, ["o", "s", "^"]))
METRICS = [("avg", "Average"), ("p95", "P95"), ("p99", "P99")]
WL_LABEL = {"lats": "LATS (HotpotQA)", "sharegpt": "ShareGPT", "mixed": "Mixed (LATS + ShareGPT)"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
E2_RATE = {"lats": 0.2, "sharegpt": 2.0}        # rate E2 runs at (shared with E1)


def load():
    """(exp, workload, slowdown, length_info, rate, policy) -> mean over seeds."""
    groups = collections.defaultdict(list)
    with open("results/summary.csv") as f:
        for r in csv.DictReader(f):
            key = (r["exp"], r["workload"], float(r["slowdown"]), r["length_info"],
                   float(r["rate"]), r["policy"])
            fields = [m for m, _ in METRICS] + [c for c in ("conc_avg", "conc_peak") if r.get(c)]
            groups[key].append({m: float(r[m]) for m in fields})
    return {k: ({m: sum(v[m] for v in vs) / len(vs) for m in vs[0]}, len(vs))
            for k, vs in groups.items()}


def style(ax, title, ylabel=None):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT)


def fig_e1(data, lines):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), constrained_layout=True)
    for row, wl in enumerate(("lats", "sharegpt")):
        rates = sorted({k[4] for k in data if k[0] == "E1" and k[1] == wl})
        for col, (m, mlabel) in enumerate(METRICS):
            ax = axes[row][col]
            for p in POLICIES:
                ys = [data.get(("E1", wl, 2.0, "none", r, p), (None,))[0] for r in rates]
                pts = [(r, y[m]) for r, y in zip(rates, ys) if y]
                if pts:
                    ax.plot(*zip(*pts), color=COLOR[p], marker=MARKER[p], markersize=6,
                            linewidth=2, label=p)
            ax.set_xscale("log", base=2)
            ax.set_xticks(rates)
            ax.set_xticklabels([f"{r:g}" for r in rates])
            style(ax, f"{WL_LABEL[wl]}: {mlabel}",
                  "Latency (s/token)" if col == 0 else None)
            if row == 1:
                ax.set_xlabel("program arrival rate (programs/s)", fontsize=9, color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("E1: program-level token latency, 4x RTXPRO6000 with one 2x straggler "
                 "(lower is better)", fontsize=11, color=TEXT)
    fig.savefig(f"{OUT}/fig_E1_latency_vs_rate.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    lines.append("## E1: program-level token latency (s/token), 2x straggler\n")
    for wl in ("lats", "sharegpt"):
        rates = sorted({k[4] for k in data if k[0] == "E1" and k[1] == wl})
        lines.append(f"### {WL_LABEL[wl]}\n")
        lines.append("| rate | router | avg | P95 | P99 | seeds |")
        lines.append("|---|---|---|---|---|---|")
        for r in rates:
            for p in POLICIES:
                v = data.get(("E1", wl, 2.0, "none", r, p))
                if v:
                    lines.append(f"| {r:g} | {p} | {v[0]['avg']:.4f} | "
                                 f"{v[0]['p95']:.4f} | {v[0]['p99']:.4f} | {v[1]} |")
        lines.append("")


def fig_e2(data, lines):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    lines.append("## E2: EFT improvement over LEAST vs straggler slowdown\n")
    lines.append("Improvement = (LEAST - EFT) / LEAST; positive means EFT is faster.\n")
    lines.append("| workload | slowdown | avg | P95 | P99 |")
    lines.append("|---|---|---|---|---|")
    for ax, wl in zip(axes, ("lats", "sharegpt")):
        rate = E2_RATE[wl]
        pts = collections.defaultdict(list)
        for sd in (1.0, 1.5, 2.0, 3.0):
            exp = "E1" if sd == 2.0 else "E2"
            eft = data.get((exp, wl, sd, "none", rate, "EFT"))
            least = data.get((exp, wl, sd, "none", rate, "LEAST"))
            if not (eft and least):
                continue
            row = [f"| {WL_LABEL[wl]} | {sd:g}x"]
            for m, _ in METRICS:
                gain = 100 * (least[0][m] - eft[0][m]) / least[0][m]
                pts[m].append((sd, gain))
                row.append(f"{gain:+.1f}%")
            lines.append(" | ".join(row) + " |")
        for (m, mlabel), color, marker in zip(METRICS, ["#257de0", "#f47230", "#00b894"],
                                              ["o", "s", "^"]):
            if pts[m]:
                ax.plot(*zip(*pts[m]), color=color, marker=marker, markersize=6,
                        linewidth=2, label=mlabel)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks([1.0, 1.5, 2.0, 3.0])
        ax.set_xticklabels(["1x\n(no straggler)", "1.5x", "2x", "3x"])
        style(ax, f"{WL_LABEL[wl]} (rate {rate:g}/s)",
              "EFT improvement over LEAST (%)" if wl == "lats" else None)
        ax.set_xlabel("slowdown of the straggler GPU", fontsize=9, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("E2: EFT vs least-loaded as the straggler gets slower (higher is better)",
                 fontsize=11, color=TEXT)
    fig.savefig(f"{OUT}/fig_E2_straggler.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines.append("")


def fig_e3(data, lines):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    lines.append("## E3: EFT with no / predicted / oracle output lengths (s/token)\n")
    lines.append("| workload | rate | length info | avg | P95 | P99 |")
    lines.append("|---|---|---|---|---|---|")
    for row, wl in enumerate(("lats", "sharegpt")):
        rates = sorted({k[4] for k in data if k[0] == "E3" and k[1] == wl})
        for col, (m, mlabel) in enumerate(METRICS[:2]):
            ax = axes[row][col]
            for li in LENINFO:
                exp = "E1" if li == "none" else "E3"
                pts = [(r, data[(exp, wl, 2.0, li, r, "EFT")][0][m]) for r in rates
                       if (exp, wl, 2.0, li, r, "EFT") in data]
                if pts:
                    ax.plot(*zip(*pts), color=LEN_COLOR[li], marker=LEN_MARKER[li],
                            markersize=6, linewidth=2, label=LEN_LABEL[li])
            if rates:
                ax.set_xscale("log", base=2)
                ax.set_xticks(rates)
                ax.set_xticklabels([f"{r:g}" for r in rates])
            style(ax, f"{WL_LABEL[wl]}: {mlabel}", "Latency (s/token)" if col == 0 else None)
            if row == 1:
                ax.set_xlabel("program arrival rate (programs/s)", fontsize=9, color=TEXT)
        for r in rates:
            for li in LENINFO:
                exp = "E1" if li == "none" else "E3"
                v = data.get((exp, wl, 2.0, li, r, "EFT"))
                if v:
                    lines.append(f"| {WL_LABEL[wl]} | {r:g} | {LEN_LABEL[li]} | "
                                 f"{v[0]['avg']:.4f} | {v[0]['p95']:.4f} | "
                                 f"{v[0]['p99']:.4f} |")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("E3: does the length predictor help EFT? (2x straggler, lower is better)",
                 fontsize=11, color=TEXT)
    fig.savefig(f"{OUT}/fig_E3_length_info.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines.append("")


ABLATION = [("EFT", "EFT v2 (calibrated, batching-aware)", "#257de0", "o"),
            ("EFT_v1", "EFT v1 (placeholder rates, FIFO wait)", "#00b894", "D"),
            ("LEAST", "LEAST", "#f47230", "s")]


def fig_ablation(data, lines):
    """EFT cost-model ablation on E1: v2 vs v1 vs LEAST, average and P95."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    lines.append("## Ablation: EFT cost model, v1 vs v2 (E1, 2x straggler, s/token)\n")
    lines.append("| workload | rate | router | avg | P95 | P99 |")
    lines.append("|---|---|---|---|---|---|")
    for row, wl in enumerate(("lats", "sharegpt")):
        rates = sorted({k[4] for k in data if k[0] == "E1" and k[1] == wl})
        for col, (m, mlabel) in enumerate(METRICS[:2]):
            ax = axes[row][col]
            for pol, label, color, marker in ABLATION:
                pts = [(r, data[("E1", wl, 2.0, "none", r, pol)][0][m]) for r in rates
                       if ("E1", wl, 2.0, "none", r, pol) in data]
                if pts:
                    ax.plot(*zip(*pts), color=color, marker=marker, markersize=6,
                            linewidth=2, label=label)
            ax.set_xscale("log", base=2)
            ax.set_xticks(rates)
            ax.set_xticklabels([f"{r:g}" for r in rates])
            style(ax, f"{WL_LABEL[wl]}: {mlabel}", "Latency (s/token)" if col == 0 else None)
            if row == 1:
                ax.set_xlabel("program arrival rate (programs/s)", fontsize=9, color=TEXT)
        for r in rates:
            for pol, label, _, _ in ABLATION:
                v = data.get(("E1", wl, 2.0, "none", r, pol))
                if v:
                    lines.append(f"| {WL_LABEL[wl]} | {r:g} | {label} | {v[0]['avg']:.4f} | "
                                 f"{v[0]['p95']:.4f} | {v[0]['p99']:.4f} |")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Ablation: EFT's cost model (2x straggler, lower is better)",
                 fontsize=11, color=TEXT)
    fig.savefig(f"{OUT}/fig_ablation_eft_v1_v2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines.append("")


E4_LINES = [("none", "LEAST", "LEAST", "#f47230", "s"),
            ("none", "EFT", "EFT, no length info", "#257de0", "o"),
            ("pred", "EFT", "EFT, predicted lengths", "#00b894", "^"),
            ("oracle", "EFT", "EFT, true lengths", "#a0218c", "D")]


def fig_e4(data, lines):
    """E4: high concurrency, mixed lengths: LEAST vs EFT with no/pred/true lengths."""
    wls = [w for w in ("sharegpt", "mixed") if any(k[0] == "E4" and k[1] == w for k in data)]
    fig, axes = plt.subplots(len(wls), 2, figsize=(9, 3 * len(wls)), constrained_layout=True,
                             squeeze=False)
    lines.append("## E4: high concurrency, mixed output lengths (2x straggler, s/token)\n")
    lines.append("conc = calls in flight across the cluster (time-averaged); peak = maximum.\n")
    lines.append("| workload | rate | router | avg | P95 | P99 | conc | peak |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row, wl in enumerate(wls):
        rates = sorted({k[4] for k in data if k[0] == "E4" and k[1] == wl})
        for col, (m, mlabel) in enumerate(METRICS[:2]):
            ax = axes[row][col]
            for li, pol, label, color, marker in E4_LINES:
                pts = [(r, data[("E4", wl, 2.0, li, r, pol)][0][m]) for r in rates
                       if ("E4", wl, 2.0, li, r, pol) in data]
                if pts:
                    ax.plot(*zip(*pts), color=color, marker=marker, markersize=6,
                            linewidth=2, label=label)
            ax.set_xscale("log", base=2)
            ax.set_xticks(rates)
            ax.set_xticklabels([f"{r:g}" for r in rates])
            style(ax, f"{WL_LABEL[wl]}: {mlabel}", "Latency (s/token)" if col == 0 else None)
            if row == len(wls) - 1:
                ax.set_xlabel("program arrival rate (programs/s)", fontsize=9, color=TEXT)
        for r in rates:
            for li, pol, label, _, _ in E4_LINES:
                v = data.get(("E4", wl, 2.0, li, r, pol))
                if v:
                    d = v[0]
                    lines.append(f"| {WL_LABEL[wl]} | {r:g} | {label} | {d['avg']:.4f} | "
                                 f"{d['p95']:.4f} | {d['p99']:.4f} | "
                                 f"{d.get('conc_avg', 0):.1f} | {d.get('conc_peak', 0):.0f} |")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("E4: high concurrency with mixed output lengths (2x straggler, lower is better)",
                 fontsize=11, color=TEXT)
    fig.savefig(f"{OUT}/fig_E4_high_load.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines.append("")


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    lines = ["# Final results (program-level token latency; mean over seeds)\n"]
    fig_e1(data, lines)
    fig_e2(data, lines)
    if any(k[0] == "E3" for k in data):
        fig_e3(data, lines)
    else:
        lines.append("## E3: not run yet\n")
    if any(k[5] == "EFT_v1" for k in data):
        fig_ablation(data, lines)
    if any(k[0] == "E4" for k in data):
        fig_e4(data, lines)
    open(f"{OUT}/tables.md", "w").write("\n".join(lines) + "\n")
    print(f"Wrote figures and tables.md to {OUT}/")


if __name__ == "__main__":
    main()
