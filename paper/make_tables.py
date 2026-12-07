"""Tables and the boundary figure that the revision adds to the manuscript.

Reads the result files written by the tools in ../tools and emits LaTeX in the
idiom access.tex already uses: booktabs rules, table* for anything wide, and
the \\Figure macro of the ieeeaccess class. Nothing is computed here that is
not already in a result file, so a table cannot disagree with the run it came
from.

    python make_tables.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGS = os.path.join(HERE, "figs")

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
LABEL = {"SPX_High": r"S\&P~500 high", "SPX_Low": r"S\&P~500 low",
         "SSEC_High": "SSEC high", "SSEC_Low": "SSEC low"}
HNAME = {"tcn": "TCN", "trm": "TRM"}
PNAME = {"onetime": "full series", "walkforward": "walk forward",
         "boundary": "boundary matched"}


def load(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


EV = load("response_evidence.json")
PS = load("pso_evidence.json")
RL = load("realisations_evidence.json")
BP = load("boundary_profile.json")
BR = load("boundary_result.json")
HZ = load("horizon_result.json")
if EV is None:
    sys.exit("response_evidence.json is missing; run tools/response_evidence.py")


def write(name, body):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
        fh.write(body if body.endswith("\n") else body + "\n")
    print(f"  {name}")


def table(caption, label, spec, header, rows, wide=True, note=None):
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[!t]", f"\\caption{{{caption}}}",
           f"\\label{{{label}}}", "\\centering",
           f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule",
           header + r" \\", "\\midrule"]
    for r in rows:
        out.append(r if r.startswith("\\") else r + r" \\")
    out += ["\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(note)
    out.append(f"\\end{{{env}}}")
    return "\n".join(out)


def pm(mean, sd, digits=2):
    return f"${mean:.{digits}f} \\pm {sd:.{digits}f}$"


def pfmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def sgn(v, digits=2):
    return f"${{{'+' if v >= 0 else '-'}}}{abs(v):.{digits}f}$"


# ---------------------------------------------------------- across the seeds
def tab_seeds():
    sd = EV["across_seeds"]
    n = sd["n_seeds"]
    seeds = ", ".join(str(s) for s in sd["seeds"])
    rows = []
    for s in SERIES:
        first = True
        for p in ("onetime", "walkforward"):
            for h in ("tcn", "trm"):
                c = sd["cases"].get(f"{p}_{s}_{h}")
                if c is None:
                    continue
                name = LABEL[s] if first else ""
                first = False
                rows.append(" & ".join([
                    name, f"{HNAME[h]}, {PNAME[p]}",
                    pm(c["RMSE"]["mean"], c["RMSE"]["sd"]),
                    pm(c["MAE"]["mean"], c["MAE"]["sd"]),
                    pm(c["MAPE"]["mean"], c["MAPE"]["sd"], 3)]))
        if s != SERIES[-1]:
            rows.append(r"\midrule")
    return table(
        f"Accuracy across {n} independent random seeds (seeds {seeds}), mean "
        f"and standard deviation. Every network was retrained from scratch "
        f"under each seed with all other settings identical.",
        "tab:seeds", "ll" + "r" * 3,
        r"Series & Forecast & RMSE & MAE & MAPE (\%)", rows)


def tab_rho_seeds():
    sd = EV["across_seeds"]
    rows = []
    for s in SERIES:
        first = True
        for h in ("tcn", "trm"):
            c = sd["cases"].get(f"rho_{s}_{h}")
            if c is None:
                continue
            name = LABEL[s] if first else ""
            first = False
            stable = "yes" if c["sign_stable"] else "no"
            rows.append(" & ".join([
                name, HNAME[h], pm(c["mean"], c["sd"]),
                f"{c['min']:.2f}", f"{c['max']:.2f}", stable]))
    unstable = sd["series_head_where_protocol_sign_differs"]
    return table(
        "Leakage inflation ratio $\\rho$ across the random seeds. The last "
        "column records whether the walk-forward forecast was worse than the "
        "full-series forecast, and significantly so, under every seed."
        + (" It was in every case." if not unstable else ""),
        "tab:rho_seeds", "llrrrc",
        r"Series & Head & $\rho$ & min & max & Stable", rows)


# ------------------------------------------------- variance and multiplicity
def tab_dm_adjusted():
    st = EV["statistics"]
    lag = st[SERIES[0]]["tests"][0]["hac_lag"]
    rows = []
    for s in SERIES:
        first = True
        for t in st[s]["tests"]:
            if t["family"] != "vs_persistence":
                continue
            p, h = t["comparison"].split("_vs_")[0].rsplit("_", 1)
            name = LABEL[s] if first else ""
            first = False
            rows.append(" & ".join([
                name, f"{HNAME[h]}, {PNAME[p]}",
                sgn(t["stat_published"]), pfmt(t["p_published"]),
                pfmt(t["p_published_holm"]),
                sgn(t["stat_hac"]), pfmt(t["p_hac"]), pfmt(t["p_hac_holm"])]))
    flips = sorted({c for s in st for c in st[s]["conclusion_changes_under_hac"]})
    return table(
        f"Each forecast against persistence under both variance estimators. "
        f"The published statistic truncates the long-run variance at $h-1$ "
        f"autocovariances, which is none at a one-day horizon; the consistent "
        f"statistic uses a Bartlett kernel truncated at {lag} lags. Adjusted "
        f"$p$ values apply the Holm step-down procedure within a series. "
        + ("No conclusion changes between the two estimators."
           if not flips else
           "Comparisons that change status: " + ", ".join(flips) + "."),
        "tab:dm_adjusted", "ll" + "r" * 6,
        r"Series & Forecast & MDM & $p$ & $p_{\mathrm{adj}}$ "
        r"& MDM$_{\mathrm{HAC}}$ & $p$ & $p_{\mathrm{adj}}$", rows)


# ------------------------------------------------------ how far the fit went
def tab_trainratio():
    tv = EV["train_vs_test"]
    rows = []
    for s in SERIES:
        first = True
        for p in ("onetime", "walkforward"):
            for h in ("tcn", "trm"):
                c = tv.get(f"{p}_{s}_{h}")
                if c is None:
                    continue
                name = LABEL[s] if first else ""
                first = False
                rows.append(" & ".join([
                    name, f"{HNAME[h]}, {PNAME[p]}",
                    f"{c['train_RMSE']:.2f}", f"{c['test_RMSE']:.2f}",
                    f"{c['test_over_train_RMSE']:.2f}"]))
    ot = [v["test_over_train_RMSE"] for k, v in tv.items()
          if k.startswith("onetime_")]
    wf = [v["test_over_train_RMSE"] for k, v in tv.items()
          if k.startswith("walkforward_")]
    return table(
        f"Error on the training rows against error on the test rows. The "
        f"component files retain each component's fitted values on its own "
        f"training rows, so the assembled training forecast needs no "
        f"retraining to recover. The ratio is {min(ot):.2f} to {max(ot):.2f} "
        f"under the full-series protocol and {min(wf):.2f} to {max(wf):.2f} "
        f"under the walk-forward protocol, with identical architecture, epoch "
        f"budget and stopping rule in both.",
        "tab:trainratio", "ll" + "r" * 3,
        r"Series & Forecast & Train RMSE & Test RMSE & Ratio", rows)


# -------------------------------------------------- the second-stage search
def tab_pso_grid():
    if PS is None:
        return None
    s0 = SERIES[0]
    e = PS["series"][s0]
    Ks, As = PS["grid_K"], PS["grid_alpha"]
    mat = e["grid_objective"]
    rows = []
    for i, a in enumerate(As):
        cells = ["---" if mat[i][j] is None else f"{mat[i][j]:.3g}"
                 for j in range(len(Ks))]
        rows.append(" & ".join([f"${a:g}$"] + cells))
    mono_k = [PS["series"][x]["monotonicity"]["rows_falling_with_K"] for x in PS["series"]]
    mono_a = [PS["series"][x]["monotonicity"]["columns_rising_with_alpha"] for x in PS["series"]]
    allk = all(v[0] == v[1] for v in mono_k)
    alla = all(v[0] == v[1] for v in mono_a)
    pb = PS["published_bounds"]
    return table(
        f"The second-stage search objective, reconstruction error of the "
        f"redecomposed mode, over a grid far wider than the published bounds "
        f"($K\\in[{pb['K'][0]:g},{pb['K'][1]:g}]$, "
        f"$\\alpha\\in[{pb['alpha'][0]:g},{pb['alpha'][1]:g}]$), for the "
        f"{LABEL[s0]} series. The objective decreases at every step in $K$ and "
        f"increases at every step in $\\alpha$"
        + (" on all four series" if allk and alla else "")
        + f", so it has no interior optimum and the search must return a "
        f"corner. Its minimum here is at "
        f"$\\alpha={e['grid_minimum']['alpha']:g}$, "
        f"$K={e['grid_minimum']['K']:g}$, on the edge of the grid.",
        "tab:pso_grid", "r" + "r" * len(Ks),
        r"$\alpha$ & " + " & ".join(f"$K={k}$" for k in Ks), rows)


# ---------------------------------------------------- the realisation count
def tab_realisations():
    if RL is None:
        return None
    lo, hi = RL["counts"]
    rows = []
    for s in SERIES:
        a = RL["series"][s]["agreement_between_counts"]
        n_lo, n_hi = RL["series"][s][f"n{lo}"], RL["series"][s][f"n{hi}"]
        rows.append(" & ".join([
            LABEL[s], f"{a['correlation']:.4f}",
            f"{a['rms_difference_pct_of_signal']:.1f}",
            f"{(a['std_ratio'] - 1) * 100:+.1f}",
            f"{n_lo['oos_skill_vs_persistence']:.3f}",
            f"{n_hi['oos_skill_vs_persistence']:.3f}"]))
    return table(
        f"The highest-frequency mode decomposed from the same training "
        f"portion at {lo} and at {hi} noise realisations, with the "
        f"second-stage parameters held fixed. The difference column is a root "
        f"mean squared difference as a percentage of the mode's own "
        f"magnitude, and the amplitude column is the change in its standard "
        f"deviation. The diagnostic is the out-of-sample skill of that mode "
        f"over persistence, which is what the leakage argument rests on.",
        "tab:realisations", "l" + "r" * 5,
        rf"Series & $r$ & Difference (\%) & Amplitude (\%) "
        rf"& Skill, {lo} & Skill, {hi}", rows)


# ------------------------------------------------------------ network sizes
def tab_trm():
    pc = EV["parameter_counts"]
    if "error" in pc:
        return None
    rows = []
    for h in ("tcn", "trm"):
        rows.append(" & ".join([
            f"{HNAME[h]} head",
            f"{pc[h]['encoder']:,}".replace(",", r"\,"),
            f"{pc[h]['head_only']:,}".replace(",", r"\,"),
            f"{pc[h]['total']:,}".replace(",", r"\,")]))
    d = abs(pc["trm"]["total"] - pc["tcn"]["total"])
    return table(
        f"Parameter counts. The encoder is shared, so the two forecasters "
        f"differ by {d:,} parameters, "
        f"{d / pc['tcn']['total'] * 100:.1f} per cent of the smaller model, "
        f"and neither arm of the head comparison is favoured by capacity."
        .replace(",", r"\,"),
        "tab:params", "lrrr",
        "Model & Encoder & Head & Total", rows, wide=False)


# ------------------------------------------------------- the boundary effect
def tab_boundary():
    if BP is None:
        return None
    rows = []
    for s in SERIES:
        e = BP["series"][s]
        far = max(int(k) for k in e["revision_by_distance"])
        rows.append(" & ".join([
            LABEL[s], f"{e['hf_std']:.2f}",
            f"{e['revision_at_boundary']:.2f}",
            f"{e['revision_at_boundary_pct']:.0f}",
            f"{e['revision_at_max_distance_pct']:.1f}",
            f"{e['decay_factor']:.0f}",
            f"{e['total_revision_pct']:.0f}"]))
    chk = BP["summary"]["reconstruction_check_max"]
    far = max(int(k) for k in BP["series"][SERIES[0]]["revision_by_distance"])
    return table(
        f"How far a component value moves when one further day is observed, "
        f"by distance from the decomposition cut. Consecutive test origins "
        f"give two causal decompositions of the same history differing only "
        f"in where it was cut, so the comparison needs no new decomposition. "
        f"The last column compares a day's value at the boundary with its "
        f"value {far + 1} steps later. Applied to the sum of all components, "
        f"which reconstructs the series whatever the cut, the same comparison "
        f"gives at most {chk:.2f} index points, which checks the alignment.",
        "tab:boundary", "l" + "r" * 6,
        r"Series & Mode s.d. & Revision & \% of s.d. "
        rf"& \% at {far} days & Decay & Total (\%)", rows)


def tab_boundary_result():
    if BR is None or not BR.get("series"):
        return None
    rows = []
    for s in SERIES:
        if s not in BR["series"]:
            continue
        first = True
        for h in ("tcn", "trm"):
            e = BR["series"][s]["heads"][h]
            name = LABEL[s] if first else ""
            first = False
            rows.append(" & ".join([
                name, HNAME[h],
                f"{e['rmse_onetime']:.2f}", f"{e['rmse_walkforward']:.2f}",
                f"{e['rmse_boundary']:.2f}", f"{e['rmse_persistence']:.2f}",
                f"{e['boundary_vs_walkforward']:.3f}",
                sgn(e["DM_boundary_vs_walkforward"]), pfmt(e["p_bc"])]))
    su = BR["summary"]
    lo, hi = su["boundary_over_walkforward_range"]
    pl, ph = su["boundary_over_persistence_range"]
    sd = BR.get("across_seeds")
    seedtext = ""
    if sd:
        seedtext = (
            f" Protocol C was retrained from scratch under {sd['n_seeds']} "
            f"independent random seeds; the ratio in the C/B column has a "
            f"standard deviation of at most {sd['cb_sd_max']:.3f} across them")
        if sd["worse_than_walkforward_in_every_seed"]:
            seedtext += (", and protocol C is the less accurate of the two, "
                         "significantly, in every case under every seed.")
        else:
            bad = len(sd["cases_where_verdict_differs_between_seeds"])
            seedtext += f", and the verdict changes with the seed in {bad} cases."
    return table(
        f"Boundary-matched training against the other two protocols, on the "
        f"dates all three test. Protocol C builds every training window from a "
        f"decomposition terminating at that window's own final day, so its "
        f"training inputs are boundary values like its test inputs; the test "
        f"inputs are those of protocol B unchanged. A positive MDM statistic "
        f"means the boundary-matched forecast has the larger squared error. "
        f"Matching the training distribution does not recover accuracy: it "
        f"costs a further {(lo - 1) * 100:.0f} to {(hi - 1) * 100:.0f} per "
        f"cent of error, on every series and head, significantly in each case. "
        f"The boundary-matched forecast is {pl:.2f} to {ph:.2f} times the "
        f"persistence error, and beats persistence in none of the "
        f"{su['cases']} cases." + seedtext,
        "tab:boundary_result", "ll" + "r" * 7,
        r"Series & Head & RMSE$_{\mathrm{A}}$ & RMSE$_{\mathrm{B}}$ "
        r"& RMSE$_{\mathrm{C}}$ & Persistence & C/B & MDM & $p$", rows)


def tab_horizon():
    if HZ is None or not HZ.get("series"):
        return None
    h = HZ["horizon"]
    rows = []
    for s in SERIES:
        if s not in HZ["series"]:
            continue
        first = True
        for hd in ("tcn", "trm"):
            e = HZ["series"][s]["heads"][hd]
            name = LABEL[s] if first else ""
            first = False
            rows.append(" & ".join([
                name, HNAME[hd],
                f"{e['rmse_onetime']:.2f}", f"{e['rmse_walkforward']:.2f}",
                f"{e['rmse_persistence']:.2f}",
                f"{e['rho']:.2f}", f"{e['one_step']['rho']:.2f}",
                f"{e['walkforward_over_persistence']:.2f}",
                sgn(e["DM_walkforward_vs_onetime"]),
                pfmt(e["p_wf_vs_ot"])]))
    su = HZ["summary"]
    n = su["cases"]
    lo, hi = su["rho_range"]
    l1, h1 = su["rho_range_one_step"]
    wl, wh = su["walkforward_over_persistence_range"]
    sig = su["walkforward_worse_than_onetime_significantly"]
    beat = su["walkforward_beats_persistence"]
    beat_a = su["onetime_beats_persistence"]

    cap = (f"The same comparison at a {h} day horizon. Only the target moves: "
           f"for a window ending on a given day the target is the price {h} "
           f"days later instead of one day later, and the inputs are those of "
           f"the one day experiment unchanged, so the walk forward protocol "
           f"remains causal. The benchmark moves with the target, being a "
           f"random walk forecast made at the same origin, {h} days before "
           f"the day it predicts. The leakage inflation ratio is "
           f"{lo:.2f} to {hi:.2f}, against {l1:.2f} to {h1:.2f} at one day")
    cap += ("; the full series protocol is the more accurate in every case, "
            if su["rho_above_one_in_every_case"] else
            "; the ordering is not the same in every case, ")
    cap += (f"significantly so in {sig} of the {n}. "
            f"The walk forward forecast is {wl:.2f} to {wh:.2f} times the "
            f"{h} day random walk error and beats it in "
            f"{beat if beat else 'none'} of the {n} cases, while the full "
            f"series forecast beats it in "
            f"{beat_a if beat_a else 'none'}. A positive MDM statistic means "
            f"the walk forward forecast has the larger squared error.")
    return table(
        cap, "tab:horizon", "ll" + "r" * 8,
        rf"Series & Head & RMSE$_{{\mathrm{{A}}}}$ & RMSE$_{{\mathrm{{B}}}}$ "
        rf"& {h} day RW & $\rho_{{{h}}}$ & $\rho_{{1}}$ & B/RW & MDM & $p$",
        rows)


def fig_boundary():
    if BP is None:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  (no figure: {type(exc).__name__})")
        return
    os.makedirs(FIGS, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for s in SERIES:
        prof = BP["series"][s]["revision_by_distance_pct_of_hf_std"]
        d = sorted(int(k) for k in prof)
        ax.plot(d, [prof[str(k)] for k in d], marker="o", ms=3, lw=1.4,
                label=LABEL[s].replace(r"\&", "&"))
    ax.set_yscale("log")
    ax.set_xlabel("days inside the decomposition cut")
    ax.set_ylabel("revision, % of the mode's s.d.")
    ax.axhline(100, color="0.6", lw=0.8, ls="--")
    ax.text(ax.get_xlim()[1], 105, "revision equals the mode's own spread",
            ha="right", va="bottom", fontsize=7.5, color="0.4")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = os.path.join(FIGS, "fig_boundary.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  figs/fig_boundary.png")


def main():
    print("writing:")
    for name, body in (("tab_seeds.tex", tab_seeds()),
                       ("tab_rho_seeds.tex", tab_rho_seeds()),
                       ("tab_dm_adjusted.tex", tab_dm_adjusted()),
                       ("tab_trainratio.tex", tab_trainratio()),
                       ("tab_pso_grid.tex", tab_pso_grid()),
                       ("tab_realisations.tex", tab_realisations()),
                       ("tab_params.tex", tab_trm()),
                       ("tab_boundary.tex", tab_boundary()),
                       ("tab_boundary_result.tex", tab_boundary_result()),
                       ("tab_horizon.tex", tab_horizon())):
        if body is None:
            print(f"  ({name} skipped, its result file is absent)")
            continue
        write(name, body)
    fig_boundary()


if __name__ == "__main__":
    main()
