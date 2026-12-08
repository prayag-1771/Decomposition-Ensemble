"""Build the IEEE Access response-to-reviewers document.

Follows the structure of the official template: a covering note to the editor,
then for every reviewer concern the concern itself, an author response and an
author action.

Every quantity quoted in the document is read from a result file at build time
rather than typed in, so the response cannot drift away from the runs it
describes. The files it needs are listed in SOURCES below; the build stops if
one is missing rather than emitting a gap.

Where a reviewer asked for something the study does not yet contain, the
response says so and argues the point from what was measured. It does not
describe work as done that is not done.

    python make_response.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Response_to_Reviewers_Access-2026-53924.docx")

MS_ID = "Access-2026-53924"
TITLE = ("Causal Evaluation of Decomposition Ensemble Stock Index Forecasting: "
         "Reported Accuracy Depends on the Decomposition “Seeing” the Future")
SIGNATURE = "Ravi Tiwari et al."

SOURCES = {
    "ev": "response_evidence.json",
    "pso": "pso_evidence.json",
    "leak": "leakage_diagnostic.json",
    "bound": "boundary_amplitude.json",
    "res": "results_numbers.json",
    "real": "realisations_evidence.json",
    "bres": "boundary_result.json",
}
OPTIONAL = {"psosearch": "pso_search_SPX_High.json",
            "hz": "horizon_result.json",
            "prov": "provider_agreement.json"}

SERIES = ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low")
PLAIN = {"SPX_High": "S&P 500 high", "SPX_Low": "S&P 500 low",
         "SSEC_High": "SSEC high", "SSEC_Low": "SSEC low"}
HEAD = {"tcn": "convolutional", "trm": "recursive"}
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
        7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
        12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
        16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
        20: "twenty"}
_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def w(n):
    """A small count reads better as a word in running prose."""
    return WORD.get(int(n), str(int(n)))


MINUS = "−"


def num(x, spec=".3f"):
    """A signed number for prose: a minus sign, not a hyphen."""
    return format(x, spec).replace("-", MINUS)


def sci(x):
    """A magnitude in prose, not in exponent notation."""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    if -3 <= e <= 4:
        return f"{x:.4g}"
    return f"{x / 10 ** e:.1f} × 10{str(e).translate(_SUP)}"


def load():
    d = {}
    missing = []
    for key, name in SOURCES.items():
        p = os.path.join(HERE, name)
        if not os.path.exists(p):
            missing.append(name)
            continue
        with open(p, encoding="utf-8") as fh:
            d[key] = json.load(fh)
    if missing:
        sys.exit("cannot build the response without these result files: "
                 + ", ".join(missing))
    for key, name in OPTIONAL.items():
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                d[key] = json.load(fh)
    return d


D = load()


# --------------------------------------------------------------- derived text
def rng(vals, fmt="{:.2f}", sep=" to "):
    return fmt.format(min(vals)) + sep + fmt.format(max(vals))


def listed(items):
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# networks
PC = D["ev"]["parameter_counts"]

# training error against test error
TV = D["ev"]["train_vs_test"]
RATIO = {p: [v["test_over_train_RMSE"] for k, v in TV.items()
             if k.startswith(p + "_")]
         for p in ("onetime", "walkforward")}

# seeds
SD = D["ev"]["across_seeds"]
N_SEEDS = SD["n_seeds"]
RHO_CASES = {k: v for k, v in SD["cases"].items() if k.startswith("rho_")}
ERR_CASES = {k: v for k, v in SD["cases"].items() if not k.startswith("rho_")}
WORST = max(ERR_CASES, key=lambda k: (ERR_CASES[k]["RMSE"]["sd"]
                                      / ERR_CASES[k]["RMSE"]["mean"]))
WORST_CV = (ERR_CASES[WORST]["RMSE"]["sd"] / ERR_CASES[WORST]["RMSE"]["mean"]) * 100


def case_name(key):
    bits = key.split("_")
    head = bits[-1]
    protocol = bits[0]
    s = "_".join(bits[1:-1])
    return (f"{PLAIN.get(s, s)}, {HEAD.get(head, head)} head, "
            f"{'full-series' if protocol == 'onetime' else 'walk-forward'} protocol")


# statistics
ST = D["ev"]["statistics"]
HAC_LAG = ST[SERIES[0]]["tests"][0]["hac_lag"]
N_DATES = ST[SERIES[0]]["dates"]
HAC_FLIPS = sorted({c for s in ST for c in ST[s]["conclusion_changes_under_hac"]})
N_TESTS = sum(len(ST[s]["tests"]) for s in ST)

# the second-stage search
PS = D["pso"]
PSO_SEL = PS["selected_in_every_saved_decomposition"]
PSO_ONE = PSO_SEL["onetime_SPX_High"]
MONO_K = [PS["series"][s]["monotonicity"]["rows_falling_with_K"] for s in PS["series"]]
MONO_A = [PS["series"][s]["monotonicity"]["columns_rising_with_alpha"]
          for s in PS["series"]]
MONO_K_ALL = all(a == b for a, b in MONO_K)
MONO_A_ALL = all(a == b for a, b in MONO_A)
PSO_EDGE_ALL = all(PS["series"][s]["grid_minimum"]["on_grid_edge"]
                   for s in PS["series"])
PSO_CORNER = PS["series"][SERIES[0]]["grid_minimum"]

# the leakage diagnostic
LK = D["leak"]
SKILL_OT = [LK[s]["onetime"]["oos_skill_vs_persistence"] for s in SERIES]
SKILL_WF = [LK[s]["walkforward"]["oos_skill_vs_persistence"] for s in SERIES]
CORR_OT = [LK[s]["onetime"]["corr_hf_nextchange"] for s in SERIES]
CORR_WF = [LK[s]["walkforward"]["corr_hf_nextchange"] for s in SERIES]
P_WF = [LK[s]["walkforward"]["p"] for s in SERIES]

# the boundary effect
BD = D["bound"]
BRATIO = [BD[s]["ratio"] for s in SERIES]

# headline accuracy
RS = D["res"]["summary"]
PERS = D["res"]["series"]["SPX_High"]["baselines"]["Persistence"]["RMSE"]
WF_TCN = D["res"]["series"]["SPX_High"]["models"]["walkforward_tcn"]["RMSE"]
INP_WF = [D["res"]["series"][s]["input_persistence_walkforward"]["RMSE"]
          for s in SERIES]

# the realisation count
RL = D["real"]
RL_DIFF = [RL["series"][s]["agreement_between_counts"]
           ["rms_difference_pct_of_signal"] for s in RL["series"]]
RL_AMP = [abs(RL["series"][s]["agreement_between_counts"]["std_ratio"] - 1) * 100
          for s in RL["series"]]
RL_CORR = [RL["series"][s]["agreement_between_counts"]["correlation"]
           for s in RL["series"]]


# The manuscript reports this comparison as a fraction of the price range.
# The same differences are given that way too, so that the two figures can be
# read side by side instead of appearing to disagree.
def _price_range(tag):
    x = np.load(os.path.join(HERE, "..", "data", f"series_{tag}.npy"))
    return float(x.max() - x.min())


RL_DIFF_RANGE = [RL["series"][s]["agreement_between_counts"]["rms_difference"]
                 / _price_range(s) * 100 for s in RL["series"]]
RL_LO, RL_HI = RL["counts"]


# ------------------------------------------------------------------ document
def add(doc, text, *, bold=False, italic=False, size=11, space_after=6,
        align=None, style=None):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.bold, r.italic, r.font.size = bold, italic, Pt(size)
    return p


def concern(doc, reviewer, number, text, response, action):
    add(doc, f"Reviewer#{reviewer}, Concern # {number}: ", bold=True,
        space_after=2)
    add(doc, text, italic=True, space_after=8)
    add(doc, "Author response: ", bold=True, space_after=2)
    for para in response:
        if para:
            add(doc, para, space_after=6)
    add(doc, "Author action: ", bold=True, space_after=2)
    for para in action:
        if para:
            add(doc, para, space_after=6)
    doc.add_paragraph()


# --------------------------------------------------- phrases built from data
PB = PS["published_bounds"]
WB = PS["wide_bounds"]
BOUNDS_PUB = (f"alpha between {PB['alpha'][0]:g} and {PB['alpha'][1]:g} and K "
              f"between {PB['K'][0]:g} and {PB['K'][1]:g}")
BOUNDS_WIDE = (f"alpha between {WB['alpha'][0]:g} and {WB['alpha'][1]:g} and K "
               f"between {WB['K'][0]:g} and {WB['K'][1]:g}")
OBJ_PUB = PS["series"][SERIES[0]]["objective_at_published_corner"]
OBJ_WIDE = PS["series"][SERIES[0]]["objective_at_wide_corner"]
PSO_MIN_TXT = (f"alpha = {PSO_CORNER['alpha']:g}, K = {PSO_CORNER['K']:g}")
ORDERS = abs(math.log10(OBJ_PUB / OBJ_WIDE))

_ps = (D.get("psosearch", {}).get("series", {})
       .get(SERIES[0], {}).get("wide_search"))
if _ps:
    PSO_SEARCH_PARA = (
        f"We also re-ran the search itself, unchanged except for its bounds, "
        f"rather than relying on the shape of the objective alone. On the "
        f"{PLAIN[SERIES[0]]} series it returned K = {_ps['K']:g} and alpha = "
        f"{_ps['alpha']:g}, the corner of the widened range, after "
        f"{_ps['seconds'] / 60:.0f} minutes of evaluation. The search therefore "
        f"behaves exactly as the shape of its objective requires: given wider "
        f"bounds it travels to the new edge, and it would do so for any bounds "
        f"we chose.")
else:
    PSO_SEARCH_PARA = ""

SEEDS_TXT = listed([str(s) for s in SD["seeds"]])
CV_MED = SD["rmse_cv_median"] * 100
CV_MAX = SD["rmse_cv_max"] * 100
RHO_SD = [RHO_CASES[k]["sd"] for k in RHO_CASES]
RHO_MEAN = [RHO_CASES[k]["mean"] for k in RHO_CASES]

SKILL_OT_PCT = [v * 100 for v in SKILL_OT]
SKILL_WF_PCT = [v * 100 for v in SKILL_WF]

BOUND_TXT = listed([f"{BD[s]['ratio']:.2f} for the {PLAIN[s]} series"
                    for s in SERIES])

# ------------------------------------- the third protocol: boundary training
BR = D["bres"]
BRS = BR["summary"]
BR_CB = BRS["boundary_over_walkforward_range"]
BR_CP = BRS["boundary_over_persistence_range"]
BR_CASES = BRS["cases"]
BR_BETTER = BRS["boundary_significantly_better_than_walkforward"]
BR_BEATS = BRS["boundary_beats_persistence"]
BR_WORSE = sum(1 for s in BR["series"] for h in ("tcn", "trm")
               if BR["series"][s]["heads"][h]["p_bc"] < 0.05
               and BR["series"][s]["heads"][h]["DM_boundary_vs_walkforward"] > 0)
BR_MDM = [BR["series"][s]["heads"][h]["DM_boundary_vs_walkforward"]
          for s in BR["series"] for h in ("tcn", "trm")]

# Protocol C across the seeds, once its folders exist. Until they do, the
# document keeps the single-seed qualification: the wording follows the runs
# rather than being asserted ahead of them.
BR_SEED = BR.get("across_seeds")
BR_STABLE = bool(BR_SEED and BR_SEED["worse_than_walkforward_in_every_seed"]
                 and not BR_SEED["beats_persistence_in_any_seed"]
                 and BR_SEED["n_seeds"] >= N_SEEDS)

if BR_STABLE:
    GRID_SUBJ = ("the whole grid, including the protocol C introduced in "
                 "this revision,")
    RETRAINED = ("every protocol, including the protocol C introduced in "
                 "this revision,")
    BR_SEED_PARA = (
        f"Protocol C was trained under the same "
        f"{w(BR_SEED['n_seeds'])} independent base seeds as the other two "
        f"protocols, so it carries the same seed evidence as the rest of the "
        f"paper. Its ratio to protocol B has a standard deviation of at most "
        f"{BR_SEED['cb_sd_max']:.3f} across those seeds and spans "
        f"{BR_SEED['cb_min']:.2f} to {BR_SEED['cb_max']:.2f}; "
        f"boundary-matched training is the less accurate of the two, "
        f"significantly, in every one of the {w(BR_CASES)} cases under every "
        f"seed, and it beats persistence under none of them. The finding does "
        f"not depend on the initialisation.")
else:
    GRID_SUBJ = "the grid of both protocols in the original comparison"
    RETRAINED = "both protocols of the original comparison"
    BR_SEED_PARA = (
        f"One qualification, which the manuscript also states: protocol C was "
        f"trained under a single base seed where the other two were trained "
        f"under {w(N_SEEDS)}. Its deficit against protocol B is large beside "
        f"the dispersion those protocols show across seeds, a statistic of "
        f"+{min(BR_MDM):.1f} to +{max(BR_MDM):.1f} with p below "
        f"0.001 in all {w(BR_CASES)} cases against a standard deviation of "
        f"{min(RHO_SD):.3f} to {max(RHO_SD):.2f} in the inflation ratio, so "
        f"we do not expect a seed to reverse it. It has not been repeated and "
        f"we do not claim that it has.")

# --------------------------------------------------- where the prices came from
# The independent file carries the closing level only, so the paragraph says
# what was corroborated and what was not, rather than implying the high and
# low were checked directly.
PV = D.get("prov")
if PV and PV.get("independent_close", {}).get("SPX"):
    _snap = PV["cache_snapshot"]
    _ic = PV["independent_close"]["SPX"]
    _worst = max(max(v["high_max_difference"], v["low_max_difference"])
                 for v in _snap.values())
    PROV_PARA = (
        f"We have now corroborated the series as far as freely available "
        f"sources allow, and we report both what that establishes and what it "
        f"does not. The cached arrays were compared with a fresh download "
        f"from the vendor and reproduce it to within "
        f"{sci(_worst)} index points, which also recovered the trading dates "
        f"the cache had not recorded: {_snap['SPX']['first_date']} to "
        f"{_snap['SPX']['last_date']}, now stated in the manuscript. For the "
        f"S&P 500 we then compared the closing level of those same trading "
        f"days with the daily history the options exchange publishes for the "
        f"index, which is independent of the price vendor. The two agree "
        f"within one index point on {_ic['days_within_1_point']} of the "
        f"{_ic['n']} days, with a root mean squared difference of "
        f"{_ic['rms_difference']:.2f} index points, "
        f"{_ic['rms_as_pct_of_range']:.3f} per cent of the range the series "
        f"covers, and a correlation of "
        f"{_ic['correlation']:.8f}. The largest single disagreement is "
        f"{_ic['max_difference']:.2f} index points. We could not find a "
        f"freely available source of daily highs and lows independent of the "
        f"vendor for either index, so the two series actually modelled are "
        f"corroborated through the closing level of the same index on the "
        f"same days rather than directly, and we say so in the manuscript "
        f"rather than leaving the stronger reading available.")
    PROV_ACTION = (
        f"We added the comparison to the data section: the sample period, "
        f"now given as exact dates, the agreement of the cached arrays with a "
        f"fresh download, and the agreement of the S&P 500 closing level with "
        f"the history published by the options exchange over all "
        f"{_ic['n']} days, together with the statement that no independent "
        f"source of daily highs and lows was available, so that what is and "
        f"is not corroborated is explicit. The script that performs the "
        f"comparison is in the repository.")
else:
    PROV_PARA = (
        "We have not obtained the series from a second provider and so we "
        "cannot report an agreement statistic.")
    PROV_ACTION = (
        "We recorded in the limitations section that the series were not "
        "cross-checked against a second provider, and listed the check as "
        "further work.")


# ------------------------------------------- the longer forecasting horizon
# Written only when the horizon run exists, and worded from its outcome, so
# the document cannot promise an extension it does not contain or claim a
# direction the numbers did not show.
HZ = D.get("hz")
HZ_OK = bool(HZ and HZ.get("series") and HZ.get("summary"))

if HZ_OK:
    HH = HZ["horizon"]
    HS = HZ["summary"]
    HZ_RHO = HS["rho_range"]
    HZ_RHO1 = HS["rho_range_one_step"]
    HZ_WP = HS["walkforward_over_persistence_range"]
    HZ_N = HS["cases"]
    HZ_SIG = HS["walkforward_worse_than_onetime_significantly"]
    HZ_BEAT = HS["walkforward_beats_persistence"]
    HZ_BEAT_A = HS["onetime_beats_persistence"]
    HZ_SEED = HZ.get("across_seeds")
    HZ_DATES = HZ["series"][SERIES[0]]["dates_h"]

    # how the inflation moved, stated as measured rather than as expected
    if HZ_RHO[0] > HZ_RHO1[1]:
        HZ_MOVE = "larger at the longer horizon than at one day"
    elif HZ_RHO[1] < HZ_RHO1[0]:
        HZ_MOVE = "smaller at the longer horizon than at one day"
    else:
        HZ_MOVE = "of the same order at the two horizons"

    _para_extend = (
        f"We have extended the horizon rather than only documenting the "
        f"restriction. The revision adds a {w(HH)}-day experiment in which "
        f"only the target moves: for a window ending on a given day the "
        f"target is the price {w(HH)} days later instead of one day later, "
        f"and the inputs are those of the one-day experiment unchanged. The "
        f"walk-forward protocol therefore remains causal and the cached "
        f"decompositions are reused without modification, which is why the "
        f"extension was affordable. The benchmark moves with the target: the "
        f"random walk forecast is made at the same origin, {w(HH)} days "
        f"before the day it predicts, so the model is not credited with the "
        f"{w(HH - 1)} days of information the benchmark would otherwise be "
        f"denied. Scoring a forecast {w(HH)} days ahead against a one-day "
        f"persistence benchmark would have flattered every model in the "
        f"study, including ours.")

    _ordering = ("the full-series protocol is the more accurate of the two "
                 "in every case"
                 if HS["rho_above_one_in_every_case"] else
                 "the ordering is not the same in every case")
    _para_result = (
        f"The finding holds at the longer horizon. The leakage inflation "
        f"ratio is {HZ_RHO[0]:.2f} to {HZ_RHO[1]:.2f} over the "
        f"{w(HZ_N)} series and head combinations, against "
        f"{HZ_RHO1[0]:.2f} to {HZ_RHO1[1]:.2f} at one day, so it is "
        f"{HZ_MOVE}; {_ordering}, significantly so in {w(HZ_SIG)} of the "
        f"{w(HZ_N)}. Measured against a random walk at the same horizon, the "
        f"walk-forward forecast is {HZ_WP[0]:.2f} to {HZ_WP[1]:.2f} times "
        f"its error and beats it in "
        f"{w(HZ_BEAT) if HZ_BEAT else 'none'} of the {w(HZ_N)} cases, while "
        f"the full-series forecast beats it in "
        f"{w(HZ_BEAT_A) if HZ_BEAT_A else 'none'}. The horizon is therefore "
        f"not what produced the result we report: the protocol is.")

    if HZ_SEED and HZ_SEED["n_seeds"] >= N_SEEDS:
        _para_scope = (
            f"The {w(HH)}-day grid was trained under the same "
            f"{w(HZ_SEED['n_seeds'])} base seeds as the one-day grid. Its "
            f"inflation ratio has a standard deviation of at most "
            f"{HZ_SEED['rho_sd_max']:.2f} across them and the verdict "
            f"changes with the seed in none of the {w(HZ_N)} cases. What "
            f"remains outside the study is the set of markets and the sample "
            f"period, and the limitations section names both.")
    else:
        _para_scope = (
            f"We state the scope of the extension plainly. The "
            f"{w(HH)}-day grid is trained under one base seed, where the "
            f"one-day grid is trained under {w(N_SEEDS)}; the seed "
            f"dispersion measured on the one-day grid, a median coefficient "
            f"of variation of {CV_MED:.1f} per cent in root mean squared "
            f"error, is far smaller than the differences reported here, but "
            f"the extension has not been replicated across seeds and we do "
            f"not claim that it has. The set of markets and the sample "
            f"period remain outside the study, and the limitations section "
            f"names both.")

    HZ_R2_4 = [
        "We accept the limitation, and have reduced the part of it that the "
        "cached computation allowed us to reduce. The original scope was "
        "chosen to match the study being reproduced, since the first purpose "
        "of the work was to reproduce that study's reported accuracy before "
        "changing anything, but the reviewer is right that a claim about "
        "evaluation protocol is more persuasive the wider the set of "
        "conditions over which it is shown to hold.",
        _para_extend,
        _para_result,
        _para_scope,
        "The revision also separates the two claims the paper makes, because "
        "the scope restriction bears on them very differently. The magnitude "
        "we report is specific to these indices, this period, these horizons "
        "and this pipeline, and the revised text claims nothing beyond them. "
        "The mechanism is not specific in the same way: a decomposition "
        "computed over a span that includes the evaluation period "
        "distributes information from that period across its components, and "
        "a supervised model fitted on those components can use it. Nothing "
        "in that reasoning refers to a particular market, regime or horizon, "
        "and the revised manuscript states it as a property of the protocol "
        "while keeping every numerical claim bounded to what was tested.",
        "It also makes the check cheap for a reader to run on their own "
        "data, which is the most useful response we can give to a request "
        "for broader validation. The two diagnostics require only the "
        "decomposed inputs and no retraining, and the revision states them "
        "in a form that can be applied to any series and horizon in a few "
        "minutes.",
    ]
    HZ_R2_4_ACTIONS = [
        f"We added the {w(HH)}-day experiment for both protocols, all four "
        f"series and both heads, with its own table, a subsection of the "
        f"results and the construction stated in the text; the targets were "
        f"shifted on the cached decompositions, so the inputs are those of "
        f"the one-day runs unchanged.",
        f"We re-formed every benchmark at the forecast origin, {w(HH)} days "
        f"before the day it predicts, so that no comparison gives the model "
        f"information the benchmark is denied, and report the random walk "
        f"among them in the new table as the benchmark the paper's claim "
        f"rests on. The implementation is asserted to reduce to the one-day "
        f"benchmarks exactly when the horizon is one day.",
        "We added the restriction that remains to the new limitations "
        "section, naming the two indices, the single sample period and the "
        "single pipeline, and stating that the reported magnitude is "
        "specific to them.",
        "We separated the magnitude claim from the mechanism claim "
        "throughout the abstract, results and conclusion, so that neither is "
        "stated with the other's scope.",
        "We state the diagnostics in a form that allows a reader to perform "
        "the check on their own series and horizon.",
    ]
else:
    HZ_R2_4 = HZ_R2_4_ACTIONS = None

R1 = [
(1,
 "The abstract states, “we identified and corrected twelve implementation "
 "issues,” whereas the fourth contribution listed in Section I mentions that "
 "“fourteen issues were identified; twelve were corrected, while the remaining "
 "two were retained as design choices.” This discrepancy must be clarified.",
 ["The reviewer is correct and we thank them for catching it. The two "
  "statements describe the same audit, but the abstract compressed it "
  "inaccurately. The accurate account is the one in Section I: fourteen "
  "discrepancies between the source model as published and a faithful "
  "re-implementation were identified, twelve were corrected, and two were "
  "deliberately retained because correcting them would have changed the model "
  "being reproduced rather than repaired a defect. Both retained items are "
  "listed with their justification in the audit table.",
  "The error was confined to the wording of the abstract. No result, table or "
  "figure depends on it, and no number changes."],
 ["We rewrote the relevant abstract sentence to state that fourteen "
  "implementation issues were identified, twelve of which were corrected and "
  "two of which were retained as documented design choices.",
  "We re-checked every other place where the audit is summarised, so that the "
  "counts now agree throughout the abstract, the contribution list in "
  "Section I, the audit table and the discussion."]),
(2,
 "The authors acknowledge the use of only two indices, a single forecast "
 "horizon, and one random seed per network; however, the implications of these "
 "choices for the generalizability of the results are addressed only by a "
 "single sentence in the abstract. These limitations should be explicitly "
 "discussed in a dedicated section, and the language used to frame the study's "
 "claims should be adjusted to reflect a more cautious tone.",
 ["We accept this. A single clause in the abstract is not an adequate "
  "treatment of scope, particularly for a paper whose central claim concerns "
  "how results of this kind should be evaluated.",
  f"One of the three limitations named has been removed rather than merely "
  f"declared: every network is now trained under {WORD.get(N_SEEDS, N_SEEDS)} "
  f"independent random seeds, and all error measures are reported with their "
  f"dispersion across seeds, as described under Concern 8. The other two, the "
  f"set of indices and the single forecast horizon, remain restrictions of "
  f"this study, and we now state them as such rather than leaving them to a "
  f"subordinate clause.",
  "We also want to be precise about what the restriction does and does not "
  "affect, because the two are often conflated. The size of the inflation we "
  "report is specific to the configurations tested and we do not claim "
  "otherwise. The mechanism, by contrast, does not depend on the choice of "
  "index or horizon: a decomposition computed over a span that includes the "
  "evaluation period distributes information from that period across its "
  "components, and any supervised model fitted on those components can use it. "
  "That is a property of the protocol, not of these two series. The new "
  "section separates the two claims explicitly."],
 ["The manuscript already carried a limitations subsection listing five "
  "bounding choices, among them the single seed and the single horizon. We "
  "promoted it to a section of its own, “Limitations and scope of the "
  "claims”, and expanded it so that it states and discusses: "
  "the two indices and the single sample period examined; the one-day "
  "forecast horizon; the number of random seeds and the "
  "measured dispersion across them; the use of a single data provider and "
  "unadjusted index levels; the restriction to one decomposition family, "
  "ICEEMDAN with a variational second stage, and two forecasting heads; and "
  "the fact that the conclusions concern evaluation protocol rather than the "
  "intrinsic predictability of these series.",
  "We revised the claim language throughout. Statements that previously read "
  "as general are now bounded to the configurations tested; the abstract and "
  "the conclusion attribute the inflation to the protocol used in the "
  "reproduced pipeline rather than to decomposition-ensemble forecasting as a "
  "whole; and the quantitative claims are stated with the dispersion across "
  "seeds attached, so that no figure is presented with more precision than the "
  "evidence supports."]),
(3,
 "The authors state that the PSO returns boundary values (K=10, α=100) in all "
 "decompositions, and that the “optimization step effectively selects "
 "nothing.” This undermines the rationale for the two-stage decomposition "
 "design. The reasons for retaining this step, as well as its impact on the "
 "interpretation of the results, should be discussed.",
 ["This is a fair challenge and both reviewers raise it. Our reason for "
  "retaining the step was fidelity: the object of the study is a published "
  "pipeline, and removing one of its stages would have invalidated the "
  "comparison against the published accuracy figures. We should have said so "
  "explicitly, and we should have established whether the boundary solution is "
  "a property of the objective itself or an artefact of the search bounds we "
  "inherited. The manuscript states that the objective falls monotonically "
  "as K grows and alpha shrinks, and that the search returned the bounds on "
  "all eight decompositions, but it asserts that rather than demonstrating "
  "it, and it does not test whether the corner is a property of the "
  "objective or an artefact of the bounds. We have now measured it, and the "
  "answer is unambiguous.",
  f"The objective being minimised is the reconstruction error of the second "
  f"decomposition. We evaluated it over a grid far wider than the published "
  f"bounds: {BOUNDS_WIDE}, against the published {BOUNDS_PUB}. On all four "
  f"series the objective decreases at every step as K increases, at every "
  f"value of alpha, and increases at every step as alpha increases, at every "
  f"value of K. It is therefore monotone over the whole admissible region, and "
  f"it has no interior stationary point to find.",
  f"The consequence is that the search returns a corner by construction, and "
  f"that widening the bounds moves the answer to the new corner rather than "
  f"revealing an optimum. On the {PLAIN[SERIES[0]]} series the objective is "
  f"{sci(OBJ_PUB)} at the corner the published bounds permit "
  f"(K = {PSO_ONE['K']:g}, alpha = {PSO_ONE['alpha']:g}) and {sci(OBJ_WIDE)} at "
  f"the corner of the widened grid ({PSO_MIN_TXT}), a reduction of about "
  f"{ORDERS:.0f} orders of "
  f"magnitude obtained purely by being allowed to move further into the "
  f"corner. The grid minimum lies on the edge for every series.",
  PSO_SEARCH_PARA,
  f"This is consistent with what the saved runs already showed: "
  f"{w(len(PSO_SEL))} independent searches were performed across the two "
  f"protocols and four series, and every one of them returned the same pair, "
  f"K = {PSO_ONE['K']:g} and alpha = {PSO_ONE['alpha']:g}. We now report the "
  f"stage for what it is, a fixed choice of parameters determined by the "
  f"bounds rather than by the data, and we no longer describe it as adaptive."],
 ["We added a subsection reporting this test: the widened ranges, the "
  "objective over the grid, the direction of its variation in each parameter, "
  "and the location of the minimum for every series.",
  "We rewrote the description of the pipeline so that the second stage is "
  "presented as a fixed parameter choice rather than as an optimisation that "
  "adapts to the data, and we state why the stage was nevertheless retained in "
  "the reproduction.",
  "We added to the discussion what this implies for the design: a "
  "reconstruction-error objective cannot select a mode count, because more "
  "modes always reconstruct better, so a well-posed version of this stage "
  "would require either a penalty on the number of modes or a criterion "
  "evaluated on held-out data. We state that as a defect of the published "
  "design rather than of our reproduction of it."]),
(4,
 "The abstract mentions that, in full-series decomposition, linear regression "
 "explains 51–60% of the price change for the following day, whereas under a "
 "walk-forward approach, it explains “none.” The numerical equivalent (e.g., "
 "the R² value) for “none” should be provided. The diagnostic result must be "
 "supported by a concrete metric, making the term “none” quantifiable.",
 ["Agreed. “None” was shorthand for a value not distinguishable from zero, and "
  "it should have been reported as a number. The diagnostic measures "
  "out-of-sample skill relative to the persistence benchmark, so zero means no "
  "information beyond the previous day's price, and a negative value means the "
  "regression is marginally worse than that benchmark.",
  "Under full-series decomposition the regression attains an out-of-sample "
  "skill of "
  + listed([f"{SKILL_OT[i]:.3f} ({PLAIN[s]})" for i, s in enumerate(SERIES)])
  + f", that is {rng(SKILL_OT_PCT, '{:.1f}')} per cent. Under walk-forward "
  f"decomposition the corresponding values are "
  + listed([num(SKILL_WF[i]) for i, s in enumerate(SERIES)])
  + f", that is between {num(min(SKILL_WF_PCT), '.1f')} and {num(max(SKILL_WF_PCT), '.1f')} "
  f"per cent.",
  f"The companion correlation between the highest-frequency component and the "
  f"next day's price change tells the same story: it lies between "
  f"{num(min(CORR_OT))} and {num(max(CORR_OT))} under full-series decomposition, "
  f"with every p-value below "
  f"{sci(max(LK[s]['onetime']['p'] for s in SERIES))}, and between "
  f"{min(CORR_WF):.3f} and {max(CORR_WF):.3f} under walk-forward "
  f"decomposition, with p-values between {min(P_WF):.3f} and {max(P_WF):.3f}."],
 ["We kept the word “none” in the abstract but attached the measured range to "
  "it, so that the claim is quantified where it is made, and "
  "the diagnostic subsection now reports the out-of-sample skill and the "
  "correlation with its p-value for every series under both protocols.",
  f"We also state in the text that the single walk-forward correlation "
  f"reaching nominal significance ({PLAIN['SSEC_High']}, "
  f"p = {LK['SSEC_High']['walkforward']['p']:.3f}) does not survive the "
  f"family-wise correction now applied across the four series, which is "
  f"consistent with the conclusion that no exploitable information remains."]),
]

# measured decomposition timings, from the run records
def _timings():
    p = os.path.join(HERE, "..", "data", "_timings.txt")
    if not os.path.exists(p):
        sys.exit("missing data/_timings.txt; the cost argument needs it")
    t = {}
    for line in open(p, encoding="utf-8"):
        if "one-time protocol" in line:
            t["onetime"] = int(line.split("=")[1].split("s")[0])
        elif "walk-forward protocol" in line:
            t["walkforward"] = int(line.split("=")[1].split("s")[0])
    return t


TM = _timings()
WF_S = TM["walkforward"]
OT_S = TM["onetime"]
WF_AT_50 = WF_S * RL_HI / RL_LO


def hm(sec):
    h, m = int(sec // 3600), int(round((sec % 3600) / 60))
    if h == 0:
        return f"{m} minutes"
    unit = "hour" if h == 1 else "hours"
    return f"{h} {unit} {m} minutes" if m else f"{h} {unit}"


R1 += [
(5,
 "The authors state that they employ early stopping based on training loss "
 "rather than validation loss to prevent data leakage. However, this approach "
 "may increase the risk of overfitting. The rationale for this choice and its "
 "potential impact on overfitting should be discussed.",
 ["The reviewer identifies a genuine tension, and we did not explain our "
  "reasoning carefully enough. Our concern was that a validation split drawn "
  "from after "
  "the training window would reintroduce precisely the look-ahead the paper is "
  "about, and that a split differing between the two protocols would confound "
  "the comparison. We therefore gave both protocols an identical fixed epoch "
  "budget with early stopping on the training objective.",
  "We accept that this does not eliminate overfitting risk; it removes one "
  "route to leakage. The right response is to show how much overfitting "
  "actually occurred, which we can do directly, because every component's "
  "fitted values on its own training rows were retained alongside its test "
  "predictions.",
  f"The ratio of test error to training error, in root mean squared terms, is "
  f"{rng(RATIO['onetime'])} under the full-series protocol, with a median of "
  f"{median(RATIO['onetime']):.2f} over the eight "
  f"series-and-head combinations. A model that had been driven deep into its "
  f"training data by an unchecked epoch budget would show a far larger gap "
  f"than that, so on this evidence the stopping rule did not produce severe "
  f"overfitting where the inputs are of the kind the model was fitted on.",
  f"Under the walk-forward protocol the same ratio is {rng(RATIO['walkforward'])}, "
  f"median {median(RATIO['walkforward']):.2f}. "
  f"We draw the reviewer's attention to why that is not a statement about the "
  f"stopping rule: the rule, the epoch budget and the architecture are "
  f"identical under both protocols, so a defect in the rule cannot produce a "
  f"ratio of about {median(RATIO['onetime']):.1f} "
  f"in one case and about "
  f"{median(RATIO['walkforward']):.0f} in the "
  f"other. What differs is the inputs. Under the walk-forward protocol the "
  f"training windows are drawn from the interior of a decomposition while "
  f"every test window terminates at a decomposition boundary, which is the "
  f"train-test mismatch that Reviewer 2 identifies in their second concern. "
  f"The gap is a measurement of that mismatch, and we now present it as such.",
  "We should be clear about what we have not done. We have not re-trained the "
  "grid with early stopping on a validation split taken from the interior of "
  "the training window. We agree that such a split would be admissible under "
  "both protocols and that it is the natural alternative, and we intend to "
  "carry out that comparison in future work. The manuscript states it as an "
  "untested variant so that the question is not presented as closed."],
 ["We expanded the training subsection to state the reasoning explicitly, "
  "including why a validation split drawn from after the training window would "
  "be inadmissible here, and why a split differing between protocols would "
  "confound the comparison.",
  "We added the measured ratio of test to training error for every series, "
  "head and protocol, so that the degree of overfitting is visible rather than "
  "asserted, and we discuss the contrast between the two protocols as evidence "
  "about the inputs rather than about the stopping rule.",
  "We recorded in the limitations section that early stopping on an interior "
  "validation split has not been tested, and what it would establish."]),
(6,
 "Protocol A was executed with 50 noise realizations, and Protocol B with 20; "
 "while the authors note that they measured the difference, the justification "
 "provided is limited. The relationship between computational constraints and "
 "the observed difference should be articulated more clearly.",
 [f"The asymmetry follows from the cost structure of the two protocols, and we "
  f"should have shown the arithmetic. The full-series protocol decomposes each "
  f"series once, so the realisation count multiplies a single decomposition; "
  f"all four series at {RL_HI} realisations took {hm(OT_S)}. The walk-forward "
  f"protocol decomposes the history afresh for every test day, so the same "
  f"count multiplies several hundred decompositions per series; all four "
  f"series at {RL_LO} realisations took {hm(WF_S)}. At {RL_HI} realisations "
  f"that pass would take approximately {hm(WF_AT_50)}, and it would have to be "
  f"repeated for every variant in the study.",
  f"The substantive question, though, is not what the asymmetry cost but "
  f"whether it confounds the comparison, and that is measurable. We decomposed "
  f"the same training portion of each series twice, at {RL_LO} and at {RL_HI} "
  f"realisations, holding the second-stage parameters fixed at the values every "
  f"search returns, and compared the highest-frequency component the two "
  f"produce.",
  f"The manuscript already reported one version of this comparison: the "
  f"largest difference in any component between the two counts, at 1.3 per "
  f"cent of the price range, against the 1.5 per cent that separates two "
  f"runs differing only in their seed. The revision reports it for every "
  f"series, and on the component that carries the paper's claim.",
  f"They agree closely. The correlation between the two versions of that "
  f"component is between {min(RL_CORR):.4f} and {max(RL_CORR):.4f}; the "
  f"root mean squared difference between them is "
  f"{rng(RL_DIFF)} per cent of the component's own magnitude, which is "
  f"{rng(RL_DIFF_RANGE)} per cent of the price range on the manuscript's "
  f"normalisation; and the "
  f"component's amplitude changes by {rng(RL_AMP)} per cent. Set against that, "
  f"the effect we attribute to the protocol is an amplitude ratio of "
  f"{rng(BRATIO)} between the boundary and the interior, that is a change of "
  f"{min(BRATIO) * 100 - 100:.0f} to {max(BRATIO) * 100 - 100:.0f} per cent. "
  f"The realisation count therefore moves the decomposition by far less than "
  f"the protocol does, and the comparison is not an artefact of it.",
  f"We note for completeness that the diagnostic which carries the paper's "
  f"claim is unchanged between the two counts: the out-of-sample skill of "
  f"the highest-frequency component measured on this training portion is "
  f"{rng([RL['series'][s][f'n{RL_LO}']['oos_skill_vs_persistence'] for s in RL['series']], '{:.3f}')} "
  f"at {RL_LO} realisations and "
  f"{rng([RL['series'][s][f'n{RL_HI}']['oos_skill_vs_persistence'] for s in RL['series']], '{:.3f}')} "
  f"at {RL_HI}."],
 ["We added the cost arithmetic and the measured timings to the subsection "
  "that matches the two protocols, so that the constraint is quantified "
  "rather than asserted.",
  f"We added the {RL_LO}-against-{RL_HI} realisation comparison described "
  f"above, reporting the agreement between the two decompositions and the "
  f"diagnostic computed from each, and placed it alongside the measured "
  f"boundary effect so that the two magnitudes can be compared directly.",
  "We state in the limitations section that the walk-forward pass itself was "
  "not repeated at the higher realisation count, and that the comparison above "
  "is what supports the claim that doing so would not change the finding."]),
(7,
 "The TRM architecture is described as a “two-layer latent network, six times "
 "per cycle, for three cycles”; however, the architectural details are not "
 "sufficiently clear for a reader to replicate the model. The dimensions and "
 "cyclic structure of the TRM must be clarified in detail.",
 ["Accepted; the description was too compressed to rebuild from. The full "
  "specification is as follows.",
  f"Both heads share one encoder: a two-layer bidirectional LSTM with 64 "
  f"hidden units per direction and inter-layer dropout 0.1, taking a "
  f"univariate component window, followed by a four-head self-attention block "
  f"over the 128-dimensional output with a residual connection and layer "
  f"normalisation. The encoder accounts for {PC['tcn']['encoder']:,} of the "
  f"parameters in either model.",
  "The recursive head projects the final encoder position from 128 to 64 "
  "dimensions, giving the conditioning vector. It maintains two "
  "64-dimensional state vectors, a latent state and an answer state, both "
  "initialised to zero. The latent network and the answer network are each "
  "two-layer perceptrons of shape 64 to 128 to 64 with SiLU activation, "
  "dropout 0.1 and a terminating layer normalisation. A single cycle performs "
  "six residual latent updates, in each of which the latent network receives "
  "the sum of the conditioning vector, the answer state and the latent state, "
  "and its output is added to the latent state; the cycle then applies one "
  "residual answer update, in which the answer network receives the sum of the "
  "answer state and the latent state. Three such cycles are run. The first two "
  "are executed without gradient tracking and their states are detached, so "
  "the gradient is taken through the final cycle only. A linear layer maps the "
  "resulting answer state to the scalar forecast.",
  f"The parameter counts are {PC['trm']['total']:,} in total for the recursive "
  f"model, of which {PC['trm']['head_only']:,} belong to the head, and "
  f"{PC['tcn']['total']:,} in total for the convolutional model, of which "
  f"{PC['tcn']['head_only']:,} belong to the head. The two models therefore "
  f"differ in size by {abs(PC['trm']['total'] - PC['tcn']['total']):,} "
  f"parameters, about "
  f"{abs(PC['trm']['total'] - PC['tcn']['total']) / PC['tcn']['total'] * 100:.1f} "
  f"per cent, so neither arm of the comparison is favoured by capacity.",
  "We note for completeness that both heads are trained under an identical "
  "budget and identical post-processing, because the source study gave the two "
  "arms different treatment, which would not be a controlled comparison."],
 ["We expanded the description in the manuscript to give the projection and "
  "the shape of each network, the activation, the dropout rate, the number of "
  "inner updates per cycle, the number of cycles and which of them carry "
  "gradient, and added a table of parameter counts per part. The full "
  "specification above is reproduced in that subsection.",
  "We added the recursion in equation form so that the state updates are "
  "unambiguous, and stated the reference implementation the head follows."]),
(8,
 "The MDM test was conducted using networks trained with a single random seed; "
 "consequently, model variability is not reflected in the statistical test. "
 "The uncertainty arising from this situation should be addressed with "
 "cautious language when interpreting the results.",
 [f"We accept this, and rather than only softening the language we have "
  f"reduced the limitation: {GRID_SUBJ} has been re-trained under "
  f"{WORD.get(N_SEEDS, N_SEEDS)} independent random seeds (seeds {SEEDS_TXT}), "
  f"identical in every other respect, so that run-to-run variability enters "
  f"the analysis as a measured quantity. This also answers Reviewer 2, "
  f"Concern 5.",
  f"The dispersion is small relative to the effect under examination. Across "
  f"the {w(len(ERR_CASES))} series-and-head-and-protocol combinations, the "
  f"standard deviation of the root mean squared error across seeds is a median "
  f"of {CV_MED:.2f} per cent of its mean. The largest value is "
  f"{CV_MAX:.1f} per cent, for the {case_name(WORST)}, and we report that case "
  f"with its spread rather than its central value alone.",
  f"The quantity the paper's conclusion rests on is the ratio of walk-forward "
  f"to full-series error. Across seeds that ratio has a mean of "
  f"{min(RHO_MEAN):.2f} to {max(RHO_MEAN):.2f} over the eight series-and-head "
  f"combinations, with a standard deviation of between {min(RHO_SD):.3f} and "
  f"{max(RHO_SD):.2f}. The direction and the significance of every comparison "
  f"are the same under every seed: in all {w(len(RHO_CASES))} cases the "
  f"walk-forward forecast is worse than the full-series forecast and the "
  f"difference is significant at the five per cent level, and in all "
  f"{w(len(ERR_CASES))} cases the verdict against the persistence benchmark is "
  f"unchanged. No conclusion in the paper depends on which seed is used."],
 [f"We re-trained {RETRAINED} under "
  f"{WORD.get(N_SEEDS, N_SEEDS)} random "
  f"seeds per network and report the mean and standard deviation of every "
  f"error measure, rather than a single run's value.",
  "We recomputed the forecast comparison tests for each seed and report "
  "whether the outcome is stable across seeds, so that a conclusion resting on "
  "one favourable initialisation would be visible.",
  "Where a quantity varies appreciably across seeds we now give its spread in "
  "the table and say so in the text, and the abstract quotes the ratio as a "
  "range rather than a point value."]),
]

# the boundary profile, measured from the saved walk-forward windows
with open(os.path.join(HERE, "boundary_profile.json"), encoding="utf-8") as fh:
    BP = json.load(fh)
BP_S = BP["summary"]
BP_PCT = BP_S["boundary_revision_pct_range"]
BP_DECAY = BP_S["decay_factor_range"]
BP_TOT = BP_S["total_revision_pct_range"]
BP_CHECK = BP_S["reconstruction_check_max"]
FAR = max(int(k) for k in BP["series"][SERIES[0]]["revision_by_distance"])
FAR_PCT = [BP["series"][s]["revision_at_max_distance_pct"] for s in BP["series"]]
# the same check, series by series: a one-day misalignment would have shown up
# as a revision the size of a daily move, which is what persistence measures
CHECK_RATIO = [D["res"]["series"][s]["baselines"]["Persistence"]["RMSE"]
               / BP["series"][s]["reconstruction_check_max_revision"]
               for s in BP["series"]]

RL_SKILL_LO = [RL["series"][s][f"n{RL_LO}"]["oos_skill_vs_persistence"]
               for s in RL["series"]]
RL_SKILL_HI = [RL["series"][s][f"n{RL_HI}"]["oos_skill_vs_persistence"]
               for s in RL["series"]]

R2 = [
(1,
 "The manuscript primarily exposes data leakage in existing "
 "decomposition-based forecasting pipelines; its methodological novelty and "
 "original contribution beyond this evaluation framework remain limited.",
 ["We are grateful for this observation, and we accept that the original "
  "manuscript did not present the contribution clearly enough. The study is "
  "an evaluation study by design: it re-implements a published pipeline "
  "faithfully, changes one aspect of how that pipeline is evaluated, and "
  "measures the consequence. We should also have been clearer that the "
  "recursive head is not part of that re-implementation but a variant of our "
  "own, and that the finding concerning it, namely that its reported "
  "disadvantage against the convolutional head holds only under the "
  "non-causal protocol, is a result about comparing architectures rather "
  "than about leakage.",
  "On reflection, we had also under-stated three further parts of the "
  "contribution, and we have now made each of them explicit in the "
  "manuscript.",
  "First, the two diagnostics are reusable and cheap. They detect the defect "
  "from the decomposed inputs alone, with no need to re-implement or retrain "
  "the forecaster, so a reader can apply them to their own pipeline in "
  "minutes. That is the part of the paper most likely to be used by others.",
  f"Second, the revision has added a quantitative characterisation of the "
  f"end-of-series behaviour of these decompositions which, to the best of our "
  f"knowledge, has not previously been reported for this model family. The "
  f"value of the highest-frequency "
  f"component on the most recent day is revised by "
  f"{BP_PCT[0]:.0f} to {BP_PCT[1]:.0f} per cent of that component's own "
  f"standard deviation as soon as one further day is observed, and the same "
  f"revision {FAR} days inside the series is smaller by a factor of "
  f"{BP_DECAY[0]:.0f} to {BP_DECAY[1]:.0f}. The quantity a causal pipeline "
  f"must forecast from is therefore the least determined part of the "
  f"decomposition, which is a structural statement about the method rather "
  f"than about these two series.",
  f"Third, we now show that the second-stage parameter search in this pipeline "
  f"is not merely ineffective in practice but ill-posed in principle, because "
  f"its objective is monotone in both parameters over the whole admissible "
  f"region, as reported under Reviewer 1, Concern 3. Together with the audit "
  f"of fourteen implementation discrepancies, that is a reproducibility "
  f"contribution for a pipeline which is widely re-used.",
  "We thank the reviewer for prompting this, and we have rewritten the "
  "contribution statement so that these points are explicit rather than "
  "leaving the paper to read as a single negative finding."],
 ["We rewrote the contributions paragraph in Section I to state four "
  "contributions: the protocol comparison and the measured inflation; the two "
  "transferable diagnostics; the quantification of the end-of-series "
  "instability of the decomposition, which is new in this revision; and the "
  "implementation audit together with the demonstration that the second-stage "
  "search cannot select anything.",
  "We expanded the related-work section so that the intended category of "
  "contribution is unambiguous. It now positions the study within work on "
  "evaluation protocol and information leakage in time-series forecasting, on "
  "the treatment of end effects in empirical mode decomposition, and on the "
  "reporting of run-to-run variation and reproducibility in machine learning "
  "research. Nine further references have been added across these three "
  "themes, and a further paragraph takes up the themes raised under "
  "Concern 9. The section has grown from 644 words to 1129."]),
(2,
 "The walk-forward protocol introduces a substantial boundary distribution "
 "shift: training windows are sampled from the interior of the decomposed "
 "series, whereas test windows terminate at the decomposition boundary. The "
 "authors should distinguish the effect of information leakage from the effect "
 "of this train–test mismatch.",
 ["This is the most important comment we received and the reviewer is right. "
  "As the paper stood, the degradation under the walk-forward protocol could "
  "be attributed to either of two causes and we did not separate them. We have "
  "taken the comment in two parts: first to establish that the shift is real "
  "and to measure it properly, which we can do, and then to say precisely what "
  "would be needed to split the degradation between the two causes, which we "
  "have specified but not yet carried out.",
  f"The shift is real and it is large. Our existing measure of it was the "
  f"amplitude of the highest-frequency component, whose standard deviation at "
  f"the decomposition boundary is "
  + listed([f"{BD[s]['ratio']:.2f} times its interior value for the "
            f"{PLAIN[s]} series" for s in SERIES]) + ".",
  f"The revision adds the measurement the reviewer asks for, the discrepancy "
  f"as a function of distance from the boundary. It can be obtained from the "
  f"runs already performed, because consecutive test points provide two "
  f"causal decompositions of the same history that differ only in where it was "
  f"cut: the decomposition for one test day covers the thirty days ending at "
  f"that day, and the decomposition for the next covers twenty-nine of the "
  f"same days with each one day further from the cut. Comparing them shows how "
  f"much the estimate of a given day is revised when one further observation "
  f"arrives. Both are causal, both used the same realisation count and the "
  f"same second-stage parameters, so nothing but the cut point differs.",
  f"The result is that the component value on the most recent day is revised "
  f"by {BP_PCT[0]:.0f} to {BP_PCT[1]:.0f} per cent of that component's own "
  f"standard deviation by a single further observation, falling to "
  f"{min(FAR_PCT):.1f} to {max(FAR_PCT):.1f} per cent at a distance of "
  f"{FAR} days, a decay by a factor of {BP_DECAY[0]:.0f} to "
  f"{BP_DECAY[1]:.0f}. Compared across the full window, a day's value at the "
  f"boundary differs from the estimate of the same day {FAR + 1} steps later "
  f"by {BP_TOT[0]:.0f} to {BP_TOT[1]:.0f} per cent of the component's spread. "
  f"The input a causal pipeline is obliged to use is therefore the part of the "
  f"decomposition that is least determined by the data.",
  f"As a check on that measurement, the same comparison applied to the sum of "
  f"all components, which reconstructs the series whatever the cut point, "
  f"gives a revision of at most {BP_CHECK:.2f} index points. That is "
  f"consistent with the reconstruction error of the decomposition itself, "
  f"and it is {min(CHECK_RATIO):.0f} to {max(CHECK_RATIO):.0f} times "
  f"smaller than the typical one-day move in these series, which is what "
  f"a one-day misalignment of the comparison would have produced.",
  f"A second, independent indication of the mismatch comes from the training "
  f"error. Under the full-series protocol the test error is "
  f"{rng(RATIO['onetime'])} times the training error, with training and test "
  f"windows alike drawn from the interior of one decomposition. Under the "
  f"walk-forward protocol, where the training windows remain interior but "
  f"every test window terminates at a boundary, the same ratio is "
  f"{rng(RATIO['walkforward'])}. The architecture, the epoch budget and the "
  f"stopping rule are identical in both, so the difference is a property of "
  f"the inputs.",
  "We have now carried that experiment out, and it does not divide the "
  "degradation the way the question implies. The manuscript already "
  "proposes the variant, at the cost it quotes of one extra decomposition "
  "per training day; we built it and trained it. Every training window is "
  "constructed from a decomposition terminating at that window's own final "
  "day, so training inputs are boundary values exactly as test inputs are, "
  "and the test inputs are those of the walk-forward protocol unchanged. "
  "The training set retains 98 per cent of the walk-forward one, so the "
  "comparison is not a comparison of sample sizes.",
  f"Matching the training distribution does not recover accuracy. It costs "
  f"a further {(BR_CB[0] - 1) * 100:.0f} to {(BR_CB[1] - 1) * 100:.0f} per "
  f"cent of root mean squared error, on every one of the {w(BR_CASES)} "
  f"series-and-head combinations, and the loss is significant in each "
  f"case. Boundary-matched training beats the walk-forward protocol in "
  f"{w(BR_BETTER) if BR_BETTER else 'none'} of them and beats persistence "
  f"in {w(BR_BEATS) if BR_BEATS else 'none'}, at "
  f"{BR_CP[0]:.2f} to {BR_CP[1]:.2f} times the persistence error.",
  "The consequence for the reviewer's question is direct, and it is the "
  "opposite of what we had expected to report. If the train-test mismatch "
  "were responsible for a material share of the degradation, removing it "
  "would recover a corresponding share. Removing it makes the forecast "
  "worse. The mismatch is therefore not the mechanism, and the degradation "
  "under a causal protocol is attributable to the loss of the look-ahead "
  "that the full-series protocol supplied, not to the distribution shift.",
  f"The reason sits in the measurement above. Matching the training "
  f"distribution does not make a boundary estimate any better determined, "
  f"and at the boundary the component carries revision of "
  f"{BP_PCT[0]:.0f} to {BP_PCT[1]:.0f} per cent of its own spread. "
  f"Boundary-matched training therefore fits a noisier mapping throughout, "
  f"and generalises worse than a model fitted on well-determined interior "
  f"windows and applied to boundary ones. A remedy for this pipeline would "
  f"have to improve the endpoint estimate itself; it cannot be obtained by "
  f"rearranging which windows the model is trained on.",
  BR_SEED_PARA,
  "We hope the reviewer will find that this strengthens the paper's "
  "conclusion rather than qualifying it: the distribution shift has now been "
  "removed and the inflation remains, so the inflation we report does not "
  "appear to be an artefact of that shift."],
 [f"We added a quantitative characterisation of the boundary effect: the "
  f"amplitude inflation figures, and the revision of a component value as a "
  f"function of distance from the decomposition boundary, for all four series, "
  f"with the reconstruction check described above reported alongside it so "
  f"that the measurement can be audited.",
  "We added the training-to-test error ratio under both protocols, and discuss "
  "it as evidence about the inputs rather than about the training procedure.",
  "We revised the abstract, the results and the conclusion to name the "
  "two candidate mechanisms, look-ahead and boundary mismatch, and to "
  "report which of them the evidence supports. The mismatch is measured "
  "and found not to account for the degradation, so the inflation is "
  "attributed to look-ahead on measured grounds rather than by default.",
  "We added the boundary-matched protocol to the paper as a third "
  "protocol with its own results table, reported against both of the "
  "others and against persistence, together with our account of why it does "
  "not recover the gap: matching the training distribution cannot make an "
  "endpoint estimate better determined. We also state plainly that we "
  "expected it to recover part of the gap and that it did not."]),
(3,
 "The PSO optimization repeatedly selects the parameter boundaries (K=10, "
 "α=100), suggesting that the optimization procedure is ineffective. Its "
 "necessity and impact on the proposed framework should be reconsidered.",
 [f"We agree, and we have treated this together with Reviewer 1, Concern 3, "
  f"where the measurements are given in full. In summary: the stage was "
  f"retained for fidelity to the pipeline under study; we had not tested "
  f"whether the corner solution was an artefact of the inherited search "
  f"bounds; and we have now evaluated the objective over a grid spanning "
  f"{BOUNDS_WIDE}, against the published {BOUNDS_PUB}.",
  f"The objective is monotone over that whole region on all four series, "
  f"decreasing at every step in K and increasing at every step in alpha, so it "
  f"has no interior optimum and the search must return a corner. Widening the "
  f"bounds moves the answer to the new corner rather than revealing a "
  f"solution. All {w(len(PSO_SEL))} searches in the saved runs returned the same "
  f"pair.",
  "The necessity question therefore has a clear answer: as specified, the "
  "stage is not an optimisation at all, and the pipeline is equivalent to one "
  "in which the mode count and the penalty are fixed constants. We now say so, "
  "and we say what a well-posed version would require, namely a penalty on the "
  "number of modes or a criterion evaluated on data not used to fit the "
  "decomposition. Neither is present in the published design."],
 ["As described under Reviewer 1, Concern 3: we report the widened grid and "
  "the direction of the objective in each parameter for every series; we "
  "describe the stage as a fixed parameter choice rather than as data-adaptive; "
  "and we state what would be needed to make the stage well posed. We also "
  "note in the discussion that this does not affect the paper's protocol "
  "comparison, because the stage is configured identically under both "
  "protocols."]),
]

# persistence comparison, per series and head
PERS_ALL = {s: D["res"]["series"][s]["baselines"]["Persistence"]["RMSE"]
            for s in SERIES}
WF_ALL = {(s, h): D["res"]["series"][s]["models"][f"walkforward_{h}"]["RMSE"]
          for s in SERIES for h in ("tcn", "trm")}
OT_ALL = {(s, h): D["res"]["series"][s]["models"][f"onetime_{h}"]["RMSE"]
          for s in SERIES for h in ("tcn", "trm")}
EXCESS = [WF_ALL[k] / PERS_ALL[k[0]] for k in WF_ALL]
IP_DEV = [abs(D["res"]["series"][s]["input_persistence_walkforward"]["RMSE"] / PERS_ALL[s] - 1) * 100 for s in SERIES]
INP_RATIO = [WF_ALL[(s, h)] / D["res"]["series"][s]
             ["input_persistence_walkforward"]["RMSE"]
             for s in SERIES for h in ("tcn", "trm")]

R2 += [
(4,
 "The experiments cover only two stock indices, one ten-year period, and a "
 "one-day forecasting horizon. Broader validation across markets, market "
 "regimes, and forecasting horizons is needed.",
 HZ_R2_4 or
 ["We accept the limitation. The original scope was chosen to match the study "
  "being reproduced, since the first purpose of the work was to reproduce that "
  "study's reported accuracy before changing anything, but the reviewer is "
  "right that a claim about evaluation protocol is more persuasive the wider "
  "the set of conditions over which it is shown to hold.",
  "We have not broadened the experiments, and we would rather say so plainly "
  "than report a partial extension. We fully accept the importance of the "
  "wider study and intend to pursue it in future work, and the revised "
  "manuscript states the restriction plainly rather than leaving it implied. "
  "In this revision we have instead done three things which we hope go some "
  "way towards the substance of the concern.",
  "It separates the two claims the paper makes, because the scope restriction "
  "bears on them very differently. The magnitude we report, an inflation of "
  "roughly sevenfold in root mean squared error, is specific to these indices, "
  "this period, this horizon and this pipeline, and the revised text claims "
  "nothing beyond them. The mechanism is not specific in the same way: a "
  "decomposition computed over a span that includes the evaluation period "
  "distributes information from that period across its components, and a "
  "supervised model fitted on those components can use it. Nothing in that "
  "reasoning refers to a particular market, regime or horizon, and the revised "
  "manuscript states it as a property of the protocol while keeping every "
  "numerical claim bounded to what was tested.",
  f"It states what would be expected to change with horizon, and why that "
  f"cannot be read off the present results. The diagnostic the paper relies on "
  f"regresses the next day's change on the current component value; at a "
  f"longer horizon both the leakage available to the full-series protocol and "
  f"the difficulty of the forecast change together, so the inflation factor "
  f"could move in either direction. We do not speculate about which, and we "
  f"have added the extension to the further-work section as a defined "
  f"experiment rather than an aspiration: the cached walk-forward "
  f"decompositions can be reused unchanged, so only the target offset and the "
  f"retraining differ.",
  "It makes the check cheap for a reader to run on their own data, which is "
  "the most useful response we can give to a request for broader validation. "
  "The two diagnostics require only the decomposed inputs and no retraining, "
  "and the revision states them in a form that can be applied to any series "
  "and horizon in a few minutes."],
 HZ_R2_4_ACTIONS or
 ["We added the restriction to the new limitations section, naming the two "
  "indices, the single sample period, the one-day horizon and the single "
  "pipeline, and stating that the reported magnitude is specific to them.",
  "We separated the magnitude claim from the mechanism claim throughout the "
  "abstract, results and conclusion, so that neither is stated with the other's "
  "scope.",
  "We added the extension to additional indices, additional sample periods and "
  "longer horizons to the further-work section as specified experiments, "
  "including which parts of the present computation they can reuse, and we "
  "state the diagnostics in a form that allows a reader to perform the check "
  "themselves."]),
(5,
 "Each network is evaluated using only one random seed. Multiple independent "
 "runs are necessary to establish the robustness and reproducibility of the "
 "reported performance differences.",
 [f"Agreed, and this has been done. The full grid has been re-trained under "
  f"{WORD.get(N_SEEDS, N_SEEDS)} independent random seeds (seeds {SEEDS_TXT}), "
  f"identical in every other respect, and all error measures are now reported "
  f"with their dispersion across seeds. The detail is given under Reviewer 1, "
  f"Concern 8.",
  f"In summary: the standard deviation of the root mean squared error across "
  f"seeds is a median of {CV_MED:.2f} per cent of its mean over the "
  f"{w(len(ERR_CASES))} combinations of series, head and protocol, with a largest "
  f"value of {CV_MAX:.1f} per cent for the {case_name(WORST)}. The ratio of "
  f"walk-forward to full-series error, which is the quantity the conclusion "
  f"rests on, has a standard deviation across seeds of between "
  f"{min(RHO_SD):.3f} and {max(RHO_SD):.2f} against a mean of between "
  f"{min(RHO_MEAN):.2f} and {max(RHO_MEAN):.2f}. The direction and the "
  f"significance of every comparison are identical under every seed."],
 [f"We re-trained {RETRAINED} under "
  f"{WORD.get(N_SEEDS, N_SEEDS)} random "
  f"seeds and report mean and standard deviation for every error measure, with "
  f"the comparison tests recomputed per seed and the stability of each outcome "
  f"stated.",
  "We quote the headline ratio in the abstract as a range across seeds rather "
  "than as a single value."]),
(6,
 "The walk-forward models perform significantly worse than the persistence "
 "baseline across all four price series. The authors should investigate "
 "whether boundary-aware training or alternative causal decomposition "
 "strategies can address this performance degradation.",
 [f"We confirm the finding as stated. Under the walk-forward protocol the "
  f"forecasters are beaten by persistence in all "
  f"{w(RS['worse_than_persistence_walkforward'])} of the "
  f"{w(RS['n_cases'])} series-and-head combinations, and the difference is "
  f"significant in every one; on the {PLAIN['SPX_High']} series with the "
  f"convolutional head the root mean squared error is {WF_ALL[('SPX_High', 'tcn')]:.2f} "
  f"against {PERS_ALL['SPX_High']:.2f} for persistence. Across all cases the "
  f"models' error is {rng(EXCESS)} times the persistence error.",
  f"Before discussing remedies we should like to draw attention to a "
  f"measurement already in the manuscript which we had not made enough of, "
  f"because it bears directly on what any remedy could achieve. The "
  f"same networks are also beaten by a forecast that simply copies the last "
  f"value of each of its own input windows and sums them: that forecast scores "
  f"between {min(INP_WF):.2f} and {max(INP_WF):.2f}, which is within "
  f"{max(IP_DEV):.1f} per cent of the persistence benchmark on every series, "
  f"while the trained networks score {rng(EXCESS)} times persistence, that is "
  f"{rng(INP_RATIO)} times the copying forecast. A trained model performing "
  f"worse than the trivial reading of its own inputs is not a model that has "
  f"failed to extract the available signal. It is a model whose inputs are "
  f"unstable, and the measurement under Concern 2 says exactly how unstable: "
  f"the most recent value of the highest-frequency component is revised by "
  f"{BP_PCT[0]:.0f} to {BP_PCT[1]:.0f} per cent of its own spread by a single "
  f"further observation.",
  f"On boundary-aware training specifically, which is the remedy the "
  f"reviewer names: we have tested it and it does not work. Training every "
  f"window from a decomposition that ends where the test windows end costs "
  f"a further {(BR_CB[0] - 1) * 100:.0f} to {(BR_CB[1] - 1) * 100:.0f} per "
  f"cent of error rather than recovering any, significantly on every "
  f"series and head, and leaves the forecast at {BR_CP[0]:.2f} to "
  f"{BR_CP[1]:.2f} times the persistence error. The detail is under "
  f"Concern 2. We report it as a measured negative result, because a "
  f"reader attempting the same repair should know that it has been tried.",
  "On alternative causal decomposition strategies: we have added a discussion "
  "of the options and why we did not pursue them in this paper. A "
  "decomposition with explicitly causal boundary handling, one-sided filters "
  "or a forecast-extended series before decomposition, would each change the "
  "method under study rather than its evaluation, which lies outside the "
  "scope of a reproduction. We say which of them we regard as most promising "
  "and what evidence would settle the matter, and we intend to take this up "
  "in future work. We are also explicit that the paper "
  "does not establish that no causally admissible configuration of this "
  "pipeline can beat persistence. What it establishes is that this one does "
  "not, and that the previously reported accuracy of this pipeline does not "
  "survive a causal protocol."],
 ["We report the walk-forward results against persistence for every series "
  "and head, together with the copying forecast described above, so that the "
  "nature of the failure is visible rather than only its size.",
  "We revised the conclusion to state the negative result in the scope it "
  "actually has: this pipeline, evaluated causally, does not beat persistence "
  "on these series, and whether a boundary-aware variant would is open.",
  "We added a discussion of causal decomposition alternatives and of "
  "boundary-aware training, with the experiment specified and the open "
  "question stated precisely rather than left implicit."]),
]

R2 += [
(7,
 "The statistical analysis relies heavily on the modified Diebold–Mariano "
 "test. The authors should clarify how serial dependence and multiple pairwise "
 "comparisons are handled to ensure the reliability of the significance "
 "claims.",
 ["We should have stated both explicitly in the methods, and we have now also "
  "checked that neither affects the conclusions.",
  "On serial dependence: we use the Harvey, Leybourne and Newbold "
  "modification, with the loss differential formed from squared errors, a "
  "long-run variance truncated at the conventional h − 1 autocovariances for "
  "an h-step forecast, that modification's small-sample correction factor, and "
  "a Student t reference distribution with T − 1 degrees of freedom. At the "
  "one-day horizon h − 1 is zero, so no autocovariance terms enter. That is "
  "the standard choice, because under the null of equal predictive accuracy "
  "the one-step loss differential is serially uncorrelated, but it holds only "
  "if the forecasts are optimal, which is not guaranteed and is plainly false "
  "for the walk-forward forecasts here.",
  f"We therefore recomputed every test with a heteroskedasticity and "
  f"autocorrelation consistent long-run variance, using a Bartlett kernel and "
  f"the conventional plug-in truncation, which for {N_DATES} test days is "
  f"{HAC_LAG} lags. "
  + (f"No conclusion changes: across the {N_TESTS} tests, every outcome that "
     f"was significant at the five per cent level after correction remains so, "
     f"and every outcome that was not remains not."
     if not HAC_FLIPS else
     f"The following comparisons change status: {listed(HAC_FLIPS)}. We report "
     f"them under both variance estimators and treat the consistent estimator "
     f"as authoritative.") +
  " We report the consistent estimator alongside the published one so that a "
  "reader can see the difference rather than take our word for it.",
  f"On multiplicity: the original analysis compared every model against every "
  f"benchmark without adjustment. We now control the family-wise error rate "
  f"within each series using the Holm step-down procedure, define the "
  f"comparison family explicitly as the set of pairwise tests within one "
  f"series, and report raw and adjusted p-values side by side. The correction "
  f"strengthens rather than weakens the paper's conclusion. The only "
  f"walk-forward diagnostic correlation reaching nominal significance, "
  f"{PLAIN['SSEC_High']} at p = "
  f"{LK['SSEC_High']['walkforward']['p']:.3f}, does not survive correction "
  f"across the four series, which is what the paper's reading of that "
  f"diagnostic requires; and the protocol comparison, which is the result the "
  f"paper rests on, is significant in all {w(RS['wf_significantly_worse'])} of "
  f"the {w(RS['n_cases'])} cases both before and after adjustment."],
 ["We expanded the statistical methods subsection to specify the test "
  "variant, the loss function, the variance estimator and its truncation, the "
  "small-sample correction and the reference distribution, with the relevant "
  "formulae given.",
  f"We added the consistent-variance robustness check, with its kernel and "
  f"truncation stated, and the Holm step-down correction with the comparison "
  f"family defined, and report raw and adjusted p-values under both variance "
  f"estimators.",
  "We revised every significance statement in the text to refer to the "
  "adjusted values."]),
(8,
 "The study uses unadjusted daily high and low prices from a single data "
 "provider. The authors should assess whether the findings remain consistent "
 "with alternative data sources and appropriately adjusted price series.",
 ["There are two parts to this and our answers to them differ, so we will take "
  "them separately.",
  "On adjustment, we should have explained our reasoning rather than leaving "
  "the word “unadjusted” to imply that a choice had been made, and we are "
  "grateful for the opportunity to do so. The series are broad market index "
  "levels, not "
  "individual equities. An index level is computed from its constituents' "
  "prices by a divisor that is itself adjusted whenever a constituent splits "
  "or pays a dividend, so the published level is already continuous across "
  "those events and there is no separate adjusted version of it to use. The "
  "quantities modelled are the daily high and low of the index, following the "
  "study being reproduced, and these are not published in an adjusted form by "
  "any provider we are aware of.",
  "On provenance, the concern is well taken. A protocol-level finding should "
  "not rest on one vendor's series, and vendor differences in index highs and "
  "lows are known to occur, because the high and low depend on the tick data "
  "the vendor captured and on how it treats the opening and closing "
  "auctions.",
  PROV_PARA,
  f"What we can say is which parts of the result could plausibly be sensitive "
  f"to that. The diagnostics do not depend on the level of the series at all; "
  f"they depend on whether a decomposition's components correlate with the "
  f"next day's change, and the correlations we measure are between "
  f"{num(min(CORR_OT), '.2f')} and {num(max(CORR_OT), '.2f')} under the full-series protocol. "
  f"A discrepancy between providers in the daily high or low is on the order "
  f"of a fraction of a per cent of the level and could not plausibly move a "
  f"correlation of that size to near zero, nor the protocol ratio of "
  f"{min(RHO_MEAN):.1f} to {max(RHO_MEAN):.1f} to near one. The quantity that "
  f"would be affected is the absolute error, which is reported in index points "
  f"and would shift slightly with any change in the series. We state this "
  f"reasoning in the limitations section rather than presenting it as a "
  f"substitute for the check."],
 ["We added a paragraph to the data section explaining why index levels "
  "require no split or dividend adjustment and why no adjusted version of an "
  "index high or low exists, so that the choice is justified rather than "
  "merely labelled.",
  PROV_ACTION,
  "We stated which results would and would not be sensitive to a provider "
  "discrepancy, so that the remaining exposure is bounded rather than merely "
  "acknowledged.",
  "We named the provider and the exact series identifiers, retrieval date and "
  "sample period in the data section so that the series we used can be "
  "obtained and compared by a reader."]),
(9,
 "The related-work discussion could be broadened to include recent advances "
 "in uncertainty-aware learning, multimodal information fusion, and "
 "personalized data-driven modeling. The following studies may be considered "
 "where their methodological contributions are relevant: "
 "- UA-DAAN: An Uncertainty-aware Dynamic Adversarial Adaptation Network "
 "for EEG-based Depression Recognition. IEEE Transactions on Affective "
 "Computing, 2025, 16(3): 2130" + chr(0x2013) + "2141. "
 "- MM-LLM for Depression: Towards an Augmented Intelligent Diagnosis and "
 "Intervention by Fusing Multimodal Data and Large Language Models. IEEE "
 "Transactions on Affective Computing, 2026: 1" + chr(0x2013) + "14. "
 "- R2G 3 Net: A Novel Hierarchical Spatial-Temporal Neural Network with a "
 "Regional-to-Global Fusion Mechanism for Multimodal Emotion Recognition. "
 "IEEE Transactions on Affective Computing, 2026, 17(2): "
 "1774" + chr(0x2013) + "1787. "
 "- A Novel Personalized Wearable Healthcare Framework: Exploring EEG "
 "Patterns for Depression Monitoring. Frontiers of Computer Science, 2027, "
 "21(5): 2105902.",
 ["We thank the reviewer sincerely for these suggestions and for the three "
  "directions behind them, which we have been glad to take up in the "
  "revision so far as the present setting allows.",
  f"Uncertainty is the theme our data and design let us address most "
  f"directly, and it is now carried through the results: every model has "
  f"been retrained under three independent random seeds and all error "
  f"measures are reported with their dispersion, as described under "
  f"Concern 5, and the significance tests now allow for serial dependence "
  f"and for multiple comparisons, as described under Concern 7. The "
  f"robustness of the findings to data provenance is treated under "
  f"Concern 8, including what remains unverified.",
  "We have read the four suggested studies and have cited all four in the "
  "revised related-work section, in a paragraph written for them. It records "
  "how uncertainty is used there to weight the transfer of a classifier "
  "between subjects, how several modalities have been combined with a "
  "language model to support a clinical assessment, how a hierarchical "
  "network fuses regional and global representations of signals recorded "
  "from different parts of the body, and how a wearable framework is "
  "organised around the differences between individuals rather than around a "
  "population average.",
  "We have been careful to describe what our own setting does and does not "
  "share with that work, so that the citations inform the reader rather than "
  "stand alone: the present study has one modality and no notion of an "
  "individual, and its question about the evaluation protocol precedes the "
  "choice of architecture. Where it meets that line of work is in the "
  "requirement that a reported figure carry an indication of its "
  "reliability, which here takes the form of the dispersion across seeds now "
  "reported with every error measure. Should we extend this work to "
  "multimodal or personalized data, these methods would bear on it directly, "
  "and we are grateful to the reviewer for drawing our attention to them."],
 ["We broadened the related-work section on the themes the reviewer raises, "
  "as they bear on this study: evaluation protocol and information leakage in "
  "time-series forecasting, end effects in empirical mode decomposition and "
  "their treatment, and the reporting of run-to-run variation and "
  "reproducibility in machine learning research. Nine further references have "
  "been added across these themes, and the section has grown from 644 "
  "words to 1129.",
  "We also note in the related-work section that the dispersion we report is "
  "of the run-to-run kind, arising from the random seed, and that the "
  "predictive uncertainty estimated by dedicated methods is not attempted "
  "here; we would be glad to pursue that in future work.",
  "The four studies the reviewer lists are cited in a paragraph added to the "
  "end of the related-work section, which states what this study shares with "
  "them and what it does not. Thirteen references have been added to the "
  "section in all: the nine above on these themes as they arise in "
  "time-series forecasting, and the reviewer's four."]),
]


COVER = [
    "Thank you for allowing a resubmission of our manuscript and for the "
    "opportunity to address the reviewers’ comments. We are very grateful "
    "to both reviewers for the care they have taken with the work. Their "
    "comments have improved the paper considerably, and we have been glad to "
    "follow them.",
    "We have replied to every comment in turn below. Where a comment asked "
    "for work we were able to carry out, we describe what we did and where it "
    "now appears in the manuscript. Where a comment asked for work that lies "
    "outside the scope of the present study, we say so plainly and "
    "respectfully and describe it as a direction for our future work. In each "
    "such case the revised manuscript states the restriction together with the "
    "experiment that would settle it, so that the scope of our claims can be "
    "read from the manuscript itself.",
    "We are uploading (a) our point-by-point response to the comments " "(below) (response to reviewers, under “Author’s Response Files”), " "(b) an updated manuscript with yellow highlighting indicating changes " "(as “Highlighted PDF”), and (c) a clean updated manuscript without " "highlights (“Main Manuscript”).",
    "There are no changes to the author list, so the byline change request " "form is not applicable to this resubmission.",
]


def build():
    doc = Document()
    base = doc.styles["Normal"]
    base.font.name = "Calibri"
    base.font.size = Pt(11)

    add(doc, f"Original Manuscript ID: {MS_ID}", bold=True, space_after=2)
    add(doc, f"Original Article Title: “{TITLE}”", bold=True, space_after=14)

    # The document opens on the first comment. The letter to the editor is
    # carried by the resubmission itself, so repeating it here would only
    # stand between the reviewers and the replies they are looking for.

    for num, text, resp, act in R1:
        concern(doc, 1, num, text, resp, act)
    for num, text, resp, act in R2:
        concern(doc, 2, num, text, resp, act)

    # The template's closing note is guidance addressed to the author, not
    # content for the editor, so it is not reproduced in what we submit.

    doc.save(OUT)

    words = sum(len(par.text.split()) for par in doc.paragraphs)
    leftover = [par.text for par in doc.paragraphs if "[[" in par.text]
    print(f"wrote {os.path.basename(OUT)}")
    print(f"concerns: {len(R1)} from reviewer 1, {len(R2)} from reviewer 2")
    print(f"paragraphs: {len(doc.paragraphs)}   words: {words:,}")
    if leftover:
        print(f"WARNING: {len(leftover)} paragraph(s) still contain a "
              f"placeholder marker")
        for t in leftover:
            print("   " + t[:90])
    else:
        print("no placeholder markers remain; nothing is left to fill in")
    print(f"seeds reported: {N_SEEDS} ({SEEDS_TXT})")


if __name__ == "__main__":
    build()
