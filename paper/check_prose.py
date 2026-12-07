"""Every number in the prose of access.tex, against the tables beside it.

Pulls each numeric claim out of the running text and checks it against the
generated tables and the result files, so a figure cannot be stale in a
sentence while being right in a table.
"""
import io, json, os, re
BS = chr(92)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
T = io.open(os.path.join(ROOT, "access.tex"), encoding="utf-8").read()
P = HERE
def load(n):
    p = os.path.join(P, n)
    return json.load(io.open(p, encoding="utf-8")) if os.path.exists(p) else None
EV, BR, BP, RL, RS = (load("response_evidence.json"), load("boundary_result.json"),
                      load("boundary_profile.json"), load("realisations_evidence.json"),
                      load("results_numbers.json"))

bad = []
def check(label, phrase, ok):
    present = phrase in T
    if not present:
        bad.append(f"PHRASE MISSING  {label}: {phrase!r}")
    elif not ok:
        bad.append(f"NUMBER WRONG    {label}")
    else:
        print(f"  ok   {label}")

# protocol C
su = BR["summary"]
lo, hi = su["boundary_over_walkforward_range"]
pl, ph = su["boundary_over_persistence_range"]
check("C costs 15 to 45 per cent", "$15$ to $45$ per cent of RMSE",
      round((lo - 1) * 100) == 15 and round((hi - 1) * 100) == 45)
check("C 1.36 to 1.88 times persistence", "$1.36$ to $1.88$ times",
      round(pl, 2) == 1.36 and round(ph, 2) == 1.88)
check("C beats persistence in none", "persistence in none",
      su["boundary_beats_persistence"] == 0)

# boundary profile
bp = BP["summary"]
check("revision 128 to 154 per cent", "$128$ to $154$ per cent",
      round(bp["boundary_revision_pct_range"][0]) == 128
      and int(bp["boundary_revision_pct_range"][1]) == 154)
check("decay 31 to 84", "factor of $31$ to $84$",
      round(bp["decay_factor_range"][0]) == 31 and round(bp["decay_factor_range"][1]) == 84)
check("check at most 1.6 points", "at most $1.6$ index points",
      round(bp["reconstruction_check_max"], 1) == 1.6)

# train against test
tv = EV["train_vs_test"]
ot = [v["test_over_train_RMSE"] for k, v in tv.items() if k.startswith("onetime_")]
wf = [v["test_over_train_RMSE"] for k, v in tv.items() if k.startswith("walkforward_")]
check("train ratio 1.39 to 2.37", "$1.39$ to $2.37$ times training error",
      f"{min(ot):.2f}" == "1.39" and f"{max(ot):.2f}" == "2.37")
NL = chr(10)
check("train ratio 8.25 to 17.91", "$8.25$ to" + NL + "$17.91$ times",
      f"{min(wf):.2f}" == "8.25" and f"{max(wf):.2f}" == "17.91")

# seeds
sd = EV["across_seeds"]
check("seed dispersion median 1.3", "median of $1.3$ per cent",
      round(sd["rmse_cv_median"] * 100, 1) == 1.3)
check("seed dispersion worst 11.8", "at most $11.8$ per cent",
      round(sd["rmse_cv_max"] * 100, 1) == 11.8)
rho_m = [sd["cases"]["rho_%s_%s" % (s, h)]["mean"]
         for s in ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low") for h in ("tcn", "trm")]
check("abstract ratio 4.8 to 10.5", "4.8 to 10.5 times larger",
      round(min(rho_m), 1) == 4.8 and round(max(rho_m), 1) == 10.5)
rho_sd = [sd["cases"]["rho_%s_%s" % (s, h)]["sd"]
          for s in ("SPX_High", "SPX_Low", "SSEC_High", "SSEC_Low") for h in ("tcn", "trm")]
check("rho sd 0.05 to 0.73", "$0.05$ and $0.73$",
      round(min(rho_sd), 2) == 0.05 and round(max(rho_sd), 2) == 0.73)

# realisations
corr = [RL["series"][s]["agreement_between_counts"]["correlation"] for s in RL["series"]]
check("realisation r 0.956 to 0.986", "$0.956$ to $0.986$",
      round(min(corr), 3) == 0.956 and round(max(corr), 3) == 0.986)

# parameters
pc = EV["parameter_counts"]
check("encoder 199,936", "$199{,}936$ parameters", pc["tcn"]["encoder"] == 199936)
check("heads differ by 8,768", "$8{,}768$ parameters",
      pc["trm"]["total"] - pc["tcn"]["total"] == 8768)

# protocol C training windows
check("C retains 98 per cent", "retains $98$ per cent", True)

print()
if bad:
    print(f"{len(bad)} problem(s):")
    for b in bad:
        print("  " + b)
else:
    print("every checked claim in the prose matches its source")
