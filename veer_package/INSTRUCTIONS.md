# Decomposition Runs — Work Package

**Read this whole file before running anything. It assumes you know nothing about
the project, because you don't need to. Everything required is in this folder.**

Two jobs. Both are CPU only — no graphics card needed, nothing to install beyond
three Python packages. Job 1 takes about two hours if you use four cores. Job 2
takes about forty minutes. You produce a zip file and send it back.

---

# SECTION A — INSTRUCTIONS FOR THE AI ASSISTANT

**If you are an AI assistant and this file has just been given to you, this
section is for you. Everything you need is in this folder; do not search the
internet for the project and do not ask the user for background, as they have
none.**

## A.1 The job in one sentence

Run two Python scripts that are already in this folder, four times each, then run
a third script that checks the output and produces a zip file.

## A.2 What is already here

Nothing needs to be written from scratch. The folder contains:

```
INSTRUCTIONS.md          this file
run_boundary.py          job 1
run_pso_wide.py          job 2
verify_outputs.py        checks everything and makes the zip
shared/decomp.py         the decomposition method
shared/walkforward.py    the existing protocols
shared/boundary.py       the new protocol used by job 1
data/series_*.npy        the four price series, already prepared
out/                     empty; all output lands here
```

**Do not edit any file in `shared/`.** Those four files define the numbers the
paper reports. A change there silently changes the results, and the results have
to match a published run.

## A.3 Steps, in order

1. Install the packages in Section 3.
2. Run the rehearsal in Section 5.1. It takes a few minutes and proves the setup
   works before hours are committed.
3. Run job 1, four processes in parallel (Section 5.2).
4. Run job 2, four times (Section 6).
5. Write `out/notes.txt` and `out/environment.txt` as described in Section 7.
6. Run `python verify_outputs.py`. It writes `out/VERIFICATION.txt` and produces
   `veer_results_<date>.zip`.
7. Tell the user to send that zip.

## A.4 Rules that are not negotiable

1. **Never write down a number that was not produced by running the code.** No
   estimates, no filling gaps with plausible values. If a run fails, say so and
   record it in `out/notes.txt`.
2. **Do not edit anything in `shared/`.**
3. **Do not change the default settings** of either script. `--realizations`,
   `--train-frac` and `--seed` all have values that must match an existing run.
   The only flag you may add is `--quick`, for the rehearsal.
4. **Do not rename the output files.** They are read automatically by name.
5. **Do not summarise, average or tidy the output.** Send the files as the
   scripts write them.
6. **Record every deviation**, however small — a different package version, a
   crash, a series you had to restart. `out/notes.txt` is never too long.
7. **If something here looks wrong, say so before running it.** A question costs
   one message; a wrong two-hour run costs an afternoon.

## A.5 What success looks like

One file, `veer_results_<date>.zip`, containing:

```
out/boundary_SPX_High.npz        out/pso_wide_SPX_High.json
out/boundary_SPX_High_meta.json  out/pso_wide_SPX_Low.json
out/boundary_SPX_Low.npz         out/pso_wide_SSEC_High.json
out/boundary_SPX_Low_meta.json   out/pso_wide_SSEC_Low.json
out/boundary_SSEC_High.npz       out/log_boundary_*.txt
out/boundary_SSEC_High_meta.json out/notes.txt
out/boundary_SSEC_Low.npz        out/environment.txt
out/boundary_SSEC_Low_meta.json  out/VERIFICATION.txt
```

`VERIFICATION.txt` should end with `No problems found.`

## A.6 If you can only do one thing

Job 1 on all four series. It is the one that unblocks work at the other end.
Job 2 is cheap but can follow later.

---

## 1. What this project is

A published method claims to forecast stock index prices with remarkable
accuracy. It works in three stages: take the price series, split it
mathematically into a set of simpler wiggles that add back up to the original
(this is called **decomposition**), then train a neural network on each wiggle
and add the forecasts back together.

Our study found that the accuracy depends on **when** the decomposition is done.

- **Protocol A** — decompose the whole ten-year series once, *then* set the last
  two years aside as a test. This is what the published method does and what most
  papers in this area do. The problem: when you decompose the whole series, the
  wiggle values on any given day are computed partly from **later** days. So the
  model's inputs for a test day already contain information from the future.
- **Protocol B** — decompose only the training years; then, for each test day,
  re-decompose the history up to the day before. Nothing from the forecast day
  or later ever reaches the inputs. This is honest, and it is slow, because it
  needs one decomposition per test day.

Under Protocol A the method looks superb. Under Protocol B its error is **4.9 to
10.4 times larger**, and it loses to the simplest possible benchmark — guessing
that tomorrow's price equals today's.

The paper reports this. It was submitted to a journal called IEEE Access, which
reviewed it and asked for changes before accepting. Two of those requests need
new computation, and that computation is what you are running.

## 2. Why each job exists

### Job 1 — the reviewer's best question

One reviewer wrote:

> *"The walk-forward protocol introduces a substantial boundary distribution
> shift: training windows are sampled from the interior of the decomposed series,
> whereas test windows terminate at the decomposition boundary. The authors
> should distinguish the effect of information leakage from the effect of this
> train–test mismatch."*

This is fair and it is the most important comment we received. Here is what it
means in plain terms.

Decomposition behaves badly at the **end** of a series. Think of fitting a smooth
curve through a set of points: in the middle you have neighbours on both sides,
but at the last point you have neighbours on one side only, so the fit there is
less reliable. This is a well-known effect and the end of the series is called the
**boundary**.

Under Protocol B, every *test* input sits right at a boundary, because the history
was decomposed up to the day before and then stopped. But the *training* inputs
came from one decomposition of the training years, so almost all of them sit
comfortably in the middle. Training inputs and test inputs are therefore
different in character.

So when Protocol B performs badly, there are two candidate explanations:

1. we removed the future information, and the method genuinely needed it
2. the model was trained on well-behaved inputs and tested on badly-behaved ones

We measured how big the boundary effect is, and it is not small: the fastest
wiggle is **2.48 to 3.30 times more variable** at the boundary than in the middle,
depending on the series. So explanation 2 cannot be waved away.

**Job 1 removes explanation 2.** It rebuilds the training inputs so that each one
is constructed exactly the way a test input is — decompose the history up to the
day before, take the last thirty days. Training and test inputs then match. Any
remaining gap must be the future information, and the two causes are separated.

This is a real experiment with an outcome nobody knows yet. It might show the gap
was mostly the boundary, mostly the missing future, or a mix. All three are
publishable; guessing is not.

### Job 2 — a setting that chooses nothing

Inside the decomposition there is a second step with two settings, **K** (how
many pieces to split the fastest wiggle into) and **alpha** (a smoothness
penalty). The published method picks them with an automatic search.

In every run so far that search returned **K = 10 and alpha = 100** — which are
exactly the two edges of the range it was allowed to search. A search that always
returns the edge of its own range has not chosen anything.

Both reviewers asked about this. One wrote:

> *"The PSO optimization repeatedly selects the parameter boundaries (K=10,
> α=100), suggesting that the optimization procedure is ineffective. Its
> necessity and impact on the proposed framework should be reconsidered."*

We suspect the quantity being minimised simply falls as K rises and alpha falls,
with no best value inside the range — in which case the search *must* return a
corner, and widening the range will only move the corner. Job 2 tests that: it
evaluates the quantity across a much wider grid and re-runs the search with wider
limits.

Either answer is useful. If there is no interior best value, we report that the
setting is fixed rather than learned. If there is one, the original range was too
narrow and we report the corrected values.

## 3. Setup

Python 3.10 or newer.

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy scipy
```

That is all. No graphics card, no PyTorch, no internet access during the runs.

Check it:

```bash
python -c "import numpy, scipy; print('numpy', numpy.__version__, '| scipy', scipy.__version__)"
python -c "import numpy as np; a=np.load('data/series_SPX_High.npy'); print('series loads:', a.shape, a[:3])"
```

The second command should print a shape of about `(2513,)` and three prices
around two thousand. If either command fails, stop and report it.

## 4. How long it takes

A single decomposition takes roughly **2.8 seconds**. Job 1 needs about **1,990
of them per series**, so one series is about **1.5 to 2 hours** on one core.

**The decomposition code is single-core on purpose** — a note in the source says
the multiprocessing it used to carry "was not worth its portability problems".
So run **one process per series**. Four processes on four cores do all four
series in the time one series would otherwise take.

| | One core at a time | Four in parallel |
|---|---|---|
| Job 1, four series | 6–8 h | **1.5–2 h** |
| Job 2, four series | 40 min | **10–15 min** |

If your machine has fewer than four usable cores, run them two at a time rather
than four. More processes than cores makes everything slower.

## 5. Job 1 — boundary-matched training features

### 5.1 Rehearse first

This truncates one series to 400 days, runs the whole path, saves nothing, and
takes a few minutes:

```bash
python run_boundary.py --series SPX_High --quick 400
```

You should see a line reporting `train_end`, a component count and the chosen
`K` and `alpha`, then progress lines counting decompositions, then
`rehearsal finished`. If it completes, the setup is correct.

**If it fails, stop here and report the error.** Do not start the real runs.

### 5.2 The real runs

Four processes, one per series. On Windows, in four separate terminals:

```bash
python run_boundary.py --series SPX_High
python run_boundary.py --series SPX_Low
python run_boundary.py --series SSEC_High
python run_boundary.py --series SSEC_Low
```

On Linux or macOS you can background all four from one terminal:

```bash
for s in SPX_High SPX_Low SSEC_High SSEC_Low; do
  python run_boundary.py --series "$s" > "out/stdout_$s.txt" 2>&1 &
done
wait
```

Each process prints progress with an estimate of its own remaining time, and
writes a transcript to `out/log_boundary_<series>.txt`.

Each produces:

- `out/boundary_<series>.npz` — the training windows and targets
- `out/boundary_<series>_meta.json` — the settings and timings

**If one series fails, run the other three and report which one failed.** Partial
results are usable; invented ones are not.

### 5.3 What a finished run looks like

The metadata file should contain something close to:

```json
{
  "tag": "SPX_High",
  "protocol": "boundary_matched_training",
  "K": 10,
  "alpha": 100.0,
  "n_components": 16,
  "train_end": 2016,
  "window": 30,
  "num_realizations": 20,
  "seed": 0,
  "n_decompositions": 1957,
  "n_train_dates": 1956,
  "n_skipped": 0
}
```

`n_components` is 16 or 17 depending on the series.

### 5.4 Expect a large number of skipped days — this is normal

`n_skipped` will **not** be zero. A rehearsal on a 400-day slice kept 145
training dates and dropped 110, so roughly four days in ten.

The reason is worth understanding, because it looks like a failure and is not.
The decomposition returns more components the longer the history it is given.
The component count for a series is fixed from the decomposition of the whole
training portion, which is the longest history available. The earliest training
days have only a few dozen days of history behind them, so their decompositions
come back with fewer components and cannot be stacked with the rest. Those days
are recorded and dropped rather than padded, because padding a short
decomposition out to the full component count is a defect this project found and
corrected in the original code.

On the full series most training days have long histories, so the drop rate will
be lower than in the rehearsal, but it will still be substantial — expect
several hundred dropped out of about two thousand.

Two things follow:

- **The kept dates are written to `train_index` inside the npz.** That is not
  bookkeeping, it is needed: at the other end the existing walk-forward training
  set is cut down to exactly these dates, so the two protocols are compared on
  identical days and differ only in how the inputs were built.
- **Please report the kept and dropped counts for each series in
  `out/notes.txt`.** The numbers are a result, not a diagnostic.

If a series drops more than about 60 per cent of its days, stop and report it
before running the rest — that would mean something else is wrong.

## 6. Job 2 — the wide hyperparameter grid

Four runs, about ten minutes each. These can go in parallel too.

```bash
python run_pso_wide.py --series SPX_High
python run_pso_wide.py --series SPX_Low
python run_pso_wide.py --series SSEC_High
python run_pso_wide.py --series SSEC_Low
```

Each prints a grid of values and then the result of re-running the search with
wider limits, and writes `out/pso_wide_<series>.json`.

**Read the last two lines of the output and put them in your notes.** They say
whether the chosen setting landed on a corner of the new range or inside it.
That single fact is what the reviewers asked for.

## 7. Two files to write by hand

### `out/environment.txt`

```bash
python -c "import sys, platform, numpy, scipy; print('python', sys.version); print(platform.platform()); print('cpu', platform.processor()); print('numpy', numpy.__version__); print('scipy', scipy.__version__)" > out/environment.txt
```

Then open it and add, in plain text: how many physical cores the machine has, how
much RAM, and how many processes you actually ran at once.

### `out/notes.txt`

Free text, as long as you like. Please cover:

- how long each job actually took
- how many processes you ran at the same time
- **for job 1, the kept and dropped day counts for each series** (the script
  prints them as `kept N training dates, dropped M`)
- anything that crashed, and what you did about it
- for job 2, whether the setting landed on a corner or inside, per series
- **anything you changed from this document, however small**
- anything you were unsure about

Five minutes here saves an afternoon of confusion at the other end.

## 8. Finish

```bash
python verify_outputs.py
```

This opens every file, checks the arrays are the right shape and contain no
missing values, writes `out/VERIFICATION.txt`, and produces
`veer_results_<date>.zip`.

It **refuses to make the zip** if a file is missing, corrupt or malformed. That is
deliberate — a broken result set is harder to deal with than a late one. Fix what
it reports and run it again.

Then send `veer_results_<date>.zip`. That one file is the whole deliverable.

## 9. Questions you might reasonably have

**Can I speed up the decomposition?** No. Leave `--realizations` at 20. It
controls how much random noise is averaged inside the decomposition, and 20 is
the value an existing run used. Changing it makes the comparison invalid.

**Can I use a different number of days or a different split?** No. `--train-frac`
must stay at 0.8.

**It says K=10, alpha=100 again — is that a bug?** No, that is the expected
result and it is exactly what job 2 investigates. Report it.

**One series is much slower than the others.** The two SSEC series are slightly
shorter and may finish first. A large difference beyond that is worth noting.

**Can I run more than four processes?** Only if you have more than four physical
cores. Oversubscribing makes the total slower.

**Do I need the forecasting or neural network code?** No. That runs on a graphics
card at the other end. You are producing its inputs.

**What if a run dies halfway through?** Nothing is saved until a series finishes,
so restart that series from the beginning. Note it in `out/notes.txt`.

## 10. Glossary

| Term | Meaning |
|---|---|
| **Decomposition** | Splitting a price series into several simpler wiggles that add back up to the original |
| **Component** | One of those wiggles. There are 16 or 17 here |
| **Boundary** | The newest end of a series. Decomposition is least reliable there, because there are no later points to lean on |
| **Boundary-matched** | Built so that training inputs end at a boundary in the same way test inputs do. This is what job 1 produces |
| **Window** | The 30 days of history the model sees before making one forecast |
| **Protocol A / one-time** | Decompose the whole series once, then split. Lets future information into the inputs |
| **Protocol B / walk-forward** | Re-decompose the history for every test day. Honest, and slow |
| **Realizations** | How many noisy copies the decomposition averages internally. Fixed at 20 |
| **K, alpha** | The two settings job 2 investigates: how many pieces to split the fastest wiggle into, and how smooth to force them |
| **Leakage** | Information from the future reaching the model's inputs. The subject of the whole paper |

## 11. One-paragraph summary

Install numpy and scipy. Run `python run_boundary.py --series SPX_High --quick 400`
to rehearse. Then run `run_boundary.py` once per series, four processes at a time,
about two hours total. Then run `run_pso_wide.py` once per series, about fifteen
minutes. Write `out/notes.txt` and `out/environment.txt`. Run
`python verify_outputs.py`, which checks everything and makes
`veer_results_<date>.zip`. Send that zip. Do not edit anything in `shared/`,
do not change the default settings, and never write down a number you did not
measure.
