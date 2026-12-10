# DTU 02405 — Probability exercises

A personal workspace for reasoning through Jim Pitman’s *Probability* and checking calculations with Python. No exercise solutions are pre-filled.

## Adjustable calculators

Open `calculators.ipynb`, select the project `.venv` kernel, and run **Setup**.
Setup reloads `probability_calculators.py`, so updated helpers become available
without restarting the kernel. Each calculator has editable inputs and a short
explanation of its assumptions; the existing inputs are preserved.

Use the **Calculator overview** near the top to find a calculator by topic. The calculators cover the main topics in the weekly notes:

- Counting, binomial, hypergeometric, multinomial and Poisson probabilities.
- Geometric and negative binomial waits, with an explicit choice of failures or total trials.
- Finite probability tables, transformed distributions, moments, joint/conditional events and Bayes.
- Matching independent block counts, waiting-time payouts and indicator expectations.
- Independent linear combinations, normal sums/averages, finite population correction and probability bounds.
- Continuous-density normalization, interval probabilities and expectation integrals.
- Exact and continuity-corrected normal binomial sample-size searches with adjustable events and probability targets.
- Conditional success positions, grouped arrivals, paired-list expectations, max/min joint tables and mixed second moments.
- Continuous uniform, normal, exponential, gamma, beta and chi-square models; tails, quantiles and monotone transformed CDFs.
- Joint-density regions/moments, conditional densities, independent continuous sums and total-variance examples.
- Correlated normal linear combinations, conditional normal distributions and bivariate normal regions.
- Hazard-based survival and conditional survival; densities and interval probabilities for order statistics.
- Independent continuous product and ratio densities, with support-aware integration.
- Mixture and random-sum moments, occupancy counts, actual joint-PMF covariance/correlation and dependent linear-combination moments.
- Beta–binomial posterior updating and predictive count probabilities.
- Sampling across several categories, Poisson arrival times, conditional survival, Weibull lifetimes, transformed densities and normal quadrant probabilities.

Named discrete distributions use the same event names and inclusive interval
bounds. Normal inputs use **standard deviation**, not variance. Numerical
integration does not replace an analytic check that a moment exists. Demonstration
values are adjustable examples, not a record of completed exercise answers.

Calculator checks: `.venv/bin/python -m unittest discover -s tests -v`.

## Start in VS Code

1. Open this folder and install the recommended **Python** and **Jupyter** extensions if prompted.
2. Open `calculators.ipynb`.
3. Click **Select Kernel** at the top right → **Python Environments** → choose `.venv` (the project environment). If already selected, leave it as is.
4. Run **Setup** with its ▶ button or **Shift+Enter**.
5. Select the calculator matching your written model, adjust its inputs and run that cell. Use the course lookup or the submitted Week 3 exercise lookup to find the relevant sections.

Write mathematics using `$...$` inline or `$$...$$` for a displayed formula. You can work on paper first and record only the essential setup and conclusion.

## Exercise workflow

- Identify the requested probability and define events or variables.
- State the assumptions and cite the formula or textbook section.
- Write the mathematical expression before calculating.
- Use Python for arithmetic, distributions, plots or an independent check.
- Explain the result in words and record any correction.
- Change the exercise status to partial or completed only after your attempt. Tell the study assistant about progress so the Obsidian tracker can be updated.

## Files and schedule

- `calculators.ipynb`: adjustable calculators, a linked topic overview and a lookup for submitted Week 3 exercises.
- `probability_calculators.py`: shared calculation helpers.
- `exercise_photos/2026-10-05/`: eleven original submitted photos, numbered in submission order.
- Obsidian: separate reading and exercise notes for each week, with corrections beside your work.

Weeks refer to the reading: Week 1 is Chapter 1; Week 2 is §§2.1, 2.2, 2.5 and Appendix 1. Their official exercise sessions are 11 and 18 September respectively. R.1.1 means Chapter 1, Review Exercise 1. Exercise numbers count whole exercises, not their subparts.

Source: [official course plan](https://www2.imm.dtu.dk/courses/02405/), checked 9 September 2026. Material from 2 October onward remains provisional and must be checked live.

## Python environment

Dependencies: NumPy, SciPy, Matplotlib and IPython kernel support. With [uv](https://docs.astral.sh/uv/) installed, recreate the environment with:

```sh
uv sync
```

The lockfile records the selected package versions. The notebooks run in VS Code using this environment; no separate Jupyter server is needed. `nbformat` and `nbclient` support notebook validation.

SciPy's parameter names can differ from Pitman's. In particular, `hypergeom(M, n, N)` uses population size, number of successes in the population, then sample size. Translate your written parameters explicitly.

## Notes and progress

Study notes live in the Obsidian DTU vault, under `Probability Theory - 02405`, with **one note per week**. `Study progress.md` there is the authoritative tracker. The local `STUDY_PROGRESS.md` is the initial setup record, not a current completion checklist.

## Git

This repository is local; no remote or publication is configured. PDFs, the Python environment, scratch files and secrets are ignored. Your textbook stays in this folder but outside version control.

Use VS Code's Source Control view to inspect and commit your exercise work as you go.
