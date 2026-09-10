# DTU 02405 — Probability exercises

A personal workspace for reasoning through Jim Pitman’s *Probability* and checking calculations with Python. No exercise solutions are pre-filled.

## Start in VS Code

1. Open this folder and install the recommended **Python** and **Jupyter** extensions if prompted.
2. Open `exercises/week_01.ipynb`.
3. Click **Select Kernel** at the top right → **Python Environments** → choose `.venv` (the project environment). If already selected, leave it as is.
4. Run the imports cell with its ▶ button or **Shift+Enter**.
5. Find exercise 1.3.2 and read its exact wording in Pitman. Double-click the text cell to enter your reasoning; press **Shift+Enter** to display it. Code cells are for calculations when needed.

Write mathematics using `$...$` inline or `$$...$$` for a displayed formula. You can work on paper first and record only the essential setup and conclusion.

## Exercise workflow

- Identify the requested probability and define events or variables.
- State the assumptions and cite the formula or textbook section.
- Write the mathematical expression before calculating.
- Use Python for arithmetic, distributions, plots or an independent check.
- Explain the result in words and record any correction.
- Change the exercise status to partial or completed only after your attempt. Tell the study assistant about progress so the Obsidian tracker can be updated.

## Files and schedule

- `exercises/week_01.ipynb`: 7 class exercises, 6 self-study exercises and 5 exam questions.
- `exercises/week_02.ipynb`: 8 class exercises, 4 self-study exercises and 4 exam questions, plus supplementary 1.3.12*.
- `exercises/template.ipynb`: a blank template for later exercises.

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
