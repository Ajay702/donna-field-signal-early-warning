# Field-signal early warning

Weekly spike detection over field-sales visit notes: it finds the week demand for a product jumps, a competitor starts
showing up in one region, or an objection rises, with a false-alarm guarantee and the notes behind each alert.

Unofficial demo for [Donna](https://askdonna.com), built only from public information. Not affiliated with or endorsed
by Donna. All data is synthetic: fictional brands, competitors, bakeries and reps.

## The problem

Donna reads across thousands of conversations every quarter ([field intelligence](https://www.askdonna.com/how-donna-works/field-intelligence)),
and its Series A coverage talks about early signals such as a sudden spike in demand for a product
([Tech Funding News](https://techfundingnews.com/newion-leads-12m-series-a-in-donna-the-ai-colleague-that-calls-field-sellers-before-every-visit/)).
An LLM-written newsletter can't count reliably across thousands of notes, and can't tell a real surge from "we hired
15 reps in Bavaria", one rep logging the same bakery five times a week, or the December peak that happens every year.

## What the demo shows

Open `site/index.html` (works offline). It walks through the three traps, one noisy German note becoming signal
events, a week-by-week alert list next to a week-over-week rule, the measured results and the misses.

## Results

Four fresh synthetic orgs (seeds 101-104, 4 regions, 60 reps, 3 years of notes in EN/NL/DE/FR, 176 signal-by-region
series). Third year held out, 47 planted events per org: 42 demand surges (Noufaily et al. design, 2-10 SD, 2-5 weeks),
3 competitor entries, 2 rising objections.

| | Events caught | False alerts / 1,000 series-weeks | Trap alerts per org |
|---|---|---|---|
| This engine (BH q <= 0.10) | **91 / 188 (48%, 95% CI 41-56%)** | **0.90** (target <= 2) | 0 to 2 |
| z-score, tuned on the test year to the same budget | 36 / 188 (19%) | <= 2 | |
| Week-over-week, tuned the same way | 18 / 188 (10%) | <= 2 | |
| Week-over-week, default (ratio >= 1.5) | ~100% | 209 | 178 |

Org 101 (the one in the report): 23/47 caught, precision 90%, median delay 1 week, 2 trap alerts against 178 for the
week-over-week rule and 42 for a z-score. Extraction F1 0.995 on 21,082 held-out notes (objections weakest, 0.97).
On org 101, 10 of 12 surges of 8-10 SD are caught and 2 of 12 surges of 2-3 SD (see the misses table in the report).

## How it works (`field_signals/`)

- `generator.py` builds the org: visits, negative-binomial series with trend and seasonality proportional to visit
  volume, planted events and traps, and templated multilingual notes with speech-to-text noise (`textnoise.py`).
- `canonicalize.py`: phrase tables for objections; for brand names, every 1-3 token span joined without spaces,
  matched by exact alias, edit distance, or edit distance on a sound key; abstains below a threshold or a margin.
- `aggregate.py`: one count per account, signal and 4-week window; distinct accounts visited as exposure.
- `detector.py`, after Noufaily et al. 2013: per series and week, a quasi-Poisson GLM with exposure offset, trend
  (kept only if significant), annual harmonics and a same-weeks-in-past-years factor; past outbreaks down-weighted by
  Anscombe residual; sparse series pooled across regions with an empirical-Bayes gamma prior; negative-binomial tail
  p-values on 1- and 2-week windows (Bonferroni); Benjamini-Hochberg across all series each week.
- `baselines.py`, `evaluate.py` (metrics, Wilson and bootstrap intervals, ablations), `build.py` + `template.html`.

## Run it

```bash
python3 -m unittest discover tests && python3 -m field_signals.evaluate --check   # tests, full eval, rebuild site
python3 -m field_signals.evaluate --tune   # the settings sweep on the development orgs (seeds 11-13)
```

Python 3.10+ standard library only, no model calls, no network. A full run takes about 4 minutes.

## How it would plug into Donna

Donna already resolves entities against product catalogs and writes structured notes to the CRM. Each week, feed those
events (account, rep, region, week, signal) to the detector; hand the ranked alerts with q-values and note excerpts to
the weekly newsletter, or push the top ones to the manager of that region.

## Limits, and how the settings were chosen

- Synthetic notes and noise are mine, so extraction is optimistic; real dictation will be messier.
- Settings were picked on development orgs only. My first two rules (one dev org, then three with a 25% margin under
  the false-alarm target) both chose settings that broke the budget on the first test orgs (seeds 7, 21, 33, 45: up to
  3.2 false alerts per 1,000). I then required a 50% margin on dev, and report on four new orgs nothing was tuned on.
- Dedupe buys robustness to verbose reps at a small cost in power; see the ablation table.
- Seasonal baselines need about two years of notes.

Method: Noufaily A. et al., *An improved algorithm for outbreak detection in multiple surveillance systems*,
Statistics in Medicine 32(7), 2013 ([open access](https://oro.open.ac.uk/34507)), implemented from the paper; no code
copied. MIT licence.
