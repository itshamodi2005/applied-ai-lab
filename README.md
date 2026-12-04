# Applied AI Lab

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mohamad-applied-ai-lab.streamlit.app/)
[![Tests](https://github.com/itshamodi2005/applied-ai-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/itshamodi2005/applied-ai-lab/actions/workflows/tests.yml)

**[Try the interactive application](https://mohamad-applied-ai-lab.streamlit.app/)**. The free host may take a moment to wake up.

Two educational business AI prototypes built with Python, scikit-learn and Streamlit. The portfolio explores two common business problems using fictional or synthetic data, not real customer records.

## Projects

| Prototype | Business problem | Approach |
| --- | --- | --- |
| [Support Ticket Routing](portfolio/tickets.py) | Route customer requests to the right team | TF-IDF, logistic regression, human-review threshold |
| [Retail Demand Forecasting](portfolio/forecast.py) | Estimate upcoming product demand | Ridge regression with lag and seasonal features; seasonal-naive baseline |

Both prototypes are available in a single interactive Streamlit application.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/itshamodi2005/applied-ai-lab.git
cd applied-ai-lab
python -m venv .venv
```

Activate the environment: Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Evaluation and design

### Support ticket routing

- 56 fictional English training messages across four queues: Technical, Billing, Account and General.
- 12 separate fictional evaluation messages; the app displays macro F1 and a confusion matrix.
- Low model scores trigger a human-review recommendation. Scores are not calibrated probabilities of correctness.
- The small hand-written dataset is a demonstration, not evidence of production-level accuracy.

### Retail demand forecasting

- 180 days of synthetic demand, with a linear trend, weekly seasonality and noise.
- Four rolling-origin forecasts over the last 28 days, each with a seven-day horizon.
- Ridge model uses only past observations and recursive predictions, with a seasonal-naive baseline.
- MAE reports the average absolute forecast error in units. A lower value is better.
- No real inventory conclusions should be drawn from synthetic data.

## Example results

On the fictional held-out ticket set, macro F1 was 0.91 (11 of 12 correct). On the synthetic demand series with seed 42, Ridge MAE was 3.87 units versus 4.54 for the seasonal-naive baseline (about 14.8% lower error). These are illustrative demo results, not production benchmarks.

## Separate observed-demand benchmark

The additional experiment tests the forecasting method on observed daily bicycle rentals from Capital Bikeshare in 2011–2012 (731 days). This is mobility demand, not retail product sales. The public demo still uses synthetic retail data.

A fixed final 84-day test window with 12 weekly forecast origins compares Ridge regression, a weekly seasonal-naive forecast and a last-observation baseline. Models are refitted using only past daily total counts, with recursive predictions within each seven-day horizon. Component counts (casual and registered) and future weather are excluded. Reported MAE is in rentals per day. The method is not guaranteed to beat baselines.

```bash
python bike_benchmark.py --download
```

[Benchmark workflow](https://github.com/itshamodi2005/applied-ai-lab/actions/workflows/bike-benchmark.yml). Results will be reported only after successful execution.

**Attribution:** Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5W894](https://doi.org/10.24432/C5W894), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archive is downloaded on demand; metrics are derived from it.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover ticket routing, score normalization, review thresholds, evaluation shape, forecast validity and temporal leakage.

## Layout

```text
app.py                 Streamlit interface
portfolio/tickets.py   NLP classifier and evaluation
portfolio/forecast.py  Demand generation, forecasting and backtesting
tests/                 Automated checks
requirements.txt       Runtime dependencies
```

## Learning notes

These are AI-assisted learning prototypes for an Applied AI student portfolio. Next steps: further independent validation of ticket routing, seasonal robustness and deployment documentation. Existing introductory Python exercises are retained separately in the repository root.
