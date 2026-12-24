# Life-expectancy-prediction

Predicts a **country's average** life expectancy from the
[WHO dataset on Kaggle](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who)
(2938 rows, 193 countries, 2000-2015), with a dashboard: *Dr. Bones' Country Clinic*.

**[Try the live dashboard](https://pars4ghasemi.github.io/Life-expectancy-prediction/)**: invent a country
and see what the doctor says. It runs in your browser, with nothing to install.

## Run

```bash
uv sync
uv run python -m lifeexp.train          # about 2 minutes on a laptop CPU
uv run uvicorn app.main:app --port 8000 # http://127.0.0.1:8000
uv run pytest -q                        # JavaScript tests need node
```

The dataset is downloaded on first training run and is not stored in this repo.
`--resume` continues the final fit from `models/checkpoints/`; the hyperparameter search
before it is rerun each time. Logs go to `logs/`, one record per run to `runs/runs.jsonl`.
Model files are pickles: only load ones you trained.

## Results

146 countries for selection (5-fold `GroupKFold`), 37 countries held out.

| Model | Selection CV MAE | Holdout MAE | Holdout R2 |
|---|---|---|---|
| Predict the mean | 7.72 | 7.98 | -0.06 |
| Ridge | 3.22 | 3.15 | 0.81 |
| Gradient boosting, 18 features | 2.03 | **2.21** | **0.91** |

MAE is in years. Splitting is by country: a random row split leaks each country into both
sides and makes the error look much smaller.

## Read before trusting the numbers

- **Target proxies.** Life expectancy is derived from death rates. Without adult mortality,
  CV MAE rises from 2.09 to 2.96 (default hyperparameters).
- Selection CV is the best of many trials, so it is optimistic. Use the holdout figure.
- The holdout scores of an early, untuned run were seen during development.
  No model or feature choice used them.
- BMI, GDP, health expenditure, population and death counts contain implausible values.
  They are reported in the training log and left unchanged.
- "Income composition of resources" is excluded (related to HDI, which includes life
  expectancy).
- Correlation is not causation, and nothing here applies to an individual.

## Hosting

- **GitHub Pages** serves only static files: publish the `docs/` folder. The model then runs
  in the visitor's browser from `docs/model.json`.
- **FastAPI** needs a Python server: run it locally, in GitHub Codespaces, or on another host.
