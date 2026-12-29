<h1 align="center">Page Dedicated To:</h1>

<p align="center">
  <img src="./gr.png" alt="Dedication" width="400">
</p>

## Advanced Machine Learning

**Nathaniel Coulter** · Columbia University · Fall 2026  
Instructor · Dr. Gordon Ritter

[Final project](#final-project) · [Repository tree](#repository-tree)

## Final project

### [Forecasting Residual Returns in Daily Equity Portfolios](./Final%20Project)

**Does the model with the most accurate forecasts also make the most money after trading costs?**

I used nine signals to predict the part of each stock’s next-day return that 65 risk factors couldn’t explain. I compared four models using chronological cross-validation, then used their forecasts to build and rebalance portfolios each trading day.

In the 2006–2010 backtest with returns capped at ±25%, Elastic Net had lower prediction error than the cubic spline and earned &#36;3.13 million more before costs. But the spline portfolio traded &#36;11.10 billion less. At five basis points per dollar traded, that saved &#36;5.55 million in fees and put the spline **&#36;2.43 million ahead**.

**[Written report](./Final%20Project/Nathaniel%20Coulter%20Advanced%20Machine%20Learning%20%28Ritter%29%20Final%20Project.pdf)** · [Python scripts](./Final%20Project/src) · [Saved results](./Final%20Project/results) · [LaTeX source and figures](./Final%20Project/LaTeX.zip)

| Project component | Where to look |
| --- | --- |
| Forecasting | [Residual returns](./Final%20Project/src/prep.py) · [Model selection](./Final%20Project/src/models.py) · [Validation results](./Final%20Project/results/grid.csv) |
| Portfolio construction | [Woodbury solver](./Final%20Project/src/risk.py) · [Daily holdings](./Final%20Project/src/holdings.py) · [Trade accounting](./Final%20Project/src/trades.py) |
| Backtests | [2006](./Final%20Project/results/primary.csv) · [2006–2010](./Final%20Project/results/extended.csv) · [Trading cost comparison](./Final%20Project/results/fee_comparison.csv) |

**Data availability.** The original course data remain private. Appendices C and D of the report map the scripts to the results and show how to verify the reported profits using the two backtest CSVs.

## Repository tree

```text
ritter/
├── Final Project/
│   ├── src/                      Python scripts and configuration
│   │   ├── run_project.py        Analysis entry point
│   │   ├── requirements.txt      Python dependencies
│   │   └── tests/                34 automated tests
│   ├── results/                  Backtests and supporting calculations
│   ├── LaTeX.zip                 Report source and figures
│   └── *.pdf                     Final report
├── ritter2_complete.zip          Homework 2
├── gr.png                        Dedication
└── README.md
```
