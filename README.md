# Empirical Asset Pricing via Machine Learning: A Partial Replication

Write-up of findings is avaliable at [quarto-pub](https://debrabeat.quarto.pub/empirical-asset-pricing-via-machine-learning-a-partial-replication/) or view `writeup.pdf`

A partial replication of [Gu, Kelly & Xiu (2020)](https://academic.oup.com/rfs/article/33/5/2223/5758276), *"Empirical Asset Pricing via Machine Learning"*, evaluating whether machine learning models outperform linear benchmarks in predicting the cross-section of US stock returns.

Built with price-based characteristics engineered from daily OHLCV data for NYSE, AMEX, and NASDAQ stocks (2000–2021).

## Key Findings

![Long-Short Portfolio](results/long_short_portfolio.png)

- **OLS outperforms neural networks** (depth 2–4) out-of-sample — the opposite of the original paper's central finding.
- **Long-short portfolio** built on OLS predictions generated a **gross annualized Sharpe of 0.916**, declining to **0.493 net** of transaction costs — with ~46% of gross alpha consumed by a conservative 40bps round-trip cost.
- **Model failures cluster in macro-driven years** (2011, 2014, 2015, 2018) across all models, suggesting cross-sectional predictability breaks down systematically during macro regime shifts regardless of model complexity.

### Out-of-Sample R² by Model

| Model | Weighted R²_oos | Positive Folds |
|-------|-----------------|----------------|
| OLS   | 0.864%          | 9 / 13         |
| Ridge | 0.864%          | 9 / 13         |
| NN2   | −0.748%         | 5 / 13         |
| NN3   | 0.052%          | 7 / 13         |
| NN4   | −1.839%         | 4 / 13         |

*(R²_oos uses the zero-benchmark definition from Gu et al., not the conventional mean-benchmark.)*

## Why the Results Differ from the Paper

Four factors explain the divergence from Gu et al.'s finding that neural networks dominate, in order of importance:

1. **No macroeconomic predictors** — variables such as the Treasury bill rate, identified by Gu et al. as highly important for neural network performance, are absent from this replication.
2. **Shorter training sample** — Gu et al. begin in 1957; this replication begins in 1998, giving each walk-forward fold far less historical data spanning fewer market regimes.
3. **No ensemble averaging** — the paper averages 10 independently initialized models per fold; this replication uses a single model, increasing fold-level variance.
4. **Rank normalization** compresses the nonlinear signal that deeper architectures exploit.

## Repository Structure

```
├── preprocessing.ipynb    # Data cleaning + feature engineering pipeline
├── esa_ml.ipynb           # Walk-forward validation, model training, portfolio
├── writeup.qmd            # Full paper source (Quarto)
├── writeup.pdf            # Rendered paper
├── references.bib         # Bibliography
└── results/               # Saved model outputs and figures
```

## Methodology Highlights

- **13 characteristics** across three families: momentum (`mom1m`, `mom6m`, `mom12m`, `mom36m`, `chmom`), liquidity (`dolvol`, `ill`, `zerotrade`), and market risk (`beta`, `betasq`, `idiovol`, `retvol`, `maxret`).
- **Walk-forward validation** with an expanding training window and fixed-size validation set, following the paper's recursive scheme — 13 out-of-sample test years (2009–2021).
- **Models:** OLS, Ridge, and feedforward neural networks (NN2/NN3/NN4) with batch normalization, ReLU activations, MSE loss, and L1 weight penalty, following the geometric pyramid architecture rule.
- **Rigorous data cleaning:** systematic detection and removal of corrupted tickers, zero-volume handling that preserves the \`zerotrade\` signal, a \$5 price floor, and daily-return winsorization to prevent compounding of data errors.

## Data

Daily OHLCV data was sourced from a public Kaggle dataset covering 1998–2021. This is a departure from the CRSP/Compustat data used in the original paper, and carries several limitations documented fully in the writeup:

- Split-adjusted (not dividend-adjusted) prices — understates total returns
- No fundamental accounting characteristics
- No shares outstanding — precludes true market cap and turnover measures
- Test period (2009–2021) coincides with a historically strong bull market

## Reproducing

\`\`\`bash
# Install dependencies (uv)
uv sync

# Run the pipeline
# 1. preprocessing.ipynb  → produces monthly feature panel
# 2. esa_ml.ipynb         → trains models, produces results/

# Render the paper
quarto render writeup.qmd --to pdf
\`\`\`

Neural network training was performed on a Google Colab T4 GPU. The preprocessing and linear models run comfortably on a laptop.

## Reference

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*, 33(5), 2223–2273.

---

*This is an independent educational replication and is not affiliated with the original authors.*
