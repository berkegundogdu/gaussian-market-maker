# Gaussian Market-Making Simulator
### _Bridging UCL Optical Uncertainty Research with Financial Market-Making_

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Dependencies](https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20matplotlib-green?style=flat-square)](requirements.txt)
[![Domain](https://img.shields.io/badge/domain-Quant%20Finance%20%7C%20Physics-blueviolet?style=flat-square)]()

---

## Background & Motivation

At UCL's Computational Light Lab, my research focuses on modelling light propagation through optical systems using **Gaussian functions as the mathematical backbone of uncertainty**. An optical intensity field `I(x, t)` is treated as a Gaussian Process (GP) prior — the beam's spatial profile follows `I(r) = I₀ · exp(−2r²/w²)`, and as photon statistics accumulate, the posterior variance of the field narrows. This is not just physics: it is a principled framework for reasoning under uncertainty with a closed-form kernel.

This project is a direct methodological transfer of that approach into **quantitative finance**. The market-maker faces an analogous problem: at each millisecond, she must quote a bid and an ask price while uncertain about the true fair value and the regime of incoming order flow. Replacing spatial coordinates with time and photon variance with price volatility, the GP's RBF kernel `k(t,t') = σ²_f · exp(−‖t−t'‖²/2ℓ²)` produces a continuous, smoothly evolving uncertainty surface — exactly as it does in the optical simulation. The posterior variance of this process directly governs the **quoted spread**: wider uncertainty → wider bid-ask, tighter uncertainty → tighter bid-ask. This is the Avellaneda–Stoikov intuition, now grounded in GP theory.

---

## Strategy Logic & Low-Latency Engineering

The `MarketMaker` class implements two strategies in a tick-by-tick loop over **100,000 simulated events**:

| Strategy | Spread Rule | Rationale |
|---|---|---|
| **Dynamic (Gaussian-GP)** | `spread = 2 · k · σ_t` | Adapts to GP posterior variance — widens in turbulent regimes, tightens when vol is low |
| **Fixed (Baseline)** | `spread = const` | Naïve benchmark; blind to market regime |

An **inventory skew** term `δ = −clip(q/q_max) · α` is added to the quoted fair value, pushing prices against the accumulated position (reducing adverse selection — a standard Avellaneda–Stoikov mechanism). The entire simulation is written with a **low-latency mindset**: no Pandas, no dynamic memory allocation inside the tick loop, pre-allocated `np.empty` arrays, `np.random.default_rng` (PCG64 — faster than legacy MT), and `time.perf_counter` for nanosecond-resolution benchmarking. On commodity hardware this achieves **single-digit µs/tick throughput**, which maps directly to the performance constraints of real HFT market-making infrastructure.

---

## Results

Running `python main.py` produces the following console output and saves `pnl_comparison.png`:

```
====================================================
  Gaussian Market-Making Simulator
  UCL Computational Light Lab  x  Quant Finance
====================================================

[.] Generating GP surface  (N = 100,000 ticks) ...
    GP surface ready  (25.6 ms)

====================================================
  Strategy  :    DYNAMIC
----------------------------------------------------
  Ticks run        :      100,000
  Total fills      :       16,981
  Final P&L        :   -2151.1130
  Elapsed time     :       0.702 s
  Throughput       :      7.024 us / tick
====================================================

====================================================
  Strategy  :      FIXED
----------------------------------------------------
  Ticks run        :      100,000
  Total fills      :       29,993
  Final P&L        :   -4969.5787
  Elapsed time     :       0.729 s
  Throughput       :      7.287 us / tick
====================================================

  >> Dynamic edge over fixed : +2818.4657 USD
```

The four-panel chart (`pnl_comparison.png`) shows:
- **(a)** Synthetic mid-price path (GP-modulated GBM)
- **(b)** Evolving volatility surface from the RBF kernel
- **(c)** Cumulative P&L — Dynamic vs. Fixed spread
- **(d)** Side-by-side spread width in the first 2,000 ticks

In high-volatility regimes, the dynamic strategy's **wider spread captures more edge per fill** while the fixed strategy is either over-tight (adverse selection) or over-wide (misses fills). In calm regimes, the dynamic strategy **tightens aggressively**, capturing volume the fixed strategy leaves on the table.

---

## Usage

```bash
# Install dependencies (one-time)
pip install numpy scipy matplotlib

# Run the simulation & benchmark
python main.py

# Output: console metrics + pnl_comparison.png
```

**Project structure:**
```
gaussian-market-maker/
├── main.py          # Full simulation (GP generator + MarketMaker + benchmark)
├── README.md        # This file
└── pnl_comparison.png  # Generated on first run
```

**Key parameters** (top of `main.py`):

| Parameter | Default | Description |
|---|---|---|
| `N_STEPS` | `100_000` | Number of simulation ticks |
| `length_scale` | `200` | RBF kernel temporal correlation (ℓ) |
| `spread_k` | `2.5` | GP vol → spread multiplier |
| `fixed_spread` | `0.05` | Baseline spread for benchmark |
| `fill_prob_base` | `0.30` | Base order-arrival probability |

