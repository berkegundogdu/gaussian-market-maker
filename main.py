
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Tuple

import matplotlib
matplotlib.use("Agg")          # headless backend – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.spatial.distance import cdist


class GaussianSurfaceGenerator:
    """
    Produces a synthetic mid-price series and a co-evolving volatility surface
    by sampling from a Gaussian Process with an RBF (squared-exponential) kernel.

    This mirrors the approach used in UCL's Computational Light Lab where an
    optical intensity field  I(x, t)  is modelled as a GP prior whose posterior
    mean and variance evolve as photon statistics accumulate.  Here the role of
    spatial coordinates is played by time, and the posterior variance drives the
    market-maker's spread.

    Parameters
    ----------
    n_steps       : total number of simulation ticks
    length_scale  : RBF length-scale (tau); controls temporal correlation width
    signal_var    : GP signal variance  sigma_f^2
    noise_var     : observation noise   sigma_n^2  (Gaussian nugget)
    mid_start     : initial asset mid-price
    vol_base      : baseline volatility level
    seed          : RNG seed for reproducibility
    """

    def __init__(
        self,
        n_steps: int        = 100_000,
        length_scale: float = 200.0,
        signal_var: float   = 1.0,
        noise_var: float    = 0.05,
        mid_start: float    = 100.0,
        vol_base: float     = 0.02,
        seed: int           = 42,
    ) -> None:
        self.n_steps      = n_steps
        self.length_scale = length_scale
        self.signal_var   = signal_var
        self.noise_var    = noise_var
        self.mid_start    = mid_start
        self.vol_base     = vol_base
        self.rng          = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def _rbf_kernel(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """
        Squared-exponential (RBF) kernel:
            k(t, t') = sigma_f^2 * exp( -||t - t'||^2 / (2 * l^2) )

        Identical in form to the Gaussian beam profile used in the optical
        simulator:  I(r) = I0 * exp( -2r^2 / w^2 ).
        """
        sq_dist = cdist(t1, t2, metric="sqeuclidean")
        return self.signal_var * np.exp(-sq_dist / (2.0 * self.length_scale ** 2))

    # ------------------------------------------------------------------
    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Draw a GP sample on a coarse grid then interpolate to `n_steps` ticks.

        Returns
        -------
        mid_prices  : shape (n_steps,)  -- synthetic asset mid-price path
        vol_surface : shape (n_steps,)  -- instantaneous volatility / uncertainty
        """
        # --- GP on coarse grid (cheap) -----------------------------------
        n_gp   = min(500, self.n_steps)          # 500 inducing points
        t_gp   = np.linspace(0, self.n_steps, n_gp).reshape(-1, 1)

        K      = self._rbf_kernel(t_gp, t_gp)
        K     += (self.noise_var + 1e-8) * np.eye(n_gp)   # jitter for stability

        # Cholesky sample  ->  f ~ GP(0, K)
        L      = np.linalg.cholesky(K)
        z      = self.rng.standard_normal(n_gp)
        f_gp   = L @ z                                     # latent GP draw

        # --- Interpolate to full tick resolution -------------------------
        t_full     = np.arange(self.n_steps)
        t_gp_flat  = t_gp.ravel()
        f_full     = np.interp(t_full, t_gp_flat, f_gp)

        # --- Mid-price: Brownian motion modulated by GP drift ------------
        raw_returns = self.rng.normal(0.0, self.vol_base, self.n_steps)
        gp_drift    = f_full * (self.vol_base * 0.1)      # GP shapes drift
        log_returns = raw_returns + gp_drift
        mid_prices  = self.mid_start * np.exp(np.cumsum(log_returns))

        # --- Volatility surface: |GP| lifted to (vol_base/2, 3*vol_base) -
        vol_raw     = np.abs(f_full)
        vol_min, vol_max = self.vol_base / 2.0, 3.0 * self.vol_base
        vol_surface = np.interp(
            vol_raw,
            [vol_raw.min(), vol_raw.max()],
            [vol_min, vol_max],
        )

        return mid_prices.astype(np.float64), vol_surface.astype(np.float64)



@dataclass
class SimResult:
    """Aggregated simulation results for one strategy."""
    strategy_name : str
    pnl_series    : np.ndarray = field(default_factory=lambda: np.array([]))
    fills         : int        = 0
    final_pnl     : float      = 0.0
    elapsed_s     : float      = 0.0
    throughput_us : float      = 0.0   # microseconds per tick


class MarketMaker:
    """
    Stateful market-maker that quotes a two-sided market at each tick.

    Spread Strategies
    -----------------
    dynamic : spread = k * sigma_t  (Gaussian-uncertainty-proportional)
              sigma_t is the instantaneous GP posterior variance at tick t.
              Conceptually identical to adapting beam waist  w(z)  as the
              photon field evolves -- wider beam <-> wider uncertainty <-> wider
              spread.

    fixed   : spread = constant baseline (control benchmark)

    Inventory penalty: a soft skew is applied to the fair-value so that the
    quoted prices lean against the accumulated inventory, reducing adverse
    selection risk (cf. Avellaneda-Stoikov, 2008).

    Parameters
    ----------
    spread_strategy : "dynamic" | "fixed"
    spread_k        : multiplier on sigma_t for dynamic strategy
    fixed_spread    : spread used when strategy == "fixed"
    inventory_limit : maximum absolute position before skew fully kicks in
    lot_size        : notional per fill
    fill_prob_base  : unconditional probability that an arriving order fills
    seed            : RNG seed
    """

    def __init__(
        self,
        spread_strategy : str   = "dynamic",
        spread_k        : float = 2.5,
        fixed_spread    : float = 0.05,
        inventory_limit : int   = 50,
        lot_size        : float = 1.0,
        fill_prob_base  : float = 0.30,
        seed            : int   = 0,
    ) -> None:
        self.strategy        = spread_strategy
        self.spread_k        = spread_k
        self.fixed_spread    = fixed_spread
        self.inventory_limit = inventory_limit
        self.lot_size        = lot_size
        self.fill_prob_base  = fill_prob_base
        self.rng             = np.random.default_rng(seed)

        # --- mutable state -----------------------------------------------
        self.inventory : float = 0.0
        self.cash      : float = 0.0
        self.fills     : int   = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset trader state (position, cash, fill count)."""
        self.inventory = 0.0
        self.cash      = 0.0
        self.fills     = 0

    # ------------------------------------------------------------------
    def _compute_spread(self, vol: float) -> float:
        """Return half-spread based on current strategy."""
        if self.strategy == "dynamic":
            return max(self.spread_k * vol, 1e-4)
        return self.fixed_spread / 2.0

    # ------------------------------------------------------------------
    def _inventory_skew(self) -> float:
        """
        Inventory penalty: shift fair value toward reducing position.
        Bounded to +/-half_spread so the market remains two-sided.
        """
        ratio = self.inventory / self.inventory_limit
        return -np.clip(ratio, -1.0, 1.0) * 0.002   # 0.2 bp skew per unit

    # ------------------------------------------------------------------
    def step(self, mid: float, vol: float) -> float:
        """
        Process one tick.

        Parameters
        ----------
        mid : current mid-price
        vol : current GP-derived volatility estimate

        Returns
        -------
        realised_pnl : mark-to-market PnL after this tick
        """
        half_spread = self._compute_spread(vol)
        skew        = self._inventory_skew()
        fair        = mid + skew

        bid_px = fair - half_spread
        ask_px = fair + half_spread

        # ---- Simulate order arrival & fill ------------------------------
        # Fill probability scales inversely with spread width
        fill_prob = self.fill_prob_base * (self.fixed_spread / (2.0 * half_spread + 1e-8))
        fill_prob = np.clip(fill_prob, 0.05, 0.60)

        u = self.rng.random()
        if u < fill_prob:
            # 50/50 buy vs. sell order arrives and fills
            if self.rng.random() < 0.5:
                # Buyer hits our ask  -> we sell (short)
                self.cash      += ask_px * self.lot_size
                self.inventory -= self.lot_size
                self.fills     += 1
            else:
                # Seller hits our bid  -> we buy (long)
                self.cash      -= bid_px * self.lot_size
                self.inventory += self.lot_size
                self.fills     += 1

        # ---- Mark-to-market PnL ----------------------------------------
        mtm_pnl = self.cash + self.inventory * mid
        return mtm_pnl

    # ------------------------------------------------------------------
    def run(
        self,
        mid_prices  : np.ndarray,
        vol_surface : np.ndarray,
    ) -> SimResult:
        """
        Execute full simulation over pre-generated price/vol series.

        Returns a populated SimResult.
        """
        self.reset()
        n          = len(mid_prices)
        pnl_series = np.empty(n, dtype=np.float64)

        t0 = time.perf_counter()
        for i in range(n):
            pnl_series[i] = self.step(mid_prices[i], vol_surface[i])
        elapsed = time.perf_counter() - t0

        result = SimResult(
            strategy_name = self.strategy,
            pnl_series    = pnl_series,
            fills         = self.fills,
            final_pnl     = pnl_series[-1],
            elapsed_s     = elapsed,
            throughput_us = (elapsed / n) * 1e6,
        )
        return result


def print_metrics(result: SimResult) -> None:
    """Pretty-print simulation performance metrics to stdout."""
    bar = "-" * 52
    print(f"\n{'=' * 52}")
    print(f"  Strategy  : {result.strategy_name.upper():>10}")
    print(bar)
    print(f"  Ticks run        : {len(result.pnl_series):>12,}")
    print(f"  Total fills      : {result.fills:>12,}")
    print(f"  Final P&L        : {result.final_pnl:>+12.4f}")
    print(f"  Elapsed time     : {result.elapsed_s:>11.3f} s")
    print(f"  Throughput       : {result.throughput_us:>10.3f} us / tick")
    print(f"{'=' * 52}")


def plot_comparison(
    mid_prices   : np.ndarray,
    vol_surface  : np.ndarray,
    res_dynamic  : SimResult,
    res_fixed    : SimResult,
    output_path  : str = "pnl_comparison.png",
) -> None:
    """
    Four-panel figure:
      (a) Synthetic mid-price path
      (b) GP-derived volatility surface
      (c) Cumulative P&L -- dynamic vs. fixed spread
      (d) Tick-level spread comparison (sample window)
    """
    # ---- Style ----------------------------------------------------------
    plt.rcParams.update({
        "figure.facecolor"  : "#0D1117",
        "axes.facecolor"    : "#161B22",
        "axes.edgecolor"    : "#30363D",
        "axes.labelcolor"   : "#C9D1D9",
        "xtick.color"       : "#8B949E",
        "ytick.color"       : "#8B949E",
        "text.color"        : "#C9D1D9",
        "grid.color"        : "#21262D",
        "grid.linestyle"    : "--",
        "grid.alpha"        : 0.6,
        "font.family"       : "monospace",
    })

    N      = len(mid_prices)
    ticks  = np.arange(N)
    sample = slice(0, min(2000, N))

    fig = plt.figure(figsize=(16, 10), dpi=150)
    fig.suptitle(
        "Gaussian Market-Making Simulator",
        fontsize=14, fontweight="bold", color="#E6EDF3", y=0.98,
    )

    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # -- (a) Mid-price ---------------------------------------------------
    ax1.plot(ticks, mid_prices, color="#58A6FF", linewidth=0.6, alpha=0.9)
    ax1.set_title("(a) Synthetic Mid-Price Path", fontsize=10, color="#79C0FF")
    ax1.set_xlabel("Tick"); ax1.set_ylabel("Price (USD)")
    ax1.grid(True)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.1f}"))

    # -- (b) GP Volatility Surface ---------------------------------------
    ax2.fill_between(ticks, vol_surface, color="#3FB950", alpha=0.25)
    ax2.plot(ticks, vol_surface, color="#3FB950", linewidth=0.5)
    ax2.axhline(
        vol_surface.mean(), color="#F0883E", linestyle="--",
        linewidth=1.2, label=f"Mean sigma = {vol_surface.mean():.4f}",
    )
    ax2.set_title("(b) GP-Derived Volatility Surface", fontsize=10, color="#79C0FF")
    ax2.set_xlabel("Tick"); ax2.set_ylabel("sigma  (volatility)")
    ax2.legend(fontsize=8, framealpha=0.3)
    ax2.grid(True)

    # -- (c) Cumulative P&L ---------------------------------------------
    ax3.plot(
        ticks, res_dynamic.pnl_series, color="#58A6FF", linewidth=0.7,
        label=f"Dynamic (Gaussian)  P&L={res_dynamic.final_pnl:+.3f}",
    )
    ax3.plot(
        ticks, res_fixed.pnl_series, color="#FF7B72", linewidth=0.7,
        label=f"Fixed spread        P&L={res_fixed.final_pnl:+.3f}",
    )
    ax3.axhline(0, color="#8B949E", linewidth=0.8, linestyle=":")
    ax3.set_title("(c) Cumulative P&L Comparison", fontsize=10, color="#79C0FF")
    ax3.set_xlabel("Tick"); ax3.set_ylabel("P&L (USD)")
    ax3.legend(fontsize=8, framealpha=0.3)
    ax3.grid(True)

    # -- (d) Spread comparison (sample window) ---------------------------
    spread_k     = 2.5
    spread_dyn   = 2.0 * np.maximum(spread_k * vol_surface[sample], 1e-4)
    spread_fixed = np.full(len(vol_surface[sample]), 0.05)

    tick_s = ticks[sample]
    ax4.plot(
        tick_s, spread_dyn, color="#58A6FF", linewidth=0.8,
        label="Dynamic spread  (2 * k * sigma_t)",
    )
    ax4.plot(
        tick_s, spread_fixed, color="#FF7B72", linewidth=0.8,
        linestyle="--", label="Fixed spread  (0.05)",
    )
    ax4.set_title("(d) Quoted Spread -- First 2 000 Ticks", fontsize=10, color="#79C0FF")
    ax4.set_xlabel("Tick"); ax4.set_ylabel("Spread (USD)")
    ax4.legend(fontsize=8, framealpha=0.3)
    ax4.grid(True)

    # -- Annotation box --------------------------------------------------
    metrics_text = (
        f"N = {N:,} ticks  |  "
        f"Dynamic  {res_dynamic.throughput_us:.2f} us/tick  fills={res_dynamic.fills:,}  |  "
        f"Fixed  {res_fixed.throughput_us:.2f} us/tick  fills={res_fixed.fills:,}"
    )
    fig.text(
        0.5, 0.01, metrics_text,
        ha="center", fontsize=8.5, color="#8B949E",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#161B22", edgecolor="#30363D"),
    )

    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n[OK] Plot saved -> {output_path}")


def main() -> None:
    """
    Orchestrate the full pipeline:
        1. Generate synthetic GP surface
        2. Run dynamic-spread market-maker
        3. Run fixed-spread market-maker (benchmark)
        4. Print performance metrics
        5. Save comparison plot
    """
    N_STEPS = 100_000

    print("=" * 52)
    print("  Gaussian Market-Making Simulator")
    print("  UCL Computational Light Lab  x  Quant Finance")
    print("=" * 52)
    print(f"\n[.] Generating GP surface  (N = {N_STEPS:,} ticks) ...")

    t0  = time.perf_counter()
    gen = GaussianSurfaceGenerator(n_steps=N_STEPS, seed=42)
    mid_prices, vol_surface = gen.generate()
    gen_time = time.perf_counter() - t0
    print(f"    GP surface ready  ({gen_time*1e3:.1f} ms)")

    # -- Dynamic (Gaussian uncertainty-proportional) strategy ---------------
    print("\n[.] Running DYNAMIC spread strategy ...")
    mm_dynamic  = MarketMaker(spread_strategy="dynamic", spread_k=2.5, seed=1)
    res_dynamic = mm_dynamic.run(mid_prices, vol_surface)

    # -- Fixed spread strategy (control) ------------------------------------
    print("[.] Running FIXED spread strategy ...")
    mm_fixed  = MarketMaker(spread_strategy="fixed", fixed_spread=0.05, seed=1)
    res_fixed = mm_fixed.run(mid_prices, vol_surface)

    # -- Metrics ------------------------------------------------------------
    print_metrics(res_dynamic)
    print_metrics(res_fixed)

    edge = res_dynamic.final_pnl - res_fixed.final_pnl
    print(f"\n  >> Dynamic edge over fixed : {edge:+.4f} USD")

    # -- Plot ---------------------------------------------------------------
    print("\n[.] Rendering comparison plot ...")
    plot_comparison(mid_prices, vol_surface, res_dynamic, res_fixed)


if __name__ == "__main__":
    main()
