"""Builds notebook.ipynb from the cell sources below.

Run:  .venv/bin/python _build/build_notebook.py
Then: .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# =====================================================================
# 0. Setup
# =====================================================================
md(r"""
# UAS Take-Home: Estimation, Uncertainty, and Conclusions from Random Measurements

**Course:** Mathematics for AI & Machine Learning (W9 to W14)

This notebook checks the derivations in the report by simulation. Data are synthetic, so every
true parameter is known and every simulated quantity has a theoretical target. Each problem follows the
same order:

1. derivation (closed form),
2. prediction written **before** the simulation runs (direction and rough size),
3. vectorised simulation on an `(R, n)` matrix,
4. comparison of simulation against theory, with Monte Carlo error stated.

**Libraries.** NumPy, Matplotlib, `math` (for $\Phi$ through `math.erf`), and pandas for table display only.
No `scipy`, `statsmodels`, `scikit-learn`, or other statistics/ML libraries. Cell 0.1 asserts this at runtime.

**Contents.** 0 Setup and conventions · A Bayes' theorem (A1-A4) · B Sampling distribution and CLT (B1-B4) ·
C MLE and MAP (C1-C4) · D $Z$-test (D1-D4) · E Entropy, cross-entropy, KL (E1-E3) · Summary.

**Running.** Run all cells from top to bottom (Kernel → Restart & Run All). Total runtime is a few seconds.
Figures are written to `figures/` at 300 DPI (the folder is created if missing). Tested with Python 3.12,
NumPy 2.5.5, Matplotlib 3.11.2, pandas 3.1.2; the last cell prints the versions used.
""")

code(r"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

SEED = 2026
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# Figure style sized for an IEEE column (3.5 in) or a two-column span (7.16 in).
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 110,
})
COL_W, SPAN_W = 3.5, 7.16
pd.set_option("display.float_format", lambda v: f"{v:.6g}")


def make_rng():
    # One fresh generator per sub-part: every sub-part reproduces on its own,
    # whatever order the cells run in.
    return np.random.default_rng(SEED)


def save_fig(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"saved {path}")


print("numpy", np.__version__, "| matplotlib", matplotlib.__version__, "| pandas", pd.__version__)
""")

code(r"""
# 0.1 Banned-library check: none of these may be loaded at any point in the notebook.
BANNED = ("scipy", "sklearn", "statsmodels", "torch", "tensorflow", "keras", "xgboost")


def assert_no_banned_libraries():
    loaded = sorted({m.split(".")[0] for m in sys.modules} & set(BANNED))
    assert not loaded, f"banned libraries loaded: {loaded}"
    print("banned-library check passed: none of", BANNED, "is loaded")


assert_no_banned_libraries()
""")

md(r"""
## 0.2 Reproducibility and estimator conventions

**RNG policy.** Each simulation sub-part (B2, B3, and later C3, D1, D2, D3, E2) starts with
`rng = make_rng()`, which is `np.random.default_rng(2026)`. Re-running any single cell reproduces its numbers
exactly, independent of which cells ran before. Within a sub-part, scenarios (values of $n$) draw from that one
generator in a fixed order. Side effect: sub-parts reuse the same underlying uniform stream, so their Monte Carlo
errors are correlated across sub-parts. No conclusion in this notebook compares two different sub-parts at the
level of Monte Carlo noise, so this correlation does not affect any claim.

**D1 seed.** D1 asks for *one* sample with seed 2026. It therefore takes the first $n=25$ draws of a fresh
`default_rng(2026)`, not draws taken after other simulations have consumed the stream.

**Vectorisation.** Every experiment draws all samples at once as an `(R, n)` matrix and reduces along
`axis=1` (one statistic per replication). The only Python loops run over a handful of scenarios
(values of $n$, prior settings), never over replications or matrix entries.

**`ddof` policy.** Every `np.var` / `np.std` call states `ddof` explicitly.

| Quantity | `ddof` | Reason |
|---|---|---|
| Variance of $\bar X$ across $R$ replications (B2, B3) | 1 | Target is the population variance $\operatorname{Var}(\bar X)$. With an unknown mean estimated by $m$, $\frac{1}{R-1}\sum_r(\bar x_r-m)^2$ is unbiased. |
| $s$ inside the skewness statistic $g$ (B3) | 0 | $g$ is defined with the $\frac1R$ moment, so $s$ must be the matching $\frac1R$ moment for $g$ to be scale-free and equal to the assignment's formula. |
| Variance of an estimator across replications in the MSE decomposition (C3) | 0 | Empirical MSE is $\frac1R\sum_r(\hat\mu_r-\mu)^2$. With the $\frac1R$ variance, $\widehat{\text{MSE}} = \widehat{\operatorname{Var}}_0 + \widehat{\text{Bias}}^2$ holds as an exact algebraic identity, so the table checks the decomposition without a $\frac{R}{R-1}$ residue. |
| Problem D | none | $\sigma = 4$ is known; the $Z$ statistic uses $\sigma$, not a sample SD. |

At $R = 2000$ the two choices differ by a factor $R/(R-1) = 1.0005$ in variance, far below the Monte Carlo
error, so the choice is about matching the definition, not about the result.
""")

# =====================================================================
# Part A
# =====================================================================
md(r"""
---
# Problem A. Bayes' theorem for a sensor alarm

Events: $D$ = a fault is present, $D^c$ = no fault, $A$ = the sensor raises an alarm.

| Symbol | Meaning | Value |
|---|---|---|
| $\pi = P(D)$ | prior probability (prevalence) of a fault | 0.02 |
| $P(A\mid D)$ | sensitivity, true-positive rate | 0.95 |
| $P(A\mid D^c)$ | false-alarm rate, $1-$ specificity | 0.08 |
| $P(A^c\mid D^c)$ | specificity | 0.92 |
| $P(A)$ | marginal probability of an alarm | derived |
| $P(D\mid A)$ | posterior probability of a fault given an alarm (positive predictive value) | derived |
""")

md(r"""
## A1. Total probability and Bayes' theorem

$\{D, D^c\}$ partitions the sample space, so the **law of total probability** gives

$$
P(A) = P(A\mid D)\,P(D) + P(A\mid D^c)\,P(D^c).
$$

**Bayes' theorem** follows from writing $P(A\cap D)$ two ways, $P(D\mid A)P(A) = P(A\mid D)P(D)$:

$$
P(D\mid A) = \frac{P(A\mid D)\,P(D)}{P(A)}
           = \frac{P(A\mid D)\,P(D)}{P(A\mid D)\,P(D) + P(A\mid D^c)\,P(D^c)} .
$$

**Numbers.**

$$
P(A) = 0.95(0.02) + 0.08(0.98) = 0.019 + 0.0784 = 0.0974,
$$

$$
P(D\mid A) = \frac{0.019}{0.0974} = 0.19507 \approx 19.5\%.
$$

**Odds form** (used in A3 and A4). With likelihood ratio
$\Lambda = P(A\mid D)/P(A\mid D^c) = 0.95/0.08 = 11.875$,

$$
\underbrace{\frac{P(D\mid A)}{P(D^c\mid A)}}_{\text{posterior odds}}
= \Lambda \cdot \underbrace{\frac{P(D)}{P(D^c)}}_{\text{prior odds}}
= 11.875 \times \frac{0.02}{0.98} = 0.24235,
\qquad P(D\mid A) = \frac{0.24235}{1.24235} = 0.19507 .
$$
""")

code(r"""
# A1. Bayes' theorem, vectorised over the prior so A3 can reuse it.
SENS, FPR, PRIOR = 0.95, 0.08, 0.02


def prob_alarm(prior, sens=SENS, fpr=FPR):
    # Law of total probability: P(A) = P(A|D) P(D) + P(A|D^c) P(D^c)
    prior = np.asarray(prior, dtype=float)
    return sens * prior + fpr * (1.0 - prior)


def posterior_fault(prior, sens=SENS, fpr=FPR):
    # Bayes: P(D|A) = P(A|D) P(D) / P(A)
    prior = np.asarray(prior, dtype=float)
    return sens * prior / prob_alarm(prior, sens, fpr)


LR = SENS / FPR
p_A = prob_alarm(PRIOR)
p_D_given_A = posterior_fault(PRIOR)
prior_odds = PRIOR / (1 - PRIOR)
post_odds = LR * prior_odds

pd.DataFrame({
    "quantity": ["P(A)", "P(D|A) via Bayes", "likelihood ratio", "prior odds", "posterior odds",
                 "P(D|A) via odds"],
    "value": [p_A, p_D_given_A, LR, prior_odds, post_odds, post_odds / (1 + post_odds)],
})
""")

md(r"""
## A2. "Sensitivity is 95%, so an alarm means a 95% chance of a fault"

**Reject.** The statement swaps the conditioning: it reads $P(D\mid A)$ off $P(A\mid D)$. These are
different quantities, related by Bayes' theorem through the prior and the false-alarm rate. A1 gives
$P(D\mid A) = 0.195$, not $0.95$.

Per 10 000 operating periods: about $200$ contain a fault and $9\,800$ do not. Of the 200 faulty periods,
$190$ raise an alarm. Of the 9 800 healthy periods, $784$ raise a false alarm (8%). An alarm therefore comes from
$190 + 784 = 974$ periods, of which only $190/974 = 19.5\%$ are faults. False alarms outnumber true alarms about
4 to 1 because the healthy class is 49 times larger than the faulty class, and an 8% error rate on the larger
class outweighs a 95% hit rate on the smaller one. This is the **base-rate fallacy**: the claim ignores
$P(D) = 0.02$.

The two numbers coincide only under a special prior. Setting $P(D\mid A) = 0.95$ in the odds form gives prior
odds $= 19/\Lambda = 1.6$, i.e. $P(D) = 0.615$. The claim would hold only if faults were present in roughly
62% of periods.
""")

md(r"""
## A3. Posterior as a function of the prior

**Closed form.** Write $\pi = P(D)$ and $\Lambda = 11.875$. Dividing numerator and denominator of Bayes'
theorem by $P(A\mid D^c)$:

$$
f(\pi) = P(D\mid A) = \frac{\Lambda\pi}{\Lambda\pi + (1-\pi)} = \frac{\Lambda\pi}{1 + (\Lambda-1)\pi}.
$$

**Shape.**

$$
f'(\pi) = \frac{\Lambda}{\bigl(1+(\Lambda-1)\pi\bigr)^2} > 0,
\qquad
f''(\pi) = \frac{-2\Lambda(\Lambda-1)}{\bigl(1+(\Lambda-1)\pi\bigr)^3} < 0 \quad(\Lambda > 1).
$$

So $f$ is strictly increasing and strictly concave on $(0,1)$.

**Prediction before plotting.**

* Small-prior regime, $\pi \ll 1/(\Lambda-1) = 0.092$: the denominator is close to 1, so
  $f(\pi) \approx \Lambda\pi$. The posterior is about $11.9\times$ the prior and grows linearly. On log-log
  axes this would be a line of slope 1.
* At $\pi = 0.001$: $f \approx 0.95(0.001)/(0.95(0.001) + 0.08(0.999)) \approx 0.0118$.
* $f(\pi) = 0.5$ when prior odds $= 1/\Lambda$, i.e. $\pi^\ast = 1/(1+\Lambda) = 0.0777$.
* At $\pi = 0.2$: $f = 0.19/(0.19+0.064) \approx 0.748$, so the curve bends toward 1 (saturation) well
  before $\pi$ itself gets large.
* On a logit scale, $\operatorname{logit} f(\pi) = \operatorname{logit}\pi + \ln\Lambda$: one alarm adds a
  constant $\ln 11.875 = 2.47$ to the log-odds. With a logarithmic $\pi$ axis and linear $f$ axis the curve
  therefore looks like the left part of a sigmoid.
""")

code(r"""
# A3. Posterior vs prior on a log-spaced grid (vectorised, 200 points).
priors = np.logspace(np.log10(0.001), np.log10(0.2), 200)
post = posterior_fault(priors)
prior_half = 1.0 / (1.0 + LR)  # prior at which P(D|A) = 0.5

fig, ax = plt.subplots(figsize=(COL_W, 2.6))
ax.semilogx(priors, post, lw=1.6, color="C0", label=r"$P(D\mid A)$, exact")
ax.semilogx(priors, np.minimum(LR * priors, 1.0), ls="--", lw=1.0, color="C0", alpha=0.6,
            label=r"small-prior approx. $\Lambda\pi$")
ax.semilogx(priors, priors, ls=":", lw=1.0, color="0.35", label=r"no information: $P(D\mid A)=\pi$")
ax.plot(PRIOR, p_D_given_A, "o", color="C3", ms=4,
        label=fr"baseline $\pi=0.02$: {p_D_given_A:.3f}")
ax.axvline(prior_half, color="0.5", lw=0.8, ls="-.")
ax.text(prior_half * 1.07, 0.04, fr"$\pi^*={prior_half:.4f}$", fontsize=7, color="0.3")
ax.set_xlabel(r"prior fault probability $\pi = P(D)$ (log scale)")
ax.set_ylabel(r"posterior $P(D\mid A)$")
ax.set_title(r"Posterior fault probability after one alarm ($\Lambda = 11.875$)")
ax.set_ylim(0, 1)
ax.legend(loc="upper left", frameon=False)
save_fig(fig, "A3_posterior_vs_prior")
plt.show()

check = posterior_fault(np.array([0.001, prior_half, 0.2]))
pd.DataFrame({"prior": [0.001, prior_half, 0.2], "P(D|A)": check,
              "LR * prior": LR * np.array([0.001, prior_half, 0.2])})
""")

md(r"""
**A3 analysis.** The table above confirms each predicted value. The curve has three regimes, all read from
$f(\pi) = \Lambda\pi/(1+(\Lambda-1)\pi)$:

1. *Linear regime* ($\pi \lesssim 0.01$). The exact curve sits on the dashed $\Lambda\pi$ line. Here false
   alarms $(1-\pi)\,0.08 \approx 0.08$ dominate the denominator, so $P(D\mid A)$ scales with the prior: halving
   the fault rate halves the value of an alarm. At $\pi = 0.001$ an alarm is correct only about 1.2% of the time.
2. *Transition* ($0.01 \lesssim \pi \lesssim 0.1$). True alarms $0.95\pi$ start to compete with false alarms
   $0.08(1-\pi)$. They are equal at $\pi^\ast = 0.0777$, where the posterior crosses 0.5.
3. *Saturation* ($\pi \gtrsim 0.1$). Concavity ($f'' < 0$) makes each extra unit of prior buy less posterior;
   $\Lambda\pi$ overshoots and the exact curve approaches 1 slowly ($0.748$ at $\pi = 0.2$).

The gap between the solid curve and the dotted diagonal is the information carried by one alarm. In log-odds
this gap is constant ($\ln\Lambda = 2.47$); in probability it is largest in the transition region. The sensor's
usefulness is therefore not a property of the sensor alone: the same $(0.95, 0.08)$ pair yields a posterior
between 1% and 75% depending on the base rate.
""")

md(r"""
## A4. Two alarms

**Assumption.** The two alarm outcomes are **conditionally independent given the fault state**:

$$
P(A_1\cap A_2\mid D) = P(A_1\mid D)\,P(A_2\mid D),
\qquad
P(A_1\cap A_2\mid D^c) = P(A_1\mid D^c)\,P(A_2\mid D^c),
$$

with the same sensitivity and false-alarm rate on each occasion. Marginal independence of $A_1$ and $A_2$ is
*not* required and does not hold: both alarms depend on the shared state $D$, so
$P(A_2\mid A_1) > P(A_2)$.

**Derivation.** Under the assumption, the joint likelihood ratio factorises:

$$
\frac{P(D\mid A_1, A_2)}{P(D^c\mid A_1, A_2)}
= \frac{P(A_1\mid D)P(A_2\mid D)}{P(A_1\mid D^c)P(A_2\mid D^c)}\cdot\frac{P(D)}{P(D^c)}
= \Lambda^2 \cdot \frac{\pi}{1-\pi}.
$$

$$
\Lambda^2 = 11.875^2 = 141.016,\qquad
\text{posterior odds} = 141.016 \times \frac{0.02}{0.98} = 2.8779,\qquad
P(D\mid A_1,A_2) = \frac{2.8779}{3.8779} = 0.7421.
$$

Equivalently, sequential updating gives the same number: the posterior after the first alarm (0.195) becomes
the prior for the second, and $f(0.19507) = 0.7421$.

**Prediction.** The second alarm should raise the posterior from about 0.20 to about 0.74. If the two alarms were
perfectly dependent (the second always copies the first), the second alarm would carry no new information and
the posterior would stay at 0.195. The truth for a real sensor lies between these two limits.
""")

code(r"""
# A4. Two alarms: LR product vs sequential Bayes (must agree under conditional independence).
post_two_lr = (LR**2 * prior_odds) / (1 + LR**2 * prior_odds)
post_two_seq = posterior_fault(posterior_fault(PRIOR))

pd.DataFrame({
    "quantity": ["Lambda^2", "posterior odds (two alarms)", "P(D|A1,A2) via LR product",
                 "P(D|A1,A2) via sequential Bayes", "P(D|A1,A2), perfectly dependent alarms"],
    "value": [LR**2, LR**2 * prior_odds, post_two_lr, post_two_seq, p_D_given_A],
})
""")

md(r"""
**A4 interpretation.** Both routes give $P(D\mid A_1,A_2) = 0.742$ (table above), so two independent
confirmations move the posterior from 19.5% to 74.2%. The factorisation is the whole content of the
assumption: it is what lets the likelihood ratios multiply.

**A realistic violation.** The two alarms come from *the same sensor*, so its errors share causes. Suppose the
false alarms come from electromagnetic interference near a motor, or from dust on the sensing element, and that
condition persists between the two observations. Then, given $D^c$, a first false alarm makes a second false
alarm far more likely: $P(A_2\mid A_1, D^c) \gg P(A_2\mid D^c) = 0.08$. The denominator of the joint LR becomes
larger than $0.08^2$, the effective joint LR is smaller than $\Lambda^2 = 141$, and the 0.742 figure
**overstates** the evidence. In the limit of fully repeated errors the second alarm adds nothing and the posterior
stays at 0.195. Re-reading the same sensor a few seconds later is close to this limit; an independent second
sensor of a different type, or the same sensor after cleaning/recalibration, is closer to the independence case.
""")

# =====================================================================
# Part B
# =====================================================================
md(r"""
---
# Problem B. Sampling distribution and the CLT

## B1. Mean and variance of $\bar X$

Let $X_1,\dots,X_n$ be independent with $E[X_i] = \mu$ and $\operatorname{Var}(X_i) = \sigma^2 < \infty$, and
$\bar X = \frac1n\sum_{i=1}^n X_i$.

**Mean.** By linearity of expectation (valid for any random variables, dependent or not):

$$
E[\bar X] = \frac1n\sum_{i=1}^n E[X_i] = \frac1n\, n\mu = \mu .
$$

Independence is **not** used here: $\bar X$ is unbiased for $\mu$ even for correlated data.

**Variance.** Pull out the constant, then expand the variance of a sum:

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2}\operatorname{Var}\Bigl(\sum_{i=1}^n X_i\Bigr)
= \frac{1}{n^2}\Bigl[\sum_{i=1}^n \operatorname{Var}(X_i) + 2\sum_{i<j}\operatorname{Cov}(X_i, X_j)\Bigr].
$$

**Independence is used here.** For $i\neq j$, independence gives $E[X_iX_j] = E[X_i]E[X_j]$, hence
$\operatorname{Cov}(X_i,X_j) = E[X_iX_j] - E[X_i]E[X_j] = 0$, and all $\binom n2$ cross terms vanish:

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2}\, n\sigma^2 = \frac{\sigma^2}{n},
\qquad \operatorname{SD}(\bar X) = \frac{\sigma}{\sqrt n}.
$$

(Pairwise uncorrelatedness is enough for this step; full independence is stronger than needed.) If instead
the $X_i$ had a common correlation $\rho$, the same expansion gives
$\operatorname{Var}(\bar X) = \frac{\sigma^2}{n}\bigl[1 + (n-1)\rho\bigr]$, which does not shrink to 0 as
$n\to\infty$ when $\rho > 0$. The $1/n$ rate is a consequence of independence, not of averaging alone.
""")

md(r"""
## B2. Normal population: $X_i \sim \mathcal N(10, 4^2)$, $R = 2000$, $n\in\{5, 30, 100\}$

**Theory.** A sum of independent normals is normal (the MGF of $\bar X$ is
$\prod_i M_{X_i}(t/n) = \exp(\mu t + \tfrac{\sigma^2}{2n}t^2)$), so $\bar X \sim \mathcal N(10, 16/n)$
**exactly**, for every $n$, including $n = 5$.

**Prediction before simulating** (targets and the Monte Carlo noise expected around them):

* Mean of $\bar X$: target 10 for all $n$. The average of $R$ replications has standard error
  $\sqrt{(16/n)/R}$: $0.040$ ($n=5$), $0.016$ ($n=30$), $0.0089$ ($n=100$). Deviations of about one
  standard error are expected; more than 3 would indicate a bug.
* Variance of $\bar X$: targets $3.2$, $0.5333$, $0.16$. For normal $\bar X$, the sample variance has
  relative standard error $\sqrt{2/(R-1)} = 3.16\%$, so the ratio empirical/theory should land within
  roughly $1 \pm 0.06$ (two standard errors), in either direction, with no systematic bias (`ddof=1`).
* Histograms: bell-shaped and symmetric at every $n$, width shrinking by $\sqrt{30/5}=2.45$ from $n=5$ to
  $n=30$ and by $\sqrt{100/30} = 1.83$ from $n=30$ to $n=100$.
""")

code(r"""
# B2. Shared helpers for B2 and B3.
R_B = 2000
N_VALUES = (5, 30, 100)


def row_means(X):
    # One sample mean per replication: (R, n) -> (R,)
    return X.mean(axis=1)


def skewness_g(x):
    # Assignment's g: (1/R) sum ((x - m)/s)^3 with s the 1/R moment (ddof=0) to match the 1/R definition.
    m = x.mean()
    s = x.std(ddof=0)
    return np.mean(((x - m) / s) ** 3)


def normal_pdf(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def mean_var_table(xbars, mu, sigma2, R):
    # Compare empirical mean/variance of xbar with theory, with Monte Carlo standard errors.
    rows = []
    for n, xb in xbars.items():
        var_th = sigma2 / n
        emp_mean = xb.mean()
        emp_var = xb.var(ddof=1)            # unbiased for Var(xbar); see ddof policy in 0.2
        se_mean = np.sqrt(var_th / R)
        se_var = var_th * np.sqrt(2 / (R - 1))  # exact for normal xbar, approximate otherwise
        rows.append({
            "n": n,
            "mean (emp)": emp_mean, "mean (theory)": mu, "z_mean": (emp_mean - mu) / se_mean,
            "Var (emp, ddof=1)": emp_var, "Var (theory)": var_th,
            "ratio emp/theory": emp_var / var_th, "z_var (normal approx.)": (emp_var - var_th) / se_var,
        })
    return pd.DataFrame(rows).set_index("n")
""")

code(r"""
# B2. Simulation: X_i ~ N(10, 4^2), all replications drawn at once as an (R, n) matrix.
MU_B, SIGMA_B = 10.0, 4.0
rng = make_rng()
xbar_norm = {}
for n in N_VALUES:  # loop over 3 scenarios only; each draw is one (R, n) matrix
    X = rng.normal(loc=MU_B, scale=SIGMA_B, size=(R_B, n))
    assert X.shape == (R_B, n)
    xbar_norm[n] = row_means(X)

table_b2 = mean_var_table(xbar_norm, MU_B, SIGMA_B**2, R_B)
table_b2
""")

code(r"""
# B2. Histograms of xbar with the exact sampling density N(10, 16/n) overlaid.
fig, axes = plt.subplots(1, 3, figsize=(SPAN_W, 2.2), sharex=True)
for ax, n in zip(axes, N_VALUES):
    xb = xbar_norm[n]
    ax.hist(xb, bins=40, density=True, color="C0", alpha=0.55, label="simulated")
    grid = np.linspace(2.5, 17.5, 500)
    ax.plot(grid, normal_pdf(grid, MU_B, SIGMA_B**2 / n), color="C3", lw=1.3,
            label=r"exact $\mathcal{N}(10,\,16/n)$")
    ax.set_title(fr"$n={n}$: Var {xb.var(ddof=1):.3f} (theory {SIGMA_B**2 / n:.3f})", fontsize=7.5)
    ax.set_xlabel(r"sample mean $\bar x$")
axes[0].set_ylabel("density")
axes[2].legend(frameon=False, loc="upper left", fontsize=6.5)
fig.suptitle(r"B2: sampling distribution of $\bar X$, $X_i\sim\mathcal{N}(10,4^2)$, $R=2000$", y=1.03)
save_fig(fig, "B2_normal_xbar_hist")
plt.show()
""")

md(r"""
**B2 analysis (prediction vs result).**

* *Mean.* All three empirical means lie within one Monte Carlo standard error of 10
  ($|z_{\text{mean}}| \le 0.99$). This matches $E[\bar X] = \mu$.
* *Variance.* Empirical/theory ratios are 1.016, 0.955, 1.000 for $n = 5, 30, 100$. The predicted tolerance was
  $1 \pm 0.06$; the largest deviation ($n = 30$, $-4.5\%$, $z = -1.41$) is inside it. Two ratios sit above 1 and
  one below, so there is no sign of systematic bias, as expected from the unbiased `ddof=1` estimator. The
  $1/n$ law holds: the variance falls by $3.25/0.509 = 6.4$ from $n=5$ to $n=30$ (theory 6) and by
  $0.509/0.160 = 3.2$ from $n=30$ to $n=100$ (theory 3.33).
* *Why the numbers are not exact.* Each empirical value is itself an estimate built from $R = 2000$ random
  replications. Its error shrinks like $1/\sqrt R$ (relative error $\approx 3.2\%$ for the variance) and does
  **not** shrink with $n$: a larger $n$ makes $\operatorname{Var}(\bar X)$ smaller, but estimating that smaller
  number from 2000 draws carries the same relative noise. Reaching $\pm1\%$ would need $R \approx 2/0.01^2 = 20\,000$.
* *Shape.* The histograms match the exact $\mathcal N(10, 16/n)$ density at all three $n$, including $n = 5$.
  For a normal population this is an exact result, not a large-sample approximation, so no $n$ threshold
  applies.
""")

md(r"""
## B3. Bernoulli population: $X_i \sim \text{Bernoulli}(0.1)$

**Theory.** $E[X_i] = p = 0.1$, $\operatorname{Var}(X_i) = p(1-p) = 0.09$. From B1:
$E[\bar X] = 0.1$ and $\operatorname{Var}(\bar X) = 0.09/n$.

$S = n\bar X \sim \text{Binomial}(n, p)$, so $\bar X$ is **discrete**, supported on the lattice
$\{0, \tfrac1n, \dots, 1\}$. Its third central moment is $E[(S-np)^3] = np(1-p)(1-2p)$, so

$$
\gamma(\bar X) = \gamma(S) = \frac{np(1-p)(1-2p)}{\bigl(np(1-p)\bigr)^{3/2}} = \frac{1-2p}{\sqrt{np(1-p)}}
= \frac{0.8}{0.3\sqrt n} = \frac{2.667}{\sqrt n}.
$$

Skewness is invariant to the affine map $S\mapsto S/n$, so $\bar X$ and $S$ share it. Equivalently: a single
$X_i$ has skewness $\gamma_1 = (1-2p)/\sqrt{p(1-p)} = 2.667$, and the skewness of a mean of $n$ i.i.d. terms is
$\gamma_1/\sqrt n$, because third cumulants add.

**Prediction before simulating.**

| $n$ | $\gamma_{\text{theory}}$ | $P(\bar X = 0) = 0.9^n$ | expected shape |
|---|---|---|---|
| 5 | 1.193 | 0.590 | strongly right-skewed, 6 possible values, mass piled at 0 |
| 30 | 0.487 | 0.042 | visibly right-skewed, roughly bell-shaped |
| 100 | 0.267 | $2.7\times10^{-5}$ | close to the normal curve, mild right tail |

* $g$ should be positive at every $n$ and fall roughly as $1/\sqrt n$. Its Monte Carlo standard error is
  roughly $\sqrt{6/R} = 0.055$ (normal-theory value; it is larger for skewed data), so agreement within about
  $\pm 0.1$ is the expected tolerance.
* Mean and variance of $\bar X$ should match $0.1$ and $0.09/n$ as in B2: B1 does not require normality.
* The normal approximation $\mathcal N(0.1, 0.09/n)$ should be poor at $n=5$ (it puts about 22% of its mass below
  0, where $\bar X$ cannot go) and close at $n = 100$.
""")

code(r"""
# B3. Simulation: X_i ~ Bernoulli(0.1), drawn as an (R, n) matrix of uniforms thresholded at p.
P_B = 0.1
rng = make_rng()
xbar_bern, X_bern = {}, {}
for n in N_VALUES:
    X = (rng.random(size=(R_B, n)) < P_B).astype(float)
    assert X.shape == (R_B, n)
    X_bern[n] = X
    xbar_bern[n] = row_means(X)

table_b3 = mean_var_table(xbar_bern, P_B, P_B * (1 - P_B), R_B)
# xbar is not normal here, so the normal-theory SE of the variance is too small.
# Var(s^2) ~ sigma^4 (2/(R-1) + kappa/R), with excess kurtosis of xbar kappa = (1 - 6p(1-p)) / (n p(1-p)).
n_arr = np.array(N_VALUES)
kappa = (1 - 6 * P_B * (1 - P_B)) / (n_arr * P_B * (1 - P_B))
var_th_b3 = P_B * (1 - P_B) / n_arr
se_var_adj = var_th_b3 * np.sqrt(2 / (R_B - 1) + kappa / R_B)
table_b3["z_var (kurtosis-adj.)"] = (table_b3["Var (emp, ddof=1)"].to_numpy() - var_th_b3) / se_var_adj
table_b3["g (emp)"] = [skewness_g(xbar_bern[n]) for n in N_VALUES]
table_b3["gamma (theory)"] = [(1 - 2 * P_B) / np.sqrt(n * P_B * (1 - P_B)) for n in N_VALUES]
table_b3["g - gamma"] = table_b3["g (emp)"] - table_b3["gamma (theory)"]
table_b3["P(xbar=0) emp"] = [np.mean(xbar_bern[n] == 0) for n in N_VALUES]
table_b3["P(xbar=0) theory"] = [(1 - P_B) ** n for n in N_VALUES]
table_b3
""")

code(r"""
# B3. Histograms aligned to the lattice {0, 1/n, ..., 1}: one bin per attainable value of xbar.
fig, axes = plt.subplots(1, 3, figsize=(SPAN_W, 2.2))
for ax, n in zip(axes, N_VALUES):
    xb = xbar_bern[n]
    k_max = int(round(xb.max() * n))
    edges = (np.arange(k_max + 2) - 0.5) / n          # bin k is centred on k/n, width 1/n
    ax.hist(xb, bins=edges, density=True, color="C0", alpha=0.55, label="simulated")
    var_th = P_B * (1 - P_B) / n
    grid = np.linspace(-0.15, max(0.45, edges[-1]), 400)
    ax.plot(grid, normal_pdf(grid, P_B, var_th), color="C3", lw=1.3,
            label=fr"$\mathcal{{N}}(0.1,\,0.09/{n})$")
    ax.axvline(0, color="0.3", lw=0.7)
    g = skewness_g(xb)
    gam = (1 - 2 * P_B) / np.sqrt(n * P_B * (1 - P_B))
    ax.set_title(fr"$n={n}$: $g={g:.3f}$, $\gamma={gam:.3f}$")
    ax.set_xlabel(r"sample mean $\bar x$")
axes[0].set_ylabel("density")
axes[0].legend(frameon=False, loc="upper right")
fig.suptitle(r"B3: sampling distribution of $\bar X$, $X_i\sim\mathrm{Bernoulli}(0.1)$, $R=2000$", y=1.03)
save_fig(fig, "B3_bernoulli_xbar_hist")
plt.show()
""")

code(r"""
# B4 evidence: the raw data keep their Bernoulli shape at every n; only xbar changes.
gamma_raw = (1 - 2 * P_B) / np.sqrt(P_B * (1 - P_B))
rows = []
for n in N_VALUES:
    raw = X_bern[n].ravel()                      # all R*n raw observations pooled
    rows.append({
        "n": n,
        "distinct raw values": np.unique(raw).size,
        "skewness of raw data": skewness_g(raw),
        "skewness of raw (theory)": gamma_raw,
        "skewness of xbar": skewness_g(xbar_bern[n]),
        "skewness of xbar (theory)": gamma_raw / np.sqrt(n),
    })
pd.DataFrame(rows).set_index("n")
""")

md(r"""
**B3 analysis (prediction vs result).**

* *Skewness.* $g = 1.214, 0.497, 0.237$ against $\gamma = 1.193, 0.487, 0.267$. Every gap is at most $0.03$,
  inside the predicted $\pm 0.1$ tolerance, and $g$ falls by the predicted $1/\sqrt n$ factor:
  $1.214/0.497 = 2.44$ (theory $\sqrt{6} = 2.45$) and $0.497/0.237 = 2.10$ (theory $\sqrt{10/3} = 1.83$; the
  larger gap at $n=100$ is the $-0.03$ Monte Carlo error in $g$).
* *Mean and variance.* $n = 30$ and $n = 100$ agree with $0.1$ and $0.09/n$ within 1.5 standard errors. At
  $n = 5$ the sample has 1227 all-zero replications against an expected 1181 ($P(\bar X=0)$: 0.6135 vs 0.5905,
  $z \approx 2.1$). That one excess pulls the mean to 0.0932 ($z = -2.27$) and the variance ratio to 0.936. The
  normal-theory $z_{\text{var}} = -2.03$ overstates the discrepancy: $\bar X$ at $n=5$ has excess kurtosis
  $\kappa = 1.02$, and the kurtosis-adjusted $z$ is $-1.65$. A deviation near $2\sigma$ in one of roughly a dozen
  comparisons in Problem B is expected (each has probability about 0.05), and the same code path reproduces
  theory at $n = 30, 100$ and in B2, so this is Monte Carlo noise, not a bias. The theoretical results from B1
  hold for Bernoulli data because B1 never assumed normality.
* *Shape and the CLT.* At $n = 5$, $\bar X$ takes six values and 61% of the mass sits at 0. The normal curve
  $\mathcal N(0.1, 0.018)$ puts mass below 0, where $\bar X$ cannot go, and misses the spike. At $n = 30$ the
  histogram is bell-like with a visible right tail ($\gamma = 0.49$). At $n = 100$ the normal curve tracks the
  histogram closely, with residual skewness $0.27$. The CLT states that
  $\sqrt n(\bar X - p)/\sqrt{p(1-p)} \xrightarrow{d} \mathcal N(0,1)$; the $\gamma/\sqrt n$ decay measured here
  is the leading correction term (the Edgeworth term) that vanishes at that rate. The Berry-Esseen
  bound quantifies the speed: $\sup_x|F_n(x)-\Phi(x)| \le C\rho/(\sigma^3\sqrt n)$ with
  $\rho/\sigma^3 = E|X-p|^3/\sigma^3 = 2.73$ and $C \le 0.4748$, giving at most $0.13$ at $n = 100$. Skewed,
  lattice data need a larger $n$ than symmetric data for the same accuracy; no single rule such as $n \ge 30$
  covers both cases.
""")

md(r"""
## B4. "If $n$ is large, the original data become normally distributed"

**Reject.** Two different random objects are being confused.

1. **The data.** Each $X_i$ has the population distribution, whatever $n$ is. Collecting more observations
   gives a better picture of that distribution; it does not change it. The B4 table shows this directly: the
   pooled raw Bernoulli data take exactly 2 distinct values at every $n$, and their skewness stays at the
   population value $(1-2p)/\sqrt{p(1-p)} = 2.667$ (empirical 2.80, 2.64, 2.66). At $n = 100$ the raw data are
   as non-normal as at $n = 5$; a histogram of them would show two spikes, at 0 and 1.
2. **The statistic $\bar X$.** Its distribution is a different object: one value per replication, spread
   $\sigma/\sqrt n$. Only this distribution approaches normality, and its skewness falls to $2.667/\sqrt n$
   (0.237 measured at $n = 100$).

**Exact versus approximate.**

* *Normal population (B2).* $\bar X \sim \mathcal N(\mu, \sigma^2/n)$ **exactly** for every $n \ge 1$, because
  a linear combination of independent normals is normal. No limit is involved.
* *Non-normal population (B3).* The CLT gives a **limit in distribution** of the standardised mean. For finite
  $n$, normality is an approximation whose error depends on the population (skewness, lattice support), as the
  Berry-Esseen bound above makes explicit.
* *Assumptions.* The CLT version used here needs i.i.d. data with finite variance. With dependent data or
  infinite variance (for example Cauchy data, whose sample mean is again Cauchy for every $n$), the statement
  fails even for $\bar X$.

A corrected statement: *for i.i.d. data with finite variance, the distribution of the standardised sample mean
approaches the standard normal as $n$ grows; the data themselves keep their original distribution.*
""")

# =====================================================================
# Part C
# =====================================================================
md(r"""
---
# Problem C. MLE and MAP estimation

Model: $X_i\mid\mu \overset{\text{iid}}{\sim} \mathcal N(\mu, \sigma^2)$ with $\sigma^2 = 4$ known; prior
$\mu \sim \mathcal N(m_0, \tau^2)$ with $\tau^2 = 1$. The data are generated with the fixed true value
$\mu = 5$. Prior scenarios: **P1** $m_0 = 0$ (prior centred 5 units, i.e. $5\tau$, from the truth) and
**P2** $m_0 = 5$ (prior centred on the truth).

## C1. Likelihood, log-likelihood, MLE

For an observed sample $x_1,\dots,x_n$, the likelihood is the joint density of the data **viewed as a function
of $\mu$**:

$$
L(\mu) = \prod_{i=1}^n \frac{1}{\sqrt{2\pi\sigma^2}}\exp\Bigl(-\frac{(x_i-\mu)^2}{2\sigma^2}\Bigr)
= (2\pi\sigma^2)^{-n/2}\exp\Bigl(-\frac{1}{2\sigma^2}\sum_{i=1}^n(x_i-\mu)^2\Bigr).
$$

$L(\mu)$ is not a probability distribution over $\mu$: it need not integrate to 1 in $\mu$, and no
probability statement about $\mu$ follows from it without a prior. The log-likelihood is

$$
\ell(\mu) = -\frac n2\ln(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i-\mu)^2 .
$$

**Stationary point.**

$$
\ell'(\mu) = \frac{1}{\sigma^2}\sum_{i=1}^n (x_i-\mu) = \frac{n}{\sigma^2}(\bar x-\mu) = 0
\quad\Longrightarrow\quad \hat\mu_{\text{MLE}} = \bar x .
$$

**It is a maximum.** $\ell''(\mu) = -n/\sigma^2 < 0$ for every $\mu$, so $\ell$ is strictly concave. A strictly
concave function has at most one stationary point, and that point is its global maximum. Since $\ln$ is strictly
increasing, $\bar x$ also maximises $L$.

Using the decomposition $\sum(x_i-\mu)^2 = \sum(x_i-\bar x)^2 + n(\bar x-\mu)^2$, the log-likelihood is a
downward parabola in $\mu$ with vertex at $\bar x$ and curvature $n/\sigma^2$, which shows the same result
without calculus.
""")

md(r"""
## C2. Log-posterior and the MAP estimator

By Bayes' theorem $p(\mu\mid x) \propto L(\mu)\,p(\mu)$. Dropping every term that does not depend on $\mu$:

$$
\ln p(\mu\mid x) = -\frac{1}{2\sigma^2}\sum_{i=1}^n(x_i-\mu)^2 - \frac{1}{2\tau^2}(\mu-m_0)^2 + \text{const}.
$$

**Stationary point.**

$$
\frac{d}{d\mu}\ln p(\mu\mid x) = \frac{n}{\sigma^2}(\bar x-\mu) - \frac{1}{\tau^2}(\mu - m_0) = 0
\;\Longrightarrow\;
\mu\Bigl(\frac{n}{\sigma^2}+\frac{1}{\tau^2}\Bigr) = \frac{n}{\sigma^2}\bar x + \frac{1}{\tau^2}m_0 .
$$

$$
\hat\mu_{\text{MAP}} = \frac{n/\sigma^2}{n/\sigma^2 + 1/\tau^2}\,\bar x + \frac{1/\tau^2}{n/\sigma^2+1/\tau^2}\,m_0
= w\,\bar x + (1-w)\,m_0,
\qquad w = \frac{n/\sigma^2}{n/\sigma^2 + 1/\tau^2}.
$$

**Maximum.** The second derivative is $-(n/\sigma^2 + 1/\tau^2) < 0$, constant in $\mu$: the log-posterior is a
strictly concave parabola, so the stationary point is the global maximum. The posterior is therefore
$\mathcal N\bigl(\hat\mu_{\text{MAP}},\, (n/\sigma^2+1/\tau^2)^{-1}\bigr)$, and MAP coincides with the posterior
mean.

**Interpretation of $w$.** $n/\sigma^2$ is the precision (inverse variance) of $\bar x$ and $1/\tau^2$ is the
precision of the prior. $w$ is the data's share of the total precision, so MAP is a precision-weighted average
of the data estimate and the prior guess. Writing $n_0 = \sigma^2/\tau^2 = 4$ gives $w = n/(n+n_0)$: the prior
acts like $n_0 = 4$ extra observations located at $m_0$.

| $n$ | $w$ | weight on prior $1-w$ |
|---|---|---|
| 5 | $1.25/2.25 = 0.5556$ | 0.4444 |
| 50 | $12.5/13.5 = 0.9259$ | 0.0741 |

Limits: $w\to1$ as $n\to\infty$ (data dominate, MAP $\to$ MLE); $w\to 0$ as $\tau^2\to 0$ (prior certainty, MAP
$\to m_0$); $w \to 1$ as $\tau^2\to\infty$ (flat prior, MAP = MLE).
""")

md(r"""
## C3. Bias, variance, MSE: derivation and prediction

All expectations are over repeated samples with the true $\mu = 5$ fixed.

* MLE: $E[\bar X] = \mu$, so $\text{Bias}(\hat\mu_{\text{MLE}}) = 0$, $\operatorname{Var} = \sigma^2/n$,
  $\text{MSE} = \sigma^2/n$ (B1).
* MAP: $E[\hat\mu_{\text{MAP}}] = w\mu + (1-w)m_0$, so
  $\text{Bias}(\hat\mu_{\text{MAP}}) = (1-w)(m_0-\mu)$. $m_0$ is a constant, so
  $\operatorname{Var}(\hat\mu_{\text{MAP}}) = w^2\operatorname{Var}(\bar X) = w^2\sigma^2/n$.
* Decomposition: with $\hat\mu-\mu = (\hat\mu - E\hat\mu) + (E\hat\mu - \mu)$, the cross term has expectation
  $2(E\hat\mu-\mu)\,E[\hat\mu - E\hat\mu] = 0$, so $\text{MSE} = \operatorname{Var} + \text{Bias}^2$.

**Theoretical values** (true $\mu = 5$, $\sigma^2 = 4$, $\tau^2 = 1$):

| $n$ | scenario | estimator | Bias | Var | MSE |
|---|---|---|---|---|---|
| 5 | any | MLE | 0 | 0.8000 | 0.8000 |
| 5 | P1 ($m_0=0$) | MAP | $-2.2222$ | 0.2469 | 5.1852 |
| 5 | P2 ($m_0=5$) | MAP | 0 | 0.2469 | 0.2469 |
| 50 | any | MLE | 0 | 0.0800 | 0.0800 |
| 50 | P1 ($m_0=0$) | MAP | $-0.3704$ | 0.0686 | 0.2058 |
| 50 | P2 ($m_0=5$) | MAP | 0 | 0.0686 | 0.0686 |

**When does MAP beat MLE?** Let $\Delta = m_0-\mu$ and $v = \sigma^2/n$. Then $w = \tau^2/(\tau^2+v)$ and
$1-w = v/(\tau^2+v)$, so

$$
\text{MSE}_{\text{MAP}} < \text{MSE}_{\text{MLE}}
\iff \frac{v^2\Delta^2 + \tau^4 v}{(\tau^2+v)^2} < v
\iff v\Delta^2 + \tau^4 < \tau^4 + 2\tau^2 v + v^2
\iff \boxed{(m_0-\mu)^2 < 2\tau^2 + \sigma^2/n}.
$$

Here the threshold for $|m_0-\mu|$ is $\sqrt{2.8} = 1.67$ at $n=5$ and $\sqrt{2.08} = 1.44$ at $n=50$.

**Prediction before simulating.**

* P2: MAP has 3.2 times smaller MSE than MLE at $n=5$ ($0.247$ vs $0.8$) and 1.17 times smaller at $n=50$.
* P1: $|\Delta| = 5$ is far beyond the threshold. MAP is worse: about 6.5 times the MLE's MSE at $n=5$ (bias
  dominates, $\text{Bias}^2 = 4.94$) and about 2.6 times at $n=50$.
* MAP variance is smaller than MLE variance in **every** scenario ($w < 1$); only the bias term changes between
  P1 and P2.
* Monte Carlo tolerance with $R = 5000$: bias standard error $\sqrt{\operatorname{Var}/R}$ is at most $0.013$;
  MSE standard errors are computed in the table.
""")

code(r"""
# C3. MLE vs MAP. One (R, n) data matrix per n, shared by both priors (common random numbers):
# differences between estimators then reflect the estimators, not different data.
R_C, MU_TRUE, SIGMA2_C, TAU2_C = 5000, 5.0, 4.0, 1.0
PRIORS_C = {"P1 (m0=0)": 0.0, "P2 (m0=5)": 5.0}


def mle_mean(X):
    return X.mean(axis=1)


def map_weight(n, sigma2=SIGMA2_C, tau2=TAU2_C):
    return (n / sigma2) / (n / sigma2 + 1.0 / tau2)


def map_mean(X, m0, sigma2=SIGMA2_C, tau2=TAU2_C):
    w = map_weight(X.shape[1], sigma2, tau2)
    return w * X.mean(axis=1) + (1 - w) * m0


def bias_mse(est, mu_true):
    # Empirical bias, variance (ddof=0, so MSE = Var + Bias^2 exactly), MSE, and MC standard errors.
    err = est - mu_true
    mse = np.mean(err**2)
    return {
        "Bias (emp)": err.mean(), "SE(Bias)": est.std(ddof=1) / np.sqrt(est.size),
        "Var (emp, ddof=0)": est.var(ddof=0),
        "MSE (emp)": mse, "SE(MSE)": np.std(err**2, ddof=1) / np.sqrt(est.size),
    }


def theory_c(n, m0, estimator, mu_true=MU_TRUE, sigma2=SIGMA2_C, tau2=TAU2_C):
    if estimator == "MLE":
        return 0.0, sigma2 / n
    w = map_weight(n, sigma2, tau2)
    return (1 - w) * (m0 - mu_true), w**2 * sigma2 / n


rng = make_rng()
rows, est_store = [], {}
for n in (5, 50):
    X = rng.normal(loc=MU_TRUE, scale=np.sqrt(SIGMA2_C), size=(R_C, n))
    assert X.shape == (R_C, n)
    est_store[n] = X.mean(axis=1)  # kept for the m0 sweep below
    for scen, m0 in PRIORS_C.items():
        for name, est in (("MLE", mle_mean(X)), ("MAP", map_mean(X, m0))):
            b_th, v_th = theory_c(n, m0, name)
            rows.append({"n": n, "scenario": scen, "estimator": name, "w": map_weight(n) if name == "MAP" else 1.0,
                         **bias_mse(est, MU_TRUE),
                         "Bias (theory)": b_th, "Var (theory)": v_th, "MSE (theory)": v_th + b_th**2})

table_c3 = pd.DataFrame(rows).set_index(["n", "scenario", "estimator"])
table_c3["z_MSE"] = (table_c3["MSE (emp)"] - table_c3["MSE (theory)"]) / table_c3["SE(MSE)"]
table_c3["Var+Bias^2 - MSE (emp)"] = (table_c3["Var (emp, ddof=0)"] + table_c3["Bias (emp)"]**2
                                     - table_c3["MSE (emp)"])
print(f"true mu = {MU_TRUE}, sigma^2 = {SIGMA2_C}, tau^2 = {TAU2_C}, R = {R_C}")
table_c3[["w", "Bias (emp)", "Bias (theory)", "SE(Bias)", "Var (emp, ddof=0)", "Var (theory)",
          "MSE (emp)", "MSE (theory)", "SE(MSE)", "z_MSE", "Var+Bias^2 - MSE (emp)"]]
""")

code(r"""
# C3/C4. MSE ratio MAP/MLE as a function of the prior offset Delta = m0 - mu.
# MAP is linear in xbar, so the same simulated xbar (R,) serves every m0 by broadcasting to (R, M).
deltas = np.linspace(-6, 6, 241)
sim_deltas = np.arange(-6, 6.01, 1.0)

fig, ax = plt.subplots(figsize=(COL_W, 2.6))
for n, color in ((5, "C0"), (50, "C1")):
    w = map_weight(n)
    v = SIGMA2_C / n
    ratio_th = (w**2 * v + ((1 - w) * deltas) ** 2) / v
    ax.semilogy(deltas, ratio_th, color=color, lw=1.4, label=fr"theory, $n={n}$ ($w={w:.3f}$)")

    xbar = est_store[n]                                   # (R,)
    m0s = MU_TRUE + sim_deltas                            # (M,)
    map_est = w * xbar[:, None] + (1 - w) * m0s[None, :]  # (R, M)
    mse_map = np.mean((map_est - MU_TRUE) ** 2, axis=0)
    mse_mle = np.mean((xbar - MU_TRUE) ** 2)
    ax.semilogy(sim_deltas, mse_map / mse_mle, "o", ms=3, color=color,
                label=fr"simulation, $n={n}$")
    thr = np.sqrt(2 * TAU2_C + v)
    ax.axvspan(-thr, thr, color=color, alpha=0.08)

ax.axhline(1.0, color="0.3", lw=0.8)
for d, lab in ((-5, "P1"), (0, "P2")):
    ax.axvline(d, color="0.5", lw=0.7, ls=":")
    ax.text(d + 0.15, 9, lab, fontsize=7, color="0.3")
ax.set_xlabel(r"prior offset $m_0-\mu$ (true $\mu=5$)")
ax.set_ylabel(r"$\mathrm{MSE}_{\mathrm{MAP}}/\mathrm{MSE}_{\mathrm{MLE}}$ (log)")
ax.set_title(r"MAP beats MLE only inside $(m_0-\mu)^2<2\tau^2+\sigma^2/n$ (shaded)")
ax.legend(frameon=False, loc="lower left", fontsize=6.2)
ax.set_ylim(0.2, 14)
save_fig(fig, "C3_mse_ratio_vs_prior_offset")
plt.show()
""")

md(r"""
**C3 analysis (prediction vs result).** True $\mu = 5$ in every row; MSE values are comparable across rows only
because of that.

* *Agreement with theory.* Every empirical bias is within 0.91 standard errors of its theoretical value
  (e.g. MAP, P1, $n=5$: $-2.2199$ vs $-2.2222$). Every empirical MSE is within 1.35 standard errors
  ($|z_{\text{MSE}}| \le 1.34$). The identity $\widehat{\text{MSE}} = \widehat{\operatorname{Var}}_0 +
  \widehat{\text{Bias}}^2$ holds to $10^{-15}$, confirming the decomposition and the `ddof=0` choice.
* *Correlated Monte Carlo errors.* All four estimators at a given $n$ are functions of the same $\bar x_r$
  (common random numbers). MAP's error is $w(\bar x_r-\mu) + (1-w)(m_0-\mu)$, so its Monte Carlo deviation is
  $w$ times the MLE's; this is why the $z$ values repeat within each $n$. At $n=50$ the sample variance of
  $\bar x$ came out $2.4\%$ low ($0.0781$ vs $0.08$, $z=-1.23$) and that shortfall propagates to every $n=50$ row.
  Comparisons between estimators at the same $n$ are therefore sharper than the per-row errors suggest. For
  P2, $\hat\mu_{\text{MAP}}-\mu = w(\bar x-\mu)$ exactly, so the simulated MSE ratio equals $w^2$ exactly:
  $0.309$ ($n=5$) and $0.857$ ($n=50$).
* *P2, accurate prior.* MAP wins at both $n$: MSE $0.247$ vs $0.801$ ($n=5$), $0.0670$ vs $0.0781$ ($n=50$).
  Shrinkage cuts variance by the factor $w^2$ and adds no bias.
* *P1, prior 5 units off.* MAP loses at both $n$: MSE $5.175$ vs $0.801$ ($6.5\times$) at $n=5$, where
  $\text{Bias}^2 = 4.93$ is 95% of the MSE; and $0.202$ vs $0.078$ ($2.6\times$) at $n=50$, where the bias share
  falls to 67%.
* *Effect of $n$.* The prior's weight $1-w$ drops from $0.444$ to $0.074$, the P1 bias from $-2.22$ to $-0.37$,
  and the MAP/MLE gap narrows in both scenarios. As $n\to\infty$, $w\to1$ and the two estimators coincide.
  The sweep figure confirms the closed-form crossover $(m_0-\mu)^2 = 2\tau^2+\sigma^2/n$: the simulated ratio
  crosses 1 between offsets 1 and 2, at the predicted $\pm1.67$ ($n=5$) and $\pm1.44$ ($n=50$).
""")

md(r"""
## C4. "MAP is always better than MLE"

**Reject.** P1 is a counterexample: with a prior centred 5 units from the truth, MAP's MSE is $6.5\times$ the
MLE's at $n=5$ and $2.6\times$ at $n=50$. One counterexample suffices to refute "always". The derivation in C3
states the exact condition for this model,

$$
\text{MSE}_{\text{MAP}} < \text{MSE}_{\text{MLE}} \iff (m_0-\mu)^2 < 2\tau^2 + \sigma^2/n .
$$

MAP trades bias for variance. Its variance is always lower ($w^2 < 1$); it wins when the prior's offset is
small relative to the prior's own spread $\tau$, and loses when a confident prior (small $\tau^2$) is wrong.

**Limits of what the simulation establishes.**

1. *Refuting vs proving.* A simulation can refute a universal claim with one counterexample. It cannot prove one:
   the runs cover 2 values of $n$, 2 (or 13 in the sweep) prior offsets, one $\tau^2$, one $\sigma^2$. That MAP wins
   for *every* offset inside the shaded region comes from the algebra, not from the points.
2. *Fixed true parameter.* All MSEs are conditional on $\mu = 5$. In practice $\mu$ is unknown, so the condition
   above cannot be checked from data, and a user cannot tell from one dataset which side of the boundary they are on.
3. *The criterion matters.* Averaged over $\mu$ drawn from the prior (Bayes risk), MAP here is the posterior mean
   and minimises average squared error: its Bayes risk is $(n/\sigma^2+1/\tau^2)^{-1} = 0.444$ ($n=5$) and
   $0.074$ ($n=50$), below the MLE's $0.8$ and $0.08$. "Better" under the frequentist fixed-$\mu$ MSE and
   "better on average under the prior" are different statements, and the simulation only tested the first.
4. *Model scope.* Normal data, known $\sigma^2$, conjugate normal prior, squared-error loss. Under a different
   loss, a misspecified likelihood, or a non-conjugate prior, the boundary moves, and this simulation says
   nothing about those cases.
5. *Monte Carlo resolution.* Near the boundary the true MSE difference is close to 0. With $R=5000$ and MSE standard
   errors around $0.002$ to $0.03$, the sign of a difference smaller than about two standard errors is not
   resolved by the simulation.
""")

# =====================================================================
# Part D
# =====================================================================
md(r"""
---
# Problem D. The $Z$-test and the behaviour of a test procedure

Data $X_i \overset{\text{iid}}{\sim}\mathcal N(\mu, 4^2)$, $\sigma = 4$ known.
$H_0: \mu = \mu_0 = 10$ vs $H_1: \mu\neq\mu_0$, $\alpha = 0.05$, critical value $1.96$.

## D1. Rejection rule and $p$-value

Test statistic: $Z = \dfrac{\bar X - \mu_0}{\sigma/\sqrt n}$. Under $H_0$, $\bar X\sim\mathcal N(\mu_0,\sigma^2/n)$
exactly (B2), so $Z\sim\mathcal N(0,1)$ exactly.

**Rejection rule.** Reject $H_0$ when $|z| > 1.96$; otherwise fail to reject. Its size is
$P_{H_0}(|Z|>1.96) = 2\bigl(1-\Phi(1.96)\bigr) = 0.04999579$, i.e. $\alpha = 0.05$ up to rounding of the exact
quantile $z_{0.975} = 1.959964$.

**Two-sided $p$-value.** The probability, computed under $H_0$, of a statistic at least as extreme as the observed one:

$$
p = P_{H_0}(|Z| \ge |z|) = 2\bigl(1-\Phi(|z|)\bigr),
\qquad
\Phi(z) = \frac12\Bigl[1 + \operatorname{erf}\Bigl(\frac{z}{\sqrt2}\Bigr)\Bigr].
$$

The second identity follows from $\Phi(z) = \int_{-\infty}^z \frac{1}{\sqrt{2\pi}}e^{-t^2/2}dt$ and
$\operatorname{erf}(x) = \frac{2}{\sqrt\pi}\int_0^x e^{-s^2}ds$ with the substitution $s = t/\sqrt2$.
"Reject when $p < \alpha$" is equivalent to "reject when $|z| > z_{1-\alpha/2}$".

**Seed handling.** D1 asks for one sample with seed 2026, so it uses the first 25 draws of a fresh
`default_rng(2026)`. D2 and D3 start their own fresh generator, so the D1 sample does not depend on whether
other cells ran.

**Prediction.** Under $H_0$ any single $z$ is one draw from $\mathcal N(0,1)$: no specific value is predicted,
only that $|z| > 1.96$ happens with probability 0.05 and that $p$ is a draw from $\text{Uniform}(0,1)$.
""")

code(r"""
# D1. Phi via math.erf, the test statistic, and the two-sided p-value.
_erf_vec = np.vectorize(math.erf, otypes=[float])  # elementwise math.erf on arrays


def Phi(z):
    # Standard normal CDF: Phi(z) = (1 + erf(z / sqrt(2))) / 2
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + _erf_vec(z / math.sqrt(2.0)))


def z_statistic(X, mu0, sigma):
    # One z per row of an (R, n) matrix (or a single sample as shape (n,))
    X = np.atleast_2d(X)
    n = X.shape[1]
    return (X.mean(axis=1) - mu0) / (sigma / np.sqrt(n))


def p_value_two_sided(z):
    return 2.0 * (1.0 - Phi(np.abs(z)))


MU0, SIGMA_D, ALPHA, Z_CRIT = 10.0, 4.0, 0.05, 1.96

# Sanity checks of Phi against known values.
assert abs(Phi(0.0) - 0.5) < 1e-15
assert abs(Phi(1.96) - 0.9750021048517795) < 1e-12
assert abs(Phi(-1.0) + Phi(1.0) - 1.0) < 1e-15

rng = make_rng()                     # fresh default_rng(2026) for the single D1 sample
x_d1 = rng.normal(loc=10.0, scale=SIGMA_D, size=25)
z_d1 = z_statistic(x_d1, MU0, SIGMA_D)[0]
p_d1 = p_value_two_sided(z_d1)
print(f"n = 25, xbar = {x_d1.mean():.4f}, z = {z_d1:.4f}, p = {p_d1:.4f}, "
      f"decision: {'reject H0' if abs(z_d1) > Z_CRIT else 'fail to reject H0'}")
print(f"size of the rule |Z| > 1.96: {2 * (1 - Phi(Z_CRIT)):.8f}")
""")

md(r"""
## D2. Rejection rate under $H_0$

**Theory.** Each replication rejects with probability $\alpha = 0.05$ (size above), independently. The number
of rejections is $\text{Binomial}(R, \alpha)$, so the rejection proportion $\hat\alpha$ has mean $\alpha$ and
standard error

$$
\text{SE}_{\text{MC}} = \sqrt{\frac{\alpha(1-\alpha)}{R}} = \sqrt{\frac{0.05\times0.95}{2000}} = 0.00487 .
$$

**Prediction before simulating.** $\hat\alpha$ should fall in $0.05 \pm 2(0.00487) = [0.040, 0.060]$ for both
$n = 25$ and $n = 100$, about 95% of the time. $n$ should have no systematic effect: under $H_0$, $Z$ is exactly
standard normal at every $n$. The $p$-values should be close to $\text{Uniform}(0,1)$.
""")

code(r"""
# D2. R = 2000 samples under H0 for n in {25, 100}.
R_D = 2000
N_D = (25, 100)
SE_MC = math.sqrt(ALPHA * (1 - ALPHA) / R_D)

rng = make_rng()
rows, p_store = [], {}
for n in N_D:
    X = rng.normal(loc=MU0, scale=SIGMA_D, size=(R_D, n))
    assert X.shape == (R_D, n)
    z = z_statistic(X, MU0, SIGMA_D)
    reject = np.abs(z) > Z_CRIT
    p_store[n] = p_value_two_sided(z)
    assert np.array_equal(reject, p_store[n] < 2 * (1 - Phi(Z_CRIT)))  # |z|>1.96  <=>  p < size
    rows.append({"n": n, "mean z": z.mean(), "Var z (ddof=1)": z.var(ddof=1),
                 "rejections": int(reject.sum()), "rejection rate": reject.mean(),
                 "alpha": ALPHA, "SE_MC": SE_MC, "z = (rate - alpha)/SE_MC": (reject.mean() - ALPHA) / SE_MC,
                 "inside alpha +/- 2 SE": abs(reject.mean() - ALPHA) <= 2 * SE_MC})
table_d2 = pd.DataFrame(rows).set_index("n")
table_d2
""")

code(r"""
# D2. p-value distribution under H0: should be Uniform(0, 1) at both n.
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), sharey=True)
edges = np.linspace(0, 1, 21)
for ax, n in zip(axes, N_D):
    ax.hist(p_store[n], bins=edges, density=True, color="C0", alpha=0.6, label="simulated")
    ax.axhline(1.0, color="C3", lw=1.2, label="Uniform(0,1)")
    ax.axvspan(0, ALPHA, color="C3", alpha=0.12)
    ax.set_title(fr"$n={n}$: rate {np.mean(p_store[n] < ALPHA):.4f}", fontsize=7.5)
    ax.set_xlabel(r"$p$-value")
axes[0].set_ylabel("density")
axes[0].legend(frameon=False, fontsize=6, loc="lower left")
save_fig(fig, "D2_pvalues_under_H0")
plt.show()
""")

code(r"""
# D2 robustness check: extend the n = 25 experiment to R = 100 000 replications.
# Same seed and same row-major fill, so the first 2000 rows are exactly the D2 samples.
R_BIG = 100_000
rng = make_rng()
X_big = rng.normal(loc=MU0, scale=SIGMA_D, size=(R_BIG, 25))
reject_big = np.abs(z_statistic(X_big, MU0, SIGMA_D)) > Z_CRIT
assert reject_big[:R_D].mean() == table_d2.loc[25, "rejection rate"]  # first 2000 rows = D2 sample
se_big = math.sqrt(ALPHA * (1 - ALPHA) / R_BIG)
# Running rejection rate at increasing R (cumulative mean, no loop)
running = np.cumsum(reject_big) / np.arange(1, R_BIG + 1)
pd.DataFrame({"R": [2_000, 10_000, 50_000, 100_000],
              "rejection rate": running[[1_999, 9_999, 49_999, 99_999]],
              "SE_MC": [math.sqrt(ALPHA * (1 - ALPHA) / r) for r in (2_000, 10_000, 50_000, 100_000)]})
""")

md(r"""
**D2 analysis (prediction vs result).**

* $n = 100$: 102 rejections out of 2000, rate $0.0510$, $z = +0.21$. Inside the predicted band.
* $n = 25$: 77 rejections, rate $0.0385$, $z = -2.36$. This falls **outside** the predicted
  $\alpha \pm 2\,\text{SE}_{\text{MC}}$ band. The deviation is reported as observed, not adjusted.
  Three checks indicate Monte Carlo noise, not a defect of the test or the code:
  1. The 2000 $z$ values have mean $-0.004$ and variance $0.955$. The variance sits 1.4 standard errors
     ($\sqrt{2/1999} = 0.032$) below 1: this sample happens to be slightly concentrated, which is the same
     fluctuation that produced fewer than 100 tail events.
  2. The $p$-value histogram is flat apart from the first bin, which is the deficit itself.
  3. Extending the same seeded stream to $R = 100\,000$ (first 2000 rows identical to D2) gives rates
     $0.0499$ ($R=10^4$), $0.0494$ ($R=5\times10^4$), and $0.04982$ ($R=10^5$, $z = -0.26$ with
     $\text{SE} = 0.0007$). The early deficit washes out as $R$ grows, as expected of noise and not of a
     systematic error. The $n = 100$ run of the same code also agrees.
  Under correct code, $|z| > 2.36$ has probability $2(1-\Phi(2.36)) = 0.018$ for one run. With several
  comparisons made across this notebook, one such deviation is not surprising; a pre-registered
  "$\pm 2$ SE" band is expected to miss about 1 run in 20.
* **Why the proportion need not equal 0.05.** The rejection count is $\text{Binomial}(2000, 0.05)$: mean 100,
  SD $\sqrt{2000(0.05)(0.95)} = 9.7$. The size $\alpha$ is a long-run frequency over infinitely many repetitions;
  any finite $R$ gives a random estimate of it with error of order $\sqrt{\alpha(1-\alpha)/R}$. The critical value
  1.96 contributes only $0.05 - 0.04999579 = 4\times10^{-6}$, negligible next to $\text{SE}_{\text{MC}} = 0.0049$.
* $n$ has no systematic effect under $H_0$: the difference between $0.0385$ and $0.0510$ is sampling noise between
  two independent simulations, since $Z\sim\mathcal N(0,1)$ exactly at every $n$ for normal data.
""")

md(r"""
## D3. Rejection rate under $\mu = 11$ (power)

**Derivation.** Under $\mu$, $\bar X\sim\mathcal N(\mu,\sigma^2/n)$, so

$$
Z = \frac{\bar X-\mu_0}{\sigma/\sqrt n} = \underbrace{\frac{\bar X - \mu}{\sigma/\sqrt n}}_{\sim\,\mathcal N(0,1)}
+ \underbrace{\frac{(\mu-\mu_0)\sqrt n}{\sigma}}_{=\,\delta}
\;\sim\;\mathcal N(\delta, 1).
$$

$$
\pi(\mu) = P(Z>1.96) + P(Z<-1.96) = \bigl[1-\Phi(1.96-\delta)\bigr] + \Phi(-1.96-\delta).
$$

**Theoretical values** for $\mu = 11$ ($\mu - \mu_0 = 1 = \sigma/4$, standardised effect $d = 0.25$):

| $n$ | $\delta = \sqrt n/4$ | $\pi(11)$ | $\text{SE}_{\text{MC}} = \sqrt{\pi(1-\pi)/R}$ |
|---|---|---|---|
| 25 | 1.25 | 0.2395 | 0.0095 |
| 100 | 2.50 | 0.7054 | 0.0102 |

**Effect of $n$.** $\delta$ grows like $\sqrt n$, and $\pi$ is increasing in $|\delta|$, so power rises with $n$
toward 1 for any fixed $\mu\neq\mu_0$. Quadrupling $n$ doubles $\delta$. The lower-tail term $\Phi(-1.96-\delta)$
is negligible here ($6.6\times10^{-4}$ at $n=25$). The sample size for 80% power solves
$1.96 - \delta = -0.8416$, i.e. $n = \bigl((1.96+0.8416)\,\sigma/|\mu-\mu_0|\bigr)^2 = 125.6$, so $n = 126$.

**Prediction before simulating.** Rejection rates near $0.24$ ($n=25$) and $0.71$ ($n=100$), each within about
$\pm 0.02$ (two standard errors).
""")

code(r"""
# D3. Power at mu = 11: simulation vs pi(mu) = 1 - Phi(1.96 - delta) + Phi(-1.96 - delta).
MU_ALT = 11.0


def power_theory(mu, n, mu0=MU0, sigma=SIGMA_D, zc=Z_CRIT):
    delta = (np.asarray(mu, dtype=float) - mu0) * np.sqrt(n) / sigma
    return 1.0 - Phi(zc - delta) + Phi(-zc - delta)


rng = make_rng()
rows = []
for n in N_D:
    X = rng.normal(loc=MU_ALT, scale=SIGMA_D, size=(R_D, n))
    assert X.shape == (R_D, n)
    z = z_statistic(X, MU0, SIGMA_D)
    rate = np.mean(np.abs(z) > Z_CRIT)
    pw = float(power_theory(MU_ALT, n))
    se = math.sqrt(pw * (1 - pw) / R_D)
    rows.append({"n": n, "delta": (MU_ALT - MU0) * math.sqrt(n) / SIGMA_D,
                 "rejection rate (emp)": rate, "power (theory)": pw, "SE_MC": se,
                 "z = (emp - theory)/SE": (rate - pw) / se,
                 "fail-to-reject rate (emp)": 1 - rate,
                 "mean xbar among rejections": X.mean(axis=1)[np.abs(z) > Z_CRIT].mean()})
table_d3 = pd.DataFrame(rows).set_index("n")
n_80 = math.ceil(((1.96 + 0.8416) * SIGMA_D / (MU_ALT - MU0)) ** 2)
print(f"n for 80% power at mu = 11: {n_80}, power there = {float(power_theory(MU_ALT, n_80)):.4f}")
table_d3
""")

code(r"""
# D3. Power curves pi(mu) for n = 25 and 100, with the four simulated rates from D2/D3 (+/- 2 SE).
mu_grid = np.linspace(7, 13, 301)
fig, ax = plt.subplots(figsize=(COL_W, 2.4))
for n, color in zip(N_D, ("C0", "C1")):
    ax.plot(mu_grid, power_theory(mu_grid, n), color=color, lw=1.4, label=fr"theory $\pi(\mu)$, $n={n}$")
    pts_mu = np.array([MU0, MU_ALT])
    pts_rate = np.array([table_d2.loc[n, "rejection rate"], table_d3.loc[n, "rejection rate (emp)"]])
    pts_se = np.sqrt(pts_rate * (1 - pts_rate) / R_D)
    ax.errorbar(pts_mu, pts_rate, yerr=2 * pts_se, fmt="o", ms=3.5, color=color, capsize=2,
                label=fr"simulation $\pm2$SE, $n={n}$")
ax.axhline(ALPHA, color="0.4", lw=0.8, ls="--")
ax.text(7.1, ALPHA + 0.02, r"$\alpha=0.05$", fontsize=7, color="0.3")
ax.set_xlabel(r"true mean $\mu$ ($\mu_0=10$, $\sigma=4$)")
ax.set_ylabel(r"rejection probability")
ax.set_title(r"Power of the two-sided $Z$-test, $\alpha=0.05$")
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
save_fig(fig, "D3_power_curve")
plt.show()
""")

md(r"""
**D3 analysis (prediction vs result).**

* $n=25$: rejection rate $0.2360$ vs $\pi(11) = 0.2395$ ($z=-0.37$). $n=100$: $0.7155$ vs $0.7054$ ($z=+0.99$).
  Both inside the predicted $\pm 2$ SE band. In the power figure, three of the four simulated points (D2 and D3)
  cover the theoretical curve with their $\pm2$ SE bars; the exception is the $n=25$ point under $H_0$
  ($0.0385$), discussed in D2.
* *Effect of $n$.* The true effect is the same in both runs ($\mu-\mu_0 = 1$, i.e. $0.25\sigma$). Quadrupling $n$
  doubles $\delta$ from 1.25 to 2.5 and triples the power, from 0.24 to 0.71. At $n=25$ the test misses a real
  shift 76.4% of the time (type II error $\beta = 0.76$). Power 0.80 needs $n = 126$. The power curves also
  show the other side: for every $n$, $\pi(\mu_0) = \alpha$, and the curve steepens around $\mu_0$ as $n$ grows,
  so larger samples detect smaller shifts.
* *Effect sizes among significant results.* At $n=25$ the samples that reject have mean $\bar x = 12.02$, twice
  the true shift of 1. A rejection at $n=25$ requires $|\bar x - 10| > 1.96\cdot 0.8 = 1.57$, so conditioning on
  significance selects the samples that overestimate the effect. At $n=100$ the threshold is $0.78$ and the
  conditional mean is $11.20$, much closer to 11. Low-powered studies that report only significant results
  exaggerate effect sizes.
""")

md(r"""
## D4. Failing to reject vs proving $H_0$; statistical vs practical significance

**Failing to reject $H_0$ is not proof that $H_0$ is true.**

* The test controls $P(\text{reject}\mid H_0) = \alpha$. It gives no matching guarantee for
  $P(\text{fail to reject}\mid H_1)$: that probability is $1-\pi(\mu)$, which can be large.
* D3 shows this directly. $H_0$ is false ($\mu = 11$), yet at $n=25$, 76.4% of samples fail to reject. A
  non-rejection there mostly reflects low power, not a true $H_0$.
* The D1 sample makes it concrete: $z = -0.30$, $p = 0.76$. The 95% confidence interval
  $\bar x \pm 1.96\,\sigma/\sqrt n = 9.76 \pm 1.57 = [8.19, 11.33]$ contains $\mu = 10$ and also $\mu = 11$. The
  data are compatible with both, so they cannot single out $H_0$. The correct conclusion is "no evidence against
  $\mu = 10$ at this sample size", not "$\mu = 10$".
* $p = 0.76$ is also not $P(H_0 \text{ true} \mid \text{data})$. It is computed assuming $H_0$ holds; a probability
  for $H_0$ itself needs a prior, as in Problem A.

**Statistically significant is not the same as practically important.**

* Significance is a statement about $\delta = (\mu-\mu_0)\sqrt n/\sigma$, which mixes the effect size
  $d = (\mu-\mu_0)/\sigma$ with the sample size. In D3, $d = 0.25$ in both runs, yet the same effect is
  "significant" in 24% of samples at $n=25$ and 72% at $n=100$. Significance changed; the effect did not.
* With $n = 10\,000$, a shift of only $0.1$ ($d = 0.025$) gives $\delta = 2.5$, the same power (0.71) as the
  shift of 1 at $n = 100$. A tenfold smaller effect becomes equally "detectable".
* Whether $\mu = 11$ instead of 10 matters depends on the application. For a sensor whose tolerance is
  $\pm 2$ units, a shift of 1 is within spec even when the test rejects; for a dosing device with a tolerance
  of $\pm 0.5$, the same shift is a defect even when the test at $n=25$ fails to reject.
* Practical judgement therefore needs the effect estimate with its uncertainty (a confidence interval)
  and a domain threshold, not a $p$-value alone. The conditional mean of 12.02 among significant results at
  $n=25$ adds a warning: an estimate reported *because* it was significant overstates the effect.
""")

# =====================================================================
# Part E
# =====================================================================
md(r"""
---
# Problem E. Entropy, cross-entropy, and KL divergence

$X\sim P = \text{Bernoulli}(p)$, candidate model $Q_\theta = \text{Bernoulli}(\theta)$, $p,\theta\in(0,1)$.
All logarithms are natural (nats). Convention $0\ln 0 = 0$ (the limit $x\ln x\to0$ as $x\to0^+$).

## E1. Entropy of a Bernoulli variable

$$
H(p) = -\sum_{x\in\{0,1\}} P(x)\ln P(x) = -p\ln p - (1-p)\ln(1-p).
$$

**First derivative.**

$$
\frac{dH}{dp} = -\ln p - 1 + \ln(1-p) + 1 = \ln\frac{1-p}{p}.
$$

$\dfrac{dH}{dp} = 0 \iff \dfrac{1-p}{p} = 1 \iff p = \tfrac12$. The derivative is positive for $p<\tfrac12$ and
negative for $p>\tfrac12$.

**Second derivative test.**

$$
\frac{d^2H}{dp^2} = -\frac1p - \frac{1}{1-p} = -\frac{1}{p(1-p)} < 0 \quad \text{for all } p\in(0,1).
$$

$H$ is strictly concave, so $p = \tfrac12$ is the unique global maximiser, with
$H''(\tfrac12) = -4$ and

$$
H_{\max} = H(\tfrac12) = -\tfrac12\ln\tfrac12 - \tfrac12\ln\tfrac12 = \ln 2 \approx 0.693147 \text{ nats} \;(= 1 \text{ bit}).
$$

Interpretation: a fair coin is the least predictable binary outcome. $H$ is symmetric, $H(p) = H(1-p)$, and
tends to 0 at both ends, where the outcome is nearly certain.

**Prediction for the numerical check.** On the grid $p = 0.01, 0.02, \dots, 0.99$ (99 points, which contains
$0.5$ exactly), the argmax should be $0.50$ with value $0.693147$; the finite-difference slope should match
$\ln\frac{1-p}{p}$ and change sign at 0.5; the endpoints give $H(0.01) = H(0.99) \approx 0.056$.
""")

code(r"""
# E1. Bernoulli entropy on a 99-point grid, with analytic derivative checks.
def bernoulli_entropy(p):
    p = np.asarray(p, dtype=float)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


p_grid = np.round(np.linspace(0.01, 0.99, 99), 10)
assert p_grid.size == 99 and np.isclose(p_grid[49], 0.5)
H_grid = bernoulli_entropy(p_grid)
i_max = np.argmax(H_grid)

dH_num = np.gradient(H_grid, p_grid)            # central differences in the interior
dH_th = np.log((1 - p_grid) / p_grid)
d2H_th = -1.0 / (p_grid * (1 - p_grid))

pd.DataFrame({
    "quantity": ["argmax p on grid", "H at argmax", "ln 2", "|H_max - ln 2|",
                 "max |dH/dp numeric - ln((1-p)/p)| (interior)",
                 "max |dH/dp numeric - ln((1-p)/p)| on [0.1, 0.9]",
                 "dH/dp numeric at p = 0.49, 0.51",
                 "max d2H/dp2 on grid (must be < 0)",
                 "symmetry max |H(p) - H(1-p)|", "H(0.01)"],
    "value": [p_grid[i_max], H_grid[i_max], math.log(2), abs(H_grid[i_max] - math.log(2)),
              np.max(np.abs(dH_num[1:-1] - dH_th[1:-1])),
              np.max(np.abs(dH_num[9:90] - dH_th[9:90])),
              f"{dH_num[48]:+.5f}, {dH_num[50]:+.5f}",
              d2H_th.max(),
              np.max(np.abs(H_grid - H_grid[::-1])), H_grid[0]],
})
""")

code(r"""
# E1. Plot H(p).
fig, ax = plt.subplots(figsize=(COL_W, 2.3))
ax.plot(p_grid, H_grid, ".", ms=2.5, color="C0", label="grid values (99 points)")
p_fine = np.linspace(1e-4, 1 - 1e-4, 1000)
ax.plot(p_fine, bernoulli_entropy(p_fine), lw=1.0, color="C0", alpha=0.6, label=r"$H(p)$")
ax.axhline(math.log(2), color="C3", lw=0.8, ls="--")
ax.plot(0.5, math.log(2), "o", color="C3", ms=4, label=r"max at $p=0.5$: $H=\ln 2=0.6931$")
ax.set_xlabel(r"$p$")
ax.set_ylabel(r"$H(p)$ (nats)")
ax.set_title(r"Entropy of $\mathrm{Bernoulli}(p)$")
ax.set_ylim(0, 0.8)
ax.legend(frameon=False, loc="lower center", fontsize=6.5)
save_fig(fig, "E1_bernoulli_entropy")
plt.show()
""")

md(r"""
**E1 result (prediction vs result).** The grid argmax is $p = 0.50$ with $H = 0.693147 = \ln 2$ to machine
precision, as derived. The finite-difference slope changes sign between $0.49$ ($+0.040$) and $0.51$ ($-0.040$),
the sign pattern of $\ln\frac{1-p}{p}$. Its maximum deviation from the analytic derivative is $0.0017$ on
$[0.1, 0.9]$ and $0.045$ over the full interior; the larger value comes from the grid ends, where $H'''$ is large
and the $O(h^2)$ central-difference error grows (it is a property of the numerical derivative, not of the
formula). The analytic $H''$ is negative at every grid point, largest at $-4$ at $p=0.5$. $H(p) = H(1-p)$ holds
to $10^{-16}$, and $H(0.01) = 0.056$ as predicted.
""")

md(r"""
## E2. Cross-entropy, KL divergence, and MLE

### (a) Analytic minimisation

$$
H(P, Q_\theta) = -\sum_x P(x)\ln Q_\theta(x) = -p\ln\theta - (1-p)\ln(1-\theta),
$$

$$
D_{\mathrm{KL}}(P\,\|\,Q_\theta) = \sum_x P(x)\ln\frac{P(x)}{Q_\theta(x)}
= p\ln\frac{p}{\theta} + (1-p)\ln\frac{1-p}{1-\theta}
= H(P, Q_\theta) - H(P).
$$

$H(P)$ does not depend on $\theta$, so both objectives have the same minimiser.

$$
\frac{\partial}{\partial\theta}H(P,Q_\theta) = -\frac p\theta + \frac{1-p}{1-\theta}
= \frac{\theta - p}{\theta(1-\theta)} = 0 \iff \theta = p,
$$

$$
\frac{\partial^2}{\partial\theta^2}H(P,Q_\theta) = \frac{p}{\theta^2} + \frac{1-p}{(1-\theta)^2} > 0 .
$$

Strict convexity in $\theta$ makes $\theta^\ast = p = 0.7$ the unique global minimiser. At the minimum,
$D_{\mathrm{KL}} = 0$ and $H(P,Q_{\theta^\ast}) = H(P) = H(0.7) = 0.610864$ nats. The first derivative is negative
for $\theta<p$ and positive for $\theta>p$, which confirms the minimum without the second derivative.

**Connection to MLE.** For a sample $x_1,\dots,x_n$ with empirical distribution
$\hat P = \text{Bernoulli}(\bar x)$, the average negative log-likelihood is

$$
-\frac1n\ell(\theta) = -\frac1n\sum_{i=1}^n\bigl[x_i\ln\theta + (1-x_i)\ln(1-\theta)\bigr]
= -\bar x\ln\theta - (1-\bar x)\ln(1-\theta) = H(\hat P, Q_\theta).
$$

Minimising the empirical cross-entropy is therefore *the same optimisation* as maximising the likelihood, and
by (a) applied to $\hat P$ its minimiser is $\hat\theta = \bar x$: the MLE. It also minimises
$D_{\mathrm{KL}}(\hat P\,\|\,Q_\theta)$. By the law of large numbers $\bar x\to p$, so the MLE converges to the
minimiser $\theta^\ast = p$ of the population KL divergence.

**Local shape (Fisher information).** A second-order Taylor expansion of $D_{\mathrm{KL}}(P\|Q_\theta)$ at
$\theta = p$ (value 0, slope 0, curvature $\frac{1}{p(1-p)} = I(p)$, the Fisher information) gives

$$
D_{\mathrm{KL}}(P\,\|\,Q_\theta) \approx \frac{(\theta-p)^2}{2p(1-p)} .
$$

### (b) Prediction before simulating ($R = 2000$, $n = 50$, $p = 0.7$)

* $\hat\theta_r = \bar x_r$ takes values on the lattice $\{0, 0.02, \dots, 1\}$; mean $0.7$, SD
  $\sqrt{0.21/50} = 0.0648$. The average of 2000 MLEs should be within about $2\times 0.0648/\sqrt{2000} = 0.003$
  of $0.7$.
* Averaging the per-replication empirical cross-entropy over $r$ gives
  $\bar H(\theta) = -m\ln\theta - (1-m)\ln(1-\theta)$ with $m = \frac1R\sum_r\bar x_r$, so its argmin is **exactly**
  $m$ (up to grid resolution), not merely close to it. Each single replication's curve should be minimised at its
  own $\bar x_r$.
* *Train vs test loss.* Using the quadratic approximation and $\operatorname{Var}(\hat\theta) = p(1-p)/n$:
  * expected KL of the fitted model, $E[D_{\mathrm{KL}}(P\|Q_{\hat\theta})] \approx \frac{1}{2n} = 0.010$;
  * expected *true* cross-entropy of the fitted model, $E[H(P, Q_{\hat\theta})] \approx H(P) + \frac{1}{2n} = 0.6209$;
  * expected *in-sample* minimum, $E[H(\hat P, Q_{\hat\theta})] = E[H(\hat P)] \approx H(P) - \frac{1}{2n} = 0.6009$.

  The in-sample cross-entropy at the MLE should underestimate $H(P)$, and the out-of-sample value should exceed
  it, by about $0.01$ nats each.
""")

code(r"""
# E2(b). R x n Bernoulli(0.7) matrix, per-replication MLE, and empirical cross-entropy curves.
P_E, R_E, N_E = 0.7, 2000, 50


def cross_entropy_bern(p, theta):
    # H(Bern(p), Bern(theta)); broadcasts over p and theta
    return -(p * np.log(theta) + (1 - p) * np.log1p(-theta))


def kl_bern(p, q):
    # D_KL(Bern(p) || Bern(q)) for p, q in (0, 1)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


rng = make_rng()
X_E = (rng.random(size=(R_E, N_E)) < P_E).astype(float)
assert X_E.shape == (R_E, N_E)
theta_hat = X_E.mean(axis=1)                                    # MLE per replication, shape (R,)
assert 0 < theta_hat.min() and theta_hat.max() < 1              # keeps every log finite below

theta_grid = np.round(np.arange(0.001, 1.0, 0.001), 10)         # contains every lattice value k/50
CE_emp = cross_entropy_bern(theta_hat[:, None], theta_grid[None, :])  # (R, M) empirical CE curves
CE_avg = CE_emp.mean(axis=0)                                    # average empirical CE, shape (M,)
theta_argmin_avg = theta_grid[np.argmin(CE_avg)]
theta_argmin_each = theta_grid[np.argmin(CE_emp, axis=1)]       # per-replication argmin, shape (R,)

H_P = float(bernoulli_entropy(P_E))
train_ce = bernoulli_entropy(theta_hat)                          # H(P_hat, Q_theta_hat) = H(P_hat)
test_ce = cross_entropy_bern(P_E, theta_hat)                     # H(P, Q_theta_hat)
kl_fit = kl_bern(P_E, theta_hat)                                 # D_KL(P || Q_theta_hat)

summary_e2 = pd.DataFrame({
    "quantity": ["mean MLE (theta_hat)", "SD of MLE (ddof=1)", "SD theory sqrt(p(1-p)/n)",
                 "argmin of average empirical CE (grid)", "|argmin - mean MLE|",
                 "max |per-replication argmin - theta_hat_r|",
                 "H(P) = min of population CE", "mean in-sample CE at MLE", "theory H(P) - 1/(2n)",
                 "mean true CE of fitted model", "theory H(P) + 1/(2n)",
                 "mean KL(P || Q_theta_hat)", "theory 1/(2n)"],
    "value": [theta_hat.mean(), theta_hat.std(ddof=1), math.sqrt(P_E * (1 - P_E) / N_E),
              theta_argmin_avg, abs(theta_argmin_avg - theta_hat.mean()),
              np.max(np.abs(theta_argmin_each - theta_hat)),
              H_P, train_ce.mean(), H_P - 1 / (2 * N_E),
              test_ce.mean(), H_P + 1 / (2 * N_E),
              kl_fit.mean(), 1 / (2 * N_E)],
})
summary_e2
""")

code(r"""
# E2(b). Left: population KL(P || Q_theta) with its Fisher quadratic approximation.
#        Right: average empirical cross-entropy vs population cross-entropy, with the MLE histogram.
theta_plot = np.linspace(0.05, 0.95, 361)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(SPAN_W, 2.4))

ax1.plot(theta_plot, kl_bern(P_E, theta_plot), color="C0", lw=1.5, label=r"$D_{\mathrm{KL}}(P\,\|\,Q_\theta)$")
ax1.plot(theta_plot, (theta_plot - P_E) ** 2 / (2 * P_E * (1 - P_E)), color="C0", ls="--", lw=1.0, alpha=0.7,
         label=r"quadratic approx. $(\theta-p)^2/(2p(1-p))$")
ax1.axvline(P_E, color="C3", lw=0.8, ls=":")
ax1.plot(P_E, 0, "o", color="C3", ms=4, label=r"minimum at $\theta^*=p=0.7$, $D_{\mathrm{KL}}=0$")
ax1.set_xlabel(r"model parameter $\theta$")
ax1.set_ylabel(r"$D_{\mathrm{KL}}(P\,\|\,Q_\theta)$ (nats)")
ax1.set_title(r"Forward KL, $P=\mathrm{Bernoulli}(0.7)$")
ax1.set_ylim(0, 1.6)
ax1.legend(frameon=False, fontsize=6.2, loc="upper center")

LO, HI = 0.5, 0.9
mask = (theta_grid >= LO) & (theta_grid <= HI)
for k, r in enumerate(np.argsort(theta_hat)[[100, 700, 1300, 1900]]):  # four single replications
    ax2.plot(theta_grid[mask], CE_emp[r, mask], color="0.6", lw=0.6,
             label=r"single replications $H(\hat P_r,Q_\theta)$" if k == 0 else None)
    ax2.plot(theta_hat[r], CE_emp[r, np.argmin(CE_emp[r])], "|", color="0.4", ms=6)
ax2.plot(theta_grid[mask], CE_avg[mask], color="C1", lw=1.6,
         label=r"average empirical CE $\bar H(\theta)$, $R=2000$")
zoom = np.linspace(LO, HI, 200)
ax2.plot(zoom, cross_entropy_bern(P_E, zoom), color="0.2", ls="--", lw=1.0,
         label=r"population CE $H(P,Q_\theta)$")
ax2.axvline(theta_argmin_avg, color="C1", lw=0.8, ls=":",
            label=fr"argmin of $\bar H$ $={theta_argmin_avg:.3f}$ (mean MLE {theta_hat.mean():.4f})")
ax2b = ax2.twinx()
ax2b.hist(theta_hat, bins=(np.arange(0, 52) - 0.5) / 50, color="C0", alpha=0.25)
ax2b.set_ylabel(r"count of $\hat\theta_r$", fontsize=7)
ax2b.set_ylim(0, 1200)
ax2b.grid(False)
ax2.set_xlabel(r"model parameter $\theta$")
ax2.set_ylabel("cross-entropy (nats)")
ax2.set_title(r"Empirical CE near the minimum, MLEs $\hat\theta_r=\bar x_r$ ($n=50$)")
ax2.set_ylim(0.5, 0.95)
ax2.set_xlim(LO, HI)
ax2.legend(frameon=False, fontsize=6.0, loc="upper center")
save_fig(fig, "E2_kl_and_cross_entropy")
plt.show()
""")

md(r"""
**E2(b) analysis (prediction vs result).**

* *MLE.* The 2000 MLEs average $0.7010$, $0.7$ standard errors from $p = 0.7$. Their SD is $0.0669$ against the
  theoretical $0.0648$, $3.2\%$ high; with standard error about $0.0648/\sqrt{2\cdot1999} = 0.0010$ this is a
  $2.0\sigma$ fluctuation, reported as observed.
* *Minimiser of the average empirical cross-entropy.* The grid argmin is $0.701$, equal to the mean MLE
  $0.70101$ to the grid resolution $0.001$, and within $0.001$ of $p = 0.7$. This is exact algebra, not
  approximation: $\bar H(\theta) = H(\text{Bernoulli}(m), Q_\theta)$ with $m$ the mean of the $\bar x_r$, so
  E2(a) puts its minimum at $m$. Every one of the 2000 single-replication curves has its grid argmin exactly at
  its own $\bar x_r$ (maximum deviation 0), which verifies "MLE = minimiser of empirical cross-entropy"
  replication by replication. The right panel shows four such curves, each with its minimum (tick) at a different
  $\bar x_r$, while their average tracks the population curve $H(P, Q_\theta)$.
* *Shape of the KL curve.* $D_{\mathrm{KL}}(P\|Q_\theta)$ is 0 only at $\theta = 0.7$ and convex. Near the
  minimum it follows $(\theta-p)^2/(2p(1-p))$; away from it the curve is asymmetric and rises faster as
  $\theta\to 0$ ($1.51$ at $\theta = 0.05$ vs $1.00$ for the quadratic), because a model that assigns small
  probability to the frequent outcome $X = 1$ pays $-\ln\theta$ on 70% of observations.
* *Train vs test cross-entropy.* The in-sample value at the MLE averages $0.5992$ (predicted $0.6009$), below
  $H(P) = 0.6109$; the true cross-entropy of the fitted model averages $0.6221$ (predicted $0.6209$), above it;
  the mean KL of the fitted model is $0.0113$ (predicted $0.0100$). The three excesses over prediction share one
  cause: the MLE variance in this run is $(0.0669/0.0648)^2 = 1.065$ times its theoretical value, and the
  second-order predictions scale with that variance ($1.065\times0.0100 = 0.0107$); the remaining gap is the
  cubic and higher terms of the asymmetric KL curve. The train/test gap, $0.6221-0.5992 = 0.023$, is close to
  $1/n = 0.02$, the one-parameter case of the optimism that AIC corrects for. Fitting by minimising empirical
  cross-entropy makes the training loss an optimistic estimate of the loss on new data.
""")

md(r"""
## E3. "KL divergence is a valid distance metric just like Euclidean distance"

**Reject.** A metric $d$ must satisfy (i) $d(P,Q)\ge 0$, (ii) $d(P,Q) = 0 \iff P = Q$, (iii) symmetry
$d(P,Q) = d(Q,P)$, (iv) the triangle inequality $d(P,R)\le d(P,Q) + d(Q,R)$. The premise of the statement
covers (i) and (ii) only.

*Proof of (i) and (ii) (Gibbs' inequality).* $\ln$ is strictly concave, so by Jensen's inequality

$$
-D_{\mathrm{KL}}(P\|Q) = \sum_x P(x)\ln\frac{Q(x)}{P(x)} \le \ln\sum_x P(x)\frac{Q(x)}{P(x)} = \ln\sum_x Q(x) \le \ln 1 = 0,
$$

with equality iff $Q(x)/P(x)$ is constant on the support of $P$, i.e. $P = Q$.

*Symmetry fails.* For $P = \text{Bernoulli}(0.7)$, $Q = \text{Bernoulli}(0.2)$:

$$
D_{\mathrm{KL}}(P\|Q) = 0.7\ln\frac{0.7}{0.2} + 0.3\ln\frac{0.3}{0.8} = 0.8769 - 0.2942 = 0.5827 \text{ nats},
$$

$$
D_{\mathrm{KL}}(Q\|P) = 0.2\ln\frac{0.2}{0.7} + 0.8\ln\frac{0.8}{0.3} = -0.2506 + 0.7847 = 0.5341 \text{ nats}.
$$

*Triangle inequality fails.* Insert $M = \text{Bernoulli}(0.45)$ between them:
$D_{\mathrm{KL}}(P\|M) + D_{\mathrm{KL}}(M\|Q) = 0.1274 + 0.1588 = 0.2863 < 0.5827 = D_{\mathrm{KL}}(P\|Q)$.
The "direct route" is longer than the detour, which a distance cannot allow.

**Prediction.** The code should reproduce these four numbers, and the Euclidean distance between the probability
vectors $(0.7, 0.3)$ and $(0.2, 0.8)$ should be $\sqrt{0.5^2+0.5^2} = 0.7071$ in both directions.
""")

code(r"""
# E3. Asymmetry and triangle-inequality check for KL, against the Euclidean distance.
def euclid(p, q):
    return float(np.linalg.norm(np.array([p, 1 - p]) - np.array([q, 1 - q])))


p_P, p_Q, p_M = 0.7, 0.2, 0.45
pd.DataFrame({
    "quantity": ["KL(P||Q)", "KL(Q||P)", "KL(P||Q) - KL(Q||P)",
                 "KL(P||M) + KL(M||Q)", "triangle holds for KL?",
                 "Euclid(P,Q)", "Euclid(Q,P)", "Euclid(P,M) + Euclid(M,Q)"],
    "value": [kl_bern(p_P, p_Q), kl_bern(p_Q, p_P), kl_bern(p_P, p_Q) - kl_bern(p_Q, p_P),
              kl_bern(p_P, p_M) + kl_bern(p_M, p_Q),
              kl_bern(p_P, p_Q) <= kl_bern(p_P, p_M) + kl_bern(p_M, p_Q),
              euclid(p_P, p_Q), euclid(p_Q, p_P), euclid(p_P, p_M) + euclid(p_M, p_Q)],
})
""")

md(r"""
**E3 interpretation.** The table reproduces the derivation: $D_{\mathrm{KL}}(P\|Q) = 0.5827$ and
$D_{\mathrm{KL}}(Q\|P) = 0.5341$, differing by $0.0486$ nats, while the Euclidean distance is $0.7071$ in both
directions. For the triangle check, KL gives $0.2863 < 0.5827$ (violated); Euclidean distance gives
$0.7071 = 0.7071$ (holds, with equality because $M$ lies on the segment from $P$ to $Q$).

* *Why it is asymmetric.* $D_{\mathrm{KL}}(P\|Q) = E_P[\ln P/Q]$ averages the log-ratio under the first
  argument. Swapping the arguments changes both the weights and the sign pattern of the log-ratios, so nothing
  forces equality. In ML the two directions behave differently: MLE minimises the forward divergence
  $D_{\mathrm{KL}}(P\|Q_\theta)$ (E2), which penalises a model that puts low probability where data occur;
  variational inference minimises the reverse direction, which penalises a model that puts mass where $P$ has little.
* *Why the triangle inequality fails.* Locally, $D_{\mathrm{KL}}$ behaves like a **squared** distance,
  $(\theta-p)^2/(2p(1-p))$ (E2). Squared Euclidean distance also violates the triangle inequality: for points
  $0, \tfrac12, 1$ on a line, $\tfrac14+\tfrac14 < 1$. Splitting a path into steps makes the sum of squared steps
  smaller than the squared total, which is what happened with $M$.
* *What KL is.* KL is a **divergence**: non-negative, zero only at $P = Q$, and useful for comparing a model to a
  fixed reference. It can be infinite when $Q(x) = 0$ but $P(x) > 0$. When a true metric between distributions is
  needed, symmetric constructions exist, for example the square root of the Jensen-Shannon divergence.
""")

# =====================================================================
# Final summary
# =====================================================================
md(r"""
---
# Summary of key results

Every value below is read from variables computed above, not typed in.
""")

code(r"""
summary = pd.DataFrame([
    ("A1", "P(D|A)", 0.19507, float(p_D_given_A)),
    ("A4", "P(D|A1,A2), conditional independence", 0.74213, float(post_two_lr)),
    ("B2", "Var(xbar), n=30, normal", SIGMA_B**2 / 30, xbar_norm[30].var(ddof=1)),
    ("B3", "skewness of xbar, n=100, Bernoulli(0.1)", 0.8 / (0.3 * 10), skewness_g(xbar_bern[100])),
    ("C3", "MSE MAP, P1, n=5", table_c3.loc[(5, "P1 (m0=0)", "MAP"), "MSE (theory)"],
     table_c3.loc[(5, "P1 (m0=0)", "MAP"), "MSE (emp)"]),
    ("C3", "MSE MAP, P2, n=5", table_c3.loc[(5, "P2 (m0=5)", "MAP"), "MSE (theory)"],
     table_c3.loc[(5, "P2 (m0=5)", "MAP"), "MSE (emp)"]),
    ("D2", "rejection rate under H0, n=25", ALPHA, table_d2.loc[25, "rejection rate"]),
    ("D2", "rejection rate under H0, n=100", ALPHA, table_d2.loc[100, "rejection rate"]),
    ("D3", "power at mu=11, n=25", table_d3.loc[25, "power (theory)"], table_d3.loc[25, "rejection rate (emp)"]),
    ("D3", "power at mu=11, n=100", table_d3.loc[100, "power (theory)"], table_d3.loc[100, "rejection rate (emp)"]),
    ("E1", "argmax H(p)", 0.5, float(p_grid[i_max])),
    ("E2", "argmin average empirical CE", P_E, float(theta_argmin_avg)),
    ("E2", "mean MLE theta_hat", P_E, float(theta_hat.mean())),
    ("E3", "KL(P||Q), P=Bern(0.7), Q=Bern(0.2)", 0.58269, float(kl_bern(p_P, p_Q))),
    ("E3", "KL(Q||P)", 0.53411, float(kl_bern(p_Q, p_P))),
], columns=["part", "quantity", "theory", "simulation / numeric"])
summary
""")

code(r"""
# Reproducibility record: library versions and the figure files written by this run.
print("python", sys.version.split()[0], "| numpy", np.__version__, "| matplotlib", matplotlib.__version__,
      "| pandas", pd.__version__, "| seed", SEED)
for f in sorted(FIG_DIR.glob("*.png")):
    print(f)
assert_no_banned_libraries()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = ROOT / "notebook.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
