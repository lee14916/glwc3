# run001: Vacuum subtraction and loop-noise cancellation

- B64; $N_{\mathrm{conf}}=725$, stout $n_s=10$, $t_s/a=16$, $t_{\mathrm{ins}}/a=8$. Use 55,073 distinct, traceless, direction-averaged $C_3$ cases; remove algebraic zeros/proportional copies, retain noisy ground-state-null cases.
- $\sigma$ denotes the error of ensemble-mean $C_3$; $R=\sigma_{\mathrm{Re}}/\sigma_{\mathrm{Im}}$. Matched/nested configuration jackknife retains covariance, including cross-case correlations for means.
- Counterterms retain the existing separate cubic projections of $C_2$ and loop fields.

## Prescriptions

- **Before:** $\overline C_3$. **Uniform / source time:** $\overline C_3-\overline C_2\,\overline L_{\mathrm{uni/src}}$. Bars denote ensemble means; $C_2$ uses $\mathbf p'$ and the same projector.
- **Uniform time:** retain spatial source phases, average all 128 times equally. **Source time:** use the 349 recorded sources, $t_{0,s}\pm8$, and $e^{\pm i\mathbf q\cdot\mathbf x_s}$; no fitted weights.
- **Source + forward/backward:** subtract $\frac12(\overline C_{2,+}\overline L_{\mathrm{src},+}+\overline C_{2,-}^{\mathrm{PT}}\overline L_{\mathrm{src},-})$. The combined prescriptions average branches before multiplication.
- Rebuild products inside each resample. Matching can cancel sampled loop noise even when its expected mean is zero; reduction depends on covariance.

## Zero transfer: momentum dependence and the common noise baseline

[Absolute and commonly normalized errors, excess real variance, and the real/imaginary ratio versus sink boost](error_study/vacuum_error_steps.pdf)

- Each point is a cubic momentum orbit; horizontal offsets separate overlaps. This is a **boost scan at $\mathbf q=0$, with $Q^2=0$ throughout**.
- The common Re/Im scale shows the real error **approaching the imaginary baseline**. Imaginary errors from all prescriptions overlap at this scale.
- From $|\mathbf n_{p'}|^2=0$ to 16, raw $\sigma_{\mathrm{Im}}$ falls to **0.1188(47)** of its rest value, while $\sigma_{\mathrm{Im}}/|\langle C_2\rangle|$ grows **7.28(30)-fold**. This common normalization is diagnostic, not a full matrix-element-ratio error.
- The normalized excess variance is roughly boost-independent within uncertainties. The growing normalized baseline can therefore give $R\to1$ without the excess vanishing.
- At rest, $R=3.28(12)\to1.279(48)\to1.110(43)$ for before, uniform, and source time. Source-time matching removes approximately **63%** of the excess real variance left after uniform subtraction.
- Extra real-error reduction from time matching falls from **13.2(17)%** at rest to **0.81(32)%** at $|\mathbf n_{p'}|^2=16$. Across all zero-transfer $\Gamma_0$ diagonal cases, total real-error reduction has median **36.8%**, maximum **67.5%**.
- This variance budget does not establish independent microscopic noise components.

## Real/imaginary balance at zero and nonzero transfer

[Percentage of cases in fixed-width real/imaginary error-ratio bins, for zero and nonzero transfer](error_study/vacuum_ratio_groups.pdf)

- Each panel includes all EMT components. Heights are **percentages of cases per bin**; each histogram sums to **100%**. Bin widths are **0.04 at zero transfer** and **0.005 at nonzero transfer**; the reference uses the corresponding bin probabilities.
- At zero transfer, subtraction removes the large $\Gamma_0$ tail. At nonzero transfer, uniform-time subtraction barely changes the distribution; source-time matching narrows it substantially. The main affected quadrature is Im for $T^{ti}$ and Re otherwise.
- Zero-mean-loop $\Gamma_0$ cases: dominant-quadrature reduction has median **0.63%**, 95th percentile **10.6%**, maximum **21.5%**. Example: $\Gamma_0,T^{tx}$, $\mathbf p'=0$, $\mathbf n_q=(1,2,3)$ gives **21.5(17)%** imaginary-error reduction and $R:0.786(29)\to1.002(35)$.
- Nonzero-transfer sector shifts are roughly halved; residual $\Gamma_0$ shifts remain statistically resolved: approximately **+2--4%** for $T^{tt},T^{ii},T^{ij}$ and **-2%** for $T^{ti}$.
- Polarized error changes stay below **0.05%**. Their observed ratio spread, approximately **3.77%**, is close to the predetermined **3.72%** reference width; near-unit aggregate behavior does not remove the separately observed small-source-momentum structure.

### Predetermined reference: no calibration to the data

- Assume independent Gaussian Re/Im fluctuations with **equal true variances**, on **725 independent configurations**. The correlator means need not be equal. The 349 sources are not treated as additional independent configurations.
- Squared error estimates follow scaled chi-square distributions in this sampling model. With $\nu=N_{\mathrm{conf}}-1=724$, $R^2\sim F_{\nu,\nu}$; the plotted reference uses its exact probability in each histogram bin. See [NIST](https://www.itl.nist.gov/div898/handbook/eda/section3/eda358.htm) and the [F-ratio definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f.html).
- For large $N_{\mathrm{conf}}$, $\delta\widehat{\sigma}/\widehat{\sigma}\simeq1/\sqrt{2\nu}=2.63\%$. Propagating two independent errors gives $\delta R\simeq1/\sqrt{\nu}=3.72\%$: an approximately Gaussian ratio centered near one.
- Neither the reference center nor its width is fitted. Equal errors alone do not fix the distribution; Gaussianity and independence are additional benchmark assumptions, not assumptions in the jackknife.

## Departures remaining after subtraction

[Post-subtraction tails, sector offsets, configuration-split stability, and the surviving low-source-momentum region](error_study/vacuum_residuals.pdf)

- Mean panels subtract the fixed reference mean for each cohort size: **1.00069** for 725 configurations. Error bars retain cross-case covariance through configuration jackknife.
- At nonzero transfer, **471** $\Gamma_0$ cases have $|R-1|>0.1$, versus **112** expected from the benchmark. For $\Gamma_k$, it is **328 versus 301**: the largest polarized excursions alone do not establish an abnormal tail. Cases share configurations; these expected counts are not binomial significance tests.
- The largest post-subtraction $\Gamma_0$ ratio is **1.206(48)**, for $T^{zz}$, $\mathbf n_{p'}=(0,2,0)$, $\mathbf n_q=(0,0,1)$. The benchmark predicts only **0.0036** such one-sided exceedances among 14,848 cases. This challenges the benchmark but does not identify a unique noise mechanism.
- For $\Gamma_k$, nonzero transfer and source $\mathbf p=0$, **$R=1.0206(33)$** over 132 cases, unchanged by subtraction at this precision. The offset stays positive in both configuration halves. These cases are only **0.33%** of the polarized nonzero-transfer sample, so their mean shift is nearly invisible in the aggregate histogram.
- The momentum map locates another candidate region at small sink/moderate transfer: $|\mathbf n_{p'}|^2=0$--4, $|\mathbf n_q|^2=5$--10. Its mean exceeds the exchanged region by **1.68(57) percentage points**.
- The map is exploratory; splitting the same ensemble checks stability, not independent confirmation. Bulk histogram agreement does not imply that every conditional region is described by the reference or explained by this subtraction.

## Limits

- Extra forward/backward matching changes any error by at most **0.041%**; its curves overlap source-time subtraction at this scale. Splitting $N_1/N_2$ commutes with averaging because their sources coincide.
- Individual errors can increase by **0.75%**; subtraction also changes finite-sample central estimates. Source-count matching is not a covariance-optimized prescription.
- Subtractable loop noise explains much of the imbalance, but **$R=1$ remains an approximation**.

## Midpoint error parametrization

- Fit the real-part `avgmore` errors using their own jackknife uncertainties and the fixed measured direction-averaging factor $F_{\rm meas}$.
- Write $\widehat\sigma_{\rm avgmore}=F_{\rm meas}\,A\,e^X$. The index $\mu\nu$ distinguishes diagonal and off-diagonal EMT, and $\Gamma$ distinguishes $\Gamma_0$ and $\Gamma_k$.

| Free parameters | $A$ | $X$ | Fitted values $A$, $\boldsymbol\lambda$ | Reduced $\chi^2$ |
|---:|---|---|---|---:|
| 0 | $0$ | $0$ | — | 1434.216 |
| 1 | $A_0$ | $0$ | $0.559$ | 114.092 |
| 2 | $A_0$ | $-\lambda_{p'}\mathbf p'^2$ | $1.22,\quad(1.21,0,0)$ | 19.755 |
| 3 | $A_{\mu\nu}$ | $-\lambda_{p'}\mathbf p'^2$ | $(1.14,1.41),\quad(1.21,0,0)$ | 4.857 |
| 5 | $A_{\Gamma,\mu\nu}$ | $-\lambda_{p'}\mathbf p'^2$ | $(1.23,1.53,1.11,1.38),\quad(1.22,0,0)$ | 2.053 |
| 6 | $A_{\Gamma,\mu\nu}$ | $-\lambda_{p'}\mathbf p'^2-\lambda_q\mathbf q^2$ | $(1.31,1.62,1.18,1.46),\quad(1.22,0.106,0)$ | 1.152 |
| 7 | $A_{\Gamma,\mu\nu}$ | $-\lambda_{p'}\mathbf p'^2-\lambda_q\mathbf q^2-\lambda_p\mathbf p^2$ | $(1.31,1.62,1.18,1.46),\quad(1.21,0.0972,0.00845)$ | 1.111 |

- $A$ is in units of $10^{-12}$ in the stored correlator normalization, with off-diagonal before diagonal and $\Gamma_0$ before $\Gamma_k$. The slope tuple is $\boldsymbol\lambda=(\lambda_{p'},\lambda_q,\lambda_p)$ in $\mathrm{GeV}^{-2}$.
- Full-model formal $1\sigma$ errors from the diagonal fit are $0.00048$–$0.00080$ for $A$ in the table's units and $(0.00051,0.00050,0.00018)\,\mathrm{GeV}^{-2}$ for $\boldsymbol\lambda$.
- Read from simplest to most complex along the backward-elimination path. Each row refits all free coefficients, and the momentum slopes are shared across all sectors.
- The sink slope and the diagonal/off-diagonal split give the largest gains in the shape. The source slope changes reduced $\chi^2$ from $1.152$ to $1.111$.
