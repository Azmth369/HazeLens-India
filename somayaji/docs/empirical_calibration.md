# v0.5 — Three-way empirical calibration and uncertainty
The empirical dataset remains empty. This release supplies calibration/evaluation
software and does not publish coefficients as calibrated to Indian conditions.

Split observed data by weather episode and UTC date into fit, interval calibration,
and untouched test partitions. Calibration episodes are explicitly selected from
the v0.2 train split; no fit/test overlap permitted. Fit nonnegative coefficients
on fit only. Use max absolute extinction residual per calibration episode as
the split-conformal score. Select order statistic ceil((n+1)*coverage); refuse
finite intervals when there are too few independent calibration groups.
A test episode counts as covered only if every usable record lies in the interval.
The range is conditional on sufficiently exchangeable future episodes; regional
and temporal drift, instrumental uncertainty and spatial mismatch can invalidate
coverage. This is not a confidence interval for a photograph or for parameters.
For extinction lower bound zero, report unbounded upper MOR as null.

Prespecify minimum episode counts, maximum extinction and MOR MAE, minimum
empirical episode coverage and rationale before evaluation. Include unchanged
v0.2 aerosol prior as baseline and a conservative feature-range extrapolation
check. Synthetic data can never pass the observed-data optical gate. The optical
gate is not scientific validation or a product release authorization. In actual
research keep later dates reserved beyond this test, independently verify
ground measurements/rights, expand samples and document selection bias.
