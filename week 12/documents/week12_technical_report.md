# Week 12 technical record

## Scope

15 targets, ARX only, same-cluster peer CNA features. No new target cohort, no pooled peer labels, no MLP/SARIMAX extension, no Bayesian posterior or competition analysis. The competition remains separate and awaits the advisor's instructions/data.

## Protocol and freeze

Protocol UTC: 2026-10-17T10:57:20.283841+00:00. Point freeze UTC: 2026-10-17T10:58:04.624185+00:00. Git commit: `7698b9706a0278d0292951957bc0f42d7759af0a`. Dirty worktree: `True`. Original method hashes, data hashes, selected features/peers, seeds and all 30 model hashes are retained. The later folder move has its own before/after record in `.project-layout/migration.json`; those layout edits do not replace the original freeze. No automatic git commit is made. This is retrospective, not confirmatory. Earlier Week 11 files are protected by a complete hash inventory, including its later editorial copies.

## Why clustering was rebuilt

The old 2024 matrix uses Jul-Sep, with weights 0.25/0.10/0.65 and DTW window14. Its facility universe checked Q4 availability; its selected K20 used Q4 RMSE. Neither choice is reused. The new fixed K25 is the earlier code's default, not a Q4-optimized setting. New clustering uses Jan-Jun complete finite nonnegative CNA histories, positive census implied by valid CNA rates, at most1% zeros, and nonzero training standard deviation. All 686 qualifying training facilities are clustered. Complete Jan-Sep availability then permits 680 of these as sources. Q4 never determines eligibility or replacement. The original July-September K25 membership is retained for audit only; cluster numbers across different partitions are not stable identities.

DTW uses absolute standardized-point cost and dynamic programming with |a-b|<=14. Correlation distance is clipped to[0,2]. Each distance component is min-max normalized over the upper off-diagonal triangle; a constant component becomes zero. Complete linkage on the weighted distance gives25 clusters. Eligible peers are sorted by(distance,facilityID), excluding the target. Only the first two are candidates.

## Matched local control

Local target columns and Ridge alpha come from the prior CNA-only ARX Q3 selections. StandardScaler and outcome mean/population-standard-deviation are learned on the current fitting fold; no medians are needed because development CNA histories are complete. The new Local training/validation and all 90-origin H1-H3 Q4 forecasts reproduce the existing baseline within1e-8. Each target's alpha and target columns remain fixed when adding peers. Coefficients/scalers are refit, so peer effects are a model-comparison result, not a causal effect. The four sharing candidates are k1/k2 times lag1/lag1+mean7; ties within1e-12 retain the earlier, smaller candidate. The forced-sharing primary method does not silently fall back to Local. The secondary validation gate selects sharing only for lower Q3 H1 MAE.

## Dates and predictions

168 training targets Jan15-Jun30,92 validation targets Jul1-Sep30,260 refit targets Jan15-Sep30. Origins Sep30-Dec28 each yield H1-H3. Primary evaluation restricts every horizon to common targets Oct3-Dec29 (88 days); all 90 complete paths remain saved. During a path, target CNA predictions recurse and unknown peer CNA remains at its last observed origin value; rolling means are recalculated. Between origins, real histories update, parameters stay fixed. Target actuals are never clipped; predictions have a zero lower bound. Any missing Q4 peer rate is causally forward-filled without selecting replacement peers.

## Intervals and limits

Separate absolute-residual quantiles per target/method/horizon from29 Oct3-31 target errors. Ranks24/27/29 for80/90/95%. AssessmentNov3-Dec29,57 days per horizon, has earliest H3 originOct31; no calibration outcome lies after an assessed origin. Bounds[max(0,point-q),point+q]. MIS=width+2/alpha(lower-y)when y<lower+2/alpha(y-upper)when y>upper. These residual intervals mix error sources and do not separately identify parameter uncertainty. Dependent/drifting data and small calibration samples prevent an automatic coverage guarantee.

## Reporting choices

Peer illustration: largest Q3 gain, target105886. Point cases: largest and smallest Q4 H1 gain, not best model families. Interval-band target: same as the largest H1 loss case, not selected on interval coverage. Cases never change peers/settings. Both models use the same target dates and information timing. Size and cluster subgroup summaries are descriptive; only15 targets and11 represented clusters. All figures are embedded in standalone HTML; main report has no cross-file links. Equations render as embedded vector SVG, with editable LaTeX kept in Markdown. Build/report/validation commands never retune point models.

## Review additions and delivery checks

The original fits, selections, predictions, calibration quantiles and numerical metrics stay unchanged. New diagnostics count the Q3 gate decisions against Q4 H1 outcomes: 2 sharing decisions help, 7 hurt; among the 6 local decisions, sharing would help 4 and hurt 2. The tiny average gate gain is not evidence that it usually picks the better option. The input example for 106055 adds only peer 105237's latest CNA value to 14 target lags, with the same Ridge penalty of 100. New 90% interval figures show every target at H1, H2 and H3. These additions do not identify the cause of generalization differences.

`validation_checks.json` remains the original modelling audit. `review_validation_checks.json` checks the current report and replays the saved science; it does not overwrite the original audit. `delivery_manifest.json` lists current package paths and actual hashes. `verify_week12_delivery.py` checks the unpacked package, the original locks and the explicit migration chain. The delivery includes the migration record, raw CSVs and the earlier outputs needed by Week 12, rather than assuming that the recipient has them. These package dependencies are not new research outcomes. The original archive ZIPs remain separate historical snapshots.
