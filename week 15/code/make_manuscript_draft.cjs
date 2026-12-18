// Build the initial draft of the IISE 2027 manuscript (Word).
// Usage: NODE_PATH=<dir with docx installed> node make_manuscript_draft.cjs <out.docx>
const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, ImageRun,
} = require('docx');
const path = require('path');
const FIGDIR = path.join(__dirname, '..', 'visualizations', 'figures');

const FONT = 'Times New Roman';

const p = (text, opts = {}) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 22, ...opts.run })],
  spacing: { after: 120 }, alignment: opts.align || AlignmentType.JUSTIFIED, ...opts.para,
});
const note = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 20, italics: true, color: '595959' })],
  spacing: { before: 60, after: 120 },
});
const h1 = (text) => new Paragraph({ text, heading: HeadingLevel.HEADING_1 });
const h2 = (text) => new Paragraph({ text, heading: HeadingLevel.HEADING_2 });
const bullet = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 22 })], numbering: { reference: 'bullets', level: 0 },
  spacing: { after: 60 },
});

function table(header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, bold, fill) => new TableCell({
    width: { size: 0, type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 80, right: 80 },
    shading: fill ? { type: ShadingType.CLEAR, color: 'auto', fill } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 18, bold })] })],
  });
  const mk = (cells, bold, fill) => new TableRow({
    children: cells.map((t, i) => {
      const c = cell(t, bold, fill);
      c.options = c.options || {};
      return new TableCell({
        width: { size: widths[i], type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 80, right: 80 },
        shading: fill ? { type: ShadingType.CLEAR, color: 'auto', fill } : undefined,
        children: [new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 18, bold })] })],
      });
    }),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [mk(header, true), ...rows.map((r) => mk(r, false))],
  });
}

const ABSTRACT = [
  `Certified nursing assistants (CNAs) provide a substantial share of direct care in nursing homes (NHs) and constitute a major workforce component. Reliable short-term forecasts of CNA staffing intensity can support workforce planning, staffing quality monitoring, and identification of potential staffing shortfalls. However, forecasting is challenging due to temporal variations in staffing patterns, facility heterogeneity, and the interplay between predictive model selection and data representation and sharing strategies.`,
  `This study develops a comprehensive end-to-end machine learning pipeline for CNA staffing intensity forecasting and systematically evaluates predictive analytics strategies. Using daily CMS Payroll-Based Journal data from eligible Florida NHs, we forecast CNA minutes per resident-day across short-term horizons. The pipeline integrates data quality screening, preprocessing, feature engineering, model development, hyperparameter optimization, and temporal validation. The study investigates statistical-based, tree-based, and neural network-based models, along with alternative facility-specific and cross-facility data-sharing strategies, feature engineering and historical data representations, and forecasting configurations encompassing varying prediction horizons and one-step and multi-step prediction strategies. Performance is comprehensively assessed from both point and interval prediction perspectives.`,
  `The study aims to characterize the predictive performance of alternative modeling configurations across forecast horizons and facility characteristics, including size, ownership and quality rating. By examining performance variations across these dimensions, the study will derive evidence-based guidance for selecting predictive analytics models and data strategies for different NH settings. Furthermore, the findings are expected to support early identification of facilities at risk of future low-CNA-staffing periods, providing a foundation for proactive staffing quality monitoring and healthcare workforce planning.`,
];

const AUTHORS = [
  ['Viet Hoang', '[email], [affiliation]', 'first and presenting author'],
  ['Nan Kong', 'nkong@purdue.edu, Biomedical Engineering, Purdue University', ''],
  ['Hongdao Meng', 'meng@usf.edu, School of Aging Studies, University of South Florida', ''],
  ['Kelly Smith', 'kellys@q3hc.com, Q3 Healthcare Consulting', ''],
  ['Mingyang Li', 'mingyangli@usf.edu, Industrial and Management Systems Engineering, University of South Florida', 'corresponding author'],
];
const authorPara = (a) => new Paragraph({
  children: [
    new TextRun({ text: a[0], font: FONT, size: 22, bold: true }),
    new TextRun({ text: `, ${a[1]}${a[2] ? ` (${a[2]})` : ''}`, font: FONT, size: 20 }),
  ],
  alignment: AlignmentType.CENTER, spacing: { after: 40 },
});
const fig = (file, w, h, caption) => [
  new Paragraph({ children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(FIGDIR, file)), transformation: { width: w, height: h } })], alignment: AlignmentType.CENTER }),
  p(caption, { align: AlignmentType.CENTER, run: { italics: true, size: 20 } }),
];
const cap = (text) => p(text, { align: AlignmentType.LEFT, run: { italics: true, size: 20 }, para: { keepNext: true } });

const children = [
  note('Initial draft, December 2026. Numbers come from benchmark v3 (Week 15). Text in square brackets still needs to be filled in or checked.'),
  new Paragraph({
    children: [new TextRun({ text: 'CNA Staffing Intensity Forecasting in Nursing Homes: A Comprehensive Machine Learning Pipeline and Systematic Comparative Study', font: FONT, size: 32, bold: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
  }),
  ...AUTHORS.map(authorPara),
  p(''),
  h1('Abstract'),
  ...ABSTRACT.map((t) => p(t)),
  p('Keywords: nursing home staffing; certified nursing assistants; forecasting; machine learning pipeline; pooled models; prediction intervals', { run: { italics: true } }),

  h1('1. Introduction'),
  p(`Certified nursing assistants (CNAs) give most of the hands-on care in nursing homes: bathing, dressing, feeding, moving residents and noticing when something is wrong. How many CNA hours a home provides per resident each day is closely watched, because low staffing is linked to worse care [refs]. Since 2016, every certified nursing home in the United States reports daily staff hours and resident counts to the Centers for Medicare & Medicaid Services (CMS) through the Payroll-Based Journal (PBJ). These data show that staffing changes a lot from day to day and is often lower on weekends [Geng et al., 2019].`),
  p(`If staffing could be forecast a few days ahead, homes could plan shifts earlier, and regulators and quality teams could spot homes that are likely to run short. Doing this well is not simple. Staffing has weekly cycles and sudden changes; homes differ in size, ownership and quality; and many choices have to be made at once: which model to use, whether to fit one model per home or one model for all homes, which features to give the model, how far ahead to forecast, and whether to forecast one step at a time or each horizon directly. Most studies look at one or two of these choices. Few compare them side by side on the same data, and few report how good the prediction intervals are.`),
  p(`In this paper, we build an end-to-end forecasting pipeline for daily CNA minutes per resident-day and use it to compare these choices on Florida PBJ data. Our contributions are:`),
  bullet(`A pipeline that goes from data quality checks to model tuning, testing on later data and prediction intervals, with every choice made on validation data and saved before testing.`),
  bullet(`A broad comparison of 40 model setups from 22 methods (simple baselines, statistical time-series models, linear models, tree ensembles, neural networks and a pretrained time-series model), local and pooled data use, six feature groups, and 1-, 3- and 7-day horizons, scored on both point errors and prediction intervals.`),
  bullet(`Results broken down by type of home (bed size, ownership, CMS staffing rating, region, and urban or rural location), to see whether the best choice depends on the setting.`),

  h1('2. Related Work'),
  p(`Nursing home staffing. PBJ data have made it possible to study staffing at the daily level. Earlier work showed large day-to-day swings and frequent days below CMS expectations [Geng et al., 2019], and many studies link staffing levels to quality of care [refs]. Most of this work describes or explains staffing; less of it forecasts staffing for individual homes.`),
  p(`Forecasting for many related series. When many related series are forecast, one can fit a separate (local) model for each series or a single (global, or pooled) model for all of them. Pooled models can learn shared patterns and often work better [Montero-Manso and Hyndman, 2021]. Large forecasting competitions such as M4 and M5 also found that machine learning models trained across many series do well [Makridakis et al., 2020; 2022]. Recently, pretrained time-series models such as Chronos have been proposed that can forecast new series without any training on them [Ansari et al., 2024].`),
  p(`Prediction intervals and comparison. Split conformal prediction gives intervals with a target coverage under mild assumptions [Vovk et al., 2005; Lei et al., 2018]. Interval quality can be summarized with the interval (Winkler) score [Winkler, 1972], and many models can be compared across many series with the Friedman test and the Nemenyi critical difference [Demšar, 2006].`),

  h1('3. Data and Forecasting Problem'),
  p(`We use daily PBJ data for Florida nursing homes from January 2025 to June 2026. For home i on day d, the target is CNA minutes per resident-day, y = 60 × CNA hours / residents. Florida had 689 homes in PBJ for October to December 2025. We kept the 676 homes that had valid records on every day of 2025 and zero CNA hours on no more than 1% of days. Home details come from the CMS Provider Information file (September 2025): certified beds, ownership, and the overall and staffing star ratings. Regions follow the Florida health planning districts (North, Central, South), and urban or rural status follows the USDA 2023 Rural-Urban Continuum Codes.`),
  p(`Each day (the forecast origin), we forecast the value 1, 3 and 7 days ahead using only data up to that day. The data are split by time (Table 1). All choices were made on the validation period and saved before any 2026 data were used; the models were then refit on all of 2025.`),
  cap('Table 1. Time periods.'),
  table(['Period', 'Forecast target dates', 'Use'], [
    ['Training', 'Jan–Sep 2025', 'Fitting models'],
    ['Validation', 'Oct 7 – Dec 31, 2025', 'Choosing settings, strategy and features'],
    ['Test 1', 'Jan 7 – Mar 31, 2026', 'Point errors; setting interval widths'],
    ['Test 2', 'Apr 7 – Jun 30, 2026', 'Point errors and interval scores'],
  ], [1800, 3200, 4360]),
  p(''),

  h1('4. Forecasting Pipeline'),
  ...fig('v3_00_pipeline.png', 620, 266, 'Figure 1. Forecasting pipeline.'),
  h2('4.1 Models'),
  p(`We compare 22 methods from six families (Table 2). The statistical models are fitted to each home's series, with the model order chosen by AIC. The linear, tree and neural network models learn to map recent history to future values. The pretrained model, Chronos-Bolt (small), is used as is, with no training or tuning on our data; its point forecast is the median of its forecast distribution.`),
  cap('Table 2. Models compared.'),
  table(['Family', 'Methods', 'Fitted on'], [
    ['Baselines', 'Persistence, seasonal naive (7 days), 7-day moving average', 'each home'],
    ['Statistical', 'ARIMA, SARIMA (weekly), ETS', 'each home'],
    ['Linear', 'OLS, Ridge, Lasso, Elastic Net', 'each home, or all homes'],
    ['Tree ensemble', 'CART, bagging, random forest, extra trees, gradient boosting (HGB), XGBoost', 'each home, or all homes'],
    ['Neural network', 'MLP, LSTM, GRU, 1-D CNN, Transformer', 'each home, or all homes'],
    ['Pretrained', 'Chronos-Bolt (small)', 'not trained on our data'],
  ], [1900, 5360, 2100]),
  p(''),
  h2('4.2 Local and pooled data use'),
  p(`A local model is fitted to one home's data only, so there are 676 of them for each method. A pooled model is fitted once on all homes together. Inputs are scaled using training data only, either with one statewide mean and spread (pooled, shared scaling) or separately for each home (local, and pooled with per-home scaling). Together with the fixed baselines and statistical models, this gives 40 model setups.`),
  h2('4.3 Features'),
  p(`The linear and tree models can use six feature groups: CNA lags (the last 14 days), rolling statistics (means and spreads over the last 7, 14 and 28 days), calendar (day of week, weekend, US federal holidays, month), weekly-cycle terms from the last 28 days, recent resident counts and RN and LPN hours, and home characteristics. This gives a pool of 81 candidate features. We drafted the pool with help from a generative AI assistant and then checked it ourselves. Before using validation data, we screened the pool on a split inside 2025 (fit on January–June, test on July–September): we shuffled one group at a time to see how much the error rose, ranked single features by Spearman correlation and permutation importance, and dropped features that were near-duplicates of a better one (|ρ| > 0.95). The neural networks use the last 14 days of CNA values.`),
  h2('4.4 Multi-step strategy and tuning'),
  p(`For 3- and 7-day forecasts, a model can forecast one day at a time and feed its forecasts back in (recursive), or a separate model can be trained for each horizon (direct). For each linear and tree model, we tuned a small grid of settings on validation data using CNA lags and recursive forecasts. We then chose between recursive and direct forecasts, and then chose the feature set for the pooled models, each time by validation MAE; the local models keep CNA lags and recursive forecasts. The neural networks use fixed settings from earlier work: they are small (16 hidden units), trained with AdamW for 30 epochs, and averaged over three random seeds.`),
  h2('4.5 Prediction intervals'),
  p(`We build intervals with split conformal prediction. For each home, horizon and model, we take the absolute forecast errors from Test 1 (about 84 per home) and use the ⌈(n+1)ℓ⌉-th smallest as the half-width for level ℓ (80%, 90% and 95%). The lower bound is cut at zero, and a home needs at least 60 errors to get an interval. Intervals are then scored on Test 2.`),
  h2('4.6 Evaluation'),
  p(`Every model is scored on exactly the same home-days: 56,448 per horizon in Test 1 and 57,267 in Test 2 (675 homes; 671 with intervals). For point forecasts, we report MAE, RMSE, mean error (bias), MAPE, sMAPE and MASE. For intervals, we report coverage, mean width, width relative to the mean, and the Winkler interval score. To compare models across homes, we rank them within each home and use the Friedman test with the Nemenyi critical difference.`),

  h1('5. Results'),
  h2('5.1 Overall accuracy'),
  p(`Table 3 shows MAE for the best setups in each family. The pretrained Chronos-Bolt model had the lowest 1-day MAE in both test periods (5.99 and 5.87 minutes per resident-day), ahead of the best trained models (pooled OLS, 6.13, and pooled XGBoost, 5.89). At 7 days the gap was smaller (6.87 vs 6.94 in Test 2). Among the trained models, pooled linear models were best in Test 2 and pooled tree ensembles in Test 1, with gaps of a few hundredths of a minute. Most local models and the simple baselines were clearly worse. The Friedman test rejected equal performance at every horizon (p < 0.001). At 1 day, the models not significantly different from the best by mean rank were Chronos-Bolt, the pooled tree ensembles and pooled Ridge with per-home scaling (Figure 2).`),
  cap('Table 3. MAE (CNA minutes per resident-day) of selected models.'),
  table(['Model', 'Test 1, 1 day', 'Test 1, 7 days', 'Test 2, 1 day', 'Test 2, 3 days', 'Test 2, 7 days'], [
    ['Chronos-Bolt (pretrained)', '5.87', '6.68', '5.99', '6.50', '6.87'],
    ['OLS, pooled', '5.94', '6.70', '6.13', '6.63', '6.94'],
    ['Ridge, pooled', '5.94', '6.71', '6.13', '6.63', '6.95'],
    ['Random forest, pooled', '5.91', '6.70', '6.17', '6.68', '6.97'],
    ['XGBoost, pooled', '5.89', '6.68', '6.19', '6.68', '7.00'],
    ['MLP, pooled', '6.04', '6.91', '6.21', '6.79', '7.09'],
    ['ETS (local)', '6.07', '6.92', '6.30', '6.81', '7.11'],
    ['Ridge, local', '6.14', '6.90', '6.45', '7.06', '7.37'],
    ['Random forest, local', '6.48', '7.13', '7.06', '7.57', '7.76'],
    ['7-day moving average', '6.67', '7.50', '6.89', '7.27', '7.73'],
    ['Persistence', '7.53', '8.30', '7.75', '9.68', '8.47'],
  ], [3000, 1270, 1270, 1270, 1270, 1270]),
  p(''),
  ...fig('v3_01_rank_all_models.png', 520, 387, 'Figure 2. Mean rank of all 40 models across homes (Test 2).'),
  p(`The models did not see the same amount of history. Chronos-Bolt reads each home's whole history, while the pooled linear and tree models see at most the last 28 days and the local and neural network models the last 14 days. When we gave Chronos-Bolt only the last 28 days, its Test 2 1-day MAE rose to 6.62 (6.99 with 14 days), worse than 25 of the other 39 models, including every pooled model except pooled CART. So much of its lead comes from the longer history. We have not yet tested whether the trained models also improve with a longer window.`),
  h2('5.2 Pooled versus local models'),
  p(`For all 15 trainable methods, the pooled setup had a lower MAE than the local one at 1, 3 and 7 days in both test periods (45 of 45 comparisons in each). The 1-day gap in Test 2 ranged from 0.28 (Lasso) to 1.17 (XGBoost) minutes. The final pooled and local setups also differ in features and strategy. On validation, the pooled versions had lower mean MAE for all 10 linear and tree methods when both versions used the same CNA-lag inputs and recursive forecasting; scaling and tuned settings still differed, so this is close to, but not exactly, the effect of pooling alone.`),
  h2('5.3 What the features add'),
  p(`Using all six feature groups lowered pooled validation MAE by 0.13–0.16 compared with CNA lags alone, and was chosen for both the linear and the tree models. Rolling statistics and recent lags carried most of the signal: shuffling them raised the scaled error by 0.31 and 0.20, while each of the other groups changed it by less than 0.01. The feature-by-feature screening kept 66 of 81 features after removing near-duplicates and then 20 features. These 20 did as well as all 81 at 1 day (validation MAE 6.09 vs 6.08 for pooled XGBoost) but worse at 7 days (6.95 vs 6.82), so the final models keep all 81.`),
  h2('5.4 Results by type of home'),
  p(`Table 4 compares Chronos-Bolt with the best trained model in each group. Errors differ a lot between groups (for example, 8.32 in homes with up to 100 beds vs 4.86 in homes with more than 120), but the ranking of models changes little. Across 76 group-and-task cells (19 groups × 1- and 7-day points and intervals), Chronos-Bolt came first in 48, and in 35 cells the top two were within 1% of each other. One clear pattern is by staffing rating: Chronos-Bolt's lead came from homes with 4–5 staffing stars, while in homes with 1–3 stars pooled boosting and linear models were as good or slightly better. Rural homes also favored pooled boosting, but there are only 35 of them and the margins were small. When a home can only use its own data, ETS was the best local model in 67 of 76 cells.`),
  cap('Table 4. Test 2 1-day MAE by type of home: Chronos-Bolt vs the best trained model.'),
  table(['Group', 'Homes', 'Chronos-Bolt', 'Best trained model', 'MAE'], [
    ['≤100 beds', '165', '8.32', 'OLS, pooled', '8.49'],
    ['101–120 beds', '323', '5.47', 'HGB, pooled', '5.49'],
    ['>120 beds', '187', '4.86', 'Ridge, pooled', '5.05'],
    ['For profit', '535', '5.71', 'OLS, pooled', '5.79'],
    ['Non-profit', '123', '6.72', 'OLS, pooled', '6.91'],
    ['Government', '17', '9.56', 'GRU, pooled', '10.56'],
    ['Staffing rating 1–2 stars', '132', '5.60', 'XGBoost, pooled', '5.58'],
    ['Staffing rating 3 stars', '234', '5.27', 'HGB, pooled', '5.26'],
    ['Staffing rating 4–5 stars', '303', '6.71', 'OLS, pooled', '6.95'],
    ['North', '219', '6.73', 'OLS, pooled', '6.80'],
    ['Central', '221', '5.45', 'Extra trees, pooled', '5.58'],
    ['South', '235', '5.82', 'OLS, pooled', '6.00'],
    ['Metro', '640', '5.95', 'OLS, pooled', '6.09'],
    ['Non-metro', '35', '6.73', 'HGB, pooled', '6.67'],
  ], [3000, 1000, 1500, 2560, 1300]),
  p(''),
  h2('5.5 Prediction intervals'),
  p(`The conformal intervals were close to their target for every model. Across the 40 models, Test 2 coverage was 77.4–79.4% for the 80% intervals, 88.0–89.6% for the 90% intervals and 92.9–94.4% for the 95% intervals. Chronos-Bolt had the best 90% Winkler score at both 1 day (34.85 vs 35.88 for pooled Ridge) and 7 days (42.19 vs 42.84). Its 1-day 90% interval was 25.3 minutes wide on average, about 18% of the mean value.`),

  h1('6. Discussion'),
  p(`For homes and agencies that want short-term CNA staffing forecasts, three points stand out. First, pooling data across homes helped every trainable method, often by a large margin, so a single statewide model is a better starting point than one model per home. Second, among pooled models, linear models, tree ensembles and neural networks were close, so a simple pooled linear model is a reasonable and easy-to-explain choice. Third, a pretrained time-series model used as is was the most accurate in our test, but mainly because it used more history; this needs a fair test with matched inputs before it can be recommended. The best model changed little across types of homes, so separate models for each type do not seem necessary, although forecast errors are much larger in small and government-owned homes.`),
  p(`This study has limits. It uses one state and homes with complete 2025 records, and the models are trained on one year of data. The Test 2 period had been looked at once before, for an earlier and smaller set of models, so it is not fully untouched; Test 1 was not used for any choice. Chronos-Bolt was added after the other choices were saved. The staffing-rating groups were added after the test results were seen and only regroup the same forecasts. The feature pool was drafted with AI help, and we have not shown that this works better than features chosen by experts.`),
  p(`Next steps are to test whether the trained models gain from longer history, to evaluate early warning of low-staffing periods, and to repeat the study in other states.`),

  h1('7. Conclusion'),
  p(`We built and tested an end-to-end pipeline for forecasting daily CNA staffing intensity in Florida nursing homes, comparing 40 model setups on the same data with point and interval measures. Pooled models clearly beat local models, several pooled methods were nearly tied, prediction intervals were well calibrated, and the best choice of model changed little across types of homes. These results give practical guidance for choosing forecasting models and data strategies for nursing home staffing.`),

  h1('References'),
  note('To check and format in IISE style before submission; add the staffing and quality references marked [refs].'),
  p(`Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. Transactions on Machine Learning Research.`),
  p(`Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7, 1–30.`),
  p(`Geng, F., Stevenson, D. G., and Grabowski, D. C. (2019). Daily nursing home staffing levels highly variable, often below CMS expectations. Health Affairs, 38(7), 1095–1100.`),
  p(`Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018). Distribution-free predictive inference for regression. Journal of the American Statistical Association, 113(523), 1094–1111.`),
  p(`Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting, 36(1), 54–74.`),
  p(`Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting, 38(4), 1346–1364.`),
  p(`Montero-Manso, P., and Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. International Journal of Forecasting, 37(4), 1632–1653.`),
  p(`Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.`),
  p(`Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. Journal of the American Statistical Association, 67(337), 187–191.`),
];

const doc = new Document({
  creator: 'draft', title: 'CNA staffing intensity forecasting (initial draft)',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2], buf); console.log('wrote', process.argv[2]); });
