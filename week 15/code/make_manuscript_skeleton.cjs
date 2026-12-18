// Build the skeleton of the IISE 2027 manuscript (Word): settled facts, outlines and marked blanks.
// Usage: NODE_PATH=<dir with docx installed> node make_manuscript_skeleton.cjs <out.docx>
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
  ['Viet Hoang', 'vhhoang@usf.edu, Bellini College of Artificial Intelligence, Cybersecurity and Computing, University of South Florida', 'first and presenting author'],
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

const ask = (text) => p(`[Input needed: ${text}]`, { run: { bold: true } });

const children = [
  note('Manuscript skeleton for the IISE Annual Conference & Expo 2027 (Health Systems track). The paper can be at most 6 pages, including title, figures, tables and references. Until the official IISE template comes out, the format is Times New Roman 11 pt, US Letter, 1-inch margins, one column. Grey notes give the lead for each section, its page budget and what is still needed; bold [Input needed] marks where co-authors are asked to write or decide. Current results are in the benchmark v3 report (week 15/documents/week15_benchmark_v3.pdf); they will be copied here once they are final. Notes are deleted before submission.'),
  new Paragraph({
    children: [new TextRun({ text: 'CNA Staffing Intensity Forecasting in Nursing Homes: A Comprehensive Machine Learning Pipeline and Systematic Comparative Study', font: FONT, size: 32, bold: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
  }),
  ...AUTHORS.map(authorPara),
  note('If review is double-blind, the author block is removed from the submitted version.'),

  h1('Abstract'),
  ...ABSTRACT.map((t) => p(t)),
  note('This is the submitted abstract. Shorten it if the template sets a word limit, and update it once the results are final.'),
  p('Keywords: nursing home staffing; certified nursing assistants; forecasting; machine learning pipeline; pooled models; prediction intervals', { run: { italics: true } }),

  h1('1. Introduction'),
  note('Lead: Dr. Li, with co-authors. About 1 page.'),
  ask('Introduction text. Points to cover are listed below.'),
  bullet('Why CNA staffing matters: CNAs provide a substantial share of direct care; staffing levels and care quality.'),
  bullet('Daily PBJ data make home-level, day-by-day forecasting possible.'),
  bullet('Why short-term forecasts help: shift planning, staffing quality monitoring, early identification of possible shortfalls.'),
  bullet('Gap: no comprehensive comparison for this application across methods, metrics, data strategies and features, including prediction intervals.'),
  bullet('Contributions (draft): (1) an end-to-end forecasting pipeline; (2) a comprehensive comparison on four axes: methods, metrics, data strategies and features; (3) guidance on model choice by type of home and by task (multi-step, interval); (4) an AI-assisted step for proposing features, followed by statistical selection.'),

  h1('2. Related Work'),
  note('Lead: Dr. Li, with co-authors; Viet collects references. About 0.5 page.'),
  ask('Related work text and key references.'),
  bullet('Nursing home staffing studies using PBJ data; staffing and quality of care.'),
  bullet('Forecasting in health care operations and workforce planning.'),
  bullet('Local vs global (pooled) forecasting models; large forecasting benchmarks (M4, M5).'),
  bullet('Pretrained time-series models (e.g., Chronos).'),
  bullet('Prediction intervals: conformal prediction; interval scores.'),

  h1('3. Data and Forecasting Problem'),
  note('Lead: Viet. About 0.5 page. Facts below are settled; text to be written in full.'),
  bullet('Data: daily CMS Payroll-Based Journal (PBJ) data for Florida nursing homes, January 2025 to June 2026.'),
  bullet('Target: CNA minutes per resident-day, y = 60 × CNA hours / residents.'),
  bullet('Homes: 676 of the 689 Florida homes in PBJ for October–December 2025, kept if they had valid records on every day of 2025 and zero CNA hours on no more than 1% of days.'),
  bullet('Home characteristics: CMS Provider Information (September 2025): beds, ownership, overall and staffing star ratings; region (AHCA local health planning districts grouped into North, Central, South); urban or rural (USDA 2023 Rural-Urban Continuum Codes).'),
  bullet('Task: each day, forecast 1, 3 and 7 days ahead using only data up to that day.'),
  cap('Table 1. Time periods.'),
  table(['Period', 'Forecast target dates', 'Use'], [
    ['Training', 'Jan–Sep 2025', 'Fitting models'],
    ['Validation', 'Oct 7 – Dec 31, 2025', 'Choosing settings, strategy and features'],
    ['Test 1', 'Jan 7 – Mar 31, 2026', 'Point errors; setting interval widths'],
    ['Test 2', 'Apr 7 – Jun 30, 2026', 'Point errors and interval scores'],
  ], [1800, 3200, 4360]),
  p(''),
  note('To state clearly: settings of the main benchmark were chosen on validation and saved before the 2026 forecasts; Test 2 had been looked at once before, in an earlier round with 14 models; the pretrained model was added after the main lock; the staffing-rating groups and the test of selection rules were added after the forecasts and change no model.'),

  h1('4. Forecasting Pipeline'),
  note('Lead: Viet. About 1 page, including Figure 1.'),
  ...fig('v3_00_pipeline.png', 620, 266, 'Figure 1. Forecasting pipeline.'),
  h2('4.1 Methods'),
  cap('Table 2. Methods compared (40 setups from 22 methods).'),
  table(['Family', 'Methods', 'Fitted on'], [
    ['Baselines', 'Persistence, seasonal naive (7 days), 7-day moving average', 'each home'],
    ['Statistical', 'ARIMA, SARIMA (weekly), ETS', 'each home'],
    ['Linear', 'OLS, Ridge, Lasso, Elastic Net', 'each home, or all homes'],
    ['Tree ensemble', 'CART, bagging, random forest, extra trees, gradient boosting (HGB), XGBoost', 'each home, or all homes'],
    ['Neural network', 'MLP, LSTM, GRU, 1-D CNN, Transformer', 'each home, or all homes'],
    ['Pretrained', 'Chronos-Bolt (small), used as is', 'not trained on our data'],
  ], [1900, 5360, 2100]),
  p(''),
  h2('4.2 Data strategies'),
  bullet('Local (one model per home) vs pooled (one model for all homes).'),
  bullet('Pooled models with statewide (shared) scaling or per-home scaling.'),
  bullet('Multi-step strategy: recursive vs direct, chosen on validation.'),
  h2('4.3 Features'),
  bullet('Six groups: CNA lags (14 days); rolling statistics (7, 14, 28 days); calendar (day of week, weekend, holidays, month); weekly-cycle terms; residents, RN and LPN; home characteristics. 81 candidate features in total.'),
  bullet('AI-assisted step: the candidate pool was drafted with a generative AI assistant and checked by the authors.'),
  bullet('Statistical selection on 2025 data only: shuffling one group at a time; per-feature Spearman correlation and permutation importance; dropping near-duplicates (|ρ| > 0.95).'),
  ask('Keep the AI-assisted feature step as described, or build a fully automated LLM-based feature generator before submission?'),
  h2('4.4 Tuning'),
  bullet('Linear and tree models: small grid per method on validation MAE. ARIMA, SARIMA and ETS: order chosen per home by AIC. Neural networks: fixed small settings; the forecast is the mean over three seeds.'),
  h2('4.5 Prediction intervals'),
  bullet('Split conformal intervals per home, horizon and model from Test 1 errors; levels 80%, 90% and 95%; scored on Test 2.'),
  h2('4.6 Evaluation'),
  cap('Table 3. Evaluation measures.'),
  table(['Type', 'Measures'], [
    ['Point, absolute', 'MAE, RMSE, mean error (bias)'],
    ['Point, relative', 'MAPE, sMAPE, MASE'],
    ['Interval', 'coverage, mean width, relative width, Winkler interval score'],
    ['Comparison', 'mean rank across homes; Friedman test with Nemenyi critical difference'],
  ], [2400, 6960]),
  p(''),

  h1('5. Results'),
  note('Lead: Viet. About 2 pages, with 2–3 tables and 1–2 figures. Results are in the benchmark v3 report; numbers are filled in here once final. The report sections that hold each result are named below.'),
  ask('Which results should go into the 2 pages?'),
  h2('5.1 Overall accuracy'),
  p('[Table 4: MAE of selected methods at 1, 3 and 7 days in both test periods. Report: "Main results (2026)".]'),
  h2('5.2 Pooled vs local models'),
  p('[Figure 2: gain from pooling for each home. Report: "Local and pooled setups chosen on validation" and "Gain from pooling for each home".]'),
  h2('5.3 Choosing a model by type of home and task'),
  p('[Table 5: model-selection rules chosen on validation (one choice for all homes, by group of homes, by home), scored in both test periods. Report: "Does choosing a model by type of home help?" and "Which model came first in each type of home".]'),
  h2('5.4 Data strategies and features'),
  p('[Effect of feature groups, feature screening, direct vs recursive, shared vs per-home scaling. Report: "Validation steps".]'),
  h2('5.5 Prediction intervals'),
  p('[Coverage, width and Winkler score. Report: "Prediction intervals (Apr–Jun 2026, 90%)".]'),
  h2('5.6 Pretrained model and length of history'),
  p('[Side finding on how much history the pretrained model uses. Report: "Check: Chronos with less history".]'),
  ask('Keep the pretrained model in the main results, or report it as a side finding?'),

  h1('6. Discussion'),
  note('Lead: Dr. Li, with co-authors. About 0.5 page.'),
  ask('Discussion text. Points to cover are listed below.'),
  bullet('What the results mean for homes, regulators and staffing monitoring.'),
  bullet('Limitations: Florida only; homes with complete history; one year of training data; Test 2 looked at once before; pretrained model and some analyses added after the main lock.'),
  bullet('Next steps: early warning of low-staffing periods (detection and false alarms); a fair comparison of the pretrained model with the same history; other states.'),

  h1('7. Conclusion'),
  note('Lead: Dr. Li, with co-authors. About 0.25 page.'),
  ask('Conclusion text.'),

  h1('References'),
  note('Viet collects; all authors review. About 0.5 page. Candidate references, to check and format in IISE style:'),
  p(`Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. Transactions on Machine Learning Research.`),
  p(`Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7, 1–30.`),
  p(`Geng, F., Stevenson, D. G., and Grabowski, D. C. (2019). Daily nursing home staffing levels highly variable, often below CMS expectations. Health Affairs, 38(7), 1095–1100.`),
  p(`Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018). Distribution-free predictive inference for regression. Journal of the American Statistical Association, 113(523), 1094–1111.`),
  p(`Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting, 36(1), 54–74.`),
  p(`Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting, 38(4), 1346–1364.`),
  p(`Montero-Manso, P., and Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. International Journal of Forecasting, 37(4), 1632–1653.`),
  p(`Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.`),
  p(`Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. Journal of the American Statistical Association, 67(337), 187–191.`),
  ask('Add staffing and quality-of-care references.'),

  h1('Open questions for co-authors (delete before submission)'),
  bullet('Which 2–3 results to show within the 6-page limit?'),
  bullet('Pretrained model (Chronos-Bolt): main result or side finding?'),
  bullet('AI component: keep the AI-assisted feature step, or add an automated LLM-based feature generator?'),
  bullet('Star rating for grouping homes: CMS staffing rating, overall rating, or both?'),
  bullet('Early warning of low-staffing periods: in this paper or later work?'),
  bullet('Any other ways to group homes besides size, ownership, star rating, region and urban or rural?'),
  bullet('Author order.'),
];

const doc = new Document({
  creator: 'skeleton', title: 'CNA staffing intensity forecasting (manuscript skeleton)',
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
