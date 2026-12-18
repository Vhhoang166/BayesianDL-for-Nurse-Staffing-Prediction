// Build the IISE 2027 manuscript skeleton (Word) with section owners, page budgets and placeholders.
// Usage: NODE_PATH=<dir with docx installed> node make_manuscript_skeleton.cjs <out.docx>
const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, ImageRun,
} = require('docx');
const path = require('path');
const FIGDIR = path.join(__dirname, '..', 'visualizations', 'figures');

const FONT = 'Times New Roman';
const NOTE = 'FFF2CC'; // yellow note shading

const p = (text, opts = {}) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 22, ...opts.run })],
  spacing: { after: 120 }, alignment: opts.align || AlignmentType.JUSTIFIED, ...opts.para,
});
const note = (text) => new Paragraph({
  children: [new TextRun({ text, font: FONT, size: 20, italics: true, color: '7F6000' })],
  shading: { type: ShadingType.CLEAR, color: 'auto', fill: NOTE }, spacing: { before: 60, after: 120 },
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
    rows: [mk(header, true, 'D9E2F3'), ...rows.map((r) => mk(r, false))],
  });
}

const ABSTRACT = 'Certified nursing assistants (CNAs) provide a substantial share of direct care in nursing homes (NHs) and constitute a major workforce component. Reliable short-term forecasts of CNA staffing intensity can support workforce planning, staffing quality monitoring, and identification of potential staffing shortfalls. However, forecasting is challenging due to temporal variations in staffing patterns, facility heterogeneity, and the interplay between predictive model selection and data representation and sharing strategies. This study develops a comprehensive end-to-end machine learning pipeline for CNA staffing intensity forecasting and systematically evaluates predictive analytics strategies. Using daily CMS Payroll-Based Journal data from eligible Florida NHs, we forecast CNA minutes per resident-day across short-term horizons. The pipeline integrates data quality screening, preprocessing, feature engineering, model development, hyperparameter optimization, and temporal validation. The study investigates statistical-based, tree-based, and neural network-based models, along with alternative facility-specific and cross-facility data-sharing strategies, feature engineering and historical data representations, and forecasting configurations encompassing varying prediction horizons and one-step and multi-step prediction strategies. Performance is comprehensively assessed from both point and interval prediction perspectives. The study aims to characterize the predictive performance of alternative modeling configurations across forecast horizons and facility characteristics, including size, ownership and quality rating. By examining performance variations across these dimensions, the study will derive evidence-based guidance for selecting predictive analytics models and data strategies for different NH settings. Furthermore, the findings are expected to support early identification of facilities at risk of future low-CNA-staffing periods, providing a foundation for proactive staffing quality monitoring and healthcare workforce planning.';

const children = [
  note('DRAFT SKELETON for the IISE Annual Conference & Expo 2027 (Health Systems track). Research paper: 6 pages maximum including title, figures, tables and references; double-blind review, so this file has no author names. Format: Times New Roman 11 pt, US Letter, 1-inch margins, single column, until the official IISE template is released (expected after the abstract decision on Dec 15, 2026); text will then be moved into that template. Yellow notes give the owner of each section, its page budget, and what is still needed. They will be deleted before submission.'),
  new Paragraph({
    children: [new TextRun({ text: 'Nursing Home Staffing Intensity Forecasting: A Comprehensive Machine Learning Pipeline and Systematic Comparative Study', font: FONT, size: 32, bold: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
  }),
  p('[Authors and affiliations removed for double-blind review]', { align: AlignmentType.CENTER, run: { italics: true } }),
  h1('Abstract'),
  p(ABSTRACT),
  note('Owner: Dr. Li (final). The text above is the submitted abstract. Shorten if the template sets an abstract word limit; update the last two sentences once results are final.'),
  p('Keywords: nursing home staffing; forecasting; machine learning pipeline; pooled (global) models; prediction intervals', { run: { italics: true } }),

  h1('1. Introduction'),
  note('Owner: Dr. Li. Budget: about 0.75 page. Needed: why CNA staffing matters (care quality, regulation, workforce shortage), why short-term forecasting helps facilities and regulators, what is missing in prior work, and the contributions below.'),
  p('[Motivation: CNA staffing and care quality; workforce planning and monitoring; PBJ daily data make facility-level forecasting possible.]'),
  p('[Gap: few studies compare forecasting strategies systematically for nursing-home staffing, across facility types, data strategies, features, horizons and interval quality.]'),
  p('Contributions (draft, to be edited):'),
  bullet('An end-to-end, reproducible forecasting pipeline for daily CNA staffing intensity, from data quality screening to temporal validation and prediction intervals.'),
  bullet('A comprehensive comparison along four axes: 40 model configurations (22 methods) from statistical, regularized linear, tree/ensemble, neural-network and pretrained foundation-model families; local vs pooled data strategies; six feature groups; and absolute, relative and interval metrics at 1-, 3- and 7-day horizons.'),
  bullet('Observed model rankings, for stakeholders, by facility size, ownership, quality tier (CMS staffing and overall star ratings), region and urban/rural location, and by task (short-term point, multi-step, interval forecasts).'),

  h1('2. Related Work'),
  note('Owner: Dr. Li with Viet. Budget: about 0.5 page. Viet will supply references for: PBJ staffing studies; staffing and quality; local vs global forecasting (e.g., Montero-Manso and Hyndman, 2021); large forecasting benchmarks (M4/M5); conformal prediction intervals.'),
  p('[Nursing-home staffing research using PBJ data.]'),
  p('[Forecasting in healthcare operations and workforce planning.]'),
  p('[Global (pooled) vs local forecasting models; comparative benchmark studies.]'),

  h1('3. Data and Forecasting Problem'),
  note('Owner: Viet. Budget: about 0.5 page. Content is ready from Weeks 14 and 15.'),
  p('We use daily CMS Payroll-Based Journal (PBJ) data for Florida nursing homes. The target for home i on day d is CNA minutes per resident-day, y = 60 × CNA hours / residents. Of the 689 Florida homes in PBJ for Oct–Dec 2025, 676 had valid records on all days of 2025 and CNA hours of zero on at most 1% of days. Home characteristics come from the CMS Provider Information file (Sep 2025): certified beds, ownership, and the overall and staffing star ratings. Regions follow AHCA health planning districts (North, Central, South); urban/rural status follows the USDA 2023 Rural-Urban Continuum Codes.'),
  table(['Period', 'Dates (forecast targets)', 'Use'], [
    ['Fit', 'Jan–Sep 2025', 'Training'],
    ['Validation', 'Oct 7 – Dec 31, 2025', 'Tuning, strategy and feature choices'],
    ['Out-of-sample 1', 'Jan 7 – Mar 31, 2026', 'Point accuracy; calibration of intervals'],
    ['Out-of-sample 2', 'Apr 7 – Jun 30, 2026', 'Point accuracy and interval evaluation'],
  ], [1800, 3200, 4360]),
  p(''),

  h1('4. Forecasting Pipeline'),
  note('Owner: Viet. Budget: about 0.75 page plus Figure 1 (pipeline diagram). Pending: final numbers of models and feature sets.'),
  new Paragraph({ children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(FIGDIR, 'v3_00_pipeline.png')), transformation: { width: 620, height: 270 } })], alignment: AlignmentType.CENTER }),
  p('Figure 1. End-to-end forecasting pipeline.', { align: AlignmentType.CENTER, run: { italics: true, size: 20 } }),
  h2('4.1 Model families'),
  table(['Family', 'Models', 'Scope'], [
    ['Baselines', 'Persistence, seasonal naive, 7-day moving average', 'per home'],
    ['Statistical time series', 'ARIMA, SARIMA (weekly), ETS', 'local'],
    ['Linear / regularized', 'OLS, Ridge, Lasso, Elastic Net', 'local, pooled'],
    ['Tree / ensemble', 'CART, bagging, random forest, extra trees, gradient boosting, XGBoost', 'local, pooled'],
    ['Neural networks', 'MLP, LSTM, GRU, 1-D CNN, Transformer encoder', 'local, pooled'],
    ['Pretrained foundation model', 'Chronos-Bolt (zero-shot; no training on our data)', 'n/a'],
  ], [2200, 5260, 1900]),
  p(''),
  h2('4.2 Features and data strategies'),
  p('[Feature groups F0–F5: lags; rolling statistics; calendar (day of week, holidays); frequency (weekly cycle); other operations (residents, RN, LPN); home characteristics. A pool of 81 candidate features was drafted with the help of a generative-AI assistant and screened statistically on a training-only hold-out: block permutation importance, then per-feature Spearman correlation, permutation importance and a redundancy filter (|rho| > 0.95), which kept 20 features. The screened set matched the full set at 1 day but not at 7 days, so final models use all 81.]'),
  h2('4.3 Evaluation'),
  table(['Type', 'Metrics'], [
    ['Point, absolute', 'MAE, RMSE, mean error (bias)'],
    ['Point, relative', 'MAPE, sMAPE, MASE'],
    ['Interval', 'coverage (PICP), mean width (MPIW), normalized width, Winkler interval score'],
    ['Ranking', 'mean rank across homes; Friedman test with Nemenyi critical difference'],
  ], [2400, 6960]),
  p(''),

  h1('5. Results'),
  note('Owner: Viet. Budget: about 2 pages, 2 figures and 2–3 tables. Draft findings below are from benchmark v3 (Week 15); tables and figures to be inserted and trimmed to the page budget. To state in the paper: Jan–Mar 2026 gives point-forecast errors outside the training period and is the calibration period for intervals (interval quality is not judged on it); Apr–Jun 2026 scores points and intervals but had been opened once before for an earlier, smaller model set; Chronos-Bolt was added after the main lock.'),
  p('Draft findings: (1) As run, the zero-shot foundation model Chronos-Bolt had the lowest 1-day MAE in both 2026 quarters (5.99 and 5.87 CNA minutes per resident-day vs 6.13 and 5.89 for the best trained models) and the best 90% interval score. It reads each home\'s full history, whereas the pooled linear and tree models use at most the last 28 days and the local and neural models the last 14 days; with only the last 28 days its Apr–Jun 1-day MAE rose to 6.62, worse than 25 of the 39 other models (every pooled model except pooled CART), so its lead depends on the long input. (2) Among trained models, the pooled configurations beat the local ones in all 45 model–horizon comparisons in each 2026 quarter (these configurations also differ in features and strategy; on validation, the pooled versions had lower mean MAE for all 10 model types when both used the same CNA-lag inputs and recursive forecasting), and the best pooled linear, tree-ensemble and neural models were within 0.09–0.19 minutes of each other (1, 3 and 7 days, both quarters). (3) All six feature groups together lowered pooled validation MAE by 0.13–0.16 vs lags alone. (4) Observed rankings were similar across facility groups, often with near ties; one pattern: Chronos\'s advantage came from homes with a high (4–5 star) CMS staffing rating, while in homes rated 1–3 stars pooled boosting or linear models were best (Chronos within about 0.02 MAE); in rural homes (only 35) pooled gradient boosting ranked first, but by margins too small to justify a separate model; when only a home\'s own data can be used, ETS was the best local model. (5) Split-conformal 90% intervals reached 88–90% coverage for every model.'),
  h2('5.1 Overall accuracy and ranking'),
  p('[Table 2: MAE/RMSE/MASE of all models at 1, 3, 7 days. Figure 2: critical-difference diagram.]'),
  h2('5.2 Pooled vs local models'),
  p('[Result: local vs pooled configurations as selected on validation; validation comparison with the same CNA-lag inputs and recursive forecasting (scaling and tuned settings still differ).]'),
  h2('5.3 What features add'),
  p('[Result: effect of each feature group; block importance; per-feature screening (81 → 66 → 20 features).]'),
  h2('5.4 Observed rankings by facility type and task'),
  p('[Table 3: top models by size, ownership, quality tier (staffing and overall rating), region, urban/rural; for 1-day point, 7-day point and 90% interval tasks.]'),
  h2('5.5 Prediction intervals'),
  p('[Coverage and width at 80/90/95%; by group.]'),

  h1('6. Discussion and Implications'),
  note('Owner: Dr. Li with Viet. Budget: about 0.5 page. Needed: implications for facilities and regulators (monitoring, early warning), limitations (Florida only, homes with history, one year of training), future work (early-warning evaluation, LLM-assisted features).'),
  p('[Implications for stakeholders.]'),
  p('[Limitations.]'),

  h1('7. Conclusion'),
  note('Owner: Dr. Li. Budget: about 0.25 page.'),
  p('[Conclusion.]'),

  h1('References'),
  note('Owner: Viet (collect), Dr. Li (review). Budget: about 0.5 page.'),
  p('[References.]'),

  h1('Open questions for Dr. Li (delete before submission)'),
  bullet('Author list and order: co-authors and affiliations to add after review.'),
  bullet('Should the paper include an LLM-based component (e.g., LLM-assisted feature generation via API, or a pretrained time-series foundation model)?'),
  bullet('Early warning: include in the paper? If yes, which low-staffing event definition?'),
  bullet('Quality tier: both the CMS staffing rating and the overall rating are reported now; which should the paper use, or both?'),
  bullet('Any facility groupings beyond size, ownership, quality, region and urban/rural?'),
];

const doc = new Document({
  creator: 'draft', title: 'IISE 2027 manuscript skeleton',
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
