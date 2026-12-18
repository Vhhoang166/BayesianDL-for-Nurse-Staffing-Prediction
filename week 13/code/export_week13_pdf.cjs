const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

(async () => {
  const input = path.resolve(process.argv[2]);
  if (!input.endsWith('.html')) throw new Error('Expected the Week 13 report HTML');
  const browser = await chromium.launch({ headless: true,
    executablePath: process.env.WEEK13_CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' });
  try {
    const page = await browser.newPage();
    await page.goto(pathToFileURL(input).href, { waitUntil: 'load' });
    await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(image => image.decode()));
      if ([...document.images].some(image => !image.src.startsWith('data:'))) throw new Error('Non-embedded figure');
    });
    await page.pdf({ path: input.replace(/\.html$/, '.pdf'), format: 'Letter', printBackground: true,
      tagged: true, outline: true, displayHeaderFooter: true,
      margin: { top: '.62in', bottom: '.62in', left: '.55in', right: '.55in' },
      headerTemplate: '<span></span>',
      footerTemplate: '<div style="width:100%;text-align:center;font-size:9px;color:#415967">Week 13 · <span class="pageNumber"></span> / <span class="totalPages"></span></div>' });
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
