#!/usr/bin/env node
// Print the self-contained main HTML. No research model is run here.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {pathToFileURL} = require('url');
const {chromium} = require('playwright');

(async () => {
  const documentPath = path.resolve(process.argv[2] || path.join(__dirname, '../../week 10.5/documents/week10_5_main_report.html'));
  const localLinkBase = pathToFileURL(path.resolve(process.env.WEEK105_LINK_ROOT || path.dirname(documentPath)) + path.sep).href;
  const pdfPath = documentPath.replace(/\.html$/, '.pdf');
  if (pdfPath === documentPath) throw new Error('Expected an HTML input');
  const executablePath = process.env.WEEK105_CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  const browser = await chromium.launch({headless:true, executablePath, args:['--disable-gpu']});
  try {
    const page = await browser.newPage();
    await page.goto(pathToFileURL(documentPath).href, {waitUntil:'load'});
    await page.evaluate(async () => {
      document.querySelectorAll('details').forEach(el => el.open=true);
      await document.fonts.ready;
      await Promise.all([...document.images].filter(img => !img.complete).map(img => new Promise((resolve,reject) => {img.onload=resolve; img.onerror=reject;})));
    });
    // Staged exports must link to the delivered appendix, not a temporary folder.
    await page.evaluate(base => document.querySelectorAll('a[href]').forEach(link => {
      const href = link.getAttribute('href');
      if (!href.startsWith('#') && !/^[a-z][a-z0-9+.-]*:/i.test(href)) link.href = new URL(href, base).href;
    }), localLinkBase);
    const before = await page.locator('body').innerText();
    const result = await page.pdf({path:pdfPath,format:'Letter',printBackground:true,tagged:true,outline:true,
      margin:{top:'.55in',bottom:'.65in',left:'.55in',right:'.55in'},displayHeaderFooter:true,
      headerTemplate:'<span></span>',
      footerTemplate:'<div style="width:100%;font-size:8px;color:#6a7a85;text-align:center">Week 10.5 main report &nbsp; <span class="pageNumber"></span> / <span class="totalPages"></span></div>'});
    const digest = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
    const record={html_file:path.basename(documentPath),pdf_file:path.basename(pdfPath),
      html_sha256:digest(documentPath),pdf_sha256:digest(pdfPath),export_script_sha256:digest(__filename),
      exported_utc:new Date().toISOString(),local_link_base:localLinkBase,bytes:result.length,
      embeddedFigures:await page.locator('figure').count(),openedSections:await page.locator('details[open]').count(),
      contentCharacters:before.length,all_expandable_sections_printed:true};
    const auditPath=path.resolve(path.dirname(documentPath),'../visualizations/audit');
    fs.mkdirSync(auditPath,{recursive:true});
    fs.writeFileSync(path.join(auditPath,'pdf_export_manifest.json'),JSON.stringify(record,null,2));
    console.log(JSON.stringify(record));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exit(1); });
