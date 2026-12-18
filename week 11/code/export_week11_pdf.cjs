#!/usr/bin/env node
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const {pathToFileURL}=require('url');
const {chromium}=require('playwright');
(async()=>{
 const input=path.resolve(process.argv[2]||path.join(__dirname,'../../week 11/documents/week11_main_report.html'));
 const output=input.replace(/\.html$/,'.pdf');
 if(output===input) throw new Error('Expected HTML input');
 const browser=await chromium.launch({headless:true,executablePath:process.env.WEEK11_CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',args:['--disable-gpu']});
 try{
  const page=await browser.newPage();
  await page.goto(pathToFileURL(input).href,{waitUntil:'load'});
  const linkPolicy=await page.evaluate(async ()=>{
   document.querySelectorAll('details').forEach(el=>el.open=true);
   let removed=0;
   document.querySelectorAll('a[href]').forEach(el=>{
    const h=el.getAttribute('href');
    if(h.startsWith('#')||/^https?:\/\//i.test(h)||/^mailto:/i.test(h)) return;
    // Keep each document independent of folder paths and cross-file links.
    const span=document.createElement('span');
    span.innerHTML=el.innerHTML;el.replaceWith(span);removed++;
   });
   await document.fonts.ready;
   await Promise.all([...document.images].filter(im=>!im.complete).map(im=>new Promise((resolve,reject)=>{im.onload=resolve;im.onerror=reject;})));
   return {local_links_removed:removed,policy:'No cross-file links. Main HTML and PDF are self-contained; appendix navigation stays within the appendix.'};
  });
  await page.pdf({path:output,format:'Letter',printBackground:true,tagged:true,outline:true,
   margin:{top:'.55in',bottom:'.65in',left:'.55in',right:'.55in'},displayHeaderFooter:true,headerTemplate:'<span></span>',
   footerTemplate:'<div style="width:100%;text-align:center;color:#6a7a85;font-size:8px">Week 11 main report &nbsp; <span class="pageNumber"></span> / <span class="totalPages"></span></div>'});
  const sha=file=>crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  const record={html_sha256:sha(input),pdf_sha256:sha(output),export_script_sha256:sha(__filename),...linkPolicy,
   created_utc:new Date().toISOString(),figures:await page.locator('figure').count(),open_sections:await page.locator('details[open]').count()};
  const audit=path.resolve(path.dirname(input),'../visualizations/audit');
  fs.writeFileSync(path.join(audit,'pdf_export.json'),JSON.stringify(record,null,2));
  console.log(JSON.stringify(record));
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
