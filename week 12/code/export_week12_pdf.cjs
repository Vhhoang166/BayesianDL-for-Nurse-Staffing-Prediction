const fs=require('fs'),path=require('path'),crypto=require('crypto');
const {pathToFileURL}=require('url');const {chromium}=require('playwright');
(async()=>{
 const input=path.resolve(process.argv[2]);const output=input.replace(/\.html$/,'.pdf');if(input===output)throw Error('Expected HTML');
 const browser=await chromium.launch({headless:true,executablePath:process.env.WEEK12_CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',args:['--disable-gpu']});
 try{const page=await browser.newPage();await page.goto(pathToFileURL(input).href,{waitUntil:'load'});
  await page.evaluate(async()=>{document.querySelectorAll('details').forEach(e=>e.open=true);if(document.querySelector('a[href]'))throw Error('Main report must have no cross-file links');await document.fonts.ready;await Promise.all([...document.images].filter(im=>im.getAttribute('src')&&!im.complete).map(im=>new Promise((ok,no)=>{im.onload=ok;im.onerror=no;})));});
  await page.pdf({path:output,format:'Letter',printBackground:true,tagged:true,outline:true,margin:{top:'.55in',bottom:'.65in',left:'.55in',right:'.55in'},displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:'<div style="width:100%;text-align:center;color:#687b87;font-size:8px">Peer-informed CNA forecasting &nbsp; <span class="pageNumber"></span> / <span class="totalPages"></span></div>'});
  const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
  const record={html_sha256:sha(input),pdf_sha256:sha(output),export_script_sha256:sha(__filename),created_utc:new Date().toISOString(),figures:await page.locator('figure').count(),equations:await page.locator('.equation').count(),no_file_links:true};
  const audit=path.resolve(path.dirname(input),'../visualizations/audit');fs.writeFileSync(path.join(audit,'pdf_export.json'),JSON.stringify(record,null,2));console.log(JSON.stringify(record));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
