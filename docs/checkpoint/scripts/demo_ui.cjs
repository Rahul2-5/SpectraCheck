// usage: node demo_ui.cjs <base url> <out dir> <label:file> ...   Uploads each image to the running demo page and reads the result.
const { chromium } = require('playwright'); const path = require('path');
(async () => {
  const [base, out, ...files] = process.argv.slice(2); const browser = await chromium.launch(); const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = []; page.on('pageerror', e => errors.push(String(e))); page.on('console', m => m.type() === 'error' && errors.push(m.text()));
  for (const item of files) {
    const [label, file] = item.split('='); await page.goto(base); await page.locator('input[type=file]').setInputFiles(file);
    const go = page.getByRole('button', { name: /analy[sz]e/i }); if (await go.count()) await go.first().click();
    await page.getByText(/Model: /).first().waitFor({ timeout: 30000 }); await page.waitForTimeout(600);
    const text = (await page.locator('main').innerText()).replace(/\s+/g, ' '); console.log(label, '|', text.slice(0, 900)); await page.screenshot({ path: path.join(out, `demo_${label}.png`), fullPage: true });
  }
  console.log('page errors:', errors); await browser.close();
})();
