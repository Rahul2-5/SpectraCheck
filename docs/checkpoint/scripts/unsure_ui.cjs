// usage: node unsure_ui.cjs <base url> <out dir> <image>   Shows one result at desktop and phone width and checks that nothing overflows.
const { chromium } = require('playwright'); const path = require('path');
(async () => {
  const [base, out, file] = process.argv.slice(2); const browser = await chromium.launch(); const errors = [];
  for (const [name, width, height] of [['desktop', 1280, 900], ['phone', 375, 812]]) {
    const page = await browser.newPage({ viewport: { width, height } }); page.on('pageerror', e => errors.push(String(e)));
    await page.goto(base); await page.locator('input[type=file]').setInputFiles(file); await page.getByRole('button', { name: /analyze image/i }).click();
    await page.getByText(/Model: /).first().waitFor({ timeout: 30000 }); const v = page.locator('.verdict'); console.log(name, '|', (await v.innerText()).replace(/\s+/g, ' '), '|', (await page.locator('.score-heading').innerText()).replace(/\s+/g, ' '));
    console.log(name, 'sideways overflow:', await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)); await page.locator('.result-content').screenshot({ path: path.join(out, `unsure_${name}.png`) }); await page.close();
  }
  console.log('page errors:', errors); await browser.close();
})();
