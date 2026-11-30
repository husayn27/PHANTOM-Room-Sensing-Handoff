// Captures the Wi-Fi Intelligence workspace on the LIVE bedroom Studio (port 8777).
// Adapted from capture_studio_screenshots.js (which targeted the old 8776 instance).
// Usage: node capture_wifi_workspace_screenshots.js
const p = require('/Users/shivam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core');

(async () => {
  const browser = await p.chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const out = '/Users/shivam/esp/phantom-hardware/docs/screenshots';

  await page.goto('http://127.0.0.1:8777/');
  await page.waitForTimeout(2500);

  // 1. Wi-Fi Intelligence workspace (default sensing mode)
  await page.click('.tab-btn[data-tab="page-wifi"]');
  await page.waitForTimeout(2000);
  await page.screenshot({ path: `${out}/wifi_workspace_default.png` });
  console.log('Saved wifi_workspace_default.png');

  // 2. Full page capture (workspace is tall: banner, mode switcher, verdict, tables, live panels)
  await page.screenshot({ path: `${out}/wifi_workspace_full.png`, fullPage: true });
  console.log('Saved wifi_workspace_full.png');

  // 3. Switch to the experimental CSI-only mode and capture badges/evidence
  await page.selectOption('#sensingMode', 'wifi');
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `${out}/wifi_workspace_mode_wifi.png` });
  console.log('Saved wifi_workspace_mode_wifi.png');

  // 4. Not-measured bedroom mode
  await page.selectOption('#sensingMode', 'wifi-bedroom');
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `${out}/wifi_workspace_mode_bedroom.png` });
  console.log('Saved wifi_workspace_mode_bedroom.png');

  // 5. Restore the validated multimodal mode
  await page.selectOption('#sensingMode', 'multimodal');
  await page.waitForTimeout(1200);
  await page.screenshot({ path: `${out}/wifi_workspace_mode_multimodal.png` });
  console.log('Saved wifi_workspace_mode_multimodal.png');

  await browser.close();
})().catch(err => { console.error(err); process.exit(1); });
