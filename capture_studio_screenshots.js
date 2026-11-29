const p = require('/Users/shivam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core');

(async () => {
  const browser = await p.chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

  // 1. Command Center in Replay Mode
  await page.goto('http://127.0.0.1:8776/');
  await page.waitForTimeout(2000);
  await page.screenshot({ path: '/Users/shivam/esp/phantom-hardware/docs/screenshots/01_command_center_replay.png' });
  console.log('Saved 01_command_center_replay.png');

  // 2. Spatial Intelligence
  await page.click('.tab-btn[data-tab="page-spatial"]');
  await page.waitForTimeout(1500);
  await page.screenshot({ path: '/Users/shivam/esp/phantom-hardware/docs/screenshots/02_spatial_intelligence.png' });
  console.log('Saved 02_spatial_intelligence.png');

  // 3. AI Explainability
  await page.click('.tab-btn[data-tab="page-explain"]');
  await page.waitForTimeout(1500);
  await page.screenshot({ path: '/Users/shivam/esp/phantom-hardware/docs/screenshots/03_ai_explainability.png' });
  console.log('Saved 03_ai_explainability.png');

  // 4. Research & Uncertainty
  await page.click('.tab-btn[data-tab="page-research"]');
  await page.waitForTimeout(1500);
  // Trigger uncertainty report if not yet rendered
  const uncertBtn = await page.$('#btnRunUncertainty');
  if (uncertBtn) {
    await uncertBtn.click();
    await page.waitForTimeout(2000);
  }
  await page.screenshot({ path: '/Users/shivam/esp/phantom-hardware/docs/screenshots/04_research_uncertainty.png' });
  console.log('Saved 04_research_uncertainty.png');

  // 5. Simulated Live Mode Active
  await page.click('.tab-btn[data-tab="page-command"]');
  await page.waitForTimeout(500);
  await page.click('#btnSimLive');
  await page.waitForFunction(() => document.getElementById('modeBadge').textContent === 'SIMULATED LIVE', { timeout: 10000 });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: '/Users/shivam/esp/phantom-hardware/docs/screenshots/05_simulated_live_active.png' });
  console.log('Saved 05_simulated_live_active.png');

  // Exit Simulated Live cleanly
  await page.click('#btnSimLive');
  await page.waitForFunction(() => document.getElementById('modeBadge').textContent.includes('REPLAY'), { timeout: 10000 });
  await page.waitForTimeout(1000);

  await browser.close();
  console.log('All screenshots captured successfully.');
})();
