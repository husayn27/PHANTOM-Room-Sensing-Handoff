const p = require('/Users/shivam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core');
const fs = require('fs');
const path = require('path');

const tabs = [
  { id: 'page-command', name: '01_command_center', waitMs: 2500 },
  { id: 'page-spatial', name: '02_spatial_intelligence', waitMs: 2500 },
  { id: 'page-sensors', name: '03_sensor_monitoring', waitMs: 2500 },
  { id: 'page-explain', name: '04_ai_explainability', waitMs: 3000 },
  { id: 'page-history', name: '05_historical_analytics', waitMs: 2000 },
  { id: 'page-environment', name: '06_environment_management', waitMs: 2000 },
  { id: 'page-automation', name: '07_automation', waitMs: 2000 },
  { id: 'page-research', name: '08_research_benchmarking', waitMs: 2500 },
];

(async () => {
  const browser = await p.chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true
  });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1050 } });
  
  console.log('Navigating to PHANTOM Studio...');
  await page.goto('http://127.0.0.1:8776/');
  await page.waitForTimeout(3000);

  for (const t of tabs) {
    console.log(`Capturing view: ${t.name}...`);
    await page.click(`.tab-btn[data-tab="${t.id}"]`);
    await page.waitForTimeout(t.waitMs);
    const outPath = path.join(__dirname, 'docs', 'screenshots', `${t.name}.png`);
    await page.screenshot({ path: outPath });
    console.log(`Saved: ${outPath}`);
  }

  // Also capture a failure simulation on sensor monitoring page
  console.log('Capturing failure simulation state...');
  await page.click('.tab-btn[data-tab="page-sensors"]');
  await page.waitForTimeout(1000);
  await page.selectOption('#selCsiDrop', '0.5');
  await page.selectOption('#selBlindRadar', 'radar1');
  await page.waitForTimeout(2000);
  await page.screenshot({ path: path.join(__dirname, 'docs', 'screenshots', '09_sensor_failure_simulation.png') });

  // Reset failure
  await page.selectOption('#selCsiDrop', '0');
  await page.selectOption('#selBlindRadar', '');
  await page.click('#btnClearSim');
  await page.waitForTimeout(1000);

  await browser.close();
  console.log('All screenshots captured successfully.');
})();
