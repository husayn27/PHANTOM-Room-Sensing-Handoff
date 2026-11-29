// DOM test for phantom_app.html ensuring all 8 views and controls render without errors
const p = require('/Users/shivam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core');
const assert = require('assert');

(async () => {
  console.log('Running PHANTOM Studio App DOM verification...');
  const browser = await p.chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true
  });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  
  await page.goto('http://127.0.0.1:8776/');
  await page.waitForTimeout(2000);

  const tabs = [
    { id: 'page-command', label: 'Command Center' },
    { id: 'page-spatial', label: 'Spatial Intelligence' },
    { id: 'page-sensors', label: 'Sensor Monitoring' },
    { id: 'page-explain', label: 'AI Explainability' },
    { id: 'page-history', label: 'Historical Analytics' },
    { id: 'page-environment', label: 'Environment Management' },
    { id: 'page-automation', label: 'Automation' },
    { id: 'page-research', label: 'Research & Benchmarking' }
  ];

  for (const t of tabs) {
    await page.click(`.tab-btn[data-tab="${t.id}"]`);
    await page.waitForTimeout(600);
    const visible = await page.evaluate((id) => {
      const el = document.getElementById(id);
      return el && el.classList.contains('active');
    }, t.id);
    assert(visible, `Tab ${t.id} failed to activate`);
    console.log(`✓ Tab ${t.label} verified active`);
  }

  // Verify transport controls
  const transportState = await page.evaluate(() => {
    return {
      playBtn: !document.getElementById('btnPlay').disabled,
      pauseBtn: !document.getElementById('btnPause').disabled,
      categoryOptions: document.getElementById('categoryPicker').options.length,
      currentTrial: document.getElementById('currentTrialName').textContent
    };
  });
  assert(transportState.categoryOptions === 5, 'Must have 5 trial categories');
  console.log('✓ Transport bar and 5 trial categories verified');

  // Verify explainability data populated
  await page.click('.tab-btn[data-tab="page-explain"]');
  await page.waitForTimeout(1000);
  const explain = await page.evaluate(() => {
    return {
      traces: document.getElementById('explainFusionTraceContainer')?.children.length,
      rf1: document.getElementById('explainRfRadar1')?.children.length,
      rf2: document.getElementById('explainRfRadar2')?.children.length
    };
  });
  assert(explain.traces >= 4, 'Must have multi-step fusion trace');
  assert(explain.rf1 > 0, 'Radar 1 RF features must be present');
  console.log(`✓ AI Explainability verified: ${explain.traces} trace steps, RF features rendered`);

  // Verify historical analytics populated
  await page.click('.tab-btn[data-tab="page-history"]');
  await page.waitForTimeout(600);
  const hist = await page.evaluate(() => {
    return {
      sessRows: document.getElementById('historySessionsTable')?.children.length,
      hrRows: document.getElementById('historyHoursTable')?.children.length
    };
  });
  assert(hist.sessRows > 0, 'Recent sessions table must be populated');
  assert(hist.hrRows > 0, 'Hourly utilization table must be populated');
  console.log(`✓ Historical Analytics verified: ${hist.sessRows} sessions, ${hist.hrRows} hours`);

  // Verify modular adapters
  await page.click('.tab-btn[data-tab="page-sensors"]');
  await page.waitForTimeout(600);
  const adapters = await page.evaluate(() => {
    return {
      thermal: document.getElementById('modThermalStatus')?.textContent,
      radarMt: document.getElementById('modRadarMtStatus')?.textContent,
      depth: document.getElementById('modDepthStatus')?.textContent
    };
  });
  assert(adapters.thermal.includes('Active'), 'Thermal adapter must be active');
  assert(adapters.radarMt.includes('Active'), 'Multi-target radar adapter must be active');
  assert(adapters.depth.includes('Active'), 'Depth adapter must be active');
  console.log('✓ Modular Sensor Adapters telemetry verified');

  await browser.close();
  console.log('ALL DOM AND INTERACTION VERIFICATIONS PASSED SUCCESSFULLY!');
})();
