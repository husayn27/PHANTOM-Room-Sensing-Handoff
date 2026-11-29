// Verification script for PHANTOM Studio in LIVE (HARDWARE) mode
const p = require('/Users/shivam/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core');
const assert = require('assert');

(async () => {
  console.log('Testing PHANTOM Studio in LIVE (HARDWARE) mode...');
  const browser = await p.chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true
  });
  const page = await browser.newPage({ viewport: { width: 1680, height: 1050 } });

  await page.goto('http://127.0.0.1:8776/');
  await page.waitForTimeout(2000);

  // If in REPLAY mode, click Switch to Live Hardware button
  const currentBadge = await page.textContent('#modeBadge');
  if (!currentBadge.includes('LIVE')) {
    console.log('App currently in', currentBadge, 'mode. Switching to LIVE (HARDWARE)...');
    await page.click('#btnLiveHw');
    await page.waitForFunction(() => {
      const b = document.getElementById('modeBadge');
      return b && b.textContent.includes('LIVE (HARDWARE)');
    }, { timeout: 10000 });
  }

  // 1. Verify Mode Badge and Transport Bar
  const badgeText = await page.textContent('#modeBadge');
  console.log('Mode Badge:', badgeText);
  assert(badgeText.includes('LIVE (HARDWARE)'), 'Mode badge must be LIVE (HARDWARE)');

  const trialText = await page.textContent('#currentTrialName');
  console.log('Current Stream:', trialText);
  assert(trialText.includes('Physical Hardware'), 'Must indicate Physical Hardware');

  const sessionTime = await page.textContent('#sessionTimeDisplay');
  console.log('Session Time:', sessionTime);
  assert(sessionTime.includes('LIVE'), 'Session time must indicate LIVE');

  // 2. Command Center (Page 1)
  await page.click('.tab-btn[data-tab="page-command"]');
  await page.waitForTimeout(4000); // Wait for live ticks to populate DOM

  const decPill = await page.textContent('#decisionPill');
  console.log('Decision Pill:', decPill);
  assert(decPill === 'STATIONARY' || decPill === 'WALKING' || decPill === 'EMPTY', 'Valid decision pill');

  const cmdState = await page.evaluate(() => {
    return {
      trackState: document.getElementById('cmdTrackState')?.textContent,
      phase8Label: document.getElementById('cmdP8Label')?.textContent,
      phase8Probs: document.getElementById('cmdP8Probs')?.textContent,
      hvacState: document.getElementById('cmdDevHvac')?.textContent,
      lightState: document.getElementById('cmdDevLight')?.textContent,
      secState: document.getElementById('cmdDevSec')?.textContent,
      radarSummary: document.getElementById('cmdRadarSummary')?.textContent?.replace(/\s+/g, ' ').trim(),
    };
  });
  console.log('Command Center Telemetry:', cmdState);
  assert(cmdState.phase8Label.includes('STATIONARY') || cmdState.phase8Label.includes('OCCUPIED'), 'P8 must show occupant');

  await page.screenshot({ path: 'docs/screenshots/live_hardware_command_center.png', fullPage: false });
  console.log('✓ Captured live Command Center screenshot');

  // 3. Multi-Radar Spatial Intelligence (Page 2)
  await page.click('.tab-btn[data-tab="page-spatial"]');
  await page.waitForTimeout(1500);
  const spatialInfo = await page.evaluate(() => {
    return {
      roomCanvas: !!document.getElementById('roomCanvas'),
      stableCanvas: !!document.getElementById('roomStableCanvas'),
      range1: !!document.getElementById('canvasRange1'),
      range2: !!document.getElementById('canvasRange2'),
    };
  });
  console.log('Spatial Intelligence Info:', spatialInfo);
  assert(spatialInfo.roomCanvas, 'Spatial roomCanvas must be present');
  await page.screenshot({ path: 'docs/screenshots/live_hardware_spatial.png', fullPage: false });
  console.log('✓ Captured live Spatial screenshot');

  // 4. Sensor Telemetry (Page 3)
  await page.click('.tab-btn[data-tab="page-sensors"]');
  await page.waitForTimeout(1500);
  const sensorCharts = await page.evaluate(() => {
    return {
      r1: !!document.getElementById('chartRadar1'),
      r2: !!document.getElementById('chartRadar2'),
      rssi: !!document.getElementById('chartRssi'),
      tilt: !!document.getElementById('chartTilt'),
      modThermal: document.getElementById('modThermalStatus')?.textContent,
    };
  });
  console.log('Sensor Health Telemetry Charts:', sensorCharts);
  assert(sensorCharts.r1 && sensorCharts.r2 && sensorCharts.rssi && sensorCharts.tilt, 'All sensor charts present');
  await page.screenshot({ path: 'docs/screenshots/live_hardware_sensors.png', fullPage: false });
  console.log('✓ Captured live Sensors screenshot');

  // 5. AI Explainability (Page 4)
  await page.click('.tab-btn[data-tab="page-explain"]');
  await page.waitForTimeout(2000);
  const explainState = await page.evaluate(() => {
    return {
      cnnConv1: !!document.getElementById('canvasCnnConv1'),
      cnnConv2: !!document.getElementById('canvasCnnConv2'),
      cnnPooled: !!document.getElementById('canvasCnnPooled'),
      traceCount: document.getElementById('explainFusionTraceContainer')?.children.length,
      rf1: !!document.getElementById('explainRfRadar1'),
      rf2: !!document.getElementById('explainRfRadar2'),
      rfCsi: !!document.getElementById('explainRfCsi'),
    };
  });
  console.log('Explainability State:', explainState);
  assert(explainState.traceCount === 5, 'Must have 5 fusion trace steps');
  assert(explainState.cnnConv1 && explainState.cnnConv2, 'CNN conv canvases present');
  await page.screenshot({ path: 'docs/screenshots/live_hardware_explainability.png', fullPage: false });
  console.log('✓ Captured live Explainability screenshot');

  // 6. Automation (Page 7)
  await page.click('.tab-btn[data-tab="page-automation"]');
  await page.waitForTimeout(1500);
  const autoState = await page.evaluate(() => {
    return {
      hvacBadge: document.getElementById('autoHvacBadge')?.textContent,
      lightBadge: document.getElementById('autoLightBadge')?.textContent,
      autoGrid: !!document.getElementById('autoEventsTable'),
    };
  });
  console.log('Automation State:', autoState);
  await page.screenshot({ path: 'docs/screenshots/live_hardware_automation.png', fullPage: false });
  console.log('✓ Captured live Automation screenshot');

  await browser.close();
  console.log('ALL LIVE HARDWARE DOM VERIFICATIONS PASSED SUCCESSFULLY!');
})();
