"""Export a standalone trial viewer from the measured streaming replay."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'live-path-replay.json').read_text())
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PHANTOM · Recorded room trials</title><style>
body{max-width:780px;margin:5vh auto;padding:20px;font:17px/1.55 system-ui;color:#14322f;background:#f4f6ef}h1{font-size:2.4rem;line-height:1.15}select,button{font:inherit;padding:6px}canvas,input{width:100%;display:block;margin:15px 0}h2{margin:26px 0 0}small{display:block}output{font-size:1.5rem;font-weight:bold}</style>
<main><p>PHANTOM / Recorded CSI</p><h1>Room motion replay</h1><label for="trial">Recorded trial</label> <select id="trial"></select><p id="details"></p>
<output id="prediction"></output><canvas id="timeline" width="768" height="64" aria-label="Decision timeline"></canvas>
<small>Gray · collecting signal &nbsp; Green · quiet &nbsp; Orange · movement</small>
<label for="clock">Replay time</label><input type="range" min="0" step=".05" id="clock"><button id="play">Play</button> <span id="time"></span>
<h2>What was measured</h2><p>One receiver recorded the transmitter during these December 1 trials. Each decision uses four seconds of CSI. The room labels came from the operator. A quiet result leaves occupancy unknown.</p></main>
<script>
const rows=ROWS,el=id=>document.getElementById(id),trial=el('trial'),clock=el('clock'),canvas=el('timeline'),ctx=canvas.getContext('2d');
let timer=null;
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
function render(){const r=rows[trial.selectedIndex],t=+clock.value;
const labelAt=x=>{const d=r.decisions.filter(a=>a[0]<=x).at(-1);return d&&x-d[0]<1.5?d[1]:'Collecting'};
el('prediction').textContent=labelAt(t);el('time').textContent=t.toFixed(1)+' / '+r.seconds+' s';
for(let x=0;x<canvas.width;x++){const l=labelAt(x*r.seconds/canvas.width);ctx.fillStyle=l==='Moving'?'#db7b36':l==='Quiet'?'#4b9a80':'#b9bfba';ctx.fillRect(x,10,1,40)}
ctx.fillStyle='#162d29';ctx.fillRect(t/r.seconds*(canvas.width-3),4,3,52)}
function select(){stop();const r=rows[trial.selectedIndex];clock.max=r.seconds;clock.value=0;el('details').textContent=r.packets+' valid frames · '+r.valid_hz+' packets/s · '+r.moving+' moving and '+r.quiet+' quiet decisions';render()}
rows.forEach(r=>trial.add(new Option(r.scenario)));trial.onchange=select;clock.oninput=render;el('play').onclick=()=>{if(timer){stop();return}if(+clock.value>=+clock.max)clock.value=0;const start=performance.now()-clock.value*1000;el('play').textContent='Pause';timer=setInterval(()=>{clock.value=Math.min(+clock.max,(performance.now()-start)/1000);render();if(+clock.value>=+clock.max)stop()},50)};select();
</script></html>"""
(ROOT/'Room-Replay.html').write_text(page.replace('ROWS',json.dumps(rows).replace('<','\\u003c')))
