// DOM test for phantom_live9.html. States come from the real Live9 service on synthetic data
// (test_phantom_live9.dom_fixtures); no hardware, recordings or server.
const fs=require("fs"),vm=require("vm"),assert=require("assert"),{execFileSync}=require("child_process");
const html=fs.readFileSync(__dirname+"/phantom_live9.html","utf8"),nodes={};
const F=JSON.parse(execFileSync(process.env.PYTHON||"python3",["-c","import json,test_phantom_live9 as t;print(json.dumps(t.dom_fixtures()))"],
 {cwd:__dirname,encoding:"utf8",maxBuffer:64<<20}));
let draws=0;const strokes={};
const ctx=new Proxy({},{get:(t,k)=>k in t?t[k]:(...a)=>{if(k==="lineTo"||k==="fillRect")draws++;
 if(k==="lineTo"||k==="arc"){const s=k+" "+t.strokeStyle;strokes[s]=(strokes[s]||0)+1;}},set:(t,k,v)=>{t[k]=v;return true;}});
function node(){return {textContent:"",disabled:false,hidden:false,value:"",checked:false,className:"",children:[],attrs:{},clientWidth:600,
 append(...x){this.children.push(...x)},replaceChildren(...x){this.children=x},setAttribute(k,v){this.attrs[k]=v},getContext(){return ctx;}};}
for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes[id]=node();
let count=0;const check=(x,m)=>{assert(x,m);count++;};
const text=n=>[n.textContent,...n.children.map(text)].join(" ");
const settle=()=>new Promise(r=>setImmediate(r));
let reply=F.occupied,calls=[];
const ok=async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>reply};};
const context=vm.createContext({document:{getElementById:id=>nodes[id],createElement:()=>node()},window:{devicePixelRatio:2},setInterval:()=>{},fetch:ok});
vm.runInContext(html.match(/<script nonce="__TOKEN__">([\s\S]*?)<\/script>/)[1],context);
const render=s=>vm.runInContext("render("+JSON.stringify(s)+")",context);
// Line segments and arcs stroked in one colour while running code.
const stroked=(code,key)=>{for(const k in strokes)delete strokes[k];vm.runInContext(code,context);return strokes[key]||0;};
const posted=()=>{const c=calls[calls.length-1];return [c[0],JSON.parse(c[1].body),c[1].headers["X-Studio-Token"]];};

function accessibility(){
 // Every form control is wrapped in a label, every section is named by its heading, every canvas is a labelled image.
 for(const m of html.matchAll(/<(input|select)\b[^>]*id="([^"]+)"/g)){
  const at=m.index;check(html.lastIndexOf("<label",at)>html.lastIndexOf("</label>",at),`${m[2]} has no label`);}
 for(const [,id] of html.matchAll(/<section aria-labelledby="([^"]+)"/g))check(new RegExp(`<h2 id="${id}"`).test(html),`section heading ${id}`);
 for(const m of html.matchAll(/<canvas\b[^>]*>/g))check(/role="img"/.test(m[0])&&/aria-label="[^"]+"/.test(m[0]),m[0]);
 for(const m of html.matchAll(/<th\b[^>]*>/g))check(m[0].includes('scope="col"'),m[0]);
 for(const m of html.matchAll(/<div class="scroll"[^>]*>/g))check(/tabindex="0"/.test(m[0])&&/aria-label="[^"]+"/.test(m[0]),`keyboard-reachable ${m[0]}`);
 for(const id of ["trackState","estimate","estimateStable","calState"])check(new RegExp(`id="${id}"[^>]*aria-live="polite"`).test(html),`${id} live region`);
 check(/id="status" role="status"/.test(html)&&/id="simBanner" role="alert"/.test(html)&&/id="error" class="bad" role="alert"/.test(html));
 check(html.includes('<html lang="en">')&&html.includes('<nav aria-label="Dashboard sections">'));
 for(const [,href] of html.matchAll(/<a href="#([^"]+)"/g))check(href in nodes,`nav target ${href}`);
 check(/Building automation <span class="tag">SIMULATED<\/span>/.test(html)&&/Room view <span class="tag">ESTIMATED<\/span>/.test(html));
}

async function run(){
 accessibility();
 await settle();
 // Replay, person settled in the room.
 const o=F.occupied;
 check(nodes.status.textContent.startsWith("REPLAY · B01-05-ENTRY_EXIT-A01"));check(nodes.caveat.textContent.length>20);
 check(nodes.trackState.textContent==="OCCUPIED · STATIONARY"&&nodes.trackState.className==="big OCCUPIED");
 check(nodes.trackSince.textContent.includes("reliability HIGH")&&nodes.trackBasis.textContent===o.track.basis);
 check(nodes.supStatus.textContent==="NOMINAL"&&nodes.supHeadline.textContent.startsWith("Room occupied"));
 check(nodes.p8.textContent.startsWith("OCCUPIED")&&nodes.p8.className==="mid OCCUPIED");
 check(!nodes.referenceCard.hidden&&nodes.reference.textContent==="OCCUPIED"&&nodes.referenceInfo.textContent.includes("Planned cue times"));
 check(nodes.tally.textContent.includes(`tracker ${o.tally9.tracker}/${o.tally9.instants}`)&&nodes.tally.textContent.includes("not the evaluation"));
 check(nodes.radars.children.length===2&&text(nodes.radars).includes("Holding a person"));
 check(nodes.partial.hidden&&nodes.simBanner.hidden&&nodes.sourceHealth.textContent==="");
 check(nodes.timeline.attrs["aria-label"].includes("latest tracker OCCUPIED")&&nodes.timeline.attrs["aria-label"].includes("reference OCCUPIED"));
 check(nodes.timelineSpan.textContent.includes("50 s trial"));
 check(nodes.estimate.textContent.startsWith("ESTIMATED: "+o.spatial.estimate.summary));
 check(nodes.room.attrs["aria-label"].includes("Estimated zone")&&nodes.coverage.children.length===12&&nodes.roomCaveat.textContent.length>0);
 check(nodes.roomWidth.value===o.spatial.coverage.room.width_m);
 // Phase 10: stabilized estimate beside the raw one, zone-change counters and per-radar range debug.
 const so=o.spatial.stabilized,r1=so.radars.radar1;
 check(nodes.estimateStable.textContent.startsWith(`STABILIZED: ${so.label} · STILL mode`)&&nodes.estimateStable.textContent.includes(`has led for ${so.pending_s.toFixed(1)} of the 3.0 s needed to change`));
 check(nodes.stableInfo.textContent.startsWith("Mode STILL: the person is judged still")&&nodes.stableInfo.textContent.includes("3.0 s of sustained evidence and a range switch 6.0 s")&&nodes.stableInfo.textContent.includes("80% credible region"));
 check(nodes.stableRadars.children.length===2&&text(nodes.stableRadars).includes(`Radar 1: TRACKING at ${r1.range_m.toFixed(2)} ± ${r1.sigma_m.toFixed(2)} m`));
 check(nodes.zoneChanges.children.length===8&&text(nodes.zoneChanges).includes(`${o.spatial.zone_changes.raw.changes} in`)&&nodes.zoneBasis.textContent.includes("not an evaluation"));
 check(nodes.roomStable.attrs["aria-label"].startsWith(`Stabilized room estimate: ${so.label}, STILL mode`));
 check(nodes.range_radar1.attrs["aria-label"].includes(`filtered ${r1.range_m.toFixed(2)}`)&&nodes.cap_range_radar2.textContent.includes("latest stationary 1.50 m"));
 check(nodes.rangeBasis.textContent===o.spatial.range_debug_basis&&text(nodes.performance).includes("Phase 10 stabilized estimate"));
 let d0=draws;const outline=stroked("drawStable(current.spatial)","lineTo #ffe2cc");check(draws>d0,"stabilized map draws");
 {// The outline traces only the edges of credible cells that border a non-credible cell.
  const cm=o.spatial.coverage.cell_m,rm=o.spatial.coverage.room,k=(x,y)=>Math.round(x/cm)+","+Math.round(y/cm);
  const cred=new Set(so.cells.filter(c=>c[3]).map(c=>k(c[0],c[1])));let edges=0;
  for(const [x,y,,c] of so.cells){if(!c||x<-.6-1e-6||y<-.6-1e-6||x>rm.width_m+.6||y>rm.depth_m+.6)continue;const i=Math.round(x/cm),j=Math.round(y/cm);
   for(const [di,dj] of [[0,-1],[0,1],[-1,0],[1,0]])if(!cred.has((i+di)+","+(j+dj)))edges++;}
  check(so.cells.some(c=>!c[3])&&edges>0&&outline===edges,`credible outline ${outline} edges, expected ${edges}`);}
 {// One filtered arc per range component on the stabilized map, one white ring per engaged radar on the raw map.
  const comps=Object.values(so.radars).reduce((n,r)=>n+(r&&r.components||[]).length,0);
  check(comps>0&&stroked("drawStable(current.spatial)","arc #6fd3a8")===comps,"filtered range arcs");
  const engaged=Object.values(o.track.radars).filter(d=>d&&d.engaged&&d.distance_m!==null&&d.distance_m!==undefined).length;
  check(engaged>0&&stroked("drawRoom(current.spatial,current.track)","arc #ecf2fa")===engaged,"raw range rings");}
 {// The filtered line joins consecutive filtered points of the last 30 s that are at most 0.6 s apart.
  const g=o.spatial.range_debug.radar1,ok=i=>g.filtered[i]!==null&&g.filtered[i]!==undefined&&g.t[i]>=-30;let segs=0;
  for(let i=1;i<g.t.length;i++)if(ok(i)&&ok(i-1)&&g.t[i]-g.t[i-1]<=.6)segs++;
  d0=draws;const n=stroked("rangeChart('range_radar1',current.spatial.range_debug.radar1,'none')","lineTo #4cc38a");
  check(draws>d0&&segs>0&&n===segs,`filtered range line ${n} segments, expected ${segs}`);}
 check(vm.runInContext(`labelText(["BROAD"])+"|"+labelText(["North-west","South-west"])+"|"+labelText(null)`,context)==="Uncertain: broad region|Between North-west and South-west|No estimate");
 check(vm.runInContext(`radarText("radar2",{status:"AMBIGUOUS",components:[{range_m:1.5,weight:.6},{range_m:3.75,weight:.4}]})`,context)==="Radar 2: AMBIGUOUS between 1.50 m (60%) and 3.75 m (40%); drawn as both, not a jump");
 const ev=text(nodes.events);
 check(ev.includes("ENTRY")&&ev.includes("estimated time, confirmed")&&ev.includes("SIMULATED device"));
 check(nodes.events.children.length===o.events.length&&text(nodes.events.children[0]).includes("ENTRY"));
 check(nodes.eventLog.textContent.startsWith("Events are kept in memory only")&&nodes.eventLog.textContent.includes("Only real LIVE events are persisted"));
 check(nodes.analyticsCards.children.length===5&&text(nodes.analyticsCards).includes("1 entries · 0 exits"));
 check(nodes.stateBars.children.length===o.states.length&&nodes.analyticsBasis.textContent.includes("not ground truth"));
 check(nodes.healthSummary.textContent==="All checks passing."&&nodes.healthSummary.className==="good");
 check(text(nodes.streams).includes("Replay: streams come from the recorded trial"));
 check(nodes.devices.children.length===3&&text(nodes.devices).includes("Lighting (SIMULATED)")&&nodes.devices.children[0].children[1].textContent==="ON");
 check(nodes.commands.children.length>0&&text(nodes.delays).includes("vacant"));
 check(nodes.calState.textContent==="IDLE"&&nodes.calAccept.disabled&&!nodes.calStart.disabled);
 check(nodes.baselines.children.length===1&&text(nodes.baselines).includes("active"));
 check(nodes.historyInfo.textContent.startsWith("No acquisition history loaded")&&nodes.historyFigure.hidden);
 check(draws>0&&nodes.chart_radar1.attrs["aria-label"].includes("Radar 1 energy")&&nodes.cap_tilt.textContent.includes("2° placement check"));
 check(text(nodes.performance).includes("Phase 9 tracker")&&text(nodes.performance).includes(o.performance.host.machine));
 check(nodes.trial.children.length===o.trials.length&&nodes.trial.value==="B01-05-ENTRY_EXIT-A01");
 check(nodes.tamper.children.length===1+Object.keys(o.tamper.options).length&&nodes.tamper.value==="");
 check(!nodes.pause.disabled&&nodes.mode.value==="REPLAY");
 for(const r of o.history9)check(["VACANT","ENTERING","OCCUPIED","EXITING","UNKNOWN"].includes(r.state));

 // After the planned exit: vacancy confirmed, lights off.
 const x=F.after_exit;render({...x,generation:100});
 check(nodes.trackState.textContent==="VACANT"&&nodes.reference.textContent==="VACANT");
 check(text(nodes.events).includes("EXIT")&&text(nodes.analyticsCards).includes("1 entries · 1 exits"));
 check(!text(nodes.sessions).includes("No completed session yet"));
 check(nodes.devices.children[0].children[1].textContent==="OFF"&&nodes.devices.children[0].children[1].className==="mid VACANT");
 check(nodes.estimate.textContent==="No one detected, so no zone is estimated.");
 check(nodes.estimateStable.textContent==="No one detected, so no zone is estimated."&&nodes.stableRadars.children.length===0);
 check(nodes.roomStable.attrs["aria-label"]==="Stabilized room estimate: no estimate"&&text(nodes.zoneChanges).includes(`${x.spatial.zone_changes.stable.changes} in`));
 check(nodes.tally.textContent.includes(`tracker ${x.tally9.tracker}/${x.tally9.instants}`)&&nodes.timeline.attrs["aria-label"].includes("latest tracker VACANT"));
 nodes.eventFilter.value="tracker";nodes.eventFilter.onchange();
 check(nodes.events.children.length===x.events.filter(e=>e.source==="tracker").length);
 check(nodes.events.children.every(r=>r.children[1].textContent==="Occupancy"));
 nodes.eventFilter.value="";nodes.eventFilter.onchange();

 // Simulated tamper: flagged everywhere as SIMULATED, supervisor asks for attention.
 const t=F.tamper;render({...t,generation:101});
 check(!nodes.simBanner.hidden&&nodes.simBanner.textContent.includes("SIMULATED: RX board knocked"));
 check(nodes.healthSummary.className==="bad"&&nodes.healthSummary.textContent.startsWith(`${t.anomalies.active.length} active conditions; worst critical`));
 check(nodes.anomalies.children.length===t.anomalies.active.length&&nodes.anomalies.children.every(r=>text(r).includes("SIMULATED")));
 check(nodes.anomalies.children[0].children[0].className==="critical");
 const ts=t.spatial.stabilized;
 check(nodes.estimateStable.textContent.startsWith("STABILIZED: Uncertain: broad region")&&nodes.estimateStable.textContent.includes(`${vm.runInContext("labelText("+JSON.stringify(ts.pending)+")",context)} has led for`));
 check(nodes.supStatus.textContent==="ATTENTION"&&nodes.supStatus.className==="mid ATTENTION"&&nodes.supHeadline.textContent.includes("SIMULATED"));
 check(nodes.diagnoses.children.length===t.supervisor.diagnoses.length&&nodes.diagnoses.children.every(r=>text(r).includes("SIMULATED")));
 check(nodes.supRel.textContent==="LOW"&&nodes.supReasons.children.length>0&&nodes.recommendations.children.length>0);
 check(nodes.tamper.value==="jolt"&&nodes.tamperInfo.textContent.includes("SIMULATED: RX board knocked")&&nodes.tamperInfo.textContent.includes("running for"));
 const tev=text(nodes.events);check(tev.includes("Raised: BOARD HANDLED")&&tev.includes("Tamper simulation: jolt"));
 check(nodes.calStart.disabled);
 nodes.eventFilter.value="anomaly";nodes.eventFilter.onchange();
 check(nodes.events.children.length===t.events.filter(e=>e.source==="anomaly").length&&nodes.events.children.every(r=>text(r).includes("SIMULATED")));
 nodes.eventFilter.value="";nodes.eventFilter.onchange();

 // Calibration review: accept is the only way forward and is sent with the token.
 const v=F.review;reply=v;render({...v,generation:102});
 check(nodes.calState.textContent==="REVIEW"&&nodes.calState.className==="mid NOMINAL");
 check(!nodes.calAccept.disabled&&!nodes.calDiscard.disabled&&nodes.calCancel.disabled&&nodes.calStart.disabled);
 check(nodes.calChecks.children.length===v.calibration.guide.checks.length&&nodes.calChecks.children.every(r=>r.children[1].textContent==="pass"));
 check(nodes.calCandidate.textContent.startsWith("Candidate: RX tilt")&&nodes.calDetail.textContent.includes("Accept to make this the active baseline"));
 check(nodes.calRule.textContent.includes("does not make the occupancy models valid at a new placement"));
 calls=[];nodes.calAccept.onclick();await settle();
 let [url,body,tok]=posted();check(url==="/api/calibration"&&body.decision==="accept"&&tok==="__TOKEN__");

 // Every control sends the expected request.
 nodes.boundaryRule.checked=true;nodes.applyTracker.onclick();await settle();
 [url,body]=posted();check(url==="/api/tracker"&&body.boundary_rule===true);
 nodes.autoFallback.checked=false;nodes.applyFallback.onclick();await settle();
 [url,body]=posted();check(url==="/api/fallback"&&body.auto===false);
 nodes.timescale.value="live";nodes.applyTimescale.onclick();await settle();
 [url,body]=posted();check(url==="/api/automation"&&body.timescale==="live");
 nodes.roomWidth.value="6.5";nodes.doorWall.value="east";nodes.applyRoom.onclick();await settle();
 [url,body]=posted();check(url==="/api/room"&&body.room.width_m===6.5&&body.room.door.wall==="east"&&body.room.sensors.radar1.x_m===v.spatial.coverage.room.sensors.radar1.x_m);
 nodes.tamper.value="csi_frozen";nodes.applyTamper.onclick();await settle();
 [url,body]=posted();check(url==="/api/tamper"&&body.kind==="csi_frozen");
 nodes.calEmpty.checked=true;nodes.calPlaced.checked=false;nodes.calNote.value="after move";nodes.calStart.onclick();await settle();
 [url,body]=posted();check(url==="/api/calibrate"&&body.room_empty===true&&body.placement_final===false&&body.note==="after move");
 nodes.resetAnalytics.onclick();await settle();[url,body]=posted();check(url==="/api/analytics"&&body.reset===true);
 nodes.mode.value="REPLAY";nodes.trial.value="B01-02-STATIONARY-A01";nodes.speed.value="2";nodes.applyMode.onclick();await settle();
 [url,body]=posted();check(url==="/api/mode"&&body.mode==="REPLAY"&&body.trial==="B01-02-STATIONARY-A01"&&body.speed===2);

 // LIVE with both boards unplugged, plus a loaded acquisition history.
 const d=F.live_down,h=F.history;reply=d;render({...d,generation:103,acquisition_history:h});
 check(nodes.status.textContent.startsWith("LIVE · read-only tail of"));
 check(nodes.sourceHealth.className==="warn"&&nodes.sourceHealth.textContent.includes("TX board (radar 1): NO LIVE DATA · collector link disconnected"));
 check(nodes.sourceHealth.textContent.includes("Check the USB cables"));
 check(nodes.referenceCard.hidden&&nodes.pause.disabled&&nodes.tally.textContent==="");
 check(nodes.trackState.textContent==="UNKNOWN"&&nodes.trackState.className==="big UNKNOWN");
 check(nodes.supStatus.textContent==="FAULT"&&nodes.supHeadline.textContent.includes("UNKNOWN"));
 check(nodes.healthSummary.textContent.startsWith(`${d.anomalies.active.length} active conditions; worst critical`));
 check(text(nodes.streams).includes("collector link disconnected · last fault: could not open port")&&text(nodes.streams).includes("last sample none in the buffer"));
 check(text(nodes.radars).includes("No fresh data")&&nodes.devices.children[0].children[1].textContent!=="OFF");
 check(nodes.cap_range_radar1.textContent.includes("No radar frames in the last 30 s")&&nodes.cap_range_radar1.textContent.includes("no filtered range in use"));
 check(nodes.historyInfo.textContent.includes("hash chain verified")&&nodes.historyInfo.textContent.includes("read-only")&&!nodes.historyFigure.hidden);
 check(nodes.historyLinks.children.length===2&&text(nodes.historyLinks.children[0]).includes("disconnected since"));
 check(nodes.historyLinks.children[1].children[4].className==="good");
 check(text(nodes.historyNotes).includes("TX board")&&text(nodes.historyAnomalies).includes("LINK:radar1"));
 check(nodes.historyTrials.children.length===h.trials.length&&text(nodes.historyTrials).includes("Event trial: never trained on"));
 check(nodes.historyCaveat.textContent.startsWith("EXPLORATORY UNLABELED HISTORY")&&nodes.historyCaveat.textContent.includes("not measurements"));
 check(nodes.historyTimeline.attrs["aria-label"].includes("system estimates")&&text(nodes.historyAnalytics).includes("Unknown time"));
 render({...d,generation:104,acquisition_history:h});check(nodes.historyLinks.children.length===2);
 render({...d,generation:105,acquisition_history:h,event_log:{path:"/data/events.jsonl",persisted_entries:3,rule:"Only real LIVE events are persisted"},
  events:d.events.map(e=>({...e,persisted:true}))});
 check(nodes.eventLog.textContent.startsWith("3 entries saved to /data/events.jsonl (append-only, hash-chained)")&&text(nodes.events).includes("saved"));
 render({...d,generation:106,acquisition_history:null});check(nodes.historyFigure.hidden&&nodes.historyLinks.children.length===0);

 // A failed action shows the error and resyncs controls to the server state.
 context.fetch=async()=>({ok:false,json:async()=>({error:"Tamper simulation needs a decision; wait for data"})});
 nodes.tamper.value="vibration";nodes.applyTamper.onclick();await settle();
 check(nodes.error.textContent.includes("wait for data")&&nodes.tamper.value==="");

 // Losing the service never leaves a stale room state on screen.
 context.fetch=async()=>{throw Error("Disconnected");};
 await vm.runInContext("request()",context);
 check(nodes.status.textContent==="Disconnected · room state UNKNOWN"&&nodes.trackState.textContent==="UNKNOWN"&&nodes.radars.children.length===0);
 check(nodes.p8.textContent==="UNKNOWN"&&nodes.trackBasis.textContent.includes("disconnected"));
 check(nodes.estimate.textContent.startsWith("Dashboard disconnected")&&nodes.estimateStable.textContent.startsWith("Dashboard disconnected")&&nodes.stableRadars.children.length===0);
 console.log(JSON.stringify({passed:true,assertions:count,scope:"Software-only phase 9 dashboard DOM"}));
}
run().catch(e=>{console.error(e);process.exitCode=1});
