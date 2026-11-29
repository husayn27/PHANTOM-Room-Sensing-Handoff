// DOM test for phantom_live9.html. States come from the real Live9 service on synthetic data
// (test_phantom_live9.dom_fixtures); no hardware, recordings or server.
const fs=require("fs"),vm=require("vm"),assert=require("assert"),{execFileSync}=require("child_process");
const html=fs.readFileSync(__dirname+"/phantom_live9.html","utf8"),nodes={};
const F=JSON.parse(execFileSync(process.env.PYTHON||"python3",["-c","import json,test_phantom_live9 as t;print(json.dumps(t.dom_fixtures()))"],
 {cwd:__dirname,encoding:"utf8",maxBuffer:64<<20}));
let draws=0;
const ctx=new Proxy({},{get:(t,k)=>k in t?t[k]:(...a)=>{if(k==="lineTo"||k==="fillRect")draws++;},set:(t,k,v)=>{t[k]=v;return true;}});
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
const posted=()=>{const c=calls[calls.length-1];return [c[0],JSON.parse(c[1].body),c[1].headers["X-Studio-Token"]];};

function accessibility(){
 // Every form control is wrapped in a label, every section is named by its heading, every canvas is a labelled image.
 for(const m of html.matchAll(/<(input|select)\b[^>]*id="([^"]+)"/g)){
  const at=m.index;check(html.lastIndexOf("<label",at)>html.lastIndexOf("</label>",at),`${m[2]} has no label`);}
 for(const [,id] of html.matchAll(/<section aria-labelledby="([^"]+)"/g))check(new RegExp(`<h2 id="${id}"`).test(html),`section heading ${id}`);
 for(const m of html.matchAll(/<canvas\b[^>]*>/g))check(/role="img"/.test(m[0])&&/aria-label="[^"]+"/.test(m[0]),m[0]);
 for(const m of html.matchAll(/<th\b[^>]*>/g))check(m[0].includes('scope="col"'),m[0]);
 for(const m of html.matchAll(/<div class="scroll"[^>]*>/g))check(/tabindex="0"/.test(m[0])&&/aria-label="[^"]+"/.test(m[0]),`keyboard-reachable ${m[0]}`);
 for(const id of ["trackState","estimate","calState"])check(new RegExp(`id="${id}"[^>]*aria-live="polite"`).test(html),`${id} live region`);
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
 console.log(JSON.stringify({passed:true,assertions:count,scope:"Software-only phase 9 dashboard DOM"}));
}
run().catch(e=>{console.error(e);process.exitCode=1});
