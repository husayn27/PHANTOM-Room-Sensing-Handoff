// DOM fixtures only, no hardware, recordings or server.
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(__dirname+"/phantom_live8.html","utf8"),nodes={};
let draws=0;
const ctx=new Proxy({},{get:(t,k)=>k in t?t[k]:(...a)=>{if(k==="lineTo")draws++;},set:(t,k,v)=>{t[k]=v;return true;}});
function node(){return {textContent:"",disabled:false,hidden:false,value:"",checked:false,className:"",children:[],attrs:{},clientWidth:600,
 append(...x){this.children.push(...x)},replaceChildren(...x){this.children=x},setAttribute(k,v){this.attrs[k]=v},getContext(){return ctx;}};}
for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes[id]=node();
let count=0;const check=(x,m)=>{assert(x,m);count++;};
const radar=(p)=>({label:p>=.5?"STATIONARY":"EMPTY",p_occupied:p,confidence:.9,probabilities:{EMPTY:1-p,STATIONARY:p,WALKING:0},
 info:{steps:20,presence:p>=.5?1:0,moving_energy:3,stationary_energy:p>=.5?90:4},reason:null});
const decision={label:"STATIONARY",occupancy:"OCCUPIED",confidence:.92,probabilities:{EMPTY:.01,STATIONARY:.92,WALKING:.07},
 reliability:"MEDIUM",mode:"FULL",missing:[],basis:"radar occupancy (any radar), radar+CSI activity",compute_ms:30,
 disagreement:{radars:true,csi_vs_radar:false},explanation:["Decision: STATIONARY","Radar 1 sees no one","Radars disagree"],
 experts:{radar1:radar(0),radar2:radar(.95),csi1:{label:"STATIONARY",p_occupied:.63,confidence:.63,info:{packets:20,expected:20,motion:.02,rssi:-67},reason:null}},
 context:{light:{state:"DARK",level_adc:17,dark_fraction:.78},accelerometer:{vibration_std:.01,tilt_deg:.2,disturbed:false,moved:false},flags:["LIGHTS_OFF"]}};
const series={radar1:{t:[-2,-1.9,-1.8],moving:[0,0,0],stationary:[20,19,18],presence:[0,0,0]},radar2:{t:[-2,-1.9,-1.8],moving:[10,0,20],stationary:[100,100,100],presence:[1,1,1]},
 csi1:{t:[-2,-1.8],motion:[null,.02],rssi:[-67,-67]},accelerometer1:{t:[-1],magnitude:[9.37],tilt_deg:[.2]},light1:{t:[-1],adc:[17],dark_threshold:20}};
const metrics=(f,fe,u)=>({macro_f1:f,occupancy_accuracy:1,false_empty_rate:fe,unknown_rate:u});
const evaluation={run:"fixture",status:"EXPLORATORY_WITHIN_SESSION",caveat:"Fixture caveat.",exploratory:"Designed after B02-06.",basis:"LOBO",windows:54,
 csi_variant:"dynamic",latency_ms:27.7,latency_host:{machine:"arm64"},
 static:[{scenario:"recorded",simulated:false,description:"Recorded data, unmodified",methods:{p7_dual_cnn:metrics(1,0,0),p7_full_rf:metrics(.91,0,.09),adaptive:metrics(1,0,0)}},
  {scenario:"sim_radar1_missing",simulated:true,description:"SIMULATED: radar 1 stream removed",methods:{p7_dual_cnn:metrics(0,0,1),p7_full_rf:metrics(0,0,1),adaptive:metrics(.96,.03,0)}}],
 events:[{recording_id:"B02-06-ENVIRONMENT-A01",reference:"OCCUPIED",windows:6,agreement:{p7_dual_cnn:0,adaptive:1}},
  {recording_id:"B02-05-ENTRY_EXIT-A01",reference:"VACANT",interval_s:[36,48],windows:3,agreement:{p7_dual_cnn:1,adaptive:.33}}]};
const tally={windows:3,adaptive:3,baseline:0,class_windows:0,adaptive_class:0,baseline_class:0,adaptive_unknown:0,baseline_unknown:0};
const state={mode:"REPLAY",generation:1,status:"EXPLORATORY_WITHIN_SESSION",caveat:"Exploratory.",error:null,decision,decision_age_s:.3,stale_reason:null,
 baseline:{label:"EMPTY",occupancy:"VACANT",confidence:.99,model:"dual_radar-cnn",in_sample:false,compute_ms:50},
 reference:{label:null,occupancy:"OCCUPIED",basis:"Declared people count"},
 strategies:{any_radar:{label:"STATIONARY",occupancy:"OCCUPIED",basis:"any radar",confidence:.9},mean:{label:"STATIONARY",occupancy:"OCCUPIED",basis:"mean",confidence:.57},
  firmware_or:{label:"STATIONARY",occupancy:"OCCUPIED",basis:"firmware",confidence:1}},
 history:[{t:-2,occupancy:"OCCUPIED",label:"STATIONARY",reliability:"MEDIUM",mode:"FULL",disagree:true,baseline:"VACANT",reference:"OCCUPIED"}],series,
 simulation:{missing:[],csi_drop:0,blind:null,active:false,descriptions:[],sensors:["radar1","radar2","csi1","accelerometer1","light1"],csi_drops:[0,.3,.5],blind_available:true},
 replay:{recording_id:"B02-06-ENVIRONMENT-A01",activity:"ENVIRONMENT",block:2,kind:"event",label:"STATIONARY",count:1,notes:"one person",duration_s:30,position_s:12.5,
  speed:1,paused:false,cycle:1,model_set:"final",tally,previous_tally:{...tally,windows:23,adaptive:23},in_sample_baseline:false,experts_basis:"Final experts"},
 live_available:true,trials:[{recording_id:"B01-02-STATIONARY-A01",kind:"static",block:1,model_set:"holdout-B01"},{recording_id:"B02-06-ENVIRONMENT-A01",kind:"event",block:2,model_set:"final"}],
 speeds:[1,2,4],source:{path:"fixture",tails:{radar1:{caught_up:true,entries_verified:5,verified_from_index:10}},errors:{},streams:null,
  links:{radar1:{board:"TX board (radar 1)",state:"connected",packet_age_s:.1,last_fault:null}}},
 performance:{engine_ms:{last:30,median:31,p95:40,n:10},baseline_ms:{last:50,median:51,p95:60,n:10},tick_ms:{last:90,median:91,p95:100,n:10},cpu_percent:9.5,
  memory:{mb:440,kind:"peak RSS"},decision_interval_s:1,host:{python:"3.11",numpy:"2",sklearn:"1.8.0",machine:"aarch64"},threads:5},
 baseline_loaded:true,evaluation,deployment:{}};
let calls=[];
const context=vm.createContext({document:{getElementById:id=>nodes[id],createElement:()=>node()},window:{devicePixelRatio:2},
 setInterval:()=>{},fetch:async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>state};}});
vm.runInContext(html.match(/<script nonce="__TOKEN__">([\s\S]*?)<\/script>/)[1],context);
const render=s=>vm.runInContext("render("+JSON.stringify(s)+")",context);
const text=n=>[n.textContent,...n.children.map(text)].join(" ");
async function run(){
 await new Promise(r=>setImmediate(r));
 check(nodes.occupancy.textContent==="OCCUPIED"&&nodes.occupancy.className==="big OCCUPIED");
 check(nodes.reliability.textContent.includes("MEDIUM")&&nodes.reliability.className==="MEDIUM");
 check(nodes.activity.textContent==="STATIONARY");check(nodes.confidence.textContent.includes("uncalibrated"));
 check(nodes.probabilities.children.length===3);
 check(nodes.baseline.textContent==="VACANT · EMPTY"&&!nodes.baselineInfo.textContent.includes("IN-SAMPLE"));
 check(!nodes.referenceCard.hidden&&nodes.reference.textContent==="OCCUPIED");
 check(nodes.tally.textContent.includes("Phase 8 3/3")&&nodes.tally.textContent.includes("phase 7 0/3")&&nodes.tally.textContent.includes("23/23"));
 check(nodes.tally.textContent.includes("not the evaluation"));
 check(nodes.disagreement.className==="warn"&&nodes.disagreement.textContent.includes("One radar detecting a person"));
 check(nodes.explanation.children.length===3);
 check(nodes.experts.children.length===5);check(text(nodes.experts).includes("DARK"));check(text(nodes.experts).includes("Never votes on occupancy"));
 check(nodes.strategies.children.length===5);check(text(nodes.strategies).includes("Phase 7 dual-radar CNN (original)"));
 check(draws>0);check(nodes.chart_radar1.attrs["aria-label"].includes("Radar 1 energy"));
 check(nodes.cap_light.textContent.includes("dark threshold 20")&&nodes.cap_light.textContent.includes("context only"));
 check(nodes.timeline.attrs["aria-label"].includes("phase 7 VACANT"));check(nodes.timelineSpan.textContent.includes("30 s trial"));
 check(nodes.simBanner.hidden);check(nodes.status.textContent.startsWith("REPLAY · B02-06"));
 check(nodes.sourceHealth.className==="muted"&&nodes.sourceHealth.textContent.includes("receiving"));
 check(nodes.evalStatic.children.length===2&&nodes.evalEvents.children.length===2);
 const simRow=text(nodes.evalStatic.children[1]);
 check(simRow.includes("SIMULATED: radar 1")&&!simRow.includes("SIMULATED: SIMULATED"));check(simRow.includes("No decision: UNKNOWN for 100%"));
 check(text(nodes.evalEvents).includes("36–48 s planned cue"));check(nodes.evalCaveat.textContent.includes("Designed after B02-06"));
 check(text(nodes.performance).includes("9.5% of one core")&&text(nodes.performance).includes("aarch64"));
 check(nodes.mode.value==="REPLAY"&&nodes.trial.value==="B02-06-ENVIRONMENT-A01"&&nodes.trial.children.length===2);
 check(!nodes.pause.disabled&&nodes.pause.textContent==="Pause replay");
 // Simulation state is shown everywhere and labeled.
 const sim={...state,generation:2,simulation:{...state.simulation,missing:["radar2"],csi_drop:.5,active:true,descriptions:["SIMULATED: Radar 2 stream removed","SIMULATED: 50% of CSI packets dropped"]},
  series:{...series,radar2:{t:[],moving:[],stationary:[],presence:[]}},baseline:{...state.baseline,in_sample:true}};
 render(sim);
 check(!nodes.simBanner.hidden&&nodes.simBanner.textContent.includes("SIMULATED: Radar 2"));
 check(nodes.sim_radar2.checked&&!nodes.sim_radar1.checked&&nodes.csiDrop.value==="0.5");
 check(text(nodes.experts.children[1]).includes("SIMULATED unavailable"));check(nodes.cap_radar2.textContent.includes("SIMULATED: stream removed"));
 check(nodes.cap_csi.textContent.includes("SIMULATED 50% drop"));check(nodes.baselineInfo.textContent.includes("IN-SAMPLE"));
 // User edits survive polls with the same generation, then are sent on apply.
 nodes.sim_radar1.checked=true;nodes.blind.value="radar1";render(sim);check(nodes.sim_radar1.checked);
 calls=[];await vm.runInContext("request('simulate',simBody())",context);
 check(calls[0][0]==="/api/simulate");
 const body=JSON.parse(calls[0][1].body);check(JSON.stringify(body.missing)==='["radar1","radar2"]'&&body.csi_drop===.5&&body.blind==="radar1");
 check(calls[0][1].headers["X-Studio-Token"]==="__TOKEN__");
 nodes.mode.value="REPLAY";nodes.trial.value="B01-02-STATIONARY-A01";nodes.speed.value="4";calls=[];
 nodes.applyMode.onclick();await new Promise(r=>setImmediate(r));
 const m=JSON.parse(calls[0][1].body);check(m.mode==="REPLAY"&&m.trial==="B01-02-STATIONARY-A01"&&m.speed===4);
 // Stale or missing decision is UNKNOWN, never a guess.
 render({...state,generation:3,decision:null,baseline:null,reference:null,strategies:null,stale_reason:"Decision stale (4.0 s old)"});
 check(nodes.occupancy.textContent==="UNKNOWN"&&nodes.reliability.textContent.includes("NONE"));
 check(text(nodes.explanation).includes("stale"));check(nodes.strategies.children.length===0);
 // Live with a disconnected board.
 render({...state,generation:4,mode:"LIVE",replay:null,reference:null,source:{...state.source,
  links:{radar2:{board:"RX board",state:"disconnected",packet_age_s:250,last_fault:"could not open port",fault_age_s:1}}}});
 check(nodes.referenceCard.hidden);check(nodes.pause.disabled);check(nodes.status.textContent.startsWith("LIVE"));
 check(nodes.sourceHealth.className==="warn"&&nodes.sourceHealth.textContent.includes("NO LIVE DATA for 250 s")&&nodes.sourceHealth.textContent.includes("could not open port"));
 check(nodes.timelineSpan.textContent.includes("150 s"));
 // Nothing to cross-check when fewer than two occupancy sensors are available.
 const none={...decision,occupancy:"UNKNOWN",label:"UNKNOWN",disagreement:{radars:false,csi_vs_radar:false},missing:["radar1","radar2","csi1","accelerometer1","light1"]};
 render({...state,generation:5,mode:"LIVE",replay:null,decision:none});
 check(nodes.disagreement.textContent.startsWith("No occupancy sensor")&&nodes.disagreement.className==="muted");
 render({...state,generation:6,decision:{...none,occupancy:"OCCUPIED",missing:["radar1","radar2"]}});
 check(nodes.disagreement.textContent.startsWith("Only one occupancy sensor"));
 render({...state,generation:7,decision:{...none,occupancy:"OCCUPIED",missing:["csi1"]}});
 check(nodes.disagreement.textContent==="Available occupancy sensors agree.");
 // Action errors are shown and controls resync to the server state.
 context.fetch=async()=>({ok:false,json:async()=>({error:"Blind-radar simulation needs a recorded empty-room stream; use replay mode"})});
 nodes.sim_light1.checked=true;
 await vm.runInContext("request('simulate',simBody())",context);
 check(nodes.error.textContent.includes("use replay mode"));check(!nodes.sim_light1.checked);
 // Disconnection while polling.
 context.fetch=async()=>{throw Error("Disconnected");};
 await vm.runInContext("request()",context);
 check(nodes.status.textContent.includes("Disconnected")&&nodes.occupancy.textContent==="UNKNOWN"&&nodes.experts.children.length===0);
 console.log(JSON.stringify({passed:true,assertions:count,scope:"Software-only phase 8 dashboard DOM"}));
}
run().catch(e=>{console.error(e);process.exitCode=1});
