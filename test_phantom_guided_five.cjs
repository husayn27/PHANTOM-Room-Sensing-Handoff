// DOM fixtures only, no hardware or recording actions.
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(__dirname+"/phantom_guided_five.html","utf8"),nodes={};
function node(){return {textContent:"",disabled:false,value:"",checked:false,children:[],append(...x){this.children.push(...x)},replaceChildren(...x){this.children=x}};}
for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes[id]=node();
let calls=[],count=0;
const check=x=>{assert(x);count++;};
const health={valid:true,rate_hz:10,age_s:.01,coverage:1,sequence_gaps:0,
 device_host_drift_ppm:null,clock_residual_s:null,reasons:[],values:{fixture:true}};
const state={mode:"LIVE",phase:"SETUP",session:"TEST",root:"fixture-only",ready:true,configured:false,
 placement:"Keep fixed",block:1,remaining_s:null,cue:"Place sensors",pending:null,
 next_trial:{title:"Empty room",duration_s:30,instruction:"Everyone outside"},
 sensors:Object.fromEntries(["radar1","radar2","csi1","accelerometer1","light1"].map(s=>[s,health])),
 aligned:{valid:true,tolerance_ms:250,values:{}},source_errors:{},source_rejects:{},
 completed:[],decision:{label:"UNKNOWN",reason:"No trained model"},training:{status:"BLOCKED",reason:"Real data required"}};
const context=vm.createContext({document:{getElementById:id=>nodes[id],createElement:()=>node()},
 setInterval:()=>{},fetch:async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>state}}});
vm.runInContext(html.match(/<script nonce="__TOKEN__">([\s\S]*?)<\/script>/)[1],context);
const render=s=>vm.runInContext("render("+JSON.stringify(s)+")",context);
async function run(){
 await new Promise(r=>setImmediate(r));
 check(nodes.next.disabled);check(!nodes.setup.disabled);check(nodes.sensors.children.length===5);
 check(nodes.prediction.textContent.includes("UNKNOWN"));check(nodes.training.textContent.includes("BLOCKED"));
 render({...state,configured:true,phase:"IDLE"});check(!nodes.next.disabled);check(nodes.setup.disabled);
 render({...state,configured:true,phase:"PREPARING",remaining_s:19.2});check(nodes.countdown.textContent==="20");check(nodes.next.disabled);check(!nodes.cancel.disabled);
 render({...state,configured:true,phase:"REVIEW"});check(!nodes.accept.disabled);check(nodes.next.disabled);
 render({...state,configured:true,phase:"IDLE",ready:false});check(nodes.next.disabled);
 render({...state,configured:true,phase:"IDLE",ready:false,start_disabled_reasons:["csi1: Stale or missing"]});
 check(nodes.startReason.textContent.includes("csi1: Stale or missing"));
 const idle={...state,configured:true,phase:"IDLE",revision:4,trial_key:"B02-01-EMPTY",block:2,
  next_trial:{activity:"EMPTY",block:2,title:"Empty room",duration_s:30,instruction:"Leave"},
  retry_candidates:[{history_index:4,activity:"ENTRY_EXIT",block:1,status:"SKIPPED"}]};
 render(idle);check(nodes.retryChoice.children.length===1);check(!nodes.retry.disabled);
 check(nodes.nextTrial.textContent.includes("Block 2"));
 const before=calls.length;nodes.skip.onclick();check(calls.length===before);
 check(!nodes.skipPanel.hidden);check(nodes.skipWarning.textContent.includes("Empty room"));
 nodes.skipCancel.onclick();check(nodes.skipPanel.hidden);
 nodes.skip.onclick();
 render({...idle,revision:5});check(nodes.skipPanel.hidden);check(nodes.skipConfirm.disabled);
 render({...idle,next_trial:{...idle.next_trial,activity:"ENVIRONMENT"}});
 check(nodes.next.disabled);check(nodes.startReason.textContent.includes("Describe the disturbance"));
 nodes.notes.value="One seated person; fan switched";nodes.environmentCount.value="1";
 render({...idle,setup:{participants:["P"]},next_trial:{...idle.next_trial,activity:"ENVIRONMENT"}});
 check(!nodes.next.disabled);
 render({...idle,phase:"COMPLETE",cue:"Leave"});
 check(nodes.phase.textContent.includes("Previous trial finished"));check(nodes.cue.textContent==="Leave");
 check(nodes.modelCaveat.textContent.includes("No preliminary model"));check(nodes.readings.children.length===5);
 const predicted={label:"STATIONARY",occupancy:"OCCUPIED",confidence:.55,low_confidence:true,status:"PRELIMINARY_WITHIN_SESSION",
  caveat:"Within-session only",model:"dual_radar-cnn",cross_validation:{window_macro_f1:1},training_trials:["a","b"],age_s:.4,compute_ms:50,
  probabilities:{EMPTY:.05,STATIONARY:.55,WALKING:.4},radar_agreement:{radar1:"VACANT",radar2:"OCCUPIED",disagree:true},
  sensor_evidence:{radar1_only:{label:"EMPTY",occupancy:"VACANT",confidence:.7},radar2_only:{label:"STATIONARY",occupancy:"OCCUPIED",confidence:.9},
   dual_radar:{label:"STATIONARY",occupancy:"OCCUPIED",confidence:.6},csi_only:{label:"UNKNOWN",occupancy:"UNKNOWN",confidence:null,reason:"Missing in last 4 s: csi1"}}};
 const radar={reported_presence:true,moving_target:false,stationary_target:true,moving_distance_cm:0,stationary_distance_cm:120,
  detection_distance_cm:150,moving_energy:0,stationary_energy:90};
 render({...idle,decision:predicted,sensors:{...state.sensors,radar1:{...health,values:radar},csi1:{...health,values:null}}});
 check(nodes.occupancy.textContent==="OCCUPIED");check(nodes.prediction.textContent==="STATIONARY");
 check(nodes.confidence.textContent.includes("55%")&&nodes.confidence.textContent.includes("LOW CONFIDENCE")&&nodes.confidence.textContent.includes("uncalibrated"));
 check(nodes.probabilities.children.length===3);check(nodes.evidence.children.length===4);
 check(nodes.agreement.textContent.startsWith("WARNING")&&nodes.agreement.className==="warn");
 check(nodes.modelCaveat.textContent.includes("PRELIMINARY WITHIN SESSION"));check(nodes.modelInfo.textContent.includes("dual_radar-cnn"));
 const texts=nodes.readings.children.map(c=>c.children[1].textContent);
 check(texts[0].includes("Presence: yes")&&texts[0].includes("120 cm"));check(texts[2]==="Stale or missing");
 check(nodes.evidence.children[3].children[1].textContent.includes("Missing in last 4 s"));
 check(nodes.training.textContent.includes("Independent validation: BLOCKED"));
 render({...idle,decision:{...predicted,radar_agreement:{radar1:"OCCUPIED",radar2:"OCCUPIED",disagree:false}}});
 check(nodes.agreement.textContent.startsWith("Radars agree"));
 context.fetch=async()=>{throw Error("Disconnected");};
 await vm.runInContext("request()",context);
 check(nodes.sensors.children.length===0);check(nodes.countdown.textContent==="—");check(nodes.next.disabled);check(nodes.accept.disabled);
 check(nodes.prediction.textContent.includes("UNKNOWN"));
 let finish;
 context.fetch=()=>new Promise(resolve=>{finish=resolve});
 const polling=vm.runInContext("request()",context);
 context.fetch=async()=>({ok:true,json:async()=>({...state,configured:true,phase:"PREPARING",remaining_s:20})});
 await vm.runInContext('request("next",{})',context);
 finish({ok:true,json:async()=>state});await polling;
 check(nodes.phase.textContent==="PREPARING");
 render(idle);
 let finishSkip;
 context.fetch=(url,opts)=>{calls.push([url,opts]);return new Promise(resolve=>{finishSkip=resolve;});};
 nodes.skip.onclick();nodes.skipConfirm.onclick();nodes.skipConfirm.onclick();
 check(nodes.skip.disabled);check(nodes.next.disabled);
 const skipCalls=calls.filter(x=>x[0]==="/api/skip");check(skipCalls.length===1);
 const payload=JSON.parse(skipCalls[0][1].body);
 check(payload.confirmed&&payload.revision===4&&payload.trial_key==="B02-01-EMPTY");
 finishSkip({ok:true,json:async()=>({...idle,revision:5})});
 await new Promise(r=>setImmediate(r));
 check(nodes.skipPanel.hidden);check(!nodes.next.disabled);
 console.log(JSON.stringify({passed:true,assertions:count,scope:"Software-only guided DOM"}));
}
run().catch(e=>{console.error(e);process.exitCode=1});
