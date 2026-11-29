// UI state/concurrency logic only; real browser evidence is recorded separately.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(__dirname+"/phantom_capture.html","utf8");
const script=html.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1].replace("request();setInterval(()=>request(),500);","");
const elements=new Map();
function fresh(){return {textContent:"",value:"",disabled:false,children:[],append(e){this.children.push(e)},replaceChildren(){this.children=[]}};}
function el(id){if(!elements.has(id))elements.set(id,fresh());return elements.get(id);}
const base={mode:"SIMULATION",phase:"IDLE",remaining_s:null,guidance:"Ready",fatal_fault:null,completed:[],profile:null,
 decision:{label:"UNKNOWN",confidence:null,sensor_contributions:null,reason:"No model"},
 sensors:Object.fromEntries(Array.from({length:6},(_,i)=>["sensor"+i,{valid:true,age_s:.1,arrival_coverage:1,counter_gaps:null,device_host_drift_ppm:null,reasons:[],warnings:[]}]))};
const sandbox={document:{getElementById:el,createElement:fresh},console,Math,JSON,fetch:async()=>({ok:true,json:async()=>base})};
vm.createContext(sandbox);vm.runInContext(script,sandbox);
let count=0;const check=x=>{assert.ok(x);count++};
function render(s){sandbox.fixture=s;vm.runInContext("render(fixture)",sandbox);}
render(base);
check(el("cohort").value==="SOFTWARE-FIXTURE-NOT-HARDWARE");
check(el("sensors").children.length===6);check(!el("start").disabled);check(el("cancel").disabled);
for(const phase of ["PREPARING","RECORDING"]){render({...base,phase,remaining_s:10});check(el("start").disabled);check(!el("cancel").disabled);}
render({...base,phase:"COMPLETE"});check(!el("approve").disabled);
render({...base,fatal_fault:"Unplugged"});check(el("start").disabled);
render({...base,decision:{label:"WALKING",confidence:.8,reason:"simulation",sensor_contributions:{sensor0:{calibrated:false}}}});
check(el("prediction").textContent.includes("80.0% research"));check(el("contributions").textContent.includes("false"));
(async()=>{
 sandbox.fetch=async()=>({ok:false,json:async()=>({error:"Invalid participant count"})});
 await vm.runInContext('request("start",{})',sandbox);
 check(el("error").textContent==="Invalid participant count");
 sandbox.fetch=async()=>({ok:true,json:async()=>base});
 await vm.runInContext("request()",sandbox);
 check(el("error").textContent==="Invalid participant count");
 sandbox.fetch=async()=>{throw Error("offline")};
 await vm.runInContext("request()",sandbox);
 check(el("prediction").textContent.includes("UNKNOWN"));check(el("sensors").children.length===0);
 console.log(JSON.stringify({passed:true,assertions:count,scope:"DOM logic, not hardware or browser layout"}));
})().catch(e=>{console.error(e);process.exitCode=1});
