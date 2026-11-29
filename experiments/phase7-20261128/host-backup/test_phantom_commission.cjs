const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(__dirname+"/phantom_commission.html","utf8");
const nodes={};
for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes[id]={textContent:"",value:"",disabled:false};
let calls=[];
const state={mode:"LIVE",status:"AVAILABLE",epoch:1,root:"test-only",frames:20,report_hz:10,age_s:.01,
 bad_frames:0,unsupported_frames:0,discarded_bytes:0,rejected:0,bridge_chunk_gaps:0,can_reconnect:false,error:null,
 unavailable:{csi1:"No receiver"},values:{reported_state:"STATIONARY",moving_target:false,stationary_target:true,
 moving_distance_cm:0,stationary_distance_cm:120,detection_distance_cm:120,moving_energy:0,stationary_energy:50}};
const context=vm.createContext({document:{getElementById:id=>nodes[id]},setInterval:()=>{},
 fetch:async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>state};}});
vm.runInContext(html.match(/<script nonce="__TOKEN__">([\s\S]*?)<\/script>/)[1],context);
async function run(){
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(nodes.target.textContent,"STATIONARY");
 assert(nodes.stationary.textContent.includes("120 cm"));
 assert(nodes.unavailable.textContent.includes("UNAVAILABLE"));
 assert(html.includes("UNKNOWN"));
 vm.runInContext('render({...'+JSON.stringify(state)+',status:"STALE",values:null})',context);
 assert.equal(nodes.target.textContent,"Unavailable");
 assert.equal(nodes.distance.textContent,"Unavailable");
 vm.runInContext('pollBusy=true',context);
 await vm.runInContext('request("reconnect")',context);
 assert(calls.some(([url])=>url==="/api/reconnect"));
 vm.runInContext('pollBusy=false',context);
 context.fetch=async()=>({ok:false,json:async()=>({error:"Invalid label"})});
 await vm.runInContext('request("annotate")',context);
 assert.equal(nodes.error.textContent,"Invalid label");
 context.fetch=async()=>({ok:true,json:async()=>state});
 await vm.runInContext("request()",context);
 assert.equal(nodes.error.textContent,"Invalid label");
 vm.runInContext('actionError=""',context);
 context.fetch=async()=>{throw Error("Disconnected");};
 await vm.runInContext("request()",context);
 assert.equal(nodes.target.textContent,"Unavailable");
 assert.equal(nodes.health.textContent,"Unavailable");
 assert.equal(nodes.reconnect.disabled,true);
 console.log(JSON.stringify({passed:true,assertions:12,scope:"Commissioning DOM logic, not physical hardware"}));
}
run().catch(e=>{console.error(e);process.exitCode=1;});
