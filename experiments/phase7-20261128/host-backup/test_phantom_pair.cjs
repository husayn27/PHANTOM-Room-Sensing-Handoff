// Synthetic DOM logic checks, not physical hardware evidence.
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const html=fs.readFileSync(__dirname+"/phantom_pair.html","utf8"),nodes={};
for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes[id]={textContent:"",disabled:false};
const radar={status:"AVAILABLE",values:{reported_state:"STATIONARY",stationary_target:true,
 moving_target:false,moving_distance_cm:0,stationary_distance_cm:120,detection_distance_cm:120,
 moving_energy:0,stationary_energy:50},frames:10,epoch:1,report_hz:10,age_s:.01,
 bad_frames:0,discarded_bytes:0,bridge_chunk_gaps:0,rejected:0,can_reconnect:false,error:null};
const health={status:"AVAILABLE",frames:10,samples:10,sequence_gaps:0,report_hz:10,age_s:.02,error:null};
const state={root:"software-test-only",sealed:false,unavailable:{},
 radars:{radar1:{...radar,bridge_mac:"TX"},radar2:{...radar,bridge_mac:"RX"}},
 csi:{status:"AVAILABLE",receiver_mac:"RX",frames:5,sequence_gaps:0,report_hz:5,age_s:.1,
 values:{channel:11,rssi:-60,spectrum:Array(56).fill(1)}},
 peripherals:{accelerometer1:{...health,values:{xyz_m_s2:[0,0,9.8],magnitude_m_s2:9.8,
 raw_xyz:[0,0,256],at_range_limit:false}},light1:{...health,
 values:{adc_raw:1234,adc_max:4095,at_adc_rail:false}}}};
let calls=[],assertions=0;
const check=(condition)=>{assert(condition);assertions++;};
const context=vm.createContext({document:{getElementById:id=>nodes[id]},setInterval:()=>{},
 fetch:async(url,opts)=>{calls.push([url,opts]);return {ok:true,json:async()=>state};}});
const render=s=>vm.runInContext("render("+JSON.stringify(s)+")",context);
vm.runInContext(html.match(/<script nonce="__TOKEN__">([\s\S]*?)<\/script>/)[1],context);
async function run(){
 await new Promise(resolve=>setImmediate(resolve));
 check(nodes["radar1-state"].textContent.includes("STATIONARY"));
 check(nodes["radar2-state"].textContent.includes("STATIONARY"));
 check(nodes["csi-values"].textContent.includes("amplitudes: 56"));
 check(nodes["accelerometer1-values"].textContent.includes("9.80 m/s²"));
 check(nodes["light1-values"].textContent.includes("1234 / 4095"));
 check(nodes["light1-values"].textContent.includes("Lux: unavailable"));
 check(html.includes("UNKNOWN")&&html.includes("includes gravity"));
 for(const status of ["STALE","FAULT","DISCONNECTED","WAITING","UNAVAILABLE"]){
  const s=JSON.parse(JSON.stringify(state));
  for(const p of Object.values(s.peripherals)){p.status=status;p.values=null;}
  render(s);
  check(nodes["accelerometer1-state"].textContent===status);
  check(!nodes["accelerometer1-values"].textContent.includes("9.80"));
  check(!nodes["light1-values"].textContent.includes("1234"));
 }
 const fault=JSON.parse(JSON.stringify(state));
 fault.peripherals.accelerometer1={...health,status:"FAULT",values:null,error:"ESP error 263"};
 render(fault);
 check(nodes["light1-state"].textContent==="AVAILABLE");
 check(nodes["accelerometer1-health"].textContent.includes("263"));
 const legacy={...state};delete legacy.peripherals;render(legacy);
 check(nodes["light1-state"].textContent==="UNAVAILABLE");
 vm.runInContext("pollBusy=true",context);
 await vm.runInContext('request("reconnect",{sensor:"radar2"})',context);
 check(calls.some(([url,opts])=>url==="/api/reconnect"&&JSON.parse(opts.body).sensor==="radar2"));
 vm.runInContext("pollBusy=false",context);
 context.fetch=async()=>({ok:false,json:async()=>({error:"Already running"})});
 await vm.runInContext('request("reconnect",{sensor:"radar2"})',context);
 check(nodes.error.textContent==="Already running");
 context.fetch=async()=>({ok:true,json:async()=>state});
 await vm.runInContext("request()",context);
 check(nodes.error.textContent==="Already running");
 context.fetch=async()=>{throw Error("Disconnected");};
 await vm.runInContext("request()",context);
 for(const id of ["radar1","radar2","csi","accelerometer1","light1"]){
  check(nodes[id+"-state"].textContent==="Unavailable");
  check(nodes[id+"-values"].textContent==="");
 }
 check(nodes["radar2-reconnect"].disabled);
 render({...state,sealed:true});
 check(nodes.stop.disabled);
 console.log(JSON.stringify({passed:true,assertions,scope:"Synthetic pair/peripheral DOM logic"}));
}
run().catch(e=>{console.error(e);process.exitCode=1;});
