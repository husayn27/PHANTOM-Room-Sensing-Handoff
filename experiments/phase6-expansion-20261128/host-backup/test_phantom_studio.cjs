// DOM logic regression, not browser or hardware evidence.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(__dirname+"/phantom_studio.html","utf8");
const script=html.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1].replace("request();setInterval(()=>request(),2000);","");
const elements=new Map();
function fresh(){return {textContent:"",value:"",children:[],disabled:false,checked:false,classList:{add(){}},
 append(e){this.children.push(e)},replaceChildren(){this.children=[]}};}
function el(id){if(!elements.has(id))elements.set(id,fresh());return elements.get(id);}
const sandbox={document:{getElementById:el,createElement:fresh},console,Math,JSON,
 fetch:async()=>{throw Error("offline fixture server unavailable")}};
vm.createContext(sandbox);vm.runInContext(script,sandbox);
let checks=0;
const test=(condition)=>{assert.ok(condition);checks++;};
const base={mode:"REPLAY",recording_active:false,recordings:["one"],profiles:[],sensors:[],label:"UNKNOWN",metadata:{}};
function render(s){sandbox.fixture=s;vm.runInContext("render(fixture)",sandbox);}
render(base);
test(el("start").disabled===false);
test(el("simulate").disabled===true);
test(el("decision").textContent==="UNKNOWN");
test(el("confidence").textContent.includes("unavailable"));
for(const mode of ["LIVE","SIMULATION"]){
 render({...base,mode,recording_active:true,recording:"one",complete:false,corrections:0,
  sensors:Array.from({length:6},(_,i)=>({id:"sensor"+i,kind:i<3?"csi":"mmwave",valid:false,coverage:0,
    packets:0,counter_gaps:0,age_s:null,uncertainty_s:.04,reference_age_s:null,reasons:["absent"],warnings:[]}))});
 test(el("start").disabled);
 test(el("stop").disabled===false);
 test(el("select").disabled);
 test(el("simulate").disabled===(mode!=="SIMULATION"));
 test(el("sensors").children.length===6);
}
render({...base,recording:"review",source_mode:"SIMULATION",corrections:1,complete:true,
 effective_metadata:{notes:"<img src=x onerror=alert(1)>"}});
test(el("mode").textContent==="REPLAY (source SIMULATION)");
test(el("metadata").textContent.includes("<img"));
test(el("summary").textContent.includes("sealed"));
(async()=>{
 await vm.runInContext("request()",sandbox);
 test(el("decision").textContent==="UNKNOWN");
 test(el("status").textContent.includes("disconnected"));
 test(el("error").textContent.includes("unavailable"));
 console.log(JSON.stringify({passed:true,assertions:checks,limitation:"Fake DOM logic tests, not browser rendering"}));
})().catch(error=>{console.error(error);process.exitCode=1});
