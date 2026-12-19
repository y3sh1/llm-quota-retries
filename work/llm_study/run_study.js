'use strict';
// Sequential real-inference trials. Client, quota gateway and llama.cpp are
// separate processes. Persist every trial; failed trials are never replaced.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {fork} = require('node:child_process');
const {uniform, now} = require('./service');
const ROOT = __dirname;
const options = Object.fromEntries(process.argv.slice(2).map(s => s.replace(/^--/, '').split('=')));
const kind = options.kind || 'integration';
const policies = ['jitter','budget','bulkhead','coordinator'];
const digest = s => crypto.createHash('sha256').update(s).digest('hex');
const read = p => JSON.parse(fs.readFileSync(path.join(ROOT,p),'utf8'));
const tasksFile = fs.readFileSync(path.join(ROOT,'tasks.json'));
const dataset = JSON.parse(tasksFile);
const base = {
  durationMs:12000, deadlineMs:2000, attemptTimeoutMs:200, pollIntervalMs:50,
  maxAttempts:3, clientCap:2, clientQueueSlots:32,
  retryCreditPerOriginal:.2, retryCreditCap:10,
  backoffBaseMs:100, backoffCapMs:1000,
  requestBucketCapacity:16, requestRefillPerSecond:8,
  tokenBucketCapacity:1600, tokenRefillPerSecond:500,
  workers:2, queueSlots:32, ackDelayProbability:.25, ackDelayMs:500,
  failureProbability:.03, upstreamHost:'127.0.0.1',upstreamPort:19842,
  networkTimeoutMs:30000,finalizeTimeoutMs:30000, uncertaintyReplayMs:250,
};
function trace(seed,profile,duration=12000) {
  const a=[]; let k=0;
  // Piecewise homogeneous Poisson arrivals; disjoint interval RNG counters.
  const segments=profile==='burst'?[[0,4000,1.4],[4000,8000,6],[8000,duration,1.4]]:[[0,duration,1.4]];
  for(let seg=0;seg<segments.length;seg++) {
    const [start,end,rate]=segments[seg]; let t=start;
    for(let j=0;;j++) {
      t+=-Math.log(uniform(seed,seg,j,100))*1000/rate;
      if(t>=end) break;
      const taskId=Math.floor(uniform(seed,k,0,101)*dataset.tasks.length);
      a.push({at:t,taskId,key:k%2}); k++;
    }
  }
  return a;
}
function tasksFor(form) {
  return Object.fromEntries(dataset.tasks.map(t=>[t.id,{...t.forms[form],gold:t.gold,maxOutput:t.maxOutput,template:t.template}]));
}
function child(script) {
  const c=fork(path.join(ROOT,script),[],{stdio:['ignore','pipe','pipe','ipc'],windowsHide:true});
  c.logs=''; c.on('message',m=>{c.messages.push(m);for(const waiter of [...c.waiters]) waiter();});
  c.messages=[];c.waiters=new Set();
  c.stdout.on('data',b=>{c.logs+=b.toString();});c.stderr.on('data',b=>{c.logs+=b.toString();});
  c.on('exit',(code,signal)=>{c.ended={code,signal};for(const w of [...c.waiters])w();});
  return c;
}
function receive(c,type,timeout=60000) {
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>finish(new Error(`Timed out awaiting ${type}; ${c.logs.slice(-1500)}`)),timeout);
    function finish(error,value){clearTimeout(timer);c.waiters.delete(check);error?reject(error):resolve(value);}
    function check(){
      const failure=c.messages.find(m=>m.type==='fatal'||m.type==='error');
      if(failure)return finish(new Error(JSON.stringify(failure)));
      const i=c.messages.findIndex(m=>m.type===type);
      if(i>=0)return finish(null,c.messages.splice(i,1)[0]);
      if(c.ended)return finish(new Error(`Child exited awaiting ${type}: ${JSON.stringify(c.ended)} ${c.logs}`));
    }
    c.waiters.add(check);check();
  });
}
async function trial(spec) {
  const config={...base,...spec.config};
  const arrivals=spec.arrivals||trace(spec.seed,spec.profile,config.durationMs);
  const service=child('service.js'); const client=child('client.js');
  const epoch=now()+1500; const startedAt=new Date().toISOString();
  try {
    service.send({type:'start',config,seed:spec.seed,epoch});
    const ready=await receive(service,'ready');
    client.send({config,seed:spec.seed,epoch,port:ready.port,arrivals,tasks:tasksFor(spec.form),policy:spec.policy});
    const started=await receive(client,'started');
    await receive(client,'logicalDone');
    service.send({type:'drain'});
    await receive(service,'drained');
    client.send({type:'finalize'});
    const result=await receive(client,'result');
    // Snapshot again after the last monitor has observed terminal evidence.
    // The first drain can precede one final status poll.
    service.send({type:'drain'});
    const drained=await receive(service,'drained');
    if(result.outcomes.length!==arrivals.length)throw new Error('Missing offered operations');
    return {...spec,config,arrivals,startedAt,finishedAt:new Date().toISOString(),
      processIds:{controller:process.pid,service:service.pid,client:client.pid},
      clock:{epoch,service:ready.clock,client:started.clock},service:drained,client:result,
      logs:{service:service.logs,client:client.logs}};
  } finally {
    // Terminate only child gateways owned by this one trial after complete
    // drain. This does not stop or change either persistent inference server.
    if(service.connected)service.send({type:'stop'});
    if(client.connected)client.disconnect();
  }
}
async function main(){
  const out=path.resolve(ROOT,'../../outputs',options.output||`llm_${kind}_results.json`);
  const config={...base,clientCap:Number(options.cap||2)};
  const specs=[];
  if(kind==='integration') {
    for(const p of policies) specs.push({seed:2026120781,profile:'burst',form:'original',policy:p,
      config:{...config,durationMs:5000},arrivals:trace(2026120781,'burst',12000).filter(a=>a.at<5000)});
  } else if(kind==='cap_pilot') {
    for(const cap of [1,2,4])for(const form of ['original','compact'])
      specs.push({seed:2026120782,profile:'burst',form,policy:'bulkhead',config:{...config,clientCap:cap}});
  } else if(kind==='main') {
    for(let s=0;s<6;s++){
      const seed=2026120801+s;
      const profiles=s%2?['burst','steady']:['steady','burst'];
      const forms=s%2?['compact','original']:['original','compact'];
      for(const profile of profiles)for(const form of forms){
        const canonicalCondition=(profile==='burst'?2:0)+(form==='compact'?1:0);
        const shift=([0,1,2,3,0,2][s]+canonicalCondition)%4;
        for(const index of [0,1,3,2])specs.push({seed,profile,form,policy:policies[(index+shift)%4],config});
      }
    }
  } else throw new Error('Unknown kind');
  const protocol={kind,configuration:config,specifications:specs,datasetSha256:digest(tasksFile),
    sourceSha256:Object.fromEntries(['client.js','service.js','run_study.js','prepare_tasks.py','no_load_eval.js'].map(p=>[p,digest(fs.readFileSync(path.join(ROOT,p)))])),
    modelManifest:read('setup_manifest.json'),
    capSelection:read('cap_selection.json'),
    scoring:'First completed answer observed before original deadline; exact structural JSON; optional entire-answer fence; wrong answer does not trigger retry.',
    inference:'Real Qwen2.5-3B-Instruct Q4_K_M, 2 llama.cpp slots; cache_prompt=false; native timings.cache_n must be zero.',
    primaryContrast:'coordinator minus bulkhead, same recovery, cap, budget and deadlines',
    denominators:'All offered logical operations, including client admission and quota wait expiry.',
    pilotSelection:'3B chosen after separate 1.5B/3B no-load pilot. No held-out task selected on outcomes. Cap selected on separate cap_pilot before main.',
    scope:'Chosen local project quota and owned-job lifecycle. Not commercial billing or physical provider GPU retirement.',
  };
  const protocolSha256=digest(JSON.stringify(protocol));
  const report={schemaVersion:1,kind,complete:false,protocol,protocolSha256,startedAt:new Date().toISOString(),trials:[]};
  fs.mkdirSync(path.dirname(out),{recursive:true});
  if(fs.existsSync(out))throw new Error(`Refusing to overwrite ${out}`);
  const freeze=out.replace(/_results\.json$/,'_protocol.json');
  fs.writeFileSync(freeze,JSON.stringify({protocol,protocolSha256},null,2));
  fs.writeFileSync(out,JSON.stringify(report));
  console.log(JSON.stringify({type:'protocol-frozen',kind,trials:specs.length,protocolSha256,out}));
  try {
    for(let i=0;i<specs.length;i++){
      const t=await trial(specs[i]);report.trials.push(t);
      fs.writeFileSync(out,JSON.stringify(report));
      console.log(JSON.stringify({type:'trial',index:i+1,total:specs.length,seed:t.seed,profile:t.profile,
        form:t.form,policy:t.policy,cap:t.config.clientCap,offered:t.arrivals.length,
        correctTimely:t.client.outcomes.filter(o=>o.correctTimely).length,
        jobs:t.service.jobs.length,polls:t.client.gets.length,posts:t.client.posts.length,
        tokens:t.service.controls.knownActualTokens,debts:[t.client.finalPhysicalDebt,t.client.finalReservationDebt,t.client.finalUnknownJobs]}));
    }
    report.complete=true;report.finishedAt=new Date().toISOString();
  } catch(error){report.error=error.stack;throw error;}
  finally{fs.writeFileSync(out,JSON.stringify(report));}
}
main().catch(e=>{console.error(e.stack);process.exitCode=1;});
