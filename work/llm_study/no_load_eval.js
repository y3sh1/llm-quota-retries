'use strict';
const fs=require('node:fs'),http=require('node:http'),path=require('node:path');
const {score}=require('./client');
const tasks=JSON.parse(fs.readFileSync(path.join(__dirname,'tasks.json'))).tasks;
const out=path.resolve(__dirname,'../../outputs/llm_heldout_no_load.json');
function call(body){return new Promise((resolve,reject)=>{
 const bytes=Buffer.from(JSON.stringify(body));const began=performance.now();
 const req=http.request({host:'127.0.0.1',port:19842,path:'/completion',method:'POST',
  headers:{'Content-Type':'application/json','Content-Length':bytes.length}},res=>{
  const chunks=[];res.on('data',b=>chunks.push(b));res.on('end',()=>{
   try {if(res.statusCode!==200)throw new Error(`Native status ${res.statusCode}`);
    resolve({wallMs:performance.now()-began,response:JSON.parse(Buffer.concat(chunks))});}catch(e){reject(e);}
  });});req.on('error',reject);req.end(bytes);
 });}
async function main(){
 if(fs.existsSync(out))throw new Error('Refusing to replace held-out no-load control');
 const report={schemaVersion:1,complete:false,role:'Post-main descriptive quality control; no selection or protocol tuning',rows:[]};
 fs.writeFileSync(out,JSON.stringify(report));
 for(const task of tasks)for(const form of (task.id%2?['compact','original']:['original','compact'])){
  const v=task.forms[form];
  const row=await call({prompt:v.prompt,n_predict:task.maxOutput,temperature:0,seed:2026120801,
   stream:false,cache_prompt:false,stop:['<|im_end|>']});
  report.rows.push({taskId:task.id,template:task.template,form,gold:task.gold,promptTokens:v.promptTokens,
   verdict:score(row.response.content,task.gold),...row});
  fs.writeFileSync(out,JSON.stringify(report));
 }
 report.complete=true;fs.writeFileSync(out,JSON.stringify(report));
 for(const form of ['original','compact']){const r=report.rows.filter(x=>x.form===form);
  console.log(JSON.stringify({form,n:r.length,correct:r.filter(x=>x.verdict.correct).length,
   meanPrompt:r.reduce((s,x)=>s+x.promptTokens,0)/r.length,meanMs:r.reduce((s,x)=>s+x.wallMs,0)/r.length}));}
}
main().catch(e=>{console.error(e.stack);process.exitCode=1;});
