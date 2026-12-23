// The samplers of the page on another JavaScript engine. Chrome runs V8, as
// node does; Safari runs JavaScriptCore, as bun does. The two must print the
// same checksums:
//
//     node experiments/cross_engine.js > a
//     npx bun experiments/cross_engine.js > b
//     diff a b
//
// Any argument adds times. The page around the samplers is not tested here.
const fs=require("fs"),R=__dirname+"/../static/";
(0,eval)(fs.readFileSync(R+"exact-worker.js","utf8")+";globalThis.draw=draw;globalThis.runSeeds=runSeeds;globalThis.countTypes=countTypes;");
(0,eval)(fs.readFileSync(R+"arctic.js","utf8")+";globalThis.arcticCurve=arcticCurve;");
WebAssembly.instantiate(fs.readFileSync(R+"exact.wasm"),{}).then(({instance:{exports:x}})=>{
 const W=(a,b,c)=>({a1:a,a2:a,b1:b,b2:b,c1:c,c2:c}),r2=2**.5;
 const J=[["cftp-bits",128,W(1,1,1)],["cftp-bits",128,W(1,1.2,1.7)],["cftp-bits",128,W(1,1,2)],["cftp-bits",60,W(1,1,3)],["shuffle-bits",512,W(1,1,r2)],["shuffle-bits",300,W(.6,.8,1)],["cftp",48,W(1,1,1.5)],["cftp",48,W(1,1,1)],["sequential",14,W(2,1,1)],["sequential",20,{a1:1.3,a2:.7,b1:1.1,b2:.5,c1:.4,c2:2}],["aztec",100,W(1,1,r2)],["stochastic",200,{b1:.8,b2:.2}]];
 for(const [method,n,w] of J){let h=0,t=performance.now();try{for(const s of runSeeds(11n,3)){const o=draw(x,{n,w,seed:s,method});h=(Math.imul(h,31)+o.H.reduce((a,b)=>(Math.imul(a,31)+b)|0,0))|0}}catch(e){h=String(e.message)}
  console.log(method.padEnd(13),n,h,process.argv[2]?((performance.now()-t)/3).toFixed(1)+" ms":"")}
 for(const w of [W(1,1,1),W(1,1.2,1.7),W(1,1,3)])console.log("arctic",arcticCurve(w).flat().reduce((a,b,k)=>a+b*Math.sqrt(k+1),0).toFixed(9));
 process.exit(0)});
