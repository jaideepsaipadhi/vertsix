// Mean and spread of the stochastic model's height at its far corner, which
// theory says grow like n and n^(1/3). node experiments/kpz_corner.js
const fs=require("fs"),vm=require("vm");vm.runInThisContext(fs.readFileSync(__dirname+"/../static/exact-worker.js","utf8"));
WebAssembly.instantiate(fs.readFileSync(__dirname+"/../static/exact.wasm"),{}).then(({instance:{exports:x}})=>{
 const b1=.8,b2=.2;let prev;for(const [n,N] of [[50,4000],[100,4000],[200,2000],[400,1200]]){let s=0,q=0;for(const sd of runSeeds(5n,N)){const H=draw(x,{n,w:{b1,b2},seed:sd,method:"stochastic"}).H;const v=H[n];s+=v;q+=v*v}
 const m=s/N,sd=Math.sqrt(q/N-m*m);const u=1-b1,w=1-b2;const th=((Math.sqrt(w)-Math.sqrt(u))**2/(b1-b2));console.log(n,"mean/n",(m/n).toFixed(4),"limit formula",th.toFixed(4),"sd",sd.toFixed(3),"sd/n^(1/3)",(sd/n**(1/3)).toFixed(3),prev?"exponent "+(Math.log(sd/prev)/Math.log(2)).toFixed(3):"");prev=sd}})
