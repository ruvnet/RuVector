"use strict";
const assert=require("node:assert/strict");
const {planner}=require("./index.cjs");
const planners=[planner()];
if(process.env.NATIVE==="1") planners.push(planner("native"));
for(const run of planners){
  assert.throws(()=>run(2,[]));
  assert.throws(()=>run(2,new Uint32Array(new SharedArrayBuffer(8))));
  assert.throws(()=>run(2,Uint32Array.of(1)));
}
let seed=20261213;
const next=n=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>8)%n;
for(let trial=0;trial<3000;trial++){
  const n=1+next(10),rows=Uint32Array.from({length:n},()=>next(32));
  const edges=Uint32Array.from({length:2*next(20)},()=>next(n));
  // Exhaustively map each independent subset XOR to its original indices.
  const span=new Map([[0,[]]]), all=[...edges];
  for(const [v,x] of rows.entries()){
    if(span.has(x)){
      const ids=[...span.get(x),v];
      for(const a of ids) for(const b of ids) if(a<b) all.push(a,b);
    }else{
      for(const [s,ids] of [...span]) span.set(s^x,[...ids,v]);
    }
  }
  const score=order=>{
    let peak=0,area=0;
    const seen=new Set();
    for(const v of order){
      seen.add(v);
      const live=new Set();
      for(let j=0;j<all.length;j+=2){
        const a=all[j], b=all[j+1];
        if(seen.has(a)!==seen.has(b)) live.add(seen.has(a)?a:b);
      }
      peak=Math.max(peak,live.size);
      area+=live.size;
    }
    return [peak,area];
  };
  const natural=Array.from({length:n},(_,i)=>i);
  const first=planners[0](n,edges,rows);
  assert.deepEqual([...first.order].sort((a,b)=>a-b),natural);
  assert.deepEqual(score(first.order),[first.peak,first.area]);
  assert(first.peak<=score(natural)[0]);
  if(planners[1]) assert.deepEqual(planners[1](n,edges,rows),first);
}
console.log("3000 deterministic cases passed on",planners.length,"backend(s)");
