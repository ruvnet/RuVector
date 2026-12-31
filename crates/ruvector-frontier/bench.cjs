// Node 22+. Run after sh build.sh. Set NATIVE=1 for a dual backend comparison.
const assert = require("node:assert/strict");
const os = require("node:os");
const backends = [], loads = {};
for (const [name, file] of [["wasm", "./target/js/ruvector_frontier.js"], ["native", "./target/js/frontier.node"]]) {
  if (name === "native" && process.env.NATIVE !== "1") continue;
  const start = performance.now();
  const {planFrontier} = require(file);
  loads[name] = performance.now() - start;
  const empty = new Uint32Array();
  for (const n of [-1, NaN, 4.5, 2 ** 32 + 4]) assert.throws(() => planFrontier(n, empty, empty));
  assert.throws(() => planFrontier(2, Uint32Array.of(0, 2), empty));
  assert.throws(() => planFrontier(2, empty, Uint32Array.of(1)));
  assert.deepEqual([...planFrontier(0, empty, empty)], [0, 0, 0]);
  backends.push([name, planFrontier]);
}

function fixture(blocks, seed, mixed, shuffled) {
  let state = seed;
  const random = n => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) % n);
  const n = 3 * blocks, stride = Math.ceil(2 * blocks / 32);
  const ids = Array.from({length:n}, (_, i) => i);
  if (shuffled) for (let i = n-1; i; i--) {
    const j = random(i+1);
    [ids[i],ids[j]] = [ids[j],ids[i]];
  }
  const rows = new Uint32Array(mixed ? n * stride : 0);
  const links = [], cliques = [];
  for (let i=0; i<blocks; i++) {
    const a = ids[3*i], b = ids[3*i+1], c = ids[3*i+2];
    if (i) links.push(ids[3*i-3], a);
    cliques.push(a,b,a,c,b,c);
    if (!mixed) continue;
    // Each independent source is changed by a triangular matrix with unit diagonal.
    for (let j=0; j<2; j++) {
      const bit=2*i+j;
      for (let k=bit; k<2*blocks; k++) {
        if (k===bit || random(65536)<32768)
          rows[(j ? b : a)*stride+(k>>>5)] |= 1<<(k%32);
      }
    }
    for (let k=0; k<stride; k++) rows[c*stride+k]=rows[a*stride+k]^rows[b*stride+k];
  }
  const all = Uint32Array.from(links.concat(cliques));
  return {n, edges:mixed ? Uint32Array.from(links) : all, rows, all};
}

// Recompute by decrementing the number of unvisited neighbors at each step.
function check(order, all) {
  const adj=Array.from(order,()=>[]);
  for (let i=0;i<all.length;i+=2) {
    adj[all[i]].push(all[i+1]);
    adj[all[i+1]].push(all[i]);
  }
  const left=adj.map(a=>a.length), visited=new Set();
  let peak=0, total=0, active=0;
  for (const v of order) {
    assert(!visited.has(v) && v<order.length);
    visited.add(v);
    for(const w of adj[v]) if (--left[w]===0 && visited.has(w)) active--;
    if (left[v]) active++;
    peak=Math.max(peak, active);
    total+=active;
  }
  return [peak,total];
}
const results=[];
for(const seed of [17,23,99]) for(const [mixed,shuffled] of [[false,false],[false,true],[true,true]]) {
  const {n,edges,rows,all}=fixture(256,seed,mixed,shuffled);
  const input=check(Array.from({length:n},(_,i)=>i),all);
  let expected;
  const samples={};
  const runs=backends.map(([name,plan])=>{
    const run=()=>plan(n,edges,rows);
    const result=run();
    assert.equal(result.length,n+3);
    const [peak,lo,hi]=result;
    assert.deepEqual(check(result.subarray(3),all),[peak,lo+hi*2**32]);
    assert(peak<=input[0]);
    if(expected) assert.deepEqual(result,expected);
    expected=result;
    samples[name]=[];
    for(let i=0;i<15;i++) run();
    return [name,run];
  });
  for(let i=0;i<51;i++) for(const [name,run] of runs.reverse()){
    const start=performance.now();
    for(let j=0;j<5;j++) run();
    samples[name].push((performance.now()-start)*200);
  }
  const us={};
  for(const [name,values] of Object.entries(samples)) {
    const sorted=values.slice().sort((a,b)=>a-b);
    us[name]={median:sorted[25],p95:sorted[48]};
  }
  results.push({seed,n,mixed,shuffled,inputPeak:input[0],peak:expected[0],us,samples});
}
console.log(JSON.stringify({node:process.version,platform:process.platform,arch:process.arch,cpu:os.cpus()[0].model,loadMs:loads,results}));
