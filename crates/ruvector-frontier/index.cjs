"use strict";
// The native binary is loaded only when requested. Never silently switch runtimes.
const empty = new Uint32Array();
function planner(backend="wasm") {
  if (backend!=="wasm" && !(backend==="native" && process.platform==="linux"))
    throw new RangeError("expected wasm or Linux native");
  const {planFrontier}=backend==="wasm" ? require("./target/js/ruvector_frontier.js") :
    require("./target/js/frontier.node");
  return (n, edges, rows=empty)=>{
    if (!Number.isInteger(n) || n<0 || n>2**20) throw new RangeError("vertex count");
    for (const input of [edges,rows]) {
      if (!(input instanceof Uint32Array) || !(input.buffer instanceof ArrayBuffer) ||
          input.buffer.detached) throw new TypeError("expected local Uint32Array");
    }
    if (edges.length%2 || edges.length>2**23 ||
        (rows.length && (!n || n>4096 || rows.length%n || rows.length/n>256)))
      throw new RangeError("invalid edge or observation dimensions");
    const data=planFrontier(n,edges,rows);
    return {peak:data[0],area:data[1]+2**32*data[2],order:data.subarray(3)};
  };
}
module.exports={planner};
