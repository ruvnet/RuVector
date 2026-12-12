export interface OrderingScore {
  method: 'input' | 'bfs' | 'reverse-bfs' | 'cut' | 'reverse-cut';
  /** Largest number of read vertices touching at least one unread vertex. */
  peak: number;
  /** Sum of frontier sizes over every prefix. */
  area: number;
}
export interface OrderingPlan extends OrderingScore {
  order: Uint32Array;
  candidates: OrderingScore[];
  /** Elapsed WASM partition construction and validation, included in planningMs. */
  partitionMs: number;
  /** Elapsed call time excluding imports and WASM initialization. */
  planningMs: number;
}
/** Simple undirected unit-weight graph with dense vertex IDs starting at zero. */
export function optimizeOrdering(
  vertexCount: number,
  endpoints: Uint32Array,
  options?: { strategy?: 'adaptive' | 'cheap' | 'compare' },
): OrderingPlan;
