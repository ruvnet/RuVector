//! Bulk-build glue between the PostgreSQL heap scan and the in-memory builder.
//!
//! `CREATE INDEX` / `REINDEX` collect vectors into a [`GraphBuilder`] while the
//! graph fits in `maintenance_work_mem`, build it (on `1 + parallel workers`
//! threads, the worker count PostgreSQL plans for the index), and write every
//! node page exactly once in the existing v2 page layout.
//!
//! If the graph would exceed `maintenance_work_mem`, the vectors collected so
//! far are built and written, and the remaining tuples go through the regular
//! on-disk insert path (`hnsw_insert_vector`), as pgvector does.

use super::*;
use crate::index::hnsw_build::{BuildError, BuildParams, BuiltGraph, GraphBuilder};

/// Per-build state carried through the heap scan callback.
pub(super) struct BulkState {
    builder: Option<GraphBuilder>,
    tids: Vec<ItemPointerData>,
    mem_limit: usize,
    threads: usize,
    spilled: bool,
}

impl BulkState {
    pub(super) unsafe fn new(heap: Relation, index: Relation, index_info: *mut IndexInfo) -> Self {
        let mem_limit = (pg_sys::maintenance_work_mem.max(64) as usize).saturating_mul(1024);
        let threads = build_threads(heap, index, index_info);
        pgrx::log!(
            "HNSW v2: in-memory build, maintenance_work_mem={} kB, threads={}",
            mem_limit / 1024,
            threads
        );
        Self {
            builder: None,
            tids: Vec::new(),
            mem_limit,
            threads,
            spilled: false,
        }
    }
}

/// Leader plus the parallel workers PostgreSQL would assign to this index.
unsafe fn build_threads(heap: Relation, index: Relation, index_info: *mut IndexInfo) -> usize {
    #[cfg(feature = "pg17")]
    let workers = {
        let _ = (heap, index);
        (*index_info).ii_ParallelWorkers
    };
    #[cfg(not(feature = "pg17"))]
    let workers = {
        let _ = index_info;
        pg_sys::plan_create_index_workers((*heap).rd_id, (*index).rd_id)
    };
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    (workers.max(0) as usize + 1).min(available).max(1)
}

fn build_params(meta: &HnswMetaPage) -> BuildParams {
    BuildParams {
        m: meta.m as usize,
        m0: meta.m0 as usize,
        ef_construction: meta.ef_construction as usize,
        max_links_l0: MAX_NEIGHBORS_L0,
        max_links_upper: MAX_NEIGHBORS,
        metric: byte_to_metric(meta.metric),
    }
}

/// Accept one heap tuple during the build scan.
pub(super) unsafe fn add_tuple(
    index: Relation,
    state: &mut BulkState,
    vector: &[f32],
    tid: ItemPointerData,
    meta: &mut HnswMetaPage,
) {
    if state.spilled {
        hnsw_insert_vector(index, vector, tid, meta);
        return;
    }
    if state.builder.is_none() {
        // Same rule as the insert path: the first tuple fixes the dimensions.
        meta.dimensions = vector.len() as u32;
        state.builder = Some(GraphBuilder::new(vector.len(), build_params(meta)));
    }
    let builder = state.builder.as_mut().expect("builder initialised above");
    if vector.len() != builder.dims() {
        pgrx::error!(
            "HNSW: vector has {} dimensions, index expects {}",
            vector.len(),
            builder.dims()
        );
    }
    let level = random_level(meta.m as usize, MAX_LAYERS - 1);
    if builder.len() > 0 && builder.estimated_bytes() + builder.node_bytes(level) > state.mem_limit
    {
        let built = builder.len();
        pgrx::notice!(
            "hnsw graph no longer fits into maintenance_work_mem after {} tuples; \
             building will take significantly more time",
            built
        );
        flush(index, state, meta);
        state.spilled = true;
        hnsw_insert_vector(index, vector, tid, meta);
        return;
    }
    builder.push(vector, level);
    state.tids.push(tid);
}

/// Build and write whatever is still held in memory.
pub(super) unsafe fn finish(index: Relation, state: &mut BulkState, meta: &mut HnswMetaPage) {
    if !state.spilled {
        flush(index, state, meta);
    }
}

unsafe fn flush(index: Relation, state: &mut BulkState, meta: &mut HnswMetaPage) {
    let builder = match state.builder.take() {
        Some(b) if b.len() > 0 => b,
        _ => return,
    };
    let started = std::time::Instant::now();
    let old_mask = block_signals();
    let result = builder.build(
        state.threads,
        || restore_signals(&old_mask),
        interrupt_pending,
    );
    restore_signals(&old_mask);
    let graph = match result {
        Ok(g) => g,
        Err(BuildError::Aborted) => {
            pgrx::check_for_interrupts!();
            pgrx::error!("HNSW: index build was interrupted");
        }
        Err(BuildError::WorkerPanicked) => pgrx::error!("HNSW: in-memory graph build failed"),
    };
    let built = started.elapsed();
    write_graph(index, &graph, &state.tids, meta);
    pgrx::log!(
        "HNSW v2: built {} nodes in memory in {:?} on {} threads, wrote pages in {:?}, \
         {} nodes with fewer than m0 layer-0 links",
        graph.len(),
        built,
        state.threads,
        started.elapsed() - built,
        graph.short_layer0_nodes(meta.ef_construction as usize, meta.m0 as usize)
    );
    state.tids = Vec::new();
}

fn interrupt_pending() -> bool {
    // SAFETY: a sig_atomic_t flag set by PostgreSQL's signal handlers; read only.
    unsafe { ptr::read_volatile(ptr::addr_of!(pg_sys::InterruptPending)) != 0 }
}

/// Block every signal so helper threads inherit a full mask; PostgreSQL's
/// handlers must only ever run on the backend's main thread.
unsafe fn block_signals() -> libc::sigset_t {
    let mut all: libc::sigset_t = std::mem::zeroed();
    let mut old: libc::sigset_t = std::mem::zeroed();
    libc::sigfillset(&mut all);
    libc::pthread_sigmask(libc::SIG_BLOCK, &all, &mut old);
    old
}

unsafe fn restore_signals(old: &libc::sigset_t) {
    libc::pthread_sigmask(libc::SIG_SETMASK, old, ptr::null_mut());
}

/// Write each node to its own page (v2 layout: header, vector, neighbor lists
/// for layers 0..=level), in id order, so node `id` lands on `first + id`.
unsafe fn write_graph(
    index: Relation,
    graph: &BuiltGraph,
    tids: &[ItemPointerData],
    meta: &mut HnswMetaPage,
) {
    let first = pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM);
    let dims = meta.dimensions as usize;
    let header_end = size_of::<PageHeaderData>() + size_of::<HnswNodePageHeader>();
    let neighbor_size = size_of::<HnswNeighbor>();

    for id in 0..graph.len() {
        if id % 1024 == 0 {
            pgrx::check_for_interrupts!();
        }
        let layers = &graph.links[id];
        let links: usize = layers.iter().map(Vec::len).sum();
        let end = header_end + dims * size_of::<f32>() + links * neighbor_size;
        if end > pg_sys::BLCKSZ as usize || layers.len() > MAX_LAYERS {
            pgrx::error!(
                "HNSW: node {} needs {} bytes, more than one {}-byte page",
                id,
                end,
                pg_sys::BLCKSZ
            );
        }

        let buffer = pg_sys::ReadBuffer(index, P_NEW_BLOCK);
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
        let block = pg_sys::BufferGetBlockNumber(buffer);
        if block != first + id as BlockNumber {
            pg_sys::UnlockReleaseBuffer(buffer);
            pgrx::error!(
                "HNSW: expected new block {}, got {}",
                first + id as BlockNumber,
                block
            );
        }
        let page = pg_sys::BufferGetPage(buffer);
        pg_sys::PageInit(page, pg_sys::BLCKSZ as Size, 0);

        let mut header = HnswNodePageHeader {
            page_type: HNSW_PAGE_NODE,
            max_layer: graph.levels[id],
            flags: 0,
            _padding: 0,
            item_id: tids[id],
            neighbor_counts: [0; MAX_LAYERS],
        };
        for (layer, list) in layers.iter().enumerate() {
            header.neighbor_counts[layer] = list.len() as u8;
        }
        let data = (page as *mut u8).add(size_of::<PageHeaderData>());
        ptr::write_unaligned(data as *mut HnswNodePageHeader, header);
        let vector = graph.vector(id);
        let mut out = data.add(size_of::<HnswNodePageHeader>());
        ptr::copy_nonoverlapping(vector.as_ptr() as *const u8, out, dims * size_of::<f32>());
        out = out.add(dims * size_of::<f32>());
        for list in layers {
            for &(n, d) in list {
                let entry = HnswNeighbor {
                    block_num: first + n,
                    distance: d,
                };
                ptr::write_unaligned(out as *mut HnswNeighbor, entry);
                out = out.add(neighbor_size);
            }
        }
        pg_sys::MarkBufferDirty(buffer);
        pg_sys::UnlockReleaseBuffer(buffer);
    }

    if let Some(entry) = graph.entry {
        meta.entry_point = first + entry;
        meta.max_layer = graph.max_layer as u16;
    }
    meta.node_count += graph.len() as u64;
}
