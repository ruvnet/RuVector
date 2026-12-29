//! Untrusted artifact bytes must not drive allocations larger than the input.
//!
//! `unpack_artifact` reads length prefixes from the artifact (reachable via
//! the C ABI `fpga_load_artifact` and the wasm bindings). A length must be
//! backed by bytes actually present before a buffer of that size is created.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ruvector_fpga_transformer::artifact::{pack_artifact, unpack_artifact, Manifest, TestVector};
use ruvector_fpga_transformer::types::{FixedShape, QuantSpec};
use ruvector_fpga_transformer::ModelArtifact;

struct LargestAlloc;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for LargestAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::SeqCst);
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::SeqCst);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LARGEST.fetch_max(new_size, Ordering::SeqCst);
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: LargestAlloc = LargestAlloc;

const LIMIT: usize = 1024 * 1024;

/// Tests run on parallel threads; measure one unpack at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn sample() -> ModelArtifact {
    ModelArtifact {
        manifest: Manifest {
            name: "alloc_bound".into(),
            model_hash: "00".into(),
            shape: FixedShape::micro(),
            quant: QuantSpec::int8(),
            io: Default::default(),
            backend: Default::default(),
            tests: Default::default(),
        },
        weights: vec![1, 2, 3, 4],
        bitstream: None,
        calibration: None,
        test_vectors: vec![TestVector {
            tokens: vec![1],
            expected: vec![2],
            max_abs_err: 0,
        }],
        signature: [0u8; 64],
        pubkey: [0u8; 32],
    }
}

/// Offset of the u64 weights length prefix in a packed artifact.
fn weights_len_offset(packed: &[u8]) -> usize {
    let manifest_len = u32::from_le_bytes(packed[6..10].try_into().unwrap()) as usize;
    10 + manifest_len
}

fn assert_rejected_without_large_alloc(bytes: &[u8]) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    LARGEST.store(0, Ordering::SeqCst);
    let result = unpack_artifact(bytes);
    let largest = LARGEST.load(Ordering::SeqCst);
    assert!(result.is_err(), "truncated artifact must be rejected");
    assert!(
        largest < LIMIT,
        "unpacking {} bytes allocated a {largest}-byte buffer",
        bytes.len()
    );
}

#[test]
fn declared_weights_length_must_be_backed_by_input() {
    let mut packed = pack_artifact(&sample()).unwrap();
    let off = weights_len_offset(&packed);
    packed[off..off + 8].copy_from_slice(&(1024u64 * 1024 * 1024).to_le_bytes());
    packed.truncate(off + 8 + 16);
    assert_rejected_without_large_alloc(&packed);
}

#[test]
fn declared_blob_length_must_be_backed_by_input() {
    let mut packed = pack_artifact(&sample()).unwrap();
    let off = weights_len_offset(&packed);
    let blob_flag = off + 8 + 4; // after the 4 weight bytes
    packed.truncate(blob_flag);
    packed.push(1);
    packed.extend_from_slice(&(100u64 * 1024 * 1024).to_le_bytes());
    packed.extend_from_slice(&[0u8; 16]);
    assert_rejected_without_large_alloc(&packed);
}

#[test]
fn declared_test_vector_counts_must_be_backed_by_input() {
    let mut packed = pack_artifact(&sample()).unwrap();
    let off = weights_len_offset(&packed);
    let vec_count = off + 8 + 4 + 1 + 1; // weights, no bitstream, no calibration
    packed.truncate(vec_count);
    packed.extend_from_slice(&1u32.to_le_bytes()); // one vector
    packed.extend_from_slice(&0u16.to_le_bytes()); // no tokens
    packed.extend_from_slice(&1_000_000u32.to_le_bytes()); // expected count
    assert_rejected_without_large_alloc(&packed);
}

#[test]
fn well_formed_artifact_still_round_trips() {
    let original = sample();
    let packed = pack_artifact(&original).unwrap();
    let unpacked = unpack_artifact(&packed).unwrap();
    assert_eq!(unpacked.weights, original.weights);
    assert_eq!(unpacked.test_vectors.len(), 1);
}
