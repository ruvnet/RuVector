//! Product Quantization for compressed distance computation
//!
//! Splits D-dimensional vectors into M subspaces of D/M dimensions each,
//! then quantizes each subspace independently using k-means (k=256 centroids).

use crate::distance::{l2_squared, FlatVectors};
use crate::error::{DiskAnnError, Result};
use crate::quantize::Quantizer;
use bincode::{Decode, Encode};
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Number of centroids per PQ subspace (1-byte code = 256 centroids).
const PQ_CENTROIDS: usize = 256;

/// Maximum number of vectors sampled for k-means codebook training (~128 samples/centroid).
/// Subsampling avoids `O(N)` Lloyd sweeps across millions of vectors while preserving
/// centroid accuracy, matching standard Faiss / DiskANN PQ training practice.
const MAX_PQ_TRAINING_SAMPLES: usize = 32_768;

/// Per-query precomputed state for PQ: the flat asymmetric distance table
/// (`m * 256` f32s) plus a back-reference to `m` so [`Quantizer::distance`]
/// can compute the lookup without re-reading the centroids.
#[derive(Clone, Debug)]
pub struct PqQuery {
    /// Flat table[subspace * 256 + centroid] = sub-distance.
    pub table: Vec<f32>,
}

/// Product Quantizer with M subspaces, 256 centroids each (1 byte per subspace)
#[derive(Debug, Clone, Serialize, Deserialize, Encode, Decode)]
pub struct ProductQuantizer {
    /// Number of subspaces
    pub m: usize,
    /// Dimensions per subspace
    pub dsub: usize,
    /// Total dimensions
    pub dim: usize,
    /// Centroids: `[m][256][dsub]`
    pub centroids: Vec<Vec<Vec<f32>>>,
    /// Whether the PQ has been trained
    pub trained: bool,
}

impl ProductQuantizer {
    /// Create a new PQ with M subspaces for D-dimensional vectors
    pub fn new(dim: usize, m: usize) -> Result<Self> {
        if m == 0 || dim % m != 0 {
            return Err(DiskAnnError::InvalidConfig(format!(
                "dim ({dim}) must be divisible by non-zero m ({m})"
            )));
        }
        let dsub = dim / m;
        Ok(Self {
            m,
            dsub,
            dim,
            centroids: Vec::new(),
            trained: false,
        })
    }

    /// Train PQ centroids using k-means on owned training vectors.
    pub fn train(&mut self, vectors: &[Vec<f32>], iterations: usize) -> Result<()> {
        if vectors.is_empty() {
            return Err(DiskAnnError::Empty);
        }
        if vectors[0].len() != self.dim {
            return Err(DiskAnnError::DimensionMismatch {
                expected: self.dim,
                actual: vectors[0].len(),
            });
        }

        let mut rng = rand::thread_rng();
        let sample_indices = sample_training_indices(vectors.len(), &mut rng);
        let base_seed = rng.next_u64();
        let dsub = self.dsub;
        let sample_len = sample_indices.len();

        self.centroids = (0..self.m)
            .into_par_iter()
            .map(|sub| {
                let offset = sub * dsub;
                let mut flat_sub = Vec::with_capacity(sample_len * dsub);
                for &idx in &sample_indices {
                    flat_sub.extend_from_slice(&vectors[idx][offset..offset + dsub]);
                }
                let sub_seed = base_seed ^ (sub as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                train_subspace(&flat_sub, sample_len, dsub, iterations, sub_seed)
            })
            .collect();

        self.trained = true;
        Ok(())
    }

    /// Train PQ centroids directly over contiguous [`FlatVectors`] without cloning the full slab.
    ///
    /// `seed` fixes the training sample and k-means++ initialisation; `None` draws from OS entropy.
    pub(crate) fn train_flat(
        &mut self,
        vectors: &FlatVectors,
        iterations: usize,
        seed: Option<u64>,
    ) -> Result<()> {
        let n = vectors.len();
        if n == 0 {
            return Err(DiskAnnError::Empty);
        }
        if vectors.dim != self.dim {
            return Err(DiskAnnError::DimensionMismatch {
                expected: self.dim,
                actual: vectors.dim,
            });
        }

        let mut rng = match seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_entropy(),
        };
        let sample_indices = sample_training_indices(n, &mut rng);
        let base_seed = rng.next_u64();
        let dsub = self.dsub;
        let sample_len = sample_indices.len();

        self.centroids = (0..self.m)
            .into_par_iter()
            .map(|sub| {
                let offset = sub * dsub;
                let mut flat_sub = Vec::with_capacity(sample_len * dsub);
                for &idx in &sample_indices {
                    let row = vectors.get(idx);
                    flat_sub.extend_from_slice(&row[offset..offset + dsub]);
                }
                let sub_seed = base_seed ^ (sub as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                train_subspace(&flat_sub, sample_len, dsub, iterations, sub_seed)
            })
            .collect();

        self.trained = true;
        Ok(())
    }

    /// Encode a single vector into PQ codes (M bytes).
    pub fn encode(&self, vector: &[f32]) -> Result<Vec<u8>> {
        if !self.trained {
            return Err(DiskAnnError::PqNotTrained);
        }
        if vector.len() != self.dim {
            return Err(DiskAnnError::DimensionMismatch {
                expected: self.dim,
                actual: vector.len(),
            });
        }

        let mut codes = vec![0u8; self.m];
        self.encode_into(vector, &mut codes);
        Ok(codes)
    }

    /// Encode all vectors in [`FlatVectors`] in parallel into a contiguous `n * m` byte buffer.
    pub(crate) fn encode_flat(&self, vectors: &FlatVectors) -> Result<Vec<u8>> {
        if !self.trained {
            return Err(DiskAnnError::PqNotTrained);
        }
        if vectors.dim != self.dim {
            return Err(DiskAnnError::DimensionMismatch {
                expected: self.dim,
                actual: vectors.dim,
            });
        }

        let n = vectors.len();
        let mut codes = vec![0u8; n * self.m];
        codes
            .par_chunks_exact_mut(self.m)
            .enumerate()
            .for_each(|(idx, dst)| {
                self.encode_into(vectors.get(idx), dst);
            });
        Ok(codes)
    }

    #[inline]
    fn encode_into(&self, vector: &[f32], dst: &mut [u8]) {
        for (sub, slot) in dst.iter_mut().enumerate() {
            let offset = sub * self.dsub;
            let subvec = &vector[offset..offset + self.dsub];
            let mut best_dist = f32::MAX;
            let mut best_c = 0u8;
            for (c, center) in self.centroids[sub].iter().enumerate() {
                let d = l2_squared(subvec, center);
                if d < best_dist {
                    best_dist = d;
                    best_c = c as u8;
                }
            }
            *slot = best_c;
        }
    }

    /// Populate a reusable flat asymmetric distance table (`m * 256` entries) for `query`.
    pub(crate) fn fill_distance_table(&self, query: &[f32], table: &mut Vec<f32>) -> Result<()> {
        if !self.trained {
            return Err(DiskAnnError::PqNotTrained);
        }
        if query.len() != self.dim {
            return Err(DiskAnnError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }

        let needed = self.m * PQ_CENTROIDS;
        if table.len() != needed {
            table.resize(needed, 0.0);
        }
        for sub in 0..self.m {
            let offset = sub * self.dsub;
            let subquery = &query[offset..offset + self.dsub];
            let base = sub * PQ_CENTROIDS;
            for (c, center) in self.centroids[sub].iter().enumerate() {
                table[base + c] = l2_squared(subquery, center);
            }
        }
        Ok(())
    }

    /// Build flat asymmetric distance table for a query vector.
    /// Returns flat `table[subspace * 256 + centroid_id] = distance`.
    pub fn build_distance_table(&self, query: &[f32]) -> Result<Vec<f32>> {
        let mut table = Vec::with_capacity(self.m * PQ_CENTROIDS);
        self.fill_distance_table(query, &mut table)?;
        Ok(table)
    }

    /// Compute approximate distance using flat precomputed table
    #[inline]
    pub fn distance_with_table(&self, codes: &[u8], table: &[f32]) -> f32 {
        crate::distance::pq_asymmetric_distance(codes, table, PQ_CENTROIDS)
    }
}

fn sample_training_indices<R: Rng + ?Sized>(n: usize, rng: &mut R) -> Vec<usize> {
    if n <= MAX_PQ_TRAINING_SAMPLES {
        return (0..n).collect();
    }
    let mut indices = rand::seq::index::sample(rng, n, MAX_PQ_TRAINING_SAMPLES).into_vec();
    indices.sort_unstable();
    indices
}

/// Train one subspace's 256 centroids using `O(k * n)` k-means++ seeding + Lloyd iterations
/// over a contiguous `n * dsub` slab.
fn train_subspace(
    flat_sub: &[f32],
    n: usize,
    dsub: usize,
    iterations: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut flat_centers = Vec::with_capacity(PQ_CENTROIDS * dsub);

    // First center chosen uniformly at random.
    let first = rng.gen_range(0..n);
    flat_centers.extend_from_slice(&flat_sub[first * dsub..(first + 1) * dsub]);

    // Incremental k-means++: maintain each point's squared distance to its nearest chosen
    // center so each new center costs O(n) distance evaluations instead of O(c * n).
    let mut min_dists: Vec<f32> = (0..n)
        .map(|i| l2_squared(&flat_sub[i * dsub..(i + 1) * dsub], &flat_centers[..dsub]))
        .collect();

    for c_idx in 1..PQ_CENTROIDS.min(n) {
        if c_idx > 1 {
            let prev_center = &flat_centers[(c_idx - 1) * dsub..c_idx * dsub];
            for (i, md) in min_dists.iter_mut().enumerate() {
                let d = l2_squared(&flat_sub[i * dsub..(i + 1) * dsub], prev_center);
                if d < *md {
                    *md = d;
                }
            }
        }

        let total: f64 = min_dists.iter().map(|&d| f64::from(d)).sum();
        if total < 1e-10 {
            while flat_centers.len() < PQ_CENTROIDS * dsub {
                let first_center = flat_centers[..dsub].to_vec();
                flat_centers.extend_from_slice(&first_center);
            }
            break;
        }

        let mut r = rng.gen::<f64>() * total;
        let mut picked = None;
        for (i, &d) in min_dists.iter().enumerate() {
            r -= f64::from(d);
            if r <= 0.0 {
                picked = Some(i);
                break;
            }
        }
        let chosen = picked.unwrap_or_else(|| rng.gen_range(0..n));
        flat_centers.extend_from_slice(&flat_sub[chosen * dsub..(chosen + 1) * dsub]);
    }

    while flat_centers.len() < PQ_CENTROIDS * dsub {
        let existing_count = flat_centers.len() / dsub;
        let pick = rng.gen_range(0..existing_count);
        let copy = flat_centers[pick * dsub..(pick + 1) * dsub].to_vec();
        flat_centers.extend_from_slice(&copy);
    }

    // Lloyd's iterations on contiguous buffers.
    let mut assignments = vec![0u8; n];
    let mut counts = vec![0u32; PQ_CENTROIDS];
    let mut sums = vec![0.0f32; PQ_CENTROIDS * dsub];

    for _ in 0..iterations {
        for (i, slot) in assignments.iter_mut().enumerate() {
            let sv = &flat_sub[i * dsub..(i + 1) * dsub];
            let mut best_dist = f32::MAX;
            let mut best_c = 0u8;
            for c in 0..PQ_CENTROIDS {
                let center = &flat_centers[c * dsub..(c + 1) * dsub];
                let d = l2_squared(sv, center);
                if d < best_dist {
                    best_dist = d;
                    best_c = c as u8;
                }
            }
            *slot = best_c;
        }

        counts.fill(0);
        sums.fill(0.0);
        for (i, &a) in assignments.iter().enumerate() {
            let ci = a as usize;
            counts[ci] += 1;
            let sv = &flat_sub[i * dsub..(i + 1) * dsub];
            let dst = &mut sums[ci * dsub..(ci + 1) * dsub];
            for (acc, &val) in dst.iter_mut().zip(sv) {
                *acc += val;
            }
        }

        for c in 0..PQ_CENTROIDS {
            let count = counts[c];
            if count > 0 {
                let inv = 1.0 / count as f32;
                let center = &mut flat_centers[c * dsub..(c + 1) * dsub];
                let sum = &sums[c * dsub..(c + 1) * dsub];
                for (dst, &s) in center.iter_mut().zip(sum) {
                    *dst = s * inv;
                }
            }
        }
    }

    flat_centers
        .chunks_exact(dsub)
        .map(<[f32]>::to_vec)
        .collect()
}

impl Quantizer for ProductQuantizer {
    type Query = PqQuery;

    fn dim(&self) -> usize {
        self.dim
    }

    fn code_bytes(&self) -> usize {
        self.m
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn train(&mut self, vectors: &[Vec<f32>], iterations: usize) -> Result<()> {
        ProductQuantizer::train(self, vectors, iterations)
    }

    fn encode(&self, vector: &[f32]) -> Result<Vec<u8>> {
        ProductQuantizer::encode(self, vector)
    }

    fn prepare_query(&self, query: &[f32]) -> Result<Self::Query> {
        let table = self.build_distance_table(query)?;
        Ok(PqQuery { table })
    }

    #[inline]
    fn distance(&self, query: &Self::Query, code: &[u8]) -> f32 {
        crate::distance::pq_asymmetric_distance(code, &query.table, 256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pq_train_encode() {
        let mut pq = ProductQuantizer::new(8, 2).unwrap();
        let vectors: Vec<Vec<f32>> = (0..100)
            .map(|i| (0..8).map(|d| (i * 7 + d) as f32 / 100.0).collect())
            .collect();
        pq.train(&vectors, 5).unwrap();

        let codes = pq.encode(&vectors[0]).unwrap();
        assert_eq!(codes.len(), 2); // M=2 subspaces

        let table = pq.build_distance_table(&vectors[0]).unwrap();
        let dist = pq.distance_with_table(&codes, &table);
        // Self-distance through PQ should be very small
        assert!(dist < 0.1, "self-distance was {dist}");
    }
}
