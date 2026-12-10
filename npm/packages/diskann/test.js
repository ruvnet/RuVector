const assert = require('assert');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { DiskAnn } = require('./index.js');

console.log('Testing @ruvector/diskann...');

const DIM = 32;
const vecFor = (i) => {
  const vec = new Float32Array(DIM);
  for (let d = 0; d < DIM; d++) vec[d] = Math.sin(i * 0.1 + d * 0.3);
  return vec;
};

try {
  const index = new DiskAnn({ dim: DIM, maxDegree: 16, buildBeam: 32, searchBeam: 32, alpha: 1.2 });
  const n = 200;
  for (let i = 0; i < n; i++) index.insert(`vec-${i}`, vecFor(i));
  assert.strictEqual(index.count(), n);
  console.log(`✓ Inserted ${n} vectors`);

  index.build();
  const results = index.search(vecFor(42), 5);
  assert.strictEqual(results.length, 5);
  assert.strictEqual(results[0].id, 'vec-42');
  console.log(`✓ search() top result ${results[0].id} (distance ${results[0].distance.toFixed(6)})`);

  assert.throws(() => index.search(new Float32Array(DIM - 1), 5), /Dimension mismatch/);
  console.log('✓ dimension mismatch throws');

  assert.strictEqual(index.delete('vec-42'), true);
  assert.strictEqual(index.delete('vec-42'), false);
  assert.ok(!index.search(vecFor(42), 5).some((r) => r.id === 'vec-42'));
  console.log('✓ delete() removes the id from results');

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'diskann-test-'));
  try {
    index.save(dir);
    const loaded = DiskAnn.load(dir);
    assert.strictEqual(loaded.isMmapBacked(), false);
    assert.strictEqual(loaded.count(), n - 1);
    assert.strictEqual(loaded.search(vecFor(43), 1)[0].id, 'vec-43');
    console.log('✓ save()/load() round trip');

    const mmapped = DiskAnn.loadMmap(dir);
    assert.strictEqual(mmapped.isMmapBacked(), true);
    assert.strictEqual(mmapped.count(), n - 1);
    assert.deepStrictEqual(mmapped.search(vecFor(43), 5), loaded.search(vecFor(43), 5));
    assert.throws(() => mmapped.insert('extra', vecFor(0)), /mmap-loaded index/);
    console.log('✓ loadMmap() round trip, parity with load(), and read-only insert guard');

    // A corrupt index file must throw a JS error, not abort the process.
    fs.writeFileSync(path.join(dir, 'graph.bin'), Buffer.alloc(3));
    assert.throws(() => DiskAnn.load(dir), /graph\.bin/);
    assert.throws(() => DiskAnn.loadMmap(dir), /graph\.bin/);
    console.log('✓ corrupt graph.bin throws instead of crashing');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }

  // Verify loadMmap() keeps post-load RSS delta well below the vector slab size.
  // The probe re-launches process.execPath. Under qemu-user (the linux-arm64 CI job) that child is a
  // foreign-arch binary run natively and cannot start, and RSS under emulation means nothing; the
  // native-platform CI steps still run it.
  if (process.env.DISKANN_SKIP_RSS_PROBE === '1') {
    console.log('- loadMmap() RSS probe skipped (DISKANN_SKIP_RSS_PROBE=1, emulated runner)');
  } else {
    const rssDir = fs.mkdtempSync(path.join(os.tmpdir(), 'diskann-mmap-rss-'));
    try {
      const slabDim = 512;
      const slabN = 32768; // 32,768 * 512 * 4 = 64.0 MiB vectors.bin slab
      const flat = new Float32Array(slabN * slabDim);
      const ids = new Array(slabN);
      for (let i = 0; i < slabN; i++) {
        ids[i] = `id-${i}`;
        flat[i * slabDim + (i % slabDim)] = 1.0;
        flat[i * slabDim + ((i * 7) % slabDim)] = 0.5;
      }
      const big = new DiskAnn({ dim: slabDim, maxDegree: 8, buildBeam: 16, searchBeam: 16, alpha: 1.2 });
      big.insertBatch(ids, flat, slabDim);
      big.build();
      big.save(rssDir);

      const slabBytes = fs.statSync(path.join(rssDir, 'vectors.bin')).size;
      const probeScript = `
        const { DiskAnn } = require(${JSON.stringify(path.join(__dirname, 'index.js'))});
        const rss0 = process.memoryUsage().rss;
        const idx = DiskAnn.loadMmap(${JSON.stringify(rssDir)});
        const rss1 = process.memoryUsage().rss;
        const q = new Float32Array(${slabDim});
        q[5] = 1.0;
        const hits = idx.search(q, 3);
        console.log(JSON.stringify({ rss0, rss1, delta: Math.max(0, rss1 - rss0), count: idx.count(), topHits: hits.length }));
      `;
      const out = JSON.parse(execFileSync(process.execPath, ['-e', probeScript], { encoding: 'utf8' }).trim());
      assert.strictEqual(out.count, slabN);
      assert.strictEqual(out.topHits, 3);
      assert.ok(
        out.delta < slabBytes * 0.35,
        `Expected loadMmap RSS delta (${(out.delta / 1048576).toFixed(1)} MiB) to be well below slab size (${(slabBytes / 1048576).toFixed(1)} MiB)`
      );
      console.log(
        `✓ loadMmap() RSS delta ${(out.delta / 1048576).toFixed(1)} MiB << ${(slabBytes / 1048576).toFixed(1)} MiB vector slab`
      );
    } finally {
      fs.rmSync(rssDir, { recursive: true, force: true });
    }
  }

  console.log('\nAll tests passed!');
} catch (e) {
  console.error('✗ Test failed:', e.message);
  process.exitCode = 1;
}
