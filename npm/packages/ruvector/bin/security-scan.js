'use strict';
/**
 * security-scan.js: `hooks security-scan <files...>` (#1207).
 *
 * The command always printed {"success":false,"error":"Worker pool not initialized"}: it built an ExtendedWorkerPool
 * but never init()-ed it (and the pool is disabled unless RUVECTOR_PARALLEL=1), so execute() threw. Had it run,
 * `...results` would have spread the findings array into {"0":…,"1":…}. This starts a one-worker pool, scans, shuts
 * it down, and returns the same {findings, scanned} shape as the fallback scanner. Test: test/security-scan.js.
 */
async function scanFiles(files, Pool) {
  const list = Array.isArray(files) ? files : [];
  if (!Pool) return { findings: [], scanned: list.length, error: 'worker pool unavailable' };
  const pool = new Pool({ enabled: true, numWorkers: 1 });
  try {
    await pool.init();
    const findings = await pool.securityScan(list);
    return { findings: Array.isArray(findings) ? findings : [], scanned: list.length };
  } catch (e) {
    return { findings: [], scanned: list.length, error: e && e.message ? e.message : String(e) };
  } finally {
    try { await pool.shutdown(); } catch (_) { /* nothing left to stop */ }
  }
}

module.exports = { scanFiles };
