#!/usr/bin/env node
/**
 * `hooks security-scan <files...>` returns findings (#1207).
 * Before: always {"success":false,"error":"Worker pool not initialized"} (pool never started; findings array spread
 * into an object). Needs the built dist/ (npm run build), like the other tests.
 */
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { ExtendedWorkerPool } = require('../dist/core/parallel-workers.js');
const { scanFiles } = require('../bin/security-scan.js');

let passed = 0, failed = 0;
async function t(name, fn) {
  try { await fn(); passed++; console.log(`  ok   ${name}`); }
  catch (e) { failed++; console.log(`  FAIL ${name}: ${e.message}`); }
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rv-security-scan-'));
const vuln = path.join(dir, 'vuln.js');
const clean = path.join(dir, 'clean.js');
fs.writeFileSync(vuln, 'const a = 1;\nexport function ev(c) { return eval(c); }\nconst password = "hunter2";\n');
fs.writeFileSync(clean, 'export const add = (a, b) => a + b;\n');

(async () => {
  console.log('hooks security-scan');
  await t('the unstarted pool still throws (the bug this works around)', async () => {
    await assert.rejects(new ExtendedWorkerPool().securityScan([vuln]), /Worker pool not initialized/);
  });
  await t('finds eval() and the hardcoded password on the right lines', async () => {
    const r = await scanFiles([vuln], ExtendedWorkerPool);
    assert.strictEqual(r.error, undefined, r.error);
    const got = r.findings.map((f) => `${f.rule}:${f.line}`).sort();
    assert.deepStrictEqual(got, ['no-eval:2', 'no-hardcoded-secrets:3']);
    assert.ok(r.findings.every((f) => f.file === vuln && f.severity && f.message));
  });
  await t('returns {findings: [], scanned} for a clean file, not an error', async () => {
    const r = await scanFiles([clean], ExtendedWorkerPool);
    assert.deepStrictEqual(r, { findings: [], scanned: 1 });
  });
  await t('output is a findings array, not an array spread into {"0":…}', async () => {
    const r = await scanFiles([vuln, clean], ExtendedWorkerPool);
    assert.ok(Array.isArray(r.findings) && !('0' in r));
    assert.strictEqual(r.scanned, 2);
  });
  await t('missing files are skipped', async () => {
    const r = await scanFiles([path.join(dir, 'nope.js'), vuln], ExtendedWorkerPool);
    assert.strictEqual(r.findings.length, 2);
  });
  await t('works without RUVECTOR_PARALLEL=1 (the pool is disabled by default)', async () => {
    assert.notStrictEqual(process.env.RUVECTOR_PARALLEL, '1');
    const r = await scanFiles([vuln], ExtendedWorkerPool);
    assert.strictEqual(r.error, undefined, r.error);
  });
  await t('no worker pool: says so instead of throwing', async () => {
    const r = await scanFiles([vuln], undefined);
    assert.strictEqual(r.error, 'worker pool unavailable');
  });
  await t('cli.js wires it: security-scan calls scanFiles', async () => {
    const src = fs.readFileSync(path.join(__dirname, '..', 'bin', 'cli.js'), 'utf8');
    const block = src.slice(src.indexOf("command('security-scan')"), src.indexOf("command('rag-context')"));
    assert.ok(/scanFiles\(files, ExtendedWorkerPool\)/.test(block) && !/new ExtendedWorkerPool\(\)/.test(block));
  });
  fs.rmSync(dir, { recursive: true, force: true });
  console.log(`\n${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})();
