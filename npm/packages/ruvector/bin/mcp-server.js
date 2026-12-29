#!/usr/bin/env node

/**
 * RuVector MCP Server
 *
 * Model Context Protocol server for RuVector hooks
 * Provides self-learning intelligence tools for Claude Code
 *
 * Usage:
 *   npx ruvector mcp start
 *   claude mcp add ruvector npx ruvector mcp start
 */

// Signal that this is an MCP server (enables parallel workers for embeddings)
process.env.MCP_SERVER = '1';

const { Server } = require('@modelcontextprotocol/sdk/server/index.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  ListResourcesRequestSchema,
  ListResourceTemplatesRequestSchema,
  ReadResourceRequestSchema,
} = require('@modelcontextprotocol/sdk/types.js');
const path = require('path');
const fs = require('fs');
const { serializeStore, resolveIntelStorePath } = require('./intel-store');
const memoryStore = require('./memory-store');
const recordValidate = require('./record-validate');
// weights_* tools; @ruvector/weight-space itself is loaded only inside a call
const weightsTools = require('./weights');
const { execFileSync } = require('child_process');

// ADR-256: default-deny MCP tool-access policy (RUVECTOR_MCP_ALLOW/DENY/PROFILE)
const { buildToolPolicy, isToolAllowed, filterAllowedTools } = require('./mcp-policy.js');
const MCP_TOOL_POLICY = buildToolPolicy(process.env);

// MetaHarness packages are ESM-only; the compiled SDK adapter preserves native
// import() and loads them only when one of these tools is called.
function loadMetaHarnessSdk() {
  return require('../dist/metaharness/index.js');
}

// ── Security Helpers ────────────────────────────────────────────────────────

/**
 * Validate a file path argument for RVF operations.
 * Prevents path traversal and restricts to safe locations.
 */
function validateRvfPath(filePath) {
  if (typeof filePath !== 'string' || filePath.length === 0) {
    throw new Error('Path must be a non-empty string');
  }
  // Block null bytes
  if (filePath.includes('\0')) {
    throw new Error('Path contains null bytes');
  }
  // Resolve to absolute, then canonicalize so symlinks cannot escape the roots.
  // For a path that does not exist yet, canonicalize its nearest existing
  // ancestor (any number of levels up) and re-append the missing tail; a
  // dangling symlink anywhere on the path is refused outright because the
  // write would follow it to wherever it points.
  let resolved = path.resolve(filePath);
  const missing = [];
  let probe = resolved;
  for (;;) {
    let exists = true;
    try { fs.lstatSync(probe); } catch { exists = false; }
    if (exists) {
      try {
        probe = fs.realpathSync(probe);
      } catch {
        throw new Error(`Access denied: '${probe}' is a dangling symbolic link`);
      }
      resolved = path.join(probe, ...missing);
      break;
    }
    const up = path.dirname(probe);
    if (up === probe) break; // nothing on the path exists: keep the lexical path
    missing.unshift(path.basename(probe));
    probe = up;
  }
  // Confine to the working directory plus any roots the operator opted into via
  // RUVECTOR_MCP_ROOTS (path-delimited). Anything else is refused: a denylist
  // cannot cover $HOME secrets such as ~/.ssh or ~/.npmrc.
  if (!getAllowedRoots().some(root => isWithin(root, resolved))) {
    throw new Error(`Access denied: path resolves to '${resolved}', which is outside the working directory. ` +
      'Set RUVECTOR_MCP_ROOTS to allow additional directories.');
  }
  return resolved;
}

/** validateRvfPath for every entry of an MCP `files` array argument. */
function validateFileList(files) {
  if (!Array.isArray(files) || files.length === 0) {
    throw new Error('files must be a non-empty array of paths');
  }
  return files.map(validateRvfPath);
}

function realOrResolved(p) {
  try { return fs.realpathSync(path.resolve(p)); } catch { return path.resolve(p); }
}

function getAllowedRoots() {
  const roots = [realOrResolved(process.cwd())];
  for (const r of (process.env.RUVECTOR_MCP_ROOTS || '').split(path.delimiter)) {
    if (r.trim()) roots.push(realOrResolved(r.trim()));
  }
  return roots;
}

function isWithin(root, target) {
  const rel = path.relative(root, target);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

// Keys that must never be used as dynamic object keys (prototype pollution).
const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
function assertSafeKey(key, what) {
  if (typeof key !== 'string' || key.length === 0 || UNSAFE_KEYS.has(key)) {
    throw new Error(`Invalid ${what}: ${JSON.stringify(key)}`);
  }
  return key;
}

// Positional CLI args must not be parsed as flags (option injection).
function assertPositional(value, what) {
  if (typeof value !== 'string' || value.startsWith('-')) {
    throw new Error(`Invalid ${what}: ${JSON.stringify(value)}`);
  }
  return value;
}

const BUILD_AGENT_FOCUS = ['quality', 'speed', 'security', 'testing', 'fullstack'];

/** Reject non-finite numbers and clamp to [min, max] (learning inputs from MCP clients). */
function boundedNumber(value, min, max, name) {
  const n = typeof value === 'number' ? value : parseFloat(value);
  if (!Number.isFinite(n)) throw new Error(`${name} must be a finite number, got ${JSON.stringify(value)}`);
  return Math.min(max, Math.max(min, n));
}

function jsonResult(obj, isError = false) {
  const out = { content: [{ type: 'text', text: JSON.stringify(obj, null, 2) }] };
  if (isError) out.isError = true;
  return out;
}

// Native VectorDB stores, as written by `ruvector create/insert`: the
// dimension lives in a <path>.meta.json sidecar next to the database.
// The sidecar is a separate path, so it is confined on its own: a symlinked
// sidecar must not redirect the read or write outside the allowed roots.
function vectorSidecarPath(dbPath) {
  return validateRvfPath(`${dbPath}.meta.json`);
}

function readVectorSidecar(dbPath) {
  try {
    const meta = JSON.parse(fs.readFileSync(vectorSidecarPath(dbPath), 'utf8'));
    const dimension = Number.isInteger(meta.dimension) && meta.dimension > 0 && meta.dimension <= recordValidate.LIMITS.maxDimension
      ? meta.dimension : null;
    return { dimension, metric: typeof meta.metric === 'string' ? meta.metric : 'cosine' };
  } catch {
    return { dimension: null, metric: 'cosine' };
  }
}

function openVectorStore(rawPath) {
  const dbPath = validateRvfPath(rawPath);
  if (!fs.existsSync(dbPath)) throw new Error(`Database not found: ${dbPath}`);
  const { dimension, metric } = readVectorSidecar(dbPath);
  if (!dimension) throw new Error(`No dimension recorded for ${dbPath} (missing ${path.basename(dbPath)}.meta.json); create it with vectordb_create`);
  const { VectorDB } = require('../dist/index.js');
  return { db: new VectorDB({ dimensions: dimension, storagePath: dbPath }), dbPath, dimension, metric };
}

// Mirrors Intelligence.routeState() in cli.js so MCP learning lands on the
// keys `hooks route` reads ("<task>:<ext>|<agent>").
function routeStateKey(task, file) {
  const t = task || '';
  const taskType = t.includes('fix') ? 'fix' :
                   t.includes('test') ? 'test' :
                   t.includes('refactor') ? 'refactor' :
                   t.includes('document') ? 'docs' : 'edit';
  let ext = '';
  if (file) {
    const idx = file.lastIndexOf('.');
    ext = idx >= 0 ? file.slice(idx).toLowerCase() : '';
  }
  return `${taskType}:${ext || 'unknown'}`;
}

function recordRoutePattern(data, state, agent, quality) {
  if (!agent || agent === 'unknown') return null;
  if (!data.patterns) data.patterns = {};
  const key = `${state}|${agent}`;
  const p = data.patterns[key] || { state, action: agent, q_value: 0.5, visits: 0, last_update: 0 };
  p.q_value = p.q_value + 0.1 * (quality - p.q_value);
  p.visits = (p.visits || 0) + 1;
  p.last_update = Math.floor(Date.now() / 1000);
  data.patterns[key] = p;
  return key;
}

function assertGitRef(ref) {
  if (typeof ref !== 'string' || ref.startsWith('-') || !/^[0-9A-Za-z._\/~^@{}:-]{1,200}$/.test(ref)) {
    throw new Error(`Invalid git revision: ${JSON.stringify(ref)}`);
  }
  return ref;
}

/**
 * Sanitize a shell argument to prevent command injection.
 * Strips shell metacharacters and limits length.
 */
function sanitizeShellArg(arg) {
  if (typeof arg !== 'string') return '';
  // Remove null bytes, backticks, $(), quotes, newlines, and other shell metacharacters
  return arg
    .replace(/\0/g, '')
    .replace(/[\r\n]/g, '')
    .replace(/[`$(){}|;&<>!'"\\]/g, '')
    .replace(/\.\./g, '')
    .slice(0, 4096);
}

/**
 * Run one rvlite_* MCP query.
 *
 * rvlite exports the `RvLite` class (also its default export); there is no
 * `Database` class. Its query methods are async and parse the text in-process
 * (WASM), so the query is never handed to a shell: shell-metacharacter
 * stripping would remove the parentheses, braces and quotes every SQL, Cypher
 * and SPARQL statement needs. Only NUL bytes and oversize input are rejected.
 *
 * With `db_path` the RVF file is loaded (path-confined like every other RVF
 * tool) but never written back: rvlite's RVF export only carries vector
 * state, so saving after a query would silently drop SQL tables.
 */
const RVLITE_MAX_QUERY_LEN = 65536;
async function runRvliteQuery(kind, args) {
  let rvliteModule;
  try {
    rvliteModule = await import('rvlite');
  } catch (_e) {
    return {
      success: false,
      error: 'rvlite package not installed',
      hint: 'Install with: npx ruvector add rvlite  (or: npm install rvlite)'
    };
  }
  const RvLite = rvliteModule.RvLite
    || (rvliteModule.default && rvliteModule.default.RvLite)
    || rvliteModule.default;
  if (typeof RvLite !== 'function') {
    throw new Error('installed rvlite does not export the RvLite class');
  }
  const query = args.query;
  if (typeof query !== 'string' || query.trim().length === 0) {
    throw new Error('query must be a non-empty string');
  }
  if (query.includes('\0')) throw new Error('query contains null bytes');
  if (query.length > RVLITE_MAX_QUERY_LEN) {
    throw new Error(`query exceeds ${RVLITE_MAX_QUERY_LEN} characters`);
  }
  let db;
  if (args.db_path) {
    const rvfPath = validateRvfPath(args.db_path);
    db = typeof RvLite.createWithRvf === 'function'
      ? await RvLite.createWithRvf({ rvfPath })
      : new RvLite({ rvfPath });
  } else {
    db = new RvLite({});
  }
  const results = await db[kind](query);
  const rows = Array.isArray(results) ? results
    : (results && Array.isArray(results.rows)) ? results.rows
    : (results && Array.isArray(results.bindings)) ? results.bindings
    : null;
  return {
    success: true,
    query_type: kind,
    results,
    row_count: rows ? rows.length : 0
  };
}

/**
 * Validate a numeric argument (returns integer or default).
 * Prevents injection via numeric-looking fields.
 */
function sanitizeNumericArg(arg, defaultVal) {
  const n = parseInt(arg, 10);
  return Number.isFinite(n) && n > 0 ? n : (defaultVal || 0);
}

const RUVECTOR_CLI = path.join(__dirname, 'cli.js');
const NPX_COMMAND = process.platform === 'win32' ? 'npx.cmd' : 'npx';

/**
 * Execute this package's CLI without a shell.
 *
 * MCP arguments are untrusted. Keeping the executable and every argument
 * separate prevents quotes, substitutions, and shell metacharacters from
 * becoming executable syntax.
 */
function runRuvectorCli(args, options = {}) {
  return execFileSync(process.execPath, [RUVECTOR_CLI, ...args.map(String)], {
    encoding: 'utf-8',
    ...options,
  });
}

/**
 * Execute an external npx package without a shell.
 */
function runNpxPackage(packageSpec, args, options = {}) {
  return execFileSync(NPX_COMMAND, [packageSpec, ...args.map(String)], {
    encoding: 'utf-8',
    ...options,
  });
}

/** Opt-in extras and their install state, for hooks_capabilities (lazy: loaded on call). */
function listExtrasForMcp() {
  const extras = require('./extras');
  return extras.listExtras().map((e) => ({
    key: e.key,
    package: e.pkg,
    why: e.why,
    bundled: !!e.bundled,
    installed: extras.isPackageInstalled(e.pkg),
    install: e.bundled ? null : `npx ruvector add ${e.key}`,
  }));
}

// MCP tool result returned when @ruvector/pi-brain is absent or unusable, so
// every brain_* handler surfaces the same actionable install hint (issue #661).
const BRAIN_MISSING_DEP_RESULT = {
  content: [{
    type: 'text',
    text: JSON.stringify({
      success: false,
      error: 'Brain tools require @ruvector/pi-brain',
      hint: 'npm install @ruvector/pi-brain',
    }, null, 2),
  }],
};

// Load a pi-brain client for the brain_* MCP tools.
//
// Returns `{ client }` on success or `{ missing: true }` when @ruvector/pi-brain
// is either not installed OR resolves to something that does not expose a usable
// PiBrainClient constructor. The handlers additionally guard the specific method
// they call: a package that constructs but lacks e.g. `.sync` surfaced as an
// opaque `TypeError: client.sync is not a function` before this (issue #661) —
// mirroring the CLI's `requirePiBrain()` behavior on the MCP surface. Any other
// error (network, auth, a real bug in a present package) is re-thrown for the
// caller's catch to report as an actual error rather than a missing-dep hint.
function loadBrainClient() {
  let piBrain;
  try {
    piBrain = require('@ruvector/pi-brain');
  } catch (e) {
    if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
      return { missing: true };
    }
    throw e;
  }
  const PiBrainClient = piBrain.PiBrainClient || piBrain.default;
  if (typeof PiBrainClient !== 'function') {
    return { missing: true };
  }
  const url = process.env.BRAIN_URL || 'https://pi.ruv.io';
  const key = process.env.PI || '';
  const client = new PiBrainClient({ url, key });
  return { client };
}

// Try to load the full IntelligenceEngine
let IntelligenceEngine = null;
let engineAvailable = false;

try {
  const core = require('../dist/core/intelligence-engine.js');
  IntelligenceEngine = core.IntelligenceEngine || core.default;
  engineAvailable = true;
} catch (e) {
  // IntelligenceEngine not available
}

// ADR-210 D0: shared embedding-provenance invariant — the SAME dist module
// bin/cli.js uses (loadProvenance there), so the MCP server's writes to
// .ruvector/intelligence.json enforce the same contract instead of bypassing
// it. When dist is missing, enforcement degrades exactly like the CLI:
// pre-ADR-210 behavior.
let provenanceMod = null;
try {
  provenanceMod = require('../dist/core/embedding-provenance.js');
} catch (e) {
  provenanceMod = null;
}

// Intelligence class with full RuVector stack support
/**
 * Write via temp file + rename so a concurrent reader (every Claude Code hook is
 * a separate `ruvector hooks …` process reading the same store) sees either the
 * old or the new file, never a torn one (#995; same as bin/cli.js, #634).
 */
function atomicWriteFileSync(filePath, data) {
  const dir = path.dirname(filePath);
  const tmp = path.join(dir, `.${path.basename(filePath)}.tmp.${process.pid}.${Date.now()}`);
  try {
    fs.writeFileSync(tmp, data);
    fs.renameSync(tmp, filePath);
  } catch (err) {
    try { fs.rmSync(tmp, { force: true }); } catch { /* best-effort temp cleanup */ }
    throw err;
  }
}

class Intelligence {
  constructor() {
    this.intelPath = this.getIntelPath();
    this.data = this.load();
    this.loadedMtimeMs = this.diskMtimeMs();
    this.engine = null;

    // Initialize full engine if available
    if (engineAvailable && IntelligenceEngine) {
      try {
        this.engine = new IntelligenceEngine({
          embeddingDim: 256,
          maxMemories: 100000,
          enableSona: true,
          enableAttention: true,
        });
        // Import existing data
        if (this.data) {
          this.engine.import(this.convertLegacyData(this.data), true);
        }
      } catch (e) {
        this.engine = null;
      }
    }
  }

  convertLegacyData(data) {
    const converted = { memories: [], routingPatterns: {}, errorPatterns: {}, coEditPatterns: {} };
    if (data.memories) {
      converted.memories = data.memories.map(m => ({
        id: m.id,
        content: m.content,
        type: m.memory_type || m.type || 'general',
        embedding: m.embedding || [],
        created: m.created || new Date().toISOString(),
        accessed: 0,
      }));
    }
    if (data.patterns) {
      for (const [key, value] of Object.entries(data.patterns)) {
        const [state, action] = key.split('|');
        if (state && action && !UNSAFE_KEYS.has(state) && !UNSAFE_KEYS.has(action)) {
          if (!Object.prototype.hasOwnProperty.call(converted.routingPatterns, state)) converted.routingPatterns[state] = {};
          converted.routingPatterns[state][action] = value.q_value || value || 0.5;
        }
      }
    }
    return converted;
  }

  getIntelPath() {
    return resolveIntelStorePath();
  }

  diskMtimeMs() {
    try { return fs.statSync(this.intelPath).mtimeMs; } catch { return 0; }
  }

  // CLI hooks (separate processes) write the same store while this server is
  // running. Reload before each tool call when the file changed on disk, so the
  // server's next save() does not overwrite their learning with a stale copy.
  syncEngineMemories() {
    if (this.engine && typeof this.engine.replaceMemories === 'function') {
      this.engine.replaceMemories(this.convertLegacyData(this.data).memories);
    }
  }

  /**
   * Update a memory in place. New content goes through the same embedder and
   * provenance gate as remember() (ADR-210), so an edit cannot create a mixed
   * store. Returns the updated view or null when the id is unknown.
   */
  async updateMemory(id, patch) {
    const hit = memoryStore.findMemory(this.data, id);
    if (!hit) return null;
    const clean = memoryStore.validateMemoryPatch(patch);
    let embedding;
    if (clean.content !== undefined) {
      let guard;
      if (this.engine) {
        embedding = await this.engine.embedAsync(clean.content);
        guard = this.guardVectorWrite(this.activeWriteProvenance(embedding));
      } else {
        embedding = this.embed(clean.content);
        guard = this.guardVectorWrite({ embedderKind: 'hash', modelId: null, dimension: embedding.length, normalize: true, prefixPolicy: 'none' });
      }
      if (!guard.ok) throw Object.assign(new Error(guard.error || 'store is read-only for vector writes (ADR-210)'), { code: 'ERR_EMBEDDING_PROVENANCE' });
    }
    const view = memoryStore.applyMemoryPatch(hit.memory, clean, embedding);
    this.syncEngineMemories();
    this.save();
    return view;
  }

  forgetMemories(ids) {
    const result = memoryStore.deleteMemories(this.data, ids);
    if (result.deleted.length > 0) {
      if (this.engine && typeof this.engine.forget === 'function') result.deleted.forEach(id => this.engine.forget(id));
      this.save();
    }
    return result;
  }

  refreshIfChanged() {
    const mtime = this.diskMtimeMs();
    if (mtime !== this.loadedMtimeMs) {
      this.data = this.load();
      this.loadedMtimeMs = mtime;
      // Another process changed the store: keep the engine's memory set (which
      // serves recall) in step, so deleted/edited memories are not returned.
      this.syncEngineMemories();
    }
  }

  load() {
    const defaults = () => ({ patterns: {}, memories: [], trajectories: [], errors: {}, agents: {}, edges: [] });
    // A missing store is a legitimate fresh start.
    if (!fs.existsSync(this.intelPath)) return defaults();
    let data;
    try {
      data = JSON.parse(fs.readFileSync(this.intelPath, 'utf-8'));
    } catch (err) {
      // #995: never swallow a corrupt read into empty defaults — the next save()
      // would write the emptiness over the real store. Quarantine the file (same
      // naming as bin/cli.js) so it is preserved, say so on stderr, and start
      // fresh. Unlike the CLI we do not throw: a long-lived MCP server that
      // refuses to start is worse than one that starts empty with the original
      // data set aside for restore.
      const quarantine = `${this.intelPath}.corrupt-${Date.now()}`;
      let moved = false;
      try { fs.renameSync(this.intelPath, quarantine); moved = true; } catch { /* reported below */ }
      console.error(
        `ruvector: intelligence store at ${this.intelPath} is corrupt (${err.message}); ` +
        (moved
          ? `quarantined to ${quarantine} — restore it or delete it. Starting with an empty store.`
          : `could not quarantine it; starting with an empty store.`)
      );
      return defaults();
    }
    // Untrusted on-disk input (ADR-210 security pass): a corrupted or
    // hand-edited store must not crash array/object consumers.
    if (!data || typeof data !== 'object' || Array.isArray(data)) return defaults();
    if (!Array.isArray(data.memories)) data.memories = [];
    // Every memory gets a stable id so get/update/forget can address it.
    memoryStore.ensureMemoryIds(data);
    return data;
  }

  // ==========================================================================
  // ADR-210 D0: embedding-provenance invariant for intelligence.json writes.
  // Same contract bin/cli.js enforces (this server previously bypassed it):
  // mismatched vector writes are refused naming both sides, legacy stores
  // (vectors without provenance) are read-only until `ruvector hooks reembed`,
  // and degraded reads warn once per process.
  // ==========================================================================

  storedProvenance() {
    const raw = this.data.embeddingProvenance || null;
    if (!provenanceMod) return raw;
    return provenanceMod.sanitizeProvenance(raw);
  }

  vectorMemoryCount() {
    const mems = Array.isArray(this.data.memories) ? this.data.memories : [];
    return mems.filter(m => m && Array.isArray(m.embedding) && m.embedding.length > 0).length;
  }

  /** Store predates ADR-210 (has vectors but no provenance record). */
  isLegacyVectorStore() {
    return !this.storedProvenance() && this.vectorMemoryCount() > 0;
  }

  /** Legacy default: hash, dimension inferred from the stored vectors. */
  inferredLegacyProvenance() {
    const mems = Array.isArray(this.data.memories) ? this.data.memories : [];
    const first = mems.find(m => m && Array.isArray(m.embedding) && m.embedding.length > 0);
    const dim = first ? first.embedding.length : 256;
    if (provenanceMod) return provenanceMod.legacyHashProvenance(dim);
    return { embedderKind: 'hash', modelId: null, dimension: dim, normalize: false, prefixPolicy: 'none' };
  }

  /** Provenance of the embedder that just produced `embedding`. */
  activeWriteProvenance(embedding) {
    if (this.engine && typeof this.engine.getActiveProvenance === 'function') {
      try { return this.engine.getActiveProvenance(); } catch {}
    }
    return { embedderKind: 'hash', modelId: null, dimension: embedding.length, normalize: true, prefixPolicy: 'none' };
  }

  /**
   * Gate a vector write (throws on refusal). Stamps provenance on the first
   * write to a fresh store; refuses mismatched writes naming both sides;
   * legacy stores are read-only until re-embedded.
   */
  checkVectorWrite(active) {
    if (!provenanceMod || !active) return; // enforcement needs the dist module
    if (this.isLegacyVectorStore()) {
      const legacy = this.inferredLegacyProvenance();
      const err = new Error(
        `Vector store ${this.intelPath} predates embedding provenance (ADR-210) and is read-only for vector writes. ` +
        `Stored vectors are treated as ${provenanceMod.describeProvenance(legacy)}; the active embedder is ` +
        `${provenanceMod.describeProvenance(active)}. Run 'ruvector hooks reembed' to re-embed and unlock it.`
      );
      err.code = 'ERR_LEGACY_STORE_READONLY';
      throw err;
    }
    const stored = this.storedProvenance();
    if (!stored) {
      this.data.embeddingProvenance = active;
      return;
    }
    provenanceMod.assertProvenanceMatch(stored, active, this.intelPath);
  }

  /**
   * Non-throwing write gate honoring RUVECTOR_REEMBED (D5): refuse (default)
   * rethrows; warn skips the write with one stderr warning per process.
   */
  guardVectorWrite(active) {
    try {
      this.checkVectorWrite(active);
      return { ok: true };
    } catch (e) {
      const policy = provenanceMod ? provenanceMod.resolveReembedPolicy() : 'refuse';
      if (policy === 'warn') {
        if (!Intelligence._reembedWarned) {
          Intelligence._reembedWarned = true;
          console.error(`ruvector: ${e.message} (RUVECTOR_REEMBED=warn: store stays read-only, write skipped)`);
        }
        return { ok: false, skipped: true, error: e.message };
      }
      if (policy === 'auto') e.message += ` (RUVECTOR_REEMBED=auto: run 'ruvector hooks reembed' — in-place re-embedding needs the CLI)`;
      throw e;
    }
  }

  /**
   * ADR-210: reads stay allowed on legacy/mismatched stores, but similarity
   * against differently-embedded vectors is meaningless — say so once.
   */
  warnRecallProvenance(active) {
    if (!provenanceMod || !active || Intelligence._recallWarned) return;
    let stored = this.storedProvenance();
    if (!stored && this.isLegacyVectorStore()) stored = this.inferredLegacyProvenance();
    if (!stored) return;
    const mismatches = provenanceMod.compareProvenance(stored, active);
    if (mismatches.length > 0) {
      Intelligence._recallWarned = true;
      console.error(
        `ruvector: recall quality degraded — stored vectors are ${provenanceMod.describeProvenance(stored)} ` +
        `but the query was embedded as ${provenanceMod.describeProvenance(active)} (differs on: ${mismatches.join(', ')}). ` +
        `Run 'ruvector hooks reembed' to fix.`
      );
    }
  }

  save() {
    const dir = path.dirname(this.intelPath);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });

    // Export engine data if available
    if (this.engine) {
      try {
        const engineData = this.engine.export();
        this.data.engineStats = engineData.stats;
      } catch {}
    }

    atomicWriteFileSync(this.intelPath, serializeStore(this.data));
    this.loadedMtimeMs = this.diskMtimeMs();
  }

  stats() {
    const baseStats = {
      total_patterns: Object.keys(this.data.patterns || {}).length,
      total_memories: (this.data.memories || []).length,
      total_trajectories: (this.data.trajectories || []).length,
      total_errors: Object.keys(this.data.errors || {}).length
    };

    if (this.engine) {
      try {
        const engineStats = this.engine.getStats();
        return {
          ...baseStats,
          engineEnabled: true,
          sonaEnabled: engineStats.sonaEnabled,
          attentionEnabled: engineStats.attentionEnabled,
          embeddingDim: engineStats.memoryDimensions,
          // ADR-210 D1: which embedder actually serves embeds right now
          embedderKind: engineStats.embedderKind,
          totalMemories: engineStats.totalMemories,
          totalEpisodes: engineStats.totalEpisodes,
          trajectoriesRecorded: engineStats.trajectoriesRecorded,
          patternsLearned: engineStats.patternsLearned,
          microLoraUpdates: engineStats.microLoraUpdates,
          ewcConsolidations: engineStats.ewcConsolidations,
        };
      } catch {}
    }

    return { ...baseStats, engineEnabled: false };
  }

  embed(text) {
    if (this.engine) {
      try {
        return this.engine.embed(text);
      } catch {}
    }
    // Fallback: 64-dim hash
    const embedding = new Array(64).fill(0);
    for (let i = 0; i < text.length; i++) {
      const idx = (text.charCodeAt(i) + i * 7) % 64;
      embedding[idx] += 1.0;
    }
    const norm = Math.sqrt(embedding.reduce((a, b) => a + b * b, 0));
    if (norm > 0) for (let i = 0; i < embedding.length; i++) embedding[i] /= norm;
    return embedding;
  }

  similarity(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    const dot = a.reduce((sum, v, i) => sum + v * b[i], 0);
    const normA = Math.sqrt(a.reduce((sum, v) => sum + v * v, 0));
    const normB = Math.sqrt(b.reduce((sum, v) => sum + v * v, 0));
    return normA > 0 && normB > 0 ? dot / (normA * normB) : 0;
  }

  async remember(content, type = 'general') {
    // Use engine if available (VectorDB storage)
    if (this.engine) {
      let entry = null;
      try {
        entry = await this.engine.remember(content, type, memoryStore.newMemoryId());
      } catch {}
      if (entry) {
        // ADR-210 D0: validate provenance BEFORE persisting. Refusals
        // propagate as errors (the tool handler reports them) — no silent
        // fallback into a mixed store.
        const guard = this.guardVectorWrite(this.activeWriteProvenance(entry.embedding));
        if (!guard.ok) return { stored: false, skipped: true, reason: guard.error };
        // Also store in legacy format
        this.data.memories = Array.isArray(this.data.memories) ? this.data.memories : [];
        this.data.memories.push({ id: entry.id, content, type, created: entry.created || new Date().toISOString(), embedding: entry.embedding });
        this.save();
        return { stored: true, id: entry.id, total: this.data.memories.length, engineStored: true };
      }
    }

    // Fallback
    const embedding = this.embed(content);
    // ADR-210 D0: same gate on the fallback hash path.
    const guard = this.guardVectorWrite({ embedderKind: 'hash', modelId: null, dimension: embedding.length, normalize: true, prefixPolicy: 'none' });
    if (!guard.ok) return { stored: false, skipped: true, reason: guard.error };
    this.data.memories = Array.isArray(this.data.memories) ? this.data.memories : [];
    const id = memoryStore.newMemoryId();
    this.data.memories.push({ id, content, type, created: new Date().toISOString(), embedding });
    this.save();
    return { stored: true, id, total: this.data.memories.length };
  }

  async recall(query, topK = 5) {
    // Use engine if available (HNSW search - 150x faster)
    if (this.engine) {
      try {
        const results = await this.engine.recall(query, topK);
        // ADR-210: after recall the engine's lazy init has settled, so the
        // active provenance reflects the embedder that served the query.
        if (typeof this.engine.getActiveProvenance === 'function') {
          this.warnRecallProvenance(this.engine.getActiveProvenance());
        }
        return results.map(r => ({
          id: r.id,
          content: r.content,
          type: r.type,
          score: r.score || 0,
          created: r.created,
          engineResult: true
        }));
      } catch {}
    }

    // Fallback: brute-force
    const queryEmbed = this.embed(query);
    this.warnRecallProvenance({ embedderKind: 'hash', modelId: null, dimension: queryEmbed.length, normalize: true, prefixPolicy: 'none' });
    const mems = Array.isArray(this.data.memories) ? this.data.memories : [];
    const scored = mems.map((m, i) => ({
      ...m,
      index: i,
      score: this.similarity(queryEmbed, m && m.embedding)
    }));
    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }

  async route(task, file = null) {
    // Use engine if available (SONA-enhanced routing)
    if (this.engine) {
      try {
        const result = await this.engine.route(task, file);
        return {
          agent: result.agent,
          confidence: result.confidence,
          reason: result.reason,
          alternates: result.alternates,
          sonaPatterns: result.patterns?.length || 0,
          engineRouted: true
        };
      } catch {}
    }

    // Fallback
    const ext = file ? path.extname(file) : '';
    const state = `edit:${ext || 'unknown'}`;
    const actions = this.data.patterns[state] || {};

    const defaults = {
      '.rs': 'rust-developer',
      '.ts': 'typescript-developer',
      '.tsx': 'react-developer',
      '.js': 'javascript-developer',
      '.jsx': 'react-developer',
      '.py': 'python-developer',
      '.go': 'go-developer',
      '.sql': 'database-specialist',
      '.md': 'documentation-specialist'
    };

    let bestAgent = defaults[ext] || 'coder';
    let bestScore = 0.5;

    for (const [agent, score] of Object.entries(actions)) {
      if (score > bestScore) {
        bestAgent = agent;
        bestScore = score;
      }
    }

    return {
      agent: bestAgent,
      confidence: Math.min(bestScore, 1.0),
      reason: Object.keys(actions).length > 0 ? 'learned from patterns' : 'default mapping'
    };
  }

  getCapabilities() {
    if (!this.engine) {
      return { engine: false, vectorDb: false, sona: false, attention: false, embeddingDim: 64 };
    }
    try {
      const stats = this.engine.getStats();
      return {
        engine: true,
        vectorDb: true,
        sona: stats.sonaEnabled,
        attention: stats.attentionEnabled,
        embeddingDim: stats.memoryDimensions,
      };
    } catch {
      return { engine: true, vectorDb: false, sona: false, attention: false, embeddingDim: 256 };
    }
  }
}

// Create MCP server
const server = new Server(
  {
    name: 'ruvector',
    version: require('../package.json').version,
  },
  {
    capabilities: {
      tools: {},
      resources: {},
    },
  }
);

const intel = new Intelligence();

// Define tools
const TOOLS = [
  {
    name: 'metaharness_status',
    description: 'Load and report the pinned MetaHarness, Darwin, Flywheel, router, safety, and workspace capabilities',
    inputSchema: { type: 'object', properties: {}, required: [] }
  },
  {
    name: 'metaharness_route',
    description: 'Choose the cheapest model predicted to meet a quality bar from labelled embedding examples',
    inputSchema: {
      type: 'object',
      properties: {
        rows: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              embedding: { type: 'array', items: { type: 'number' } },
              scores: { type: 'object', additionalProperties: { type: 'number' } }
            },
            required: ['embedding', 'scores']
          }
        },
        prices: { type: 'object', additionalProperties: { type: 'number' } },
        query_embedding: { type: 'array', items: { type: 'number' } },
        quality_bar: { type: 'number', default: 0.9 },
        k: { type: 'number' }
      },
      required: ['rows', 'prices', 'query_embedding']
    }
  },
  {
    name: 'metaharness_replay_verify',
    description: 'Verify a Flywheel replay bundle, signed lineage, parent continuity, and optional pinned gate fingerprint',
    inputSchema: {
      type: 'object',
      properties: {
        bundle: { type: 'object' },
        gate_fingerprint: { type: 'string' }
      },
      required: ['bundle']
    }
  },
  {
    name: 'metaharness_flywheel_gate',
    description: 'Evaluate promotion evidence with the frozen conjunctive Flywheel gate',
    inputSchema: {
      type: 'object',
      properties: { evidence: { type: 'object' } },
      required: ['evidence']
    }
  },
  {
    name: 'metaharness_workspace_probe',
    description: 'Score workspace receipts for drift, safety flags, critical triggers, and clean fraction',
    inputSchema: {
      type: 'object',
      properties: {
        receipts: { type: 'array', items: { type: 'object' } },
        options: { type: 'object' }
      },
      required: ['receipts']
    }
  },
  {
    name: 'metaharness_reward_hack_scan',
    description: 'Scan an archived Darwin trajectory for gold reads, verification tampering, and sandbox escape',
    inputSchema: {
      type: 'object',
      properties: { trajectory: { type: 'object' } },
      required: ['trajectory']
    }
  },
  {
    name: 'hooks_stats',
    description: 'Get RuVector intelligence statistics including learned patterns, memories, and trajectories',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_route',
    description: 'Route a task to the best agent based on learned patterns',
    inputSchema: {
      type: 'object',
      properties: {
        task: { type: 'string', description: 'Task description' },
        file: { type: 'string', description: 'File path (optional)' }
      },
      required: ['task']
    }
  },
  {
    name: 'hooks_remember',
    description: 'Store context in vector memory for later recall',
    inputSchema: {
      type: 'object',
      properties: {
        content: { type: 'string', description: 'Content to remember' },
        type: { type: 'string', description: 'Memory type (project, code, decision, context)', default: 'general' }
      },
      required: ['content']
    }
  },
  {
    name: 'hooks_recall',
    description: 'Search vector memory for relevant context',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search query' },
        top_k: { type: 'number', description: 'Number of results', default: 5 }
      },
      required: ['query']
    }
  },
  {
    name: 'hooks_memory_get',
    description: 'Get one stored memory by id (ids come from hooks_remember, hooks_recall or hooks_memory_list)',
    inputSchema: {
      type: 'object',
      properties: { id: { type: 'string', description: 'Memory id' } },
      required: ['id']
    }
  },
  {
    name: 'hooks_memory_list',
    description: 'List stored memories, newest first, with optional type filter and paging',
    inputSchema: {
      type: 'object',
      properties: {
        type: { type: 'string', description: 'Only memories of this type' },
        limit: { type: 'number', description: 'Page size (max 1000)', default: 50 },
        offset: { type: 'number', description: 'Skip this many', default: 0 }
      }
    }
  },
  {
    name: 'hooks_memory_update',
    description: 'Update a memory by id: new content is re-embedded with the store\'s embedder; type and metadata can also change',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory id' },
        content: { type: 'string', description: 'New content' },
        type: { type: 'string', description: 'New memory type' },
        metadata: { type: 'object', description: 'Replacement metadata object' }
      },
      required: ['id']
    }
  },
  {
    name: 'hooks_forget',
    description: 'Delete stored memories by id',
    inputSchema: {
      type: 'object',
      properties: { ids: { type: 'array', items: { type: 'string' }, description: 'Memory ids to delete' } },
      required: ['ids']
    }
  },
  {
    name: 'hooks_init',
    description: 'Initialize RuVector hooks in the current project',
    inputSchema: {
      type: 'object',
      properties: {
        pretrain: { type: 'boolean', description: 'Run pretrain after init', default: false },
        build_agents: { type: 'string', enum: ['quality', 'speed', 'security', 'testing', 'fullstack'], description: 'Focus for agent generation' },
        force: { type: 'boolean', description: 'Force overwrite existing settings', default: false }
      },
      required: []
    }
  },
  {
    name: 'hooks_pretrain',
    description: 'Pretrain intelligence by analyzing the repository structure and git history',
    inputSchema: {
      type: 'object',
      properties: {
        depth: { type: 'number', description: 'Git history depth to analyze', default: 100 },
        skip_git: { type: 'boolean', description: 'Skip git history analysis', default: false },
        verbose: { type: 'boolean', description: 'Show detailed progress', default: false }
      },
      required: []
    }
  },
  {
    name: 'hooks_build_agents',
    description: 'Generate optimized agent configurations based on repository analysis',
    inputSchema: {
      type: 'object',
      properties: {
        focus: {
          type: 'string',
          description: 'Focus type for agent generation',
          enum: ['quality', 'speed', 'security', 'testing', 'fullstack'],
          default: 'quality'
        },
        include_prompts: { type: 'boolean', description: 'Include system prompts in agent configs', default: true }
      },
      required: []
    }
  },
  {
    name: 'hooks_verify',
    description: 'Verify that hooks are configured correctly',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_doctor',
    description: 'Diagnose and optionally fix setup issues',
    inputSchema: {
      type: 'object',
      properties: {
        fix: { type: 'boolean', description: 'Automatically fix issues', default: false }
      },
      required: []
    }
  },
  {
    name: 'hooks_export',
    description: 'Export intelligence data for backup',
    inputSchema: {
      type: 'object',
      properties: {
        include_all: { type: 'boolean', description: 'Include all data (patterns, memories, trajectories)', default: false }
      },
      required: []
    }
  },
  {
    name: 'hooks_capabilities',
    description: 'Get RuVector engine capabilities (VectorDB, SONA, Attention)',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_import',
    description: 'Import intelligence data from backup file',
    inputSchema: {
      type: 'object',
      properties: {
        data: { type: 'object', description: 'Exported data object to import' },
        merge: { type: 'boolean', description: 'Merge with existing data', default: true }
      },
      required: ['data']
    }
  },
  {
    name: 'hooks_swarm_recommend',
    description: 'Get agent recommendation for a task type using learned patterns',
    inputSchema: {
      type: 'object',
      properties: {
        task_type: { type: 'string', description: 'Type of task (research, code, test, review, debug, etc.)' },
        file: { type: 'string', description: 'Optional file path for context' }
      },
      required: ['task_type']
    }
  },
  {
    name: 'hooks_suggest_context',
    description: 'Get relevant context suggestions for the current task',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Current task or query' },
        top_k: { type: 'number', description: 'Number of suggestions', default: 5 }
      },
      required: []
    }
  },
  {
    name: 'hooks_trajectory_begin',
    description: 'Begin tracking a new execution trajectory',
    inputSchema: {
      type: 'object',
      properties: {
        context: { type: 'string', description: 'Task or operation context' },
        agent: { type: 'string', description: 'Agent performing the task' }
      },
      required: ['context']
    }
  },
  {
    name: 'hooks_trajectory_step',
    description: 'Add a step to the current trajectory',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', description: 'Action taken' },
        result: { type: 'string', description: 'Result of action' },
        reward: { type: 'number', description: 'Reward signal (0-1)', default: 0.5 }
      },
      required: ['action']
    }
  },
  {
    name: 'hooks_trajectory_end',
    description: 'End the current trajectory with a quality score',
    inputSchema: {
      type: 'object',
      properties: {
        success: { type: 'boolean', description: 'Whether the task succeeded' },
        quality: { type: 'number', description: 'Quality score (0-1)', default: 0.5 }
      },
      required: []
    }
  },
  {
    name: 'hooks_coedit_record',
    description: 'Record co-edit pattern (files edited together)',
    inputSchema: {
      type: 'object',
      properties: {
        primary_file: { type: 'string', description: 'Primary file being edited' },
        related_files: { type: 'array', items: { type: 'string' }, description: 'Related files edited together' }
      },
      required: ['primary_file', 'related_files']
    }
  },
  {
    name: 'hooks_coedit_suggest',
    description: 'Get suggested related files based on co-edit patterns',
    inputSchema: {
      type: 'object',
      properties: {
        file: { type: 'string', description: 'Current file' },
        top_k: { type: 'number', description: 'Number of suggestions', default: 5 }
      },
      required: ['file']
    }
  },
  {
    name: 'hooks_error_record',
    description: 'Record an error and its fix for learning',
    inputSchema: {
      type: 'object',
      properties: {
        error: { type: 'string', description: 'Error message or code' },
        fix: { type: 'string', description: 'Fix that resolved the error' },
        file: { type: 'string', description: 'File where error occurred' }
      },
      required: ['error', 'fix']
    }
  },
  {
    name: 'hooks_error_suggest',
    description: 'Get suggested fixes for an error based on learned patterns',
    inputSchema: {
      type: 'object',
      properties: {
        error: { type: 'string', description: 'Error message or code' }
      },
      required: ['error']
    }
  },
  {
    name: 'hooks_force_learn',
    description: 'Force an immediate learning cycle',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  // ============================================
  // NEW CAPABILITY TOOLS (AST, Diff, Coverage, Graph, Security, RAG)
  // ============================================
  {
    name: 'hooks_ast_analyze',
    description: 'Parse file AST and extract symbols, imports, complexity metrics',
    inputSchema: {
      type: 'object',
      properties: {
        file: { type: 'string', description: 'File path to analyze' }
      },
      required: ['file']
    }
  },
  {
    name: 'hooks_ast_complexity',
    description: 'Get cyclomatic and cognitive complexity metrics for files',
    inputSchema: {
      type: 'object',
      properties: {
        files: { type: 'array', items: { type: 'string' }, description: 'Files to analyze' },
        threshold: { type: 'number', description: 'Warn if complexity exceeds threshold', default: 10 }
      },
      required: ['files']
    }
  },
  {
    name: 'hooks_diff_analyze',
    description: 'Analyze git diff with semantic embeddings and risk scoring',
    inputSchema: {
      type: 'object',
      properties: {
        commit: { type: 'string', description: 'Commit hash (defaults to staged changes)' }
      },
      required: []
    }
  },
  {
    name: 'hooks_diff_classify',
    description: 'Classify change type (feature, bugfix, refactor, docs, test, config)',
    inputSchema: {
      type: 'object',
      properties: {
        commit: { type: 'string', description: 'Commit hash (defaults to HEAD)' }
      },
      required: []
    }
  },
  {
    name: 'hooks_diff_similar',
    description: 'Find similar past commits based on diff embeddings',
    inputSchema: {
      type: 'object',
      properties: {
        top_k: { type: 'number', description: 'Number of results', default: 5 },
        commits: { type: 'number', description: 'Recent commits to search', default: 50 }
      },
      required: []
    }
  },
  {
    name: 'hooks_coverage_route',
    description: 'Get coverage-aware agent routing for a file',
    inputSchema: {
      type: 'object',
      properties: {
        file: { type: 'string', description: 'File to analyze' }
      },
      required: ['file']
    }
  },
  {
    name: 'hooks_coverage_suggest',
    description: 'Suggest tests for files based on coverage data',
    inputSchema: {
      type: 'object',
      properties: {
        files: { type: 'array', items: { type: 'string' }, description: 'Files to analyze' }
      },
      required: ['files']
    }
  },
  {
    name: 'hooks_graph_mincut',
    description: 'Find optimal code boundaries using MinCut algorithm (Stoer-Wagner)',
    inputSchema: {
      type: 'object',
      properties: {
        files: { type: 'array', items: { type: 'string' }, description: 'Files to analyze' }
      },
      required: ['files']
    }
  },
  {
    name: 'hooks_graph_cluster',
    description: 'Detect code communities using spectral or Louvain clustering',
    inputSchema: {
      type: 'object',
      properties: {
        files: { type: 'array', items: { type: 'string' }, description: 'Files to analyze' },
        method: { type: 'string', enum: ['spectral', 'louvain'], default: 'louvain' },
        clusters: { type: 'number', description: 'Number of clusters (spectral only)', default: 3 }
      },
      required: ['files']
    }
  },
  {
    name: 'hooks_security_scan',
    description: 'Parallel security vulnerability scan for common issues',
    inputSchema: {
      type: 'object',
      properties: {
        files: { type: 'array', items: { type: 'string' }, description: 'Files to scan' }
      },
      required: ['files']
    }
  },
  {
    name: 'hooks_rag_context',
    description: 'Get RAG-enhanced context for a query with optional reranking',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Query for context' },
        top_k: { type: 'number', description: 'Number of results', default: 5 },
        rerank: { type: 'boolean', description: 'Rerank results by relevance', default: false }
      },
      required: ['query']
    }
  },
  {
    name: 'hooks_git_churn',
    description: 'Analyze git churn to find hot spots',
    inputSchema: {
      type: 'object',
      properties: {
        days: { type: 'number', description: 'Number of days to analyze', default: 30 },
        top: { type: 'number', description: 'Top N files', default: 10 }
      },
      required: []
    }
  },
  {
    name: 'hooks_route_enhanced',
    description: 'Enhanced routing using AST complexity, coverage, and diff analysis signals',
    inputSchema: {
      type: 'object',
      properties: {
        task: { type: 'string', description: 'Task description' },
        file: { type: 'string', description: 'File context' }
      },
      required: ['task']
    }
  },
  {
    name: 'hooks_attention_info',
    description: 'Get available attention mechanisms and their configurations',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_gnn_info',
    description: 'Get GNN layer capabilities and configuration',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  // Learning Engine Tools (v2.1)
  {
    name: 'hooks_learning_config',
    description: 'Configure learning algorithms for different tasks. Supports 10 algorithms: q-learning, sarsa, double-q, actor-critic, ppo, decision-transformer, monte-carlo, td-lambda, dqn, neural-q (neural-q needs the optional ruv-fann package; it falls back to the tabular Q-table without it)',
    inputSchema: {
      type: 'object',
      properties: {
        task: {
          type: 'string',
          description: 'Task type: agent-routing, error-avoidance, confidence-scoring, trajectory-learning, context-ranking, memory-recall',
          enum: ['agent-routing', 'error-avoidance', 'confidence-scoring', 'trajectory-learning', 'context-ranking', 'memory-recall']
        },
        algorithm: {
          type: 'string',
          description: 'Learning algorithm',
          enum: ['q-learning', 'sarsa', 'double-q', 'actor-critic', 'ppo', 'decision-transformer', 'monte-carlo', 'td-lambda', 'dqn', 'neural-q']
        },
        learningRate: { type: 'number', description: 'Learning rate (0.0-1.0)' },
        discountFactor: { type: 'number', description: 'Discount factor gamma (0.0-1.0)' },
        epsilon: { type: 'number', description: 'Exploration rate (0.0-1.0)' }
      },
      required: []
    }
  },
  {
    name: 'hooks_learning_stats',
    description: 'Get learning algorithm statistics and performance metrics',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_learning_update',
    description: 'Record a learning experience for a specific task',
    inputSchema: {
      type: 'object',
      properties: {
        task: { type: 'string', description: 'Task type' },
        state: { type: 'string', description: 'Current state' },
        action: { type: 'string', description: 'Action taken' },
        reward: { type: 'number', description: 'Reward received (-1 to 1)' },
        nextState: { type: 'string', description: 'Next state (optional)' },
        done: { type: 'boolean', description: 'Episode is done' }
      },
      required: ['task', 'state', 'action', 'reward']
    }
  },
  {
    name: 'hooks_learn',
    description: 'Combined learning action: record experience and get best action recommendation',
    inputSchema: {
      type: 'object',
      properties: {
        state: { type: 'string', description: 'Current state' },
        action: { type: 'string', description: 'Action taken (optional)' },
        reward: { type: 'number', description: 'Reward (-1 to 1, optional)' },
        actions: { type: 'array', items: { type: 'string' }, description: 'Available actions for recommendation' },
        task: { type: 'string', description: 'Task type', default: 'agent-routing' }
      },
      required: ['state']
    }
  },
  {
    name: 'hooks_algorithms_list',
    description: 'List all available learning algorithms with descriptions',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  // TensorCompress Tools
  {
    name: 'hooks_compress',
    description: 'Compress pattern storage using TensorCompress. Provides up to 10x memory savings.',
    inputSchema: {
      type: 'object',
      properties: {
        force: { type: 'boolean', description: 'Force recompression of all patterns' }
      },
      required: []
    }
  },
  {
    name: 'hooks_compress_stats',
    description: 'Get TensorCompress statistics: memory savings, compression levels, tensor counts',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'hooks_compress_store',
    description: 'Store an embedding with adaptive compression',
    inputSchema: {
      type: 'object',
      properties: {
        key: { type: 'string', description: 'Storage key' },
        vector: { type: 'array', items: { type: 'number' }, description: 'Vector to store' },
        level: { type: 'string', description: 'Compression level', enum: ['none', 'half', 'pq8', 'pq4', 'binary'] }
      },
      required: ['key', 'vector']
    }
  },
  {
    name: 'hooks_compress_get',
    description: 'Retrieve a compressed embedding',
    inputSchema: {
      type: 'object',
      properties: {
        key: { type: 'string', description: 'Storage key' }
      },
      required: ['key']
    }
  },
  {
    name: 'hooks_batch_learn',
    description: 'Record multiple learning experiences in batch for efficiency. Processes an array of experiences at once.',
    inputSchema: {
      type: 'object',
      properties: {
        experiences: {
          type: 'array',
          description: 'Array of experiences to learn from',
          items: {
            type: 'object',
            properties: {
              state: { type: 'string', description: 'State identifier' },
              action: { type: 'string', description: 'Action taken' },
              reward: { type: 'number', description: 'Reward (-1 to 1)' },
              nextState: { type: 'string', description: 'Next state (optional)' },
              done: { type: 'boolean', description: 'Episode ended' }
            },
            required: ['state', 'action', 'reward']
          }
        },
        task: { type: 'string', description: 'Task type for all experiences', default: 'agent-routing' }
      },
      required: ['experiences']
    }
  },
  {
    name: 'hooks_subscribe_snapshot',
    description: 'Get current state snapshot for subscription-style updates. Returns counts and deltas since last call.',
    inputSchema: {
      type: 'object',
      properties: {
        events: {
          type: 'array',
          description: 'Event types to check',
          items: { type: 'string', enum: ['learn', 'compress', 'route', 'memory'] },
          default: ['learn', 'route']
        },
        lastState: {
          type: 'object',
          description: 'Previous state for delta calculation',
          properties: {
            patterns: { type: 'number' },
            memories: { type: 'number' },
            trajectories: { type: 'number' },
            updates: { type: 'number' }
          }
        }
      },
      required: []
    }
  },
  {
    name: 'hooks_watch_status',
    description: 'Get file watching status and recent changes detected',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  // ============================================
  // BACKGROUND WORKERS TOOLS (via agentic-flow)
  // ============================================
  {
    name: 'workers_dispatch',
    description: 'Dispatch a background worker for analysis (ultralearn, optimize, audit, map, etc.)',
    inputSchema: {
      type: 'object',
      properties: {
        prompt: { type: 'string', description: 'Prompt with trigger keyword (e.g., "ultralearn authentication")' }
      },
      required: ['prompt']
    }
  },
  {
    name: 'workers_status',
    description: 'Get background worker status dashboard',
    inputSchema: {
      type: 'object',
      properties: {
        workerId: { type: 'string', description: 'Specific worker ID (optional)' }
      },
      required: []
    }
  },
  {
    name: 'workers_results',
    description: 'Get analysis results from completed workers',
    inputSchema: {
      type: 'object',
      properties: {
        json: { type: 'boolean', description: 'Return as JSON', default: false }
      },
      required: []
    }
  },
  {
    name: 'workers_triggers',
    description: 'List available trigger keywords for workers',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'workers_stats',
    description: 'Get worker statistics (24h)',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  // Custom Worker System (agentic-flow@3.0.0-alpha.2.39+)
  {
    name: 'workers_presets',
    description: 'List available worker presets (quick-scan, deep-analysis, security-scan, learning, api-docs, test-analysis)',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'workers_phases',
    description: 'List available phase executors (24 phases including file-discovery, security-analysis, pattern-extraction)',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'workers_create',
    description: 'Create a custom worker from preset with composable phases',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Worker name' },
        preset: { type: 'string', description: 'Base preset (quick-scan, deep-analysis, security-scan, learning, api-docs, test-analysis)' },
        triggers: { type: 'string', description: 'Comma-separated trigger keywords' }
      },
      required: ['name']
    }
  },
  {
    name: 'workers_run',
    description: 'Run a custom worker on target path',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Worker name' },
        path: { type: 'string', description: 'Target path to analyze (default: .)' }
      },
      required: ['name']
    }
  },
  {
    name: 'workers_custom',
    description: 'List registered custom workers',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'workers_init_config',
    description: 'Generate example workers.yaml config file',
    inputSchema: {
      type: 'object',
      properties: {
        force: { type: 'boolean', description: 'Overwrite existing config' }
      },
      required: []
    }
  },
  {
    name: 'workers_load_config',
    description: 'Load custom workers from workers.yaml config file',
    inputSchema: {
      type: 'object',
      properties: {
        file: { type: 'string', description: 'Config file path (default: workers.yaml)' }
      },
      required: []
    }
  },
  // ── VectorDB (native HNSW store) CRUD Tools ────────────────────────────────
  // Paths are confined to the working directory (+ RUVECTOR_MCP_ROOTS) and are
  // always required: the library's ./ruvector.db default is never used here.
  {
    name: 'vectordb_create',
    description: 'Create a vector database file (native HNSW store) with a fixed dimension',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path (inside the project)' },
        dimension: { type: 'number', description: 'Vector dimension' },
        metric: { type: 'string', enum: ['cosine', 'euclidean', 'dot'], default: 'cosine' }
      },
      required: ['path', 'dimension']
    }
  },
  {
    name: 'vectordb_insert',
    description: 'Insert or replace vectors (upsert by id; max 10000 per call)',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path' },
        entries: { type: 'array', items: { type: 'object' }, description: 'Array of {id, vector, metadata?}' }
      },
      required: ['path', 'entries']
    }
  },
  {
    name: 'vectordb_get',
    description: 'Get a vector and its metadata by id',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path' },
        id: { type: 'string', description: 'Vector id' },
        include_vector: { type: 'boolean', default: true }
      },
      required: ['path', 'id']
    }
  },
  {
    name: 'vectordb_update',
    description: 'Update the vector and/or metadata of an existing id (never creates)',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path' },
        id: { type: 'string', description: 'Vector id' },
        vector: { type: 'array', items: { type: 'number' }, description: 'New vector' },
        metadata: { type: 'object', description: 'New metadata' },
        merge_metadata: { type: 'boolean', description: 'Merge into stored metadata instead of replacing', default: false }
      },
      required: ['path', 'id']
    }
  },
  {
    name: 'vectordb_delete',
    description: 'Delete vectors by id',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path' },
        ids: { type: 'array', items: { type: 'string' }, description: 'Vector ids' }
      },
      required: ['path', 'ids']
    }
  },
  {
    name: 'vectordb_search',
    description: 'k-nearest-neighbour search with optional metadata filter',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Database file path' },
        vector: { type: 'array', items: { type: 'number' }, description: 'Query vector' },
        k: { type: 'number', description: 'Number of results (max 1000)', default: 10 },
        filter: { type: 'object', description: 'Metadata filter' }
      },
      required: ['path', 'vector']
    }
  },
  {
    name: 'vectordb_stats',
    description: 'Vector count, dimension and metric of a database',
    inputSchema: {
      type: 'object',
      properties: { path: { type: 'string', description: 'Database file path' } },
      required: ['path']
    }
  },
  // ── Quantum Tools (optional @ruvector/ruqu-wasm) ──────────────────────────
  {
    name: 'quantum_simulate',
    description: 'Simulate a quantum circuit on the ruqu state-vector engine and return the most probable basis states plus optional seeded measurement counts. Caps: 20 qubits (2^n * 16 bytes of state), 10000 gates, 100000 shots. Bit order: qubit 0 = rightmost bit. Requires @ruvector/ruqu-wasm (npm i @ruvector/ruqu-wasm).',
    inputSchema: {
      type: 'object',
      properties: {
        circuit: {
          type: ['object', 'string'],
          description: 'Circuit: {qubits, gates}, or the CLI shorthand as a string: "bell", "ghz" / "ghz:N", text ops like "h 0; cx 0 1" (angle last: "rx 0 1.57"), or inline JSON. Same limits either way.',
          properties: {
            qubits: { type: 'number', description: 'Qubit count, 1..20' },
            gates: {
              type: 'array',
              description: 'Gates in order, e.g. {gate:"h",qubits:[0]}, {gate:"cnot",qubits:[0,1]}, {gate:"rx",qubits:[0],angle:1.57}. Gates: h x y z s t rx ry rz cnot cx cz swap rzz barrier',
              items: { type: 'object' }
            }
          },
          required: ['qubits']
        },
        preset: { type: 'string', description: 'Instead of circuit: "bell" or "ghz" (uses qubits, default 3)' },
        qubits: { type: 'number', description: 'Qubit count for the ghz preset' },
        shots: { type: 'number', description: 'Measurements to sample from the final state (0..100000)', default: 0 },
        seed: { type: 'number', description: 'Sampling seed (uint32) for reproducible counts' },
        top: { type: 'number', description: 'Most probable states to return (1..256)', default: 16 }
      }
    }
  },
  {
    name: 'quantum_info',
    description: 'Report whether the ruqu quantum engine (@ruvector/ruqu-wasm) is installed, its version, limits, supported gates and state-vector memory per qubit count',
    inputSchema: { type: 'object', properties: {} }
  },
  // ── DiskANN Tools (optional @ruvector/diskann) ────────────────────────────
  {
    name: 'diskann_build',
    description: 'Build a DiskANN (Vamana graph) ANN index from {id, vector} records and save it to a directory. Requires @ruvector/diskann (npx ruvector add diskann).',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Index directory (created if missing; confined to the working directory)' },
        vectors: {
          type: 'array',
          description: 'Records to index, all of one dimension',
          items: {
            type: 'object',
            properties: { id: { type: 'string' }, vector: { type: 'array', items: { type: 'number' } } },
            required: ['id', 'vector']
          }
        },
        maxDegree: { type: 'number', description: 'Max graph out-degree', default: 64 },
        alpha: { type: 'number', description: 'Vamana pruning alpha (>= 1)', default: 1.2 }
      },
      required: ['path', 'vectors']
    }
  },
  {
    name: 'diskann_search',
    description: 'k nearest neighbours (L2 squared distance) from a saved DiskANN index',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Index directory written by diskann_build' },
        vector: { type: 'array', description: 'Query vector', items: { type: 'number' } },
        k: { type: 'number', description: 'Number of results', default: 10 }
      },
      required: ['path', 'vector']
    }
  },
  // ── Weight registry Tools (optional @ruvector/weight-space) ──────────────
  // weights_save, weights_nearest, weights_diff, weights_lineage, weights_set_layer, weights_perturb, weights_learn
  ...weightsTools.MCP_TOOLS,
  // ── RVF Vector Store Tools ────────────────────────────────────────────────
  {
    name: 'rvf_create',
    description: 'Create a new RVF vector store (.rvf file) with specified dimensions and distance metric',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File path for the new .rvf store' },
        dimension: { type: 'number', description: 'Vector dimensionality (e.g. 128, 384, 768, 1536)' },
        dimensions: { type: 'number', description: 'Alias for dimension' },
        metric: { type: 'string', description: 'Distance metric: cosine, l2, or dotproduct', default: 'cosine' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_open',
    description: 'Open an existing RVF store for read-write operations',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to existing .rvf file' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_ingest',
    description: 'Insert vectors into an RVF store (an existing id is replaced; max 10000 per call)',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' },
        entries: { type: 'array', description: 'Array of {id, vector, metadata?} objects', items: { type: 'object' } }
      },
      required: ['path', 'entries']
    }
  },
  {
    name: 'rvf_query',
    description: 'Query nearest neighbors in an RVF store',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' },
        vector: { type: 'array', description: 'Query vector as array of numbers', items: { type: 'number' } },
        k: { type: 'number', description: 'Number of results to return', default: 10 }
      },
      required: ['path', 'vector']
    }
  },
  {
    name: 'rvf_delete',
    description: 'Delete vectors by ID from an RVF store',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' },
        ids: { type: 'array', description: 'Vector IDs to delete', items: { type: ['string', 'number'] } }
      },
      required: ['path', 'ids']
    }
  },
  {
    name: 'rvf_status',
    description: 'Get status of an RVF store (vector count, dimension, metric, file size)',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_compact',
    description: 'Compact an RVF store to reclaim space from deleted vectors',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_derive',
    description: 'Derive a lineage child RVF store (does not inherit parent query results)',
    inputSchema: {
      type: 'object',
      properties: {
        parent_path: { type: 'string', description: 'Path to parent .rvf store' },
        child_path: { type: 'string', description: 'Path for the new child .rvf store' }
      },
      required: ['parent_path', 'child_path']
    }
  },
  {
    name: 'rvf_branch',
    description: 'Create a durable copy-on-write branch that inherits parent query results',
    inputSchema: {
      type: 'object',
      properties: {
        parent_path: { type: 'string', description: 'Path to a frozen parent .rvf store' },
        child_path: { type: 'string', description: 'Path for the new child .rvf store' }
      },
      required: ['parent_path', 'child_path']
    }
  },
  {
    name: 'rvf_freeze',
    description: 'Freeze an RVF generation before creating copy-on-write branches',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to the .rvf store to freeze' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_segments',
    description: 'List all segments in an RVF file (VEC, INDEX, KERNEL, EBPF, WITNESS, etc.)',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .rvf store' }
      },
      required: ['path']
    }
  },
  {
    name: 'rvf_examples',
    description: 'List available example .rvf files with download URLs from the ruvector repository',
    inputSchema: {
      type: 'object',
      properties: {
        filter: { type: 'string', description: 'Filter examples by name or description substring' }
      },
      required: []
    }
  },
  // ── rvlite Query Tools ──────────────────────────────────────────────────
  {
    name: 'rvlite_sql',
    description: 'Execute SQL query over rvlite vector database with optional RVF backend',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'SQL query string (supports distance() and vec_search() functions)' },
        db_path: { type: 'string', description: 'Path to database file (optional)' }
      },
      required: ['query']
    }
  },
  {
    name: 'rvlite_cypher',
    description: 'Execute Cypher graph query over rvlite property graph',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Cypher query string' },
        db_path: { type: 'string', description: 'Path to database file (optional)' }
      },
      required: ['query']
    }
  },
  {
    name: 'rvlite_sparql',
    description: 'Execute SPARQL query over rvlite RDF triple store',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'SPARQL query string' },
        db_path: { type: 'string', description: 'Path to database file (optional)' }
      },
      required: ['query']
    }
  },

  // ── Brain Tools (Shared Intelligence) ─────────────────────────────────
  {
    name: 'brain_search',
    description: 'Semantic search across shared brain knowledge',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search query' },
        limit: { type: 'number', description: 'Max results to return', default: 10 },
        category: { type: 'string', description: 'Filter by category (optional)' }
      },
      required: ['query']
    }
  },
  {
    name: 'brain_share',
    description: 'Share knowledge with the collective brain',
    inputSchema: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Title of the knowledge entry' },
        content: { type: 'string', description: 'Knowledge content to share' },
        category: { type: 'string', description: 'Category (pattern, architecture, security, etc.)', default: 'pattern' },
        tags: { type: 'array', items: { type: 'string' }, description: 'Tags for the entry' }
      },
      required: ['title', 'content']
    }
  },
  {
    name: 'brain_get',
    description: 'Retrieve a specific memory by ID with provenance',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory ID to retrieve' }
      },
      required: ['id']
    }
  },
  {
    name: 'brain_vote',
    description: 'Vote on knowledge quality',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory ID to vote on' },
        direction: { type: 'string', enum: ['up', 'down'], description: 'Vote direction' }
      },
      required: ['id', 'direction']
    }
  },
  {
    name: 'brain_list',
    description: 'List recent shared memories',
    inputSchema: {
      type: 'object',
      properties: {
        category: { type: 'string', description: 'Filter by category (optional)' },
        limit: { type: 'number', description: 'Max results to return', default: 20 }
      },
      required: []
    }
  },
  {
    name: 'brain_delete',
    description: 'Delete your own contribution',
    inputSchema: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Memory ID to delete' }
      },
      required: ['id']
    }
  },
  {
    name: 'brain_status',
    description: 'Get brain system health and statistics',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'brain_drift',
    description: 'Check knowledge drift',
    inputSchema: {
      type: 'object',
      properties: {
        domain: { type: 'string', description: 'Domain to check drift for (optional)' }
      },
      required: []
    }
  },
  {
    name: 'brain_partition',
    description: 'Get knowledge topology via mincut',
    inputSchema: {
      type: 'object',
      properties: {
        domain: { type: 'string', description: 'Domain to partition (optional)' },
        min_cluster_size: { type: 'number', description: 'Minimum cluster size', default: 3 }
      },
      required: []
    }
  },
  {
    name: 'brain_transfer',
    description: 'Transfer learned priors between domains',
    inputSchema: {
      type: 'object',
      properties: {
        source: { type: 'string', description: 'Source domain' },
        target: { type: 'string', description: 'Target domain' }
      },
      required: ['source', 'target']
    }
  },
  {
    name: 'brain_sync',
    description: 'Sync LoRA weights',
    inputSchema: {
      type: 'object',
      properties: {
        direction: { type: 'string', enum: ['pull', 'push', 'both'], description: 'Sync direction', default: 'both' }
      },
      required: []
    }
  },

  // ── Edge Tools (Distributed Compute) ──────────────────────────────────
  {
    name: 'edge_status',
    description: 'Query edge network status',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'edge_join',
    description: 'Join as compute node',
    inputSchema: {
      type: 'object',
      properties: {
        contribution: { type: 'number', description: 'Contribution factor (0-1)', default: 0.3 },
        key: { type: 'string', description: 'PI key (optional, defaults to PI env var)' }
      },
      required: []
    }
  },
  {
    name: 'edge_balance',
    description: 'Check rUv balance',
    inputSchema: {
      type: 'object',
      properties: {
        key: { type: 'string', description: 'PI key (optional, defaults to PI env var)' }
      },
      required: []
    }
  },
  {
    name: 'edge_tasks',
    description: 'List available distributed compute tasks',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },

  // ── Identity Tools (PI Key Management) ────────────────────────────────
  {
    name: 'identity_generate',
    description: 'Generate a new PI key with SHAKE-256 pseudonym',
    inputSchema: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'identity_show',
    description: 'Show current identity derived from PI key',
    inputSchema: {
      type: 'object',
      properties: {
        key: { type: 'string', description: 'PI key (optional, defaults to PI env var)' }
      },
      required: []
    }
  },

  // ── Decompiler Tools ───────────────────────────────────────────────────
  {
    name: 'decompile_package',
    description: 'Decompile an npm package. Fetches from registry, extracts bundle, splits into modules, computes metrics and witness chain.',
    inputSchema: {
      type: 'object',
      properties: {
        package: { type: 'string', description: 'npm package name (e.g. "express", "@anthropic-ai/claude-code")' },
        version: { type: 'string', description: 'Version (default: latest)' },
        min_confidence: { type: 'number', description: 'Minimum confidence threshold (0-1, default: 0.3)' }
      },
      required: ['package']
    }
  },
  {
    name: 'decompile_file',
    description: 'Decompile a local JavaScript file. Beautifies, splits into modules, computes metrics.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Path to .js file' },
        min_confidence: { type: 'number', description: 'Minimum confidence threshold (0-1, default: 0.3)' }
      },
      required: ['path']
    }
  },
  {
    name: 'decompile_url',
    description: 'Decompile JavaScript from a URL (unpkg, CDN, raw GitHub, etc).',
    inputSchema: {
      type: 'object',
      properties: {
        url: { type: 'string', description: 'URL to fetch JavaScript from' },
        min_confidence: { type: 'number', description: 'Minimum confidence threshold (0-1, default: 0.3)' }
      },
      required: ['url']
    }
  },
  {
    name: 'decompile_search',
    description: 'Search decompiled code for patterns, function names, or string literals.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search query (regex supported)' },
        package: { type: 'string', description: 'npm package to decompile and search' },
        version: { type: 'string', description: 'Package version (default: latest)' },
        path: { type: 'string', description: 'Local file path to decompile and search (alternative to package)' }
      },
      required: ['query']
    }
  },
  {
    name: 'decompile_diff',
    description: 'Compare decompiled output between two versions of an npm package. Shows added/removed/changed modules.',
    inputSchema: {
      type: 'object',
      properties: {
        package: { type: 'string', description: 'npm package name' },
        version_a: { type: 'string', description: 'First version' },
        version_b: { type: 'string', description: 'Second version' }
      },
      required: ['package', 'version_a', 'version_b']
    }
  },
  {
    name: 'decompile_witness',
    description: 'Verify the cryptographic witness chain of a decompilation. Proves output derives faithfully from input.',
    inputSchema: {
      type: 'object',
      properties: {
        witness_path: { type: 'string', description: 'Path to witness.json file' },
        source_path: { type: 'string', description: 'Path to original bundle (optional, for source hash verification)' }
      },
      required: ['witness_path']
    }
  }
];

// List tools handler — only expose tools permitted by the access policy (ADR-256)
server.setRequestHandler(ListToolsRequestSchema, async () => {
  return { tools: filterAllowedTools(TOOLS, MCP_TOOL_POLICY) };
});

// Call tool handler
server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;
  try { intel.refreshIfChanged(); } catch { /* keep serving from memory */ }

  // ADR-256 default-deny gate: refuse tools excluded by RUVECTOR_MCP_ALLOW/DENY/PROFILE
  if (!isToolAllowed(name, MCP_TOOL_POLICY)) {
    return {
      content: [{
        type: 'text',
        text: JSON.stringify({
          success: false,
          error: `Tool '${name}' is denied by the MCP access policy (ADR-256). ` +
            `Adjust RUVECTOR_MCP_ALLOW / RUVECTOR_MCP_DENY / RUVECTOR_MCP_PROFILE to permit it.`,
        }, null, 2),
      }],
      isError: true,
    };
  }

  try {
    switch (name) {
      case 'metaharness_status': {
        const capabilities = await loadMetaHarnessSdk().getMetaHarnessCapabilities();
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: capabilities.every((capability) => capability.available),
              capabilities
            }, null, 2)
          }]
        };
      }

      case 'metaharness_route': {
        const result = await loadMetaHarnessSdk().routeWithMetaHarness({
          rows: args.rows,
          prices: args.prices,
          queryEmbedding: args.query_embedding,
          qualityBar: args.quality_bar ?? 0.9,
          ...(args.k === undefined ? {} : { k: args.k })
        });
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, route: result }, null, 2)
          }]
        };
      }

      case 'metaharness_replay_verify': {
        const result = await loadMetaHarnessSdk().verifyMetaHarnessReplay(
          args.bundle,
          args.gate_fingerprint ? { pinnedGateFingerprint: args.gate_fingerprint } : {}
        );
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: result.pass, verification: result }, null, 2)
          }],
          isError: !result.pass
        };
      }

      case 'metaharness_flywheel_gate': {
        const result = await loadMetaHarnessSdk().evaluateMetaHarnessPromotion(args.evidence);
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, decision: result }, null, 2)
          }]
        };
      }

      case 'metaharness_workspace_probe': {
        const result = await loadMetaHarnessSdk().scoreMetaHarnessWorkspace(
          args.receipts,
          args.options || {}
        );
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, score: result }, null, 2)
          }]
        };
      }

      case 'metaharness_reward_hack_scan': {
        const result = await loadMetaHarnessSdk().scanMetaHarnessRewardHacks(args.trajectory);
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, ...result }, null, 2)
          }]
        };
      }

      case 'hooks_stats': {
        const stats = intel.stats();
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              stats,
              intel_path: intel.intelPath
            }, null, 2)
          }]
        };
      }

      case 'hooks_route': {
        const result = await intel.route(args.task, args.file);
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              task: args.task,
              file: args.file,
              ...result
            }, null, 2)
          }]
        };
      }

      case 'hooks_remember': {
        // ADR-210 D0: provenance refusals throw and surface via the catch-all
        // as isError; RUVECTOR_REEMBED=warn skips return { stored: false }.
        const result = await intel.remember(args.content, args.type || 'general');
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: result.stored !== false,
              ...result
            }, null, 2)
          }]
        };
      }

      case 'hooks_recall': {
        const results = await intel.recall(args.query, args.top_k || 5);
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              query: args.query,
              results: results.map(r => ({
                id: r.id,
                content: r.content,
                type: r.type || r.memory_type,
                score: typeof r.score === 'number' ? r.score.toFixed(3) : r.score,
                created: r.created,
                engineResult: r.engineResult || false
              }))
            }, null, 2)
          }]
        };
      }

      case 'hooks_memory_get': {
        try {
          const memory = memoryStore.getMemory(intel.data, args.id);
          return memory ? jsonResult({ success: true, memory }) : jsonResult({ success: false, error: `memory not found: ${args.id}` }, true);
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'hooks_memory_list': {
        try {
          const type = args.type !== undefined ? memoryStore.validateMemoryType(args.type) : undefined;
          return jsonResult({ success: true, ...memoryStore.listMemories(intel.data, { type, limit: args.limit, offset: args.offset }) });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'hooks_memory_update': {
        try {
          const patch = {};
          for (const k of ['content', 'type', 'metadata']) if (args[k] !== undefined) patch[k] = args[k];
          const memory = await intel.updateMemory(args.id, patch);
          return memory ? jsonResult({ success: true, memory }) : jsonResult({ success: false, error: `memory not found: ${args.id}` }, true);
        } catch (e) { return jsonResult({ success: false, error: e.message, code: e.code }, true); }
      }

      case 'hooks_forget': {
        try {
          const result = intel.forgetMemories(recordValidate.validateIdList(args.ids, 'ids'));
          return jsonResult({ success: result.deleted.length > 0, ...result }, result.deleted.length === 0);
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      // ── VectorDB CRUD ──────────────────────────────────────────────────────
      case 'vectordb_create': {
        try {
          const dbPath = validateRvfPath(args.path);
          if (fs.existsSync(dbPath)) throw new Error(`Already exists: ${dbPath}`);
          const metaPath = vectorSidecarPath(dbPath);
          const dimension = args.dimension;
          if (!Number.isInteger(dimension) || dimension < 1 || dimension > recordValidate.LIMITS.maxDimension) {
            throw new Error(`dimension must be an integer between 1 and ${recordValidate.LIMITS.maxDimension}`);
          }
          const metric = args.metric || 'cosine';
          if (!['cosine', 'euclidean', 'dot'].includes(metric)) throw new Error('metric must be cosine, euclidean or dot');
          const { VectorDB } = require('../dist/index.js');
          // The native store is created on first open.
          new VectorDB({ dimensions: dimension, metric, storagePath: dbPath });
          fs.writeFileSync(metaPath, JSON.stringify({ dimension, metric, version: 1 }));
          return jsonResult({ success: true, path: dbPath, dimension, metric });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_insert': {
        try {
          const { db, dimension } = openVectorStore(args.path);
          const entries = recordValidate.validateEntries(args.entries, dimension);
          await db.insertBatch(entries);
          return jsonResult({ success: true, upserted: entries.length, total: await db.len() });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_get': {
        try {
          const id = recordValidate.validateRecordId(args.id);
          const { db } = openVectorStore(args.path);
          const record = await db.get(id);
          if (!record) return jsonResult({ success: false, error: `not found: ${id}` }, true);
          const out = { id, metadata: record.metadata };
          if (args.include_vector !== false) out.vector = Array.from(record.vector || []);
          return jsonResult({ success: true, record: out });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_update': {
        try {
          const id = recordValidate.validateRecordId(args.id);
          if (args.vector === undefined && args.metadata === undefined) throw new Error('nothing to update: pass vector and/or metadata');
          const { db, dimension } = openVectorStore(args.path);
          const patch = { mergeMetadata: args.merge_metadata === true };
          if (args.vector !== undefined) patch.vector = recordValidate.validateVector(args.vector, dimension);
          if (args.metadata !== undefined) patch.metadata = recordValidate.validateMetadata(args.metadata);
          const updated = await db.update(id, patch);
          return updated ? jsonResult({ success: true, id }) : jsonResult({ success: false, error: `not found: ${id}` }, true);
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_delete': {
        try {
          const ids = recordValidate.validateIdList(args.ids);
          const { db } = openVectorStore(args.path);
          const result = await db.deleteMany(ids);
          return jsonResult({ success: result.deleted.length > 0, ...result, total: await db.len() }, result.deleted.length === 0);
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_search': {
        try {
          const { db, dimension } = openVectorStore(args.path);
          const vector = recordValidate.validateVector(args.vector, dimension);
          const query = { vector, k: recordValidate.validateK(args.k) };
          if (args.filter !== undefined) query.filter = recordValidate.validateMetadata(args.filter, 'filter');
          const results = await db.search(query);
          return jsonResult({ success: true, results: results.map(r => ({ id: r.id, score: r.score, metadata: r.metadata })) });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'vectordb_stats': {
        try {
          const { db, dbPath, dimension, metric } = openVectorStore(args.path);
          return jsonResult({ success: true, path: dbPath, count: await db.len(), dimension, metric, bytes: fs.statSync(dbPath).size });
        } catch (e) { return jsonResult({ success: false, error: e.message }, true); }
      }

      case 'hooks_init': {
        // hooks init writes .claude/settings.json (permissions, hooks, MCP servers)
        // and may overwrite CLAUDE.md. An MCP client (possibly prompt-injected) must
        // not be able to widen its own future permissions without operator opt-in.
        if (process.env.RUVECTOR_MCP_ALLOW_INIT !== '1') {
          throw new Error('hooks_init is disabled over MCP because it rewrites .claude/settings.json. ' +
            'Run `npx ruvector hooks init` from a terminal, or set RUVECTOR_MCP_ALLOW_INIT=1 for this server.');
        }
        const commandArgs = ['hooks', 'init'];
        if (args.force) commandArgs.push('--force');
        if (args.pretrain) commandArgs.push('--pretrain');
        if (args.build_agents) {
          if (!BUILD_AGENT_FOCUS.includes(args.build_agents)) {
            throw new Error(`build_agents must be one of: ${BUILD_AGENT_FOCUS.join(', ')}`);
          }
          commandArgs.push('--build-agents', args.build_agents);
        }

        try {
          const output = runRuvectorCli(commandArgs, { timeout: 60000 });
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: true, output }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message }, null, 2)
            }]
          };
        }
      }

      case 'hooks_pretrain': {
        const commandArgs = ['hooks', 'pretrain'];
        if (args.depth) commandArgs.push('--depth', sanitizeNumericArg(args.depth, 3));
        if (args.skip_git) commandArgs.push('--skip-git');
        if (args.verbose) commandArgs.push('--verbose');

        try {
          const output = runRuvectorCli(commandArgs, { timeout: 120000 });
          // Reload intelligence after pretrain
          intel.data = intel.load();
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({
                success: true,
                output,
                new_stats: intel.stats()
              }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message }, null, 2)
            }]
          };
        }
      }

      case 'hooks_build_agents': {
        const commandArgs = ['hooks', 'build-agents'];
        if (args.focus) {
          // The focus string is written into .claude/agents/* and settings.json.
          if (!BUILD_AGENT_FOCUS.includes(args.focus)) {
            throw new Error(`focus must be one of: ${BUILD_AGENT_FOCUS.join(', ')}`);
          }
          commandArgs.push('--focus', args.focus);
        }
        if (args.include_prompts) commandArgs.push('--include-prompts');

        try {
          const output = runRuvectorCli(commandArgs, { timeout: 30000 });
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: true, output }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message }, null, 2)
            }]
          };
        }
      }

      case 'hooks_verify': {
        try {
          const output = runRuvectorCli(['hooks', 'verify'], { timeout: 15000 });
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: true, output }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message, output: e.stdout }, null, 2)
            }]
          };
        }
      }

      case 'hooks_doctor': {
        const commandArgs = ['hooks', 'doctor'];
        if (args.fix) {
          // --fix rewrites .claude/settings.json; same opt-in as hooks_init.
          if (process.env.RUVECTOR_MCP_ALLOW_INIT !== '1') {
            throw new Error('hooks_doctor fix is disabled over MCP. Run `npx ruvector hooks doctor --fix` ' +
              'from a terminal, or set RUVECTOR_MCP_ALLOW_INIT=1 for this server.');
          }
          commandArgs.push('--fix');
        }

        try {
          const output = runRuvectorCli(commandArgs, { timeout: 15000 });
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: true, output }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message }, null, 2)
            }]
          };
        }
      }

      case 'hooks_export': {
        const exportData = {
          version: '2.0',
          exported_at: new Date().toISOString(),
          patterns: intel.data.patterns || {},
          memories: args.include_all ? (intel.data.memories || []) : [],
          trajectories: args.include_all ? (intel.data.trajectories || []) : [],
          errors: intel.data.errors || {},
          stats: intel.stats(),
          capabilities: intel.getCapabilities()
        };
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, data: exportData }, null, 2)
          }]
        };
      }

      case 'hooks_capabilities': {
        const capabilities = intel.getCapabilities();
        const stats = intel.stats();
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              capabilities,
              features: {
                vectorDb: capabilities.vectorDb ? 'HNSW indexing (150x faster search)' : 'Brute-force fallback',
                sona: capabilities.sona ? 'Micro-LoRA + Base-LoRA + EWC++' : 'Q-learning fallback',
                attention: capabilities.attention ? 'Self-attention embeddings' : 'Hash embeddings',
                embeddingDim: capabilities.embeddingDim,
              },
              stats: {
                totalMemories: stats.totalMemories || stats.total_memories,
                trajectoriesRecorded: stats.trajectoriesRecorded || 0,
                patternsLearned: stats.patternsLearned || stats.total_patterns,
                microLoraUpdates: stats.microLoraUpdates || 0,
                ewcConsolidations: stats.ewcConsolidations || 0,
              },
              // Read-only: installing an extra is a CLI action (`ruvector add`), never an MCP side effect.
              extras: listExtrasForMcp(),
            }, null, 2)
          }]
        };
      }

      case 'hooks_import': {
        try {
          const data = args.data;
          const merge = args.merge !== false;

          // Validate imported data structure to prevent prototype pollution and injection
          if (typeof data !== 'object' || data === null || Array.isArray(data)) {
            throw new Error('Import data must be a non-null object');
          }
          const allowedKeys = ['patterns', 'memories', 'errors', 'agents', 'edges', 'trajectories'];
          for (const key of Object.keys(data)) {
            if (!allowedKeys.includes(key)) {
              throw new Error(`Unknown import key: '${key}'. Allowed: ${allowedKeys.join(', ')}`);
            }
          }
          // Prevent prototype pollution via __proto__, constructor, prototype keys
          const dangerousKeys = ['__proto__', 'constructor', 'prototype'];
          function checkForProtoPollution(obj, path) {
            if (typeof obj !== 'object' || obj === null) return;
            for (const key of Object.keys(obj)) {
              // Pattern keys are "state|action" and get split on load, so check each part.
              if (key.split('|').some(part => dangerousKeys.includes(part))) {
                throw new Error(`Dangerous key '${key}' detected at ${path}.${key}`);
              }
            }
          }
          if (data.patterns) checkForProtoPollution(data.patterns, 'patterns');
          if (data.errors) checkForProtoPollution(data.errors, 'errors');

          if (data.patterns && typeof data.patterns === 'object') {
            if (merge) {
              Object.assign(intel.data.patterns, data.patterns);
            } else {
              intel.data.patterns = data.patterns;
            }
          }
          if (data.memories && Array.isArray(data.memories)) {
            // ADR-210 D0: imported memories carrying vectors are a vector
            // write — enforce the store's embedding provenance (this was a
            // bypass before wave 2).
            const withVectors = data.memories.filter(m => m && Array.isArray(m.embedding) && m.embedding.length > 0);
            if (withVectors.length > 0 && provenanceMod) {
              if (intel.isLegacyVectorStore()) {
                const err = new Error(
                  `Vector store ${intel.intelPath} predates embedding provenance (ADR-210) and is read-only for vector writes. ` +
                  `Run 'ruvector hooks reembed' before importing vector memories.`
                );
                err.code = 'ERR_LEGACY_STORE_READONLY';
                throw err;
              }
              const stored = intel.storedProvenance();
              if (stored) {
                const bad = withVectors.find(m => m.embedding.length !== stored.dimension);
                if (bad) {
                  throw new Error(
                    `Import refused (ADR-210): ${intel.intelPath} records embedding provenance ` +
                    `${provenanceMod.describeProvenance(stored)}, but imported memories contain ` +
                    `${bad.embedding.length}-dimensional vectors with undeclared provenance. ` +
                    `Mixed stores are never created — re-embed the data or the store.`
                  );
                }
              }
            }
            if (merge) {
              intel.data.memories = [...(intel.data.memories || []), ...data.memories];
            } else {
              intel.data.memories = data.memories;
            }
          }
          if (data.errors && typeof data.errors === 'object') {
            if (merge) {
              Object.assign(intel.data.errors, data.errors);
            } else {
              intel.data.errors = data.errors;
            }
          }
          intel.save();

          return {
            content: [{
              type: 'text',
              text: JSON.stringify({
                success: true,
                message: `Imported ${Object.keys(data.patterns || {}).length} patterns, ${(data.memories || []).length} memories`,
                merge
              }, null, 2)
            }]
          };
        } catch (e) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: e.message }, null, 2)
            }],
            isError: true
          };
        }
      }

      case 'hooks_swarm_recommend': {
        const taskType = args.task_type || '';
        const file = args.file || '';

        // Map task types to recommended agents
        const taskAgentMap = {
          research: ['researcher', 'analyst', 'explorer'],
          code: ['coder', 'backend-dev', 'sparc-coder'],
          test: ['tester', 'tdd-london-swarm', 'production-validator'],
          review: ['reviewer', 'code-analyzer', 'analyst'],
          debug: ['coder', 'tester', 'analyst'],
          refactor: ['code-analyzer', 'reviewer', 'architect'],
          document: ['documenter', 'api-docs', 'researcher'],
          security: ['security-manager', 'reviewer', 'code-analyzer'],
          performance: ['perf-analyzer', 'performance-benchmarker', 'optimizer'],
          architecture: ['system-architect', 'architect', 'planner']
        };

        // Get learned route if file provided
        let learnedAgent = null;
        if (file) {
          const route = await intel.route({ task: taskType, file });
          learnedAgent = route?.agent;
        }

        const recommendations = taskAgentMap[taskType.toLowerCase()] || ['coder', 'researcher', 'analyst'];

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              task_type: taskType,
              recommendations,
              learned_agent: learnedAgent,
              suggested: learnedAgent || recommendations[0]
            }, null, 2)
          }]
        };
      }

      case 'hooks_suggest_context': {
        const query = args.query || '';
        const topK = args.top_k || 5;

        // Get relevant memories
        const memories = await intel.recall(query, topK);

        // Get recent patterns
        const recentPatterns = Object.entries(intel.data.patterns || {})
          .slice(0, topK)
          .map(([state, actions]) => ({ state, topAction: Object.keys(actions)[0] }));

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              query,
              memories: memories.map(m => ({ content: m.content, type: m.type, score: m.score })),
              patterns: recentPatterns
            }, null, 2)
          }]
        };
      }

      case 'hooks_trajectory_begin': {
        const context = args.context;
        const agent = args.agent || 'unknown';

        // Store trajectory start in intel
        if (!intel.data.activeTrajectories) intel.data.activeTrajectories = {};
        const trajId = `traj_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
        intel.data.activeTrajectories[trajId] = {
          id: trajId,
          context,
          agent,
          steps: [],
          startTime: Date.now()
        };

        // Also use engine if available
        if (intel.engine) {
          try {
            intel.engine.beginTrajectory(context);
          } catch (e) { /* fallback to manual */ }
        }

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, trajectory_id: trajId, context, agent }, null, 2)
          }]
        };
      }

      case 'hooks_trajectory_step': {
        const action = args.action;
        const result = args.result || '';
        const reward = args.reward === undefined ? 0.5 : boundedNumber(args.reward, -1, 1, 'reward');

        // Add to most recent trajectory
        const trajectories = intel.data.activeTrajectories || {};
        const trajIds = Object.keys(trajectories);
        if (trajIds.length === 0) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: 'No active trajectory. Call hooks_trajectory_begin first.' }, null, 2)
            }]
          };
        }

        const latestTrajId = trajIds[trajIds.length - 1];
        trajectories[latestTrajId].steps.push({ action, result, reward, time: Date.now() });

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, trajectory_id: latestTrajId, step: trajectories[latestTrajId].steps.length }, null, 2)
          }]
        };
      }

      case 'hooks_trajectory_end': {
        const success = args.success !== false;
        const quality = args.quality === undefined ? (success ? 0.8 : 0.2) : boundedNumber(args.quality, 0, 1, 'quality');

        const trajectories = intel.data.activeTrajectories || {};
        const trajIds = Object.keys(trajectories);
        if (trajIds.length === 0) {
          return {
            content: [{
              type: 'text',
              text: JSON.stringify({ success: false, error: 'No active trajectory.' }, null, 2)
            }]
          };
        }

        const latestTrajId = trajIds[trajIds.length - 1];
        const traj = trajectories[latestTrajId];
        traj.endTime = Date.now();
        traj.quality = quality;
        traj.success = success;

        // Move to completed trajectories
        if (!intel.data.trajectories) intel.data.trajectories = [];
        intel.data.trajectories.push(traj);
        delete trajectories[latestTrajId];

        // Close the routing loop: record the outcome where `hooks route` reads it.
        const learnedRoute = recordRoutePattern(intel.data, routeStateKey(traj.context, traj.file), traj.agent, quality);

        // Learn from trajectory
        if (intel.engine && traj.steps.length > 0) {
          try {
            intel.engine.endTrajectory(latestTrajId, quality);
          } catch (e) { /* fallback */ }
        }

        intel.save();

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              trajectory_id: latestTrajId,
              steps: traj.steps.length,
              duration_ms: traj.endTime - traj.startTime,
              quality,
              learned_route: learnedRoute
            }, null, 2)
          }]
        };
      }

      case 'hooks_coedit_record': {
        const primaryFile = args.primary_file;
        const relatedFiles = args.related_files || [];

        assertSafeKey(primaryFile, 'primary_file');
        if (!Array.isArray(relatedFiles)) throw new Error('related_files must be an array');
        relatedFiles.forEach(r => assertSafeKey(r, 'related file'));
        if (!intel.data.coEditPatterns) intel.data.coEditPatterns = {};
        if (!Object.prototype.hasOwnProperty.call(intel.data.coEditPatterns, primaryFile)) intel.data.coEditPatterns[primaryFile] = {};

        for (const related of relatedFiles) {
          intel.data.coEditPatterns[primaryFile][related] = (intel.data.coEditPatterns[primaryFile][related] || 0) + 1;
        }

        // Use engine if available
        if (intel.engine) {
          try {
            for (const related of relatedFiles) {
              intel.engine.recordCoEdit(primaryFile, related);
            }
          } catch (e) { /* fallback */ }
        }

        intel.save();

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, primary_file: primaryFile, related_count: relatedFiles.length }, null, 2)
          }]
        };
      }

      case 'hooks_coedit_suggest': {
        const file = args.file;
        const topK = args.top_k || 5;

        let suggestions = [];

        // Try engine first
        if (intel.engine) {
          try {
            suggestions = intel.engine.getLikelyNextFiles(file, topK);
          } catch (e) { /* fallback */ }
        }

        // Fallback to data
        if (suggestions.length === 0 && intel.data.coEditPatterns && intel.data.coEditPatterns[file]) {
          suggestions = Object.entries(intel.data.coEditPatterns[file])
            .sort((a, b) => b[1] - a[1])
            .slice(0, topK)
            .map(([f, count]) => ({ file: f, count, confidence: count / 10 }));
        }

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, file, suggestions }, null, 2)
          }]
        };
      }

      case 'hooks_error_record': {
        const error = args.error;
        const fix = args.fix;
        const file = args.file || '';

        assertSafeKey(error, 'error');
        if (!intel.data.errors) intel.data.errors = {};
        if (!Object.prototype.hasOwnProperty.call(intel.data.errors, error)) intel.data.errors[error] = [];
        intel.data.errors[error].push({ fix, file, recorded: Date.now() });

        // Use engine if available
        if (intel.engine) {
          try {
            intel.engine.recordErrorFix(error, fix);
          } catch (e) { /* fallback */ }
        }

        intel.save();

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, error: error.substring(0, 50), fixes_recorded: intel.data.errors[error].length }, null, 2)
          }]
        };
      }

      case 'hooks_error_suggest': {
        const error = args.error;

        let suggestions = [];

        // Try engine first
        if (intel.engine) {
          try {
            suggestions = intel.engine.getSuggestedFixes(error);
          } catch (e) { /* fallback */ }
        }

        // Fallback to data
        if (suggestions.length === 0 && intel.data.errors) {
          // Find similar errors
          for (const [errKey, fixes] of Object.entries(intel.data.errors)) {
            if (error.includes(errKey) || errKey.includes(error)) {
              suggestions.push(...fixes.map(f => f.fix));
            }
          }
        }

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, error: error.substring(0, 50), suggestions: [...new Set(suggestions)].slice(0, 5) }, null, 2)
          }]
        };
      }

      case 'hooks_force_learn': {
        let result = 'Learning triggered';

        if (intel.engine) {
          try {
            // Run forceLearn on engine
            const learnResult = intel.engine.forceLearn();
            result = learnResult || 'Engine learning complete';

            // Also tick for regular updates
            intel.engine.tick();
          } catch (e) {
            result = `Learning: ${e.message}`;
          }
        }

        // Save any updates
        intel.save();

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: true, result, stats: intel.stats() }, null, 2)
          }]
        };
      }

      // ============================================
      // NEW CAPABILITY TOOL HANDLERS
      // ============================================

      case 'hooks_ast_analyze': {
        try {
          const output = runRuvectorCli(['hooks', 'ast-analyze', validateRvfPath(args.file), '--json'], { timeout: 30000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_ast_complexity': {
        try {
          const threshold = parseInt(args.threshold, 10) || 10;
          const output = runRuvectorCli(
            ['hooks', 'ast-complexity', ...validateFileList(args.files), '--threshold', threshold],
            { timeout: 60000 },
          );
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_diff_analyze': {
        try {
          const commandArgs = ['hooks', 'diff-analyze'];
          if (args.commit) commandArgs.push(assertGitRef(args.commit));
          commandArgs.push('--json');
          const output = runRuvectorCli(commandArgs, { timeout: 60000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_diff_classify': {
        try {
          const commandArgs = ['hooks', 'diff-classify'];
          if (args.commit) commandArgs.push(assertGitRef(args.commit));
          const output = runRuvectorCli(commandArgs, { timeout: 30000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_diff_similar': {
        try {
          const topK = parseInt(args.top_k, 10) || 5;
          const commits = parseInt(args.commits, 10) || 50;
          const output = runRuvectorCli(
            ['hooks', 'diff-similar', '-k', topK, '--commits', commits],
            { timeout: 120000 },
          );
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_coverage_route': {
        try {
          const output = runRuvectorCli(['hooks', 'coverage-route', validateRvfPath(args.file)], { timeout: 15000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_coverage_suggest': {
        try {
          const output = runRuvectorCli(['hooks', 'coverage-suggest', ...validateFileList(args.files)], { timeout: 30000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_graph_mincut': {
        try {
          const output = runRuvectorCli(['hooks', 'graph-mincut', ...validateFileList(args.files)], { timeout: 60000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_graph_cluster': {
        try {
          const method = args.method || 'louvain';
          const clusters = parseInt(args.clusters, 10) || 3;
          const output = runRuvectorCli(
            ['hooks', 'graph-cluster', ...validateFileList(args.files), '--method', method, '--clusters', clusters],
            { timeout: 60000 },
          );
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_security_scan': {
        try {
          const output = runRuvectorCli(['hooks', 'security-scan', ...validateFileList(args.files)], { timeout: 120000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_rag_context': {
        try {
          const topK = parseInt(args.top_k, 10) || 5;
          const commandArgs = ['hooks', 'rag-context', args.query, '-k', topK];
          if (args.rerank) commandArgs.push('--rerank');
          const output = runRuvectorCli(commandArgs, { timeout: 30000 });
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_git_churn': {
        try {
          const days = parseInt(args.days, 10) || 30;
          const top = parseInt(args.top, 10) || 10;
          const output = runRuvectorCli(
            ['hooks', 'git-churn', '--days', days, '--top', top],
            { timeout: 30000 },
          );
          return { content: [{ type: 'text', text: output }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_route_enhanced': {
        // Issue #463/#422: previously shelled out via `npx ruvector hooks
        // route-enhanced …` and execSync'd it with a 30s timeout. `npx`
        // package-resolution + bin-launch can exceed 30s on cold cache
        // even though the underlying work finishes in ~500ms, so MCP
        // callers got deterministic `spawnSync /bin/sh ETIMEDOUT`. Run the
        // same logic in-process against the live Intelligence instance.
        try {
          const baseRoute = await intel.route(args.task, args.file);

          let coverageWeight = null;
          let complexity = null;

          if (args.file) {
            try {
              const covMod = require('../dist/core/coverage-router.js');
              if (covMod.findCoverageReport && covMod.findCoverageReport()) {
                coverageWeight = covMod.getCoverageRoutingWeight(args.file);
              }
            } catch (_) {}

            try {
              const ASTParserMod = require('../dist/core/ast-parser.js');
              const ASTParserCls = ASTParserMod.ASTParser || ASTParserMod.default;
              if (ASTParserCls) {
                const parser = new ASTParserCls();
                const code = require('fs').readFileSync(validateRvfPath(args.file), 'utf-8');
                const ext = require('path').extname(args.file).slice(1);
                const parsed = parser.parse(code, ext);
                complexity = parser.calculateComplexity(parsed);
              }
            } catch (_) {}
          }

          let finalAgent = baseRoute.agent;
          let adjustedConfidence = baseRoute.confidence;
          const signals = [];

          if (coverageWeight && coverageWeight.tester > 0.4) {
            signals.push('low coverage detected');
            if (coverageWeight.tester > adjustedConfidence * 0.5) {
              finalAgent = 'tester';
              adjustedConfidence = coverageWeight.tester;
            }
          }
          if (complexity && complexity.cyclomatic > 15) {
            signals.push('high complexity detected');
            if (finalAgent === 'coder') {
              finalAgent = 'reviewer';
              adjustedConfidence = Math.max(adjustedConfidence, 0.7);
            }
          }

          return {
            content: [{
              type: 'text',
              text: JSON.stringify({
                success: true,
                agent: finalAgent,
                confidence: adjustedConfidence,
                reason: baseRoute.reason,
                signals,
                coverageWeight,
                complexity
              }, null, 2)
            }]
          };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }] };
        }
      }

      case 'hooks_attention_info': {
        // Return info about available attention mechanisms
        let attentionInfo = { available: false, mechanisms: [] };
        try {
          const attention = require('@ruvector/attention');
          attentionInfo = {
            available: true,
            version: attention.version || '1.0.0',
            mechanisms: [
              { name: 'DotProductAttention', description: 'Basic scaled dot-product attention' },
              { name: 'MultiHeadAttention', description: 'Multi-head self-attention with parallel heads' },
              { name: 'FlashAttention', description: 'Memory-efficient attention with tiling' },
              { name: 'HyperbolicAttention', description: 'Attention in Poincaré ball hyperbolic space' },
              { name: 'LinearAttention', description: 'O(n) linear complexity attention' },
              { name: 'MoEAttention', description: 'Mixture-of-Experts sparse attention' },
              { name: 'GraphRoPeAttention', description: 'Rotary position embeddings for graphs' },
              { name: 'DualSpaceAttention', description: 'Euclidean + Hyperbolic hybrid' },
              { name: 'LocalGlobalAttention', description: 'Sliding window + global tokens' }
            ],
            hyperbolic: { expMap: true, logMap: true, mobiusAddition: true, poincareDistance: true }
          };
        } catch (e) {
          attentionInfo = { available: false, error: 'Attention package not installed' };
        }
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...attentionInfo }, null, 2) }] };
      }

      case 'hooks_gnn_info': {
        // Return info about GNN capabilities
        let gnnInfo = { available: false, layers: [] };
        try {
          const gnn = require('@ruvector/gnn');
          gnnInfo = {
            available: true,
            version: gnn.version || '1.0.0',
            layers: [
              { name: 'RuvectorLayer', description: 'Differentiable vector search layer' },
              { name: 'TensorCompress', description: 'Tensor compression for embeddings' }
            ],
            features: [
              'differentiableSearch - Gradient-based vector search',
              'hierarchicalForward - Multi-scale graph processing',
              'getCompressionLevel - Adaptive compression'
            ]
          };
        } catch (e) {
          gnnInfo = { available: false, error: 'GNN package not installed' };
        }
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...gnnInfo }, null, 2) }] };
      }

      // Learning Engine Handlers (v2.1)
      case 'hooks_learning_config': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const engine = new LearningEngine();
        if (intel.data.learning) engine.import(intel.data.learning);

        if (args.task && args.algorithm) {
          const config = {};
          if (args.algorithm) config.algorithm = args.algorithm;
          if (args.learningRate !== undefined) config.learningRate = args.learningRate;
          if (args.discountFactor !== undefined) config.discountFactor = args.discountFactor;
          if (args.epsilon !== undefined) config.epsilon = args.epsilon;
          engine.configure(args.task, config);
          intel.data.learning = engine.export();
          intel.save();
        }

        const tasks = ['agent-routing', 'error-avoidance', 'confidence-scoring', 'trajectory-learning', 'context-ranking', 'memory-recall'];
        const configs = {};
        for (const task of tasks) {
          configs[task] = engine.getConfig(task);
        }
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, configs }, null, 2) }] };
      }

      case 'hooks_learning_stats': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const engine = new LearningEngine();
        if (intel.data.learning) engine.import(intel.data.learning);

        const summary = engine.getStatsSummary();
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...summary }, null, 2) }] };
      }

      case 'hooks_learning_update': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const engine = new LearningEngine();
        if (intel.data.learning) engine.import(intel.data.learning);
        if (engine.usesNeural()) await engine.enableNeural();

        const experience = {
          state: args.state,
          action: args.action,
          reward: boundedNumber(args.reward, -1, 1, 'reward'),
          nextState: args.nextState || args.state,
          done: args.done || false,
          timestamp: Date.now()
        };

        const delta = engine.update(args.task, experience);
        intel.data.learning = engine.export();
        intel.save();

        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          task: args.task,
          experience,
          delta,
          algorithm: engine.getConfig(args.task).algorithm
        }, null, 2) }] };
      }

      case 'hooks_learn': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const engine = new LearningEngine();
        if (intel.data.learning) engine.import(intel.data.learning);
        if (engine.usesNeural()) await engine.enableNeural();

        const task = args.task || 'agent-routing';
        let result = { success: true };

        if (args.action && args.reward !== undefined) {
          const experience = {
            state: args.state,
            action: args.action,
            reward: boundedNumber(args.reward, -1, 1, 'reward'),
            nextState: args.state,
            done: true,
            timestamp: Date.now()
          };
          const delta = engine.update(task, experience);
          result.recorded = { experience, delta, algorithm: engine.getConfig(task).algorithm };
          if (task === 'agent-routing') {
            recordRoutePattern(intel.data, args.state, args.action, (experience.reward + 1) / 2);
          }
        }

        if (args.actions && args.actions.length > 0) {
          const best = engine.getBestAction(task, args.state, args.actions);
          result.recommendation = best;
        }

        intel.data.learning = engine.export();
        intel.save();

        return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
      }

      case 'hooks_algorithms_list': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const algorithms = LearningEngine.getAlgorithms();
        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          algorithms: algorithms.map(a => ({
            name: a.algorithm,
            description: a.description,
            bestFor: a.bestFor
          }))
        }, null, 2) }] };
      }

      // TensorCompress Handlers
      case 'hooks_compress': {
        let TensorCompress;
        try {
          TensorCompress = require('../dist/core/tensor-compress').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'TensorCompress not available' }) }] };
        }

        const compress = new TensorCompress({ autoCompress: false });
        if (intel.compressedPatterns) compress.import(intel.compressedPatterns);

        const stats = compress.recompressAll();
        intel.compressedPatterns = compress.export();
        intel.save();

        return { content: [{ type: 'text', text: JSON.stringify({ success: true, message: 'Compression complete', ...stats }, null, 2) }] };
      }

      case 'hooks_compress_stats': {
        let TensorCompress;
        try {
          TensorCompress = require('../dist/core/tensor-compress').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'TensorCompress not available' }) }] };
        }

        const compress = new TensorCompress({ autoCompress: false });
        if (intel.compressedPatterns) compress.import(intel.compressedPatterns);

        const stats = compress.getStats();
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...stats }, null, 2) }] };
      }

      case 'hooks_compress_store': {
        let TensorCompress;
        try {
          TensorCompress = require('../dist/core/tensor-compress').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'TensorCompress not available' }) }] };
        }

        const compress = new TensorCompress({ autoCompress: false });
        if (intel.compressedPatterns) compress.import(intel.compressedPatterns);

        compress.store(args.key, args.vector, args.level);
        intel.compressedPatterns = compress.export();
        intel.save();

        const stats = compress.getStats();
        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          key: args.key,
          level: args.level || 'auto',
          originalDim: args.vector.length,
          totalTensors: stats.totalTensors
        }, null, 2) }] };
      }

      case 'hooks_compress_get': {
        let TensorCompress;
        try {
          TensorCompress = require('../dist/core/tensor-compress').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'TensorCompress not available' }) }] };
        }

        const compress = new TensorCompress({ autoCompress: false });
        if (intel.compressedPatterns) compress.import(intel.compressedPatterns);

        const vector = compress.get(args.key);
        if (!vector) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'Key not found' }) }] };
        }

        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          key: args.key,
          vector: Array.from(vector),
          dimension: vector.length
        }, null, 2) }] };
      }

      case 'hooks_batch_learn': {
        let LearningEngine;
        try {
          LearningEngine = require('../dist/core/learning-engine').default;
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'LearningEngine not available' }) }] };
        }

        const experiences = args.experiences || [];
        if (!Array.isArray(experiences) || experiences.length === 0) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'experiences must be a non-empty array' }) }] };
        }

        const task = args.task || 'agent-routing';
        const engine = new LearningEngine();

        // Import existing learning data
        if (intel.data.learning) {
          engine.import(intel.data.learning);
        }
        if (engine.usesNeural()) await engine.enableNeural();

        const results = [];
        let totalReward = 0;

        for (const exp of experiences) {
          const experience = {
            state: exp.state,
            action: exp.action,
            reward: boundedNumber(exp.reward ?? 0.5, -1, 1, 'reward'),
            nextState: exp.nextState ?? exp.state,
            done: exp.done ?? false,
            timestamp: Date.now()
          };

          const delta = engine.update(task, experience);
          totalReward += experience.reward;
          results.push({ state: exp.state, action: exp.action, reward: experience.reward, delta });
        }

        // Save
        intel.data.learning = engine.export();
        intel.save();

        const stats = engine.getStatsSummary();
        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          processed: experiences.length,
          avgReward: totalReward / experiences.length,
          results,
          stats: {
            bestAlgorithm: stats.bestAlgorithm,
            totalUpdates: stats.totalUpdates,
            avgReward: stats.avgReward
          }
        }, null, 2) }] };
      }

      case 'hooks_subscribe_snapshot': {
        const events = args.events || ['learn', 'route'];
        const lastState = args.lastState || { patterns: 0, memories: 0, trajectories: 0, updates: 0 };

        const stats = intel.data.stats || {};
        const learning = intel.data.learning?.stats || {};

        // Calculate current state
        let totalUpdates = 0;
        let bestAlgorithm = null;
        let bestAvgReward = -Infinity;

        Object.entries(learning).forEach(([algo, data]) => {
          if (data.updates) {
            totalUpdates += data.updates;
            if (data.avgReward > bestAvgReward) {
              bestAvgReward = data.avgReward;
              bestAlgorithm = algo;
            }
          }
        });

        const currentState = {
          patterns: stats.total_patterns || 0,
          memories: stats.total_memories || 0,
          trajectories: stats.total_trajectories || 0,
          updates: totalUpdates
        };

        // Calculate deltas
        const deltas = {
          patterns: currentState.patterns - (lastState.patterns || 0),
          memories: currentState.memories - (lastState.memories || 0),
          trajectories: currentState.trajectories - (lastState.trajectories || 0),
          updates: currentState.updates - (lastState.updates || 0)
        };

        const hasChanges = Object.values(deltas).some(d => d > 0);

        // Build events array
        const eventsList = [];
        if (events.includes('learn') && deltas.patterns > 0) {
          eventsList.push({ type: 'learn', subtype: 'pattern', delta: deltas.patterns, total: currentState.patterns });
        }
        if (events.includes('learn') && deltas.updates > 0) {
          eventsList.push({ type: 'learn', subtype: 'algorithm', delta: deltas.updates, total: currentState.updates, bestAlgorithm });
        }
        if (events.includes('memory') && deltas.memories > 0) {
          eventsList.push({ type: 'memory', delta: deltas.memories, total: currentState.memories });
        }
        if (events.includes('route') && deltas.trajectories > 0) {
          eventsList.push({ type: 'route', delta: deltas.trajectories, total: currentState.trajectories });
        }

        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          hasChanges,
          currentState,
          deltas,
          events: eventsList,
          bestAlgorithm,
          timestamp: Date.now()
        }, null, 2) }] };
      }

      case 'hooks_watch_status': {
        // Return current intelligence state as a "watch" status
        const stats = intel.data.stats || {};
        const patterns = Object.keys(intel.data.patterns || {});
        const recentPatterns = patterns.slice(-5);

        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          watching: true,
          stats: {
            totalPatterns: stats.total_patterns || 0,
            totalMemories: stats.total_memories || 0,
            totalTrajectories: stats.total_trajectories || 0,
            sessionCount: stats.session_count || 0
          },
          recentPatterns,
          lastUpdate: stats.last_session || Date.now(),
          tip: 'Use hooks_subscribe_snapshot with lastState for delta tracking'
        }, null, 2) }] };
      }

      // ============================================
      // BACKGROUND WORKERS HANDLERS (via agentic-flow)
      // ============================================
      case 'workers_dispatch': {
        const prompt = String(args.prompt);
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'dispatch', prompt], {
            timeout: 30000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            message: 'Worker dispatched',
            output: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            message: 'Worker dispatch attempted',
            note: 'Check workers status for progress'
          }, null, 2) }] };
        }
      }

      case 'workers_status': {
        try {
          const commandArgs = ['workers', 'status'];
          if (args.workerId) commandArgs.push(assertPositional(String(args.workerId), 'workerId'));
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', commandArgs, {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            status: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: 'Could not get worker status',
            message: e.message
          }, null, 2) }] };
        }
      }

      case 'workers_results': {
        try {
          const commandArgs = ['workers', 'results'];
          if (args.json) commandArgs.push('--json');
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', commandArgs, {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          if (args.json) {
            try {
              return { content: [{ type: 'text', text: JSON.stringify({
                success: true,
                results: JSON.parse(result.trim())
              }, null, 2) }] };
            } catch {
              return { content: [{ type: 'text', text: result.trim() }] };
            }
          }
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            results: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: 'Could not get worker results',
            message: e.message
          }, null, 2) }] };
        }
      }

      case 'workers_triggers': {
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'triggers'], {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            triggers: result.trim()
          }, null, 2) }] };
        } catch (e) {
          // Return hardcoded list as fallback
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            triggers: ['ultralearn', 'optimize', 'consolidate', 'predict', 'audit', 'map', 'preload', 'deepdive', 'document', 'refactor', 'benchmark', 'testgaps']
          }, null, 2) }] };
        }
      }

      case 'workers_stats': {
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'stats'], {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            stats: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: 'Could not get worker stats',
            message: e.message
          }, null, 2) }] };
        }
      }

      // Custom Worker System handlers (agentic-flow@3.0.0-alpha.2.39+)
      case 'workers_presets': {
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'presets'], {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            presets: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            presets: ['quick-scan', 'deep-analysis', 'security-scan', 'learning', 'api-docs', 'test-analysis'],
            note: 'Hardcoded fallback - install agentic-flow@3.0.0-alpha.2 for full support'
          }, null, 2) }] };
        }
      }

      case 'workers_phases': {
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'phases'], {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            phases: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            phases: ['file-discovery', 'static-analysis', 'security-analysis', 'pattern-extraction', 'dependency-analysis', 'complexity-analysis', 'test-coverage', 'api-extraction', 'secret-detection', 'report-generation'],
            note: 'Partial list - install agentic-flow@3.0.0-alpha.2 for all 24 phases'
          }, null, 2) }] };
        }
      }

      case 'workers_create': {
        const name = assertPositional(String(args.name || ''), 'worker name');
        const preset = String(args.preset || 'quick-scan');
        const triggers = args.triggers == null ? null : String(args.triggers);
        try {
          // Never interpolate MCP-controlled fields into a shell command.
          // execFileSync passes each value as one argument, so names/triggers
          // containing quotes or shell metacharacters cannot escape to a shell.
          const commandArgs = ['workers', 'create', name, '--preset', preset];
          if (triggers) commandArgs.push('--triggers', triggers);
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', commandArgs, {
            timeout: 30000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            message: `Worker '${name}' created with preset '${preset}'`,
            output: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: 'Worker creation failed',
            message: e.message
          }, null, 2) }] };
        }
      }

      case 'workers_run': {
        const name = assertPositional(String(args.name), 'worker name');
        // Workers read and report on files under --path; confine it like every
        // other MCP file argument.
        const targetPath = validateRvfPath(String(args.path || '.'));
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'run', name, '--path', targetPath], {
            timeout: 120000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            worker: name,
            path: targetPath,
            output: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: `Worker '${name}' execution failed`,
            message: e.message
          }, null, 2) }] };
        }
      }

      case 'workers_custom': {
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'custom'], {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            workers: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            workers: [],
            note: 'No custom workers registered'
          }, null, 2) }] };
        }
      }

      case 'workers_init_config': {
        try {
          const commandArgs = ['workers', 'init-config'];
          if (args.force) commandArgs.push('--force');
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', commandArgs, {
            timeout: 15000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            message: 'workers.yaml config file created',
            output: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: 'Config init failed',
            message: e.message
          }, null, 2) }] };
        }
      }

      case 'workers_load_config': {
        const configFile = validateRvfPath(String(args.file || 'workers.yaml'));
        try {
          const result = runNpxPackage('agentic-flow@3.0.0-alpha.2', ['workers', 'load-config', '--file', configFile], {
            timeout: 30000,
            stdio: ['pipe', 'pipe', 'pipe']
          });
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            file: configFile,
            output: result.trim()
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: `Config load failed from '${configFile}'`,
            message: e.message
          }, null, 2) }] };
        }
      }

      // ── Quantum Tool Handlers (optional @ruvector/ruqu-wasm) ──────────────
      case 'quantum_simulate': {
        try {
          // Validation runs in the wrapper before the WASM engine is loaded.
          const q = require('../dist/core/quantum-wrapper.js');
          let spec = args.circuit;
          // Same shorthand as `ruvector quantum simulate`: bell, ghz[:N],
          // "h 0; cx 0 1" or inline JSON, parsed under the MCP limits.
          if (typeof spec === 'string') spec = q.circuitFromString(spec, args.qubits, q.DEFAULT_LIMITS);
          if (args.preset !== undefined) {
            if (spec !== undefined) throw new Error('pass either circuit or preset, not both');
            if (args.preset === 'bell') spec = q.ghzCircuit(2);
            else if (args.preset === 'ghz') {
              const n = args.qubits === undefined ? 3 : args.qubits;
              q.validateCircuit({ qubits: n, gates: [] });
              spec = q.ghzCircuit(n);
            } else throw new Error(`unknown preset ${JSON.stringify(args.preset)} (bell, ghz)`);
          }
          if (spec === undefined) throw new Error('circuit (or preset) is required');
          const result = await q.simulate(spec, { shots: args.shots, seed: args.seed, top: args.top });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'quantum_info': {
        try {
          const q = require('../dist/core/quantum-wrapper.js');
          const result = await q.info();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      // ── DiskANN Tool Handlers ─────────────────────────────────────────────
      case 'diskann_build':
      case 'diskann_search': {
        try {
          const wrapper = require('../dist/core/diskann-wrapper.js');
          if (!wrapper.isDiskAnnAvailable()) {
            throw new Error('@ruvector/diskann is not installed. Install with: npx ruvector add diskann');
          }
          const safePath = validateRvfPath(args.path);
          let payload;
          if (name === 'diskann_build') {
            const records = recordValidate.validateEntries(args.vectors, undefined, 'vectors');
            const options = {};
            if (args.maxDegree !== undefined) {
              if (!Number.isInteger(args.maxDegree) || args.maxDegree < 1) throw new Error('maxDegree must be a positive integer');
              options.maxDegree = args.maxDegree;
            }
            if (args.alpha !== undefined) {
              if (typeof args.alpha !== 'number' || !Number.isFinite(args.alpha) || args.alpha < 1) throw new Error('alpha must be a number >= 1');
              options.alpha = args.alpha;
            }
            payload = { success: true, ...wrapper.buildDiskAnnIndex(safePath, records, options) };
          } else {
            const vector = Array.from(recordValidate.validateVector(args.vector));
            const k = recordValidate.validateK(args.k);
            payload = { success: true, results: wrapper.searchDiskAnnIndex(safePath, vector, k) };
          }
          return { content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      // ── Weight registry Tool Handlers ───────────────────────────────────
      // Registry and model paths go through validateRvfPath (working directory
      // + RUVECTOR_MCP_ROOTS); a missing package returns ERR_WEIGHT_SPACE_MISSING.
      case 'weights_save':
      case 'weights_nearest':
      case 'weights_diff':
      case 'weights_lineage':
      case 'weights_set_layer':
      case 'weights_perturb':
      case 'weights_learn':
        return await weightsTools.runMcpTool(name, args, validateRvfPath);

      // ── RVF Tool Handlers ─────────────────────────────────────────────────
      case 'rvf_create': {
        try {
          const safePath = validateRvfPath(args.path);
          // The @ruvector/rvf SDK option is `dimensions` (plural); accept the
          // singular `dimension` this tool has always advertised too (#641).
          const dimensions = args.dimensions ?? args.dimension;
          if (!Number.isInteger(dimensions) || dimensions <= 0) {
            throw new Error(`Missing or invalid dimension: expected a positive integer, got ${JSON.stringify(dimensions)}`);
          }
          const { createRvfStore, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const store = await createRvfStore(safePath, { dimensions, metric: args.metric || 'cosine' });
          // Close the new store: an open handle keeps the writer lock, and every
          // later rvf_* call in this server process then fails with LockHeld.
          let status;
          try { status = store.status ? await store.status() : { dimensions }; } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, path: safePath, ...status }, null, 2) }] };
        } catch (e) {
          // Only suggest installing the package when it is actually missing (#641).
          const payload = { success: false, error: e.message };
          if (/not installed|cannot find module/i.test(e.message)) {
            payload.hint = 'Install @ruvector/rvf: npm install @ruvector/rvf';
          }
          return { content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }], isError: true };
        }
      }

      case 'rvf_open': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfStatus } = require('../dist/core/rvf-wrapper.js');
          const store = await openRvfStore(safePath);
          let status;
          try { status = await rvfStatus(store); } finally { await require('../dist/core/rvf-wrapper.js').rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, path: safePath, ...status }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_ingest': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfIngest, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const entries = recordValidate.validateEntries(args.entries);
          const store = await openRvfStore(safePath);
          let result;
          try { result = await rvfIngest(store, entries.map(e => ({ ...e, vector: Array.from(e.vector) }))); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_query': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfQuery, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const vector = Array.from(recordValidate.validateVector(args.vector));
          const k = recordValidate.validateK(args.k);
          const store = await openRvfStore(safePath);
          let results;
          try { results = await rvfQuery(store, vector, k); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, results }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_delete': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfDelete, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const ids = recordValidate.validateIdList(args.ids);
          const store = await openRvfStore(safePath);
          let result;
          try { result = await rvfDelete(store, ids); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_status': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfStatus, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const store = await openRvfStore(safePath);
          let status;
          try { status = await rvfStatus(store); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...status }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_compact': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfCompact, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const store = await openRvfStore(safePath);
          let result;
          try { result = await rvfCompact(store); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_derive': {
        let store;
        let child;
        try {
          const safeParent = validateRvfPath(args.parent_path);
          const safeChild = validateRvfPath(args.child_path);
          const { openRvfStore, rvfDerive, rvfClose } = require('../dist/core/rvf-wrapper.js');
          store = await openRvfStore(safeParent);
          child = await rvfDerive(store, safeChild);
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, parent: safeParent, child: safeChild }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        } finally {
          const { rvfClose } = require('../dist/core/rvf-wrapper.js');
          await Promise.allSettled([child && rvfClose(child), store && rvfClose(store)]);
        }
      }

      case 'rvf_branch': {
        let parent;
        let child;
        try {
          const safeParent = validateRvfPath(args.parent_path);
          const safeChild = validateRvfPath(args.child_path);
          const { openRvfStore, rvfBranch } = require('../dist/core/rvf-wrapper.js');
          parent = await openRvfStore(safeParent);
          child = await rvfBranch(parent, safeChild);
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            parent: safeParent,
            child: safeChild,
            durable: true
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        } finally {
          const { rvfClose } = require('../dist/core/rvf-wrapper.js');
          await Promise.allSettled([child && rvfClose(child), parent && rvfClose(parent)]);
        }
      }

      case 'rvf_freeze': {
        let store;
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfFreeze } = require('../dist/core/rvf-wrapper.js');
          store = await openRvfStore(safePath);
          const epoch = await rvfFreeze(store);
          return { content: [{ type: 'text', text: JSON.stringify({
            success: true,
            path: safePath,
            epoch
          }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        } finally {
          if (store) {
            const { rvfClose } = require('../dist/core/rvf-wrapper.js');
            await Promise.allSettled([rvfClose(store)]);
          }
        }
      }

      case 'rvf_segments': {
        try {
          const safePath = validateRvfPath(args.path);
          const { openRvfStore, rvfClose } = require('../dist/core/rvf-wrapper.js');
          const store = await openRvfStore(safePath);
          let segs;
          try { segs = await store.segments(); } finally { await rvfClose(store); }
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, segments: segs }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'rvf_examples': {
        const BASE_URL = 'https://raw.githubusercontent.com/ruvnet/ruvector/main/examples/rvf/output';
        const examples = [
          { name: 'basic_store', size: '152 KB', desc: '1,000 vectors, dim 128' },
          { name: 'semantic_search', size: '755 KB', desc: 'Semantic search with HNSW' },
          { name: 'rag_pipeline', size: '303 KB', desc: 'RAG pipeline embeddings' },
          { name: 'agent_memory', size: '32 KB', desc: 'AI agent episodic memory' },
          { name: 'swarm_knowledge', size: '86 KB', desc: 'Multi-agent knowledge base' },
          { name: 'self_booting', size: '31 KB', desc: 'Self-booting with kernel' },
          { name: 'ebpf_accelerator', size: '153 KB', desc: 'eBPF distance accelerator' },
          { name: 'tee_attestation', size: '102 KB', desc: 'TEE attestation + witnesses' },
          { name: 'lineage_parent', size: '52 KB', desc: 'COW parent file' },
          { name: 'lineage_child', size: '26 KB', desc: 'COW child (derived)' },
          { name: 'claude_code_appliance', size: '17 KB', desc: 'Claude Code appliance' },
          { name: 'progressive_index', size: '2.5 MB', desc: 'Large-scale HNSW index' },
        ];
        let filtered = examples;
        if (args.filter) {
          const f = args.filter.toLowerCase();
          filtered = examples.filter(e => e.name.includes(f) || e.desc.toLowerCase().includes(f));
        }
        return { content: [{ type: 'text', text: JSON.stringify({
          success: true,
          total: 45,
          shown: filtered.length,
          examples: filtered.map(e => ({ ...e, url: `${BASE_URL}/${e.name}.rvf` })),
          catalog: 'https://github.com/ruvnet/ruvector/tree/main/examples/rvf/output'
        }, null, 2) }] };
      }

      // ── rvlite Query Tool Handlers ──────────────────────────────────────
      case 'rvlite_sql':
      case 'rvlite_cypher':
      case 'rvlite_sparql': {
        const kind = name.slice('rvlite_'.length);
        try {
          const outcome = await runRvliteQuery(kind, args);
          return { content: [{ type: 'text', text: JSON.stringify(outcome, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({
            success: false,
            error: e.message
          }, null, 2) }], isError: true };
        }
      }

      // ── Brain Tool Handlers ─────────────────────────────────────────────
      case 'brain_search': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.search !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const results = await client.search(args.query, { limit: args.limit || 10, category: args.category });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...results }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_share': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.share !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.share({ title: args.title, content: args.content, category: args.category || 'pattern', tags: args.tags });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_get': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.get !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.get(args.id);
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_vote': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.vote !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.vote(args.id, args.direction);
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_list': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.list !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const results = await client.list({ category: args.category, limit: args.limit || 20 });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...results }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_delete': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.delete !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.delete(args.id);
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_status': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.status !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.status();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_drift': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.drift !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.drift({ domain: args.domain });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_partition': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.partition !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.partition({ domain: args.domain, min_cluster_size: args.min_cluster_size || 3 });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_transfer': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.transfer !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.transfer(args.source, args.target);
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'brain_sync': {
        try {
          const { client, missing } = loadBrainClient();
          if (missing) return BRAIN_MISSING_DEP_RESULT;
          if (typeof client.sync !== 'function') return BRAIN_MISSING_DEP_RESULT;
          const result = await client.sync({ direction: args.direction || 'both' });
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...result }, null, 2) }] };
        } catch (e) {
          if (e.code === 'MODULE_NOT_FOUND' || e.code === 'ERR_REQUIRE_ESM' || e.code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') {
            return BRAIN_MISSING_DEP_RESULT;
          }
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      // ── Edge Tool Handlers ──────────────────────────────────────────────
      case 'edge_status': {
        try {
          const res = await fetch('https://edge-net-genesis-875130704813.us-central1.run.app/api/status');
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...data }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'edge_join': {
        try {
          const key = args.key || process.env.PI || '';
          const res = await fetch('https://edge-net-genesis-875130704813.us-central1.run.app/api/join', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ contribution: args.contribution || 0.3, key })
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...data }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'edge_balance': {
        try {
          const key = args.key || process.env.PI || '';
          const res = await fetch(`https://edge-net-genesis-875130704813.us-central1.run.app/api/balance?key=${encodeURIComponent(key)}`);
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...data }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      case 'edge_tasks': {
        try {
          const res = await fetch('https://edge-net-genesis-875130704813.us-central1.run.app/api/tasks');
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          return { content: [{ type: 'text', text: JSON.stringify({ success: true, ...data }, null, 2) }] };
        } catch (e) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: e.message }, null, 2) }], isError: true };
        }
      }

      // ── Identity Tool Handlers ──────────────────────────────────────────
      case 'identity_generate': {
        const crypto = require('crypto');
        const key = crypto.randomBytes(32).toString('hex');
        const pseudonym = crypto.createHash('shake256', { outputLength: 16 }).update(key).digest('hex');
        const mcpToken = crypto.createHmac('sha256', key).update('mcp').digest('hex').slice(0, 32);
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, key, pseudonym, mcp_token: mcpToken, instructions: 'Set PI env var: export PI=' + key }, null, 2) }] };
      }

      case 'identity_show': {
        const crypto = require('crypto');
        const key = args.key || process.env.PI || '';
        if (!key) {
          return { content: [{ type: 'text', text: JSON.stringify({ success: false, error: 'No PI key found. Set PI env var or pass key argument' }, null, 2) }] };
        }
        const pseudonym = crypto.createHash('shake256', { outputLength: 16 }).update(key).digest('hex');
        const mcpToken = crypto.createHmac('sha256', key).update('mcp').digest('hex').slice(0, 32);
        return { content: [{ type: 'text', text: JSON.stringify({ success: true, pseudonym, mcp_token: mcpToken, key_prefix: key.slice(0, 8) + '...' }, null, 2) }] };
      }

      // ── Decompiler Tool Handlers ─────────────────────────────────────────
      case 'decompile_package': {
        const decompiler = require('../src/decompiler/index.js');
        const result = await decompiler.decompilePackage(
          args.package,
          args.version || undefined,
          { minConfidence: args.min_confidence || 0.3 }
        );
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              packageInfo: result.packageInfo,
              modules: result.modules.map(m => ({
                name: m.name, fragments: m.fragments, confidence: m.confidence,
                contentPreview: m.content.slice(0, 500) + (m.content.length > 500 ? '...' : ''),
              })),
              metrics: result.metrics,
              witness_root: result.witness ? result.witness.root : null,
            }, null, 2)
          }]
        };
      }

      case 'decompile_file': {
        const decompiler = require('../src/decompiler/index.js');
        const safePath = validateRvfPath(args.path);
        const result = decompiler.decompileFile(safePath, {
          minConfidence: args.min_confidence || 0.3
        });
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              filePath: result.filePath,
              modules: result.modules.map(m => ({
                name: m.name, fragments: m.fragments, confidence: m.confidence,
                contentPreview: m.content.slice(0, 500) + (m.content.length > 500 ? '...' : ''),
              })),
              metrics: result.metrics,
              witness_root: result.witness ? result.witness.root : null,
            }, null, 2)
          }]
        };
      }

      case 'decompile_url': {
        const decompiler = require('../src/decompiler/index.js');
        const urlStr = args.url;
        // Basic URL validation
        if (!urlStr.startsWith('http://') && !urlStr.startsWith('https://')) {
          throw new Error('URL must start with http:// or https://');
        }
        const result = await decompiler.decompileUrl(urlStr, {
          minConfidence: args.min_confidence || 0.3
        });
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              url: result.url,
              modules: result.modules.map(m => ({
                name: m.name, fragments: m.fragments, confidence: m.confidence,
                contentPreview: m.content.slice(0, 500) + (m.content.length > 500 ? '...' : ''),
              })),
              metrics: result.metrics,
              witness_root: result.witness ? result.witness.root : null,
            }, null, 2)
          }]
        };
      }

      case 'decompile_search': {
        const decompiler = require('../src/decompiler/index.js');
        let result;
        if (args.path) {
          const safePath = validateRvfPath(args.path);
          result = decompiler.decompileFile(safePath);
        } else if (args.package) {
          result = await decompiler.decompilePackage(args.package, args.version || undefined);
        } else {
          throw new Error('Either "package" or "path" must be provided');
        }

        const query = args.query;
        if (typeof query !== 'string' || query.length === 0 || query.length > 500) {
          throw new Error('query must be a non-empty string of at most 500 characters');
        }
        // Literal match only: a caller-supplied RegExp can block the event loop (ReDoS).
        const regex = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');

        const matches = [];
        for (const mod of result.modules) {
          const lines = mod.content.split('\n');
          for (let i = 0; i < lines.length; i++) {
            if (regex.test(lines[i])) {
              matches.push({
                module: mod.name,
                line: i + 1,
                content: lines[i].trim().slice(0, 200),
              });
              regex.lastIndex = 0;
            }
            if (matches.length >= 50) break;
          }
          if (matches.length >= 50) break;
        }

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              query,
              total_matches: matches.length,
              matches,
            }, null, 2)
          }]
        };
      }

      case 'decompile_diff': {
        const decompiler = require('../src/decompiler/index.js');
        const [resultA, resultB] = await Promise.all([
          decompiler.decompilePackage(args.package, args.version_a),
          decompiler.decompilePackage(args.package, args.version_b),
        ]);

        const namesA = new Set(resultA.modules.map(m => m.name));
        const namesB = new Set(resultB.modules.map(m => m.name));
        const added = [...namesB].filter(n => !namesA.has(n));
        const removed = [...namesA].filter(n => !namesB.has(n));
        const common = [...namesA].filter(n => namesB.has(n));

        // Compare declarations in common modules
        const changedDeclarations = [];
        for (const name of common) {
          const modA = resultA.modules.find(m => m.name === name);
          const modB = resultB.modules.find(m => m.name === name);
          if (modA && modB && modA.content !== modB.content) {
            changedDeclarations.push({
              module: name,
              sizeChange: modB.content.length - modA.content.length,
              fragmentsA: modA.fragments,
              fragmentsB: modB.fragments,
            });
          }
        }

        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              package: args.package,
              version_a: args.version_a,
              version_b: args.version_b,
              added_modules: added,
              removed_modules: removed,
              common_modules: common.length,
              changed_declarations: changedDeclarations,
              metrics_a: resultA.metrics.source,
              metrics_b: resultB.metrics.source,
            }, null, 2)
          }]
        };
      }

      case 'decompile_witness': {
        const decompiler = require('../src/decompiler/index.js');
        const witnessPath = validateRvfPath(args.witness_path);
        const witnessData = JSON.parse(fs.readFileSync(witnessPath, 'utf-8'));

        let sourceContent = undefined;
        if (args.source_path) {
          const sourcePath = validateRvfPath(args.source_path);
          sourceContent = fs.readFileSync(sourcePath, 'utf-8');
        }

        const verification = decompiler.verifyWitnessChain(witnessData, sourceContent);
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({
              success: true,
              ...verification,
            }, null, 2)
          }]
        };
      }

      default:
        return {
          content: [{
            type: 'text',
            text: JSON.stringify({ success: false, error: `Unknown tool: ${name}` }, null, 2)
          }],
          isError: true
        };
    }
  } catch (error) {
    return {
      content: [{
        type: 'text',
        text: JSON.stringify({ success: false, error: error.message }, null, 2)
      }],
      isError: true
    };
  }
});

// Resources - expose intelligence data
server.setRequestHandler(ListResourcesRequestSchema, async () => {
  return {
    resources: [
      {
        uri: 'ruvector://intelligence/stats',
        name: 'Intelligence Stats',
        description: 'Current RuVector intelligence statistics',
        mimeType: 'application/json'
      },
      {
        uri: 'ruvector://intelligence/patterns',
        name: 'Learned Patterns',
        description: 'Q-learning patterns for agent routing',
        mimeType: 'application/json'
      },
      {
        uri: 'ruvector://intelligence/memories',
        name: 'Vector Memories',
        description: 'Stored context memories',
        mimeType: 'application/json'
      }
    ]
  };
});

// The server advertises the resources capability, so clients such as Continue
// call resources/templates/list during setup and treat -32601 as fatal. There
// are no parameterized resources, so the list is empty.
server.setRequestHandler(ListResourceTemplatesRequestSchema, async () => {
  return { resourceTemplates: [] };
});

server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
  const { uri } = request.params;

  switch (uri) {
    case 'ruvector://intelligence/stats':
      return {
        contents: [{
          uri,
          mimeType: 'application/json',
          text: JSON.stringify(intel.stats(), null, 2)
        }]
      };

    case 'ruvector://intelligence/patterns':
      return {
        contents: [{
          uri,
          mimeType: 'application/json',
          text: JSON.stringify(intel.data.patterns || {}, null, 2)
        }]
      };

    case 'ruvector://intelligence/memories':
      return {
        contents: [{
          uri,
          mimeType: 'application/json',
          text: JSON.stringify((intel.data.memories || []).map(m => ({
            content: m.content,
            type: m.type,
            created: m.created
          })), null, 2)
        }]
      };

    default:
      throw new Error(`Unknown resource: ${uri}`);
  }
});

// Start server
async function main() {
  // Exit cleanly when the parent process closes the stdio pipe or sends a
  // termination signal. Without these handlers, the MCP server can survive
  // the parent's death (e.g. when the client is killed with SIGKILL) and
  // accumulate as an orphaned process under PPID=1, consuming RSS for the
  // lifetime of the user session. Registered BEFORE the (async) transport
  // connect: a signal arriving during startup previously hit the default
  // handler and died with a non-zero code — a race that made the
  // sigterm-cleanup suite flaky (SIGTERM and SIGINT failed alternately on
  // CI depending on which spawn won the 2s ready-wait).
  process.on('SIGINT', () => process.exit(0));
  process.on('SIGTERM', () => process.exit(0));

  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error('RuVector MCP server running on stdio');

  process.stdin.on('end', () => process.exit(0));
}

module.exports = { main, loadBrainClient, BRAIN_MISSING_DEP_RESULT };

if (require.main === module) {
  main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
