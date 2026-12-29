#!/usr/bin/env node
/**
 * `hooks suggest-context` answers the prompt in the UserPromptSubmit JSON (#1210).
 * Before: it ignored stdin and printed pattern/error counters on every prompt.
 * Uses the default hash store, so it needs no model. Needs the built dist/ (npm run build), like the other tests.
 */
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const CLI = path.join(__dirname, '..', 'bin', 'cli.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ruv1210-'));
fs.mkdirSync(path.join(tmp, '.ruvector'));
const env = { ...process.env, HOME: tmp, NO_COLOR: '1', RUVECTOR_EMBEDDER: 'hash' };

function run(args, input = '') {
  const r = spawnSync(process.execPath, [CLI, 'hooks', ...args], { cwd: tmp, env, input, encoding: 'utf8', timeout: 60_000 });
  assert.strictEqual(r.status, 0, r.stderr);
  return r.stdout;
}
const suggest = (prompt, ...args) => run(['suggest-context', ...args], JSON.stringify({ prompt }));

try {
  run(['remember', '-t', 'note', 'The auth service rotates JWT signing keys every 24 hours']);
  run(['remember', '-t', 'note', 'Postgres migrations live in db/migrate']);
  run(['remember', '-t', 'note', 'JWT signing uses the RS256 algorithm']);

  const relevant = suggest('How are the JWT signing keys rotated?');
  assert.match(relevant, /- \[note\] The auth service rotates JWT signing keys/);
  assert.doesNotMatch(relevant, /Postgres/);
  assert.strictEqual(suggest('JWT signing keys', '-k', '1').match(/^- /gm).length, 1);

  assert.strictEqual(suggest('banana bread recipe with walnuts'), '');
  assert.strictEqual(suggest('how do I make the bread?'), '', 'stopwords alone must not match');
  assert.strictEqual(suggest(''), '');
  assert.strictEqual(run(['suggest-context'], ''), '');
  assert.strictEqual(run(['suggest-context'], 'not json'), '');
  console.log('suggest-context: ok');
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
