// Regression tests for the genesis node auth and ledger handlers.
// Run: node --test examples/edge-net/tests/genesis-auth.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateKeyPairSync, sign } from 'node:crypto';
import { mkdtempSync, existsSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AuthService, GenesisNode } from '../pkg/genesis.js';

function keypair() {
    const { publicKey, privateKey } = generateKeyPairSync('ed25519');
    const raw = publicKey.export({ format: 'der', type: 'spki' }).subarray(-32);
    return { pub: raw.toString('hex'), privateKey };
}

function signHex(privateKey, challenge) {
    return sign(null, Buffer.from(challenge, 'utf8'), privateKey).toString('hex');
}

test('verifyChallenge rejects a signature that was not made by the key', () => {
    const auth = new AuthService();
    const { pub } = keypair();
    const { nonce } = auth.createChallenge(pub, 'dev-1');
    const result = auth.verifyChallenge(nonce, pub, 'ab'.repeat(64));
    assert.equal(result.valid, false);
    assert.equal(result.token, undefined);
});

test('verifyChallenge rejects a missing signature', () => {
    const auth = new AuthService();
    const { pub } = keypair();
    const { nonce } = auth.createChallenge(pub, 'dev-1');
    assert.equal(auth.verifyChallenge(nonce, pub, undefined).valid, false);
});

test('verifyChallenge accepts a valid Ed25519 signature over the challenge', () => {
    const auth = new AuthService();
    const { pub, privateKey } = keypair();
    const { nonce, challenge } = auth.createChallenge(pub, 'dev-1');
    const result = auth.verifyChallenge(nonce, pub, signHex(privateKey, challenge));
    assert.equal(result.valid, true);
    assert.equal(typeof result.token, 'string');
});

test('createChallenge rejects a public key that is not 32 hex-encoded bytes', () => {
    const auth = new AuthService();
    assert.throws(() => auth.createChallenge('/../../../../x', 'dev-1'));
    assert.throws(() => auth.createChallenge(undefined, 'dev-1'));
});

function nodeWithCapture(dataDir) {
    const node = new GenesisNode({ dataDir });
    const sent = [];
    node.connections.set('c1', { ws: null, peerId: null });
    node.send = (_id, msg) => sent.push(msg);
    return { node, sent };
}

test('auth-challenge with a path-like public key creates no file outside the data dir', () => {
    const root = mkdtempSync(join(tmpdir(), 'genesis-'));
    const dataDir = join(root, 'a', 'b', 'data');
    try {
        const { node, sent } = nodeWithCapture(dataDir);
        node.handleMessage('c1', { type: 'auth-challenge', publicKey: '/../../../../x', deviceId: 'd' });
        const ch = sent.find(m => m.type === 'auth-challenge-response');
        if (ch && ch.nonce) {
            node.handleMessage('c1', { type: 'auth-verify', nonce: ch.nonce, publicKey: '/../../../../x', signature: '00' });
            const v = sent.find(m => m.type === 'auth-verify-response');
            if (v && v.token) {
                node.handleMessage('c1', { type: 'ledger-put', token: v.token, state: { earned: 1 } });
            }
        }
        node.ledgerStore.flush();
        assert.equal(existsSync(join(root, 'x.json')), false);
        assert.deepEqual(readdirSync(root), ['a']);
    } finally {
        rmSync(root, { recursive: true, force: true });
    }
});

test('ledger-get returns only the ledger of the authenticated key', () => {
    const root = mkdtempSync(join(tmpdir(), 'genesis-'));
    try {
        const { node, sent } = nodeWithCapture(root);
        const victim = keypair();
        node.ledgerStore.update(victim.pub, 'dev-v', { earned: 999, timestamp: 1 });

        const me = keypair();
        node.handleMessage('c1', { type: 'auth-challenge', publicKey: me.pub, deviceId: 'dev-m' });
        const { nonce, challenge } = sent.find(m => m.type === 'auth-challenge-response');
        node.handleMessage('c1', { type: 'auth-verify', nonce, publicKey: me.pub, signature: signHex(me.privateKey, challenge) });
        const { token } = sent.find(m => m.type === 'auth-verify-response');
        assert.ok(token);

        node.handleMessage('c1', { type: 'ledger-get', token, publicKey: victim.pub });
        const res = sent.find(m => m.type === 'ledger-response');
        assert.ok(!res.states || res.states.every(s => s.deviceId !== 'dev-v'));
        node.ledgerStore.flush();
    } finally {
        rmSync(root, { recursive: true, force: true });
    }
});
