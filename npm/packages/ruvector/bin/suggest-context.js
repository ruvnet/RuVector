'use strict';
/**
 * suggest-context.js: which memories `hooks suggest-context` shows for a prompt.
 *
 * MiniLM stores are filtered by cosine similarity. Hash embeddings carry no meaning (unrelated texts score high),
 * so for them a memory has to share words with the prompt. Test: test/suggest-context.js.
 */
const MIN_SEMANTIC_SCORE = 0.2;
const MIN_SHARED_WORDS = 2;
const STOPWORDS = new Set(('about after all also and any are because been but can could did does for from get had has have ' +
  'how into its just let like make may more need not now our out please should some than that the their them then ' +
  'there these they this those use using want was were what when where which who why will with would you your').split(' '));

function words(text) {
  const all = String(text || '').toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  return new Set(all.filter((w) => w.length >= 3 && !STOPWORDS.has(w)));
}

/** Memories sharing enough words with the prompt, most shared first, then newest. */
function keywordMatches(memories, prompt, topK) {
  const wanted = words(prompt);
  return (memories || [])
    .map((memory) => ({ memory, shared: [...words(memory.content)].filter((w) => wanted.has(w)).length }))
    .filter((m) => m.shared >= MIN_SHARED_WORDS)
    .sort((a, b) => b.shared - a.shared || (b.memory.timestamp || 0) - (a.memory.timestamp || 0))
    .slice(0, topK)
    .map((m) => m.memory);
}

module.exports = { MIN_SEMANTIC_SCORE, keywordMatches };
