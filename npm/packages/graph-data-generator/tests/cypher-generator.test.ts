import { describe, it, expect } from 'vitest';
import { createCypherGenerator } from '../src/cypher-generator.js';
import type { GraphData } from '../src/types.js';

function edgeLines(data: GraphData, useMerge = false): string[] {
  const script = createCypherGenerator().generateSetupScript(data, {
    useConstraints: false,
    useIndexes: false,
    useMerge,
  });
  // One entry per edge statement (statements span several lines, end with ';').
  return script.split(';\n').filter((s) => s.includes('MATCH (source'));
}

const nodes = [
  { id: 'a', labels: ['Thing'], properties: {} },
  { id: 'b', labels: ['Thing'], properties: {} },
];

describe('CypherGenerator.generateSetupScript', () => {
  it('keeps an id containing another placeholder inside its own string literal', () => {
    const data: GraphData = {
      nodes,
      edges: [{ id: 'e1', type: 'REL', source: 'a$targetId', target: '}) RETURN 1 //', properties: {} }],
    };
    for (const useMerge of [false, true]) {
      const [line] = edgeLines(data, useMerge);
      expect(line).toContain('MATCH (source { id: "a$targetId" })');
      expect(line).toContain('MATCH (target { id: "}) RETURN 1 //" })');
    }
  });

  it('does not expand replacement patterns in values', () => {
    const data: GraphData = {
      nodes,
      edges: [{ id: 'e1', type: 'REL', source: "x$&y$'z$`", target: 'b', properties: {} }],
    };
    const [line] = edgeLines(data);
    expect(line).toContain('MATCH (source { id: "x$&y$\'z$`" })');
  });

  it('emits Cypher map literals with quoted keys and escaped strings', () => {
    const data: GraphData = {
      nodes: [{ id: 'n"1', labels: ['Thing'], properties: { 'bad key': 'v"\\', n: 2, ok: true, list: [1, 'x'] } }],
      edges: [],
    };
    const script = createCypherGenerator().generateSetupScript(data, { useConstraints: false, useIndexes: false });
    expect(script).toContain(
      'CREATE (n:Thing {id: "n\\"1", `bad key`: "v\\"\\\\", n: 2, ok: true, list: [1, "x"]});',
    );
  });
});
