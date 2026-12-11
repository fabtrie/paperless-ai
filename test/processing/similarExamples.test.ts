import { describe, expect, it } from 'vitest';
import { configSchema, promptRuleSchema } from '../../src/server/config/schema.js';
import { deepMerge } from '../../src/server/config/store.js';
import { configFromEnv } from '../../src/server/config/legacy.js';
import { processingWith } from '../../src/server/processing/promptRules.js';
import {
  buildExamplesBlock,
  examplesUseful,
  rankExampleVotes,
  rankVotes,
  selectExamples,
  type Candidate,
  type SelectionContext,
  type SimilarExample,
} from '../../src/server/processing/similarExamples.js';
import type { CustomField, Tag } from '../../src/server/backend/types.js';

const processing = (patch: Record<string, unknown> = {}) => configSchema.parse(deepMerge({}, { processing: patch })).processing;
const settings = (patch: Record<string, unknown> = {}) => processing({ similarExamples: { enabled: true, ...patch } }).similarExamples;

const tags: Tag[] = [
  { id: 1, name: 'Strom' },
  { id: 2, name: 'Rechnung' },
  { id: 3, name: 'Posteingang', is_inbox_tag: true },
  { id: 4, name: 'ai-processed' },
  { id: 5, name: 'bezahlt' },
];
const customFields: CustomField[] = [
  { id: 1, name: 'Betrag', data_type: 'monetary' },
  { id: 2, name: 'Zahlart', data_type: 'select', extra_data: { select_options: [{ id: 'a1', label: 'Lastschrift' }, { id: 'b2', label: 'Überweisung' }] } },
  { id: 3, name: 'Verweis', data_type: 'documentlink' },
];
const sel: SelectionContext = {
  tags,
  correspondentName: (id) => (id === 10 ? 'Stadtwerke' : null),
  documentTypeName: (id) => (id === 20 ? 'Rechnung' : null),
  customFields,
  hiddenTags: ['ai-processed'],
  excerpt: (id) => `Text   of\n document ${id} `.repeat(id === 1 ? 50 : 1),
};

function cand(id: number, score: number, tagIds: number[], extra: Partial<Candidate['doc']> = {}): Candidate {
  return {
    documentId: id,
    score,
    doc: { id, title: `Doc ${id}`, tags: tagIds, correspondent: 10, document_type: 20, created: '2024-03-31', custom_fields: [], ...extra },
  };
}

describe('selectExamples', () => {
  it('takes the most similar reviewed documents with names resolved', () => {
    const out = selectExamples(
      [
        cand(2, 0.7, [1, 2, 4], { custom_fields: [{ field: 1, value: 'EUR89.50' }, { field: 2, value: 'b2' }, { field: 3, value: [7] }] }),
        cand(1, 0.9, [1]),
      ],
      sel,
      settings({ excerptChars: 20 }),
      { mode: 'vector' },
    );
    expect(out.map((e) => e.documentId)).toEqual([1, 2]);
    expect(out[1]).toMatchObject({
      title: 'Doc 2',
      correspondent: 'Stadtwerke',
      documentType: 'Rechnung',
      created: '2024-03-31',
      // the processed tag is internal and never shown
      tags: ['Strom', 'Rechnung'],
      // select fields show the label; document links are left out
      customFields: [
        { name: 'Betrag', value: 'EUR89.50' },
        { name: 'Zahlart', value: 'Überweisung' },
      ],
    });
    // whitespace collapsed, cut to excerptChars
    expect(out[0].excerpt).toBe('Text of document 1 T…');
  });

  it('never uses the document itself, inbox documents or excluded tags', () => {
    const out = selectExamples(
      [cand(7, 0.99, [1]), cand(8, 0.95, [1, 3]), cand(9, 0.9, [5]), cand(10, 0.5, [2])],
      sel,
      settings({ excludeTags: ['BEZAHLT'] }),
      { documentId: 7, mode: 'vector' },
    );
    expect(out.map((e) => e.documentId)).toEqual([10]);
  });

  it('applies the minimum score only to vector similarities', () => {
    const cands = [cand(1, 0.8, [1]), cand(2, 0.6, [1])];
    expect(selectExamples(cands, sel, settings({ minScore: 0.7 }), { mode: 'vector' }).map((e) => e.documentId)).toEqual([1]);
    expect(selectExamples(cands, sel, settings({ minScore: 0.7 }), { mode: 'keyword' })).toHaveLength(2);
  });

  it('stops at the configured count and shows no text with excerptChars 0', () => {
    const out = selectExamples([1, 2, 3, 4].map((i) => cand(i, 1 - i / 10, [1])), sel, settings({ count: 2, excerptChars: 0 }), { mode: 'vector' });
    expect(out.map((e) => e.documentId)).toEqual([1, 2]);
    expect(out[0].excerpt).toBe('');
  });
});

const ex = (id: number, score: number, t: string[]): SimilarExample => ({
  documentId: id,
  score,
  title: `Doc ${id}`,
  correspondent: null,
  documentType: null,
  created: null,
  tags: t,
  customFields: [],
  excerpt: '',
});

const byTags = (e: SimilarExample) => e.tags;

describe('rankVotes', () => {
  it('weights names by similarity and counts examples', () => {
    const votes = rankVotes([ex(1, 0.9, ['Strom', 'Rechnung']), ex(2, 0.6, ['Rechnung']), ex(3, 0.5, ['Gas'])], 'vector', byTags);
    expect(votes.map((v) => v.name)).toEqual(['Rechnung', 'Strom', 'Gas']);
    expect(votes[0]).toEqual({ name: 'Rechnung', count: 2, weight: 0.75 });
    expect(votes[1].weight).toBe(0.45);
  });

  it('weights by rank for keyword scores and merges names case-insensitively', () => {
    const votes = rankVotes([ex(1, 0.01, ['Strom']), ex(2, 0.02, ['strom', 'Gas'])], 'keyword', byTags);
    expect(votes[0]).toMatchObject({ name: 'Strom', count: 2, weight: 1 });
    expect(votes[1]).toMatchObject({ name: 'Gas', weight: 0.33 });
  });

  it('is empty without examples', () => {
    expect(rankVotes([], 'vector', byTags)).toEqual([]);
  });
});

describe('rankExampleVotes', () => {
  it('ranks correspondents and document types like tags, skipping examples without one', () => {
    const votes = rankExampleVotes(
      [
        { ...ex(1, 0.8, ['Kfz']), correspondent: 'Allianz', documentType: 'Brief' },
        { ...ex(2, 0.6, ['Kfz']), correspondent: 'HUK-Coburg', documentType: 'Brief' },
        { ...ex(3, 0.6, []), correspondent: 'allianz', documentType: null },
      ],
      'vector',
    );
    expect(votes.tags).toEqual([{ name: 'Kfz', count: 2, weight: 0.7 }]);
    expect(votes.correspondents).toEqual([
      { name: 'Allianz', count: 2, weight: 0.7 },
      { name: 'HUK-Coburg', count: 1, weight: 0.3 },
    ]);
    expect(votes.documentTypes).toEqual([{ name: 'Brief', count: 2, weight: 0.7 }]);
  });
});

describe('buildExamplesBlock', () => {
  it('lists the examples and the supported tags', () => {
    const block = buildExamplesBlock({
      mode: 'vector',
      examples: [
        { ...ex(1, 0.91, ['Strom', 'Rechnung']), correspondent: 'Stadtwerke', documentType: 'Rechnung', created: '2024-03-31', customFields: [{ name: 'Betrag', value: '89.50' }], excerpt: 'Ihre Stromrechnung' },
        ex(2, 0.62, []),
      ],
      votes: {
        tags: [{ name: 'Strom', count: 1, weight: 0.6 }],
        correspondents: [{ name: 'Stadtwerke', count: 1, weight: 0.6 }],
        documentTypes: [{ name: 'Rechnung', count: 1, weight: 0.6 }],
      },
    });
    expect(block).toContain('[1] similarity 0.91 | title: "Doc 1" | correspondent: Stadtwerke | type: Rechnung | date: 2024-03-31 | tags: Strom, Rechnung | Betrag: 89.50');
    expect(block).toContain('    text: "Ihre Stromrechnung"');
    expect(block).toContain('[2] similarity 0.62 | title: "Doc 2" | tags: (none)');
    expect(block).toContain('Tags of these documents, most supported first: Strom (1 of 2)');
    expect(block).toContain('Their correspondents: Stadtwerke (1 of 2)');
    expect(block).toContain('Their document types: Rechnung (1 of 2)');
  });

  it('shows no fusion scores in keyword mode, no empty tallies and nothing without examples', () => {
    const block = buildExamplesBlock({ mode: 'keyword', examples: [ex(1, 0.02, ['A'])], votes: rankExampleVotes([ex(1, 0.02, ['A'])], 'keyword') });
    expect(block).not.toContain('similarity');
    expect(block).toContain('Tags of these documents, most supported first: A (1 of 1)');
    expect(block).not.toContain('Their correspondents');
    expect(block).not.toContain('Their document types');
    expect(buildExamplesBlock({ mode: 'vector', examples: [], votes: rankExampleVotes([], 'vector') })).toBe('');
  });
});

describe('configuration', () => {
  it('is off by default and set through environment variables', () => {
    expect(processing().similarExamples).toEqual({ enabled: false, count: 5, minScore: 0, excerptChars: 300, excludeTags: [] });
    const { values } = configFromEnv({
      SIMILAR_EXAMPLES: 'yes',
      SIMILAR_EXAMPLES_COUNT: '3',
      SIMILAR_EXAMPLES_MIN_SCORE: '0.72',
      SIMILAR_EXAMPLES_EXCERPT_CHARS: '0',
      SIMILAR_EXAMPLES_EXCLUDE_TAGS: 'bezahlt, erledigt',
    });
    expect(configSchema.parse(values).processing.similarExamples).toEqual({
      enabled: true,
      count: 3,
      minScore: 0.72,
      excerptChars: 0,
      excludeTags: ['bezahlt', 'erledigt'],
    });
  });

  it('can be switched per prompt rule (workflow "analyze" action)', () => {
    const base = processing({ similarExamples: { enabled: true, count: 4 } });
    const rule = (similarExamples?: boolean) => promptRuleSchema.shape.overrides.parse({ similarExamples });
    expect(processingWith(base, rule(false), null).similarExamples).toMatchObject({ enabled: false, count: 4 });
    expect(processingWith(base, rule(), null).similarExamples).toMatchObject({ enabled: true, count: 4 });
    expect(processingWith(processing(), rule(true), null).similarExamples.enabled).toBe(true);
  });
});

describe('examplesUseful', () => {
  it('is false when the analysis fills nothing the examples show (calendar scan)', () => {
    const off = { tags: false, correspondent: false, documentType: false, title: false, customFields: false, documentDate: true, events: true };
    expect(examplesUseful(processing({ functions: off }))).toBe(false);
    expect(examplesUseful(processing({ functions: { ...off, tags: true } }))).toBe(true);
    expect(examplesUseful(processing())).toBe(true);
  });
});
