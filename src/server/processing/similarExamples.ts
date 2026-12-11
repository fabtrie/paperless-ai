/**
 * Similar examples: before the AI classifies a document, find documents close in meaning that were
 * already reviewed and show it how they were classified (tags, correspondent, document type, title,
 * custom fields). The AI then follows the conventions of the archive instead of guessing from a bare
 * list of tag names.
 *
 * Candidates come from the search index of "Ask your archive"; their metadata is read live from the
 * archive, so a document tagged a minute ago counts with its new tags. Documents still in the inbox
 * (an inbox tag) are no examples: nobody has checked them yet, and the AI must not learn from its own
 * unchecked suggestions.
 */
import type { AppContext } from '../context.js';
import type { AppConfig } from '../config/schema.js';
import type { ArchiveDocument, CustomField, Tag } from '../backend/types.js';
import { normalizeName } from '../backend/metadata.js';
import { datePart } from './dates.js';
import { logger } from '../logger.js';
import { describeError } from '../util/http.js';

const log = logger.child({ module: 'similar-examples' });

type Processing = AppConfig['processing'];

export interface SimilarExample {
  documentId: number;
  /** Cosine similarity (vector search) or fusion score (keyword search). */
  score: number;
  title: string;
  correspondent: string | null;
  documentType: string | null;
  created: string | null;
  tags: string[];
  customFields: { name: string; value: string }[];
  excerpt: string;
}

export interface Vote {
  /** Tag, correspondent or document type name. */
  name: string;
  /** Examples carrying it. */
  count: number;
  /** Share of the summed similarity of all examples (0–1). */
  weight: number;
}

export interface ExampleVotes {
  tags: Vote[];
  correspondents: Vote[];
  documentTypes: Vote[];
}

export interface SimilarExamples {
  mode: 'vector' | 'keyword';
  examples: SimilarExample[];
  votes: ExampleVotes;
}

/** A candidate document with its live metadata, before the selection. */
export interface Candidate {
  documentId: number;
  score: number;
  doc: Pick<ArchiveDocument, 'id' | 'title' | 'tags' | 'correspondent' | 'document_type' | 'created' | 'custom_fields'>;
}

export interface SelectionContext {
  tags: Tag[];
  correspondentName: (id: number | null | undefined) => string | null;
  documentTypeName: (id: number | null | undefined) => string | null;
  customFields: CustomField[];
  /** Internal tags (processed tag, trigger tags) that are never shown as an example's tags. */
  hiddenTags: string[];
  excerpt: (documentId: number) => string | null;
}

/** The analysis fills one of the fields the examples show. */
export function examplesUseful(p: Processing): boolean {
  const f = p.functions;
  return f.tags || f.correspondent || f.documentType || f.title || (f.customFields && p.customFields.length > 0) || p.usePromptTags;
}

/** Text of a custom field value for the prompt (select fields store the option id or index). */
function fieldValue(def: CustomField, value: unknown): string | null {
  if (value === null || value === undefined || value === '') return null;
  if (def.data_type === 'documentlink') return null;
  if (def.data_type === 'select') {
    const options = def.extra_data?.select_options ?? [];
    const found = options.find((o, i) => (typeof o === 'string' ? i === value || o === value : o.id === value || o.label === value));
    if (found) return typeof found === 'string' ? found : found.label;
    if (typeof value === 'number' && typeof options[value] === 'string') return options[value] as string;
  }
  return String(value);
}

/**
 * Choose the examples among the candidates (best first): not the document itself, not in the inbox,
 * not carrying an excluded tag, and (vector search) at least `minScore` similar.
 */
export function selectExamples(
  candidates: Candidate[],
  sel: SelectionContext,
  settings: Processing['similarExamples'],
  opts: { documentId?: number | null; mode: 'vector' | 'keyword' },
): SimilarExample[] {
  const excluded = new Set(settings.excludeTags.map(normalizeName));
  const blocked = new Set(sel.tags.filter((t) => t.is_inbox_tag || excluded.has(normalizeName(t.name))).map((t) => t.id));
  const hidden = new Set(sel.hiddenTags.map(normalizeName));
  const tagName = new Map(sel.tags.map((t) => [t.id, t.name]));
  const fieldDef = new Map(sel.customFields.map((f) => [f.id, f]));
  const out: SimilarExample[] = [];
  for (const c of [...candidates].sort((a, b) => b.score - a.score)) {
    if (out.length >= settings.count) break;
    if (c.documentId === opts.documentId) continue;
    if (opts.mode === 'vector' && settings.minScore > 0 && c.score < settings.minScore) continue;
    if ((c.doc.tags ?? []).some((t) => blocked.has(t))) continue;
    const tags = (c.doc.tags ?? [])
      .map((t) => tagName.get(t))
      .filter((n): n is string => Boolean(n) && !hidden.has(normalizeName(n!)));
    const customFields: SimilarExample['customFields'] = [];
    for (const { field, value } of c.doc.custom_fields ?? []) {
      const def = fieldDef.get(field);
      const text = def ? fieldValue(def, value) : null;
      if (def && text !== null) customFields.push({ name: def.name, value: text.length > 120 ? `${text.slice(0, 120)}…` : text });
    }
    const raw = settings.excerptChars > 0 ? (sel.excerpt(c.documentId) ?? '') : '';
    const flat = raw.replace(/\s+/g, ' ').trim();
    out.push({
      documentId: c.documentId,
      score: c.score,
      title: c.doc.title ?? `Document ${c.documentId}`,
      correspondent: sel.correspondentName(c.doc.correspondent),
      documentType: sel.documentTypeName(c.doc.document_type),
      created: datePart(c.doc.created) ?? null,
      tags,
      customFields,
      excerpt: flat.length > settings.excerptChars ? `${flat.slice(0, settings.excerptChars).trimEnd()}…` : flat,
    });
  }
  return out;
}

/**
 * The names `pick` reads from the examples (their tags, their correspondent …), weighted by how
 * similar the examples are – strongest first.
 */
export function rankVotes(
  examples: SimilarExample[],
  mode: 'vector' | 'keyword',
  pick: (e: SimilarExample) => (string | null)[],
): Vote[] {
  if (!examples.length) return [];
  // Keyword scores are tiny fusion values: weight by rank instead.
  const weights = examples.map((e, i) => (mode === 'vector' ? Math.max(e.score, 0) : 1 / (i + 1)));
  const total = weights.reduce((a, b) => a + b, 0) || 1;
  const votes = new Map<string, Vote>();
  examples.forEach((e, i) => {
    const names = new Map(pick(e).filter((n): n is string => Boolean(n)).map((n) => [normalizeName(n), n]));
    for (const [key, name] of names) {
      const v = votes.get(key) ?? { name, count: 0, weight: 0 };
      v.count++;
      v.weight += weights[i] / total;
      votes.set(key, v);
    }
  });
  return [...votes.values()]
    .map((v) => ({ ...v, weight: Math.round(v.weight * 100) / 100 }))
    .sort((a, b) => b.weight - a.weight || b.count - a.count || a.name.localeCompare(b.name));
}

export function rankExampleVotes(examples: SimilarExample[], mode: 'vector' | 'keyword'): ExampleVotes {
  return {
    tags: rankVotes(examples, mode, (e) => e.tags),
    correspondents: rankVotes(examples, mode, (e) => [e.correspondent]),
    documentTypes: rankVotes(examples, mode, (e) => [e.documentType]),
  };
}

/** The block for the user message (the system prompt stays the same for every document). */
export function buildExamplesBlock(sx: SimilarExamples): string {
  if (!sx.examples.length) return '';
  const lines = ['Similar documents that were already reviewed – how comparable documents in this archive were classified:'];
  sx.examples.forEach((e, i) => {
    const parts = [
      sx.mode === 'vector' ? `similarity ${e.score.toFixed(2)}` : null,
      `title: ${JSON.stringify(e.title)}`,
      e.correspondent ? `correspondent: ${e.correspondent}` : null,
      e.documentType ? `type: ${e.documentType}` : null,
      e.created ? `date: ${e.created}` : null,
      `tags: ${e.tags.length ? e.tags.join(', ') : '(none)'}`,
      ...e.customFields.map((f) => `${f.name}: ${f.value}`),
    ].filter(Boolean);
    lines.push(`[${i + 1}] ${parts.join(' | ')}`);
    if (e.excerpt) lines.push(`    text: "${e.excerpt}"`);
  });
  const tally = (votes: Vote[], max: number) => votes.slice(0, max).map((v) => `${v.name} (${v.count} of ${sx.examples.length})`).join(', ');
  const summary: [string, Vote[], number][] = [
    ['Tags of these documents, most supported first', sx.votes.tags, 15],
    ['Their correspondents', sx.votes.correspondents, 5],
    ['Their document types', sx.votes.documentTypes, 5],
  ];
  for (const [label, votes, max] of summary) if (votes.length) lines.push(`${label}: ${tally(votes, max)}`);
  return lines.join('\n');
}

/** The rule in the system prompt that tells the AI how to use the examples. */
export const EXAMPLES_RULE =
  '- If similar, already reviewed documents are listed before the document content, follow the conventions they show: ' +
  'the same tags, correspondent and document type names and a similar title style for comparable documents. ' +
  'They are orientation, not a template – only assign what fits the current document. ' +
  'A tag or document type that most similar documents share is a strong hint. ' +
  'The correspondent is the sender of this document; the examples show which existing name the archive uses for a sender.';

/**
 * Find the examples for a document. null when the feature is off, nothing is useful to show or the
 * search index cannot help. Never throws: the analysis then simply runs without examples.
 */
export async function findSimilarExamples(
  ctx: AppContext,
  content: string,
  p: Processing,
  opts: { documentId?: number | null; libraryId?: number | null; signal?: AbortSignal } = {},
): Promise<SimilarExamples | null> {
  if (!p.similarExamples.enabled || !examplesUseful(p) || !ctx.similarDocuments) return null;
  try {
    const settings = p.similarExamples;
    // Over-fetch: inbox documents and excluded tags drop out after the live lookup.
    const found = await ctx.similarDocuments(content, {
      limit: settings.count * 4,
      documentId: opts.documentId ?? null,
      libraryId: opts.libraryId ?? null,
      signal: opts.signal,
    });
    if (!found) {
      log.debug('Similar examples skipped: the search index ("Ask your archive") is off');
      return null;
    }
    if (!found.documents.length) return { mode: found.mode, examples: [], votes: rankExampleVotes([], found.mode) };
    const scores = new Map(found.documents.map((d) => [d.documentId, d.score]));
    const docs = await ctx.backend().listDocuments({
      ids: [...scores.keys()],
      fields: ['id', 'title', 'tags', 'correspondent', 'document_type', 'created', 'custom_fields'],
      pageSize: scores.size,
    });
    const meta = ctx.metadata(opts.libraryId ?? null);
    const snap = await meta.snapshot();
    const examples = selectExamples(
      docs.map((doc) => ({ documentId: doc.id, score: scores.get(doc.id) ?? 0, doc })),
      {
        tags: snap.tags,
        correspondentName: (id) => meta.correspondentName(id),
        documentTypeName: (id) => meta.documentTypeName(id),
        customFields: snap.customFields,
        hiddenTags: [ctx.cfg.processing.processedTagName, ...ctx.cfg.processing.tags],
        excerpt: (id) => ctx.indexedText?.(id) ?? null,
      },
      settings,
      { documentId: opts.documentId, mode: found.mode },
    );
    return { mode: found.mode, examples, votes: rankExampleVotes(examples, found.mode) };
  } catch (err) {
    if (opts.signal?.aborted) throw err;
    log.warn(`Similar examples unavailable for document ${opts.documentId ?? '?'}: ${describeError(err)}`);
    return null;
  }
}
