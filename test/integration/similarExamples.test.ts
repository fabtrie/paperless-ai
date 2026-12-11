import { afterEach, describe, expect, it } from 'vitest';
import { analysisJson, createHarness, type Harness, type HarnessOptions } from '../helpers/appHarness.js';

let h: Harness | null = null;
afterEach(async () => {
  await h?.close();
  h = null;
});

type Msgs = { messages: { role: string; content: string }[] };
const lastAnalysis = (hh: Harness) => {
  const req = hh.llm.chatRequests().at(-1)!;
  const messages = (req.body as Msgs).messages;
  return { system: messages.find((m) => m.role === 'system')!.content, user: messages.find((m) => m.role === 'user')!.content };
};

/** Two reviewed electricity bills, one unchecked one in the inbox, an insurance letter; document 9 is new. */
async function setup(opts: HarnessOptions & { similar?: Record<string, unknown> } = {}): Promise<Harness> {
  h = await createHarness({ ...opts, config: { processing: { similarExamples: { enabled: true, count: 3, ...opts.similar } } } });
  const p = h.paperless;
  p.addTag('Strom', 1);
  p.addTag('Rechnung', 2);
  Object.assign(p.addTag('Posteingang', 3), { is_inbox_tag: true });
  p.addTag('Versicherung', 4);
  p.addTag('ai-processed', 5);
  p.addCorrespondent('Stadtwerke Musterstadt', 10);
  p.addCorrespondent('Allianz', 11);
  p.addDocumentType('Rechnung', 20);
  p.addDocument({
    id: 1,
    title: 'Stromrechnung Januar 2024',
    content: 'Stadtwerke Musterstadt Stromrechnung Verbrauch Januar kWh Abschlag Zählerstand',
    correspondent: 10,
    document_type: 20,
    tags: [1, 2, 5],
    created: '2024-01-31',
  });
  p.addDocument({
    id: 2,
    title: 'Stromrechnung Februar ungeprüft',
    content: 'Stadtwerke Musterstadt Stromrechnung Verbrauch Februar kWh Abschlag Zählerstand',
    tags: [3, 4],
    created: '2024-02-29',
  });
  p.addDocument({ id: 3, title: 'Kfz-Versicherung', content: 'Allianz Versicherungsschein Kraftfahrzeug Haftpflicht Beitrag', correspondent: 11, tags: [4] });
  await h.rag.sync();
  // New, not indexed yet: compared through the embedding of its own text.
  p.addDocument({ id: 9, title: 'scan_0009.pdf', content: 'Stadtwerke Musterstadt Stromrechnung Verbrauch März kWh Abschlag Zählerstand', tags: [3] });
  h.llm.reply(analysisJson({ title: 'Stromrechnung März 2024', tags: ['Strom'] }));
  return h;
}

const analyze = async (hh: Harness, id = 9) => {
  const res = await hh.inject({ method: 'POST', url: `/api/documents/${id}/analyze`, headers: hh.apiKeyHeaders(), payload: {} });
  expect(res.statusCode).toBe(200);
  return res.json() as { examples?: { documentId: number; title: string; score: number; tags: string[] }[] };
};

describe('similar examples', () => {
  it('shows the AI how similar reviewed documents were classified – never inbox documents', async () => {
    const hh = await setup({ embedding: 'custom' });
    const result = await analyze(hh);

    expect(result.examples?.[0]).toMatchObject({ documentId: 1, title: 'Stromrechnung Januar 2024', tags: ['Strom', 'Rechnung'] });
    expect(result.examples?.map((e) => e.documentId)).not.toContain(2);
    const { system, user } = lastAnalysis(hh);
    // examples in the user message (the system prompt stays cacheable), the rule in the system prompt
    expect(user).toMatch(/\[1\] similarity 0\.\d\d \| title: "Stromrechnung Januar 2024" \| correspondent: Stadtwerke Musterstadt \| type: Rechnung \| date: 2024-01-31 \| tags: Strom, Rechnung/);
    expect(user).toMatch(/Tags of these documents, most supported first: .*Strom \(\d of \d\)/);
    expect(user).toMatch(/Their correspondents: Stadtwerke Musterstadt \(\d of \d\)/);
    expect(user).toMatch(/Their document types: Rechnung \(\d of \d\)/);
    expect(user).not.toContain('ungeprüft');
    expect(user).not.toContain('ai-processed');
    expect(user.indexOf('Similar documents that were already reviewed')).toBeLessThan(user.indexOf('Document content:'));
    expect(system).toContain('If similar, already reviewed documents are listed');
    expect(system).not.toContain('Stromrechnung Januar');
  });

  it('uses the live metadata: a document reviewed after the last sync counts with its new tags', async () => {
    const hh = await setup({ embedding: 'custom' });
    // Reviewed in Paperless meanwhile: out of the inbox, tagged.
    const doc = hh.paperless.docs.get(2)!;
    doc.tags = [1, 2];
    const result = await analyze(hh);
    expect(result.examples?.find((e) => e.documentId === 2)?.tags).toEqual(['Strom', 'Rechnung']);
  });

  it('respects the minimum similarity and the excluded tags', async () => {
    const hh = await setup({ embedding: 'custom', similar: { minScore: 0.5, excludeTags: ['Rechnung'] } });
    const result = await analyze(hh);
    // 1 carries an excluded tag, 2 is in the inbox, 3 is not similar enough
    expect(result.examples).toBeUndefined();
    expect(lastAnalysis(hh).user).not.toContain('Similar documents');
  });

  it('falls back to keyword search without embeddings', async () => {
    const hh = await setup({ embedding: 'none' });
    const result = await analyze(hh);
    expect(result.examples?.[0].documentId).toBe(1);
    const { user } = lastAnalysis(hh);
    expect(user).toContain('[1] title: "Stromrechnung Januar 2024"');
    expect(user).not.toContain('similarity');
  });

  it('compares an indexed document through its own passages and never lists it as its own example', async () => {
    const hh = await setup({ embedding: 'custom' });
    const result = await analyze(hh, 1);
    expect(result.examples?.map((e) => e.documentId)).not.toContain(1);
  });

  it('changes nothing when switched off (globally or by a prompt rule)', async () => {
    const hh = await setup({ embedding: 'custom', similar: { enabled: false } });
    expect((await analyze(hh)).examples).toBeUndefined();
    const { system, user } = lastAnalysis(hh);
    expect(system).not.toContain('If similar, already reviewed documents');
    expect(user).not.toContain('Similar documents');
  });
});
