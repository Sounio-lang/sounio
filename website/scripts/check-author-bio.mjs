/**
 * Author bio on the built site.
 *
 *   node scripts/check-author-bio.mjs
 *
 * Reads website/dist after `npm run build`. Exits 1 when a built page still
 * says "medical student" (or a localized equivalent), when a bio or Person
 * block uses a forbidden title, or when /about/ is missing "MSc, PUC-SP".
 * Localized /about/ pages must carry the same credential in that locale.
 */
import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import path from 'node:path';

const root = path.resolve(process.cwd());
const distDir = path.join(root, 'dist');

const ABOUT_PHRASE = {
  '/about/': 'MSc, PUC-SP',
  '/pt/about/': 'Mestre (MSc) pela PUC-SP; formação médica na São Leopoldo Mandic',
  '/es/about/': 'MSc por la PUC-SP; formación médica en la São Leopoldo Mandic',
  '/el/about/': 'MSc, PUC-SP; ιατρική εκπαίδευση στο São Leopoldo Mandic',
  '/ja/about/': 'MSc、PUC-SP；São Leopoldo Mandicでの医学研修',
  '/zh/about/': 'MSc，PUC-SP；在 São Leopoldo Mandic 接受医学训练',
  '/zh-hk/about/': 'MSc，PUC-SP；喺 São Leopoldo Mandic 接受醫學訓練',
};

const STUDENT = [
  /medical student/i,
  /estudante\s+do\s+[uú]ltimo\s+ano(?:\s+de\s+medicina)?/i,
  /estudante\s+de\s+medicina/i,
  /estudiante\s+de\s+medicina/i,
  /estudiante\s+del\s+[uú]ltimo\s+a[nñ]o/i,
  /φοιτητ(?:ής|ήτρια)\s+ιατρικής/u,
  /医学生/u,
  /醫學生/u,
  /醫學學生/u,
];

const LATIN_TITLE =
  /(?<![\p{L}\p{N}])(?:doctors?|physicians?|doctorado|doctora|doutor(?:a|ado|amento)?|Ph\.?D\.?|M\.?D\.?|Dr\.?)(?![\p{L}\p{N}])/giu;

const MEDICO_TITLE =
  /(?<![\p{L}\p{N}])médic[oa]s?(?![\p{L}\p{N}])|(?<![\p{L}\p{N}])medicos?(?![\p{L}\p{N}])/giu;

const OTHER_TITLE =
  /γιατρ(?:ός|οί|ού|ό)|ιατρός|ιατρού|διδάκτωρ|διδάκτορας|Δρ\.|医師|医者|医生|医师|醫生|醫師|博士/gu;

const ALLOWED_MEDICA = /forma(?:ç|c)ão médica|formación médica/giu;

function decodeHtml(text) {
  return text.replace(
    /&(?:nbsp|amp|lt|gt|quot|#(\d+)|#x([0-9a-fA-F]+));/g,
    (entity, decimal, hex) => {
      if (decimal !== undefined) return String.fromCodePoint(Number(decimal));
      if (hex !== undefined) return String.fromCodePoint(parseInt(hex, 16));
      if (entity === '&nbsp;') return ' ';
      if (entity === '&amp;') return '&';
      if (entity === '&lt;') return '<';
      if (entity === '&gt;') return '>';
      return '"';
    },
  );
}

function jsonLdBlocks(html) {
  const blocks = [];
  const re = /<script\b([^>]*)>([\s\S]*?)<\/script\b[^>]*>/gi;
  let match;
  while ((match = re.exec(html)) !== null) {
    if (!/\btype=(["'])application\/ld\+json\1/i.test(match[1])) continue;
    blocks.push(match[2].trim());
  }
  return blocks;
}

function collectPersons(node, out) {
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node)) {
    for (const item of node) collectPersons(item, out);
    return;
  }
  const type = node['@type'];
  const types = Array.isArray(type) ? type : [type];
  if (types.includes('Person')) out.push(JSON.stringify(node));
  for (const value of Object.values(node)) {
    if (value && typeof value === 'object') collectPersons(value, out);
  }
}

function extractClassBlocks(html, className) {
  const re = new RegExp(
    `<div\\b[^>]*\\bclass=(["'])[^"']*\\b${className}\\b[^"']*\\1[^>]*>`,
    'gi',
  );
  const blocks = [];
  let match;
  while ((match = re.exec(html)) !== null) {
    const start = match.index;
    const tag = /<\/?div\b[^>]*>/gi;
    tag.lastIndex = start;
    let depth = 0;
    let closer;
    while ((closer = tag.exec(html)) !== null) {
      if (closer[0].startsWith('</')) {
        depth -= 1;
        if (depth === 0) {
          blocks.push(html.slice(start, closer.index + closer[0].length));
          break;
        }
      } else {
        depth += 1;
      }
    }
  }
  return blocks;
}

export function studentHits(text) {
  const hits = [];
  for (const pattern of STUDENT) {
    pattern.lastIndex = 0;
    const found = text.match(pattern);
    if (found) hits.push(found[0]);
  }
  return hits;
}

export function forbiddenHits(text) {
  const masked = text.replace(ALLOWED_MEDICA, ' ');
  const hits = [];
  for (const pattern of [LATIN_TITLE, MEDICO_TITLE, OTHER_TITLE]) {
    pattern.lastIndex = 0;
    const found = masked.match(pattern);
    if (found) hits.push(...found);
  }
  return hits;
}

export function personContexts(html) {
  const contexts = [];
  for (const block of jsonLdBlocks(html)) {
    try {
      collectPersons(JSON.parse(block), contexts);
    } catch {
      contexts.push(block);
    }
  }
  contexts.push(...extractClassBlocks(html, 'author-bio'));
  return contexts;
}

export function pageErrors(pathname, html) {
  const decoded = decodeHtml(html);
  const errors = [];
  for (const hit of studentHits(decoded)) {
    errors.push(`${pathname}: contains ${JSON.stringify(hit)}`);
  }
  for (const context of personContexts(decoded)) {
    for (const hit of forbiddenHits(context)) {
      errors.push(`${pathname}: forbidden title ${JSON.stringify(hit)} in a bio/Person context`);
    }
  }
  const expected = ABOUT_PHRASE[pathname];
  if (expected && !decoded.includes(expected)) {
    errors.push(`${pathname}: missing ${JSON.stringify(expected)}`);
  }
  return errors;
}

function pathnameOf(file) {
  const rel = path.relative(distDir, file).split(path.sep).join('/');
  if (rel === 'index.html') return '/';
  if (rel.endsWith('/index.html')) return `/${rel.slice(0, -'index.html'.length)}`;
  return `/${rel}`;
}

async function walkHtml(dir, out = []) {
  const entries = await readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.name === 'pagefind') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) await walkHtml(full, out);
    else if (entry.name.endsWith('.html')) out.push(full);
  }
  return out;
}

function selfTest() {
  const clean = [
    'MSc, PUC-SP; medical training at São Leopoldo Mandic',
    'Mestre (MSc) pela PUC-SP; formação médica na São Leopoldo Mandic',
    'MSc por la PUC-SP; formación médica en la São Leopoldo Mandic',
    'MSc, PUC-SP; ιατρική εκπαίδευση στο São Leopoldo Mandic· δημιουργός και κύριος συγγραφέας',
    'MSc、PUC-SP；São Leopoldo Mandicでの医学研修',
    'MSc，PUC-SP；在 São Leopoldo Mandic 接受医学训练',
    'MSc，PUC-SP；喺 São Leopoldo Mandic 接受醫學訓練',
    'Demetrios Chiuratto Agourakis',
  ];
  for (const text of clean) {
    assert.deepEqual(studentHits(text), [], text);
    assert.deepEqual(forbiddenHits(text), [], text);
  }
  const students = [
    'final-year medical student',
    'estudante do último ano de Medicina',
    'estudante de medicina',
    'estudiante de medicina',
    'φοιτητής ιατρικής',
    '医学生',
    '醫學生',
  ];
  for (const text of students) {
    assert.ok(studentHits(text).length > 0, text);
  }
  assert.deepEqual(studentHits('medical training'), []);
  assert.deepEqual(studentHits('医学训练'), []);
  const titles = [
    'doctor',
    'Dr.',
    'MD',
    'physician',
    'médico',
    'PhD',
    'Ph.D.',
    'doutor',
    'doutorado',
    'doctorado',
    'γιατρός',
    'ιατρός',
    '医師',
    '医生',
    '醫師',
    '博士',
    '医者',
  ];
  for (const text of titles) {
    assert.ok(forbiddenHits(`<p>${text}</p>`).length > 0, text);
  }
  const tutorial = `<p>When a doctor prescribes 500 mg, un médico receta.</p>
<script type="application/ld+json">{"@type":"Person","name":"Demetrios Chiuratto Agourakis"}</script>`;
  assert.deepEqual(pageErrors('/learn/x/', tutorial), []);
  const nested = `<div class="author-bio"><div class="author-content"><p>a physician</p></div></div>`;
  assert.ok(pageErrors('/el/about/', nested).some((error) => error.includes('physician')));
  const stale = `<div class="author-bio"><p>A final-year medical student and an M.Sc. student.</p></div>`;
  assert.ok(pageErrors('/about/', stale).some((error) => error.includes('medical student')));
  assert.ok(pageErrors('/about/', stale).some((error) => error.includes('missing')));
  const bio = `<div class="author-bio"><p>Demetrios Chiuratto Agourakis — MSc, PUC-SP; medical training at São Leopoldo Mandic.</p></div>
<script type="application/ld+json">{"@graph":[{"@type":"Person","description":"MSc, PUC-SP; medical training at São Leopoldo Mandic"}]}</script>`;
  assert.deepEqual(pageErrors('/about/', bio), []);
  const titled = `<div class="author-bio"><p>Busca um doutorado. Dr. X, MD, physician, médico, PhD.</p></div>`;
  const titledErrors = pageErrors('/pt/about/', titled);
  for (const token of ['doutorado', 'Dr.', 'MD', 'physician', 'médico', 'PhD']) {
    assert.ok(titledErrors.some((error) => error.includes(token)), token);
  }
  const entity = `<div class="author-bio"><p>m&#233;dico</p></div>`;
  assert.ok(pageErrors('/about/', entity).some((error) => error.includes('médico')));
  assert.equal(decodeHtml('&amp;lt;'), '&lt;');
  assert.equal(decodeHtml('m&#233;dico'), 'médico');
}

async function run() {
  selfTest();
  console.log('author bio self-test passed');
  try {
    await stat(distDir);
  } catch {
    console.error('dist/ is missing; run npm run build first');
    process.exit(1);
  }
  const errors = [];
  const htmlFiles = await walkHtml(distDir);
  const seen = new Set();
  for (const file of htmlFiles) {
    const pathname = pathnameOf(file);
    seen.add(pathname);
    const html = await readFile(file, 'utf8');
    errors.push(...pageErrors(pathname, html));
  }
  for (const pathname of Object.keys(ABOUT_PHRASE)) {
    if (!seen.has(pathname)) errors.push(`${pathname}: built page is missing`);
  }
  try {
    const llms = await readFile(path.join(distDir, 'llms.txt'), 'utf8');
    for (const hit of studentHits(llms)) {
      errors.push(`llms.txt: contains ${JSON.stringify(hit)}`);
    }
    const bioLines = llms.split('\n').filter((line) => /Agourakis|@type":\s*"Person"/.test(line)).join('\n');
    for (const hit of forbiddenHits(bioLines)) {
      errors.push(`llms.txt: forbidden title ${JSON.stringify(hit)} in a bio/Person context`);
    }
  } catch {
    errors.push('dist/llms.txt is missing');
  }
  if (errors.length) {
    console.error(`author bio checks failed (${errors.length}):`);
    for (const error of errors.slice(0, 80)) console.error(`- ${error}`);
    if (errors.length > 80) console.error(`- ...and ${errors.length - 80} more`);
    process.exit(1);
  }
  console.log(`OK: author bio checks passed (${htmlFiles.length} html files).`);
}

run();
