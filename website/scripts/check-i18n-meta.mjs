/**
 * Localized search snippets must not repeat the English page.
 *
 *   node scripts/check-i18n-meta.mjs
 *
 * Reads website/dist after `npm run build`. For every indexable page in
 * el, pt, es, ja, zh, zh-hk (the hreflang alternates):
 *   - <title>, meta description, and H1 must not be byte-identical to the
 *     English counterpart, except shared proper nouns;
 *   - those fields must not still be the English source string (frontmatter
 *     or a known English UI label), even when the English HTML title was
 *     rewritten for search;
 *   - a lesson <title> of the form `${lesson} | ${series}` is split on
 *     ` | ` and each part is checked, because TutorialLayout concatenates
 *     the lesson title with the series name;
 *   - a trailing English ` Tutorial` suffix fails on locales whose own
 *     word is not "tutorial" (pt and es may keep that word);
 *   - a localized docs page fails when the visible lede under the H1 is
 *     still an English source description, even if searchCopyFor rewrote
 *     the <head>;
 *   - localized content frontmatter title and description are checked
 *     against the English source strings, again even when the built
 *     <title> or meta description was overridden.
 * Noindex stubs are not alternates and are not checked.
 *
 * Allowlist: ALLOW_IDENTICAL, keyed by `${locale}:${barePath}`, value
 * `title`, `description`, `h1`, or `both`. A title that is only the product
 * name `Sounio`, with or without the ` — Sounio` suffix, is allowed without
 * an entry. Shared proper nouns (`Knowledge<T>`, `IO`, `LSP`, `Hello World`)
 * may stay identical to English.
 */
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { chdir } from 'node:process';
import { fileURLToPath } from 'node:url';
import { parse } from 'parse5';

const website = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
chdir(website);

const { barePath, isIndexableUrl, localeFromPath } = await import('../src/lib/seo-locales.mjs');

const distDir = path.join(website, 'dist');
const contentRoot = path.join(website, 'src/content');
const LOCALES = new Set(['el', 'pt', 'es', 'ja', 'zh', 'zh-hk']);
const LOCALE_DIRS = new Set(['en', 'pt', 'el', 'zh', 'ja', 'es', 'zh-hk']);

/**
 * Intentional copies of the English string.
 * @type {Map<string, 'title' | 'description' | 'h1' | 'both'>}
 */
const ALLOW_IDENTICAL = new Map([
  // Brand-only titles are allowed by brandOnlyTitle() and do not need a row.
]);

/** Established names that may stay in English on a localized page. */
const SHARED_PROPER = new Set([
  'knowledge<t>',
  'io',
  'lsp',
  'hello world',
  'sounio',
]);

/** English UI labels that templates previously left on localized hubs. */
const ENGLISH_UI = new Set([
  'science',
  'tutorials',
  'getting started',
  'getting started tutorial',
  'feature status',
  'stdlib reference',
  'self-hosted compiler',
  'what is epistemic computing?',
  'uncertain measurements with knowledge<t>',
  'every number carries its doubt.',
  'domain applications and scientific workflows powered by sounio',
  'learn sounio through guided, hands-on tutorials',
  'learn the basics of sounio programming',
  'learn the basics of sounio programming through short guided lessons.',
  'architecture and pipeline of the sounio self-hosted native compiler.',
  "implementation status for sounio's standard library and language features",
  "implementation status for sounio's standard library and language features.",
  'api reference for the sounio standard library modules.',
  'learn how sounio tracks what your program knows — and what it doesn\'t',
  'learn how sounio tracks what your program knows — and what it doesn\'t.',
  'shipping typed refusal examples: covid 2020 kernel and vancomycin safety gate',
  'shipping typed refusal examples',
]);

function decodeEntity(entity) {
  if (entity === '&amp;') return '&';
  if (entity === '&lt;') return '<';
  if (entity === '&gt;') return '>';
  if (entity === '&quot;') return '"';
  if (entity === '&#39;' || entity === '&apos;') return "'";
  return entity;
}

function decode(text) {
  return text.replace(/&(?:amp|lt|gt|quot|#39|apos);/g, decodeEntity);
}

function fold(text) {
  return text.replace(/\s+/g, ' ').trim().toLowerCase();
}

function titleOf(html) {
  const match = html.match(/<title>([\s\S]*?)<\/title>/i);
  return match ? decode(match[1].trim()) : '';
}

function descriptionOf(html) {
  const start = html.search(/<meta\b[^>]*\bname="description"/i);
  if (start < 0) return '';
  const quoted = html.slice(start, start + 4000).match(/\bcontent="([^"]*)"/);
  return quoted ? decode(quoted[1]) : '';
}

function findFirst(node, name) {
  if (!node || typeof node !== 'object') return null;
  if (node.nodeName === name) return node;
  for (const child of node.childNodes || []) {
    const found = findFirst(child, name);
    if (found) return found;
  }
  if (node.content) return findFirst(node.content, name);
  return null;
}

function textOf(node) {
  if (!node || typeof node !== 'object') return '';
  if (node.nodeName === '#text') return node.value;
  if (node.nodeName === 'script' || node.nodeName === 'style') return '';
  return (node.childNodes || []).map(textOf).join('');
}

function h1Of(html) {
  const h1 = findFirst(parse(html), 'h1');
  return h1 ? textOf(h1).replace(/\s+/g, ' ').trim() : '';
}

/** DocsLayout prints the frontmatter description, or an explicit lede, under the H1. */
function ledeOf(html) {
  const h1 = findFirst(parse(html), 'h1');
  if (!h1?.parentNode?.childNodes) return '';
  const siblings = h1.parentNode.childNodes;
  const index = siblings.indexOf(h1);
  for (let i = index + 1; i < siblings.length; i += 1) {
    const node = siblings[i];
    if (node.nodeName === '#comment') continue;
    if (node.nodeName === '#text' && !node.value.trim()) continue;
    if (node.nodeName === 'p') return textOf(node).replace(/\s+/g, ' ').trim();
    return '';
  }
  return '';
}

function titleStem(title) {
  return title.replace(/\s+—\s+Sounio$/, '').trim();
}

function brandOnlyTitle(title) {
  const stem = titleStem(title);
  return stem === 'Sounio';
}

function sharedProper(text) {
  return SHARED_PROPER.has(fold(titleStem(text)));
}

function allowed(locale, bare, field) {
  const mode = ALLOW_IDENTICAL.get(`${locale}:${bare}`);
  return mode === 'both' || mode === field;
}

function yamlString(frontmatter, key) {
  const match = new RegExp(`^${key}:\\s*"(.*)"\\s*$`, 'm').exec(frontmatter)
    ?? new RegExp(`^${key}:\\s*'(.*)'\\s*$`, 'm').exec(frontmatter)
    ?? new RegExp(`^${key}:\\s*(.+)$`, 'm').exec(frontmatter);
  return match ? match[1].trim() : '';
}

function splitFrontmatter(text) {
  if (!text.startsWith('---')) return '';
  const end = text.indexOf('\n---', 3);
  if (end === -1) return '';
  return text.slice(3, end);
}

async function* walkFiles(dir, predicate) {
  const entries = await readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* walkFiles(full, predicate);
    else if (predicate(entry.name, full)) yield full;
  }
}

async function englishSourceStrings() {
  const titles = new Set();
  const descriptions = new Set();
  const collections = [
    { dir: path.join(contentRoot, 'docs', 'en'), englishRoot: true },
    { dir: path.join(contentRoot, 'tutorials'), englishRoot: false },
    { dir: path.join(contentRoot, 'blog'), englishRoot: false },
    { dir: path.join(contentRoot, 'showcases'), englishRoot: false },
  ];
  for (const collection of collections) {
    try {
      await stat(collection.dir);
    } catch {
      continue;
    }
    for await (const file of walkFiles(collection.dir, (name) => /\.mdx?$/.test(name))) {
      const rel = path.relative(collection.dir, file).split(path.sep);
      if (!collection.englishRoot && LOCALE_DIRS.has(rel[0])) continue;
      const frontmatter = splitFrontmatter(await readFile(file, 'utf8'));
      const title = yamlString(frontmatter, 'title');
      const description = yamlString(frontmatter, 'description');
      if (title) titles.add(fold(title));
      if (description) descriptions.add(fold(description));
    }
  }
  for (const label of ENGLISH_UI) titles.add(label);
  for (const label of ENGLISH_UI) descriptions.add(label);
  return { titles, descriptions };
}

async function localizedFrontmatterRows() {
  const rows = [];
  const collections = [
    { dir: path.join(contentRoot, 'docs'), englishRoot: true },
    { dir: path.join(contentRoot, 'tutorials'), englishRoot: false },
    { dir: path.join(contentRoot, 'blog'), englishRoot: false },
    { dir: path.join(contentRoot, 'showcases'), englishRoot: false },
  ];
  for (const collection of collections) {
    try {
      await stat(collection.dir);
    } catch {
      continue;
    }
    for await (const file of walkFiles(collection.dir, (name) => /\.mdx?$/.test(name))) {
      const rel = path.relative(collection.dir, file).split(path.sep);
      if (!LOCALES.has(rel[0])) continue;
      const frontmatter = splitFrontmatter(await readFile(file, 'utf8'));
      rows.push({
        file: path.relative(website, file),
        locale: rel[0],
        title: yamlString(frontmatter, 'title'),
        description: yamlString(frontmatter, 'description'),
      });
    }
  }
  return rows;
}

async function* walk(dir) {
  const entries = await readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.name === 'pagefind') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(full);
    else if (entry.name.endsWith('.html')) yield full;
  }
}

function webPath(file) {
  const rel = path.relative(distDir, file).split(path.sep).join('/');
  if (rel === 'index.html') return '/';
  if (rel.endsWith('/index.html')) return `/${rel.slice(0, -'index.html'.length)}`;
  return null;
}

function leftoverEnglish(text, englishSet) {
  if (!text) return false;
  const folded = fold(text);
  const stem = fold(titleStem(text));
  if (sharedProper(text) || brandOnlyTitle(text)) return false;
  return englishSet.has(folded) || englishSet.has(stem);
}

function titleParts(title) {
  return titleStem(title).split(/\s+\|\s+/).map((part) => part.trim()).filter(Boolean);
}

/** pt and es use "tutorial" as their own word; other locales do not. */
function englishTutorialSuffix(title, locale) {
  if (locale === 'pt' || locale === 'es' || locale === 'en') return false;
  return /(?:^|\s)Tutorial$/i.test(titleStem(title));
}

function leftoverEnglishTitle(title, locale, englishTitles) {
  if (!title) return false;
  if (englishTutorialSuffix(title, locale)) return true;
  if (leftoverEnglish(title, englishTitles)) return true;
  return titleParts(title).some((part) => leftoverEnglish(part, englishTitles));
}

function runSelfTest(englishTitles, englishDescriptions) {
  const failures = [];
  const oldLesson = 'What is Epistemic Computing? | Dosagem de medicamentos com consciência da incerteza — Sounio';
  const oldSeries = 'はじめに Tutorial — Sounio';
  if (!leftoverEnglishTitle(oldLesson, 'pt', englishTitles)) {
    failures.push(`self-test: expected leftover English in ${JSON.stringify(oldLesson)}`);
  }
  if (!leftoverEnglishTitle(oldSeries, 'ja', englishTitles)) {
    failures.push(`self-test: expected leftover English Tutorial suffix in ${JSON.stringify(oldSeries)}`);
  }
  if (leftoverEnglishTitle('O que é computação epistêmica? | Dosagem de medicamentos com consciência da incerteza — Sounio', 'pt', englishTitles)) {
    failures.push('self-test: translated Portuguese lesson title was flagged');
  }
  if (leftoverEnglishTitle('Primeiros passos: tutorial Sounio — Sounio', 'pt', englishTitles)) {
    failures.push('self-test: Portuguese "tutorial" was treated as an English suffix');
  }
  if (englishTutorialSuffix('Tutorial de dosagem com incerteza — Sounio', 'pt')) {
    failures.push('self-test: Portuguese titles may start with Tutorial');
  }
  if (!leftoverEnglish('Exhaustive pattern matching with match expressions, guards, and nested patterns.', englishDescriptions)) {
    failures.push('self-test: expected the English pattern-matching description to count as leftover English');
  }
  if (leftoverEnglish('Pattern matching exhaustivo con expresiones match, guards y patrones anidados.', englishDescriptions)) {
    failures.push('self-test: Spanish pattern-matching description was flagged');
  }
  if (failures.length > 0) {
    for (const failure of failures) console.error(`i18n-meta: ${failure}`);
    process.exit(1);
  }
}

const errors = [];
let checked = 0;

try {
  await stat(distDir);
} catch {
  console.error('i18n-meta: dist/ is missing. Run the website build first.');
  process.exit(1);
}

const englishSource = await englishSourceStrings();
runSelfTest(englishSource.titles, englishSource.descriptions);

for await (const file of walk(distDir)) {
  const pathname = webPath(file);
  if (!pathname) continue;
  const locale = localeFromPath(pathname);
  if (!LOCALES.has(locale)) continue;
  if (!isIndexableUrl(pathname)) continue;
  const bare = barePath(pathname);
  const englishFile = bare === '/'
    ? path.join(distDir, 'index.html')
    : path.join(distDir, ...bare.split('/').filter(Boolean), 'index.html');
  let localizedHtml;
  let englishHtml;
  try {
    localizedHtml = await readFile(file, 'utf8');
    englishHtml = await readFile(englishFile, 'utf8');
  } catch {
    errors.push(`${pathname}: missing English HTML at ${path.relative(website, englishFile)}`);
    continue;
  }
  checked += 1;
  const title = titleOf(localizedHtml);
  const description = descriptionOf(localizedHtml);
  const h1 = h1Of(localizedHtml);
  const englishTitle = titleOf(englishHtml);
  const englishDescription = descriptionOf(englishHtml);
  const englishH1 = h1Of(englishHtml);

  if (
    title === englishTitle
    && !brandOnlyTitle(title)
    && !sharedProper(title)
    && !allowed(locale, bare, 'title')
  ) {
    errors.push(`${pathname}: <title> is byte-identical to English: ${JSON.stringify(title)}`);
  }
  if (
    description
    && description === englishDescription
    && !allowed(locale, bare, 'description')
  ) {
    errors.push(`${pathname}: meta description is byte-identical to English: ${JSON.stringify(description)}`);
  }
  if (
    h1
    && h1 === englishH1
    && !sharedProper(h1)
    && !allowed(locale, bare, 'h1')
  ) {
    errors.push(`${pathname}: H1 is byte-identical to English: ${JSON.stringify(h1)}`);
  }
  if (leftoverEnglishTitle(title, locale, englishSource.titles) && !allowed(locale, bare, 'title')) {
    errors.push(`${pathname}: <title> is still the English string: ${JSON.stringify(title)}`);
  }
  if (description && leftoverEnglish(description, englishSource.descriptions) && !allowed(locale, bare, 'description')) {
    errors.push(`${pathname}: meta description is still the English string: ${JSON.stringify(description)}`);
  }
  if (h1 && leftoverEnglish(h1, englishSource.titles) && !allowed(locale, bare, 'h1')) {
    errors.push(`${pathname}: H1 is still the English string: ${JSON.stringify(h1)}`);
  }
  if (bare.startsWith('/learn/')) {
    const lede = ledeOf(localizedHtml);
    if (lede && leftoverEnglish(lede, englishSource.descriptions) && !allowed(locale, bare, 'description')) {
      errors.push(`${pathname}: visible lede is still the English string: ${JSON.stringify(lede)}`);
    }
  }
}

for (const row of await localizedFrontmatterRows()) {
  if (row.title && leftoverEnglish(row.title, englishSource.titles)) {
    errors.push(`${row.file}: frontmatter title is still the English string: ${JSON.stringify(row.title)}`);
  }
  if (row.description && leftoverEnglish(row.description, englishSource.descriptions)) {
    errors.push(`${row.file}: frontmatter description is still the English string: ${JSON.stringify(row.description)}`);
  }
}

if (checked === 0) errors.push('i18n-meta: no indexable localized pages were checked');

if (errors.length > 0) {
  for (const error of errors) console.error(`i18n-meta: ${error}`);
  console.error(`i18n-meta: ${errors.length} failure(s) across ${checked} indexable localized pages`);
  process.exit(1);
}

console.log(`i18n-meta: ${checked} indexable localized pages have a title, description, and H1 distinct from English`);
