/**
 * Localized search snippets must not repeat the English page.
 *
 *   node scripts/check-i18n-meta.mjs
 *
 * Reads website/dist after `npm run build`. For every indexable page in
 * el, pt, es, ja, zh, zh-hk (the hreflang alternates), the <title> and the
 * meta description must not be byte-identical to the English counterpart.
 * Noindex stubs are not alternates and are not checked.
 *
 * Allowlist: ALLOW_IDENTICAL, keyed by `${locale}:${barePath}`, value
 * `title`, `description`, or `both`. A title that is only the product name
 * `Sounio`, with or without the ` — Sounio` suffix, is allowed without an
 * entry. Anything else that still matches English fails the build.
 */
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { chdir } from 'node:process';
import { fileURLToPath } from 'node:url';

const website = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
chdir(website);

const { barePath, isIndexableUrl, localeFromPath } = await import('../src/lib/seo-locales.mjs');

const distDir = path.join(website, 'dist');
const LOCALES = new Set(['el', 'pt', 'es', 'ja', 'zh', 'zh-hk']);

/**
 * Intentional copies of the English string.
 * @type {Map<string, 'title' | 'description' | 'both'>}
 */
const ALLOW_IDENTICAL = new Map([
  // Brand-only titles are allowed by brandOnlyTitle() and do not need a row.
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

function brandOnlyTitle(title) {
  const stem = title.replace(/\s+—\s+Sounio$/, '').trim();
  return stem === 'Sounio';
}

function allowed(locale, bare, field) {
  const mode = ALLOW_IDENTICAL.get(`${locale}:${bare}`);
  return mode === 'both' || mode === field;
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

const errors = [];
let checked = 0;

try {
  await stat(distDir);
} catch {
  console.error('i18n-meta: dist/ is missing. Run the website build first.');
  process.exit(1);
}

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
  const englishTitle = titleOf(englishHtml);
  const englishDescription = descriptionOf(englishHtml);
  if (title === englishTitle && !brandOnlyTitle(title) && !allowed(locale, bare, 'title')) {
    errors.push(`${pathname}: <title> is byte-identical to English: ${JSON.stringify(title)}`);
  }
  if (description && description === englishDescription && !allowed(locale, bare, 'description')) {
    errors.push(`${pathname}: meta description is byte-identical to English: ${JSON.stringify(description)}`);
  }
}

if (checked === 0) errors.push('i18n-meta: no indexable localized pages were checked');

if (errors.length > 0) {
  for (const error of errors) console.error(`i18n-meta: ${error}`);
  console.error(`i18n-meta: ${errors.length} failure(s) across ${checked} indexable localized pages`);
  process.exit(1);
}

console.log(`i18n-meta: ${checked} indexable localized pages have a title and description distinct from English`);
