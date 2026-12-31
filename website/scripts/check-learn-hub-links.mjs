/**
 * The /learn/ hub must expose every child page as its own anchor.
 *
 * A crawler that only reads /learn/ cannot discover /learn/compiler/effect-system/
 * when that title is plain list text inside one card-sized link.
 *
 * Runs against website/dist after `npm run build`:
 *   node scripts/check-learn-hub-links.mjs
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const websiteRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const distDir = path.join(websiteRoot, 'dist');
const LOCALES = ['en', 'pt', 'el', 'zh', 'zh-hk', 'ja', 'es'];

function hrefFor(slug, locale) {
  const bare = `/learn/${slug}/`;
  return locale === 'en' ? bare : `/${locale}${bare}`;
}

/** Mirrors extraHref() in src/pages/learn/index.astro. */
function extraHref(href, locale) {
  if (locale === 'ja' && href === '/learn/epistemic/expanded-uncertainty/') {
    return hrefFor('epistemic/expanded-uncertainty', locale);
  }
  return href;
}

function hubSections(source) {
  const sections = [];
  const re = /heroSlug:\s*'([^']+)'([\s\S]*?)slugs:\s*\[([^\]]*)\]/g;
  let match;
  while ((match = re.exec(source)) !== null) {
    const slugs = [...match[3].matchAll(/'([^']+)'/g)].map((item) => item[1]);
    if (slugs.length === 0) throw new Error(`docs-navigation section ${match[1]} has no slugs`);
    sections.push({ hero: match[1], children: slugs.slice(1) });
  }
  if (sections.length === 0) throw new Error('docs-navigation.ts: no learn sections parsed');
  return sections;
}

function extraHrefs(source) {
  const hrefs = [];
  for (const block of source.matchAll(/extra:\s*\[([\s\S]*?)\]\s*,/g)) {
    hrefs.push(...[...block[1].matchAll(/href:\s*'([^']+)'/g)].map((item) => item[1]));
  }
  return hrefs;
}

function expectedCardHrefs(sections, extras, locale) {
  const hrefs = [];
  for (const section of sections) {
    hrefs.push(hrefFor(section.hero, locale));
    for (const slug of section.children) hrefs.push(hrefFor(slug, locale));
  }
  for (const href of extras) hrefs.push(extraHref(href, locale));
  return hrefs;
}

/**
 * Raw markup, not the HTML parser: a parser would close the outer anchor and hide the nest.
 * Comments and raw text elements are skipped by the tag walk. Nothing is rewritten.
 */
export function nestedAnchorTags(html) {
  const re = /<!--[\s\S]*?-->|<\/?([A-Za-z][\w:-]*)\b[^>]*>/g;
  let inRaw = null;
  let depth = 0;
  const nested = [];
  let match;
  while ((match = re.exec(html)) !== null) {
    const tag = match[0];
    if (tag.startsWith('<!--')) continue;
    const name = match[1].toLowerCase();
    const closing = tag.startsWith('</');
    if (inRaw) {
      if (closing && name === inRaw) inRaw = null;
      continue;
    }
    if (!closing && (name === 'script' || name === 'style')) {
      inRaw = name;
      continue;
    }
    if (name !== 'a') continue;
    if (closing) {
      depth = Math.max(0, depth - 1);
      continue;
    }
    if (depth > 0) nested.push(tag);
    depth += 1;
  }
  return nested;
}

function learnGridHtml(html) {
  const openRe = /<div\b[^>]*class="[^"]*\blearn-grid\b[^"]*"[^>]*>/i;
  const open = openRe.exec(html);
  if (!open) return null;
  let depth = 1;
  const tagRe = /<\/?div\b[^>]*>/gi;
  tagRe.lastIndex = open.index + open[0].length;
  let match;
  while ((match = tagRe.exec(html)) !== null) {
    if (match[0].startsWith('</')) depth -= 1;
    else depth += 1;
    if (depth === 0) return html.slice(open.index + open[0].length, match.index);
  }
  return null;
}

function assertDetector() {
  const nested = nestedAnchorTags('<div><a href="/a"><span><a href="/b">x</a></span></a></div>');
  if (nested.length !== 1 || !nested[0].includes('/b')) {
    throw new Error(`nested-anchor detector missed a child anchor: ${JSON.stringify(nested)}`);
  }
  const clean = nestedAnchorTags('<article><h2><a href="/a">A</a></h2><ul><li><a href="/b">B</a></li></ul></article>');
  if (clean.length !== 0) throw new Error(`nested-anchor detector flagged a flat card: ${JSON.stringify(clean)}`);
  const commented = nestedAnchorTags('<!-- <a href="/a"><a href="/b"> --> <a href="/c">C</a>');
  if (commented.length !== 0) throw new Error('nested-anchor detector read an HTML comment as markup');
  const inScript = nestedAnchorTags('<script>var s = "<a href=\\"/nested\\">";</script ><a href="/ok">ok</a>');
  if (inScript.length !== 0) throw new Error(`nested-anchor detector read an anchor inside a script: ${JSON.stringify(inScript)}`);
}

function hubFile(locale) {
  return locale === 'en'
    ? path.join(distDir, 'learn/index.html')
    : path.join(distDir, locale, 'learn/index.html');
}

assertDetector();

const navSource = await readFile(path.join(websiteRoot, 'src/lib/docs-navigation.ts'), 'utf8');
const sections = hubSections(navSource);
const extras = extraHrefs(navSource);
const childSlugs = sections.flatMap((section) => section.children);
if (!childSlugs.includes('compiler/effect-system')) {
  throw new Error('docs-navigation.ts no longer lists compiler/effect-system as a child slug');
}
if (!childSlugs.includes('examples') && !sections.some((section) => section.hero === 'examples')) {
  throw new Error('docs-navigation.ts no longer lists examples');
}

const errors = [];
for (const locale of LOCALES) {
  const file = hubFile(locale);
  let html;
  try {
    html = await readFile(file, 'utf8');
  } catch {
    errors.push(`${locale}: missing ${path.relative(websiteRoot, file)}`);
    continue;
  }
  const nested = nestedAnchorTags(html);
  if (nested.length > 0) {
    errors.push(`${locale}: nested <a> (${nested.length}): ${nested.slice(0, 4).join(' | ')}`);
  }
  const grid = learnGridHtml(html);
  if (grid == null) {
    errors.push(`${locale}: learn-grid missing`);
    continue;
  }
  if (nestedAnchorTags(grid).length > 0) errors.push(`${locale}: nested <a> inside learn-grid`);
  for (const href of expectedCardHrefs(sections, extras, locale)) {
    const needle = `<a href="${href}">`;
    if (!grid.includes(needle)) errors.push(`${locale}: learn-grid missing ${needle}`);
  }
  const tutorialsHref = locale === 'en' ? '/tutorials/' : `/${locale}/tutorials/`;
  const tutorialsNeedle = `<a href="${tutorialsHref}">`;
  if (!html.includes(tutorialsNeedle)) {
    errors.push(`${locale}: learn hub missing ${tutorialsNeedle}`);
  }
}

const english = errors.some((error) => error.startsWith('en:'))
  ? ''
  : await readFile(hubFile('en'), 'utf8');
if (english && !english.includes('<a href="/learn/compiler/effect-system/">')) {
  errors.push('en: built /learn/index.html missing <a href="/learn/compiler/effect-system/">');
}
if (english && !english.includes('/learn/examples/')) {
  errors.push('en: built /learn/index.html missing /learn/examples/');
}

if (errors.length > 0) {
  console.error(`learn hub links failed (${errors.length}):`);
  for (const error of errors) console.error(`- ${error}`);
  process.exit(1);
}

const englishHrefs = expectedCardHrefs(sections, extras, 'en');
console.log(`learn hub links: ${LOCALES.length} locales, ${englishHrefs.length} card anchors, no nested <a>`);
