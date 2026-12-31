/**
 * English search-appearance gate.
 *
 * An indexable English page fails when its <title> is outside 30–60
 * characters or its meta description is outside 70–160. A non-indexable
 * English page still only warns when the title is longer than 60 or the
 * description is longer than 155. Non-English pages are not length-checked.
 * Pages listed in src/lib/search-appearance.mjs must match that copy.
 * A non-Latin-script localized page (zh, ja, zh-hk, el) fails when its
 * <title> or <meta name="description"> includes the Latin phrase
 * "effect system" (case-insensitive).
 * Every built page must have one H1. Learn pages must carry TechArticle
 * and a BreadcrumbList taken from the visible breadcrumb. SoftwareApplication
 * stays on the home page. SoftwareSourceCode is on the home page and
 * /learn/getting-started/. /language/ carries one ComputerLanguage. Its
 * sameAs keeps the former-release URL. alternateName is not the former name.
 * /learn/ and
 * /learn/getting-started/ show the research-language status line.
 * Every built page, other than a redirect stub, has an <a href> to the
 * indexable install URL outside any <astro-island>, with the locale's
 * nav_install label. Every /learn page also has the install CTA
 * (data-learn-install) linking to that URL and to getting-started.
 */
import assert from 'node:assert/strict';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { chdir } from 'node:process';
import { fileURLToPath } from 'node:url';
import { parse } from 'parse5';
import { CHINESE_SEARCH, EFFECT_CHECKER_PAGE, EFFECTS_PAGE, ENGLISH_SEARCH, SELF_HOSTED_PAGE, SPANISH_SEARCH, UNITS_PAGE } from '../src/lib/search-appearance.mjs';
import { EFFECTS_FAQ } from '../src/lib/effect-system-page.mjs';
import { UNCERTAINTY_EN, UNCERTAINTY_PT } from '../src/lib/uncertainty-page.mjs';
import { EFFECT_CHECKER_ALGEBRAIC_FAQ, algebraicFaqFor } from '../src/lib/effect-system-page.mjs';
import { rehypeDemoteH1 } from '../src/lib/rehype-demote-h1.mjs';
import { isoDateOrNothing, CODE_REPOSITORY, COMPUTER_LANGUAGE_ID, COMPUTER_LANGUAGE_URL, FORMER_LANGUAGE_NAME, FORMER_RELEASE_URL, PERSON_ID, computerLanguage } from '../src/lib/structured-data.mjs';
import { lastmodForPathname } from '../src/lib/sitemap-lastmod.mjs';

// seo-locales resolves content from cwd. Astro and `npm --prefix website`
// already start there. This command is also run from the repo root.
const website = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
chdir(website);
const { barePath, localeFromPath, isRedirectPath, absoluteUrl, htmlLang, canonicalPathname, isIndexableUrl, indexableLocalePath } = await import('../src/lib/seo-locales.mjs');

const dist = path.join(website, 'dist');
const TITLE_MIN = 30;
const TITLE_MAX = 60;
const DESCRIPTION_MIN = 70;
const DESCRIPTION_MAX = 160;
const DESCRIPTION_WARN_MAX = 155;

function englishSnippetErrors(title, description) {
  const found = [];
  if (title.length < TITLE_MIN || title.length > TITLE_MAX) {
    found.push(`title ${title.length} outside ${TITLE_MIN}\u2013${TITLE_MAX}: ${title}`);
  }
  if (description.length < DESCRIPTION_MIN || description.length > DESCRIPTION_MAX) {
    found.push(`description ${description.length} outside ${DESCRIPTION_MIN}\u2013${DESCRIPTION_MAX}`);
  }
  return found;
}

function decodeEntity(entity) {
  if (entity === '&amp;') return '&';
  if (entity === '&lt;') return '<';
  if (entity === '&gt;') return '>';
  if (entity === '&quot;') return '"';
  if (entity === '&#39;' || entity === '&apos;') return "'";
  return entity;
}

// One pass. Decoding `&amp;` in a separate earlier replace would turn
// `&amp;lt;` into `&lt;` and then into `<`.
function decode(text) {
  return text.replace(/&(?:amp|lt|gt|quot|#39|apos);/g, decodeEntity);
}

function webPath(relFile) {
  const clean = relFile.split(path.sep).join('/');
  if (clean === 'index.html') return '/';
  if (clean.endsWith('/index.html')) return `/${clean.slice(0, -'index.html'.length)}`;
  if (clean.endsWith('.html')) return `/${clean.slice(0, -'.html'.length)}`;
  return null;
}

async function* walk(dir) {
  const entries = await readdir(dir);
  for (const entry of entries) {
    if (entry === 'pagefind') continue;
    const full = path.join(dir, entry);
    const info = await stat(full);
    if (info.isDirectory()) yield* walk(full);
    else yield full;
  }
}

function jsonLd(html) {
  const blocks = [];
  for (const match of html.matchAll(/<script\b[^>]*type="application\/ld\+json"[^>]*>([\s\S]*?)<\/script>/gi)) {
    blocks.push(JSON.parse(match[1]));
  }
  return blocks;
}

function collectAlternateNames(value, found) {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (const item of value) collectAlternateNames(item, found);
    return;
  }
  const alt = value.alternateName;
  if (typeof alt === 'string') found.add(alt);
  else if (Array.isArray(alt)) {
    for (const item of alt) if (typeof item === 'string') found.add(item);
  }
  for (const child of Object.values(value)) collectAlternateNames(child, found);
}

const FORMER_NAME_NOTE = 'Sounio (formerly Demetrios). Sounio was previously released as Demetrios, the former name of this language.';
const FORMER_NAME_NOTE_PT = 'Sounio (anteriormente Demetrios). O Sounio foi lançado anteriormente como Demetrios, o nome anterior desta linguagem.';
const RESEARCH_STATUS = 'Status: Sounio 3.0 (pre-release). APIs may change; not recommended for production use.';
const COMPILER_VERSION = /v0\.80|v0\.99|v0\.100|v1\.0/;
const RESERVED_SCHEMA_IDS = new Set([
  'https://www.souniolang.org/about/#demetrios',
  'https://www.souniolang.org/about/#dionisio',
  'https://www.souniolang.org/pt/about/#webpage',
]);
const RESEARCH_STATUS_ROUTES = new Set(['/', '/learn/', '/learn/getting-started/']);

function collectTyped(value, type, found) {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (const item of value) collectTyped(item, type, found);
    return;
  }
  if (value['@type'] === type) found.push(value);
  for (const child of Object.values(value)) collectTyped(child, type, found);
}

function collectIds(value, found) {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (const item of value) collectIds(item, found);
    return;
  }
  if (typeof value['@id'] === 'string') found.push(value['@id']);
  for (const child of Object.values(value)) collectIds(child, found);
}

// HTML5 end tags may carry whitespace or ignored attributes before `>`,
// as in `</script >`. A regexp that requires a bare `</script>` leaves
// that element body in the visible text. parse5 follows the HTML parser.
function collectVisibleText(node, parts) {
  if (!node || typeof node !== 'object') return;
  const name = node.nodeName;
  if (name === 'script' || name === 'style') return;
  if (name === '#text') {
    parts.push(node.value);
    return;
  }
  const children = node.childNodes;
  if (children) {
    for (const child of children) collectVisibleText(child, parts);
  }
  if (node.content) collectVisibleText(node.content, parts);
}

function visibleProse(html) {
  const parts = [];
  collectVisibleText(parse(html), parts);
  return parts.join(' ').replace(/\s+/g, ' ');
}

function collectH2Texts(node, found) {
  if (!node || typeof node !== 'object') return;
  if (node.nodeName === 'h2') {
    const parts = [];
    collectVisibleText(node, parts);
    found.push(parts.join(' ').replace(/\s+/g, ' ').trim());
    return;
  }
  for (const child of node.childNodes ?? []) collectH2Texts(child, found);
  if (node.content) collectH2Texts(node.content, found);
}

function h2Texts(html) {
  const found = [];
  collectH2Texts(parse(html), found);
  return found;
}

function titleOf(html) {
  const match = html.match(/<title>([\s\S]*?)<\/title>/i);
  return match ? decode(match[1].trim()) : '';
}

function descriptionOf(html) {
  // Quoted attributes may contain `>` (Knowledge<T>). A scan that stops at
  // the first `>` would cut the description in the middle of the type.
  const start = html.search(/<meta\b[^>]*\bname="description"/i);
  if (start < 0) return '';
  const quoted = html.slice(start, start + 4000).match(/\bcontent="([^"]*)"/);
  return quoted ? decode(quoted[1]) : '';
}

function h1Texts(html) {
  return [...html.matchAll(/<h1\b[^>]*>([\s\S]*?)<\/h1>/gi)].map((match) =>
    decode(match[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim())
  );
}

function firstParagraphAfterH1(html) {
  const h1End = html.search(/<\/h1>/i);
  if (h1End < 0) return '';
  const match = html.slice(h1End).match(/<p\b[^>]*>([\s\S]*?)<\/p>/i);
  if (!match) return '';
  return decode(match[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
}

function elementText(node) {
  const parts = [];
  collectVisibleText(node, parts);
  return parts.join('').replace(/\s+/g, ' ').trim();
}

function gettingStartedHref(locale) {
  return locale === 'en' ? '/learn/getting-started/' : `/${locale}/learn/getting-started/`;
}

// Anchors and the learn CTA that are in the server HTML, not inside an island.
function staticLinkFacts(html) {
  const anchors = [];
  let cta = null;
  function walk(node) {
    if (!node || typeof node !== 'object') return;
    if (node.nodeName === 'astro-island') return;
    if (!cta && (node.attrs || []).some((item) => item.name === 'data-learn-install')) cta = node;
    if (node.nodeName === 'a') {
      const href = (node.attrs || []).find((item) => item.name === 'href')?.value ?? '';
      anchors.push({ href, text: elementText(node) });
      return;
    }
    for (const child of node.childNodes || []) walk(child);
    if (node.content) walk(node.content);
  }
  walk(parse(html));
  return { anchors, cta };
}

function installLinkErrors(route, html, label, expectedInstall) {
  const found = [];
  const { anchors, cta } = staticLinkFacts(html);
  if (!anchors.some((anchor) => anchor.href === expectedInstall && anchor.text === label)) {
    found.push(`${route}: missing server-rendered <a href="${expectedInstall}">${label}</a> outside astro-island`);
  }
  if (!barePath(route).startsWith('/learn/')) return found;
  if (!cta) {
    found.push(`${route}: learn page is missing the install CTA`);
    return found;
  }
  const links = anchorsIn(cta);
  if (!links.some((anchor) => anchor.href === expectedInstall)) {
    found.push(`${route}: learn install CTA does not link to ${expectedInstall}`);
  }
  const started = gettingStartedHref(localeFromPath(route));
  if (!links.some((anchor) => anchor.href === started)) {
    found.push(`${route}: learn install CTA is missing ${started}`);
  }
  return found;
}

function anchorsIn(node) {
  const found = [];
  function walk(current) {
    if (!current || typeof current !== 'object') return;
    if (current.nodeName === 'a') {
      const href = (current.attrs || []).find((item) => item.name === 'href')?.value ?? '';
      found.push({ href, text: elementText(current) });
    }
    for (const child of current.childNodes || []) walk(child);
  }
  walk(node);
  return found;
}

// First paragraph after the first h1, via the HTML parser.
// A tag-stripping regexp is not used: `<scr<script>ipt>` survives one pass.
function paragraphsAfterH1(html) {
  const found = [];
  let seenH1 = false;
  function walk(node) {
    if (!node || typeof node !== 'object') return;
    const name = node.nodeName;
    if (name === 'h1') seenH1 = true;
    else if (seenH1 && name === 'p') found.push(node);
    const children = node.childNodes;
    if (children) {
      for (const child of children) walk(child);
    }
    if (node.content) walk(node.content);
  }
  walk(parse(html));
  return found;
}

function firstParagraphAfterH1Node(html) {
  return paragraphsAfterH1(html)[0] ?? null;
}

function effectCheckerAnswerText() {
  const page = EFFECT_CHECKER_PAGE;
  return `${page.answerLead}${page.answerCode}${page.answerMid}${page.answerLink}${page.answerTail}`;
}

function effectCheckerCalloutText() {
  const page = EFFECT_CHECKER_PAGE;
  return `${page.calloutBefore}${page.calloutLink}${page.calloutAfter}`;
}

function firstParagraphTextAfterH1(html) {
  const paragraph = firstParagraphAfterH1Node(html);
  return paragraph ? elementText(paragraph) : '';
}

function effectGuideCalloutErrors(html) {
  const errors = [];
  const paragraphs = paragraphsAfterH1(html);
  const paragraph = paragraphs[0];
  if (!paragraph) {
    errors.push('first paragraph after H1 is missing');
    return errors;
  }
  if (elementText(paragraph) !== effectCheckerAnswerText()) {
    errors.push('first paragraph after H1 is not the effect-system answer');
  }
  const guide = anchorsIn(paragraph).find(
    (anchor) => anchor.href === EFFECT_CHECKER_PAGE.answerHref && anchor.text.includes('Effect system'),
  );
  if (!guide) errors.push('effect-system answer anchor is missing or points elsewhere');
  const callout = paragraphs.find((node) => elementText(node) === effectCheckerCalloutText());
  if (!callout) {
    errors.push('contributor callout is missing');
  } else {
    const invite = anchorsIn(callout).find(
      (anchor) => anchor.href === EFFECT_CHECKER_PAGE.calloutHref && anchor.text === EFFECT_CHECKER_PAGE.calloutLink,
    );
    if (!invite) errors.push('contributor callout anchor is missing or points elsewhere');
  }
  if (!paragraphs.some((node) => elementText(node) === EFFECT_CHECKER_PAGE.statusLine)) {
    errors.push('research-language status line is missing');
  }
  return errors;
}

function attr(tag, name) {
  return tag?.match(new RegExp(`${name}="([^"]*)"`))?.[1] ?? '';
}

function visibleCrumbs(html) {
  const nav = html.match(/<nav\b[^>]*aria-label="Breadcrumb"[^>]*>([\s\S]*?)<\/nav>/i);
  if (!nav) return null;
  return [...nav[1].matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/gi)]
    .map((match) => decode(match[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()))
    .filter((text) => text && text !== '/');
}

function selfTest() {
  const tree = {
    type: 'root',
    children: [
      { type: 'element', tagName: 'h1', children: [{ type: 'text', value: 'Title' }] },
      {
        type: 'element',
        tagName: 'pre',
        children: [{ type: 'element', tagName: 'span', children: [{ type: 'text', value: '# not a heading' }] }],
      },
    ],
  };
  rehypeDemoteH1()(tree);
  assert.equal(tree.children[0].tagName, 'h2');
  assert.equal(tree.children[1].children[0].tagName, 'span');
  assert.equal(isoDateOrNothing('unvalidated'), undefined);
  assert.equal(isoDateOrNothing('2026-10-27'), '2026-10-27');
  assert.equal(isoDateOrNothing('2026-02-31'), undefined);
  assert.equal(isoDateOrNothing('2026-10-27T12:00:00Z'), undefined);
  assert.equal(decode('Sounio&#39;s'), "Sounio's");
  assert.equal(decode('&amp;'), '&');
  assert.equal(decode('&lt;h1&gt;'), '<h1>');
  assert.equal(decode('&amp;lt;'), '&lt;');
  assert.equal(decode('&amp;amp;'), '&amp;');
  assert.equal(
    firstParagraphTextAfterH1('<h1>Title</h1><p>Start with the <a href="/learn/effects/">Effect System guide</a>. Done.</p>'),
    'Start with the Effect System guide. Done.',
  );
  const answerParagraph = `${EFFECT_CHECKER_PAGE.answerLead}<code>${EFFECT_CHECKER_PAGE.answerCode}</code>${EFFECT_CHECKER_PAGE.answerMid}<a href="${EFFECT_CHECKER_PAGE.answerHref}">${EFFECT_CHECKER_PAGE.answerLink}</a>${EFFECT_CHECKER_PAGE.answerTail}`;
  const calloutParagraph = `${EFFECT_CHECKER_PAGE.calloutBefore}<a href="${EFFECT_CHECKER_PAGE.calloutHref}">${EFFECT_CHECKER_PAGE.calloutLink}</a>${EFFECT_CHECKER_PAGE.calloutAfter}`;
  const statusParagraph = EFFECT_CHECKER_PAGE.statusLine;
  const goodOpening = `<h1>T</h1><p>${answerParagraph}</p><aside><p>${calloutParagraph}</p></aside><p>${statusParagraph}</p>`;
  assert.deepEqual(effectGuideCalloutErrors(goodOpening), []);
  const anchorElsewhere = `<h1>T</h1><p>${effectCheckerAnswerText()}</p><p><a href="${EFFECT_CHECKER_PAGE.answerHref}">${EFFECT_CHECKER_PAGE.answerLink}</a></p><p>${calloutParagraph}</p><p>${statusParagraph}</p>`;
  assert.equal(anchorElsewhere.includes(`href="${EFFECT_CHECKER_PAGE.answerHref}"`), true);
  assert.equal(
    effectGuideCalloutErrors(anchorElsewhere).some((error) => error.includes('anchor')),
    true,
  );
  const wrongAnswerHref = `<h1>T</h1><p>${EFFECT_CHECKER_PAGE.answerLead}<code>${EFFECT_CHECKER_PAGE.answerCode}</code>${EFFECT_CHECKER_PAGE.answerMid}<a href="/learn/compiler/effect-system/">${EFFECT_CHECKER_PAGE.answerLink}</a>${EFFECT_CHECKER_PAGE.answerTail}</p><p>${calloutParagraph}</p><p>${statusParagraph}</p>`;
  assert.equal(
    effectGuideCalloutErrors(wrongAnswerHref).some((error) => error.includes('anchor')),
    true,
  );

  const aboutSnippet = `<section><h1>About</h1><p>
        Sounio (formerly Demetrios). Sounio was previously released as Demetrios, the former name of this language.
      </p></section>`;
  assert.equal(visibleProse(aboutSnippet).includes(FORMER_NAME_NOTE), true);

  const closings = [
    '</script >',
    '</script\t>',
    '</script\n>',
    '</script foo="bar">',
    '</script\t\n bar>',
    '</SCRIPT >',
  ];
  for (const closing of closings) {
    const hidden = `<script>SECRET_TOKEN ${FORMER_NAME_NOTE}${closing}<p>visible only</p>`;
    const prose = visibleProse(hidden);
    assert.equal(prose.includes('SECRET_TOKEN'), false, closing);
    assert.equal(prose.includes(FORMER_NAME_NOTE), false, closing);
    assert.equal(prose.includes('visible only'), true, closing);
  }
  const styled = '<style>SECRET_STYLE</style ><p>visible only</p>';
  assert.equal(visibleProse(styled).includes('SECRET_STYLE'), false);
  assert.equal(visibleProse(styled).includes('visible only'), true);

  const languageNode = computerLanguage({ description: 'Authoritative tour of Sounio.' });
  assert.equal(languageNode['@type'], 'ComputerLanguage');
  assert.equal(languageNode['@id'], COMPUTER_LANGUAGE_ID);
  assert.equal(languageNode.name, 'Sounio');
  assert.equal('alternateName' in languageNode, false);
  assert.equal(languageNode.url, COMPUTER_LANGUAGE_URL);
  assert.deepEqual(languageNode.sameAs, [FORMER_RELEASE_URL]);
  assert.equal('softwareVersion' in languageNode, false);
  assert.equal(COMPILER_VERSION.test(JSON.stringify(languageNode)), false);
  assert.equal(COMPILER_VERSION.test(RESEARCH_STATUS), false);
  assert.equal(indexableLocalePath('/install/', 'en'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'pt'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'el'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'zh'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'ja'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'es'), '/install/');
  assert.equal(indexableLocalePath('/install/', 'zh-hk'), '/install/');
  assert.equal(isIndexableUrl('/install/'), true);
  assert.equal(isIndexableUrl('/pt/install/'), false);
  const islandOnly = '<main><astro-island><a href="/install/">Install</a></astro-island></main>';
  assert.equal(installLinkErrors('/', islandOnly, 'Install', '/install/').some((error) => error.includes('astro-island')), true);
  const header = '<header><a href="/install/">Install</a></header><astro-island><a href="/other/">Install</a></astro-island>';
  assert.deepEqual(installLinkErrors('/language/', header, 'Install', '/install/'), []);
  const learn = `${header}<nav data-learn-install><a href="/install/">Install Sounio</a><a href="/learn/getting-started/">Getting Started</a></nav>`;
  assert.deepEqual(installLinkErrors('/learn/effects/', learn, 'Install', '/install/'), []);
  const learnIsland = '<header><a href="/install/">Install</a></header><astro-island><nav data-learn-install><a href="/install/">Install Sounio</a><a href="/learn/getting-started/">Getting Started</a></nav></astro-island>';
  assert.equal(installLinkErrors('/learn/', learnIsland, 'Install', '/install/').some((error) => error.includes('CTA')), true);
  const ptLearn = '<a href="/install/" hreflang="en">Instalar</a><nav data-learn-install><a href="/install/">Instalar Sounio</a><a href="/pt/learn/getting-started/">Primeiros passos</a></nav>';
  assert.deepEqual(installLinkErrors('/pt/learn/', ptLearn, 'Instalar', '/install/'), []);
  const ptWrong = '<a href="/pt/install/">Instalar</a><nav data-learn-install><a href="/pt/install/">Instalar Sounio</a><a href="/pt/learn/getting-started/">Primeiros passos</a></nav>';
  assert.equal(installLinkErrors('/pt/learn/', ptWrong, 'Instalar', '/install/').some((error) => error.includes('/install/')), true);
  assert.equal(descriptionOf('<meta name="description" content="Knowledge&lt;T&gt; stays quoted.">'), 'Knowledge<T> stays quoted.');
  assert.equal(descriptionOf('<meta name="description" content="Knowledge<T> stays quoted.">'), 'Knowledge<T> stays quoted.');
  assert.equal(RESERVED_SCHEMA_IDS.has(COMPUTER_LANGUAGE_ID), false);
  const aligned = 'Uncertainty propagation types in the Sounio language';
  assert.equal(aligned.length >= 50 && aligned.length <= 60, true);
  assert.equal(ENGLISH_SEARCH['/learn/epistemic/'].title, aligned);
  const ioDescription = 'Console and filesystem I/O, tracked with the IO effect. Console output in public examples belongs under with IO.';
  assert.deepEqual(
    englishSnippetErrors('IO \u2014 Sounio', ioDescription),
    ['title 11 outside 30\u201360: IO \u2014 Sounio'],
  );
  assert.deepEqual(englishSnippetErrors('Sounio IO effect: console and filesystem I/O', 'x'.repeat(80)), []);
  assert.equal(englishSnippetErrors('Sounio IO effect: console and filesystem I/O', 'x'.repeat(69)).some((error) => error.startsWith('description')), true);
}

function uncertaintyAppearanceErrors(route, html, blocks, page) {
  const found = [];
  const headings = h1Texts(html);
  if (headings[0] !== page.h1) {
    found.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected ${JSON.stringify(page.h1)}`);
  }
  if (titleOf(html) !== page.documentTitle) {
    found.push(`${route}: title is ${JSON.stringify(titleOf(html))}`);
  }
  if (descriptionOf(html) !== page.description) {
    found.push(`${route}: description does not match the uncertainty copy`);
  }
  const lede = firstParagraphAfterH1(html);
  if (lede !== page.lede) found.push(`${route}: first paragraph after H1 does not match the answer`);
  for (const token of ['Measurements.jl', 'uncertainties', 'Knowledge']) {
    if (!lede.includes(token)) found.push(`${route}: answer-first paragraph missing ${token}`);
  }
  const visible = visibleProse(html);
  if (!visible.includes(page.statusLine)) found.push(`${route}: research-language status line is missing`);
  if (visible.includes('(eventually)') || visible.includes('eventually propagates')) {
    found.push(`${route}: stale "(eventually) propagates" wording is still visible`);
  }
  const versionHit = html.match(/v0\.80|v0\.99|v0\.100|v1\.0/);
  if (versionHit) found.push(`${route}: compiler version ${versionHit[0]} appears in the HTML`);
  if (/\bphysician\b|\bPhD\b|\bDr\.|\bMD\b|honorificPrefix/.test(html)) {
    found.push(`${route}: forbidden credential or honorificPrefix in the HTML`);
  }
  if (/faster than|more accurate than/i.test(visible)) {
    found.push(`${route}: performance or accuracy comparison is present`);
  }
  if (!html.includes('v_ind=0.050000') || !html.includes('v_cor=0.090000')) {
    found.push(`${route}: Madaros excerpt output is missing`);
  }
  const article = blocks.find((block) => block['@type'] === 'TechArticle');
  if (article?.headline !== page.h1) found.push(`${route}: TechArticle headline`);
  if (article?.description !== page.description) found.push(`${route}: TechArticle description`);
  if ('softwareVersion' in (article ?? {})) found.push(`${route}: softwareVersion on TechArticle`);
  if (JSON.stringify(article?.author) !== JSON.stringify(page.author)) {
    found.push(`${route}: TechArticle author ${JSON.stringify(article?.author)}`);
  }
  if (article?.author && ('honorificPrefix' in article.author || 'honorificSuffix' in article.author)) {
    found.push(`${route}: TechArticle author carries an honorific`);
  }
  if (JSON.stringify(article?.about) !== JSON.stringify(page.about)) {
    found.push(`${route}: TechArticle about ${JSON.stringify(article?.about)}`);
  }
  if (JSON.stringify(article?.isPartOf) !== JSON.stringify(page.isPartOf)) {
    found.push(`${route}: TechArticle isPartOf`);
  }
  if (article?.proficiencyLevel !== page.proficiencyLevel) found.push(`${route}: TechArticle proficiencyLevel`);
  if (JSON.stringify(article?.dependencies) !== '[]') found.push(`${route}: TechArticle dependencies`);
  if (JSON.stringify(article?.citation) !== JSON.stringify(page.citation)) {
    found.push(`${route}: TechArticle citation ${JSON.stringify(article?.citation)}`);
  }
  const faq = blocks.find((block) => block['@type'] === 'FAQPage');
  if (!faq) found.push(`${route}: FAQPage missing`);
  const entities = faq?.mainEntity ?? [];
  if (entities.length !== page.faq.length) found.push(`${route}: FAQPage has ${entities.length} questions`);
  page.faq.forEach((item, index) => {
    const entity = entities[index];
    if (entity?.name !== item.question || entity?.acceptedAnswer?.text !== item.answer) {
      found.push(`${route}: FAQPage item ${index} does not match the source strings`);
    }
    if (!visible.includes(item.question) || !visible.includes(item.answer)) {
      found.push(`${route}: FAQ item ${index} is not visible`);
    }
  });
  const names = blocks.find((block) => block['@type'] === 'BreadcrumbList')?.itemListElement?.map((item) => item.name) ?? [];
  if (names.join('\n') !== page.crumbs.join('\n')) {
    found.push(`${route}: BreadcrumbList is ${names.join(' / ')}`);
  }
  for (const rel of [
    'tests/run-pass/madaros_gum_fo_correlate.sio',
    'tests/run-pass/gum_correlated.sio',
    'tests/run-pass/madaros_gum_correlate_negative_rho.sio',
    'tests/run-pass/madaros_gum_correlate_is_per_function.sio',
    'tests/run-pass/correlate_rho_from_measurements.sio',
    'docs/compiler/KNOWN_LIMITATIONS.md',
  ]) {
    if (!html.includes(rel)) found.push(`${route}: missing source path ${rel}`);
  }
  return found;
}

selfTest();

let distStat;
try {
  distStat = await stat(dist);
} catch {
  distStat = null;
}
if (!distStat?.isDirectory()) {
  console.error('search-appearance: dist/ is missing. Run the website build first.');
  process.exit(1);
}

const EFFECT_SYSTEM_LOCALES = ['pt', 'el', 'zh', 'ja', 'es', 'zh-hk'];
const NON_LATIN_SCRIPT_LOCALES = new Set(['zh', 'ja', 'zh-hk', 'el']);

// The sentence each locale used when handlers were still described as absent.
const STALE_EFFECT_SYSTEM_CLAIMS = {
  el: ['η υποστήριξη εκτέλεσης παραμένει άνιση'],
  es: ['el soporte de ejecución sigue siendo desigual'],
  pt: ['o suporte de execução ainda é irregular'],
  ja: ['実行サポートはまだ一様ではありません'],
  zh: ['目前没有 handler 后端', '视为不受支持的控制流'],
  'zh-hk': ['不是每条路径都应该在已检查的公共产物中呈现为同样验证过的'],
};

async function effectSystemLocaleSourceErrors() {
  const found = [];
  for (const locale of EFFECT_SYSTEM_LOCALES) {
    const rel = `src/content/docs/${locale}/compiler/effect-system.mdx`;
    let text;
    try {
      text = await readFile(path.join(website, rel), 'utf8');
    } catch {
      found.push(`${rel}: missing locale effect-system page`);
      continue;
    }
    const faq = algebraicFaqFor(locale);
    if (!text.includes(`\n## ${faq.question}\n`)) {
      found.push(`${rel}: H2 is not the algebraic-effects question`);
    }
    if (!text.includes('EffectCheckerAlgebraicAnswer')) {
      found.push(`${rel}: algebraic-effects answer component is missing`);
    }
    if (text.includes('no handler backend')) {
      found.push(`${rel}: stale "no handler backend" sentence is back`);
    }
    for (const stale of STALE_EFFECT_SYSTEM_CLAIMS[locale] ?? []) {
      if (text.includes(stale)) found.push(`${rel}: stale handler claim is back`);
    }
    if (/\b(only|first|unique)\b/i.test(text)) {
      found.push(`${rel}: uses only/first/unique`);
    }
  }
  return found;
}

function localizedEffectCheckerErrors(route, html, blocks, locale) {
  const found = [];
  const faq = algebraicFaqFor(locale);
  if (!h2Texts(html).includes(faq.question)) {
    found.push(`${route}: H2 ${JSON.stringify(faq.question)} is missing`);
  }
  const visible = visibleProse(html);
  if (!visible.includes(faq.answer)) {
    found.push(`${route}: algebraic-effects answer is not visible`);
  }
  if (visible.includes('no handler backend')) {
    found.push(`${route}: stale "no handler backend" sentence is back`);
  }
  for (const stale of STALE_EFFECT_SYSTEM_CLAIMS[locale] ?? []) {
    if (visible.includes(stale)) found.push(`${route}: stale handler claim is back`);
  }
  const checkerFaqBlocks = blocks.filter((block) => block['@type'] === 'FAQPage');
  if (checkerFaqBlocks.length !== 1) {
    found.push(`${route}: expected one FAQPage, found ${checkerFaqBlocks.length}`);
  } else {
    const entities = checkerFaqBlocks[0].mainEntity ?? [];
    const entity = entities[0];
    if (
      entities.length !== 1
      || entity?.name !== faq.question
      || entity?.acceptedAnswer?.text !== faq.answer
    ) {
      found.push(`${route}: FAQPage does not match the visible algebraic-effects text`);
    }
  }
  return found;
}

const warnings = [];
const errors = [];
let pages = 0;
let englishPages = 0;
errors.push(...await effectSystemLocaleSourceErrors());

const i18nDir = path.join(website, 'src/i18n');
const i18nFiles = (await readdir(i18nDir)).filter((name) => name.endsWith('.json'));
const navInstallLabel = new Map();
if (i18nFiles.length === 0) errors.push('i18n: no locale files');
for (const file of i18nFiles) {
  const data = JSON.parse(await readFile(path.join(i18nDir, file), 'utf8'));
  const localeName = file.replace(/\.json$/, '');
  if (typeof data.nav_install !== 'string' || data.nav_install.trim() === '') {
    errors.push(`src/i18n/${file}: nav_install is empty`);
  } else {
    navInstallLabel.set(localeName, data.nav_install);
  }
  if (data.maturity_description !== RESEARCH_STATUS) {
    errors.push(`src/i18n/${file}: maturity_description drifted from the shared status line`);
  }
}

for await (const file of walk(dist)) {
  if (!file.endsWith('.html')) continue;
  const rel = path.relative(dist, file);
  const route = webPath(rel);
  if (!route) continue;
  if (isRedirectPath(route)) continue;
  const html = await readFile(file, 'utf8');
  const bare = barePath(route);
  const locale = localeFromPath(route);
  pages += 1;

  const expectedInstall = indexableLocalePath('/install/', locale);
  const installLabel = navInstallLabel.get(locale);
  if (!installLabel) errors.push(`${route}: no nav_install string for ${locale}`);
  else errors.push(...installLinkErrors(route, html, installLabel, expectedInstall));

  const headings = h1Texts(html);
  if (headings.length !== 1) errors.push(`${route}: expected 1 H1, found ${headings.length}`);

  let blocks = [];
  try {
    blocks = jsonLd(html);
  } catch (error) {
    errors.push(`${route}: invalid JSON-LD (${error.message})`);
    continue;
  }
  const software = blocks.filter((block) => block['@type'] === 'SoftwareApplication');
  const source = blocks.filter((block) => block['@type'] === 'SoftwareSourceCode');
  if (bare === '/' || bare === '/about/' || bare === '/language/') {
    const names = new Set();
    for (const block of blocks) collectAlternateNames(block, names);
    if (names.has(FORMER_LANGUAGE_NAME)) {
      errors.push(`${route}: JSON-LD alternateName must not be ${FORMER_LANGUAGE_NAME}`);
    }
    const serialized = JSON.stringify(blocks);
    if (!serialized.includes(FORMER_RELEASE_URL)) {
      errors.push(`${route}: JSON-LD missing former-release sameAs ${FORMER_RELEASE_URL}`);
    }
  }
  if (RESEARCH_STATUS_ROUTES.has(bare)) {
    if (!visibleProse(html).includes(RESEARCH_STATUS)) {
      errors.push(`${route}: research-language status line is missing`);
    }
    if (headings.includes(RESEARCH_STATUS)) {
      errors.push(`${route}: research-language status line is a heading`);
    }
  }
  const schemaIds = [];
  collectIds(blocks, schemaIds);
  if (bare === '/language/') {
    const languages = [];
    collectTyped(blocks, 'ComputerLanguage', languages);
    if (languages.length !== 1) {
      errors.push(`${route}: expected one ComputerLanguage, found ${languages.length}`);
    }
    const language = languages[0];
    if (language) {
      if (language.name !== 'Sounio') errors.push(`${route}: ComputerLanguage.name`);
      if ('alternateName' in language) {
        errors.push(`${route}: ComputerLanguage.alternateName`);
      }
      if (language.url !== COMPUTER_LANGUAGE_URL) errors.push(`${route}: ComputerLanguage.url`);
      const sameAs = Array.isArray(language.sameAs) ? language.sameAs : [language.sameAs];
      if (!sameAs.includes(FORMER_RELEASE_URL)) errors.push(`${route}: ComputerLanguage.sameAs`);
      if (language['@id'] !== COMPUTER_LANGUAGE_ID) errors.push(`${route}: ComputerLanguage.@id`);
      if ('softwareVersion' in language) errors.push(`${route}: ComputerLanguage.softwareVersion`);
      if (COMPILER_VERSION.test(JSON.stringify(language))) {
        errors.push(`${route}: ComputerLanguage names a compiler version`);
      }
    }
    const idCounts = new Map();
    for (const id of schemaIds) idCounts.set(id, (idCounts.get(id) ?? 0) + 1);
    for (const [id, count] of idCounts) {
      if (count > 1) errors.push(`${route}: duplicate @id ${id}`);
      if (RESERVED_SCHEMA_IDS.has(id)) errors.push(`${route}: reuses @id ${id}`);
    }
    const nestedSource = [];
    collectTyped(blocks, 'SoftwareSourceCode', nestedSource);
    if (nestedSource.length !== 0) {
      errors.push(`${route}: ComputerLanguage must not duplicate SoftwareSourceCode`);
    }
  } else {
    const offLanguage = [];
    collectTyped(blocks, 'ComputerLanguage', offLanguage);
    if (offLanguage.length !== 0) {
      errors.push(`${route}: ComputerLanguage node is only defined on /language/`);
    }
  }
  if (bare === '/about/') {
    const expectedNote = locale === 'pt' ? FORMER_NAME_NOTE_PT : FORMER_NAME_NOTE;
    if (!visibleProse(html).includes(expectedNote)) {
      errors.push(`${route}: visible former-name note is missing`);
    }
  }
  const articles = blocks.filter((block) => block['@type'] === 'TechArticle');
  const expectedModified = lastmodForPathname(route);
  for (const article of articles) {
    if (expectedModified) {
      if (article.dateModified !== expectedModified) {
        errors.push(`${route}: TechArticle dateModified ${JSON.stringify(article.dateModified ?? null)} is not the sitemap lastmod ${expectedModified}`);
      }
    } else if ('dateModified' in article) {
      errors.push(`${route}: TechArticle dateModified was emitted without a sitemap lastmod`);
    }
  }
  const crumbs = blocks.filter((block) => block['@type'] === 'BreadcrumbList');
  if (bare === '/language/' && crumbs.length !== 1) {
    errors.push(`${route}: language page must keep one BreadcrumbList`);
  }

  if (bare === '/') {
    if (software.length !== 1) errors.push(`${route}: home must have one SoftwareApplication`);
    if (source.length !== 1) errors.push(`${route}: home must have one SoftwareSourceCode`);
    if (articles.length !== 0) errors.push(`${route}: home must not be a TechArticle`);
  } else if (software.length !== 0) {
    errors.push(`${route}: SoftwareApplication is only for the home page`);
  }

  if (bare === '/learn/getting-started/') {
    if (source.length !== 1) errors.push(`${route}: getting-started must have one SoftwareSourceCode`);
  } else if (bare !== '/' && source.length !== 0) {
    errors.push(`${route}: SoftwareSourceCode is only for the home page and getting-started`);
  }

  for (const block of source) {
    if (block.codeRepository !== CODE_REPOSITORY) errors.push(`${route}: SoftwareSourceCode.codeRepository`);
    if (block.programmingLanguage?.['@id'] !== COMPUTER_LANGUAGE_ID) {
      errors.push(`${route}: SoftwareSourceCode.programmingLanguage`);
    }
    if (block.author?.['@id'] !== PERSON_ID || block.creator?.['@id'] !== PERSON_ID) {
      errors.push(`${route}: SoftwareSourceCode is not linked to the about person`);
    }
  }
  for (const block of software) {
    if ('softwareVersion' in block) errors.push(`${route}: unverified softwareVersion`);
    if ('programmingLanguage' in block || 'codeRepository' in block) {
      errors.push(`${route}: SoftwareApplication carries source-code properties`);
    }
    if (block.author?.['@id'] !== PERSON_ID || block.creator?.['@id'] !== PERSON_ID) {
      errors.push(`${route}: software author`);
    }
    if (block.alternateName === FORMER_LANGUAGE_NAME) errors.push(`${route}: software alternateName`);
  }

  if (bare.startsWith('/learn/')) {
    if (articles.length !== 1) errors.push(`${route}: learn page must have one TechArticle`);
    if (crumbs.length !== 1) errors.push(`${route}: learn page must have one BreadcrumbList`);
    const article = articles[0];
    if (article) {
      for (const field of ['headline', 'description', 'inLanguage', 'url']) {
        if (typeof article[field] !== 'string' || article[field].length === 0) {
          errors.push(`${route}: TechArticle.${field} missing`);
        }
      }
      if ('dateModified' in article && article.dateModified !== isoDateOrNothing(article.dateModified)) {
        errors.push(`${route}: TechArticle.dateModified is not an available calendar date`);
      }
      const canonical = canonicalPathname(route);
      if (article.url !== absoluteUrl(canonical)) errors.push(`${route}: TechArticle url ${article.url}`);
      if (article.inLanguage !== htmlLang(localeFromPath(canonical))) {
        errors.push(`${route}: TechArticle inLanguage ${article.inLanguage}`);
      }
    }
    const visible = visibleCrumbs(html);
    const list = crumbs[0]?.itemListElement;
    if (visible && list) {
      const names = list.map((item) => item.name);
      if (names.join('\n') !== visible.join('\n')) {
        errors.push(`${route}: BreadcrumbList names do not match the visible breadcrumb`);
      }
      list.forEach((item, index) => {
        if (item['@type'] !== 'ListItem' || item.position !== index + 1) {
          errors.push(`${route}: BreadcrumbList position ${index + 1}`);
        }
        if (typeof item.item !== 'string' || !item.item.startsWith('https://www.souniolang.org/')) {
          errors.push(`${route}: BreadcrumbList item URL`);
        }
      });
    }
  }

  if (locale !== 'en') {
    if (NON_LATIN_SCRIPT_LOCALES.has(locale)) {
      const localizedTitle = titleOf(html);
      const localizedDescription = descriptionOf(html);
      if (/effect system/i.test(localizedTitle)) {
        errors.push(`${route}: <title> includes Latin "effect system"`);
      }
      if (/effect system/i.test(localizedDescription)) {
        errors.push(`${route}: meta description includes Latin "effect system"`);
      }
    }
    if (bare === '/learn/epistemic/uncertainty/' && locale === 'pt') {
      for (const error of uncertaintyAppearanceErrors(route, html, blocks, UNCERTAINTY_PT)) errors.push(error);
    }
    if (bare === '/learn/compiler/effect-system/') {
      for (const error of localizedEffectCheckerErrors(route, html, blocks, locale)) errors.push(error);
    }
    continue;
  }
  englishPages += 1;
  const title = titleOf(html);
  const description = descriptionOf(html);
  const robotsTag = html.match(/<meta\b[^>]*name="robots"[^>]*>/i)?.[0] ?? '';
  const indexableEnglish = isIndexableUrl(route) && !/noindex/i.test(attr(robotsTag, 'content'));
  if (['/learn/stdlib-reference/', '/learn/getting-started/'].includes(route) && description.length < 120) {
    errors.push(`${route}: description shorter than 120 characters`);
  }
  if (indexableEnglish) {
    for (const problem of englishSnippetErrors(title, description)) errors.push(`${route}: ${problem}`);
  } else {
    if (title.length > TITLE_MAX) warnings.push(`${route}: title ${title.length} > ${TITLE_MAX}: ${title}`);
    if (description.length > DESCRIPTION_WARN_MAX) warnings.push(`${route}: description ${description.length} > ${DESCRIPTION_WARN_MAX}`);
  }

  const expected = ENGLISH_SEARCH[bare];
  if (!expected) continue;
  if (title !== expected.title) errors.push(`${route}: title is ${JSON.stringify(title)}, expected ${JSON.stringify(expected.title)}`);
  if (description !== expected.description) errors.push(`${route}: description does not match the recommended copy`);
  if (bare === '/learn/epistemic/') {
    if (headings[0] !== expected.title) {
      errors.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected the title ${JSON.stringify(expected.title)}`);
    }
    for (const href of [
      '/learn/epistemic/uncertainty-tools-compared/',
      '/learn/epistemic/sounio-vs-mp-units-vs-physure/',
    ]) {
      if (!html.includes(`href="${href}"`)) errors.push(`${route}: missing link ${href}`);
    }
  } else if (headings.length === 1 && headings[0] === expected.title) {
    errors.push(`${route}: the visible H1 was replaced by the search title`);
  }
  if (bare === '/learn/') {
    for (const href of [
      '/learn/epistemic/uncertainty-tools-compared/',
      '/learn/epistemic/sounio-vs-mp-units-vs-physure/',
    ]) {
      if (!html.includes(`href="${href}"`)) errors.push(`${route}: missing link ${href}`);
    }
  }
    const article = articles[0];
    // Learn pages derive the TechArticle headline from the document title.
    // Other English pages keep a headline taken from the visible title.
    if (article && bare.startsWith('/learn/')) {
      const isSelfHostedPage = bare === '/learn/compiler/self-hosted/';
      const isEffectsPage = bare === '/learn/effects/';
      const isEffectCheckerPage = bare === '/learn/compiler/effect-system/';
      const isUncertaintyPage = bare === '/learn/epistemic/uncertainty/';
      const isUnitsPage = bare === '/learn/language/units-and-uncertainty/';
      const headline = isSelfHostedPage
        ? SELF_HOSTED_PAGE.h1
        : isEffectsPage
          ? EFFECTS_PAGE.h1
          : isEffectCheckerPage
            ? EFFECT_CHECKER_PAGE.h1
            : isUncertaintyPage
              ? UNCERTAINTY_EN.h1
              : isUnitsPage
                ? UNITS_PAGE.h1
                : expected.title;
      if (article.headline !== headline) errors.push(`${route}: TechArticle headline does not match ${JSON.stringify(headline)}`);
      if (article.description !== expected.description) errors.push(`${route}: TechArticle description does not match the meta description`);
      if (article.inLanguage !== 'en') errors.push(`${route}: TechArticle inLanguage`);
      if (article.url !== absoluteUrl(bare)) errors.push(`${route}: TechArticle url ${article.url}`);
    }
  if (bare === '/learn/compiler/self-hosted/') {
    if (headings[0] !== SELF_HOSTED_PAGE.h1) {
      errors.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected ${JSON.stringify(SELF_HOSTED_PAGE.h1)}`);
    }
    const lede = firstParagraphAfterH1(html);
    if (lede !== SELF_HOSTED_PAGE.lede) errors.push(`${route}: first paragraph after H1 does not match the answer`);
    const versionHit = html.match(/v0\.80|v0\.99|v0\.100|v1\.0/);
    if (versionHit) errors.push(`${route}: compiler version ${versionHit[0]} appears in the HTML`);
    if (/\bphysician\b|\bPhD\b|\bDr\.|\bMD\b|honorificPrefix/.test(html)) {
      errors.push(`${route}: forbidden credential or honorificPrefix in the HTML`);
    }
    const canonicalTag = html.match(/<link\b[^>]*rel="canonical"[^>]*>/i)?.[0] ?? '';
    if (attr(canonicalTag, 'href') !== 'https://www.souniolang.org/learn/compiler/self-hosted/') {
      errors.push(`${route}: canonical is ${attr(canonicalTag, 'href')}`);
    }
    if (!html.includes('hreflang="en"') || !html.includes('hreflang="x-default"')) {
      errors.push(`${route}: hreflang alternates are missing`);
    }
    const names = crumbs[0]?.itemListElement?.map((item) => item.name) ?? [];
    if (names.join('\n') !== SELF_HOSTED_PAGE.crumbs.join('\n')) {
      errors.push(`${route}: BreadcrumbList is ${names.join(' / ')}`);
    }
    const author = article?.author;
    if (JSON.stringify(author) !== JSON.stringify(SELF_HOSTED_PAGE.author)) {
      errors.push(`${route}: TechArticle author ${JSON.stringify(author)}`);
    }
    if (author && ('honorificPrefix' in author || 'honorificSuffix' in author)) {
      errors.push(`${route}: TechArticle author carries an honorific`);
    }
    if (JSON.stringify(article?.about) !== JSON.stringify(SELF_HOSTED_PAGE.about)) {
      errors.push(`${route}: TechArticle about ${JSON.stringify(article?.about)}`);
    }
  }
  if (bare === '/learn/compiler/effect-system/') {
    if (headings[0] !== EFFECT_CHECKER_PAGE.h1) {
      errors.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected ${JSON.stringify(EFFECT_CHECKER_PAGE.h1)}`);
    }
    for (const failure of effectGuideCalloutErrors(html)) errors.push(`${route}: ${failure}`);
    const canonicalTag = html.match(/<link\b[^>]*rel="canonical"[^>]*>/i)?.[0] ?? '';
    if (attr(canonicalTag, 'href') !== 'https://www.souniolang.org/learn/compiler/effect-system/') {
      errors.push(`${route}: canonical is ${attr(canonicalTag, 'href')}`);
    }
    const versionHit = html.match(/v0\.80|v0\.99|v0\.100|v1\.0/);
    if (versionHit) errors.push(`${route}: compiler version ${versionHit[0]} appears in the HTML`);
    if (article?.headline === expected.title) {
      errors.push(`${route}: TechArticle headline repeats the search title`);
    }
    const checkerFaqBlocks = blocks.filter((block) => block['@type'] === 'FAQPage');
    if (checkerFaqBlocks.length !== 1) {
      errors.push(`${route}: expected one FAQPage, found ${checkerFaqBlocks.length}`);
    } else {
      const entities = checkerFaqBlocks[0].mainEntity ?? [];
      const entity = entities[0];
      if (
        entities.length !== 1
        || entity?.name !== EFFECT_CHECKER_ALGEBRAIC_FAQ.question
        || entity?.acceptedAnswer?.text !== EFFECT_CHECKER_ALGEBRAIC_FAQ.answer
      ) {
        errors.push(`${route}: FAQPage does not match the algebraic-effects source strings`);
      }
    }
    const algebraicWords = EFFECT_CHECKER_ALGEBRAIC_FAQ.answer.split(/\s+/).filter(Boolean).length;
    if (algebraicWords < 40 || algebraicWords > 60) {
      errors.push(`${route}: algebraic-effects answer is ${algebraicWords} words, expected 40-60`);
    }
    if (/\b(only|first|unique)\b/i.test(EFFECT_CHECKER_ALGEBRAIC_FAQ.answer)) {
      errors.push(`${route}: algebraic-effects answer uses only/first/unique`);
    }
    const checkerH2s = h2Texts(html);
    if (!checkerH2s.includes(EFFECT_CHECKER_ALGEBRAIC_FAQ.question)) {
      errors.push(`${route}: H2 "${EFFECT_CHECKER_ALGEBRAIC_FAQ.question}" is missing`);
    }
    if (!visibleProse(html).includes(EFFECT_CHECKER_ALGEBRAIC_FAQ.answer)) {
      errors.push(`${route}: algebraic-effects answer is not visible`);
    }
    if (visibleProse(html).includes('no handler backend')) {
      errors.push(`${route}: stale "no handler backend" sentence is back`);
    }
    for (const rel of [
      'tests/run-pass/fx4_resume.sio',
      'tests/compile-fail/fx7_double_resume.sio',
      'docs/spec/S07_EFFECT_HANDLERS.md',
    ]) {
      if (!html.includes(rel)) errors.push(`${route}: missing evidence path ${rel}`);
    }
    if (JSON.stringify(article?.author) !== JSON.stringify(EFFECT_CHECKER_PAGE.author)) {
      errors.push(`${route}: TechArticle author ${JSON.stringify(article?.author)}`);
    }
    if (article?.author && ('honorificPrefix' in article.author || 'honorificSuffix' in article.author)) {
      errors.push(`${route}: TechArticle author carries an honorific`);
    }
    const ogTitleTag = html.match(/<meta\b[^>]*property="og:title"[^>]*>/i)?.[0] ?? '';
    const ogDescTag = html.match(/<meta\b[^>]*property="og:description"[^>]*>/i)?.[0] ?? '';
    if (attr(ogTitleTag, 'content') !== expected.title) {
      errors.push(`${route}: og:title is not the search title`);
    }
    if (decode(attr(ogDescTag, 'content')) !== expected.description) {
      errors.push(`${route}: og:description is not the meta description`);
    }
  }
  if (bare === '/learn/effects/') {
    if (headings[0] !== EFFECTS_PAGE.h1) {
      errors.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected ${JSON.stringify(EFFECTS_PAGE.h1)}`);
    }
    const canonicalTag = html.match(/<link\b[^>]*rel="canonical"[^>]*>/i)?.[0] ?? '';
    if (attr(canonicalTag, 'href') !== 'https://www.souniolang.org/learn/effects/') {
      errors.push(`${route}: canonical is ${attr(canonicalTag, 'href')}`);
    }
    const robotsTag = html.match(/<meta\b[^>]*name="robots"[^>]*>/i)?.[0] ?? '';
    if (/noindex/i.test(attr(robotsTag, 'content'))) {
      errors.push(`${route}: robots meta is noindex`);
    }
    const lede = firstParagraphAfterH1(html);
    if (lede !== EFFECTS_PAGE.lede) errors.push(`${route}: first paragraph after H1 does not match the answer`);
    const versionHit = html.match(/v0\.80|v0\.99|v0\.100|v1\.0/);
    if (versionHit) errors.push(`${route}: compiler version ${versionHit[0]} appears in the HTML`);
    if (/\bAsync\b/.test(html)) errors.push(`${route}: Async appears in the HTML`);
    if (/handle&lt;(?!\/)|handle<(?!\/)/.test(html)) {
      errors.push(`${route}: handle< appears in the HTML`);
    }
    if (/\bphysician\b|\bPhD\b|\bDr\.|\bMD\b|honorificPrefix/.test(html)) {
      errors.push(`${route}: forbidden credential or honorificPrefix in the HTML`);
    }
    if ('softwareVersion' in (article ?? {})) errors.push(`${route}: softwareVersion on TechArticle`);
    if (JSON.stringify(article?.author) !== JSON.stringify(EFFECTS_PAGE.author)) {
      errors.push(`${route}: TechArticle author ${JSON.stringify(article?.author)}`);
    }
    if (JSON.stringify(article?.about) !== JSON.stringify(EFFECTS_PAGE.about)) {
      errors.push(`${route}: TechArticle about ${JSON.stringify(article?.about)}`);
    }
    if (JSON.stringify(article?.isPartOf) !== JSON.stringify(EFFECTS_PAGE.isPartOf)) {
      errors.push(`${route}: TechArticle isPartOf ${JSON.stringify(article?.isPartOf)}`);
    }
    if (article?.proficiencyLevel !== EFFECTS_PAGE.proficiencyLevel) {
      errors.push(`${route}: TechArticle proficiencyLevel`);
    }
    if (JSON.stringify(article?.dependencies) !== '[]') {
      errors.push(`${route}: TechArticle dependencies ${JSON.stringify(article?.dependencies)}`);
    }
    const faq = blocks.find((block) => block['@type'] === 'FAQPage');
    if (!faq) errors.push(`${route}: FAQPage missing`);
    const entities = faq?.mainEntity ?? [];
    if (entities.length !== EFFECTS_FAQ.length) {
      errors.push(`${route}: FAQPage has ${entities.length} questions`);
    }
    const visibleHtml = visibleProse(html);
    EFFECTS_FAQ.forEach((item, index) => {
      const entity = entities[index];
      if (entity?.name !== item.question || entity?.acceptedAnswer?.text !== item.answer) {
        errors.push(`${route}: FAQPage item ${index} does not match the source strings`);
      }
      if (!visibleHtml.includes(item.question) || !visibleHtml.includes(item.answer)) {
        errors.push(`${route}: FAQ item ${index} is not visible`);
      }
    });
    for (const rel of [
      'tests/compile-fail/effect_io_in_pure.sio',
      'tests/compile-fail/effects_unhandled.sio',
      'tests/run-pass/effect_handler_basic.sio',
    ]) {
      if (!html.includes(rel)) errors.push(`${route}: missing test path ${rel}`);
    }
  }
  if (bare === '/learn/epistemic/uncertainty/') {
    for (const error of uncertaintyAppearanceErrors(route, html, blocks, UNCERTAINTY_EN)) errors.push(error);
  }
  if (bare === '/learn/language/units-and-uncertainty/') {
    if (headings[0] !== UNITS_PAGE.h1) {
      errors.push(`${route}: H1 is ${JSON.stringify(headings[0])}, expected ${JSON.stringify(UNITS_PAGE.h1)}`);
    }
    const lede = firstParagraphAfterH1(html);
    if (lede !== UNITS_PAGE.lede) errors.push(`${route}: first paragraph after H1 does not match the answer`);
    const visible = visibleProse(html);
    if (!visible.includes('Status: Sounio 3.0 (pre-release).')) {
      errors.push(`${route}: status line is missing`);
    }
    for (const href of [
      UNITS_PAGE.fsharpDoc,
      UNITS_PAGE.numbatDoc,
      UNITS_PAGE.frinkDoc,
      UNITS_PAGE.apsiUnitsDoc,
      UNITS_PAGE.apsiUncertaintyDoc,
      UNITS_PAGE.unitsReference,
      UNITS_PAGE.toolsCompared,
      '/learn/epistemic/sounio-vs-mp-units-vs-physure/',
    ]) {
      if (!html.includes(`href="${href}"`)) errors.push(`${route}: missing link ${href}`);
    }
    for (const token of ['tests/run-pass/gum_correlated.sio', 'error[E041]', 'tests/compile-fail/diagnostic_e041_unit_meaning.sio', 'check: OK']) {
      if (!visible.includes(token)) errors.push(`${route}: missing witness ${token}`);
    }
    if (/\bonly\b/i.test(visible) || /the only language/i.test(visible) || /first language/i.test(visible)) {
      errors.push(`${route}: uniqueness claim in the visible text`);
    }
    const versionHit = html.match(/v0\.80|v0\.99|v0\.100|v1\.0/);
    if (versionHit) errors.push(`${route}: compiler version ${versionHit[0]} appears in the HTML`);
    if (/\bphysician\b|\bPhD\b|\bDr\.|\bMD\b|honorificPrefix/.test(html)) {
      errors.push(`${route}: forbidden credential or honorificPrefix in the HTML`);
    }
    if (article?.headline === expected.title) {
      errors.push(`${route}: TechArticle headline repeats the search title`);
    }
  }
  if (bare === '/') {
    const app = software[0];
    if (app && app.description !== expected.description) errors.push(`${route}: SoftwareApplication description drifted from the meta description`);
    // Acceptance: the built English home title carries the query phrase and
    // stays inside the snippet width. og:title and twitter:title follow it.
    if (!title.includes('Sounio') || !title.includes('programming language') || title.length > 60) {
      errors.push(`${route}: home <title> must contain "Sounio" and "programming language" and be 60 characters or fewer (${title.length}): ${JSON.stringify(title)}`);
    }
    const ogTitle = decode(attr(html.match(/<meta\b[^>]*property="og:title"[^>]*>/i)?.[0] ?? '', 'content'));
    const twitterTitle = decode(attr(html.match(/<meta\b[^>]*name="twitter:title"[^>]*>/i)?.[0] ?? '', 'content'));
    if (ogTitle !== title) errors.push(`${route}: og:title is not the home title`);
    if (twitterTitle !== title) errors.push(`${route}: twitter:title is not the home title`);
  }
}

for (const page of Object.keys(ENGLISH_SEARCH)) {
  const suffix = page === '/' ? 'index.html' : `${page.slice(1)}index.html`;
  const file = path.join(dist, suffix);
  try {
    await stat(file);
  } catch {
    errors.push(`${page}: missing built page ${suffix}`);
  }
}

// Localized search copy: the built <title> and meta description of an indexable
// /es/ or /zh/ page must be the approved copy, and the page must be an
// indexable self-canonical member of its hreflang cluster.
for (const [prefix, copyMap] of [['es', SPANISH_SEARCH], ['zh', CHINESE_SEARCH]]) {
  for (const [bare, copy] of Object.entries(copyMap)) {
    const localized = '/' + prefix + bare;
    const file = path.join(dist, localized.slice(1), 'index.html');
    let html = '';
    try {
      html = await readFile(file, 'utf8');
    } catch {
      errors.push(localized + ': missing built page');
      continue;
    }
    if (!isIndexableUrl(localized)) errors.push(localized + ': has localized search copy but is not indexable');
    if (titleOf(html) !== copy.title) errors.push(localized + ': <title> is ' + JSON.stringify(titleOf(html)));
    if (descriptionOf(html) !== copy.description) errors.push(localized + ': meta description is not the approved copy');
    if (/<meta\b[^>]*name="robots"[^>]*noindex/i.test(html)) errors.push(localized + ': is noindex');
    const canonicalTag = html.match(/<link\b[^>]*rel="canonical"[^>]*>/i)?.[0] ?? '';
    if (attr(canonicalTag, 'href') !== absoluteUrl(localized)) errors.push(localized + ': canonical is ' + attr(canonicalTag, 'href'));
    const codes = [...html.matchAll(/<link\b[^>]*rel="alternate"[^>]*hreflang="([^"]+)"/gi)].map((match) => match[1]);
    if (!codes.includes('x-default') || !codes.includes('en')) errors.push(localized + ': hreflang cluster lacks en or x-default');
  }
}

if (pages === 0) errors.push('no HTML pages checked');

const readmePath = path.join(website, '..', 'README.md');
const readmeHead = (await readFile(readmePath, 'utf8')).split('\n').slice(0, 25).join('\n');
if (!readmeHead.includes('Sounio (formerly Demetrios)') || !readmeHead.includes('previously released as Demetrios, the former name of this language.')) {
  errors.push('README.md: former-name note is missing from the top of the file');
}

for (const warning of warnings) console.warn(`search-appearance: WARN ${warning}`);
if (errors.length) {
  for (const error of errors) console.error(`search-appearance: ${error}`);
  process.exitCode = 1;
}
console.log(JSON.stringify({
  schema: 'sounio.search-appearance.v1',
  pages,
  englishPages,
  warnings: warnings.length,
  errors: errors.length,
  priorityPages: Object.keys(ENGLISH_SEARCH),
}, null, 2));
