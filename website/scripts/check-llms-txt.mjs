/**
 * llms.txt must quote the built page, not a hand-written summary.
 *
 *   node scripts/check-llms-txt.mjs
 *   node scripts/check-llms-txt.mjs --self-test
 *
 * Reads dist/llms.txt after `npm run build` (public/llms.txt if the build
 * copy is absent). Every markdown link on https://www.souniolang.org must
 * use that page's <title> as the link text. When the entry has a
 * description after `: `, it must equal the page's meta description.
 * The built page is expected; the llms.txt text is actual.
 *
 * parse5 reads the title and the description. A scan that stops at the
 * first `>` cuts descriptions that contain `Knowledge<T>`.
 */
import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from 'parse5';

const website = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const distDir = path.join(website, 'dist');
const publicLlms = path.join(website, 'public', 'llms.txt');
const SITE = 'https://www.souniolang.org';

function walk(node, name, found = []) {
  if (!node || typeof node !== 'object') return found;
  if (node.nodeName === name) found.push(node);
  for (const child of node.childNodes || []) walk(child, name, found);
  if (node.content) walk(node.content, name, found);
  return found;
}

function textOf(node) {
  if (!node) return '';
  if (node.nodeName === '#text') return node.value;
  return (node.childNodes || []).map(textOf).join('');
}

function attr(node, name) {
  return (node.attrs || []).find((item) => item.name === name)?.value ?? '';
}

export function pageMeta(html) {
  const doc = parse(html);
  const title = textOf(walk(doc, 'title')[0]).replace(/\s+/g, ' ').trim();
  let description = '';
  for (const meta of walk(doc, 'meta')) {
    if (attr(meta, 'name').toLowerCase() !== 'description') continue;
    description = attr(meta, 'content').replace(/\s+/g, ' ').trim();
    break;
  }
  return { title, description };
}

export function htmlFileFor(dist, urlString) {
  let url;
  try {
    url = new URL(urlString);
  } catch {
    return null;
  }
  if (url.origin !== SITE) return null;
  const parts = decodeURIComponent(url.pathname).split('/').filter(Boolean);
  for (const part of parts) {
    if (part === '.' || part === '..') return null;
  }
  const rel = parts.length === 0 ? 'index.html' : path.join(...parts, 'index.html');
  const file = path.resolve(dist, rel);
  const root = path.resolve(dist);
  if (file !== root && !file.startsWith(root + path.sep)) return null;
  return file;
}

export function llmsEntries(source) {
  const entries = [];
  const re = /\[([^\]]*)\]\((https:\/\/www\.souniolang\.org[^)\s]*)\)/g;
  for (const line of source.replaceAll('\r\n', '\n').split('\n')) {
    re.lastIndex = 0;
    let match;
    while ((match = re.exec(line)) !== null) {
      const described = /^: (.*)$/.exec(line.slice(match.index + match[0].length));
      entries.push({
        text: match[1],
        url: match[2],
        description: described ? described[1] : undefined,
      });
    }
  }
  return entries;
}

function mismatch(url, kind, expected, actual) {
  return [
    `${url}: ${kind}`,
    `  expected: ${JSON.stringify(expected)}`,
    `  actual: ${JSON.stringify(actual)}`,
  ].join('\n');
}

export function driftErrors(entries, lookup) {
  const errors = [];
  for (const entry of entries) {
    const page = lookup(entry.url);
    if (!page || page.missing) {
      const where = page && page.missing ? ` (${page.missing})` : '';
      errors.push(`${entry.url}: built page missing${where}`);
      continue;
    }
    if (entry.text !== page.title) {
      errors.push(mismatch(entry.url, 'link text does not match <title>', page.title, entry.text));
    }
    if (entry.description !== undefined && entry.description !== page.description) {
      errors.push(mismatch(
        entry.url,
        'description does not match <meta name="description">',
        page.description,
        entry.description,
      ));
    }
  }
  return errors;
}

function selfTest() {
  const html = `<!doctype html><html><head>
    <title>  Units &amp; more
    </title>
    <meta name="description" content="Knowledge<T> &amp; GUM. It&#39;s a short table.">
  </head><body><p>ignored</p></body></html>`;
  const meta = pageMeta(html);
  assert.equal(meta.title, 'Units & more');
  assert.equal(meta.description, "Knowledge<T> & GUM. It's a short table.");
  assert.equal(pageMeta('<html><head><title>A &#x26; B</title></head></html>').title, 'A & B');

  const root = path.resolve('/tmp/sounio-llms-dist');
  assert.equal(htmlFileFor(root, `${SITE}/`), path.join(root, 'index.html'));
  assert.equal(htmlFileFor(root, `${SITE}/science/`), path.join(root, 'science', 'index.html'));
  assert.equal(htmlFileFor(root, `${SITE}/learn/language/units-and-uncertainty/`), path.join(root, 'learn', 'language', 'units-and-uncertainty', 'index.html'));
  assert.equal(htmlFileFor(root, `${SITE}/science?x=1`), path.join(root, 'science', 'index.html'));
  assert.equal(htmlFileFor(root, 'https://github.com/Sounio-lang/sounio'), null);
  // The URL parser resolves ".." before the path is joined, and the result stays inside dist.
  assert.equal(htmlFileFor(root, `${SITE}/../etc/passwd`), path.join(root, 'etc', 'passwd', 'index.html'));
  assert.equal(htmlFileFor(root, `${SITE}/%2e%2e/%2e%2e/etc/passwd`), path.join(root, 'etc', 'passwd', 'index.html'));

  const source = [
    '# Sounio',
    '',
    '> Sounio is a self-hosted systems language for uncertainty, physical units, and declared effects. Follow a program back to the compiler sources.',
    '',
    `- [Units & more](${SITE}/learn/language/units-and-uncertainty/): Knowledge<T> & GUM. It's a short table.`,
    `- [Wrong](${SITE}/science/): Domain applications`,
    `- [Bare](${SITE}/about/)`,
    '- [Sounio](https://github.com/Sounio-lang/sounio)',
    `- [Home](${SITE}/)`,
  ].join('\n');
  const entries = llmsEntries(source);
  assert.deepEqual(entries.map((entry) => entry.url), [
    `${SITE}/learn/language/units-and-uncertainty/`,
    `${SITE}/science/`,
    `${SITE}/about/`,
    `${SITE}/`,
  ]);
  assert.equal(entries[2].description, undefined);
  assert.equal(entries[0].description, "Knowledge<T> & GUM. It's a short table.");

  const pages = new Map([
    [`${SITE}/learn/language/units-and-uncertainty/`, meta],
    [`${SITE}/science/`, {
      title: 'Sounio science: domain workflows and uncertainty',
      description: 'Domain workflows where uncertainty is not a footnote but a type, present at every step and propagated by the compiler.',
    }],
    [`${SITE}/about/`, { title: 'Bare', description: 'not required' }],
  ]);
  const errors = driftErrors(entries, (url) => pages.get(url) ?? { missing: 'dist/index.html' });
  assert.equal(errors.length, 3);
  const science = errors.filter((error) => error.includes('/science/'));
  assert.equal(science.length, 2);
  assert.match(science[0], /expected: "Sounio science: domain workflows and uncertainty"/);
  assert.match(science[0], /actual: "Wrong"/);
  assert.match(science[1], /expected: "Domain workflows where uncertainty is not a footnote but a type, present at every step and propagated by the compiler\."/);
  assert.match(science[1], /actual: "Domain applications"/);
  assert.match(errors[2], /built page missing \(dist\/index\.html\)/);
  assert.equal(driftErrors(entries.slice(0, 1), (url) => pages.get(url)).length, 0);
}

function rel(file) {
  return path.relative(website, file).split(path.sep).join('/');
}

async function readLlms() {
  try {
    return await readFile(path.join(distDir, 'llms.txt'), 'utf8');
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return readFile(publicLlms, 'utf8');
}

async function lookup(url) {
  const file = htmlFileFor(distDir, url);
  if (!file) return { missing: url };
  try {
    return pageMeta(await readFile(file, 'utf8'));
  } catch (error) {
    if (error.code === 'ENOENT') return { missing: rel(file) };
    throw error;
  }
}

function report(errors) {
  console.error(`llms.txt check failed (${errors.length}):`);
  for (const error of errors) {
    const [head, ...rest] = error.split('\n');
    console.error(`- ${head}`);
    for (const line of rest) console.error(line);
  }
  process.exit(1);
}

selfTest();

if (process.argv.includes('--self-test')) {
  console.log('llms.txt self-test passed');
  process.exit(0);
}

try {
  await stat(distDir);
} catch (error) {
  if (error.code === 'ENOENT') {
    console.error('dist/ is missing; run npm run build first');
    process.exit(1);
  }
  throw error;
}

let source;
try {
  source = await readLlms();
} catch (error) {
  if (error.code === 'ENOENT') {
    console.error('llms.txt is missing (looked for dist/llms.txt and public/llms.txt)');
    process.exit(1);
  }
  throw error;
}

const entries = llmsEntries(source);
const pages = new Map();
for (const entry of entries) {
  if (!pages.has(entry.url)) pages.set(entry.url, await lookup(entry.url));
}
const errors = driftErrors(entries, (url) => pages.get(url));
if (errors.length > 0) report(errors);

console.log(`llms.txt: ${entries.length} https://www.souniolang.org links match built titles and descriptions`);
