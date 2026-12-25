/**
 * Sitemap <lastmod> from a content date or the file's last git commit.
 * Build time is not a date. A missing date is null, not today.
 *
 * An .astro route also takes the git day of page-specific local imports
 * under website/src (.astro, .ts, .tsx, .js, .mjs, .mdx, .json), walked
 * transitively with cycle protection. Layouts, components/common, styles,
 * site-wide i18n, and this lastmod helper stay out of that walk: a navbar,
 * locale-JSON, or sitemap-dating edit must not stamp content URLs.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';

const LOCALES = ['pt', 'el', 'zh', 'ja', 'es', 'zh-hk'];
const CONTENT_LOCALES = new Set(['en', ...LOCALES]);

export function isCalendarDate(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value ?? '');
  if (!match) return false;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (month < 1 || month > 12 || day < 1) return false;
  const lengths = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  if (month === 2 && leap) return day <= 29;
  return day <= lengths[month];
}

export function laterDate(left, right) {
  const a = isCalendarDate(left) ? left : null;
  const b = isCalendarDate(right) ? right : null;
  if (!a) return b;
  if (!b) return a;
  return a > b ? a : b;
}

/** Content date when it is a real calendar day, otherwise the git day. Never the build clock. */
export function resolveLastmod({ contentDate, gitDate }) {
  return laterDate(isCalendarDate(contentDate) ? contentDate : null, isCalendarDate(gitDate) ? gitDate : null);
}

function websiteRoot() {
  return process.cwd();
}

function repoRoot() {
  return path.resolve(websiteRoot(), '..');
}

function contentDateFromFrontmatter(frontmatter) {
  let found = null;
  for (const key of ['last_validated', 'updatedAt', 'publishedAt', 'date']) {
    const match = new RegExp(`^${key}:\\s*['"]?([^'"\\s]+)`, 'm').exec(frontmatter);
    if (!match) continue;
    const day = match[1].slice(0, 10);
    if (isCalendarDate(day)) found = laterDate(found, day);
  }
  return found;
}

function walk(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else out.push(full);
  }
  return out;
}

let gitDayByFile = null;
let shallowRepository;

/** True when this checkout cannot answer per-file commit days. A missing git binary counts as shallow. */
export function repositoryIsShallow() {
  if (shallowRepository !== undefined) return shallowRepository;
  try {
    const out = execFileSync('git', ['rev-parse', '--is-shallow-repository'], {
      cwd: repoRoot(),
      encoding: 'utf8',
    }).trim();
    shallowRepository = out === 'true';
  } catch {
    shallowRepository = true;
  }
  return shallowRepository;
}

/**
 * A shallow checkout outside GitHub Actions has no per-file history.
 * Sitemap entries with no content date omit <lastmod> instead of failing the build.
 * Inside GitHub Actions a shallow checkout is an error, raised by assertFullGitHistory.
 */
const SHALLOW_HISTORY_ERROR = 'sitemap lastmod needs full git history; use actions/checkout fetch-depth: 0';

export function omitLastmodWhenMissing() {
  return repositoryIsShallow() && process.env.GITHUB_ACTIONS !== 'true';
}

/** Fail closed in GitHub Actions. A depth-1 checkout stamps the deploy day on every file. */
export function assertFullGitHistory() {
  if (repositoryIsShallow() && process.env.GITHUB_ACTIONS === 'true') {
    throw new Error(SHALLOW_HISTORY_ERROR);
  }
}

function warnShallowOnce() {
  if (globalThis.__sounioSitemapLastmodShallowWarned) return;
  globalThis.__sounioSitemapLastmodShallowWarned = true;
  console.warn('\nsitemap lastmod: shallow repository; ignoring git dates and using content dates only. URLs without a content date omit <lastmod>.');
}

function loadGitDays() {
  if (gitDayByFile) return gitDayByFile;
  if (repositoryIsShallow()) {
    assertFullGitHistory();
    warnShallowOnce();
    gitDayByFile = new Map();
    return gitDayByFile;
  }
  const output = execFileSync(
    'git',
    ['log', '--format=%cs', '--name-only', '--', 'website/src', 'website/public'],
    { cwd: repoRoot(), encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
  );
  gitDayByFile = new Map();
  let day = null;
  for (const line of output.split('\n')) {
    if (isCalendarDate(line.trim())) {
      day = line.trim();
      continue;
    }
    const file = line.trim();
    if (!day || !file || gitDayByFile.has(file)) continue;
    gitDayByFile.set(file, day);
  }
  return gitDayByFile;
}

function gitDay(absPath) {
  const rel = path.relative(repoRoot(), absPath).split(path.sep).join('/');
  return loadGitDays().get(rel) ?? null;
}

const LOCAL_IMPORT_EXTS = ['.astro', '.ts', '.tsx', '.js', '.mjs', '.mdx', '.json'];
const IMPORT_SPEC_RE =
  /\bfrom\s+['"]([^'"]+)['"]|\bimport\s+['"]([^'"]+)['"]|\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)/g;

function srcRoot() {
  return path.join(websiteRoot(), 'src');
}

function posixRel(from, absPath) {
  return path.relative(from, absPath).split(path.sep).join('/');
}

function underSrc(absPath) {
  const rel = posixRel(srcRoot(), absPath);
  return Boolean(rel) && !rel.startsWith('..') && !path.isAbsolute(rel);
}

/**
 * Site chrome, site-wide copy, and the lastmod helper itself.
 * Walking these would bump lastmod when Header, BaseLayout, en.json,
 * or sitemap-lastmod.mjs changes, even if the page body did not.
 */
function isSiteChrome(absPath) {
  const rel = posixRel(srcRoot(), absPath);
  return (
    rel.startsWith('layouts/') ||
    rel.startsWith('components/common/') ||
    rel.startsWith('styles/') ||
    rel === 'lib/i18n.ts' ||
    rel.startsWith('i18n/') ||
    rel === 'lib/sitemap-lastmod.mjs'
  );
}

function stripComments(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:])\/\/.*$/gm, '$1');
}

function importSpecs(absPath) {
  if (!/\.(astro|ts|tsx|js|mjs|mdx)$/.test(absPath)) return [];
  const text = stripComments(readFileSync(absPath, 'utf8'));
  const specs = [];
  for (const match of text.matchAll(IMPORT_SPEC_RE)) {
    specs.push(match[1] || match[2] || match[3]);
  }
  return specs;
}

function resolveLocalImport(fromFile, spec) {
  let base;
  if (spec.startsWith('@/')) base = path.join(srcRoot(), spec.slice(2));
  else if (spec.startsWith('.')) base = path.resolve(path.dirname(fromFile), spec);
  else return null;
  const candidates = [
    base,
    ...LOCAL_IMPORT_EXTS.map((ext) => `${base}${ext}`),
    ...LOCAL_IMPORT_EXTS.map((ext) => path.join(base, `index${ext}`)),
  ];
  for (const candidate of candidates) {
    if (!existsSync(candidate) || !statSync(candidate).isFile()) continue;
    if (!underSrc(candidate)) return null;
    if (!LOCAL_IMPORT_EXTS.includes(path.extname(candidate))) return null;
    return candidate;
  }
  return null;
}

/** Page file plus local content imports. Chrome is neither dated nor walked. */
export function localContentFiles(absPath) {
  const files = [];
  const seen = new Set();
  const stack = [absPath];
  while (stack.length > 0) {
    const current = stack.pop();
    if (seen.has(current)) continue;
    seen.add(current);
    if (current !== absPath && isSiteChrome(current)) continue;
    files.push(current);
    for (const spec of importSpecs(current)) {
      const resolved = resolveLocalImport(current, spec);
      if (resolved) stack.push(resolved);
    }
  }
  return files;
}

function gitDayWithLocalImports(absPath) {
  let day = gitDay(absPath);
  if (!absPath.endsWith('.astro')) return day;
  for (const file of localContentFiles(absPath)) {
    day = laterDate(day, gitDay(file));
  }
  return day;
}

function normalizePath(pathname) {
  if (!pathname.startsWith('/')) pathname = `/${pathname}`;
  if (pathname !== '/' && !pathname.endsWith('/')) pathname = `${pathname}/`;
  return pathname.replace(/\/{2,}/g, '/');
}

let table = null;

function bump(map, pathname, date) {
  if (!date) return;
  const key = normalizePath(pathname);
  map.set(key, laterDate(map.get(key) ?? null, date));
}

function registerFile(map, pathname, absPath, contentDate) {
  bump(map, pathname, resolveLastmod({ contentDate, gitDate: gitDay(absPath) }));
}

function splitFrontmatter(text) {
  if (!text.startsWith('---')) return { frontmatter: '', body: text };
  const end = text.indexOf('\n---', 3);
  if (end < 0) return { frontmatter: '', body: text };
  return { frontmatter: text.slice(3, end), body: text.slice(end + 4) };
}

function seriesOf(frontmatter) {
  const match = /^series:\s*['"]?([^'"\n]+)/m.exec(frontmatter);
  return match ? match[1].trim() : '';
}

function buildTable() {
  if (table) return table;
  const map = new Map();
  const root = websiteRoot();
  const pagesRoot = path.join(root, 'src/pages');

  for (const abs of walk(pagesRoot)) {
    if (!/\.(astro|ts|mjs)$/.test(abs)) continue;
    const rel = path.relative(pagesRoot, abs).split(path.sep).join('/');
    if (rel.includes('[') && !rel.includes('[lang]')) continue;
    let route = rel.replace(/\.(astro|ts|mjs)$/, '');
    if (route.endsWith('/index')) route = route.slice(0, -'/index'.length);
    else if (route === 'index') route = '';
    const locales = route.split('/').includes('[lang]') ? LOCALES : [''];
    const bare = route.replace(/\/?\[lang\]\/?/, '/').replace(/^\/+|\/+$/g, '');
    for (const locale of locales) {
      const parts = [locale, bare].filter(Boolean);
      bump(map, `/${parts.join('/')}/`, resolveLastmod({ contentDate: null, gitDate: gitDayWithLocalImports(abs) }));
    }
  }

  function addCollection(dirName, urlFor) {
    const dir = path.join(root, 'src/content', dirName);
    for (const abs of walk(dir)) {
      if (!/\.mdx?$/.test(abs)) continue;
      const rel = path.relative(dir, abs).split(path.sep);
      let locale = 'en';
      if (CONTENT_LOCALES.has(rel[0])) {
        locale = rel.shift();
      }
      const text = readFileSync(abs, 'utf8');
      const { frontmatter } = splitFrontmatter(text);
      let slug = rel.join('/').replace(/\.mdx?$/, '');
      if (slug.endsWith('/index')) slug = slug.slice(0, -'/index'.length);
      const target = urlFor({ locale, slug, frontmatter });
      if (!target) continue;
      const contentDate = contentDateFromFrontmatter(frontmatter);
      registerFile(map, target, abs, contentDate);
      if (target.startsWith('/tutorials/') || (locale !== 'en' && target.includes('/tutorials/'))) {
        const series = seriesOf(frontmatter);
        if (series) {
          const prefix = locale === 'en' ? '' : `/${locale}`;
          bump(map, `${prefix}/tutorials/${series}/`, resolveLastmod({ contentDate, gitDate: gitDay(abs) }));
          bump(map, `${prefix}/tutorials/`, resolveLastmod({ contentDate, gitDate: gitDay(abs) }));
        }
      }
    }
  }

  addCollection('docs', ({ locale, slug }) => {
    const prefix = locale === 'en' ? '' : `/${locale}`;
    return `${prefix}/learn/${slug}/`;
  });
  addCollection('showcases', ({ locale, slug }) => {
    const prefix = locale === 'en' ? '' : `/${locale}`;
    return `${prefix}/science/${slug}/`;
  });
  addCollection('blog', ({ locale, slug }) => {
    const prefix = locale === 'en' ? '' : `/${locale}`;
    return `${prefix}/insights/${slug}/`;
  });
  addCollection('tutorials', ({ locale, slug, frontmatter }) => {
    const series = seriesOf(frontmatter);
    if (!series || !slug) return '';
    const prefix = locale === 'en' ? '' : `/${locale}`;
    return `${prefix}/tutorials/${series}/${slug}/`;
  });

  const packages = path.join(root, 'src/content/registry/packages.json');
  try {
    const parsed = JSON.parse(readFileSync(packages, 'utf8'));
    for (const pkg of parsed.packages ?? []) {
      for (const locale of ['', ...LOCALES]) {
        const prefix = locale ? `/${locale}` : '';
        registerFile(map, `${prefix}/packages/${pkg.name}/`, packages, null);
      }
    }
  } catch {
    // The package index page still has its own astro-file date.
  }

  table = map;
  return table;
}

export function lastmodForPathname(pathname) {
  return buildTable().get(normalizePath(pathname)) ?? null;
}

export function lastmodForUrl(urlString) {
  const { pathname } = new URL(urlString);
  return lastmodForPathname(pathname);
}
