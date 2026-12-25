/**
 * Every sitemap URL must be reachable from `/` by following internal <a href> links.
 *
 * Orphan sitemap pages (tutorials, stdlib-reference, …) stay "Discovered — currently
 * not indexed" when no crawl path exists. This gate reads website/dist after build:
 *   node scripts/check-sitemap-reachability.mjs
 */
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const websiteRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const distDir = path.join(websiteRoot, 'dist');
const LOCALES = ['en', 'pt', 'el', 'zh', 'zh-hk', 'ja', 'es'];
const NON_EN = LOCALES.filter((locale) => locale !== 'en');

const ASSET_EXT_RE = /\.(?:png|jpe?g|webp|avif|gif|svg|ico|css|js|mjs|map|txt|xml|json|pdf|woff2?|ttf|otf|webmanifest)$/i;
const EXTERNAL_RE = /^(?:[a-z][a-z0-9+.-]*:)?\/\//i;
const SCHEME_RE = /^(?:mailto:|tel:|javascript:|data:)/i;

function normalizeRoute(p) {
  if (!p) return '/';
  const noQuery = p.split('?')[0]?.split('#')[0] || '/';
  if (noQuery === '/') return '/';
  return noQuery.replace(/\/+$/, '') || '/';
}

function fileToRoute(relFile) {
  const posix = relFile.split(path.sep).join('/');
  if (posix === 'index.html') return '/';
  if (posix.endsWith('/index.html')) return `/${posix.slice(0, -'/index.html'.length)}`;
  if (posix.endsWith('.html')) return `/${posix.slice(0, -'.html'.length)}`;
  return null;
}

function routeToFile(route) {
  const normalized = normalizeRoute(route);
  if (normalized === '/') return path.join(distDir, 'index.html');
  return path.join(distDir, `${normalized.slice(1)}/index.html`);
}

function looksLikeAssetPath(urlPath) {
  return (
    ASSET_EXT_RE.test(urlPath) ||
    urlPath.startsWith('/_astro/') ||
    urlPath.startsWith('/assets/') ||
    urlPath.startsWith('/pagefind/')
  );
}

function extractAnchorHrefs(html) {
  const hrefs = [];
  const re = /<a\b[^>]*\bhref=(["'])(.*?)\1/gi;
  let match;
  while ((match = re.exec(html)) !== null) hrefs.push(match[2]);
  return hrefs;
}

function localeOf(route) {
  const first = normalizeRoute(route).split('/').filter(Boolean)[0];
  return NON_EN.includes(first) ? first : 'en';
}

function localizedPath(bare, locale) {
  const pathName = bare.endsWith('/') ? bare : `${bare}/`;
  if (locale === 'en') return pathName === '/' ? '/' : pathName;
  if (pathName === '/') return `/${locale}/`;
  return `/${locale}${pathName}`;
}

function resolveHrefToPath(href, currentRoute) {
  const base = new URL(
    currentRoute === '/' ? 'https://example.local/' : `https://example.local${currentRoute}/`,
  );
  return new URL(href, base).pathname;
}

async function* walk(dir) {
  const entries = await readdir(dir);
  for (const entry of entries) {
    const abs = path.join(dir, entry);
    const info = await stat(abs);
    if (info.isDirectory()) {
      yield* walk(abs);
      continue;
    }
    yield abs;
  }
}

async function sitemapLocs() {
  const xml = await readFile(path.join(distDir, 'sitemap-0.xml'), 'utf8');
  return [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((match) => match[1]);
}

function locToRoute(loc) {
  try {
    return normalizeRoute(new URL(loc).pathname);
  } catch {
    return normalizeRoute(loc);
  }
}

async function loadHtml(route) {
  try {
    return await readFile(routeToFile(route), 'utf8');
  } catch {
    return null;
  }
}

async function run() {
  const htmlByRoute = new Map();
  for await (const abs of walk(distDir)) {
    if (!abs.endsWith('.html')) continue;
    const rel = path.relative(distDir, abs);
    const route = fileToRoute(rel);
    if (!route) continue;
    htmlByRoute.set(normalizeRoute(route), await readFile(abs, 'utf8'));
  }

  const sitemap = await sitemapLocs();
  const sitemapRoutes = sitemap.map(locToRoute);
  const errors = [];

  const reachable = new Set();
  const queue = ['/'];
  reachable.add('/');

  while (queue.length > 0) {
    const current = queue.shift();
    const html = htmlByRoute.get(current) ?? (await loadHtml(current));
    if (!html) continue;
    for (const href of extractAnchorHrefs(html)) {
      if (!href || href === '#' || href.startsWith('#')) continue;
      if (EXTERNAL_RE.test(href) || SCHEME_RE.test(href)) continue;
      const urlPath = href.startsWith('/')
        ? href.split('?')[0].split('#')[0]
        : resolveHrefToPath(href, current);
      if (looksLikeAssetPath(urlPath)) continue;
      const next = normalizeRoute(urlPath);
      if (reachable.has(next)) continue;
      if (!htmlByRoute.has(next)) {
        errors.push(`Broken internal <a href="${href}"> from ${current} (missing ${next})`);
        continue;
      }
      reachable.add(next);
      queue.push(next);
    }
  }

  const orphans = sitemapRoutes.filter((route) => !reachable.has(route));
  if (orphans.length > 0) {
    errors.push(`Orphan sitemap URLs (${orphans.length}/${sitemapRoutes.length}):`);
    for (const route of orphans) errors.push(`  ${route}`);
  }

  for (const locale of LOCALES) {
    const home = locale === 'en' ? '/' : `/${locale}`;
    const learn = localizedPath('/learn/', locale);
    const tutorials = localizedPath('/tutorials/', locale);
    const stdlibRef = localizedPath('/learn/stdlib-reference/', locale);
    const homeHtml = htmlByRoute.get(normalizeRoute(home));
    const learnHtml = htmlByRoute.get(normalizeRoute(learn));
    const tutorialsHtml = htmlByRoute.get(normalizeRoute(tutorials));

    if (!homeHtml) errors.push(`${locale}: missing homepage ${home}`);
    else {
      if (!homeHtml.includes(`href="${tutorials}"`) && !homeHtml.includes(`href="${tutorials.replace(/\/$/, '')}"`)) {
        errors.push(`${locale}: homepage missing <a href="${tutorials}">`);
      }
      if (!homeHtml.includes(`href="${stdlibRef}"`) && !homeHtml.includes(`href="${stdlibRef.replace(/\/$/, '')}"`)) {
        errors.push(`${locale}: homepage missing <a href="${stdlibRef}">`);
      }
    }

    if (!learnHtml) errors.push(`${locale}: missing learn hub ${learn}`);
    else {
      if (!learnHtml.includes(`href="${tutorials}"`)) {
        errors.push(`${locale}: learn hub missing <a href="${tutorials}">`);
      }
      if (!learnHtml.includes(`href="${stdlibRef}"`)) {
        errors.push(`${locale}: learn hub missing <a href="${stdlibRef}">`);
      }
      for (const other of LOCALES) {
        if (other === locale) continue;
        const leakedTutorials = localizedPath('/tutorials/', other);
        const leakedStdlib = localizedPath('/learn/stdlib-reference/', other);
        if (learnHtml.includes(`href="${leakedTutorials}"`)) {
          errors.push(`${locale}: learn hub leaks ${leakedTutorials}`);
        }
        if (learnHtml.includes(`href="${leakedStdlib}"`)) {
          errors.push(`${locale}: learn hub leaks ${leakedStdlib}`);
        }
      }
    }

    if (!tutorialsHtml) errors.push(`${locale}: missing tutorials hub ${tutorials}`);
    else {
      const lessonRoutes = sitemapRoutes.filter((route) => {
        const prefix = normalizeRoute(tutorials);
        return route.startsWith(`${prefix}/`) && route.split('/').filter(Boolean).length >= (locale === 'en' ? 3 : 4);
      });
      for (const lesson of lessonRoutes) {
        const href = `${lesson}/`;
        if (!tutorialsHtml.includes(`href="${href}"`) && !tutorialsHtml.includes(`href="${lesson}"`)) {
          errors.push(`${locale}: ${tutorials} missing lesson link ${href}`);
        }
      }
      if (localeOf(tutorials) !== locale) {
        errors.push(`${locale}: tutorials path resolved to the wrong locale`);
      }
    }
  }

  if (errors.length > 0) {
    console.error(`sitemap reachability failed (${errors.length}):`);
    for (const error of errors.slice(0, 160)) console.error(`- ${error}`);
    if (errors.length > 160) console.error(`- ...and ${errors.length - 160} more`);
    process.exit(1);
  }

  console.log(
    `sitemap reachability: ${sitemapRoutes.length}/${sitemapRoutes.length} sitemap URLs reachable from /, ${reachable.size} pages crawled, locale hubs clean`,
  );
}

await run();
