import { lastmodForPathname } from './sitemap-lastmod.mjs';

export const CODE_REPOSITORY = 'https://github.com/Sounio-lang/sounio';

/** Former public name of the language. Visible prose and sameAs only, never alternateName. */
export const FORMER_LANGUAGE_NAME = 'Demetrios';

/** Record URL for sameAs. This repository does not otherwise mention 18040325. */
export const FORMER_RELEASE_URL = 'https://zenodo.org/records/18040325';

/** Person defined on /about/. Software nodes cite this id; they do not repeat the person. */
export const PERSON_ID = 'https://www.souniolang.org/about/#demetrios';

/** Compiler and toolchain. programmingLanguage and codeRepository do not belong here. */
export const SOFTWARE_APPLICATION_ID = 'https://www.souniolang.org/#software';

/** Repository entity. programmingLanguage points at the ComputerLanguage id. */
export const SOFTWARE_SOURCE_CODE_ID = 'https://www.souniolang.org/#source';

/** Canonical URL of the Sounio language entity. */
export const COMPUTER_LANGUAGE_URL = 'https://www.souniolang.org/';

/** Stable id for the language page. Not the About person ids, and not a software node. */
export const COMPUTER_LANGUAGE_ID = 'https://www.souniolang.org/language/#computer-language';

export function isoDateOrNothing(value) {
  if (typeof value !== 'string') return undefined;
  const match = /^(\d{4}-\d{2}-\d{2})$/.exec(value.trim());
  if (!match) return undefined;
  const date = match[1];
  const parsed = new Date(`${date}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return undefined;
  if (parsed.toISOString().slice(0, 10) !== date) return undefined;
  return date;
}

function personRef() {
  return { '@id': PERSON_ID };
}

export function softwareApplication({ description, siteOrigin }) {
  const origin = String(siteOrigin || 'https://www.souniolang.org').replace(/\/$/, '');
  return {
    '@context': 'https://schema.org',
    '@type': 'SoftwareApplication',
    '@id': SOFTWARE_APPLICATION_ID,
    name: 'Sounio',
    sameAs: [FORMER_RELEASE_URL],
    applicationCategory: 'DeveloperApplication',
    operatingSystem: 'Linux x86_64 (committed prebuilt); macOS arm64 (source-built)',
    license: 'https://opensource.org/licenses/Apache-2.0',
    downloadUrl: CODE_REPOSITORY,
    author: personRef(),
    creator: personRef(),
    description,
    url: origin,
    offers: {
      '@type': 'Offer',
      price: '0',
      priceCurrency: 'USD',
    },
  };
}

export function softwareSourceCode() {
  return {
    '@context': 'https://schema.org',
    '@type': 'SoftwareSourceCode',
    '@id': SOFTWARE_SOURCE_CODE_ID,
    name: 'Sounio',
    sameAs: [FORMER_RELEASE_URL],
    codeRepository: CODE_REPOSITORY,
    programmingLanguage: { '@id': COMPUTER_LANGUAGE_ID },
    license: 'https://opensource.org/licenses/Apache-2.0',
    url: CODE_REPOSITORY,
    author: personRef(),
    creator: personRef(),
  };
}

export function computerLanguage({ description } = {}) {
  const node = {
    '@context': 'https://schema.org',
    '@type': 'ComputerLanguage',
    '@id': COMPUTER_LANGUAGE_ID,
    name: 'Sounio',
    sameAs: [FORMER_RELEASE_URL],
    url: COMPUTER_LANGUAGE_URL,
  };
  if (typeof description === 'string' && description.length > 0) node.description = description;
  return node;
}

export function techArticle({
  headline,
  description,
  url,
  inLanguage,
  dateModified,
  about,
  author,
  isPartOf,
  proficiencyLevel,
  dependencies,
  citation,
}) {
  const article = {
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    publisher: { '@type': 'Organization', name: 'Sounio' },
    headline,
    description,
    inLanguage,
    url,
  };
  const modified = isoDateOrNothing(dateModified);
  if (modified) article.dateModified = modified;
  if (about) article.about = about;
  // Science and tutorial pages do not pass an author. Learn pages that do
  // not name one use the same person. A supplied author wins.
  article.author = author ?? SITE_AUTHOR;
  if (isPartOf) article.isPartOf = isPartOf;
  if (typeof proficiencyLevel === 'string' && proficiencyLevel.length > 0) {
    article.proficiencyLevel = proficiencyLevel;
  }
  if (dependencies !== undefined) article.dependencies = dependencies;
  if (citation) article.citation = citation;
  return article;
}

/** Article author already used on learn pages. No honorific, no credential. */
export const SITE_AUTHOR = {
  '@type': 'Person',
  name: 'Demetrios Chiuratto Agourakis',
  url: 'https://www.souniolang.org/about/',
  sameAs: ['https://orcid.org/0009-0001-8671-8878'],
};

/**
 * JSON-LD author for a visible byline.
 * A Person is emitted only for the site author, spelled exactly.
 * The team byline, and any other byline, is an Organization whose name
 * is the byline text, so the structured name stays the visible one.
 */
export function authorFromByline(byline) {
  const name = String(byline ?? '').replace(/\s+/g, ' ').trim();
  if (name === SITE_AUTHOR.name) return SITE_AUTHOR;
  return {
    '@type': 'Organization',
    name,
  };
}

/**
 * Schema kind for pages that previously emitted no JSON-LD.
 * `article` is TechArticle, `blog` is BlogPosting, `collection` is a hub,
 * `crumbs` is BreadcrumbList only.
 */
export function pageSchemaKind(bare) {
  if (
    bare === '/science/'
    || bare === '/tutorials/'
    || bare === '/insights/'
    || bare === '/releases/'
    || bare === '/packages/'
    || bare === '/showcases/'
  ) {
    return 'collection';
  }
  if (/^\/tutorials\/[^/]+\/$/.test(bare)) return 'collection';
  if (bare === '/install/') return 'article';
  if (/^\/science\/[^/]+\/$/.test(bare)) return 'article';
  if (/^\/tutorials\/[^/]+\/[^/]+\/$/.test(bare)) return 'article';
  if (/^\/insights\/[^/]+\/$/.test(bare)) return 'blog';
  if (
    bare === '/credits/'
    || bare === '/dissertation/'
    || bare === '/scientist/'
    || /^\/packages\/[^/]+\/$/.test(bare)
  ) {
    return 'crumbs';
  }
  return null;
}

export function collectionPage({ name, description, url, inLanguage }) {
  return {
    '@context': 'https://schema.org',
    '@type': 'CollectionPage',
    name,
    description,
    url,
    inLanguage,
  };
}

export function blogPosting({
  headline,
  description,
  url,
  inLanguage,
  datePublished,
  dateModified,
  author,
}) {
  const post = {
    '@context': 'https://schema.org',
    '@type': ['BlogPosting', 'TechArticle'],
    publisher: { '@type': 'Organization', name: 'Sounio' },
    headline,
    description,
    inLanguage,
    url,
  };
  if (author) post.author = author;
  const published = isoDateOrNothing(datePublished);
  if (published) post.datePublished = published;
  const modified = isoDateOrNothing(dateModified);
  if (modified) post.dateModified = modified;
  return post;
}

export function breadcrumbList(crumbs, absolutize) {
  return {
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: crumbs.map((crumb, index) => ({
      '@type': 'ListItem',
      position: index + 1,
      name: crumb.name,
      item: absolutize(crumb.href),
    })),
  };
}

export function buildPageSchemas({
  bare,
  title,
  description,
  canonicalUrl,
  inLanguage,
  siteOrigin,
  breadcrumbs,
  dateModified,
  extra,
  absolutize,
  headline,
  about,
  author,
  isPartOf,
  proficiencyLevel,
  dependencies,
  citation,
  omitSoftwareApplication,
  datePublished,
  pageTitle,
  pathname,
}) {
  // TechArticle dateModified is the sitemap day for this URL (content date or
  // last commit). The build clock is not a date. TechArticle gets no
  // datePublished: those pages have no frontmatter publishedAt or date.
  const articleModified = pathname ? lastmodForPathname(pathname) ?? undefined : undefined;
  const schemas = [];
  if (bare === '/' && !omitSoftwareApplication) schemas.push(softwareApplication({ description, siteOrigin }));
  if (bare === '/' || bare === '/learn/getting-started/') schemas.push(softwareSourceCode());
  if (bare.startsWith('/learn/')) {
    schemas.push(techArticle({
      headline: headline || title,
      description,
      url: canonicalUrl,
      inLanguage,
      dateModified: articleModified,
      about,
      author,
      isPartOf,
      proficiencyLevel,
      dependencies,
      citation,
    }));
  } else {
    const kind = pageSchemaKind(bare);
    const articleHeadline = headline || pageTitle || title;
    if (kind === 'article') {
      schemas.push(techArticle({
        headline: articleHeadline,
        description,
        url: canonicalUrl,
        inLanguage,
        dateModified: articleModified,
        author,
      }));
    } else if (kind === 'blog') {
      schemas.push(blogPosting({
        headline: articleHeadline,
        description,
        url: canonicalUrl,
        inLanguage,
        datePublished,
        dateModified: dateModified || datePublished,
        author,
      }));
    } else if (kind === 'collection') {
      schemas.push(collectionPage({
        name: articleHeadline,
        description,
        url: canonicalUrl,
        inLanguage,
      }));
    }
  }
  if (Array.isArray(breadcrumbs) && breadcrumbs.length > 0) {
    schemas.push(breadcrumbList(breadcrumbs, absolutize));
  }
  for (const block of extra ?? []) schemas.push(block);
  return schemas;
}

export function jsonForScript(value) {
  return JSON.stringify(value).replace(/</g, '\\u003c');
}
