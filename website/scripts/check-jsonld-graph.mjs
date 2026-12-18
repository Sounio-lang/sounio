/**
 * JSON-LD graph for the home page, /about/, getting-started, and every
 * other built page that emits the same software or language nodes.
 *
 * Fails when alternateName is "Demetrios", when SoftwareApplication carries
 * programmingLanguage or codeRepository, when an @id does not resolve to a
 * node defined on the site, or when a Person node contains a credential.
 *
 * Vocabulary check: validator.schema.org when every in-scope page gets a
 * JSON response; otherwise the schema.org vocabulary, applied locally.
 * `--local` skips the remote validator. The summary line names which one ran.
 *
 *   node scripts/check-jsonld-graph.mjs --self-test
 */
import assert from 'node:assert/strict';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { chdir } from 'node:process';
import { fileURLToPath } from 'node:url';
import {
  CODE_REPOSITORY,
  COMPUTER_LANGUAGE_ID,
  COMPUTER_LANGUAGE_URL,
  PERSON_ID,
  computerLanguage,
  softwareApplication,
  softwareSourceCode,
} from '../src/lib/structured-data.mjs';

const website = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
chdir(website);
const { LOCALES, barePath, isRedirectPath, localeFromPath, localizedPath } = await import('../src/lib/seo-locales.mjs');

const dist = path.join(website, 'dist');
const DIONISIO_ID = 'https://www.souniolang.org/about/#dionisio';
const REQUIRED_BARES = ['/', '/about/', '/learn/getting-started/'];
const GRAPH_TYPES = new Set(['SoftwareApplication', 'SoftwareSourceCode', 'ComputerLanguage']);
const CREDENTIAL = /\b(?:doctor|physician|PhD|MD)\b|\bDr\./i;
const VERSION = /\b(?:v\d+\.\d+(?:\.\d+)?|\d+\.\d+\.\d+)\b/;
const ALLOWED_VERSION = 'Sounio 3.0 (pre-release)';
const PERSON_SAME_AS = [
  'https://orcid.org/0009-0001-8671-8878',
  'https://github.com/agourakis82',
  'https://www.linkedin.com/in/demetrios-chiuratto-agourakis-50b8a9169',
  'https://huggingface.co/chiuratto-AIgourakis',
];
const SCHEMA_VOCABULARY = 'https://schema.org/version/latest/schemaorg-current-https.jsonld';
const VALIDATOR = 'https://validator.schema.org/validate?output=json';

function typesOf(node) {
  const value = node['@type'];
  if (typeof value === 'string') return [value];
  if (Array.isArray(value)) return value.filter((item) => typeof item === 'string');
  return [];
}

function eachNode(value, visit) {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (const item of value) eachNode(item, visit);
    return;
  }
  visit(value);
  for (const child of Object.values(value)) eachNode(child, visit);
}

function nodesOf(blocks, type) {
  const found = [];
  eachNode(blocks, (node) => {
    if (typesOf(node).includes(type)) found.push(node);
  });
  return found;
}

function isDefinition(node) {
  return Object.keys(node).some((key) => key !== '@id' && key !== '@type' && key !== '@context');
}

function idList(value) {
  const items = Array.isArray(value) ? value : [value];
  const ids = [];
  for (const item of items) {
    if (item && typeof item === 'object' && typeof item['@id'] === 'string') ids.push(item['@id']);
  }
  return ids;
}

function alternateNames(node) {
  const names = [];
  const alt = node.alternateName;
  if (typeof alt === 'string') names.push(alt);
  else if (Array.isArray(alt)) {
    for (const item of alt) if (typeof item === 'string') names.push(item);
  }
  return names;
}

function credentialText(value) {
  if (typeof value === 'string') return CREDENTIAL.test(value);
  if (Array.isArray(value)) return value.some(credentialText);
  if (value && typeof value === 'object') return Object.values(value).some(credentialText);
  return false;
}

function versionText(node) {
  return VERSION.test(JSON.stringify(node).replaceAll(ALLOWED_VERSION, ''));
}

function remember(map, key, route) {
  const routes = map.get(key);
  if (routes) routes.push(route);
  else map.set(key, [route]);
}

export function graphIssues(pages) {
  const errors = [];
  const defined = new Map();
  const mentioned = new Map();

  for (const page of pages) {
    eachNode(page.blocks, (node) => {
      if (!('@id' in node)) return;
      const id = node['@id'];
      if (typeof id !== 'string' || id.length === 0) {
        errors.push(`${page.route}: @id is not a string`);
        return;
      }
      remember(mentioned, id, page.route);
      if (isDefinition(node)) remember(defined, id, page.route);
    });
  }
  for (const [id, routes] of mentioned) {
    if (!defined.has(id)) {
      errors.push(`${routes[0]}: @id ${id} does not resolve to a node defined on the site`);
    }
  }

  for (const page of pages) {
    eachNode(page.blocks, (node) => {
      for (const name of alternateNames(node)) {
        if (name === 'Demetrios') errors.push(`${page.route}: alternateName Demetrios`);
      }
      if (typesOf(node).includes('Person')) {
        if ('honorificPrefix' in node || 'honorificSuffix' in node) {
          errors.push(`${page.route}: Person carries an honorific`);
        }
        if (credentialText(node)) errors.push(`${page.route}: Person node contains a credential`);
      }
      if (GRAPH_TYPES.has(typesOf(node)[0]) && versionText(node)) {
        errors.push(`${page.route}: ${typesOf(node)[0]} names a version other than ${ALLOWED_VERSION}`);
      }
    });

    for (const app of nodesOf(page.blocks, 'SoftwareApplication')) {
      if ('programmingLanguage' in app) errors.push(`${page.route}: SoftwareApplication.programmingLanguage`);
      if ('codeRepository' in app) errors.push(`${page.route}: SoftwareApplication.codeRepository`);
    }

    if (page.bare === '/language/' || nodesOf(page.blocks, 'ComputerLanguage').length > 0) {
      for (const language of nodesOf(page.blocks, 'ComputerLanguage')) {
        if (language.name !== 'Sounio') errors.push(`${page.route}: ComputerLanguage.name`);
        if (language.url !== COMPUTER_LANGUAGE_URL) errors.push(`${page.route}: ComputerLanguage.url`);
        if (language['@id'] !== COMPUTER_LANGUAGE_ID) errors.push(`${page.route}: ComputerLanguage.@id`);
        if ('alternateName' in language) errors.push(`${page.route}: ComputerLanguage.alternateName`);
      }
    }

    if (!REQUIRED_BARES.includes(page.bare)) continue;
    const sources = nodesOf(page.blocks, 'SoftwareSourceCode');
    const apps = nodesOf(page.blocks, 'SoftwareApplication');
    if (sources.length !== 1) errors.push(`${page.route}: expected one SoftwareSourceCode, found ${sources.length}`);
    const source = sources[0];
    if (source) {
      if (source.codeRepository !== CODE_REPOSITORY) errors.push(`${page.route}: SoftwareSourceCode.codeRepository`);
      if (source.programmingLanguage?.['@id'] !== COMPUTER_LANGUAGE_ID) {
        errors.push(`${page.route}: SoftwareSourceCode.programmingLanguage`);
      }
      if (!idList(source.author).includes(PERSON_ID) || !idList(source.creator).includes(PERSON_ID)) {
        errors.push(`${page.route}: SoftwareSourceCode is not linked to ${PERSON_ID}`);
      }
    }
    if (page.bare === '/learn/getting-started/') {
      if (apps.length !== 0) errors.push(`${page.route}: getting-started must not emit SoftwareApplication`);
    } else if (apps.length !== 1) {
      errors.push(`${page.route}: expected one SoftwareApplication, found ${apps.length}`);
    }
    const app = apps[0];
    if (app && page.bare !== '/learn/getting-started/') {
      for (const field of ['name', 'applicationCategory', 'operatingSystem', 'url', 'offers']) {
        if (app[field] == null) errors.push(`${page.route}: SoftwareApplication.${field} missing`);
      }
      if (app.name !== 'Sounio') errors.push(`${page.route}: SoftwareApplication.name`);
      if (!idList(app.author).includes(PERSON_ID) || !idList(app.creator).includes(PERSON_ID)) {
        errors.push(`${page.route}: SoftwareApplication is not linked to ${PERSON_ID}`);
      }
    }
  }

  const languages = [];
  for (const page of pages) languages.push(...nodesOf(page.blocks, 'ComputerLanguage'));
  if (languages.length === 0) errors.push('site defines no ComputerLanguage node');
  if (!defined.has(PERSON_ID)) errors.push(`${PERSON_ID} is not defined on the site`);
  return errors;
}

function sameList(actual, expected) {
  return Array.isArray(actual) && actual.length === expected.length && actual.every((item, index) => item === expected[index]);
}

function aboutPersonIssues(pages) {
  const errors = [];
  for (const page of pages) {
    if (page.bare !== '/about/') continue;
    const people = nodesOf(page.blocks, 'Person');
    const person = people.find((node) => node['@id'] === PERSON_ID);
    if (!person) {
      errors.push(`${page.route}: missing Person ${PERSON_ID}`);
      continue;
    }
    if (person.name !== 'Demetrios Chiuratto Agourakis') errors.push(`${page.route}: Person.name`);
    if (person.url !== 'https://www.souniolang.org/about/') errors.push(`${page.route}: Person.url`);
    if (typeof person.description !== 'string' || person.description.trim().length === 0) {
      errors.push(`${page.route}: Person.description`);
    }
    if (person.affiliation?.name !== 'Pontifícia Universidade Católica de São Paulo') {
      errors.push(`${page.route}: Person.affiliation`);
    }
    if (person.alumniOf?.name !== 'Escola Superior de Química Oswaldo Cruz') {
      errors.push(`${page.route}: Person.alumniOf`);
    }
    if (!sameList(person.sameAs, PERSON_SAME_AS)) errors.push(`${page.route}: Person.sameAs`);
    const dionisio = people.find((node) => node['@id'] === DIONISIO_ID);
    if (!dionisio || dionisio.name !== 'Dionisio Chiuratto Agourakis' || !sameList(dionisio.sameAs, ['https://orcid.org/0009-0000-4863-9143'])) {
      errors.push(`${page.route}: Dionisio Person facts changed`);
    }
  }
  return errors;
}

function expandTerm(term, context) {
  if (typeof term !== 'string') return '';
  if (term.startsWith('http://') || term.startsWith('https://')) return term;
  const colon = term.indexOf(':');
  if (colon > 0) {
    const base = context?.[term.slice(0, colon)];
    if (typeof base === 'string') return base + term.slice(colon + 1);
  }
  return term;
}

function idValues(value, context) {
  if (typeof value === 'string') return [expandTerm(value, context)];
  if (Array.isArray(value)) return value.flatMap((item) => idValues(item, context));
  if (value && typeof value === 'object' && typeof value['@id'] === 'string') {
    return [expandTerm(value['@id'], context)];
  }
  return [];
}

export function indexVocabulary(data) {
  const context = data['@context'];
  const parents = new Map();
  const domains = new Map();
  const classes = new Set();
  for (const node of data['@graph'] ?? []) {
    if (!node || typeof node['@id'] !== 'string') continue;
    const id = expandTerm(node['@id'], context);
    const types = idValues(node['@type'], context);
    if (types.includes('http://www.w3.org/2000/01/rdf-schema#Class')) classes.add(id);
    const supers = idValues(node['rdfs:subClassOf'], context);
    if (supers.length > 0) parents.set(id, supers);
    const domain = idValues(node['schema:domainIncludes'], context);
    if (domain.length > 0) domains.set(id, new Set(domain));
  }
  const cache = new Map();
  function ancestors(typeId, stack = new Set()) {
    if (cache.has(typeId)) return cache.get(typeId);
    if (stack.has(typeId)) return new Set([typeId]);
    stack.add(typeId);
    const found = new Set([typeId]);
    for (const parent of parents.get(typeId) ?? []) {
      for (const item of ancestors(parent, stack)) found.add(item);
    }
    stack.delete(typeId);
    cache.set(typeId, found);
    return found;
  }
  function typeIdOf(name) {
    if (name.startsWith('http://') || name.startsWith('https://')) return name;
    return `https://schema.org/${name}`;
  }
  function classify(typeName, property) {
    const typeId = typeIdOf(typeName);
    if (!classes.has(typeId)) return 'unknown-type';
    const propertyId = typeIdOf(property);
    const domain = domains.get(propertyId);
    if (!domain) return 'unknown-property';
    for (const candidate of ancestors(typeId)) {
      if (domain.has(candidate)) return 'ok';
    }
    return 'wrong-domain';
  }
  return { classify };
}

export function vocabularyIssues(pages, vocabulary) {
  const errors = [];
  const warnings = [];
  for (const page of pages) {
    eachNode(page.blocks, (node) => {
      const types = typesOf(node);
      if (types.length === 0) return;
      for (const typeName of types) {
        if (vocabulary.classify(typeName, 'name') === 'unknown-type') {
          errors.push(`${page.route}: unknown type ${typeName}`);
        }
      }
      for (const key of Object.keys(node)) {
        if (key.startsWith('@')) continue;
        const verdicts = types.map((typeName) => vocabulary.classify(typeName, key));
        if (verdicts.every((verdict) => verdict === 'unknown-type')) continue;
        if (verdicts.includes('ok')) continue;
        const verdict = verdicts.find((item) => item !== 'ok') ?? 'unknown-property';
        const message = `${page.route}: ${types.join('/')} ${key} (${verdict})`;
        if (verdict === 'unknown-type') errors.push(message);
        else warnings.push(message);
      }
    });
  }
  return { errors, warnings };
}

export function parseValidatorBody(raw) {
  const text = raw.trimStart().startsWith(")]}'") ? raw.trimStart().slice(4).trimStart() : raw;
  return JSON.parse(text);
}

function jsonLd(html) {
  const blocks = [];
  for (const match of html.matchAll(/<script\b[^>]*type="application\/ld\+json"[^>]*>([\s\S]*?)<\/script>/gi)) {
    blocks.push(JSON.parse(match[1]));
  }
  return blocks;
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

async function remoteValidate(pages) {
  let errors = 0;
  let warnings = 0;
  const problems = [];
  for (const page of pages) {
    let response;
    try {
      response = await fetch(VALIDATOR, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded', Accept: 'application/json' },
        body: new URLSearchParams({ html: page.html }),
        signal: AbortSignal.timeout(45000),
      });
    } catch (error) {
      return { ok: false, reason: error instanceof Error ? error.message : String(error) };
    }
    if (!response.ok) return { ok: false, reason: `HTTP ${response.status}` };
    let body;
    try {
      body = parseValidatorBody(await response.text());
    } catch {
      return { ok: false, reason: 'response was not JSON' };
    }
    if (typeof body.totalNumErrors !== 'number' || typeof body.totalNumWarnings !== 'number') {
      return { ok: false, reason: 'response omitted totals' };
    }
    errors += body.totalNumErrors;
    warnings += body.totalNumWarnings;
    if (body.totalNumErrors !== 0 || body.totalNumWarnings !== 0) {
      const detail = (body.errors ?? []).map((item) => `${item.errorType}: ${(item.args ?? []).join(' ')}`).join('; ');
      problems.push(`${page.route}: ${body.totalNumErrors} errors, ${body.totalNumWarnings} warnings${detail ? ` (${detail})` : ''}`);
    }
  }
  return { ok: true, engine: 'validator.schema.org', errors, warnings, problems };
}

async function localValidate(pages) {
  let response;
  try {
    response = await fetch(SCHEMA_VOCABULARY, { signal: AbortSignal.timeout(45000) });
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
  if (!response.ok) return { ok: false, reason: `vocabulary HTTP ${response.status}` };
  const vocabulary = indexVocabulary(await response.json());
  const found = vocabularyIssues(pages, vocabulary);
  return {
    ok: true,
    engine: 'local-schema.org-vocabulary',
    errors: found.errors.length,
    warnings: found.warnings.length,
    problems: [...found.errors, ...found.warnings],
  };
}

function selfTest() {
  const person = {
    '@type': 'Person',
    '@id': PERSON_ID,
    name: 'Demetrios Chiuratto Agourakis',
    description: 'Creator and main author of the Sounio programming language.',
  };
  const language = computerLanguage({ description: 'Authoritative tour of Sounio.' });
  const home = {
    route: '/',
    bare: '/',
    locale: 'en',
    blocks: [softwareApplication({ description: 'Home', siteOrigin: 'https://www.souniolang.org' }), softwareSourceCode()],
  };
  const about = {
    route: '/about/',
    bare: '/about/',
    locale: 'en',
    blocks: [{ '@context': 'https://schema.org', '@graph': [person, language, softwareSourceCode(), softwareApplication({ description: 'About', siteOrigin: 'https://www.souniolang.org' })] }],
  };
  const started = { route: '/learn/getting-started/', bare: '/learn/getting-started/', locale: 'en', blocks: [softwareSourceCode()] };
  const languagePage = { route: '/language/', bare: '/language/', locale: 'en', blocks: [language] };
  const site = [home, about, started, languagePage];
  assert.deepEqual(graphIssues(site), []);

  const named = structuredClone(site);
  named[3].blocks[0].alternateName = 'Demetrios';
  assert.equal(graphIssues(named).some((error) => error.includes('alternateName Demetrios')), true);

  const wrongApp = structuredClone(home);
  wrongApp.blocks[0].programmingLanguage = 'Sounio';
  wrongApp.blocks[0].codeRepository = CODE_REPOSITORY;
  assert.equal(graphIssues([wrongApp, about, started, languagePage]).some((error) => error.includes('SoftwareApplication.programmingLanguage')), true);
  assert.equal(graphIssues([wrongApp, about, started, languagePage]).some((error) => error.includes('SoftwareApplication.codeRepository')), true);

  const dangling = structuredClone(started);
  dangling.blocks[0].author = { '@id': 'https://www.souniolang.org/about/#missing' };
  assert.equal(graphIssues([home, about, dangling, languagePage]).some((error) => error.includes('does not resolve')), true);

  const doctor = structuredClone(about);
  doctor.blocks[0]['@graph'][0].name = 'Dr. Demetrios Chiuratto Agourakis';
  assert.equal(graphIssues([home, doctor, started, languagePage]).some((error) => error.includes('credential')), true);
  const doctorate = structuredClone(about);
  doctorate.blocks[0]['@graph'][0].description = 'PhD student and creator of Sounio.';
  assert.equal(graphIssues([home, doctorate, started, languagePage]).some((error) => error.includes('credential')), true);
  const localized = structuredClone(about);
  localized.blocks[0]['@graph'][0].description = 'MSc, PUC-SP; ιατρική εκπαίδευση στο São Leopoldo Mandic.';
  assert.equal(graphIssues([home, localized, started, languagePage]).some((error) => error.includes('credential')), false);

  const vocabulary = indexVocabulary({
    '@context': { schema: 'https://schema.org/', rdfs: 'http://www.w3.org/2000/01/rdf-schema#' },
    '@graph': [
      { '@id': 'schema:Thing', '@type': 'rdfs:Class' },
      { '@id': 'schema:CreativeWork', '@type': 'rdfs:Class', 'rdfs:subClassOf': { '@id': 'schema:Thing' } },
      { '@id': 'schema:SoftwareApplication', '@type': 'rdfs:Class', 'rdfs:subClassOf': { '@id': 'schema:CreativeWork' } },
      { '@id': 'schema:SoftwareSourceCode', '@type': 'rdfs:Class', 'rdfs:subClassOf': { '@id': 'schema:CreativeWork' } },
      { '@id': 'schema:name', '@type': 'rdf:Property', 'schema:domainIncludes': { '@id': 'schema:Thing' } },
      { '@id': 'schema:programmingLanguage', '@type': 'rdf:Property', 'schema:domainIncludes': { '@id': 'schema:SoftwareSourceCode' } },
      { '@id': 'schema:codeRepository', '@type': 'rdf:Property', 'schema:domainIncludes': { '@id': 'schema:SoftwareSourceCode' } },
    ],
  });
  assert.equal(vocabulary.classify('SoftwareApplication', 'name'), 'ok');
  assert.equal(vocabulary.classify('SoftwareApplication', 'programmingLanguage'), 'wrong-domain');
  assert.equal(vocabulary.classify('SoftwareSourceCode', 'codeRepository'), 'ok');
  const local = vocabularyIssues([{
    route: '/toy/',
    blocks: [{ '@type': 'SoftwareApplication', name: 'Sounio', programmingLanguage: 'Sounio', codeRepository: CODE_REPOSITORY }],
  }], vocabulary);
  assert.equal(local.warnings.some((warning) => warning.includes('programmingLanguage')), true);
  assert.equal(local.warnings.some((warning) => warning.includes('codeRepository')), true);
  assert.equal(local.errors.length, 0);
  const parsed = parseValidatorBody(")]}'\n{\"totalNumErrors\":0,\"totalNumWarnings\":0}");
  assert.equal(parsed.totalNumErrors, 0);
  assert.equal(parsed.totalNumWarnings, 0);
}

function scopePages(pages) {
  return pages.filter((page) => REQUIRED_BARES.includes(page.bare) || page.bare === '/language/' || [...GRAPH_TYPES].some((type) => nodesOf(page.blocks, type).length > 0));
}

async function main() {
  if (process.argv.includes('--self-test')) selfTest();
  try {
    await stat(dist);
  } catch {
    console.error('dist/ is missing; run npm run build first');
    process.exit(1);
  }

  const pages = [];
  const errors = [];
  for await (const file of walk(dist)) {
    if (!file.endsWith('.html')) continue;
    const route = webPath(path.relative(dist, file));
    if (!route || isRedirectPath(route)) continue;
    const html = await readFile(file, 'utf8');
    let blocks;
    try {
      blocks = jsonLd(html);
    } catch (error) {
      errors.push(`${route}: invalid JSON-LD (${error instanceof Error ? error.message : String(error)})`);
      continue;
    }
    pages.push({
      route,
      bare: barePath(route),
      locale: localeFromPath(route),
      html,
      blocks,
    });
  }

  for (const locale of LOCALES) {
    for (const bare of [...REQUIRED_BARES, '/language/']) {
      const route = localizedPath(bare, locale);
      if (!pages.some((page) => page.route === route)) errors.push(`missing built page ${route}`);
    }
  }

  errors.push(...graphIssues(pages));
  errors.push(...aboutPersonIssues(pages));
  const scoped = scopePages(pages);
  if (scoped.length === 0) errors.push('no JSON-LD pages in scope');

  let vocabulary = null;
  if (errors.length === 0 && process.argv.includes('--local')) {
    const local = await localValidate(scoped);
    if (!local.ok) errors.push(`schema.org vocabulary unavailable (${local.reason})`);
    else vocabulary = local;
  } else if (errors.length === 0) {
    const remote = await remoteValidate(scoped);
    if (remote.ok) vocabulary = remote;
    else {
      const local = await localValidate(scoped);
      if (!local.ok) {
        errors.push(`schema.org vocabulary unavailable (${remote.reason}; ${local.reason})`);
      } else {
        vocabulary = { ...local, note: remote.reason };
      }
    }
  }

  if (vocabulary) {
    errors.push(...vocabulary.problems);
    const note = vocabulary.note ? ` fallback=${vocabulary.note}` : '';
    console.log(`jsonld-graph: pages=${scoped.length} engine=${vocabulary.engine} errors=${vocabulary.errors} warnings=${vocabulary.warnings}${note}`);
  }
  if (errors.length > 0) {
    for (const error of errors) console.error(error);
    process.exit(1);
  }
}

await main();
