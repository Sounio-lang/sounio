import { FORMER_LANGUAGE_NAME } from './structured-data.mjs';
import { UNCERTAINTY_EN } from './uncertainty-page.mjs';

/**
 * English <title> and meta description for the pages that Search Console
 * showed at positions 5–7 with almost no clicks (audit 27 Oct 2026).
 * Visible headings and localized copy stay where they are; BaseLayout
 * applies this map only when the page locale is English.
 *
 * Lengths are code units, the same count the search-appearance check uses.
 */
export const ENGLISH_SEARCH = {
  '/': {
    title: 'Sounio, a programming language: units, uncertainty',
    description:
      'Metres added to seconds is refused before the program runs, and a Knowledge value carries a standard uncertainty. Sounio 3.0 (pre-release).',
  },
  '/learn/': {
    title: 'Sounio guides: effect system, units, and uncertainty',
    description:
      'Language guides for Sounio: units of measure, the effect system, refinement types, uncertainty propagation, and the self-hosted compiler.',
  },
  '/learn/getting-started/': {
    title: 'Sounio getting started: Linux prebuilt or macOS build',
    description:
      'Open the Sounio demo Codespace, or clone and run hello.sio. Linux x86-64 uses the committed prebuilt; macOS ARM64 builds from source.',
  },
  '/learn/epistemic/': {
    title: 'Uncertainty propagation types in the Sounio language',
    description:
      'Epistemic types treat uncertainty, confidence, and provenance as program data. The guide shows Knowledge values and the checked unwrap boundary.',
  },
  '/learn/compiler/self-hosted/': {
    title: 'Sounio self-hosted compiler: x86-64 ELF without LLVM',
    description:
      'The Sounio compiler runs 12 named -O passes and emits a Linux x86-64 ELF, static unless external relocations exist, with no LLVM and no Cranelift.',
  },
  '/about/roadmap/': {
    title: 'Sounio roadmap: language, runtime, and what is open',
    description:
      'The Sounio roadmap tracks language, runtime, and ecosystem milestones, including runtime and backend work that is still in progress.',
  },
  '/learn/effects/': {
    title: 'Effect System in Sounio: Side Effects in the Signature',
    description:
      'Effect system in Sounio: side effects sit in the function signature. Built-in names form a closed checked list. A caller that omits one is rejected.',
  },
  '/learn/compiler/effect-system/': {
    // The query "effect system" belongs to /learn/effects/. This title leads
    // with compiler internals so the contributor page does not bid on it.
    title: 'Sounio compiler internals: effect checker source map',
    description:
      'Compiler internals for contributors. How Sounio checks declared effects: source map of self-hosted/check/effects.sio and what handlers do today.',
    // last_validated on en/compiler/effect-system.mdx. Not a release version.
    dateModified: '2026-10-29',
  },
  '/learn/epistemic/uncertainty/': {
    title: UNCERTAINTY_EN.documentTitle,
    description: UNCERTAINTY_EN.description,
  },
  '/learn/examples/': {
    title: 'Sounio examples: uncertainty and Knowledge types',
    description:
      'Sounio 3.0 (pre-release) examples the compiler checks: a Knowledge COVID kernel, vancomycin uncertainty, and a compile-fail that rejects low confidence.',
  },
  '/learn/language/units-and-uncertainty/': {
    title: 'Units checking in a programming language: Sounio, F#, Numbat',
    description:
      'Sounio checks units at compile time and propagates GUM uncertainty with Knowledge<T>. Short table: what F#, Numbat, Frink and Apsi check, and when.',
  },
};

/**
 * English units-and-uncertainty page.
 * The search title stays in ENGLISH_SEARCH. The visible H1 and the
 * TechArticle headline stay on this H1. The lede is the first paragraph
 * under that H1.
 */
export const UNITS_PAGE = {
  h1: 'Units and uncertainty: compile-time unit checking in Sounio',
  lede:
    'Yes. F# checks units of measure at compile time (erased at run time). Numbat checks dimensions before the program starts. Apsi checks a unit error before running when it can be proved, and at run time otherwise, with first-order correlated uncertainty on the measured value. Frink tracks units at run time. Sounio refuses m + s at compile time with error[E041]. Knowledge<T> carries first-order standard uncertainty (JCGM 100:2008): on the committed prebuilt, variance_of after .value; arithmetic on two Knowledge values is refused.',
  fsharpDoc: 'https://fsharp.github.io/fslang-spec/units-of-measure/',
  numbatDoc: 'https://numbat.dev/docs/advanced/type-system/',
  frinkDoc: 'https://frinklang.org/',
  apsiUnitsDoc: 'https://apsi.dev/docs/language#10-physical-units',
  apsiUncertaintyDoc: 'https://apsi.dev/docs/language#11-measurement-uncertainty',
  unitsReference: '/learn/units/',
  toolsCompared: '/learn/epistemic/uncertainty-tools-compared/',
};

/** Approved S1 copy for the English self-hosted compiler page. */
export const SELF_HOSTED_PAGE = {
  h1: 'Sounio self-hosted compiler',
  lede: 'The Sounio compiler is written in Sounio (.sio). It parses, type-checks, lowers to IR, runs the 12 named passes of the -O cleanup listed on this page, and emits a Linux x86-64 ELF that is static unless the program has external relocations, with no LLVM and no Cranelift on that path. Linux x86-64 is the default shipped target.',
  crumbs: ['Learn', 'Compiler', 'Self-hosted compiler'],
  author: {
    '@type': 'Person',
    name: 'Demetrios Chiuratto Agourakis',
    url: 'https://www.souniolang.org/about/',
    sameAs: ['https://orcid.org/0009-0001-8671-8878'],
  },
  about: {
    '@type': 'SoftwareApplication',
    name: 'Sounio',
    alternateName: FORMER_LANGUAGE_NAME,
  },
};

/**
 * Contributor page at /learn/compiler/effect-system/.
 * The visible H1 and the TechArticle headline stay on compiler internals.
 * The search title stays in ENGLISH_SEARCH and must not lead with "effect system".
 */
export const EFFECT_CHECKER_PAGE = {
  h1: 'Compiler internals: the Sounio effect checker',
  calloutHref: '/learn/effects/',
  calloutLink: 'Effect System guide',
  calloutBefore: "Looking for how to use Sounio's effect system in your code? Start with the ",
  calloutAfter: '. This page documents the compiler internals for contributors.',
};

/** Approved copy for the English effect-system hub. The search title stays in ENGLISH_SEARCH. */
export const EFFECTS_PAGE = {
  h1: 'Effect system: side effects in the function signature',
  lede: 'An effect system tracks what a function may do besides returning a value and records that in its type. This page is that contract for learners of Sounio: effects are written in the signature, and a caller that omits a callee effect is rejected at compile time. Compiler internals are a separate source map.',
  author: {
    '@type': 'Person',
    name: 'Demetrios Chiuratto Agourakis',
    url: 'https://www.souniolang.org/about/',
    sameAs: ['https://orcid.org/0009-0001-8671-8878'],
  },
  about: [
    {
      '@type': 'Thing',
      name: 'Effect system',
      sameAs: 'https://en.wikipedia.org/wiki/Effect_system',
    },
  ],
  isPartOf: {
    '@type': 'WebSite',
    name: 'Sounio',
    url: 'https://www.souniolang.org/',
  },
  proficiencyLevel: 'Intermediate',
  dependencies: [],
  dateModified: '2026-11-06',
};

/**
 * Spanish learn hub. The nav label "Aprender — Sounio" was a second result
 * for the query "sounio", next to the homepage. The visible H1 stays the
 * journey line; only the document title and meta description change.
 */
export const SPANISH_SEARCH = {
  '/learn/': {
    title: 'Guías de Sounio: efectos, unidades e incertidumbre',
    description:
      'Guías del lenguaje Sounio: unidades de medida, el sistema de efectos, tipos de refinamiento, propagación de incertidumbre y el compilador autoalojado.',
  },
};

export function englishSearchFor(barePath, locale) {
  if (locale !== 'en') return undefined;
  return ENGLISH_SEARCH[barePath];
}

export function searchCopyFor(barePath, locale) {
  if (locale === 'en') return ENGLISH_SEARCH[barePath];
  if (locale === 'es') return SPANISH_SEARCH[barePath];
  return undefined;
}

const COMPILER_VERSION = /v0\.80|v0\.99|v0\.100|v1\.0/;

const SEARCH_COPY = [
  ...Object.entries(ENGLISH_SEARCH),
  ...Object.entries(SPANISH_SEARCH).map(([pathName, copy]) => [`es:${pathName}`, copy]),
];

for (const [page, copy] of SEARCH_COPY) {
  // /learn/examples/ is 48: the title has to keep the word "examples"
  // and still name uncertainty and Knowledge. The version phrase is
  // in the meta description. Every other page, including Spanish, stays in 50–60.
  const titleMin = page === '/learn/examples/' ? 48 : 50;
  if (copy.title.length < titleMin || copy.title.length > 60) {
    throw new Error(`${page} title length ${copy.title.length} is outside ${titleMin}–60`);
  }
  if (copy.description.length < 120 || copy.description.length > 155) {
    throw new Error(`${page} description length ${copy.description.length} is outside 120–155`);
  }
  if (COMPILER_VERSION.test(copy.title) || COMPILER_VERSION.test(copy.description)) {
    throw new Error(`${page} title or description names a compiler version`);
  }
}
