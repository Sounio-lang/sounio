import { PERSON_ID, SITE_AUTHOR, SOFTWARE_APPLICATION_ID } from './structured-data.mjs';
import { UNCERTAINTY_EN } from './uncertainty-page.mjs';

/**
 * English <title> and meta description for the pages that Search Console
 * showed at positions 5–7 with almost no clicks (audit 27 Oct 2026).
 * Visible headings and localized copy stay where they are; BaseLayout
 * applies this map only when the page locale is English.
 *
 * Lengths are code units, the same count the search-appearance check uses.
 * Priority pages stay in 50–60 and 120–155. The snippet pages stay in 30–60
 * and 70–160, which is the indexable English range.
 */
export const ENGLISH_SEARCH = {
  '/': {
    // Query phrase first, with nothing between the two words. "Epistemic
    // state" is the type-system distinction; uncertainty is named in the
    // description, where units of measure fit as well.
    title: 'Sounio programming language: units and epistemic state',
    description:
      'The Sounio programming language checks units of measure, uncertainty and epistemic state in the type system. Sounio 3.0 (pre-release).',
  },
  '/learn/': {
    title: 'Sounio guides: effect system, units, and uncertainty',
    description:
      'Language guides for Sounio: units of measure, the effect system, refinement types, uncertainty propagation, and the self-hosted compiler.',
  },
  '/learn/getting-started/': {
    title: 'Sounio getting started: install and write your first program',
    description:
      'Clone, check, and run examples/hello.sio. Linux x86-64 uses the committed prebuilt. Units and uncertainty are checked in the type system.',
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
    // T1 "Effect system: Sounio checker source map" is 40 characters.
    // This URL is in PRIORITY_ENGLISH, which requires 50–60. That gate stays.
    // T2 is the title that satisfies it.
    title: 'Effect system in Sounio: declared effects explained',
    description:
      'Effect system: side effects in the type. Sounio checks declared with clauses at compile time (E035). Source map; start with the Effect system guide.',
    // last_validated on en/compiler/effect-system.mdx. Not a release version.
    // TechArticle.dateModified is the sitemap lastmod (later of this day and
    // the content file's git day). See sitemap-lastmod.mjs.
    dateModified: '2026-12-07',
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

  // Snippet copy for English pages whose rendered title or description was
  // outside 30–60 / 70–160. BaseLayout applies this only for locale en, so
  // the visible H1 and the non-English pages stay as they are. Wording is
  // taken from the page that already ships.
  "/about/vision/": {
    title: "Sounio vision: four acts on epistemic computing",
    description: "Four acts on epistemic computing: from measurement chaos to compile-time certainty.",
  },
  "/compiler/": {
    title: "Sounio Compiler \u2014 Architecture & Self-Hosting",
    description: "souc is written in Sounio and bootstrapped through three stages. Stage 2 and Stage 3 binaries are SHA-256 identical. Shipped target: Linux x86-64 static ELF.",
  },
  "/dissertation/": {
    title: "Dissertation \u2014 Rapamycin / Cypher DES PBPK \u2014 Sounio",
    description: "Interactive 3D visualization of the rapamycin drug-eluting-stent 14-compartment PBPK dissertation, with GUM-through-ODE and compile-time confidence gates.",
  },
  "/insights/": {
    title: "Sounio insights: releases and engineering notes",
    description: "Product releases, deep technical writing, and domain-facing guidance for teams building confidence-aware software.",
  },
  "/insights/covid-kernel-and-clinical-safety/": {
    title: "Sounio examples: COVID kernel and vancomycin gate",
    description: "Two production-facing Sounio examples now highlighted across Learn and Science: temporal policy kernels and compile-time clinical safety refusal.",
  },
  "/insights/self-hosted-optimizer-deep-dive/": {
    title: "Sounio native compiler: 60 optimization sprints",
    description: "A walk through 60 sprints that built Sounio's optimizing native backend: constant folding, dead-code elimination, and 347 self-tests.",
  },
  "/install/": {
    title: "Install Sounio: Codespace, Linux, or macOS",
    description: "Open the demo Codespace, or clone and run examples/hello.sio. Linux x86-64 has a committed prebuilt. macOS ARM64 builds from source. Windows has no path.",
  },
  "/language/": {
    title: "Sounio language tour: types, effects, compiler",
    description: "Authoritative tour of Sounio: epistemic types, effects, compiler, and runtime.",
  },
  "/learn/compiler/": {
    title: "Sounio compiler internals: frontend, IRs, backends",
    description: "A guided map of the `souc` compiler: frontend, type checking, IRs, and backends.",
  },
  "/learn/compiler/codegen/": {
    title: "Sounio code generation: native x86-64 ELF",
    description: "Backends and lowering: native x86-64 ELF (the only shipped target), the GPU/PTX skeleton, drafts, and debug info.",
  },
  "/learn/compiler/lexer-parser/": {
    title: "Sounio lexer and parser: source becomes an AST",
    description: "How `.sio` source becomes an AST: Logos tokens, spans, and the recursive descent parser.",
  },
  "/learn/compiler/scientific-features/": {
    title: "Sounio scientific features in compiler and stdlib",
    description: "How the compiler and stdlib support scientific computing: hypercomplex algebra, ODE/PDE hooks, and domain modules.",
  },
  "/learn/compiler/type-system/": {
    title: "Sounio type system: effects, units, ownership",
    description: "Bidirectional type checking with effects, units, ownership/multiplicity, and epistemic-aware typing.",
  },
  "/learn/effects/custom/": {
    title: "Sounio custom effects: parsed, not implemented",
    description: "User-declared effects are parsed, not implemented. The checked effects are the closed built-in set.",
  },
  "/learn/effects/io/": {
    title: "Sounio IO effect: console and filesystem I/O",
    description: "Console and filesystem I/O, tracked with the IO effect. Console output in public examples belongs under with IO.",
  },
  "/learn/epistemic/knowledge/": {
    title: "Sounio Knowledge<T>: explicit unwrap, no silent loss",
    description: "Sounio\u2019s epistemic value type: explicit unwrap, no silent loss of uncertainty.",
  },
  "/learn/epistemic/provenance/": {
    title: "Sounio provenance: where a value came from",
    description: "Where data came from, and how it was transformed. Provenance is part of a value's meaning, not an after-the-fact annotation.",
  },
  "/learn/feature-status/": {
    title: "Sounio feature status for the stdlib and language",
    description: "Implementation status for Sounio's standard library and language features",
  },
  "/learn/getting-started/first-program/": {
    title: "Sounio first program: structs and field access",
    description: "Explore structs and field access with a complete repository example, examples/native/struct_basic.sio.",
  },
  "/learn/getting-started/hello-world/": {
    title: "Sounio hello world: write and run a program",
    description: "Write your first Sounio program. Complete platform setup, then check and run examples/hello.sio.",
  },
  "/learn/gpu/": {
    title: "Sounio GPU programming: checked artifact status",
    description: "The checked GPU artifact, verified GPU syntax, and attested backend status.",
  },
  "/learn/language/": {
    title: "Sounio language guide: syntax and semantics",
    description: "Core syntax and semantics, aligned with the current compiler. This page maps the stable teaching surface.",
  },
  "/learn/language/control-flow/": {
    title: "Sounio control flow: conditionals, loops, and match",
    description: "Conditionals, loops, and match expressions. The forms that remain useful in onboarding and in current fixtures.",
  },
  "/learn/language/functions/": {
    title: "Sounio functions: returns and effect annotations",
    description: "Defining functions, return values, and effect annotations, with explicit effect tracking.",
  },
  "/learn/language/modules/": {
    title: "Sounio modules: imports and namespace control",
    description: "Organize code into modules with explicit imports and namespace control.",
  },
  "/learn/language/pattern-matching/": {
    title: "Sounio pattern matching: guards and nested patterns",
    description: "Exhaustive pattern matching with match expressions, guards, and nested patterns.",
  },
  "/learn/language/refinement-types/": {
    title: "Sounio refinement types: predicates on types",
    description: "Attach logical predicates to types so the compiler can prove constraints at compile time.",
  },
  "/learn/language/traits/": {
    title: "Sounio traits: shared behavior across types",
    description: "Define shared behavior across types with trait declarations and implementations.",
  },
  "/learn/language/variables/": {
    title: "Sounio variables and types: let, var, built-ins",
    description: "Bindings (let/var), annotations, and the core built-in types you can show in examples today.",
  },
  "/learn/spec/": {
    title: "Sounio specification: how to read the language spec",
    description: "How to read the Sounio language spec and where it may differ from the implementation.",
  },
  "/learn/spec/language-spec/": {
    title: "Sounio language spec: how it relates to the compiler",
    description: "A high-level map of the Sounio specification and how it relates to the compiler.",
  },
  "/learn/stdlib-reference/": {
    title: "Sounio stdlib reference: core and science modules",
    description: "Explore the Sounio standard library by module. Look up function signatures, return types and required effects for I/O, math and scientific computing.",
  },
  "/learn/stdlib/": {
    title: "Sounio standard library: imports and API docs",
    description: "Overview of the stdlib, how to import modules, and how to generate API docs.",
  },
  "/learn/tooling/": {
    title: "Sounio tooling: CLI, formatter, linter, and LSP",
    description: "CLI, formatter, linter, tests, REPL, and the Language Server. Tooling in the repo is bigger than a single souc binary.",
  },
  "/learn/tooling/lsp/": {
    title: "Sounio LSP: language server editor integration",
    description: "Editor integration via the Sounio Language Server (sounio-lsp). The checked public artifact reports LSP as disabled.",
  },
  "/learn/units/": {
    title: "Sounio units of measure for dimensional analysis",
    description: "Define and track units to reduce dimensional-analysis bugs. A length divided by a time runs, and a length added to a time is error[E041].",
  },
  "/packages/": {
    title: "Sounio packages: scientific and systems workflows",
    description: "Sounio package ecosystem for scientific and systems workflows. Discover maintained modules for numerical methods and domain toolkits.",
  },
  "/packages/stdlib/": {
    title: "Sounio stdlib package: core types and utilities",
    description: "The Sounio standard library with core types, collections, and utilities.",
  },
  "/playground/": {
    title: "Sounio playground: a browser preview of syntax",
    description: "A browser preview of Sounio syntax. Output is simulated. It does not compile or run programs.",
  },
  "/proof/": {
    title: "Sounio proof and evidence: five claims, receipts",
    description: "Five claims with receipts. Every section links to a specific file, a specific command you can run, and a direct quote from the compiler.",
  },
  "/releases/": {
    title: "Sounio releases: version history and notes",
    description: "Release history and notes for Sounio. Track milestone releases, platform changes, and stability improvements over time.",
  },
  "/science/": {
    title: "Sounio science: domain workflows and uncertainty",
    description: "Domain workflows where uncertainty is not a footnote but a type, present at every step and propagated by the compiler.",
  },
  "/science/causal/": {
    title: "Sounio causal inference with intervention types",
    description: "Intervention<T> and Counterfactual<T> types for first-class causal reasoning",
  },
  "/science/climate/": {
    title: "Sounio climate science: ensemble reasoning",
    description: "Ensemble reasoning where uncertainty is allowed to halt the program before it turns into policy theater.",
  },
  "/science/genomics/": {
    title: "Genomics & Bioinformatics \u2014 Sounio",
    description: "DNA sequence operators and analysis. Core algorithms for sequence transformations, such as complement of a single base.",
  },
  "/science/neuroimaging/": {
    title: "Sounio neuroimaging: uncertainty in diagnosis",
    description: "Diagnostic pipelines that preserve uncertainty instead of bluffing past weak or ambiguous signal.",
  },
  "/science/pharma/": {
    title: "Sounio pharmacometrics: PK/PD with GUM dosing",
    description: "PK/PD modeling with GUM uncertainty propagation for clinical dosing. Knowledge carries confidence values through computations.",
  },
  "/science/quantum/": {
    title: "Sounio quantum computing with linear types",
    description: "Quantum state modeling via linear types. A Qubit is a linear resource that must be consumed exactly once.",
  },
  "/science/scientific-computing/": {
    title: "Sounio scientific computing and uncertainty tracking",
    description: "Data analysis and uncertainty tracking. Foundational utilities for modeling uncertainty in scientific domains.",
  },
  "/scientist/": {
    title: "Sounio \u2014 Begin with a scientific question.",
    description: "You bring the research question. An AI collaborator prepares the Sounio program, checks it and explains the evidence.",
  },
  "/showcases/": {
    title: "Sounio showcases: bounded examples of domains",
    description: "Bounded Sounio showcases are edited entry points into real domains and workflows, not the public contract.",
  },
  "/tutorials/": {
    title: "Sounio tutorials: guided hands-on lessons",
    description: "Learn Sounio through guided, hands-on tutorials, from Getting Started to uncertainty-aware drug dosing.",
  },
  "/tutorials/drug-dosing/drug-dosing-01-intro/": {
    title: "Sounio drug dosing: what epistemic computing is",
    description: "Learn how Sounio tracks what your program knows and what it doesn't. Knowledge is a number plus its uncertainty.",
  },
  "/tutorials/drug-dosing/drug-dosing-03-knowledge/": {
    title: "Sounio drug dosing: measurements as Knowledge<T>",
    description: "Replace raw numbers with epistemic types that track measurement uncertainty",
  },
  "/tutorials/drug-dosing/drug-dosing-04-propagation/": {
    title: "Sounio drug dosing: uncertainty through the model",
    description: "Watch uncertainty flow through a complete pharmacokinetic calculation, from patient measurements to predicted concentrations.",
  },
  "/tutorials/drug-dosing/drug-dosing-05-decision/": {
    title: "Sounio drug dosing: decisions with confidence bounds",
    description: "Use uncertainty information to make safer dosing decisions from a predicted trough and its confidence bounds.",
  },
  "/tutorials/getting-started/": {
    title: "Getting Started Tutorial \u2014 Sounio",
    description: "Learn the basics of Sounio programming through short guided lessons, starting with a Hello World program.",
  },
  "/tutorials/getting-started/hello-world/": {
    title: "Hello World Tutorial | Getting Started \u2014 Sounio",
    description: "Learn the basics of Sounio by writing a simple Hello World program in a file named hello.sio.",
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
    '@id': SOFTWARE_APPLICATION_ID,
    name: 'Sounio',
    author: { '@id': PERSON_ID },
    creator: { '@id': PERSON_ID },
  },
};

/**
 * Contributor page at /learn/compiler/effect-system/.
 * The visible H1 and the TechArticle headline are the same string.
 * The search title stays T2 in ENGLISH_SEARCH: T1 is 40 characters, and this
 * URL is in PRIORITY_ENGLISH (50–60). The length gate is unchanged.
 */
export const EFFECT_CHECKER_PAGE = {
  h1: 'Sounio effect system: compiler internals',
  statusLine: 'Research language; Sounio 3.0 (pre-release).',
  answerLead:
    'An effect system tracks what a function may do besides returning a value and records that in its type. In Sounio, a named function declares effects with ',
  answerCode: 'with',
  answerMid:
    '; a caller that omits a callee effect is rejected at compile time (E035). This page is the checker source map for contributors. The learner guide is the ',
  answerLink: 'Effect system overview',
  answerHref: '/learn/effects/',
  answerTail: '.',
  calloutHref: '/learn/effects/',
  calloutLink: 'Effect System guide',
  calloutBefore: "Looking for how to use Sounio's effect system in your code? Start with the ",
  calloutAfter: '. This page documents the compiler internals for contributors.',
  author: SITE_AUTHOR,
};

const EFFECT_CHECKER_ANSWER = `${EFFECT_CHECKER_PAGE.answerLead}${EFFECT_CHECKER_PAGE.answerCode}${EFFECT_CHECKER_PAGE.answerMid}${EFFECT_CHECKER_PAGE.answerLink}${EFFECT_CHECKER_PAGE.answerTail}`;
const effectCheckerAnswerWords = EFFECT_CHECKER_ANSWER.split(/\s+/).filter(Boolean);
if (effectCheckerAnswerWords.length !== 58) {
  throw new Error(`effect checker answer is ${effectCheckerAnswerWords.length} words`);
}
if (EFFECT_CHECKER_PAGE.answerCode !== 'with' || EFFECT_CHECKER_PAGE.answerHref !== '/learn/effects/' || !EFFECT_CHECKER_PAGE.answerLink.includes('Effect system')) {
  throw new Error('effect checker answer link drifted');
}
if (EFFECT_CHECKER_PAGE.statusLine !== 'Research language; Sounio 3.0 (pre-release).') {
  throw new Error('effect checker status line drifted');
}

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
  // The Spanish body is a translation of the English page, but its title and
  // description were the English frontmatter ("Pattern Matching" and the
  // English sentence). Mirrors ENGLISH_SEARCH for the same path.
  '/learn/language/pattern-matching/': {
    title: 'Pattern matching en Sounio: guards y patrones anidados',
    description:
      'Pattern matching exhaustivo con match, guards y patrones anidados. El compilador verifica todos los casos y avisa de los brazos inalcanzables.',
  },
};

/**
 * Simplified Chinese copy for pages whose /zh/ file is a current translation
 * of the English page (an indexable member of the hreflang cluster). Latin
 * "effect system" is omitted from the title and description so Google does
 * not serve /zh/learn/compiler/effect-system/ for the English query. The
 * visible H1 stays the document title.
 */
export const CHINESE_SEARCH = {
  '/learn/compiler/effect-system/': {
    title: 'Sounio 效果系统：已声明效果详解',
    description:
      '效果系统：把副作用写进类型。Sounio 在编译期检查已声明的 with 子句（E035）。附检查器源码地图；入门请先读效果系统指南。',
  },
};

export function englishSearchFor(barePath, locale) {
  if (locale !== 'en') return undefined;
  return ENGLISH_SEARCH[barePath];
}

export function searchCopyFor(barePath, locale) {
  if (locale === 'en') return ENGLISH_SEARCH[barePath];
  if (locale === 'es') return SPANISH_SEARCH[barePath];
  if (locale === 'zh') return CHINESE_SEARCH[barePath];
  return undefined;
}

const COMPILER_VERSION = /v0\.80|v0\.99|v0\.100|v1\.0/;

const SEARCH_COPY = [
  ...Object.entries(ENGLISH_SEARCH),
  ...Object.entries(SPANISH_SEARCH).map(([pathName, copy]) => [`es:${pathName}`, copy]),
  ...Object.entries(CHINESE_SEARCH).map(([pathName, copy]) => ['zh:' + pathName, copy]),
];

const PRIORITY_ENGLISH = new Set([
  '/',
  '/learn/',
  '/learn/getting-started/',
  '/learn/epistemic/',
  '/learn/compiler/self-hosted/',
  '/about/roadmap/',
  '/learn/effects/',
  '/learn/compiler/effect-system/',
  '/learn/epistemic/uncertainty/',
  '/learn/examples/',
  '/learn/language/units-and-uncertainty/',
]);

for (const [page, copy] of SEARCH_COPY) {
  // /learn/examples/ is 48: the title has to keep the word "examples"
  // and still name uncertainty and Knowledge. The version phrase is
  // in the meta description. Priority pages, including Spanish, stay in
  // 50–60 and 120–155. Snippet pages use the indexable English range.
  if (page.startsWith('zh:')) {
    // CJK counts one code unit per character. 12–40 units fits the pixel
    // width of 50–60 Latin characters. Latin "effect system" is excluded
    // so an English query does not land on the Chinese URL.
    if (copy.title.length < 12 || copy.title.length > 40) {
      throw new Error(page + ' title length ' + copy.title.length + ' is outside 12–40');
    }
    if (copy.description.length < 50 || copy.description.length > 110) {
      throw new Error(page + ' description length ' + copy.description.length + ' is outside 50–110');
    }
    if (COMPILER_VERSION.test(copy.title) || COMPILER_VERSION.test(copy.description)) {
      throw new Error(page + ' title or description names a compiler version');
    }
    continue;
  }
  const priority = page.startsWith('es:') || PRIORITY_ENGLISH.has(page);
  const titleMin = !priority ? 30 : page === '/learn/examples/' ? 48 : 50;
  const descMin = priority ? 120 : 70;
  const descMax = priority ? 155 : 160;
  if (copy.title.length < titleMin || copy.title.length > 60) {
    throw new Error(`${page} title length ${copy.title.length} is outside ${titleMin}–60`);
  }
  if (copy.description.length < descMin || copy.description.length > descMax) {
    throw new Error(`${page} description length ${copy.description.length} is outside ${descMin}–${descMax}`);
  }
  if (COMPILER_VERSION.test(copy.title) || COMPILER_VERSION.test(copy.description)) {
    throw new Error(`${page} title or description names a compiler version`);
  }
}
