/**
 * The public site self-hosts Inter, JetBrains Mono and GFS Neohellenic
 * with font-display: swap. Each family needs a metric-matched local()
 * fallback (size-adjust plus ascent, descent and line-gap overrides)
 * so the swap does not move layout. Inter's body face is also preloaded.
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

function fontFaces(css) {
  const faces = [];
  const re = /@font-face\s*\{([^}]*)\}/g;
  let match;
  while ((match = re.exec(css))) faces.push(match[1]);
  return faces;
}

function familyOf(block) {
  const match = /font-family:\s*['"]([^'"]+)['"]/.exec(block);
  return match ? match[1] : '';
}

const requiredOverrides = [
  'size-adjust',
  'ascent-override',
  'descent-override',
  'line-gap-override',
];

const families = [
  {
    name: 'Inter Fallback',
    local: /local\(\s*['"]Arial(?: Bold)?['"]\s*\)/,
  },
  {
    name: 'JetBrains Mono Fallback',
    local: /local\(\s*['"]Courier New['"]\s*\)/,
  },
  {
    name: 'GFS Neohellenic Fallback',
    local: /local\(\s*['"]Times New Roman(?: Bold)?['"]\s*\)/,
  },
];

async function run() {
  const errors = [];
  const fonts = await readFile(path.join(root, 'src/styles/fonts.css'), 'utf8');
  const global = await readFile(path.join(root, 'src/styles/global.css'), 'utf8');
  const layout = await readFile(path.join(root, 'src/layouts/BaseLayout.astro'), 'utf8');
  const faces = fontFaces(fonts);

  for (const family of families) {
    const blocks = faces.filter((block) => familyOf(block) === family.name);
    if (blocks.length === 0) {
      errors.push(`Missing @font-face for '${family.name}'`);
      continue;
    }
    for (const block of blocks) {
      for (const prop of requiredOverrides) {
        if (!block.includes(`${prop}:`)) {
          errors.push(`'${family.name}' is missing ${prop}`);
        }
      }
      if (!family.local.test(block)) {
        errors.push(`'${family.name}' is missing a metric-compatible local() source`);
      }
    }
  }

  const stacks = [
    ["'Inter', 'Inter Fallback'", 'src/styles/global.css'],
    ["'JetBrains Mono', 'JetBrains Mono Fallback'", 'src/styles/global.css'],
    ["'GFS Neohellenic', 'GFS Neohellenic Fallback'", 'src/styles/global.css'],
  ];
  for (const [needle, file] of stacks) {
    if (!global.includes(needle)) {
      errors.push(`Missing font stack '${needle}' in ${file}`);
    }
  }

  if (!layout.includes('inter-latin-400-normal.woff2')) {
    errors.push('BaseLayout does not preload inter-latin-400-normal.woff2');
  }
  if (!layout.includes('rel="preload"') || !layout.includes('as="font"')) {
    errors.push('BaseLayout is missing the font preload link');
  }

  if (errors.length > 0) {
    console.error('Font fallback validation failed:');
    for (const err of errors) console.error(`- ${err}`);
    process.exit(1);
  }

  console.log('OK: metric-matched font fallbacks and Inter preload are present.');
}

await run();
