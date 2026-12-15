// Draws the chart from https://pydantic.dev/models/codemode/ for the deck, with the site's own code.
//
//   bun scripts/codemode-chart.ts            # reads ~/code/model-registry
//   MODEL_REGISTRY=/path/to/model-registry bun scripts/codemode-chart.ts
//
// Writes components/codeModeChartData.ts, which CodeModeChart.tsx draws. The SVG is styled in styles.css.
import { homedir } from 'node:os'
import { join } from 'node:path'

const registry = process.env.MODEL_REGISTRY ?? join(homedir(), 'code/model-registry')
const lib = join(registry, 'site/src/lib')
const { meta, summaries } = await import(join(lib, 'data.ts'))
const { COMBINED, codeModeSummary } = await import(join(lib, 'pydantic.ts'))
const render = await import(join(lib, 'render.ts'))
const { ranked } = await import(join(lib, 'views.ts'))

// the slide's content is 964px wide: drawn at this size, the site's 11px and 12px text stays readable
const SIZE: [number, number] = [960, 290]

// family colours picked for the site's cream background that are too dark for the deck's
const DARK: Record<string, string> = {
  '#1e3a8a': '#9db4ff', // DeepSeek
  '#7a4c1f': '#c9935a', // Muse
  '#5b6470': '#a3adbb', // xAI
}
const recolour = (s: string) => Object.entries(DARK).reduce((t, [from, to]) => t.replaceAll(from, to), s)

// the same axes and models as the page: the combined score against cost per task, with code mode pairs
const models = ranked(summaries)
const axes = render.chartChoices(meta.benchmarks)
const start = render.chartDefaults(meta.benchmarks.find((b: { id: string }) => b.id === COMBINED))
const [x, y] = render.resolveAxes([
  axes.find((a: { id: string }) => a.id === start.x),
  axes.find((a: { id: string }) => a.id === start.y),
])
const drawn = render.plotted(models, x, y)

const svg = recolour(render.scatter(models, { x, y, pairs: true, size: SIZE }))
  .replace('<div class="tip"></div>', '')
  .replaceAll('href="/models/', 'href="https://pydantic.dev/models/')

const colours: Map<string, string> = render.chartColours(drawn)
const others = new Set(drawn.filter((m: { family: string }) => !colours.has(m.family)).map((m: { family: string }) => m.family))
const legend = [...colours].map(([id, colour]) => ({ name: meta.families[id].name as string, colour: recolour(colour) }))
if (others.size) legend.push({ name: `${others.size} other families`, colour: '#b9b7ab' })

const combined = (which: 'closed' | 'open') => {
  const r = codeModeSummary(which).find((s: { b: { id: string } }) => s.b.id === COMBINED)
  const round = (v: number) => Math.round(v * 10) / 10
  return {
    models: r.models as number,
    better: r.better as number,
    worse: r.worse as number,
    tools: round(r.tools),
    code: round(r.code),
    // how much less a task costs in code mode, as a percentage
    saving: r.cost ? Math.round((1 - r.codeCost / r.cost) * 100) : null,
  }
}

const data = {
  generated: (meta.generated as string).slice(0, 10),
  x: x.name as string,
  y: y.name as string,
  models: drawn.length as number,
  closed: combined('closed'),
  open: combined('open'),
  legend,
  svg,
}

const out = join(import.meta.dir, '../components/codeModeChartData.ts')
await Bun.write(
  out,
  `// Written by scripts/codemode-chart.ts from model-registry: don't edit by hand.\nexport const chart = ${JSON.stringify(data, null, 2)}\n`,
)
const { svg: _, legend: __, ...summary } = data
console.log(`written ${out}`, summary)
