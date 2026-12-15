import { chart } from './codeModeChartData.ts';

const KEY = '#cfc6d6';

/**
 * The chart from pydantic.dev/models/codemode: each model's combined score on the Pydantic AI benchmarks
 * against its cost per task, with tool calling (a dot) joined to code mode (a diamond).
 * The SVG comes from `scripts/codemode-chart.ts` and is styled by `.cm-chart` in styles.css.
 */
export default function CodeModeChart() {
  return (
    <div className="cm-chart">
      <div className="cm-legend">
        {chart.legend.map((f) => (
          <span key={f.name}>
            <i style={{ background: f.colour }} />
            {f.name}
          </span>
        ))}
        <span className="cm-key">
          <svg width="150" height="16" viewBox="0 0 150 16" aria-hidden="true">
            <circle cx="8" cy="8" r="5.5" fill={KEY} />
            <line x1="20" y1="8" x2="128" y2="8" stroke={KEY} strokeWidth="1.75" strokeDasharray="2 4" strokeLinecap="round" />
            <path d="M126,4L133,8L126,12z" fill={KEY} />
            <path d="M142,1.500L148.500,8L142,14.500L135.500,8Z" fill="none" stroke={KEY} strokeWidth="2.2" />
          </svg>
        </span>
      </div>
      <div className="cm-labels">
        <span>↑ {chart.y}, %</span>
        <span>
          <b style={{ color: KEY }}>●</b> tool calling → <b style={{ color: KEY }}>◇</b> code mode
        </span>
      </div>
      <div className="cm-plot" dangerouslySetInnerHTML={{ __html: chart.svg }} />
      <div className="cm-labels">
        <span className="muted">
          {chart.models} models, {chart.generated} · <span className="cm-source">pydantic.dev/models/codemode</span>
        </span>
        <span>{chart.x}, log scale →</span>
      </div>
    </div>
  );
}

/** The headline numbers under the chart, from the same data. */
export function CodeModeHeadline() {
  const { closed, open } = chart;
  return (
    <div className="cm-headline">
      <div>
        <b>
          {closed.better} of {closed.models}
        </b>
        <span>closed frontier models score higher in code mode</span>
      </div>
      <div>
        <b>
          {closed.tools} → {closed.code}
        </b>
        <span>their mean score, over four benchmarks</span>
      </div>
      <div>
        <b>−{closed.saving}%</b>
        <span>their cost per task</span>
      </div>
      <div className="cm-open">
        <b>
          {open.better} of {open.models}
        </b>
        <span>
          open-weight models score higher, {open.worse} lower
        </span>
      </div>
    </div>
  );
}
