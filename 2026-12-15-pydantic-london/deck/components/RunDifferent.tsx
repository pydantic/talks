import type { CSSProperties } from 'react';

const mono: CSSProperties = { fontFamily: 'var(--font-mono)' };

interface Row {
  /** how software has always been run */
  before: string;
  /** how code an agent wrote is run */
  agent: string;
  /** what the place that runs it must therefore be */
  need: string;
}

const ROWS: Row[] = [
  { before: 'Deployed once, run millions of times', agent: 'Run once, then thrown away', need: 'Starts instantly' },
  { before: 'State lives in a database', agent: 'State lives in the session, between steps', need: 'A REPL' },
  { before: 'Written and reviewed by you', agent: 'Written by a model a second ago', need: 'Isolated' },
  { before: 'Has its own credentials and network', agent: 'Reaches the world only through you', need: 'Calls trusted functions' },
];

const head: CSSProperties = { ...mono, color: 'var(--color-muted)', fontSize: '0.8rem', letterSpacing: '0.08em', textTransform: 'uppercase' };
const cell: CSSProperties = { padding: '0.8rem 1rem', fontSize: '1.1rem', lineHeight: 1.3, display: 'flex', alignItems: 'center' };

/** Why code written by an agent can't be run the way software always has been, and what it needs instead. */
export default function RunDifferent() {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.1fr auto', gap: '0.55rem 0.7rem', marginTop: '0.7rem', alignItems: 'stretch' }}>
      <div style={{ ...head, paddingLeft: '1rem' }}>Traditional software</div>
      <div style={{ ...head, paddingLeft: '1rem' }}>Code an agent wrote</div>
      <div style={{ ...head, paddingLeft: '2.2rem' }}>So it needs</div>
      {ROWS.map((r) => [
        <div key={`${r.need}-before`} style={{ ...cell, color: 'var(--color-muted)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 10 }}>
          {r.before}
        </div>,
        <div
          key={`${r.need}-agent`}
          style={{ ...cell, color: 'var(--color-heading)', background: 'var(--surface)', border: '1px solid rgba(255,255,255,0.14)', borderRadius: 10 }}
        >
          {r.agent}
        </div>,
        <div key={`${r.need}-need`} style={{ display: 'flex', alignItems: 'center', gap: '0.7rem' }}>
          <span style={{ color: 'var(--color-muted)', fontSize: '1.2rem' }}>→</span>
          <span style={{ color: 'var(--accent-aqua)', fontWeight: 700, fontSize: '1.3rem', whiteSpace: 'nowrap' }}>{r.need}</span>
        </div>,
      ])}
    </div>
  );
}
