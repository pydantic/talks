import type { CSSProperties } from 'react';

const mono: CSSProperties = { fontFamily: 'var(--font-mono)' };

const TOOLS = 'var(--accent-secondary)';
const CODE = 'var(--accent-aqua)';

function Step({ label, color, solid }: { label: string; color: string; solid?: boolean }) {
  return (
    <span
      style={{
        ...mono,
        fontSize: '0.74rem',
        padding: '3px 7px',
        borderRadius: 6,
        whiteSpace: 'nowrap',
        border: `1px solid ${solid ? color : 'rgba(255,255,255,0.22)'}`,
        background: solid ? `color-mix(in srgb, ${color} 18%, transparent)` : 'transparent',
        color: solid ? color : 'var(--color-text)',
      }}
    >
      {label}
    </span>
  );
}

const arrow = <span style={{ color: 'var(--color-muted)', fontSize: '0.8rem' }}>→</span>;

function Card({ title, color, lines, children }: { title: string; color: string; lines: string[]; children: React.ReactNode }) {
  return (
    <div
      style={{
        border: `1.5px solid ${color}`,
        borderRadius: 12,
        background: `color-mix(in srgb, ${color} 6%, transparent)`,
        padding: '1rem 1.2rem 1.1rem',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.8rem',
      }}
    >
      <div style={{ color, fontWeight: 700, fontSize: '1.5rem', lineHeight: 1.2 }}>{title}</div>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.4rem', minHeight: '4.2rem', alignContent: 'flex-start' }}>{children}</div>
      <div style={{ fontSize: '1.05rem', lineHeight: 1.4 }}>
        {lines.map((l) => (
          <div key={l}>{l}</div>
        ))}
      </div>
    </div>
  );
}

/** The same task done by calling tools one at a time, and by writing one program that calls them. */
export default function ToolsVsCode() {
  const calls = [0, 1, 2, 3];
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '1.4rem', marginTop: '0.6rem' }}>
      <Card title="Calling tools, one at a time" color={TOOLS} lines={['Every call is a model turn.', 'Every result goes through the context.']}>
        {calls.map((i) => (
          <span key={i} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
            <Step label="model" color={TOOLS} solid />
            {arrow}
            <Step label="tool" color={TOOLS} />
            {arrow}
          </span>
        ))}
        <Step label="model" color={TOOLS} solid />
      </Card>
      <Card title="Writing code" color={CODE} lines={['Loops, filters and joins run as code.', 'Only the answer goes back to the model.']}>
        <Step label="model" color={CODE} solid />
        {arrow}
        <span
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.3rem',
            padding: '5px 6px',
            borderRadius: 8,
            border: `1px dashed ${CODE}`,
          }}
        >
          <span style={{ ...mono, fontSize: '0.74rem', color: CODE }}>code:</span>
          {calls.map((i) => (
            <Step key={i} label="tool" color={CODE} />
          ))}
        </span>
        {arrow}
        <Step label="model" color={CODE} solid />
      </Card>
    </div>
  );
}
