import type { CSSProperties } from 'react';

const mono: CSSProperties = { fontFamily: 'var(--font-mono)' };

const OTHERS = 'var(--accent-secondary)';
const OURS = 'var(--accent-aqua)';

interface Metric {
  label: string;
  unit: string;
  others: number;
  ours: number;
  /** e.g. "faster", follows the computed multiple */
  gain: string;
}

const METRICS: Metric[] = [
  { label: 'Time to a new sandbox', unit: 'ms', others: 1000, ours: 20, gain: 'faster' },
  { label: 'Memory per sandbox', unit: 'MB', others: 128, ours: 2, gain: 'less memory' },
];

function Bar({ name, value, max, unit, color }: { name: string; value: number; max: number; unit: string; color: string }) {
  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.25rem' }}>
        <span style={{ color: 'var(--color-heading)', fontWeight: 600, fontSize: '1.05rem' }}>{name}</span>
        <span style={{ ...mono, color, fontWeight: 700, fontSize: '1.2rem', whiteSpace: 'nowrap' }}>
          {value} {unit}
        </span>
      </div>
      <div style={{ height: '1.15rem', borderRadius: 7, background: 'rgba(255,255,255,0.07)', overflow: 'hidden' }}>
        <div style={{ width: `${(value / max) * 100}%`, minWidth: 7, height: '100%', borderRadius: 8, background: color }} />
      </div>
    </div>
  );
}

function MetricCard({ m }: { m: Metric }) {
  return (
    <div
      style={{
        background: 'var(--surface)',
        border: '1px solid rgba(255,255,255,0.12)',
        borderRadius: 14,
        padding: '0.9rem 1.2rem 0.85rem',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.6rem',
      }}
    >
      <div style={{ ...mono, color: 'var(--color-muted)', fontSize: '0.8rem', letterSpacing: '0.08em', textTransform: 'uppercase' }}>{m.label}</div>
      <Bar name="Most sandboxes" value={m.others} max={m.others} unit={m.unit} color={OTHERS} />
      <Bar name="Agent Sandboxes" value={m.ours} max={m.others} unit={m.unit} color={OURS} />
      <div style={{ marginTop: 'auto', paddingTop: '0.3rem', display: 'flex', alignItems: 'baseline', gap: '0.55rem' }}>
        <span style={{ fontSize: '2.4rem', fontWeight: 800, color: 'var(--accent)', lineHeight: 1, letterSpacing: '-0.02em' }}>{Math.round(m.others / m.ours)}x</span>
        <span style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--color-heading)' }}>{m.gain}</span>
      </div>
    </div>
  );
}

export default function SandboxCost() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem', marginTop: '0.3rem' }}>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.3rem' }}>
        {METRICS.map((m) => (
          <MetricCard key={m.label} m={m} />
        ))}
      </div>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '1.3rem',
          border: '1.5px solid var(--accent)',
          borderRadius: 14,
          background: 'color-mix(in srgb, var(--accent) 9%, transparent)',
          padding: '0.65rem 1.3rem',
        }}
      >
        <span style={{ fontSize: '1.15rem', lineHeight: 1.35 }}>With a VM you pay for the machine while it sits idle.</span>
      </div>
    </div>
  );
}
