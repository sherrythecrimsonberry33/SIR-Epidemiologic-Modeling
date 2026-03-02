import { useScrollReveal } from '../hooks/useScrollReveal'

export default function MetricsPanel({ metrics, country }) {
  const ref = useScrollReveal(0)

  const rEff = metrics.R0_latest
  const rColor =
    rEff > 1.5 ? '#DC2626'
    : rEff > 1  ? '#EA580C'
    :              '#059669'
  const rLabel =
    rEff > 1
      ? 'Above threshold — active spread'
      : 'Below threshold — declining'

  const cards = [
    {
      label:  'Effective Reproduction',
      tag:    'Rₑff',
      value:  rEff != null ? rEff.toFixed(2) : '—',
      sub:    rLabel,
      accent: rColor,
    },
    {
      label:  'Historical Peak Infected',
      tag:    'Peak',
      value:  metrics.peak_I != null ? `${(metrics.peak_I * 100).toFixed(3)}%` : '—',
      sub:    `of population · ${metrics.peak_date ?? '—'}`,
      accent: '#DC2626',
    },
    {
      label:  'Data Through',
      tag:    'Updated',
      value:  metrics.last_updated ?? '—',
      sub:    'last recorded observation',
      accent: '#2451E8',
    },
  ]

  return (
    <div ref={ref} className="reveal grid grid-cols-1 sm:grid-cols-3 gap-4 mb-7">
      {cards.map(card => (
        <div key={card.label} className="glass-card p-5 relative overflow-hidden">
          {/* Accent bar */}
          <div
            className="absolute top-0 left-0 right-0 h-[2px] rounded-t-2xl"
            style={{ background: card.accent }}
          />

          <div className="flex items-start justify-between mb-3 mt-1">
            <p className="text-[10px] font-semibold text-ink-3 uppercase tracking-[0.14em] leading-tight max-w-[70%]">
              {card.label}
            </p>
            <span className="text-[10px] font-mono font-medium px-2 py-0.5 rounded-full
                             border border-[#EBEBF0] text-ink-3 bg-paper shrink-0">
              {card.tag}
            </span>
          </div>

          <p
            className="font-serif text-[2rem] italic leading-none mb-2"
            style={{ color: card.accent }}
          >
            {card.value}
          </p>
          <p className="text-xs text-ink-3 leading-relaxed">{card.sub}</p>
        </div>
      ))}
    </div>
  )
}
