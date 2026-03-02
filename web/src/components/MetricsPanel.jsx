export default function MetricsPanel({ metrics, country }) {
  const cards = [
    {
      label: 'Latest R\u2091ff',
      value: metrics.R0_latest != null ? metrics.R0_latest.toFixed(2) : '\u2014',
      sub: 'effective reproduction number',
      accent: metrics.R0_latest > 1 ? 'text-orange-500' : 'text-green-500',
    },
    {
      label: 'Historical Peak Infected',
      value: metrics.peak_I != null ? `${(metrics.peak_I * 100).toFixed(3)}%` : '\u2014',
      sub: `of population on ${metrics.peak_date ?? '\u2014'}`,
      accent: 'text-red-500',
    },
    {
      label: 'Data Through',
      value: metrics.last_updated ?? '\u2014',
      sub: 'last recorded observation',
      accent: 'text-blue-500',
    },
  ]

  return (
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-6">
      {cards.map(card => (
        <div key={card.label} className="glass-card p-5">
          <p className="text-xs font-medium text-gray-400 uppercase tracking-widest mb-1">
            {card.label}
          </p>
          <p className={`text-2xl font-semibold ${card.accent} leading-tight`}>
            {card.value}
          </p>
          <p className="text-xs text-gray-400 mt-1">{card.sub}</p>
        </div>
      ))}
    </div>
  )
}
