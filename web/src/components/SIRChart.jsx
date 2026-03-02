import { useMemo } from 'react'
import {
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Legend,
} from 'recharts'

const C = {
  S:          '#2563EB',
  I:          '#DC2626',
  R:          '#059669',
  I_sir:      '#94A3B8',
  I_forecast: '#EA580C',
  ci_fill:    '#FED7AA',
}

function pct(v) {
  if (v == null) return null
  return parseFloat((v * 100).toFixed(4))
}

function tickFmt(val) {
  return val ? val.slice(0, 7) : ''
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl border border-[#EBEBF0] bg-white/98 shadow-xl backdrop-blur-sm p-3.5">
      <p className="font-mono text-xs font-semibold text-ink mb-2">{label}</p>
      {payload.map(p =>
        p.value != null ? (
          <div key={p.dataKey} className="flex items-center gap-2 py-0.5">
            <span className="w-2 h-2 rounded-full flex-shrink-0" style={{ background: p.color }} />
            <span className="text-xs text-ink-2">{p.name}:</span>
            <span className="text-xs font-semibold text-ink tabular-nums font-mono">
              {p.value.toFixed(4)}%
            </span>
          </div>
        ) : null
      )}
    </div>
  )
}

const LEGEND_NAMES = {
  S: 'Susceptible', I: 'Infected', R: 'Recovered',
  I_sir: 'SIR Baseline', I_forecast: 'LSTM Forecast',
}

export default function SIRChart({ data, dateRange, showS, showI, showR }) {
  const chartData = useMemo(() => {
    const total = data.dates.length
    const start = Math.floor(dateRange[0] * total)
    const end   = Math.ceil(dateRange[1] * total)

    return data.dates.slice(start, end).map((date, i) => {
      const idx = start + i
      return {
        date,
        ...(showS && data.S[idx] != null ? { S: pct(data.S[idx]) } : {}),
        ...(showI && data.I[idx] != null ? { I: pct(data.I[idx]) } : {}),
        ...(showR && data.R[idx] != null ? { R: pct(data.R[idx]) } : {}),
        I_sir: pct(data.I_sir[idx]),
        ...(data.I_forecast[idx] != null
          ? {
              I_forecast: pct(data.I_forecast[idx]),
              I_upper:    pct(data.I_upper[idx]),
              I_lower:    pct(data.I_lower[idx]),
            }
          : {}),
      }
    })
  }, [data, dateRange, showS, showI, showR])

  const forecastStartDate = useMemo(() => {
    const idx = data.I_forecast.findIndex(v => v != null)
    return idx >= 0 ? data.dates[idx] : null
  }, [data])

  const tickInterval = Math.max(1, Math.floor(chartData.length / 8))

  return (
    <div className="glass-card p-5 mb-5">
      <ResponsiveContainer width="100%" height={430}>
        <ComposedChart data={chartData} margin={{ top: 10, right: 20, bottom: 8, left: 8 }}>
          <CartesianGrid strokeDasharray="2 5" stroke="#F0F0F8" vertical={false} />

          <XAxis
            dataKey="date"
            tickFormatter={tickFmt}
            interval={tickInterval}
            tick={{ fontSize: 11, fill: '#A0A0B8', fontFamily: 'DM Mono' }}
            axisLine={{ stroke: '#EBEBF0' }}
            tickLine={false}
          />
          <YAxis
            tickFormatter={v => `${v.toFixed(2)}%`}
            tick={{ fontSize: 11, fill: '#A0A0B8', fontFamily: 'DM Mono' }}
            axisLine={false}
            tickLine={false}
            width={60}
          />

          <Tooltip content={<CustomTooltip />} />

          <Legend
            wrapperStyle={{ fontSize: '12px', paddingTop: '14px', fontFamily: 'Plus Jakarta Sans' }}
            formatter={value => LEGEND_NAMES[value] ?? value}
          />

          {/* CI band */}
          <Area
            dataKey="I_upper"
            stroke="none"
            fill={C.ci_fill}
            fillOpacity={0.38}
            legendType="none"
            isAnimationActive={false}
            connectNulls={false}
          />
          <Area
            dataKey="I_lower"
            stroke="none"
            fill="white"
            fillOpacity={1}
            legendType="none"
            isAnimationActive={false}
            connectNulls={false}
          />

          {/* SIR physics baseline */}
          <Line
            dataKey="I_sir"
            stroke={C.I_sir}
            strokeWidth={1.5}
            dot={false}
            strokeDasharray="5 4"
            animationDuration={300}
            connectNulls={false}
          />

          {/* Optional compartment curves */}
          {showS && (
            <Line dataKey="S" stroke={C.S} strokeWidth={1.5} dot={false}
              animationDuration={300} connectNulls={false} />
          )}
          {showI && (
            <Line dataKey="I" stroke={C.I} strokeWidth={2} dot={false}
              animationDuration={300} connectNulls={false} />
          )}
          {showR && (
            <Line dataKey="R" stroke={C.R} strokeWidth={1.5} dot={false}
              animationDuration={300} connectNulls={false} />
          )}

          {/* LSTM forecast */}
          <Line
            dataKey="I_forecast"
            stroke={C.I_forecast}
            strokeWidth={2.5}
            dot={false}
            strokeDasharray="6 3"
            animationDuration={300}
            connectNulls={false}
          />

          {/* Forecast boundary */}
          {forecastStartDate && (
            <ReferenceLine
              x={forecastStartDate}
              stroke="#D0D0E8"
              strokeDasharray="4 3"
              label={{ value: 'Forecast →', position: 'top', fill: '#B0B0C8', fontSize: 11 }}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
