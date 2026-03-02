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

const COLORS = {
  S: '#3b82f6',
  I: '#f97316',
  R: '#22c55e',
  I_sir: '#94a3b8',
  I_forecast: '#ea580c',
  ci_fill: '#fed7aa',
}

function pct(v) {
  if (v == null) return null
  return parseFloat((v * 100).toFixed(4))
}

// Show every Nth tick label to keep X-axis readable
function tickFormatter(val) {
  return val ? val.slice(0, 7) : ''  // "YYYY-MM"
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl border border-gray-100 bg-white/95 shadow-lg backdrop-blur-sm p-3 text-xs">
      <p className="font-semibold text-gray-700 mb-1">{label}</p>
      {payload.map(p => (
        p.value != null && (
          <div key={p.dataKey} className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
            <span className="text-gray-500">{p.name}:</span>
            <span className="font-medium text-gray-800">{p.value.toFixed(4)}%</span>
          </div>
        )
      ))}
    </div>
  )
}

export default function SIRChart({ data, dateRange, showS, showI, showR }) {
  const chartData = useMemo(() => {
    const total = data.dates.length
    const start = Math.floor(dateRange[0] * total)
    const end = Math.ceil(dateRange[1] * total)

    return data.dates.slice(start, end).map((date, i) => {
      const idx = start + i
      return {
        date,
        ...(showS && data.S[idx] != null ? { S: pct(data.S[idx]) } : {}),
        ...(showI && data.I[idx] != null ? { I: pct(data.I[idx]) } : {}),
        ...(showR && data.R[idx] != null ? { R: pct(data.R[idx]) } : {}),
        I_sir: pct(data.I_sir[idx]),
        ...(data.I_forecast[idx] != null ? {
          I_forecast: pct(data.I_forecast[idx]),
          I_upper: pct(data.I_upper[idx]),
          I_lower: pct(data.I_lower[idx]),
        } : {}),
      }
    })
  }, [data, dateRange, showS, showI, showR])

  // Find the date where forecast starts
  const forecastStartDate = useMemo(() => {
    const idx = data.I_forecast.findIndex(v => v != null)
    return idx >= 0 ? data.dates[idx] : null
  }, [data])

  // Tick interval: show ~8 ticks regardless of range
  const tickInterval = Math.max(1, Math.floor(chartData.length / 8))

  return (
    <div className="glass-card p-4 mb-4">
      <ResponsiveContainer width="100%" height={400}>
        <ComposedChart data={chartData} margin={{ top: 8, right: 24, bottom: 8, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" vertical={false} />

          <XAxis
            dataKey="date"
            tickFormatter={tickFormatter}
            interval={tickInterval}
            tick={{ fontSize: 11, fill: '#9ca3af' }}
            axisLine={{ stroke: '#e5e7eb' }}
            tickLine={false}
          />
          <YAxis
            tickFormatter={v => `${v.toFixed(2)}%`}
            tick={{ fontSize: 11, fill: '#9ca3af' }}
            axisLine={false}
            tickLine={false}
            width={56}
          />

          <Tooltip content={<CustomTooltip />} />

          <Legend
            wrapperStyle={{ fontSize: '12px', paddingTop: '12px' }}
            formatter={(value) => {
              const names = {
                S: 'Susceptible', I: 'Infected', R: 'Recovered',
                I_sir: 'SIR Model', I_forecast: 'LSTM Forecast',
                I_upper: 'CI Upper', I_lower: 'CI Lower',
              }
              return names[value] || value
            }}
          />

          {/* Confidence interval band */}
          <Area
            dataKey="I_upper"
            stroke="none"
            fill={COLORS.ci_fill}
            fillOpacity={0.4}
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

          {/* SIR model baseline */}
          <Line
            dataKey="I_sir"
            stroke={COLORS.I_sir}
            strokeWidth={1}
            dot={false}
            strokeDasharray="4 3"
            animationDuration={300}
            connectNulls={false}
          />

          {/* Historical SIR curves */}
          {showS && (
            <Line
              dataKey="S"
              stroke={COLORS.S}
              strokeWidth={1.5}
              dot={false}
              animationDuration={300}
              connectNulls={false}
            />
          )}
          {showI && (
            <Line
              dataKey="I"
              stroke={COLORS.I}
              strokeWidth={2}
              dot={false}
              animationDuration={300}
              connectNulls={false}
            />
          )}
          {showR && (
            <Line
              dataKey="R"
              stroke={COLORS.R}
              strokeWidth={1.5}
              dot={false}
              animationDuration={300}
              connectNulls={false}
            />
          )}

          {/* LSTM forecast */}
          <Line
            dataKey="I_forecast"
            stroke={COLORS.I_forecast}
            strokeWidth={2.5}
            dot={false}
            strokeDasharray="5 3"
            animationDuration={300}
            connectNulls={false}
          />

          {/* Forecast boundary */}
          {forecastStartDate && (
            <ReferenceLine
              x={forecastStartDate}
              stroke="#d1d5db"
              strokeDasharray="4 3"
              label={{
                value: 'Forecast',
                position: 'top',
                fill: '#9ca3af',
                fontSize: 11,
              }}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
