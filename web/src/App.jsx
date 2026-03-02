import { useState, useEffect, useCallback, useMemo } from 'react'
import CountrySelector from './components/CountrySelector'
import SIRChart from './components/SIRChart'
import MetricsPanel from './components/MetricsPanel'

const TOGGLE_BTNS = [
  { key: 'showS', label: 'Susceptible', color: 'blue' },
  { key: 'showI', label: 'Infected', color: 'orange' },
  { key: 'showR', label: 'Recovered', color: 'green' },
]

const COLOR_MAP = {
  blue:   { on: 'bg-blue-50 border-blue-300 text-blue-700',   off: 'bg-white border-gray-200 text-gray-400' },
  orange: { on: 'bg-orange-50 border-orange-300 text-orange-700', off: 'bg-white border-gray-200 text-gray-400' },
  green:  { on: 'bg-green-50 border-green-300 text-green-700', off: 'bg-white border-gray-200 text-gray-400' },
}

export default function App() {
  const [countries, setCountries] = useState([])
  const [selectedISO, setSelectedISO] = useState('USA')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const [showS, setShowS] = useState(false)
  const [showI, setShowI] = useState(true)
  const [showR, setShowR] = useState(false)

  // dateRange: fractional [start, end] of the dates array
  const [dateRange, setDateRange] = useState([0, 1])

  // Load country index on mount
  useEffect(() => {
    fetch('/predictions/_index.json')
      .then(r => r.json())
      .then(setCountries)
      .catch(() => setError('Could not load country list. Run export_json.py first.'))
  }, [])

  // Load country data when selection changes
  useEffect(() => {
    if (!selectedISO) return
    setLoading(true)
    setError(null)
    fetch(`/predictions/${selectedISO}.json`)
      .then(r => {
        if (!r.ok) throw new Error(`No data for ${selectedISO}`)
        return r.json()
      })
      .then(d => {
        setData(d)
        setDateRange([0, 1])
        setLoading(false)
      })
      .catch(e => {
        setError(e.message)
        setLoading(false)
      })
  }, [selectedISO])

  const toggleMap = { showS: setShowS, showI: setShowI, showR: setShowR }
  const stateMap  = { showS, showI, showR }

  const selectedCountryName = useMemo(() => {
    const found = countries.find(c => c.iso === selectedISO)
    return found ? found.country : selectedISO
  }, [countries, selectedISO])

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-blue-50/30">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8">

        {/* Header */}
        <header className="mb-8">
          <div className="flex items-center gap-3 mb-1">
            <div className="w-2 h-2 rounded-full bg-blue-500 shadow-sm shadow-blue-300" />
            <p className="text-xs font-semibold text-blue-500 uppercase tracking-widest">
              Epidemiological Modeling
            </p>
          </div>
          <h1 className="text-3xl font-semibold text-gray-900 tracking-tight">
            COVID-19 SIR + LSTM Dashboard
          </h1>
          <p className="text-sm text-gray-400 mt-1">
            Physics-guided residual forecasting &mdash; SIR model corrected by a bidirectional LSTM
            with temporal attention and MC Dropout uncertainty.
          </p>
        </header>

        {/* Country selector */}
        <CountrySelector
          countries={countries}
          selected={selectedISO}
          onSelect={setSelectedISO}
        />

        {/* Error state */}
        {error && (
          <div className="rounded-xl border border-red-100 bg-red-50 text-red-600 p-4 text-sm mb-6">
            {error}
          </div>
        )}

        {/* Metrics */}
        {data && !loading && (
          <MetricsPanel metrics={data.metrics} country={selectedCountryName} />
        )}

        {/* Curve toggles */}
        <div className="flex items-center gap-2 mb-4 flex-wrap">
          <span className="text-xs text-gray-400 mr-1">Show:</span>
          {TOGGLE_BTNS.map(({ key, label, color }) => {
            const active = stateMap[key]
            return (
              <button
                key={key}
                onClick={() => toggleMap[key](v => !v)}
                className={`px-4 py-1.5 rounded-full text-xs font-medium border transition-all duration-200
                  ${active ? COLOR_MAP[color].on : COLOR_MAP[color].off}`}
              >
                {label}
              </button>
            )
          })}
          <span className="ml-2 text-xs text-gray-300">|</span>
          <span className="text-xs text-gray-400">
            SIR model (dashed) + LSTM forecast (bold dashed) always visible
          </span>
        </div>

        {/* Loading state */}
        {loading && (
          <div className="glass-card flex items-center justify-center h-96 text-gray-400 text-sm">
            <div className="flex items-center gap-3">
              <div className="w-4 h-4 border-2 border-blue-200 border-t-blue-500 rounded-full animate-spin" />
              Loading {selectedCountryName}...
            </div>
          </div>
        )}

        {/* Chart */}
        {data && !loading && (
          <SIRChart
            data={data}
            dateRange={dateRange}
            showS={showS}
            showI={showI}
            showR={showR}
          />
        )}

        {/* Timeline slider */}
        {data && !loading && (
          <div className="mt-2 mb-8">
            <div className="flex justify-between text-xs text-gray-400 mb-1">
              <span>{data.dates[0]}</span>
              <span className="font-medium text-gray-500">Date range</span>
              <span>{data.dates[data.dates.length - 1]}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.001}
              value={dateRange[1]}
              onChange={e => {
                const v = parseFloat(e.target.value)
                setDateRange(r => [r[0], Math.max(v, r[0] + 0.01)])
              }}
              className="w-full accent-blue-500 cursor-pointer"
            />
            <p className="text-xs text-gray-300 text-center mt-1">
              Drag slider to zoom date range
            </p>
          </div>
        )}

        {/* Footer */}
        <footer className="border-t border-gray-100 pt-6 text-xs text-gray-400">
          <div className="flex flex-col sm:flex-row justify-between gap-2">
            <span>
              SIR model: RK4 numerical solver &bull; LSTM: bidirectional encoder + temporal attention + MC Dropout
            </span>
            <span>
              Data: Our World in Data &bull; 229 countries &bull; 2020&ndash;2026
            </span>
          </div>
        </footer>

      </div>
    </div>
  )
}
