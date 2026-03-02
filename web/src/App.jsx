import { useState, useEffect, useMemo } from 'react'
import CountrySelector from './components/CountrySelector'
import SIRChart from './components/SIRChart'
import MetricsPanel from './components/MetricsPanel'
import MethodologySection from './components/MethodologySection'
import SIRAnimation from './components/SIRAnimation'
import { useScrollReveal } from './hooks/useScrollReveal'

const TOGGLE_BTNS = [
  { key: 'showS', label: 'Susceptible', color: 'blue'    },
  { key: 'showI', label: 'Infected',    color: 'red'     },
  { key: 'showR', label: 'Recovered',   color: 'emerald' },
]

const COLOR_ACTIVE = {
  blue:    'bg-blue-50 border-blue-300 text-blue-700',
  red:     'bg-red-50 border-red-300 text-red-700',
  emerald: 'bg-emerald-50 border-emerald-300 text-emerald-700',
}
const COLOR_OFF = 'bg-white border-[#EBEBF0] text-[#A0A0B8]'

// ─── NavBar ──────────────────────────────────────────────────────────────────
function NavBar() {
  const [scrolled, setScrolled] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 80)
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <nav
      className={`fixed top-0 left-0 right-0 z-50 transition-all duration-400 ${
        scrolled
          ? 'bg-dark/90 backdrop-blur-md border-b border-white/8 shadow-xl shadow-black/30'
          : 'bg-transparent'
      }`}
    >
      <div className="max-w-5xl mx-auto px-6 h-14 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="w-2 h-2 rounded-full bg-accent animate-pulse" />
          <span className="text-white text-sm font-semibold tracking-tight">SIR + LSTM</span>
        </div>
        <div className="hidden sm:flex items-center gap-7">
          {[
            { label: 'Model',       href: '#model'       },
            { label: 'Methodology', href: '#methodology' },
            { label: 'Simulation',  href: '#simulation'  },
          ].map(({ label, href }) => (
            <a
              key={href}
              href={href}
              className="text-[#8080A8] hover:text-white text-sm font-medium transition-colors duration-200"
            >
              {label}
            </a>
          ))}
        </div>
      </div>
    </nav>
  )
}

// ─── Hero ────────────────────────────────────────────────────────────────────
function HeroSection() {
  const titleRef = useScrollReveal(0)
  const subRef   = useScrollReveal(140)
  const ctaRef   = useScrollReveal(260)

  return (
    <section className="relative min-h-screen bg-dark flex flex-col justify-center overflow-hidden">

      {/* Gradient mesh */}
      <div className="absolute inset-0 pointer-events-none">
        <div
          className="absolute top-1/4 left-1/5 w-[700px] h-[700px] rounded-full opacity-[0.055]"
          style={{ background: 'radial-gradient(circle, #2451E8 0%, transparent 68%)' }}
        />
        <div
          className="absolute bottom-1/4 right-1/5 w-[500px] h-[500px] rounded-full opacity-[0.04]"
          style={{ background: 'radial-gradient(circle, #DC2626 0%, transparent 68%)' }}
        />
        <div
          className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2
                     w-[900px] h-[900px] rounded-full opacity-[0.025]"
          style={{ background: 'radial-gradient(circle, #059669 0%, transparent 65%)' }}
        />
      </div>

      {/* Dot grid */}
      <div
        className="absolute inset-0 pointer-events-none opacity-[0.18]"
        style={{
          backgroundImage: 'radial-gradient(circle, rgba(255,255,255,0.28) 1px, transparent 1px)',
          backgroundSize: '48px 48px',
        }}
      />

      <div className="relative max-w-5xl mx-auto px-6 py-32 sm:py-40">

        <div ref={titleRef} className="reveal mb-6">
          <p className="eyebrow text-[#4A6AC8] mb-7 tracking-[0.18em]">
            Epidemiological Modeling · COVID-19 · 2020–2026
          </p>
          <h1
            className="display-heading text-white max-w-3xl"
            style={{ fontSize: 'clamp(2.4rem, 6vw, 4.2rem)' }}
          >
            The Mathematics of<br />
            <em className="text-[#6B8EF5]">Contagion</em>,<br />
            Learned from Reality
          </h1>
        </div>

        <div ref={subRef} className="reveal max-w-xl mb-10">
          <p className="text-[#70709A] text-[1.05rem] leading-[1.78]">
            A classical SIR model solved with Runge-Kutta 4 forms the physics backbone.
            A bidirectional LSTM with temporal attention learns the residual — the structured
            gap between differential equations and observed reality — across 50 countries.
          </p>
        </div>

        <div ref={ctaRef} className="reveal flex flex-wrap items-center gap-4">
          <a
            href="#model"
            className="inline-flex items-center gap-2 px-6 py-3 bg-accent text-white rounded-full
                       text-sm font-semibold hover:bg-accent-dark transition-colors
                       shadow-lg shadow-accent/20"
          >
            Explore the Model
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
            </svg>
          </a>
          <a
            href="#methodology"
            className="inline-flex items-center gap-2 px-6 py-3 border border-white/20
                       text-white rounded-full text-sm font-semibold
                       hover:bg-white/8 transition-colors"
          >
            Read Methodology
          </a>
        </div>

        {/* Stats strip */}
        <div className="mt-20 grid grid-cols-2 sm:grid-cols-4 border border-white/8 rounded-2xl overflow-hidden">
          {[
            { value: '50',   label: 'Countries trained'  },
            { value: '6 yr', label: 'Data span'           },
            { value: '90 d', label: 'Forecast horizon'    },
            { value: '±2σ',  label: 'MC Dropout CI'       },
          ].map(({ value, label }) => (
            <div
              key={label}
              className="bg-white/[0.03] hover:bg-white/[0.06] transition-colors px-6 py-5
                         border-r border-white/8 last:border-r-0"
            >
              <p className="font-serif text-[1.6rem] text-white italic leading-none mb-1">{value}</p>
              <p className="text-[#5A5A88] text-[11px] font-medium tracking-wide">{label}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Scroll cue */}
      <div className="absolute bottom-8 left-1/2 -translate-x-1/2 flex flex-col items-center gap-2 opacity-35">
        <div className="w-px h-10 bg-gradient-to-b from-transparent to-[#4A6AC8]" />
        <p className="text-[#4A6AC8] text-[9px] uppercase tracking-[0.2em]">Scroll</p>
      </div>
    </section>
  )
}

// ─── Dashboard ───────────────────────────────────────────────────────────────
function DashboardSection() {
  const [countries, setCountries] = useState([])
  const [selectedISO, setSelectedISO] = useState('USA')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const [showS, setShowS] = useState(false)
  const [showI, setShowI] = useState(true)
  const [showR, setShowR] = useState(false)
  const [dateRange, setDateRange] = useState([0, 1])

  const headRef    = useScrollReveal(0)
  const contentRef = useScrollReveal(100)

  useEffect(() => {
    fetch('/predictions/_index.json')
      .then(r => r.json())
      .then(setCountries)
      .catch(() => setError('Could not load country list. Run export_json.py first.'))
  }, [])

  useEffect(() => {
    if (!selectedISO) return
    setLoading(true)
    setError(null)
    fetch(`/predictions/${selectedISO}.json`)
      .then(r => { if (!r.ok) throw new Error(`No data for ${selectedISO}`); return r.json() })
      .then(d => { setData(d); setDateRange([0, 1]); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [selectedISO])

  const toggleMap = { showS: setShowS, showI: setShowI, showR: setShowR }
  const stateMap  = { showS, showI, showR }

  const selectedCountryName = useMemo(() => {
    const found = countries.find(c => c.iso === selectedISO)
    return found ? found.country : selectedISO
  }, [countries, selectedISO])

  return (
    <section id="model" className="bg-white py-24 sm:py-32 scroll-mt-14">
      <div className="max-w-5xl mx-auto px-6">

        <div ref={headRef} className="reveal mb-10">
          <p className="eyebrow mb-3">Interactive Forecast</p>
          <h2 className="section-heading text-ink mb-4 text-3xl sm:text-[2.6rem]">
            Country-Level Predictions
          </h2>
          <p className="text-ink-2 text-base leading-relaxed max-w-2xl">
            Select any trained country to view historical SIR compartment trajectories alongside
            the 90-day LSTM-corrected forecast with MC Dropout confidence bands.
            The dashed grey line shows the pure SIR physics baseline for direct comparison.
          </p>
        </div>

        <div ref={contentRef} className="reveal">
          <CountrySelector countries={countries} selected={selectedISO} onSelect={setSelectedISO} />

          {error && (
            <div className="rounded-xl border border-red-100 bg-red-50 text-red-600 p-4 text-sm mb-6">
              {error}
            </div>
          )}

          {data && !loading && (
            <MetricsPanel metrics={data.metrics} country={selectedCountryName} />
          )}

          {/* Curve toggles */}
          <div className="flex items-center gap-2 mb-5 flex-wrap">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-3 mr-1">
              Curves
            </span>
            {TOGGLE_BTNS.map(({ key, label, color }) => {
              const active = stateMap[key]
              return (
                <button
                  key={key}
                  onClick={() => toggleMap[key](v => !v)}
                  className={`px-4 py-1.5 rounded-full text-xs font-semibold border transition-all duration-200
                    ${active ? COLOR_ACTIVE[color] : COLOR_OFF}`}
                >
                  {label}
                </button>
              )
            })}
            <span className="text-[11px] text-ink-3 ml-1">
              · SIR baseline (grey dashed) + LSTM forecast always shown
            </span>
          </div>

          {loading && (
            <div className="glass-card flex items-center justify-center h-96 text-ink-3 text-sm">
              <div className="flex items-center gap-3">
                <div className="w-4 h-4 border-2 border-accent/20 border-t-accent rounded-full animate-spin" />
                Loading {selectedCountryName}…
              </div>
            </div>
          )}

          {data && !loading && (
            <SIRChart
              data={data}
              dateRange={dateRange}
              showS={showS}
              showI={showI}
              showR={showR}
            />
          )}

          {data && !loading && (
            <div className="mt-3 mb-2">
              <div className="flex justify-between text-xs text-ink-3 mb-2">
                <span className="font-mono">{data.dates[0]}</span>
                <span className="font-medium text-ink-2">Date window</span>
                <span className="font-mono">{data.dates[data.dates.length - 1]}</span>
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
              />
              <p className="text-[11px] text-ink-3 text-center mt-2">Drag to zoom date window</p>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

// ─── Root ────────────────────────────────────────────────────────────────────
export default function App() {
  return (
    <div className="overflow-x-hidden">
      <NavBar />
      <HeroSection />
      <DashboardSection />
      <MethodologySection />
      <SIRAnimation />

      {/* Footer */}
      <footer className="bg-white border-t border-[#EBEBF0] py-12">
        <div className="max-w-5xl mx-auto px-6 flex flex-col sm:flex-row justify-between gap-8">
          <div>
            <div className="flex items-center gap-2 mb-3">
              <span className="w-2 h-2 rounded-full bg-accent" />
              <span className="text-sm font-semibold text-ink">SIR + LSTM</span>
            </div>
            <p className="text-xs text-ink-3 max-w-xs leading-relaxed">
              Physics-guided residual forecasting for COVID-19 epidemiological modeling.
              SIR solved via Runge-Kutta 4; residuals learned by a bidirectional LSTM with
              temporal attention and Monte Carlo Dropout uncertainty.
            </p>
          </div>
          <div className="text-right text-xs text-ink-3 space-y-1 font-mono">
            <p>Data · Our World in Data</p>
            <p>229 eligible countries · 2020–2026</p>
            <p>γ = 1/18 &nbsp;·&nbsp; SEQ_LEN = 30 &nbsp;·&nbsp; MC passes = 50</p>
            <p className="mt-3 font-sans text-[10px] tracking-wider uppercase text-[#C0C0D8]">
              Epidemiological Modeling Project
            </p>
          </div>
        </div>
      </footer>
    </div>
  )
}
