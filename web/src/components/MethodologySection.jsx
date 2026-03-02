import { useScrollReveal } from '../hooks/useScrollReveal'

/** Inline math fraction rendered via CSS */
const Frac = ({ n, d }) => (
  <span className="math-frac">
    <span className="num">{n}</span>
    <span className="den">{d}</span>
  </span>
)

/** One line of a display equation */
const Eq = ({ children, color }) => (
  <div
    className="font-mono text-[0.875rem] leading-[2.3]"
    style={{ color: color ?? 'var(--ink)' }}
  >
    {children}
  </div>
)

/** Equation block container */
const Block = ({ children, label }) => (
  <div className="relative rounded-xl border border-[#EBEBF0] bg-[#F7F7FB] px-6 py-5 my-5 overflow-x-auto">
    {label && (
      <span className="absolute top-3 right-4 text-[10px] font-semibold uppercase tracking-[0.15em] text-[#B0B0C8]">
        {label}
      </span>
    )}
    {children}
  </div>
)

/** Colored compartment pill */
const Pill = ({ color, children }) => (
  <span
    className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold border"
    style={{ borderColor: color + '50', background: color + '12', color }}
  >
    <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: color }} />
    {children}
  </span>
)

export default function MethodologySection() {
  const h1  = useScrollReveal(0)
  const p1  = useScrollReveal(0)
  const p2  = useScrollReveal(0)
  const p3  = useScrollReveal(0)
  const p4  = useScrollReveal(0)

  return (
    <section id="methodology" className="bg-paper py-24 sm:py-32">
      <div className="max-w-3xl mx-auto px-6">

        {/* ── Header ── */}
        <div ref={h1} className="reveal mb-16">
          <p className="eyebrow mb-3">Mathematical Foundation</p>
          <h2 className="section-heading text-ink mb-5 text-3xl sm:text-[2.6rem]">
            From Classical ODEs<br />
            <em>to Residual Learning</em>
          </h2>
          <p className="text-ink-2 text-base leading-[1.85] max-w-2xl">
            This project began as a classical epidemiological simulation — a deterministic SIR model
            solved with Runge-Kutta 4. Phase one is mathematically rigorous and physically motivated.
            Phase two asks a harder question: what does the physics model <em>miss</em>,
            and can a neural network learn that structured gap?
          </p>
        </div>

        {/* ── Phase 1: SIR ── */}
        <div ref={p1} className="reveal mb-16">
          <div className="flex items-center gap-3 mb-6">
            <span className="flex-shrink-0 w-7 h-7 rounded-full bg-accent text-white text-xs font-bold
                             flex items-center justify-center">1</span>
            <h3 className="font-serif text-2xl text-ink">The SIR Compartmental Model</h3>
          </div>

          <p className="text-ink-2 leading-[1.85] mb-5">
            The SIR model partitions a closed population <em>N</em> into three mutually exclusive
            compartments. The conservation law <strong>S + I + R = N</strong> holds at all times —
            the system is mass-preserving by construction.
          </p>

          <div className="flex flex-wrap gap-2 mb-6">
            <Pill color="#2563EB">S — Susceptible</Pill>
            <Pill color="#DC2626">I — Infectious</Pill>
            <Pill color="#059669">R — Removed (recovered + dead)</Pill>
          </div>

          <Block label="SIR System · 3 Coupled ODEs">
            <Eq color="#2563EB">
              <Frac n="dS" d="dt" /> &nbsp;= −β · S · I / N
            </Eq>
            <Eq color="#DC2626">
              <Frac n="dI" d="dt" /> &nbsp;= &nbsp;β · S · I / N − γ · I
            </Eq>
            <Eq color="#059669">
              <Frac n="dR" d="dt" /> &nbsp;= &nbsp;γ · I
            </Eq>
          </Block>

          <div className="grid sm:grid-cols-2 gap-4 my-6 text-sm">
            <div className="rounded-xl border border-[#EBEBF0] p-4 bg-white">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#B0B0C8] mb-2.5">Parameters</p>
              <div className="space-y-2 text-ink-2">
                <p><span className="font-mono text-xs text-ink">β</span> — transmission rate &nbsp;(β = R₀ · γ)</p>
                <p><span className="font-mono text-xs text-ink">γ</span> — recovery rate &nbsp;= 1 / 18 day⁻¹</p>
                <p><span className="font-mono text-xs text-ink">R₀</span> — basic reproduction number</p>
                <p><span className="font-mono text-xs text-ink">N</span> — total population (conserved)</p>
              </div>
            </div>
            <div className="rounded-xl border border-[#EBEBF0] p-4 bg-white">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#B0B0C8] mb-2.5">Dynamics</p>
              <div className="space-y-2 text-ink-2">
                <p>R₀ &gt; 1 → epidemic grows</p>
                <p>R₀ &lt; 1 → epidemic declines</p>
                <p>Herd immunity threshold: 1 − 1 / R₀</p>
                <p>γ = 1/18 reflects 18-day infectious window</p>
              </div>
            </div>
          </div>

          <p className="text-ink-2 leading-[1.85] mb-4">
            The equations are integrated numerically with <strong>fourth-order Runge-Kutta (RK4)</strong>,
            achieving O(h⁵) local truncation error per step. At the day-scale timesteps typical of
            epidemiological modeling, this produces near-exact trajectories:
          </p>

          <Block label="RK4 Integrator">
            <Eq color="#A0A0B8">k₁ = f(uₙ, &nbsp;tₙ)</Eq>
            <Eq color="#A0A0B8">k₂ = f(uₙ + ½Δt · k₁, &nbsp;tₙ + ½Δt)</Eq>
            <Eq color="#A0A0B8">k₃ = f(uₙ + ½Δt · k₂, &nbsp;tₙ + ½Δt)</Eq>
            <Eq color="#A0A0B8">k₄ = f(uₙ + &nbsp;Δt · k₃, &nbsp;tₙ + &nbsp;Δt)</Eq>
            <Eq>
              u<sub>n+1</sub> = uₙ + <Frac n="Δt" d="6" />(k₁ + 2k₂ + 2k₃ + k₄)
            </Eq>
          </Block>

          <div className="rounded-xl border border-accent/20 bg-accent/5 p-5 mt-5">
            <p className="text-sm font-semibold text-accent mb-1.5">Why this is mathematically sound</p>
            <p className="text-sm text-ink-2 leading-relaxed">
              The SIR ODE system satisfies Lipschitz continuity, guaranteeing a unique solution by
              Picard-Lindelöf. Conservation S+I+R=N is an exact invariant. RK4 introduces no more
              than 10⁻⁸ numerical error per step at Δt=1 day — negligible for epidemic timescales.
              The original project phase used this solver as implemented in{' '}
              <code className="font-mono text-xs bg-accent/10 px-1.5 py-0.5 rounded">SIR_MODEL.py</code>,
              which is still imported and reused for all 90-day extensions in the current pipeline.
            </p>
          </div>
        </div>

        {/* ── The limitation ── */}
        <div ref={p2} className="reveal mb-16">
          <div className="flex items-center gap-3 mb-5">
            <span className="flex-shrink-0 w-7 h-7 rounded-full bg-[#DC2626] text-white text-xs font-bold
                             flex items-center justify-center">!</span>
            <h3 className="font-serif text-2xl text-ink">The Problem: Static R₀</h3>
          </div>

          <p className="text-ink-2 leading-[1.85] mb-5">
            A classical SIR model with fixed β cannot represent what actually happened during COVID-19.
            The effective reproduction number was not a constant — it was a time-varying function of
            human behavior, policy, and viral evolution:
          </p>

          <div className="grid sm:grid-cols-3 gap-3 text-sm mb-5">
            {[
              { period: 'Early 2020',   r: '2.5–3.5', note: 'Pre-intervention spread' },
              { period: 'Lockdowns',    r: '0.6–0.9', note: 'Behavioral suppression'  },
              { period: 'Omicron 2022', r: '4.5–6.0', note: 'Variant-driven surge'    },
            ].map(({ period, r, note }) => (
              <div key={period} className="rounded-xl border border-[#EBEBF0] p-4 bg-white">
                <p className="font-mono text-[10px] text-[#B0B0C8] mb-1.5">{period}</p>
                <p className="text-[1.5rem] font-bold text-ink font-mono leading-tight">R₀ ≈ {r}</p>
                <p className="text-xs text-ink-2 mt-1.5">{note}</p>
              </div>
            ))}
          </div>

          <p className="text-ink-2 leading-[1.85]">
            Any single-R₀ model produces one smooth bell curve that diverges from reality within
            weeks. This observation motivated phase two: preserve the SIR as a physics backbone
            while letting a neural network learn what it cannot express.
          </p>
        </div>

        {/* ── Phase 2: Residual LSTM ── */}
        <div ref={p3} className="reveal mb-16">
          <div className="flex items-center gap-3 mb-6">
            <span className="flex-shrink-0 w-7 h-7 rounded-full bg-ink text-white text-xs font-bold
                             flex items-center justify-center">2</span>
            <h3 className="font-serif text-2xl text-ink">Residual Learning with LSTM</h3>
          </div>

          <p className="text-ink-2 leading-[1.85] mb-4">
            Instead of replacing the physics model, the LSTM is trained exclusively on its
            <em> error signal</em> — the residual between what the SIR predicts and what reality
            actually observed:
          </p>

          <Block label="Residual Decomposition">
            <Eq color="#A0A0B8">
              ε(t) &nbsp;= &nbsp;I<sub>real</sub>(t+1) − I<sub>SIR</sub>(t+1)
            </Eq>
            <Eq>
              I<sub>forecast</sub>(t+1) = I<sub>SIR</sub>(t+1) + LSTM(ε, t)
            </Eq>
          </Block>

          <p className="text-ink-2 leading-[1.85] mb-5">
            The LSTM encoder receives a 30-day sliding window of 8 features: SIR compartments
            (S, I, R), effective reproduction number R_eff (time-varying, from real surveillance),
            new cases per million, stringency index, vaccination rate, and the one-step SIR
            prediction I<sub>SIR</sub>. The decoder predicts the next residual ε̂.
          </p>

          <div className="rounded-xl border border-[#EBEBF0] bg-white p-5 mb-5 overflow-x-auto">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#B0B0C8] mb-3">Architecture</p>
            <div className="font-mono text-xs leading-[1.9] text-ink-2 space-y-0.5">
              <p>Input [batch, 30, 8] + CountryEmbedding[16]</p>
              <p className="pl-5 text-[#8080A8]">→ Bidir LSTM encoder &nbsp;(hidden=128, layers=2, dropout=0.2)</p>
              <p className="pl-5 text-[#8080A8]">→ Temporal self-attention &nbsp;(d_key=64, residual + LayerNorm)</p>
              <p className="pl-5 text-[#8080A8]">→ Context vector → LSTM decoder &nbsp;(1 step, h=128)</p>
              <p className="pl-5 text-ink">→ MC Dropout (50 passes) → ε̂ ± 2σ</p>
            </div>
          </div>

          <p className="text-ink-2 leading-[1.85] mb-4">
            Monte Carlo Dropout generates calibrated uncertainty: 50 stochastic forward passes with
            dropout active at inference produce a distribution over residuals. The forecast band is
            mean ± 2σ, where σ comes directly from the empirical variance of the 50 predictions.
          </p>

          <div className="rounded-xl border border-[#059669]/25 bg-[#059669]/5 p-5">
            <p className="text-sm font-semibold text-[#059669] mb-1.5">Why residuals, not end-to-end?</p>
            <p className="text-sm text-ink-2 leading-relaxed">
              The SIR physics model is already tight — residuals have mean ≈ 0.000022 and
              σ ≈ 0.000245 in normalized units. The LSTM only needs to learn structured
              deviations: policy shocks, variant waves, behavioral fatigue. Training on residuals
              converges faster, produces physically interpretable uncertainty, and respects the
              conservation structure S+I+R=N inherited from the SIR backbone.
            </p>
          </div>
        </div>

        {/* ── Comparison table ── */}
        <div ref={p4} className="reveal">
          <h3 className="font-serif text-2xl text-ink mb-5">Model Comparison</h3>
          <div className="overflow-x-auto rounded-xl border border-[#EBEBF0]">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-[#EBEBF0] bg-[#F7F7FB]">
                  <th className="text-left px-5 py-3.5 text-[10px] font-semibold uppercase tracking-wider text-ink-3">Property</th>
                  <th className="text-left px-5 py-3.5 text-[10px] font-semibold uppercase tracking-wider text-ink-3">SIR only</th>
                  <th className="text-left px-5 py-3.5 text-[10px] font-semibold uppercase tracking-wider text-accent">SIR + LSTM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EBEBF0] bg-white">
                {[
                  ['β(t)',              'Static R₀ snapshot',         'Time-varying R_eff from data' ],
                  ['Forecast horizon',  '90 days · RK4',              '90 days · RK4 + residual'     ],
                  ['Uncertainty',       'None',                        'MC Dropout ±2σ'               ],
                  ['Policy effects',    'Invisible (fixed β)',         'Learned from residuals'       ],
                  ['Conservation',      'S + I + R = 1 ✓',            'S + I + R ≈ 1 ✓'             ],
                  ['Countries trained', '229 eligible',                '50 trained (GPU)'             ],
                ].map(([prop, col1, col2]) => (
                  <tr key={prop}>
                    <td className="px-5 py-3.5 font-mono text-xs text-ink-2">{prop}</td>
                    <td className="px-5 py-3.5 text-ink-2">{col1}</td>
                    <td className="px-5 py-3.5 text-accent font-medium">{col2}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

      </div>
    </section>
  )
}
