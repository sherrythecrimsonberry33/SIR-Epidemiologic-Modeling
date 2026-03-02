import { useRef, useEffect, useState, useCallback } from 'react'
import { useScrollReveal } from '../hooks/useScrollReveal'

const W = 620
const H = 360
const N = 120
const N_I0 = 7
const R_INFECT = 36
const P_INFECT = 0.018
const RECOVERY_FRAMES = 85
const SPEED = 0.55
const NODE_R = 4.5

function makeNodes() {
  const nodes = []
  for (let i = 0; i < N; i++) {
    const a = Math.random() * 2 * Math.PI
    const spd = SPEED * (0.6 + Math.random() * 0.8)
    nodes.push({
      x: NODE_R + Math.random() * (W - NODE_R * 2),
      y: NODE_R + Math.random() * (H - NODE_R * 2),
      vx: Math.cos(a) * spd,
      vy: Math.sin(a) * spd,
      state: 'S',
      timer: 0,
    })
  }
  for (let i = 0; i < N_I0; i++) nodes[i].state = 'I'
  return nodes
}

export default function SIRAnimation() {
  const canvasRef = useRef(null)
  const nodesRef = useRef(makeNodes())
  const rafRef = useRef(null)
  const runRef = useRef(true)
  const frameRef = useRef(0)
  const [counts, setCounts] = useState({ S: N - N_I0, I: N_I0, R: 0 })
  const [running, setRunning] = useState(true)
  const [done, setDone] = useState(false)
  const headRef = useScrollReveal(0)

  const reset = useCallback(() => {
    nodesRef.current = makeNodes()
    runRef.current = true
    frameRef.current = 0
    setRunning(true)
    setDone(false)
    setCounts({ S: N - N_I0, I: N_I0, R: 0 })
  }, [])

  const togglePause = useCallback(() => {
    runRef.current = !runRef.current
    setRunning(v => !v)
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')

    const draw = () => {
      const nodes = nodesRef.current

      if (runRef.current) {
        frameRef.current++

        // Move with boundary bounce
        for (const n of nodes) {
          n.x += n.vx
          n.y += n.vy
          if (n.x < NODE_R) { n.vx = Math.abs(n.vx); n.x = NODE_R }
          if (n.x > W - NODE_R) { n.vx = -Math.abs(n.vx); n.x = W - NODE_R }
          if (n.y < NODE_R) { n.vy = Math.abs(n.vy); n.y = NODE_R }
          if (n.y > H - NODE_R) { n.vy = -Math.abs(n.vy); n.y = H - NODE_R }
        }

        // Spread infection and recover
        for (const n of nodes) {
          if (n.state !== 'I') continue
          n.timer++
          if (n.timer >= RECOVERY_FRAMES) { n.state = 'R'; continue }
          for (const m of nodes) {
            if (m.state !== 'S') continue
            const dx = m.x - n.x
            const dy = m.y - n.y
            if (dx * dx + dy * dy < R_INFECT * R_INFECT && Math.random() < P_INFECT) {
              m.state = 'I'
              m.timer = 0
            }
          }
        }

        // Update counts every 5 frames
        if (frameRef.current % 5 === 0) {
          let S = 0, I = 0, R = 0
          for (const n of nodes) {
            if (n.state === 'S') S++
            else if (n.state === 'I') I++
            else R++
          }
          setCounts({ S, I, R })
          if (I === 0 && R > 0) {
            setDone(true)
            runRef.current = false
            setRunning(false)
          }
        }
      }

      // ── Render ──
      ctx.fillStyle = '#080810'
      ctx.fillRect(0, 0, W, H)

      // Subtle dot grid
      ctx.fillStyle = 'rgba(255,255,255,0.025)'
      for (let gx = 0; gx < W; gx += 40) {
        for (let gy = 0; gy < H; gy += 40) {
          ctx.beginPath()
          ctx.arc(gx, gy, 1, 0, Math.PI * 2)
          ctx.fill()
        }
      }

      // Infection radius glow
      for (const n of nodes) {
        if (n.state !== 'I') continue
        const g = ctx.createRadialGradient(n.x, n.y, 0, n.x, n.y, R_INFECT)
        g.addColorStop(0, 'rgba(220,38,38,0.07)')
        g.addColorStop(1, 'rgba(220,38,38,0)')
        ctx.beginPath()
        ctx.arc(n.x, n.y, R_INFECT, 0, Math.PI * 2)
        ctx.fillStyle = g
        ctx.fill()
      }

      // Nodes
      for (const n of nodes) {
        const [fill, glow] =
          n.state === 'S' ? ['rgba(37,99,235,0.88)', 'rgba(37,99,235,0.18)']
          : n.state === 'I' ? ['rgba(220,38,38,0.92)', 'rgba(220,38,38,0.22)']
          : ['rgba(5,150,105,0.85)', 'rgba(5,150,105,0.18)']

        // Soft outer glow
        ctx.beginPath()
        ctx.arc(n.x, n.y, NODE_R + 4, 0, Math.PI * 2)
        ctx.fillStyle = glow
        ctx.fill()

        // Core circle
        ctx.beginPath()
        ctx.arc(n.x, n.y, NODE_R, 0, Math.PI * 2)
        ctx.fillStyle = fill
        ctx.fill()
      }

      rafRef.current = requestAnimationFrame(draw)
    }

    rafRef.current = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(rafRef.current)
  }, [])

  const pct = v => ((v / N) * 100).toFixed(1)

  return (
    <section id="simulation" className="bg-dark py-24 sm:py-32">
      <div className="max-w-5xl mx-auto px-6">

        <div ref={headRef} className="reveal mb-12">
          <p className="eyebrow text-[#6B8EF5] mb-4">Live Simulation</p>
          <h2 className="section-heading text-white mb-5 text-4xl sm:text-5xl">
            Watch the Epidemic<br />
            <em>Unfold in Real Time</em>
          </h2>
          <p className="text-[#7070A0] text-base leading-[1.8] max-w-2xl">
            A stochastic particle simulation of the SIR model. Each node is an individual moving
            through three states —{' '}
            <span className="text-[#6090F5]">susceptible</span>,{' '}
            <span className="text-red-400">infected</span>, and{' '}
            <span className="text-emerald-400">recovered</span>.
            Transmission is probabilistic within the infection radius. Watch exponential growth
            peak, then herd immunity drive the epidemic to zero.
          </p>
        </div>

        <div className="flex flex-col lg:flex-row gap-8 items-start">
          {/* Canvas */}
          <div className="relative rounded-2xl overflow-hidden border border-white/10 shadow-2xl flex-shrink-0">
            <canvas
              ref={canvasRef}
              width={W}
              height={H}
              style={{ display: 'block', maxWidth: '100%' }}
            />
            {done && (
              <div className="absolute inset-0 flex items-center justify-center bg-dark/70 backdrop-blur-sm">
                <div className="text-center px-8 py-8 rounded-2xl bg-white/5 border border-white/15 shadow-xl">
                  <p className="font-serif text-xl italic text-white mb-1">Epidemic resolved</p>
                  <p className="text-[#7070A0] text-sm mb-5">All infected individuals recovered</p>
                  <button
                    onClick={reset}
                    className="px-6 py-2.5 bg-accent text-white rounded-full text-sm font-semibold
                               hover:bg-accent-dark transition-colors shadow-lg shadow-accent/25"
                  >
                    Run Again
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Stats + controls */}
          <div className="flex flex-col gap-4 flex-1 min-w-[200px]">
            {[
              { label: 'Susceptible', k: 'S', color: '#2563EB', bg: 'rgba(37,99,235,0.08)', border: 'rgba(37,99,235,0.2)' },
              { label: 'Infected',    k: 'I', color: '#DC2626', bg: 'rgba(220,38,38,0.08)',  border: 'rgba(220,38,38,0.2)' },
              { label: 'Recovered',  k: 'R', color: '#059669', bg: 'rgba(5,150,105,0.08)',  border: 'rgba(5,150,105,0.2)' },
            ].map(({ label, k, color, bg, border }) => (
              <div key={k} className="rounded-xl p-4 border"
                style={{ background: bg, borderColor: border }}>
                <div className="flex items-center justify-between mb-1.5">
                  <div className="flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full" style={{ background: color }} />
                    <span className="text-[11px] font-semibold uppercase tracking-wider"
                      style={{ color }}>
                      {label}
                    </span>
                  </div>
                  <span className="text-[#6060A0] text-xs font-mono">{pct(counts[k])}%</span>
                </div>
                <div className="font-sans text-white font-bold text-3xl tabular-nums">{counts[k]}</div>
                <div className="mt-2.5 h-1 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${pct(counts[k])}%`, background: color }}
                  />
                </div>
              </div>
            ))}

            <div className="flex gap-2 mt-1">
              <button
                onClick={togglePause}
                className="flex-1 py-2.5 rounded-xl border border-white/20 text-[#B0B0D0] text-sm
                           font-medium hover:bg-white/8 hover:text-white transition-all"
              >
                {running ? '⏸ Pause' : '▶ Resume'}
              </button>
              <button
                onClick={reset}
                className="flex-1 py-2.5 rounded-xl border border-white/20 text-[#B0B0D0] text-sm
                           font-medium hover:bg-white/8 hover:text-white transition-all"
              >
                ↺ Reset
              </button>
            </div>

            <div className="text-[#4A4A78] text-xs leading-loose border-t border-white/8 pt-4 font-mono">
              <p>γ = 1/18 · recovery rate</p>
              <p>β = R₀ · γ · transmission</p>
              <p>r = {R_INFECT}px · infection radius</p>
              <p>p = {P_INFECT} · spread probability</p>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
