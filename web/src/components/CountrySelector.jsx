import { useMemo, useState } from 'react'

export default function CountrySelector({ countries, selected, onSelect }) {
  const [search, setSearch] = useState('')

  const filtered = useMemo(() => {
    if (!search) return countries
    const q = search.toLowerCase()
    return countries.filter(c => c.country.toLowerCase().includes(q))
  }, [countries, search])

  const grouped = useMemo(() => {
    const map = {}
    for (const c of filtered) {
      const cont = c.continent || 'Other'
      if (!map[cont]) map[cont] = []
      map[cont].push(c)
    }
    return Object.entries(map).sort(([a], [b]) => a.localeCompare(b))
  }, [filtered])

  const selectedCountry = countries.find(c => c.iso === selected)

  return (
    <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3 mb-7 flex-wrap">
      <label className="text-[10px] font-semibold text-ink-3 uppercase tracking-[0.15em] shrink-0">
        Country
      </label>

      {/* Search */}
      <div className="relative">
        <svg
          className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-ink-3 pointer-events-none"
          fill="none" stroke="currentColor" viewBox="0 0 24 24"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
            d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
        <input
          type="text"
          placeholder="Search…"
          value={search}
          onChange={e => setSearch(e.target.value)}
          className="pl-8 pr-3 py-2 border border-[#EBEBF0] rounded-xl text-sm bg-white
                     focus:ring-2 focus:ring-accent/20 focus:border-accent/40 outline-none
                     w-40 text-ink placeholder:text-ink-3 transition-shadow font-sans"
        />
      </div>

      {/* Select */}
      <select
        value={selected}
        onChange={e => onSelect(e.target.value)}
        className="border border-[#EBEBF0] rounded-xl px-3 py-2 text-sm bg-white
                   focus:ring-2 focus:ring-accent/20 focus:border-accent/40 outline-none
                   min-w-56 max-w-xs cursor-pointer text-ink shadow-sm font-sans"
      >
        {grouped.map(([continent, cs]) => (
          <optgroup key={continent} label={continent}>
            {cs.map(c => (
              <option key={c.iso} value={c.iso}>{c.country}</option>
            ))}
          </optgroup>
        ))}
      </select>

      {/* Selected badge */}
      {selectedCountry && (
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-accent/8 border border-accent/20">
          <span className="w-1.5 h-1.5 rounded-full bg-accent" />
          <span className="text-sm font-medium text-accent">{selectedCountry.country}</span>
          {selectedCountry.continent && (
            <span className="text-xs text-accent/55">· {selectedCountry.continent}</span>
          )}
        </div>
      )}
    </div>
  )
}
