import { useMemo, useState } from 'react'

export default function CountrySelector({ countries, selected, onSelect }) {
  const [search, setSearch] = useState('')

  const filtered = useMemo(() => {
    if (!search) return countries
    const q = search.toLowerCase()
    return countries.filter(c => c.country.toLowerCase().includes(q))
  }, [countries, search])

  // Group by continent for the select optgroup
  const grouped = useMemo(() => {
    const map = {}
    for (const c of filtered) {
      const cont = c.continent || 'Other'
      if (!map[cont]) map[cont] = []
      map[cont].push(c)
    }
    return Object.entries(map).sort(([a], [b]) => a.localeCompare(b))
  }, [filtered])

  return (
    <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3 mb-6">
      <label className="text-sm font-medium text-gray-500 shrink-0">Country</label>

      {/* Search input */}
      <input
        type="text"
        placeholder="Search..."
        value={search}
        onChange={e => setSearch(e.target.value)}
        className="border border-gray-200 rounded-xl px-3 py-2 text-sm bg-white shadow-sm
                   focus:ring-2 focus:ring-blue-200 focus:border-blue-300 outline-none w-36"
      />

      {/* Country select */}
      <select
        value={selected}
        onChange={e => onSelect(e.target.value)}
        className="border border-gray-200 rounded-xl px-3 py-2 text-sm bg-white shadow-sm
                   focus:ring-2 focus:ring-blue-200 focus:border-blue-300 outline-none
                   min-w-52 max-w-xs cursor-pointer"
      >
        {grouped.map(([continent, cs]) => (
          <optgroup key={continent} label={continent}>
            {cs.map(c => (
              <option key={c.iso} value={c.iso}>{c.country}</option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  )
}
