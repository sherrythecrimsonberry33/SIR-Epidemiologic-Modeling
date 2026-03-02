/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', 'sans-serif'],
        serif: ['"DM Serif Display"', 'Georgia', 'serif'],
        mono: ['"DM Mono"', '"Fira Code"', 'monospace'],
      },
      colors: {
        dark: '#080810',
        paper: '#FAFAF7',
        ink: {
          DEFAULT: '#0E0E1A',
          2: '#52526B',
          3: '#A0A0B8',
        },
        accent: {
          DEFAULT: '#2451E8',
          light: '#EEF2FF',
          dark: '#1A3CBF',
        },
        sir: {
          s: '#2563EB',
          i: '#DC2626',
          r: '#059669',
          line: '#94A3B8',
          forecast: '#EA580C',
        },
      },
      letterSpacing: {
        tighter: '-0.03em',
        tight: '-0.02em',
        widest: '0.18em',
      },
    },
  },
  plugins: [],
}
