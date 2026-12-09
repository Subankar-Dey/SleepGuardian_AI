/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: { extend: { colors: { night: '#0B1120', panel: '#111C2E', raised: '#17243A', cyan: '#38BDF8', ink: '#F8FAFC', muted: '#94A3B8' }, boxShadow: { glow: '0 0 35px rgba(56,189,248,.09)' }, fontFamily: { sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'] } } },
  plugins: [],
}
