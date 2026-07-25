/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./src/**/*.{js,ts,jsx,tsx,mdx}'],
  theme: {
    extend: {
      colors: {
        ink: '#23312E',
        paper: '#F2EFE7',
        sage: '#177A53',
        ember: '#D05F1E',
        harbor: '#3C63C4',
        orchid: '#A33A8E',
        mist: '#E4DFD2',
      },
      fontFamily: {
        display: ['var(--font-fraunces)', 'serif'],
        body: ['var(--font-source-sans)', 'sans-serif'],
        mono: ['var(--font-plex-mono)', 'monospace'],
      },
    },
  },
  plugins: [],
};
