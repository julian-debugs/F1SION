/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        f1: {
          red: "#E10600",
          dark: "#07080B",
          panel: "#10131B",
          border: "#1F2432",
          accent: "#22C55E",
          // Brand red is for the primary action and the active tab only.
          "red-hover": "#FF2A1F",
        },
        // Semantic roles (text tones; pair with /10 fills and /30 borders):
        // error = red-300 on red-500/10, warning = amber, info = sky,
        // success = emerald.
        role: {
          error: "#FCA5A5",
          warn: "#FCD34D",
          info: "#7DD3FC",
          success: "#6EE7B7",
        },
      },
      // Type scale. Nothing below 11px. Display sizes use text-2xl and up.
      fontSize: {
        caption: ["11px", { lineHeight: "16px" }],
        title: ["12px", { lineHeight: "16px" }],
        body: ["13px", { lineHeight: "18px" }],
        heading: ["14px", { lineHeight: "20px" }],
      },
      fontFamily: {
        f1: ["Formula1", "sans-serif"],
        "f1-bold": ["Formula1-Bold", "sans-serif"],
        "f1-display-bold": ["Formula1-Display-Bold", "Formula1-Bold", "sans-serif"],
        "f1-wide": ["Formula1-Wide", "sans-serif"],
        "f1-black": ["Formula1-Black", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
}
