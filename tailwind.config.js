/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./app/static/**/*.{html,js}", "./app/templates/**/*.html"],
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#eef2ff",
          400: "#818cf8",
          500: "#6366f1",
          600: "#4f46e5",
        },
      },
    },
  },
  plugins: [],
};
