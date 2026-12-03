/** JS mirror of tokens.css for canvas / WebGL / SVG code. Keep in sync with tokens.css. */
export const tokens = {
  bg: "#08080a",
  panel: "#121216",
  border: "#2b2b33",
  text: "#f4f1eb",
  text2: "#b3afbb",
  text3: "#8c8896",
  primary: "#6941d9",
  focus: "#bda7ff",
  series1: "#8a6cf0",
  series2: "#bb8226",
  // particle palette (0..1 RGB)
  particle: {
    ivory: [0.95, 0.93, 0.88] as const,
    gold: [0.9, 0.68, 0.32] as const,
    violet: [0.6, 0.47, 0.98] as const,
    paleGold: [0.97, 0.87, 0.66] as const,
  },
  // sequential violet ramp for heatmaps on the dark panel (low -> high)
  seqViolet: ["#1a1822", "#251f3a", "#33285a", "#433280", "#563fa8", "#6b52cc", "#8a6cf0", "#a994f6"],
};
