// Map a position in [0, 1] to a feature value through its training quantiles, so that
// skewed features (population, GDP, counts) stay usable on a linear slider.
export function fromPosition(quantiles, position) {
  const x = Math.min(1, Math.max(0, position)) * (quantiles.length - 1);
  const i = Math.min(Math.floor(x), quantiles.length - 2);
  return quantiles[i] + (quantiles[i + 1] - quantiles[i]) * (x - i);
}

export function toPosition(quantiles, value) {
  const n = quantiles.length - 1;
  if (value < quantiles[0]) return 0;
  if (value > quantiles[n]) return 1;
  // Repeated quantiles (many zero counts) form a flat run: sit in its middle.
  const same = quantiles.flatMap((q, i) => (q === value ? [i] : []));
  if (same.length) return (same[0] + same.at(-1)) / 2 / n;
  const i = quantiles.findIndex((q) => q > value) - 1;
  return (i + (value - quantiles[i]) / (quantiles[i + 1] - quantiles[i])) / n;
}
