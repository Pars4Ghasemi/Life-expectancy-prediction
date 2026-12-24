// In-browser inference for the exported gradient-boosted trees (mirrors sklearn's predictor).
// Node layout: [feature, threshold, left, right, missingGoesLeft, leafValue, isLeaf]
export function predict(model, values) {
  if (values.length !== model.features.length) {
    throw new Error(`expected ${model.features.length} values, got ${values.length}`);
  }
  let total = model.baseline;
  for (const tree of model.trees) {
    let node = tree[0];
    while (!node[6]) {
      const [feature, threshold, left, right, missingLeft] = node;
      const x = values[feature];
      // JSON has no Infinity: a null or "Infinity" threshold on a split means +inf.
      const limit = threshold === null ? Infinity : Number(threshold);
      const goLeft = x === null || Number.isNaN(x) ? Boolean(missingLeft) : x <= limit;
      node = tree[goLeft ? left : right];
    }
    total += node[5];
  }
  return total;
}
