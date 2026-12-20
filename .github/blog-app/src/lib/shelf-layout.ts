/** Balance the two main tiers, with up to five books per tier. */
export function shelfLayout<T>(items: readonly T[]) {
  const rows = Math.max(2, Math.ceil(items.length / 5));
  const columns = Math.max(1, Math.ceil(items.length / rows));
  const spacing = Math.min(2.6, 8 / columns);
  const height = 1.6 + rows * 2.95;
  return {
    rows, height,
    boards: Array.from({length: rows + 1}, (_, row) => .6 + row * 2.95),
    entries: items.map((item, index) => {
      const row = Math.floor(index / columns);
      const rowSize = Math.min(columns, items.length - row * columns);
      return {
        item,
        x: (index % columns - (rowSize - 1) / 2) * spacing,
        y: 1.9 + (rows - 1 - row) * 2.95,
        z: .12 + index % 2 * .08,
      };
    }),
  };
}
