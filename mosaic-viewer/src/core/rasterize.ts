// even-odd polygon fill sampled at pixel centres, which is what rasterio does by default and reproduces the dataset masks exactly
export type Ring = readonly (readonly [number, number])[]; // pixel coordinates

export function fillPolygon(rings: readonly Ring[], size: number, value: number, out: Uint16Array): void {
  const xs: number[] = [];
  for (let row = 0; row < size; row++) {
    const yc = row + 0.5;
    xs.length = 0;
    for (const ring of rings) {
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [x0, y0] = ring[j] as [number, number];
        const [x1, y1] = ring[i] as [number, number];
        if (y0 > yc !== y1 > yc) xs.push(x0 + ((yc - y0) / (y1 - y0)) * (x1 - x0));
      }
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const from = Math.max(0, Math.ceil((xs[k] ?? 0) - 0.5));
      const to = Math.min(size - 1, Math.ceil((xs[k + 1] ?? 0) - 0.5) - 1);
      for (let col = from; col <= to; col++) out[row * size + col] = value;
    }
  }
}
