// the geometries of the dataset are stored as WKB, which is what the writer of the layout emits: little endian, 2D, polygons
// and multipolygons. Anything else is an error rather than a guess.
export type Position = readonly [number, number];
export type Ring = readonly Position[];
export type PolygonRings = readonly Ring[]; // the outer ring first, then holes

const POLYGON = 3;
const MULTIPOLYGON = 6;

export function parseWkb(wkb: Uint8Array): PolygonRings[] {
  const view = new DataView(wkb.buffer, wkb.byteOffset, wkb.byteLength);
  let at = 0;

  const header = (): number => {
    const little = view.getUint8(at) === 1;
    if (!little) throw new Error("big-endian WKB is not supported");
    const type = view.getUint32(at + 1, true);
    at += 5;
    return type;
  };
  const polygon = (): PolygonRings => {
    const rings: Ring[] = [];
    const n = view.getUint32(at, true);
    at += 4;
    for (let r = 0; r < n; r++) {
      const points = view.getUint32(at, true);
      at += 4;
      const ring: Position[] = [];
      for (let p = 0; p < points; p++) {
        ring.push([view.getFloat64(at, true), view.getFloat64(at + 8, true)]);
        at += 16;
      }
      rings.push(ring);
    }
    return rings;
  };

  const type = header();
  if (type === POLYGON) return [polygon()];
  if (type === MULTIPOLYGON) {
    const n = view.getUint32(at, true);
    at += 4;
    return Array.from({ length: n }, () => {
      const inner = header();
      if (inner !== POLYGON) throw new Error(`a multipolygon holds geometry type ${inner}, expected polygons`);
      return polygon();
    });
  }
  throw new Error(`WKB geometry type ${type} is not a polygon or multipolygon`);
}
