// the geometries of the dataset are stored as WKB, which is what the writer of the layout emits: little endian, 2D, polygons
// and multipolygons. A geometry collection is read too, because repairing a shape (shapely.make_valid) can leave a polygon with a
// stray line, and some prediction sets have them: its polygons are kept and its points and lines, which have no area, are left
// out. Anything else is an error rather than a guess.
export type Position = readonly [number, number];
export type Ring = readonly Position[];
export type PolygonRings = readonly Ring[]; // the outer ring first, then holes

const POINT = 1;
const LINESTRING = 2;
const POLYGON = 3;
const MULTIPOINT = 4;
const MULTILINESTRING = 5;
const MULTIPOLYGON = 6;
const COLLECTION = 7;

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

  const count = (): number => {
    const n = view.getUint32(at, true);
    at += 4;
    return n;
  };
  // a point or a line, which is read over and has no polygon
  const lineal = (type: number): PolygonRings[] => {
    if (type === POINT) at += 16;
    else if (type === LINESTRING) {
      const points = count(); // not `at += 16 * count()`: that adds to the value of `at` from before count() moved it
      at += 16 * points;
    } else for (let i = count(); i > 0; i--) lineal(header()); // multipoint, multilinestring
    return [];
  };
  // the polygons of the geometry at `at`; `inCollection` lets the points and lines of a collection through
  const geometry = (inCollection: boolean): PolygonRings[] => {
    const type = header();
    if (type === POLYGON) return [polygon()];
    if (type === MULTIPOLYGON) {
      return Array.from({ length: count() }, () => {
        const inner = header();
        if (inner !== POLYGON) throw new Error(`a multipolygon holds geometry type ${inner}, expected polygons`);
        return polygon();
      });
    }
    if (type === COLLECTION) return Array.from({ length: count() }, () => geometry(true)).flat();
    if (inCollection && [POINT, LINESTRING, MULTIPOINT, MULTILINESTRING].includes(type)) return lineal(type);
    throw new Error(`WKB geometry type ${type} is not a polygon or multipolygon`);
  };

  return geometry(false);
}
