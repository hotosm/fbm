import { TILE_PX } from "./tile";

type Point = readonly [number, number];

const EPS = 0.01; // px; polygons are clipped exactly to the tile border, give or take float noise

const onBorder = ([x, y]: Point, edge: "x0" | "x1" | "y0" | "y1"): boolean => {
  switch (edge) {
    case "x0":
      return x <= EPS;
    case "x1":
      return x >= TILE_PX - EPS;
    case "y0":
      return y <= EPS;
    case "y1":
      return y >= TILE_PX - EPS;
  }
};

// a segment lying along the tile's border is a cut made when the data was clipped to the tile, not a wall of the building
function isCut(a: Point, b: Point): boolean {
  return (["x0", "x1", "y0", "y1"] as const).some((edge) => onBorder(a, edge) && onBorder(b, edge));
}

// the outline of a closed ring as open polylines, with the tile-border cuts taken out. GeoJSON rings repeat their first point at the
// end to close; that repeat is not a corner of its own
export function realEdges(ring: readonly Point[]): Point[][] {
  const first = ring[0];
  const last = ring[ring.length - 1];
  const closed = first?.[0] === last?.[0] && first?.[1] === last?.[1] && ring.length > 1;
  const corners = closed ? ring.slice(0, -1) : ring;
  const lines: Point[][] = [];
  let line: Point[] = [];
  corners.forEach((a, i) => {
    const b = corners[(i + 1) % corners.length] ?? a;
    if (isCut(a, b)) {
      if (line.length > 1) lines.push(line);
      line = [];
    } else {
      if (line.length === 0) line.push(a);
      line.push(b);
    }
  });
  if (line.length > 1) lines.push(line);
  return lines;
}
