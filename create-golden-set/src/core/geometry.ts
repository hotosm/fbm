// polygons in the pixel coordinates of the tile (x right, y down); a polygon is its rings, the outline first, then its holes,
// each without the closing point

export type Pt = readonly [number, number];
export type Ring = readonly Pt[];
export type Rings = readonly Ring[];

export interface Box {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export function bbox(rings: Rings): Box {
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity;
  for (const ring of rings)
    for (const [x, y] of ring) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
  return { x0, y0, x1, y1 };
}

export function boxCenter(b: Box): Pt {
  return [(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2];
}

export function mapPoints(rings: Rings, f: (p: Pt) => Pt): Rings {
  return rings.map((ring) => ring.map(f));
}

export function translate(rings: Rings, dx: number, dy: number): Rings {
  return mapPoints(rings, ([x, y]) => [x + dx, y + dy]);
}

export function rotate(rings: Rings, [cx, cy]: Pt, angle: number): Rings {
  const c = Math.cos(angle),
    s = Math.sin(angle);
  return mapPoints(rings, ([x, y]) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c]);
}

export function scale(rings: Rings, [ax, ay]: Pt, sx: number, sy: number): Rings {
  return mapPoints(rings, ([x, y]) => [ax + (x - ax) * sx, ay + (y - ay) * sy]);
}

// signed area by the shoelace formula; positive when clockwise on screen (y down)
export function ringArea(ring: Ring): number {
  let a = 0;
  for (let i = 0; i < ring.length; i++) {
    const [x0, y0] = ring[i] ?? [0, 0];
    const [x1, y1] = ring[(i + 1) % ring.length] ?? [0, 0];
    a += x0 * y1 - x1 * y0;
  }
  return a / 2;
}

export function area(rings: Rings): number {
  const [outer, ...holes] = rings;
  if (!outer) return 0;
  return Math.abs(ringArea(outer)) - holes.reduce((s, h) => s + Math.abs(ringArea(h)), 0);
}

// the centre of mass of the outline, or the mean of its points when it has no area
export function centroid(rings: Rings): Pt {
  const ring = rings[0] ?? [];
  const a = ringArea(ring);
  if (Math.abs(a) < 1e-9) {
    const n = Math.max(ring.length, 1);
    return [ring.reduce((s, p) => s + p[0], 0) / n, ring.reduce((s, p) => s + p[1], 0) / n];
  }
  let cx = 0,
    cy = 0;
  for (let i = 0; i < ring.length; i++) {
    const [x0, y0] = ring[i] ?? [0, 0];
    const [x1, y1] = ring[(i + 1) % ring.length] ?? [0, 0];
    const f = x0 * y1 - x1 * y0;
    cx += (x0 + x1) * f;
    cy += (y0 + y1) * f;
  }
  return [cx / (6 * a), cy / (6 * a)];
}

function inRing([x, y]: Pt, ring: Ring): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i] ?? [0, 0];
    const [xj, yj] = ring[j] ?? [0, 0];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function contains(rings: Rings, p: Pt): boolean {
  const [outer, ...holes] = rings;
  return !!outer && inRing(p, outer) && !holes.some((h) => inRing(p, h));
}

// whether two polygons share area, roughly: one has a point (a vertex or its centroid) inside the other
export function overlaps(a: Rings, b: Rings): boolean {
  const ba = bbox(a),
    bb = bbox(b);
  if (ba.x1 < bb.x0 || bb.x1 < ba.x0 || ba.y1 < bb.y0 || bb.y1 < ba.y0) return false;
  return (
    contains(b, centroid(a)) ||
    contains(a, centroid(b)) ||
    (a[0] ?? []).some((p) => contains(b, p)) ||
    (b[0] ?? []).some((p) => contains(a, p))
  );
}

// the share of polygon a's area that lies inside any of `others`, sampled on a grid of about `n` x `n` points over a
export function coveredBy(a: Rings, others: readonly Rings[], n = 24): number {
  const b = bbox(a);
  const near = others.filter((o) => {
    const ob = bbox(o);
    return !(ob.x1 < b.x0 || b.x1 < ob.x0 || ob.y1 < b.y0 || b.y1 < ob.y0);
  });
  if (!near.length) return 0;
  const step = Math.max(b.x1 - b.x0, b.y1 - b.y0) / n || 1;
  let inside = 0,
    covered = 0;
  for (let y = b.y0 + step / 2; y < b.y1; y += step) {
    for (let x = b.x0 + step / 2; x < b.x1; x += step) {
      if (!contains(a, [x, y])) continue;
      inside++;
      if (near.some((o) => contains(o, [x, y]))) covered++;
    }
  }
  return inside ? covered / inside : 0;
}

export function withPoint(rings: Rings, ring: number, index: number, p: Pt): Rings {
  return rings.map((r, i) => (i === ring ? r.map((q, j) => (j === index ? p : q)) : r));
}

export function insertPoint(rings: Rings, ring: number, index: number, p: Pt): Rings {
  return rings.map((r, i) => (i === ring ? [...r.slice(0, index), p, ...r.slice(index)] : r));
}

// a ring keeps at least three points
export function removePoint(rings: Rings, ring: number, index: number): Rings {
  const r = rings[ring];
  if (!r || r.length <= 3) return rings;
  return rings.map((q, i) => (i === ring ? q.filter((_, j) => j !== index) : q));
}

// a rectangle with the edge a-b, as wide as c is from the line through a and b, on c's side
export function rectFrom3(a: Pt, b: Pt, c: Pt): Ring {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  const len = Math.hypot(dx, dy) || 1;
  const [nx, ny] = [-dy / len, dx / len];
  const d = (c[0] - a[0]) * nx + (c[1] - a[1]) * ny;
  return [a, b, [b[0] + nx * d, b[1] + ny * d], [a[0] + nx * d, a[1] + ny * d]];
}

export function svgPath(rings: Rings): string {
  return rings
    .filter((r) => r.length > 0)
    .map((r) => "M" + r.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join("L") + "Z")
    .join("");
}
