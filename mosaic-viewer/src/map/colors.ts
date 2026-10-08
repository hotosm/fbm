// colours of buildings, from the OSM id so a building keeps its colour in every tile it spans
// golden-angle hues keep neighbouring OSM ids visually distinct without graph colouring
export function buildingRgb(osmId: number): [number, number, number] {
  const h = ((osmId * 137.508) % 360) / 60;
  const f = h - Math.floor(h);
  const [p, q, t] = [0.35, 1 - 0.65 * f, 0.35 + 0.65 * f];
  return (
    [
      [1, t, p],
      [q, 1, p],
      [p, 1, t],
      [p, q, 1],
      [t, p, 1],
      [1, p, q],
    ][Math.floor(h) % 6] as [number, number, number]
  ).map((v) => Math.round(v * 255)) as [number, number, number];
}
