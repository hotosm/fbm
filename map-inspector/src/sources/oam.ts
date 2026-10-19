// tiles.openaerialmap.org answers every tile with a 302 to HOT's titiler, and that redirect carries no CORS headers, so a browser fetch
// (MapLibre's, unlike an <img>) is blocked. titiler itself allows any origin, so the same tile is requested there directly. The target is
// the redirect OAM itself issues: titiler cog tiles of <imagery id>.tif in the oin-hotosm-temp bucket
const OAM = /^https:\/\/tiles\.openaerialmap\.org\/(.+)\/\{z\}\/\{x\}\/\{y\}$/;
const BUCKET = "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com";
const TITILER = "https://titiler.hotosm.org/cog/tiles/WebMercatorQuad";

export function oamTileUrl(imageryUrl: string): string {
  const id = OAM.exec(imageryUrl)?.[1];
  return id ? cogTileUrl(`${BUCKET}/${id}.tif`) : imageryUrl;
}

// slippy-map template (256 px tiles) of any cloud-optimised GeoTIFF, rendered by HOT's titiler
export const cogTileUrl = (tif: string): string => `${TITILER}/{z}/{x}/{y}@1x?url=${tif}`;
