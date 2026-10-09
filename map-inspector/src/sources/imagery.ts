import { type RgbaTile } from "@/core/raster";

// dataset imagery is JPEG or PNG, which the browser decodes. All-zero pixels are the source's nodata, so they stay transparent and the
// basemap shows through
export async function decodeImagery(bytes: Uint8Array): Promise<RgbaTile> {
  const bitmap = await createImageBitmap(new Blob([bytes.slice()]));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2d canvas unavailable");
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = rgba.data;
  for (let i = 0; i < d.length; i += 4) if (d[i] === 0 && d[i + 1] === 0 && d[i + 2] === 0) d[i + 3] = 0;
  return { kind: "rgba", size: rgba.width, data: d };
}
