import { type RgbaTile } from "@/core/raster";

const isTiff = (b: Uint8Array): boolean => (b[0] === 0x49 && b[1] === 0x49) || (b[0] === 0x4d && b[1] === 0x4d);

// dataset imagery is stored as JPEG (or PNG/TIFF in some versions); all-zero pixels are the source's nodata, so they stay transparent and
// the basemap shows through
export async function decodeImagery(bytes: Uint8Array): Promise<RgbaTile> {
  let rgba: ImageData;
  if (isTiff(bytes)) {
    const { fromArrayBuffer } = await import("geotiff");
    const image = await (await fromArrayBuffer(bytes.slice().buffer)).getImage();
    const w = image.getWidth();
    const bands = image.getSamplesPerPixel();
    const px = (await image.readRasters({ interleave: true })) as ArrayLike<number>;
    rgba = new ImageData(w, image.getHeight());
    for (let i = 0; i < w * image.getHeight(); i++) {
      for (let c = 0; c < 3; c++) rgba.data[i * 4 + c] = px[i * bands + c] ?? 0;
      rgba.data[i * 4 + 3] = bands > 3 ? (px[i * bands + 3] ?? 255) : 255;
    }
  } else {
    const bitmap = await createImageBitmap(new Blob([bytes.slice()]));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("2d canvas unavailable");
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    rgba = ctx.getImageData(0, 0, canvas.width, canvas.height);
  }
  const d = rgba.data;
  for (let i = 0; i < d.length; i += 4) if (d[i] === 0 && d[i + 1] === 0 && d[i + 2] === 0) d[i + 3] = 0;
  return { kind: "rgba", size: rgba.width, data: d };
}
