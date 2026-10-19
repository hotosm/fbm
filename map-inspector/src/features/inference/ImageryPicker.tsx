import { ImageIcon, Search } from "lucide-react";
import { useState } from "react";

import { type CatalogImage, resolveImagery, searchImagery } from "@/sources/oamCatalog";

import { engine } from "./engine";
import { currentImagery, useInference } from "./store";

// which imagery the model runs on: the selected project's OAM image (the default), or any OAM image, found in the catalogue over the
// current view or pasted as an id, a GeoTIFF URL or a tile URL
export function ImageryPicker(): React.JSX.Element {
  const custom = useInference((s) => s.custom);
  const imagery = useInference(currentImagery);
  const setCustom = useInference((s) => s.setCustom);
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [found, setFound] = useState<CatalogImage[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (fn: () => Promise<void>): Promise<void> => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => {
          setOpen(!open);
        }}
        aria-expanded={open}
        title={imagery?.template ?? "no imagery"}
        className="flex h-8 max-w-64 items-center gap-1.5 rounded-md bg-white/5 px-2.5 text-xs hover:bg-white/10"
      >
        <ImageIcon size={14} className="shrink-0 text-muted" />
        <span className="truncate">{custom ? custom.label : `Project imagery${imagery ? "" : " (none)"}`}</span>
      </button>
      {open && (
        <div className="absolute left-0 top-10 z-40 w-[28rem] space-y-2 rounded-xl border border-line bg-surface-solid p-3 text-xs shadow-xl">
          <button
            type="button"
            aria-pressed={custom === null}
            onClick={() => {
              setCustom(null);
              setOpen(false);
            }}
            className="w-full rounded-md px-2 py-1.5 text-left hover:bg-white/10 aria-pressed:bg-white/15"
          >
            Project imagery (the selected map&apos;s OAM image)
          </button>
          <form
            className="flex gap-1.5"
            onSubmit={(e) => {
              e.preventDefault();
              void run(async () => {
                setCustom(await resolveImagery(text));
                setOpen(false);
              });
            }}
          >
            <input
              aria-label="OAM image id, GeoTIFF URL or tile URL"
              placeholder="OAM image id, GeoTIFF URL or …/{z}/{x}/{y} URL"
              value={text}
              onChange={(e) => {
                setText(e.target.value);
              }}
              className="h-8 min-w-0 flex-1 rounded-md bg-white/5 px-2 outline-none placeholder:text-muted"
            />
            <button type="submit" disabled={busy} className="h-8 rounded-md bg-white/10 px-2.5 hover:bg-white/15">
              Use
            </button>
          </form>
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              void run(async () => {
                const b = engine.bounds();
                if (!b) throw new Error("no map");
                setFound(await searchImagery([b.west, b.south, b.east, b.north]));
              });
            }}
            className="flex h-8 items-center gap-1.5 rounded-md bg-white/10 px-2.5 hover:bg-white/15"
          >
            <Search size={13} /> Find OAM images in view
          </button>
          {error && <div className="text-red-400">{error}</div>}
          {found && (
            <ul aria-label="OAM images in view" className="max-h-64 space-y-0.5 overflow-auto">
              {found.length === 0 && <li className="text-muted">No OAM images here</li>}
              {found.map((img) => (
                <li key={img.id}>
                  <button
                    type="button"
                    aria-pressed={custom?.id === img.id}
                    onClick={() => {
                      setCustom(img);
                      setOpen(false);
                    }}
                    className="w-full rounded-md px-2 py-1 text-left hover:bg-white/10 aria-pressed:bg-white/15"
                  >
                    <div className="truncate">{img.label}</div>
                    <div className="text-muted">
                      {[img.date, img.gsd ? `${(img.gsd * 100).toFixed(1)} cm` : "", img.platform]
                        .filter(Boolean)
                        .join(" · ")}
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
