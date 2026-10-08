import { ExternalLink, X } from "lucide-react";

import { type BuildingRef } from "@/core/raster";
import { IconButton, Panel } from "@/ui/primitives";

export interface Picked {
  readonly lat: number;
  readonly lon: number;
  readonly tileId: string;
  readonly building: BuildingRef | null;
}

export function BuildingInspector({ picked, onClose }: { picked: Picked; onClose: () => void }): React.JSX.Element {
  const { building } = picked;
  const osmType = building?.osmType.startsWith("rel") ? "relation" : "way";
  return (
    <Panel className="w-64 p-3 text-sm">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-medium">{building ? `OSM ${osmType} ${building.osmId}` : "No building here"}</span>
        <IconButton icon={X} label="Close" onClick={onClose} />
      </div>
      <p className="text-xs text-muted">{`${picked.tileId} · ${picked.lat.toFixed(6)}, ${picked.lon.toFixed(6)}`}</p>
      <div className="mt-2 flex flex-col gap-1">
        {building && (
          <a
            className="flex items-center gap-1 text-accent hover:underline"
            href={`https://www.openstreetmap.org/${osmType}/${building.osmId}`}
            target="_blank"
            rel="noreferrer"
          >
            <ExternalLink size={13} />
            OpenStreetMap
          </a>
        )}
        <a
          className="flex items-center gap-1 text-accent hover:underline"
          href={`https://earth.google.com/web/@${picked.lat},${picked.lon},0a,150d,35y,0h,0t,0r`}
          target="_blank"
          rel="noreferrer"
        >
          <ExternalLink size={13} />
          Google Earth
        </a>
      </div>
    </Panel>
  );
}
