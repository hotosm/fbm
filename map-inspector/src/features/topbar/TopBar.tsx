import { Box, Database, FolderOpen, GitCompareArrows, MapPin, Telescope } from "lucide-react";
import { useMemo } from "react";

import { canPickFolder } from "@/sources/local/folder";
import { useDatasetSpecs } from "@/state/datasets";
import { useSession } from "@/state/session";
import { type View } from "@/state/session";
import { Dropdown } from "@/ui/Dropdown";
import { Segmented } from "@/ui/primitives";

export function TopBar({ onPickProject }: { onPickProject: (id: number) => void }): React.JSX.Element {
  const { view, datasetId, projects, projectId, starred, predictionList, modelId, folderName, error } = useSession();
  const { setView, selectDataset, selectModel, openFolder, toggleStar } = useSession.getState();
  const specs = useDatasetSpecs((s) => s.specs);
  const datasets = useMemo(() => specs.map((d) => ({ id: d.id, label: d.label })), [specs]);
  const projectOptions = useMemo(
    () =>
      projects.map((p) => ({
        id: String(p.id),
        label: p.name || `Project ${p.id}`,
        hint: `${p.country} · ${p.tiles} tiles · #${p.id}`,
        starred: starred.includes(p.id),
      })),
    [projects, starred],
  );
  const modelOptions = useMemo(
    () => predictionList.map((p) => ({ id: p.id, label: p.label, hint: p.channels.join(", ") })),
    [predictionList],
  );

  return (
    <header className="z-30 flex h-12 shrink-0 items-center gap-1 border-b border-line bg-surface-solid px-3">
      <span className="mr-3 text-sm font-semibold tracking-wide">HOT Map Inspector</span>
      <Segmented<View>
        label="View"
        value={view}
        onChange={setView}
        options={[
          { id: "explore", label: "Explore", icon: Telescope },
          { id: "compare", label: "Compare", icon: GitCompareArrows },
        ]}
      />
      <span className="mx-2 h-5 w-px bg-line" />
      <Dropdown
        icon={MapPin}
        title="Map"
        options={projectOptions}
        value={projectId === null ? null : String(projectId)}
        onChange={(id) => {
          onPickProject(Number(id));
        }}
        onToggleStar={(id) => {
          toggleStar(Number(id));
        }}
        disabled={projects.length === 0}
        noneLabel={projects.length === 0 ? "Loading…" : "Choose a map"}
        width="w-96"
      />
      {view !== "compare" && (
        <Dropdown
          icon={Database}
          title="Labels"
          noun={{ one: "labels", many: "labels" }}
          options={datasets}
          value={datasetId}
          onChange={(id) => void selectDataset(id)}
          width="w-64"
        />
      )}
      {view === "explore" && (
        <>
          <Dropdown
            icon={Box}
            title="Predictions"
            noun={{ one: "predictions", many: "predictions" }}
            options={modelOptions}
            value={modelId}
            onChange={selectModel}
            noneLabel="Open a folder to load predictions"
            disabled={modelOptions.length === 0}
            width="w-64"
          />
        </>
      )}
      <div className="ml-auto flex items-center gap-3 text-sm">
        {error && (
          <span className="max-w-sm truncate text-xs text-red-400" title={error}>
            {error}
          </span>
        )}
        <button
          type="button"
          onClick={() => void openFolder()}
          disabled={!canPickFolder()}
          title={
            canPickFolder() ? "Pick a folder of prediction parquet files" : "Folder access needs a Chromium browser"
          }
          className="flex h-9 items-center gap-2 rounded-lg px-2.5 hover:bg-white/10 disabled:opacity-40"
        >
          <FolderOpen size={15} className="text-muted" />
          {folderName ?? "Open local folder"}
        </button>
      </div>
    </header>
  );
}
