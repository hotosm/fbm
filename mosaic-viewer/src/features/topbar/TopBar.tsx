import { Box, Database, FolderOpen, MapPin } from "lucide-react";
import { useMemo } from "react";

import { canPickFolder } from "@/sources/local/folder";
import { DATASETS } from "@/state/datasets";
import { useSession } from "@/state/session";
import { Dropdown } from "@/ui/Dropdown";

export function TopBar({ onPickProject }: { onPickProject: (id: number) => void }): React.JSX.Element {
  const { datasetId, projects, projectId, predictionList, modelId, folderName, error } = useSession();
  const { selectDataset, selectModel, openFolder } = useSession.getState();
  const datasets = useMemo(() => DATASETS.map((d) => ({ id: d.id, label: d.label })), []);
  const projectOptions = useMemo(
    () =>
      projects.map((p) => ({
        id: String(p.id),
        label: p.name || `Project ${p.id}`,
        hint: `${p.country} · ${p.tiles} tiles · #${p.id}`,
      })),
    [projects],
  );
  const modelOptions = useMemo(
    () => predictionList.map((p) => ({ id: p.id, label: p.label, hint: p.channels.join(", ") })),
    [predictionList],
  );

  return (
    <header className="z-30 flex h-12 shrink-0 items-center gap-1 border-b border-line bg-surface-solid px-3">
      <span className="mr-3 text-sm font-semibold tracking-wide">HOT mosaic</span>
      <Dropdown
        icon={MapPin}
        title="Project"
        options={projectOptions}
        value={projectId === null ? null : String(projectId)}
        onChange={(id) => {
          onPickProject(Number(id));
        }}
        disabled={projects.length === 0}
        noneLabel={projects.length === 0 ? "Loading…" : "Choose a project"}
        width="w-96"
      />
      <Dropdown
        icon={Database}
        title="Dataset"
        options={datasets}
        value={datasetId}
        onChange={(id) => void selectDataset(id)}
        width="w-64"
      />
      <Dropdown
        icon={Box}
        title="Model"
        options={modelOptions}
        value={modelId}
        onChange={selectModel}
        onClear={() => {
          selectModel(null);
        }}
        noneLabel={modelOptions.length === 0 ? "Open a folder to load models" : "None"}
        disabled={modelOptions.length === 0}
        width="w-64"
      />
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
