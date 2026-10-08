import { type ByteSource } from "../bytes";

// a folder of data files the user controls: the dev server's /__data mount, or a directory picked in the browser
export interface DataFolder {
  readonly name: string;
  list(): Promise<readonly string[]>; // relative paths, '/'-separated
  source(path: string): Promise<ByteSource>;
}

export async function httpFolder(base = "/__data/"): Promise<DataFolder | null> {
  const res = await fetch(`${base}index.json`).catch(() => null);
  if (!res?.ok || !(res.headers.get("content-type") ?? "").includes("json")) return null;
  const { name, files } = (await res.json()) as { name: string; files: string[] };
  return {
    name,
    list: () => Promise.resolve(files),
    source: (path) =>
      Promise.resolve({ kind: "url", url: `${base}${path.split("/").map(encodeURIComponent).join("/")}` }),
  };
}

async function* walkHandle(
  dir: FileSystemDirectoryHandle,
  prefix = "",
  depth = 0,
): AsyncGenerator<[string, FileSystemFileHandle]> {
  for await (const [name, h] of dir.entries()) {
    if (name.startsWith(".")) continue;
    if (h.kind === "file") yield [prefix + name, h];
    else if (depth < 3) yield* walkHandle(h, `${prefix}${name}/`, depth + 1);
  }
}

// File System Access API: Chromium only, but it is the only way a static page can read a local folder without uploading it
export const canPickFolder = (): boolean => "showDirectoryPicker" in window;

export async function pickFolder(): Promise<DataFolder> {
  const dir = await (
    window as unknown as { showDirectoryPicker(o: { mode: "read" }): Promise<FileSystemDirectoryHandle> }
  ).showDirectoryPicker({ mode: "read" });
  const handles = new Map<string, FileSystemFileHandle>();
  for await (const [path, h] of walkHandle(dir)) handles.set(path, h);
  return {
    name: dir.name,
    list: () => Promise.resolve([...handles.keys()].sort()),
    source: async (path) => {
      const h = handles.get(path);
      if (!h) throw new Error(`${path} is not in ${dir.name}`);
      return { kind: "file", file: await h.getFile() };
    },
  };
}
