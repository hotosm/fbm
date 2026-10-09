import { createReadStream } from "node:fs";
import { readdir, stat } from "node:fs/promises";
import { type IncomingMessage, type ServerResponse } from "node:http";
import { join, relative, resolve, sep } from "node:path";

import { type Plugin } from "vite";

const MOUNT = "/__data/";
const MAX_DEPTH = 3;

async function walk(root: string, dir = root, depth = 0): Promise<string[]> {
  const out: string[] = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    if (e.name.startsWith(".")) continue;
    const full = join(dir, e.name);
    // a link to a folder or file counts as what it points at, so a data folder can gather things that live elsewhere
    const isDir = e.isSymbolicLink() ? (await stat(full)).isDirectory() : e.isDirectory();
    if (isDir) {
      if (depth < MAX_DEPTH) out.push(...(await walk(root, full, depth + 1)));
    } else out.push(relative(root, full).split(sep).join("/"));
  }
  return out.sort();
}

// serves a local folder at /__data/ with Range support, so parquet files in it are read exactly like the ones on HF. For `vite dev` and
// `vite preview`: both bind to localhost unless started with --host, and nothing outside `dir` is reachable
export function dataMount(dir: string | undefined): Plugin {
  // the same mount for `vite dev` and for `vite preview`, which serves a build, so a deployed copy can serve its models too
  const mount = (server: {
    middlewares: { use: (fn: (req: IncomingMessage, res: ServerResponse, next: () => void) => void) => unknown };
  }): void => {
    if (!dir) return;
    const root = resolve(dir);
    server.middlewares.use((req, res, next) => {
      void handle(req, res, next);
    });
    const handle = async (req: IncomingMessage, res: ServerResponse, next: () => void): Promise<void> => {
      if (!req.url?.startsWith(MOUNT)) {
        next();
        return;
      }
      try {
        const path = decodeURIComponent(new URL(req.url, "http://x").pathname.slice(MOUNT.length));
        if (path === "index.json") {
          res.setHeader("content-type", "application/json");
          return void res.end(JSON.stringify({ name: root.split(sep).pop(), files: await walk(root) }));
        }
        const file = resolve(root, path);
        if (!file.startsWith(root + sep)) return void ((res.statusCode = 403), res.end());
        const { size } = await stat(file);
        res.setHeader("accept-ranges", "bytes");
        const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
        const start = m?.[1] ? Number(m[1]) : 0;
        const end = m?.[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
        if (m) {
          res.statusCode = 206;
          res.setHeader("content-range", `bytes ${start}-${end}/${size}`);
        }
        res.setHeader("content-length", end - start + 1);
        if (req.method === "HEAD") return void res.end();
        createReadStream(file, { start, end }).pipe(res);
      } catch {
        res.statusCode = 404;
        res.end();
      }
    };
  };
  return { name: "viewer-data-mount", configureServer: mount, configurePreviewServer: mount };
}
