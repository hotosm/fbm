import { type AsyncBuffer, cachedAsyncBuffer } from "hyparquet";

// where a file's bytes live: an http(s) URL that honours Range (HF, the dev data mount, any static host) or a File from a folder picker
export type ByteSource =
  { readonly kind: "url"; readonly url: string } | { readonly kind: "file"; readonly file: File };

export const sourceKey = (s: ByteSource): string =>
  s.kind === "url" ? s.url : `file:${s.file.name}:${s.file.size}:${s.file.lastModified}`;

async function urlBuffer(url: string): Promise<AsyncBuffer> {
  const head = await fetch(url, { method: "HEAD" });
  if (!head.ok) throw new Error(`${url}: HTTP ${head.status}`);
  const byteLength = Number(head.headers.get("content-length"));
  return {
    byteLength,
    async slice(start, end) {
      const res = await fetch(url, { headers: { Range: `bytes=${start}-${(end ?? byteLength) - 1}` } });
      if (res.status !== 206 && !(res.status === 200 && start === 0))
        throw new Error(`${url}: server ignored the Range request (HTTP ${res.status})`);
      return res.arrayBuffer();
    },
  };
}

export async function openBytes(source: ByteSource): Promise<AsyncBuffer> {
  if (source.kind === "file") {
    const { file } = source;
    return { byteLength: file.size, slice: (start, end) => file.slice(start, end).arrayBuffer() };
  }
  return cachedAsyncBuffer(await urlBuffer(source.url));
}
