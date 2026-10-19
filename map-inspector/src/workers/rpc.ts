import type { Reply } from "./protocol";

// a worker as an async function: each call posts a request with a fresh id and resolves with the reply that carries it. When the worker
// dies or is terminated, every open call is rejected
export class Rpc {
  private next = 1;
  private readonly open = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

  constructor(private readonly worker: Worker) {
    worker.onmessage = (e: MessageEvent<Reply<unknown>>) => {
      const r = e.data;
      const call = this.open.get(r.id);
      if (!call) return;
      this.open.delete(r.id);
      if (r.ok) call.resolve(r.value);
      else call.reject(new Error(r.error));
    };
    worker.onerror = (e) => {
      e.preventDefault();
      this.fail(new Error(e.message || "worker failed"));
    };
  }

  call<T>(msg: object, transfer: Transferable[] = []): Promise<T> {
    const id = this.next++;
    return new Promise<T>((resolve, reject) => {
      this.open.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ ...msg, id }, transfer);
    });
  }

  terminate(): void {
    this.worker.terminate();
    this.fail(new Error("cancelled"));
  }

  private fail(e: Error): void {
    for (const c of this.open.values()) c.reject(e);
    this.open.clear();
  }
}

// the worker side: answer each request with what `handle` returns (and the buffers it names for transfer)
// eslint-disable-next-line @typescript-eslint/no-unnecessary-type-parameters -- M types the worker's handler, which is the point
export function serve<M extends { type: string }>(
  handle: (msg: M) => Promise<{ value: unknown; transfer?: Transferable[] }>,
): void {
  self.onmessage = (e: MessageEvent<M & { id: number }>) => {
    const { id } = e.data;
    const reply: Promise<{ value: unknown; transfer?: Transferable[] }> = handle(e.data);
    reply.then(
      ({ value, transfer = [] }) => {
        self.postMessage({ id, ok: true, value } satisfies Reply<unknown>, { transfer });
      },
      (err: unknown) => {
        self.postMessage({
          id,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        } satisfies Reply<unknown>);
      },
    );
  };
}
