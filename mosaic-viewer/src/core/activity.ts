import { create } from "zustand";

// what the viewer is busy with, so the interface can say so when something takes a while. Anything slow reports here through
// startTask; nothing in here knows how the interface shows it
export interface Task {
  readonly id: number;
  readonly label: string;
  readonly startedAt: number;
  readonly done: number;
  // null while there is no way to tell how much is left
  readonly total: number | null;
}

interface ActivityStore {
  readonly tasks: readonly Task[];
  // bytes fetched since the last time nothing was running
  readonly bytes: number;
  readonly error: { readonly message: string; readonly at: number } | null;
}

export const useActivity = create<ActivityStore>(() => ({ tasks: [], bytes: 0, error: null }));

export interface Tracker {
  // more (or fewer) steps than first thought, for work whose size is found out along the way
  readonly grow: (n?: number) => void;
  readonly tick: (n?: number) => void;
  readonly end: () => void;
}

let nextId = 1;

function patch(id: number, f: (t: Task) => Task): void {
  useActivity.setState((s) => ({ tasks: s.tasks.map((t) => (t.id === id ? f(t) : t)) }));
}

export function startTask(label: string, total: number | null = null): Tracker {
  const id = nextId++;
  useActivity.setState((s) => ({ tasks: [...s.tasks, { id, label, startedAt: Date.now(), done: 0, total }] }));
  return {
    grow: (n = 1) => {
      patch(id, (t) => ({ ...t, total: (t.total ?? 0) + n }));
    },
    tick: (n = 1) => {
      patch(id, (t) => ({ ...t, done: t.done + n }));
    },
    end: () => {
      useActivity.setState((s) => {
        const tasks = s.tasks.filter((t) => t.id !== id);
        return tasks.length === 0 ? { tasks, bytes: 0 } : { tasks };
      });
    },
  };
}

export function addBytes(n: number): void {
  useActivity.setState((s) => ({ bytes: s.bytes + n }));
}

export function reportError(message: string): void {
  useActivity.setState({ error: { message, at: Date.now() } });
}

// runs `work` as a task, which ends whether it succeeds or throws
export async function withTask<T>(
  label: string,
  total: number | null,
  work: (task: Tracker) => Promise<T>,
): Promise<T> {
  const task = startTask(label, total);
  try {
    return await work(task);
  } finally {
    task.end();
  }
}
