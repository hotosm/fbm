import { create } from "zustand";

// what the viewer is busy with, so the interface can say so when something takes a while. Anything slow reports here through
// startTask; nothing in here knows how the interface shows it
export interface Task {
  readonly id: number;
  readonly label: string;
  readonly startedAt: number;
  // started by something the user just did (a click), as opposed to the map loading tiles for a pan or zoom
  readonly driven: boolean;
  readonly done: number;
  // null while there is no way to tell how much is left
  readonly total: number | null;
}

interface ActivityStore {
  readonly tasks: readonly Task[];
  // when the user last did something that can make the viewer load data
  readonly actionAt: number | null;
  readonly error: { readonly message: string; readonly at: number } | null;
}

export const useActivity = create<ActivityStore>(() => ({ tasks: [], actionAt: null, error: null }));

export interface Tracker {
  // work that started quietly turns out to be wanted by the user after all (their click landed while it was running)
  readonly drive: () => void;
  // more (or fewer) steps than first thought, for work whose size is found out along the way
  readonly grow: (n?: number) => void;
  readonly tick: (n?: number) => void;
  readonly end: () => void;
}

// work that starts this soon after a click is the click's doing; the loading it causes is worth announcing
export const ACTION_WINDOW_MS = 3000;

let nextId = 1;

export const actionIsRecent = (): boolean => {
  const at = useActivity.getState().actionAt;
  return at !== null && Date.now() - at < ACTION_WINDOW_MS;
};

// called where the user changes what is shown: picking a map, labels or predictions, toggling a layer. Not for moving the map
export function markAction(): void {
  useActivity.setState({ actionAt: Date.now() });
}

function patch(id: number, f: (t: Task) => Task): void {
  useActivity.setState((s) => ({ tasks: s.tasks.map((t) => (t.id === id ? f(t) : t)) }));
}

export function startTask(label: string, total: number | null = null): Tracker {
  const id = nextId++;
  const now = Date.now();
  useActivity.setState((s) => ({
    tasks: [
      ...s.tasks,
      { id, label, startedAt: now, driven: s.actionAt !== null && now - s.actionAt < ACTION_WINDOW_MS, done: 0, total },
    ],
  }));
  return {
    drive: () => {
      patch(id, (t) => ({ ...t, driven: true }));
    },
    grow: (n = 1) => {
      patch(id, (t) => ({ ...t, total: (t.total ?? 0) + n }));
    },
    tick: (n = 1) => {
      patch(id, (t) => ({ ...t, done: t.done + n }));
    },
    end: () => {
      useActivity.setState((s) => ({ tasks: s.tasks.filter((t) => t.id !== id) }));
    },
  };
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
