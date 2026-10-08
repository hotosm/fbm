import { beforeEach, describe, expect, it, vi } from "vitest";

import { ACTION_WINDOW_MS, markAction, reportError, startTask, useActivity, withTask } from "./activity";

beforeEach(() => {
  vi.useRealTimers();
  useActivity.setState({ tasks: [], actionAt: null, error: null });
});

describe("activity", () => {
  it("tracks a task's progress and removes it when it ends", () => {
    const task = startTask("index", 4);
    task.tick();
    task.tick(2);
    expect(useActivity.getState().tasks[0]).toMatchObject({ label: "index", done: 3, total: 4 });
    task.end();
    expect(useActivity.getState().tasks).toEqual([]);
  });

  it("grows the total of work found out along the way, starting from nothing known", () => {
    const task = startTask("tiles");
    expect(useActivity.getState().tasks[0]?.total).toBeNull();
    task.grow(3);
    task.grow();
    expect(useActivity.getState().tasks[0]?.total).toBe(4);
  });

  it("ends a task that throws", async () => {
    await expect(
      withTask("fails", null, () => {
        throw new Error("nope");
      }),
    ).rejects.toThrow("nope");
    expect(useActivity.getState().tasks).toEqual([]);
  });

  it("keeps the latest error", () => {
    reportError("first");
    reportError("second");
    expect(useActivity.getState().error?.message).toBe("second");
  });
});

describe("driven tasks", () => {
  it("are those that start soon after a click, and not before any, or long after", () => {
    vi.useFakeTimers();
    expect(startTask("pan").tick).toBeDefined();
    expect(useActivity.getState().tasks[0]?.driven).toBe(false);

    markAction();
    startTask("click");
    expect(useActivity.getState().tasks[1]?.driven).toBe(true);

    vi.advanceTimersByTime(ACTION_WINDOW_MS + 1);
    startTask("pan later");
    expect(useActivity.getState().tasks[2]?.driven).toBe(false);
  });

  it("can be upgraded when a click lands while they run", () => {
    const quiet = startTask("pan");
    expect(useActivity.getState().tasks[0]?.driven).toBe(false);
    markAction();
    quiet.drive();
    expect(useActivity.getState().tasks[0]?.driven).toBe(true);
  });
});
