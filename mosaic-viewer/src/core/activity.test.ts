import { beforeEach, describe, expect, it } from "vitest";

import { addBytes, reportError, startTask, useActivity, withTask } from "./activity";

beforeEach(() => {
  useActivity.setState({ tasks: [], bytes: 0, error: null });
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

  it("counts downloaded bytes only while something is running", () => {
    const a = startTask("a");
    const b = startTask("b");
    addBytes(100);
    a.end();
    expect(useActivity.getState().bytes).toBe(100);
    b.end();
    expect(useActivity.getState().bytes).toBe(0);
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
