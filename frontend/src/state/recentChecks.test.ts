import { beforeEach, describe, expect, it, vi } from "vitest";
import type { RecentCheck } from "./recentChecks";

const KEY = "nexusddi.recent-checks";
const stored = new Map<string, string>();

vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => stored.set(key, value),
});

/** The list is read once when the module loads, so every test loads it again. */
async function load() {
  vi.resetModules();
  return import("./recentChecks");
}

const saved = () => JSON.parse(stored.get(KEY) ?? "null");
const pair = (a: string, b: string, score = 0.8): RecentCheck => ({
  kind: "pair",
  drugIds: [a, b],
  score,
  flagged: score >= 0.5,
});
const regimen = (...drugIds: string[]): RecentCheck => ({
  kind: "regimen",
  drugIds,
  pairs: 3,
  flaggedPairs: 1,
});

describe("recent checks", () => {
  beforeEach(() => stored.clear());

  it("puts the latest check first and keeps six", async () => {
    const { rememberCheck } = await load();
    for (let i = 0; i < 8; i++) rememberCheck(pair("A", `B${i}`));
    expect(saved()).toHaveLength(6);
    expect(saved()[0].drugIds).toEqual(["A", "B7"]);
  });

  it("replaces an earlier check of the same pair, in either order", async () => {
    const { rememberCheck } = await load();
    rememberCheck(pair("A", "B", 0.3));
    rememberCheck(pair("B", "A", 0.9));
    expect(saved()).toEqual([pair("B", "A", 0.9)]);
  });

  it("keeps only the full regimen when drugs are added one by one", async () => {
    const { rememberCheck } = await load();
    rememberCheck(pair("A", "B"));
    rememberCheck(regimen("A", "B", "C"));
    rememberCheck(regimen("A", "B", "C", "D"));
    expect(saved()).toEqual([regimen("A", "B", "C", "D"), pair("A", "B")]);
  });

  it("starts empty when storage holds something unreadable", async () => {
    stored.set(KEY, "not json");
    const { rememberCheck } = await load();
    rememberCheck(pair("A", "B"));
    expect(saved()).toHaveLength(1);
  });

  it("drops stored checks that are missing their numbers", async () => {
    stored.set(KEY, JSON.stringify([{ kind: "pair", drugIds: ["A", "B"] }, pair("C", "D")]));
    const { rememberCheck } = await load();
    rememberCheck(pair("E", "F"));
    expect(saved()).toEqual([pair("E", "F"), pair("C", "D")]);
  });
});
