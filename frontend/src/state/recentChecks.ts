import { useSyncExternalStore } from "react";

export type RecentCheck =
  | { kind: "pair"; drugIds: string[]; score: number; flagged: boolean }
  | { kind: "regimen"; drugIds: string[]; pairs: number; flaggedPairs: number };

const STORAGE_KEY = "nexusddi.recent-checks";
const MAX_CHECKS = 6;

function isCheck(value: unknown): value is RecentCheck {
  if (typeof value !== "object" || value === null) return false;
  const check = value as Record<string, unknown>;
  const ids = Array.isArray(check.drugIds) && check.drugIds.every((id) => typeof id === "string");
  if (check.kind === "pair") {
    return ids && typeof check.score === "number" && typeof check.flagged === "boolean";
  }
  if (check.kind === "regimen") {
    return ids && typeof check.pairs === "number" && typeof check.flaggedPairs === "number";
  }
  return false;
}

function read(): RecentCheck[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(stored) ? stored.filter(isCheck) : [];
  } catch {
    // Storage can be blocked or hold something unreadable. Start with a clean list.
    return [];
  }
}

let checks = read();
const listeners = new Set<() => void>();

function write(next: RecentCheck[]) {
  checks = next;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Without storage the list still works until the tab closes.
  }
  for (const listener of listeners) listener();
}

/** Also true for the shorter regimens someone went through while adding drugs. */
const isPartOf = (check: RecentCheck, latest: RecentCheck) =>
  check.kind === latest.kind && check.drugIds.every((id) => latest.drugIds.includes(id));

export function rememberCheck(check: RecentCheck) {
  write([check, ...checks.filter((other) => !isPartOf(other, check))].slice(0, MAX_CHECKS));
}

export function clearRecentChecks() {
  write([]);
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export const useRecentChecks = () => useSyncExternalStore(subscribe, () => checks);
