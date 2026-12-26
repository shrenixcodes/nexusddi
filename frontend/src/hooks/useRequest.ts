import { useEffect, useState } from "react";
import { ApiError } from "../services/api";

export type RequestState<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; message: string; retry: () => void }
  | { status: "ready"; data: T };

interface Outcome<T> {
  load: () => Promise<T>;
  attempt: number;
  result: { data: T } | { message: string };
}

/**
 * Runs a request whenever `load` changes, ignoring answers that arrive after it
 * has moved on. Memoize `load`; pass null when there is nothing to ask for.
 */
export function useRequest<T>(load: (() => Promise<T>) | null): RequestState<T> {
  const [attempt, setAttempt] = useState(0);
  const [outcome, setOutcome] = useState<Outcome<T> | null>(null);

  useEffect(() => {
    if (!load) return;
    let current = true;
    const settle = (result: Outcome<T>["result"]) => {
      if (current) setOutcome({ load, attempt, result });
    };
    load().then(
      (data) => settle({ data }),
      (error: unknown) =>
        settle({ message: error instanceof ApiError ? error.message : "Something went wrong." }),
    );
    return () => {
      current = false;
    };
  }, [load, attempt]);

  if (!load) return { status: "idle" };
  if (outcome?.load !== load || outcome.attempt !== attempt) return { status: "loading" };
  if ("data" in outcome.result) return { status: "ready", data: outcome.result.data };
  return {
    status: "error",
    message: outcome.result.message,
    retry: () => setAttempt((count) => count + 1),
  };
}
