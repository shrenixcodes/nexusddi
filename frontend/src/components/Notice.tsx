import type { ReactNode } from "react";
import type { RequestState } from "../hooks/useRequest";
import type { WarningItem } from "../types/api";

export function ErrorNotice({ title, children, retry }: { title: string; children: ReactNode; retry?: () => void }) {
  return (
    <div className="notice" role="alert">
      <h2 className="notice__title">{title}</h2>
      <div className="notice__text">{children}</div>
      {retry && (
        <button type="button" className="button button--quiet" onClick={retry}>
          Try again
        </button>
      )}
    </div>
  );
}

/** Stands in for a page while its data loads, or explains why it could not. */
export function Pending({ request, what }: { request: RequestState<unknown>; what: string }) {
  if (request.status === "error") {
    return (
      <ErrorNotice title={`Could not load ${what}`} retry={request.retry}>
        <p>{request.message}</p>
      </ErrorNotice>
    );
  }
  return (
    <p className="pending" role="status">
      Loading {what}
    </p>
  );
}

export function NoModelNotice() {
  return (
    <div className="notice">
      <h2 className="notice__title">No scores for now</h2>
      <p className="notice__text">
        The server has no trained model. Recorded interactions still work. Run{" "}
        <code>python train.py</code> to get scores.
      </p>
    </div>
  );
}

export function WarningsBanner({
  warnings,
  fallbackReason,
}: {
  warnings?: WarningItem[];
  fallbackReason?: string | null;
}) {
  const list = warnings ?? [];
  if (!fallbackReason && list.length === 0) return null;
  return (
    <div className="notice notice--compact">
      {fallbackReason && <p className="notice__text">{fallbackReason}</p>}
      {list.map((w) => (
        <p key={w.code + w.message} className="notice__text">
          {w.message}
        </p>
      ))}
    </div>
  );
}
