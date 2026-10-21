export function LoadingState({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="status-state status-state--loading" role="status">
      <span className="spinner" aria-hidden="true" />
      {label}
    </div>
  );
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className="status-state status-state--error" role="alert">
      {message}
    </div>
  );
}

export function EmptyState({ message }: { message: string }) {
  return <div className="status-state status-state--empty">{message}</div>;
}
