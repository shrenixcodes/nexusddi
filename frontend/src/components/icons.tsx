import type { ReactNode } from "react";

function Icon({ children }: { children: ReactNode }) {
  return (
    <svg
      className="icon"
      viewBox="0 0 24 24"
      width="24"
      height="24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {children}
    </svg>
  );
}

export const HomeIcon = () => (
  <Icon>
    <path d="M4.5 11.2 12 4.8l7.5 6.4" />
    <path d="M6.5 9.7v8.3a1.5 1.5 0 0 0 1.5 1.5h8a1.5 1.5 0 0 0 1.5-1.5V9.7" />
  </Icon>
);

/** Two drugs with a ladder between them. */
export const PairIcon = () => (
  <Icon>
    <circle cx="4.8" cy="12" r="2.6" />
    <circle cx="19.2" cy="12" r="2.6" />
    <path d="M8.9 9.3h6.2M8.9 14.7h6.2M10.3 9.3v5.4M13.7 9.3v5.4" />
  </Icon>
);

/** Several drugs on one ring. */
export const RegimenIcon = () => (
  <Icon>
    <circle cx="12" cy="5" r="2.2" />
    <circle cx="18.7" cy="9.9" r="2.2" />
    <circle cx="16.1" cy="17.7" r="2.2" />
    <circle cx="7.9" cy="17.7" r="2.2" />
    <circle cx="5.3" cy="9.9" r="2.2" />
  </Icon>
);

/** Drugs packed into one body. */
export const NetworkIcon = () => (
  <Icon>
    <path d="M8.3 4.7a4.1 4.1 0 0 1 6.3 .9 3.7 3.7 0 0 1 4.7 4.5 3.9 3.9 0 0 1-1 7 4 4 0 0 1-6.5 1.9 4.2 4.2 0 0 1-6.7-2.6 4 4 0 0 1-.8-6.9 3.9 3.9 0 0 1 4-4.8Z" />
    <circle cx="9.6" cy="10.3" r="0.6" fill="currentColor" />
    <circle cx="14.7" cy="9.9" r="0.6" fill="currentColor" />
    <circle cx="12.3" cy="14.7" r="0.6" fill="currentColor" />
  </Icon>
);

export const ModelIcon = () => (
  <Icon>
    <path d="M4.3 17a8.2 8.2 0 1 1 15.4 0" />
    <path d="m12 14.3 3.9-4.5" />
    <circle cx="12" cy="14.3" r="1.3" />
  </Icon>
);

export const PlusIcon = () => (
  <Icon>
    <path d="M12 5.5v13M5.5 12h13" />
  </Icon>
);

export const MinusIcon = () => (
  <Icon>
    <path d="M5.5 12h13" />
  </Icon>
);

export const CloseIcon = () => (
  <Icon>
    <path d="m7 7 10 10M17 7 7 17" />
  </Icon>
);

export const PlayIcon = () => (
  <Icon>
    <path d="M8.5 6.3v11.4a.7 .7 0 0 0 1.1 .6l8.3-5.7a.7 .7 0 0 0 0-1.2L9.6 5.7a.7 .7 0 0 0-1.1 .6Z" />
  </Icon>
);

export const PauseIcon = () => (
  <Icon>
    <path d="M9 6.5v11M15 6.5v11" />
  </Icon>
);

export const ResetIcon = () => (
  <Icon>
    <path d="M5 9.5V6a1 1 0 0 1 1-1h3.5M14.5 5H18a1 1 0 0 1 1 1v3.5M19 14.5V18a1 1 0 0 1-1 1h-3.5M9.5 19H6a1 1 0 0 1-1-1v-3.5" />
    <circle cx="12" cy="12" r="1.6" />
  </Icon>
);

export const ExpandIcon = () => (
  <Icon>
    <path d="M13.8 5H19v5.2M19 5l-6 6M10.2 19H5v-5.2M5 19l6-6" />
  </Icon>
);

export const ShrinkIcon = () => (
  <Icon>
    <path d="M18.7 10.5h-5.2V5.3M13.5 10.5l6-6M5.3 13.5h5.2v5.2M10.5 13.5l-6 6" />
  </Icon>
);

/** The ring that marks picked drugs, used as the product mark. */
export const Mark = () => (
  <svg className="mark" viewBox="0 0 32 32" width="32" height="32" aria-hidden="true">
    <path
      d="M16 3.6 26.7 9.8v12.4L16 28.4 5.3 22.2V9.8Z"
      fill="none"
      stroke="#b9d62f"
      strokeWidth="3.8"
      strokeLinejoin="round"
    />
    <circle cx="16" cy="16" r="6" fill="#00a492" />
  </svg>
);
