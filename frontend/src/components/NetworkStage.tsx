import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useMediaQuery } from "../hooks/useMediaQuery";
import type { Focus } from "../network/layout";
import { composeFocus, restingComposition } from "../network/layout";
import type { Drug, NetworkModel } from "../network/model";
import type { NetworkScene } from "../network/scene/NetworkScene";
import { storyPath } from "../paths";
import { useNetwork } from "../state/network";
import { pointAt, usePointed, useStage } from "../state/stage";
import {
  ExpandIcon,
  MinusIcon,
  PauseIcon,
  PlayIcon,
  PlusIcon,
  ResetIcon,
  ShrinkIcon,
} from "./icons";
import { StageLabels } from "./StageLabels";

const ZOOM_STEP = 0.72;

function describe(model: NetworkModel, focus: Focus): string {
  switch (focus.kind) {
    case "all":
      return `The whole network: ${model.drugs.length} drugs and ${model.interactionCount} recorded interactions.`;
    case "drug":
      return `${focus.drug.name} and the ${focus.drug.degree} drugs it is recorded as interacting with.`;
    case "pair":
      return `${focus.link.a.name} and ${focus.link.b.name}, with the partners each one has.`;
    case "regimen":
      return `${focus.drugs.length} drugs in a ring, joined where an interaction is recorded or flagged.`;
  }
}

function Legend({ focus }: { focus: Focus }) {
  if (focus.kind === "all") return null;
  return (
    <ul className="stage-legend">
      <li>
        <span className="stage-legend__key stage-legend__key--recorded" />
        Recorded in the data
      </li>
      {focus.kind !== "drug" && (
        <li>
          <span className="stage-legend__key stage-legend__key--flagged" />
          Flagged by the model
        </li>
      )}
      <li>
        <span className="stage-legend__key stage-legend__key--dust" />
        Other drugs
      </li>
    </ul>
  );
}

function LiveNetwork({ model, active }: { model: NetworkModel; active: boolean }) {
  const { focus, expanded, setExpanded } = useStage();
  const navigate = useNavigate();
  const reducedMotion = useMediaQuery("(prefers-reduced-motion: reduce)");
  const [playing, setPlaying] = useState(!reducedMotion);
  const [scene, setScene] = useState<NetworkScene | null>(null);
  const [failed, setFailed] = useState(false);
  const [hovered, setHovered] = useState<Drug | null>(null);
  const host = useRef<HTMLDivElement>(null);
  const onFrame = useRef(() => {});
  const onPick = useRef<(drug: Drug) => void>(() => {});

  const followFrames = useCallback((place: () => void) => {
    onFrame.current = place;
  }, []);

  const resting = useMemo(() => restingComposition(model), [model]);
  const composition = useMemo(() => composeFocus(model, focus, resting), [model, focus, resting]);

  useEffect(() => {
    onPick.current = (drug) => {
      setExpanded(false);
      navigate(storyPath(drug));
    };
  }, [navigate, setExpanded]);

  useEffect(() => {
    let created: NetworkScene | null = null;
    let cancelled = false;
    import("../network/scene/NetworkScene")
      .then(({ NetworkScene }) => {
        if (cancelled) return;
        created = new NetworkScene(
          host.current!,
          model,
          resting,
          {
            onHover: setHovered,
            onPick: (drug) => onPick.current(drug),
            onFrame: () => onFrame.current(),
          },
          { ambient: false, transitions: true },
        );
        setScene(created);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
      created?.dispose();
      setScene(null);
    };
  }, [model, resting]);

  useEffect(() => {
    scene?.setMovement({ ambient: playing, transitions: !reducedMotion });
  }, [scene, playing, reducedMotion]);

  useEffect(() => scene?.show(focus, composition), [scene, focus, composition]);

  useEffect(() => scene?.setActive(active), [scene, active]);

  // Something on the page points at a drug: lift it here too.
  const pointed = usePointed();
  useEffect(() => scene?.point(pointed), [scene, pointed]);
  // A new view starts with nothing pointed at.
  useEffect(() => pointAt(null), [focus]);

  if (failed) {
    return (
      <div className="stage__notice">
        <p>
          The 3D network needs WebGL, which this browser has turned off. Everything else on the page
          still works.
        </p>
      </div>
    );
  }

  return (
    <>
      <div className="stage__canvas" ref={host} />
      <p className="visually-hidden">{describe(model, focus)}</p>
      {scene && (
        <StageLabels
          scene={scene}
          model={model}
          focus={focus}
          composition={composition}
          hovered={hovered}
          followFrames={followFrames}
        />
      )}
      <Legend focus={focus} />
      <div className="stage-controls" role="group" aria-label="Network view">
        <button type="button" onClick={() => scene?.zoom(ZOOM_STEP)} aria-label="Zoom in" title="Zoom in">
          <PlusIcon />
        </button>
        <button type="button" onClick={() => scene?.zoom(1 / ZOOM_STEP)} aria-label="Zoom out" title="Zoom out">
          <MinusIcon />
        </button>
        <button type="button" onClick={() => scene?.resetView()} aria-label="Reset the view" title="Reset the view">
          <ResetIcon />
        </button>
        <button
          type="button"
          onClick={() => setPlaying((on) => !on)}
          aria-label={playing ? "Pause movement" : "Play movement"}
          title={playing ? "Pause movement" : "Play movement"}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
      </div>
      <button
        type="button"
        className="stage-expand"
        aria-expanded={expanded}
        onClick={() => setExpanded(!expanded)}
      >
        {expanded ? <ShrinkIcon /> : <ExpandIcon />}
        {expanded ? "Back to the page" : "Fill the screen"}
      </button>
    </>
  );
}

/** The network that stays beside every page and follows what the page is about. */
export function NetworkStage({ active }: { active: boolean }) {
  const network = useNetwork();
  return (
    <section className="stage" aria-label="Drug network">
      {network.status === "ready" ? (
        <LiveNetwork model={network.data} active={active} />
      ) : (
        <div className="stage__notice">
          <p>{network.status === "error" ? "The network could not be loaded." : "Loading the network"}</p>
        </div>
      )}
    </section>
  );
}
