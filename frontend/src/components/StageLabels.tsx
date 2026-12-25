import { useLayoutEffect, useMemo, useRef } from "react";
import type { Caption, Composition, Focus } from "../network/layout";
import type { Drug, NetworkModel } from "../network/model";
import type { NetworkScene } from "../network/scene/NetworkScene";

const HUB_LABELS = 16;
/** The ring around a picked drug, relative to the drug itself. */
const RING_SIZE = 1.36;
const GAP = 6;

type Label =
  | { key: string; kind: "pick" | "hub"; drug: Drug; text: string; detail?: string }
  | { key: string; kind: "caption"; at: Caption["at"]; text: string };

interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

function captionText({ about, count }: Caption): string {
  switch (about.kind) {
    case "shared":
      return `${count} with both`;
    case "only":
      return `${count} only with ${about.drug.name}`;
    case "group":
      return about.group ? `${count} around ${about.group.hub.name}` : `${count} in no group`;
  }
}

/** What to name in a view, most important first. */
function labelsFor(model: NetworkModel, focus: Focus, composition: Composition): Label[] {
  const pick = (drug: Drug): Label => ({ key: drug.id, kind: "pick", drug, text: drug.name });
  const captions = composition.captions.map<Label>((caption, i) => ({
    key: `caption-${i}`,
    kind: "caption",
    at: caption.at,
    text: captionText(caption),
  }));
  switch (focus.kind) {
    case "drug":
      return [pick(focus.drug), ...captions];
    case "pair":
      return [pick(focus.link.a), pick(focus.link.b), ...captions];
    case "regimen":
      return focus.drugs.map(pick);
    case "all": {
      const hubs = model.groups.map(({ hub }) => hub);
      const busiest = [...model.drugs].sort((a, b) => b.degree - a.degree);
      return [...new Set([...hubs, ...busiest])]
        .slice(0, HUB_LABELS)
        .map((drug) => ({ key: drug.id, kind: "hub", drug, text: drug.name }));
    }
  }
}

const overlaps = (a: Box, b: Box) =>
  a.left < b.right + GAP && a.right > b.left - GAP && a.top < b.bottom + GAP && a.bottom > b.top - GAP;

interface StageLabelsProps {
  scene: NetworkScene;
  model: NetworkModel;
  focus: Focus;
  composition: Composition;
  hovered: Drug | null;
  /** Hands over what to run after every frame the scene draws. */
  followFrames: (place: () => void) => void;
}

/** Names that float over the network and follow the drugs they belong to. */
export function StageLabels({
  scene,
  model,
  focus,
  composition,
  hovered,
  followFrames,
}: StageLabelsProps) {
  const layer = useRef<HTMLDivElement>(null);
  const tooltip = useRef<HTMLDivElement>(null);
  const labels = useMemo(() => labelsFor(model, focus, composition), [model, focus, composition]);

  useLayoutEffect(() => {
    const host = layer.current!;
    const elements = [...host.querySelectorAll<HTMLElement>("[data-label]")];
    const sizes = elements.map((element) => [element.offsetWidth, element.offsetHeight]);

    const place = () => {
      const taken: Box[] = [];
      labels.forEach((label, i) => {
        const element = elements[i];
        const [width, height] = sizes[i];
        const spot = label.kind === "caption" ? scene.project(label.at) : scene.locate(label.drug);
        const y = label.kind === "pick" ? spot.y + spot.radius * RING_SIZE : spot.y;
        const edge = host.clientWidth - width / 2 - GAP;
        const x = Math.min(Math.max(spot.x, width / 2 + GAP), Math.max(edge, width / 2 + GAP));
        const box = {
          left: x - width / 2,
          right: x + width / 2,
          top: y - height / 2,
          bottom: y + height / 2,
        };
        const shown =
          label.kind === "pick" || (spot.visible && !taken.some((other) => overlaps(box, other)));
        if (shown) taken.push(box);
        element.style.transform = `translate(${box.left}px, ${box.top}px)`;
        element.toggleAttribute("data-hidden", !shown);
      });
      if (hovered && tooltip.current) {
        const { x, y, radius } = scene.locate(hovered);
        const { offsetWidth: width, offsetHeight: height } = tooltip.current;
        const left = Math.min(Math.max(x - width / 2, GAP), host.clientWidth - width - GAP);
        const above = y - radius - height - 10;
        const top = above > GAP ? above : y + radius + 10;
        tooltip.current.style.transform = `translate(${left}px, ${top}px)`;
      }
    };
    followFrames(place);
    place();
    return () => followFrames(() => {});
  }, [scene, labels, hovered, followFrames]);

  return (
    <div className="stage-labels" ref={layer} aria-hidden="true">
      {labels.map((label) => (
        <span key={label.key} data-label className={`stage-label stage-label--${label.kind}`}>
          <span className="stage-label__text">{label.text}</span>
        </span>
      ))}
      {hovered && (
        <div className="stage-tooltip" ref={tooltip}>
          <strong>{hovered.name}</strong>
          <span>
            {hovered.degree === 0
              ? "No recorded interactions"
              : `${hovered.degree} recorded interaction${hovered.degree === 1 ? "" : "s"}`}
          </span>
        </div>
      )}
    </div>
  );
}
