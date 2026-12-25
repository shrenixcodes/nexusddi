/** The bonds, ladders and rings each view draws between and around its drugs. */
import { Vector3 } from "three";
import type { Composition, Focus, PairLink, Vec3 } from "../layout";
import type { Drug, NetworkModel } from "../model";
import { isRecorded, partnersByGroup } from "../model";

type Color = readonly [number, number, number];

const RECORDED: Color = [0.02, 0.72, 0.66];
const FLAGGED: Color = [0.9, 0.38, 0.66];

/** Past this many flagged pairs, ladders would cover each other, so plain strands take over. */
const MAX_LADDERS = 6;

export interface Bond {
  from: Drug;
  to: Drug;
  /** The point the bond bends toward. */
  via: Vec3;
  thickness: number;
  color: Color;
}

export interface Links {
  rings: Drug[];
  bonds: Bond[];
  ladders: PairLink[];
  ladderThickness: number;
}

const placeOf = ({ positions }: Composition, drug: Drug) =>
  new Vector3().fromArray(positions, drug.index * 3);

/** Bonds to partners in the same group leave as one bundle and part near the group. */
function bundles(model: NetworkModel, drug: Drug, composition: Composition): Bond[] {
  const start = placeOf(composition, drug);
  return partnersByGroup(model, drug).flatMap(({ members }) => {
    const places = members.map((member) => placeOf(composition, member));
    const middle = new Vector3();
    for (const place of places) middle.addScaledVector(place, 1 / places.length);
    const spread = Math.max(...places.map((place) => place.distanceTo(middle)));
    const away = middle.distanceTo(start);
    const via = start.clone().lerp(middle, Math.max((away - spread * 0.8) / away, 0.45)).toArray();
    return members.map((to) => ({ from: drug, to, via, thickness: 0.17, color: RECORDED }));
  });
}

/** A single bond that bends away from the straight line between two drugs. */
function bow(
  composition: Composition,
  { a, b }: PairLink,
  { bend, toward, thickness, color }: { bend: number; toward: Vector3; thickness: number; color: Color },
): Bond {
  const from = placeOf(composition, a);
  const to = placeOf(composition, b);
  const across = new Vector3(from.y - to.y, to.x - from.x, 0).normalize();
  if (across.dot(toward) < 0) across.negate();
  const via = from.add(to).multiplyScalar(0.5).addScaledVector(across, bend).toArray();
  return { from: a, to: b, via, thickness, color };
}

function regimenLinks(
  model: NetworkModel,
  { drugs, links, highlight }: Extract<Focus, { kind: "regimen" }>,
  composition: Composition,
): Links {
  const flagged = links.filter((link) => link.flagged);
  const shown = highlight?.flagged ? [highlight] : [];
  const ladders = highlight || flagged.length > MAX_LADDERS ? shown : flagged;
  const quiet = highlight ? 0.45 : 1;
  const center = new Vector3(...composition.center);
  const outward = ({ a, b }: PairLink) =>
    placeOf(composition, a).add(placeOf(composition, b)).multiplyScalar(0.5).sub(center);

  return {
    rings: drugs,
    ladders,
    ladderThickness: 0.62,
    bonds: [
      ...flagged
        .filter((link) => !ladders.includes(link))
        .map((link) =>
          bow(composition, link, {
            bend: 0,
            toward: center,
            thickness: 0.42 * (link.score ?? 1) * quiet,
            color: FLAGGED,
          }),
        ),
      ...links
        .filter(({ a, b }) => isRecorded(model, a, b))
        .map((link) =>
          bow(composition, link, {
            bend: 5,
            toward: outward(link),
            thickness: link === highlight ? 0.4 : 0.2 * quiet,
            color: RECORDED,
          }),
        ),
    ],
  };
}

export function linksFor(model: NetworkModel, focus: Focus, composition: Composition): Links {
  switch (focus.kind) {
    case "all":
      return { rings: [], bonds: [], ladders: [], ladderThickness: 1 };
    case "drug":
      return {
        rings: [focus.drug],
        bonds: bundles(model, focus.drug, composition),
        ladders: [],
        ladderThickness: 1,
      };
    case "pair": {
      const { a, b } = focus.link;
      const bond = bow(composition, focus.link, {
        bend: 13,
        toward: new Vector3(0, -1, 0),
        thickness: 0.62,
        color: RECORDED,
      });
      return {
        rings: [a, b],
        bonds: isRecorded(model, a, b) ? [bond] : [],
        ladders: [focus.link],
        ladderThickness: 1,
      };
    }
    case "regimen":
      return regimenLinks(model, focus, composition);
  }
}

/** Bonds that leap over the resting cloud from one drug to each of its partners. */
export function arcsFrom(model: NetworkModel, drug: Drug, composition: Composition): Bond[] {
  const center = new Vector3(...composition.center);
  const start = placeOf(composition, drug);
  return model.partners[drug.index].map((to) => {
    const end = placeOf(composition, to);
    const half = start.clone().add(end).multiplyScalar(0.5);
    const outward = half.clone().sub(center).normalize();
    const height = 5 + start.distanceTo(end) * 0.75;
    const via = half.addScaledVector(outward, height).toArray();
    return { from: drug, to, via, thickness: 0.13, color: RECORDED };
  });
}
