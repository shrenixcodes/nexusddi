import { DataTexture, FloatType, NearestFilter, RGBAFormat, type Vector3 } from "three";
import type { Composition } from "../layout";

/** x, y, z, radius, r, g, b, recede. */
const FIELDS = 8;
const NEIGHBOURS = 8;
/** How far a drug looks to tell which way is out of its lobe. */
const LOBE_REACH = 16;
const LIFT_MS = 160;
const LIFT_SIZE = 0.16;
/** The furthest drugs set off this far into a move. */
const LATEST_START = 0.24;

export const MOVE_MS = 1250;

export const easeInOut = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);
export const clamp01 = (t: number) => Math.min(Math.max(t, 0), 1);

function dataTexture(width: number, height: number) {
  const data = new Float32Array(width * height * 4);
  const texture = new DataTexture(data, width, height, RGBAFormat, FloatType);
  texture.minFilter = NearestFilter;
  texture.magFilter = NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

const dataOf = (texture: DataTexture) => texture.image.data as Float32Array;

function stateOf(composition: Composition, tints: Float32Array): Float32Array {
  const count = composition.radii.length;
  const state = new Float32Array(count * FIELDS);
  for (let i = 0; i < count; i++) {
    state.set(composition.positions.subarray(i * 3, i * 3 + 3), i * FIELDS);
    state[i * FIELDS + 3] = composition.radii[i];
    state.set(tints.subarray(i * 3, i * 3 + 3), i * FIELDS + 4);
    state[i * FIELDS + 7] = composition.recede[i];
  }
  return state;
}

/** Where every drug is right now, held in textures that all the shaders read. */
export class Bodies {
  readonly count: number;
  /** x, y, z, radius per drug. */
  readonly places: DataTexture;
  /** r, g, b, recede per drug. */
  readonly tints: DataTexture;
  /** Two rows of nearest neighbours, then a row pointing out of the lobe. */
  readonly near: DataTexture;

  private from: Float32Array;
  private to: Float32Array;
  private delays: Float32Array;
  private start: number;
  private settled = false;
  private readonly lifts: Float32Array;
  private lifted = -1;

  /** Begins folded into the middle and unfolds into the first composition. */
  constructor(composition: Composition, tints: Float32Array, start: number) {
    this.count = composition.radii.length;
    this.places = dataTexture(this.count, 1);
    this.tints = dataTexture(this.count, 1);
    this.near = dataTexture(this.count, NEIGHBOURS / 4 + 1);
    this.lifts = new Float32Array(this.count);
    this.to = stateOf(composition, tints);
    this.from = this.to.slice();
    for (let i = 0; i < this.from.length; i += FIELDS) {
      for (let axis = 0; axis < 3; axis++) this.from[i + axis] *= 0.12;
      this.from[i + 3] *= 0.2;
    }
    this.delays = this.delaysFrom(composition.center);
    this.start = start;
  }

  /** Sets off for a new composition. A start in the past arrives right away. */
  moveTo(composition: Composition, tints: Float32Array, now: number, start = now) {
    this.from = this.stateAt(now);
    this.to = stateOf(composition, tints);
    this.delays = this.delaysFrom(composition.center);
    this.start = start;
    this.settled = false;
  }

  /** Raises one drug toward the viewer, or none when index is -1. */
  lift(index: number) {
    this.lifted = index;
  }

  /** Updates the textures. Returns whether anything moved. */
  step(now: number, elapsed: number): boolean {
    const lifting = this.stepLifts(elapsed);
    if (this.settled && !lifting) return false;
    this.write(this.stateAt(now));
    this.findNeighbours();
    this.settled = now - this.start >= MOVE_MS;
    return true;
  }

  place(index: number): [x: number, y: number, z: number, radius: number] {
    const data = dataOf(this.places);
    return [data[index * 4], data[index * 4 + 1], data[index * 4 + 2], data[index * 4 + 3]];
  }

  /**
   * The drug a ray hits first, or -1. Solid drugs win over dust. The slack widens
   * every drug by a share of its distance, for fingers rather than pointers.
   */
  hit(origin: Vector3, ray: Vector3, slack: number): number {
    const places = dataOf(this.places);
    const tints = dataOf(this.tints);
    let hit = -1;
    let nearest = Infinity;
    for (let i = 0; i < this.count; i++) {
      const x = places[i * 4] - origin.x;
      const y = places[i * 4 + 1] - origin.y;
      const z = places[i * 4 + 2] - origin.z;
      const along = x * ray.x + y * ray.y + z * ray.z;
      if (along < 0) continue;
      const r = places[i * 4 + 3] + along * slack;
      const beside = x * x + y * y + z * z - along * along;
      if (beside > r * r) continue;
      const depth = along - Math.sqrt(r * r - beside) + (tints[i * 4 + 3] > 0.5 ? 1e6 : 0);
      if (depth < nearest) {
        nearest = depth;
        hit = i;
      }
    }
    return hit;
  }

  /** Lists drugs nearest first, so the ones they hide are skipped by the depth test. */
  sortByDistance(eye: Vector3, order: Float32Array) {
    const places = dataOf(this.places);
    const distances = new Float32Array(this.count);
    for (let i = 0; i < this.count; i++) {
      distances[i] =
        (places[i * 4] - eye.x) ** 2 +
        (places[i * 4 + 1] - eye.y) ** 2 +
        (places[i * 4 + 2] - eye.z) ** 2;
    }
    order.set(Array.from(distances, (_, i) => i).sort((a, b) => distances[a] - distances[b]));
  }

  dispose() {
    for (const texture of [this.places, this.tints, this.near]) texture.dispose();
  }

  /** Drugs near the middle of the new view set off first. */
  private delaysFrom(center: readonly number[]): Float32Array {
    const distances = new Float32Array(this.count);
    for (let i = 0; i < this.count; i++) {
      distances[i] = Math.hypot(
        this.to[i * FIELDS] - center[0],
        this.to[i * FIELDS + 1] - center[1],
        this.to[i * FIELDS + 2] - center[2],
      );
    }
    const furthest = distances.reduce((most, distance) => Math.max(most, distance), 1);
    return distances.map((distance) => (distance / furthest) * LATEST_START);
  }

  private stateAt(now: number): Float32Array {
    const progress = clamp01((now - this.start) / MOVE_MS);
    if (progress >= 1) return this.to.slice();
    const state = new Float32Array(this.to.length);
    for (let i = 0; i < this.count; i++) {
      const t = easeInOut(clamp01((progress - this.delays[i]) / (1 - LATEST_START)));
      for (let k = i * FIELDS; k < (i + 1) * FIELDS; k++) {
        state[k] = this.from[k] + (this.to[k] - this.from[k]) * t;
      }
    }
    return state;
  }

  private stepLifts(elapsed: number): boolean {
    const step = elapsed / LIFT_MS;
    let changed = false;
    for (let i = 0; i < this.count; i++) {
      const goal = i === this.lifted ? 1 : 0;
      if (this.lifts[i] === goal) continue;
      this.lifts[i] = clamp01(this.lifts[i] + (goal ? step : -step));
      changed = true;
    }
    return changed;
  }

  private write(state: Float32Array) {
    const places = dataOf(this.places);
    const tints = dataOf(this.tints);
    for (let i = 0; i < this.count; i++) {
      places.set(state.subarray(i * FIELDS, i * FIELDS + 4), i * 4);
      places[i * 4 + 3] *= 1 + this.lifts[i] * LIFT_SIZE;
      tints.set(state.subarray(i * FIELDS + 4, (i + 1) * FIELDS), i * 4);
      tints[i * 4 + 3] *= 1 - this.lifts[i];
    }
    this.places.needsUpdate = true;
    this.tints.needsUpdate = true;
  }

  /** Finds the drugs each one is close enough to melt into, and which way is out of its lobe. */
  private findNeighbours() {
    const places = dataOf(this.places);
    const tints = dataOf(this.tints);
    const near = dataOf(this.near);
    const gaps = new Float32Array(NEIGHBOURS);
    const who = new Int32Array(NEIGHBOURS);
    for (let i = 0; i < this.count; i++) {
      gaps.fill(Infinity);
      who.fill(-1);
      const r = places[i * 4 + 3];
      let outX = 0;
      let outY = 0;
      let outZ = 0;
      for (let j = 0; j < this.count; j++) {
        if (j === i || tints[j * 4 + 3] > 0.95) continue;
        const dx = places[j * 4] - places[i * 4];
        const dy = places[j * 4 + 1] - places[i * 4 + 1];
        const dz = places[j * 4 + 2] - places[i * 4 + 2];
        const squared = dx * dx + dy * dy + dz * dz;
        if (squared > LOBE_REACH * LOBE_REACH) continue;
        const otherR = places[j * 4 + 3];
        const weight = (otherR * otherR) / (squared + 20);
        outX -= dx * weight;
        outY -= dy * weight;
        outZ -= dz * weight;

        const reach = 2 * r + otherR;
        if (squared > reach * reach) continue;
        const gap = Math.sqrt(squared) - otherR;
        if (gap >= gaps[NEIGHBOURS - 1]) continue;
        let slot = NEIGHBOURS - 1;
        while (slot > 0 && gaps[slot - 1] > gap) {
          gaps[slot] = gaps[slot - 1];
          who[slot] = who[slot - 1];
          slot--;
        }
        gaps[slot] = gap;
        who[slot] = j;
      }
      for (let k = 0; k < NEIGHBOURS; k++) {
        near[(Math.floor(k / 4) * this.count + i) * 4 + (k % 4)] = who[k];
      }
      const length = Math.max(Math.hypot(outX, outY, outZ), 1);
      const row = ((NEIGHBOURS / 4) * this.count + i) * 4;
      near.set([outX / length, outY / length, outZ / length], row);
    }
    this.near.needsUpdate = true;
  }
}
