import {
  GLSL3,
  IcosahedronGeometry,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Mesh,
  Scene,
  ShaderMaterial,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderer,
  type BufferGeometry,
  type IUniform,
} from "three";
import { mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";
import type { Composition, Focus, PairLink, Vec3 } from "../layout";
import type { Drug, NetworkModel } from "../model";
import { Bodies, MOVE_MS, clamp01 } from "./Bodies";
import { CameraRig } from "./CameraRig";
import { hexagonGeometry, tubeGeometry } from "./geometry";
import { arcsFrom, linksFor, type Bond } from "./links";
import {
  bondVertex,
  drugFragment,
  drugVertex,
  railVertex,
  ringVertex,
  rungVertex,
  tubeFragment,
} from "./shaders";
import { tintsFor } from "./tints";

/** One rung stands for five points of a pair's score. */
const RUNGS = 20;
const REGIMEN_RUNGS = 10;

const GROW_MS = 700;
const CLOSE_MS = 1100;
const ARC_MS = 520;
/** Long enough ago that any transition counts as finished. */
const LONG_AGO_MS = 60_000;
/** Camera inertia is over by this long after someone lets go. */
const INERTIA_MS = 900;
const AMBIENT_FRAME_MS = 30;
const SLOW_FRAME_MS = 28;
const SLOW_FRAMES = 24;

const MAX_PIXEL_RATIO = 2;
/** Size of one dust square and the gap beside it, in CSS pixels. */
const DUST_PIXEL = 9;
/** How softly touching drugs melt into each other. */
const MELT = 0.42;
const CLICK_SLOP = 5;
/** Extra reach around each drug for fingers, as a share of its distance. */
const TOUCH_SLACK = 0.006;

type Uniforms = Record<string, IUniform>;

export interface SceneEvents {
  onHover: (drug: Drug | null) => void;
  onPick: (drug: Drug) => void;
  /** Runs after every drawn frame, so labels can follow the drugs. */
  onFrame: () => void;
}

export interface Movement {
  /** A slow turn or sway while nothing else happens. */
  ambient: boolean;
  /** Animated changes between views. Without them, a view simply appears. */
  transitions: boolean;
}

export interface Spot {
  x: number;
  y: number;
  radius: number;
  /** False when something else is in front of it. */
  visible: boolean;
}

const easeOut = (t: number) => 1 - (1 - t) ** 3;

function unitSphere() {
  const sphere = new IcosahedronGeometry(1, 7);
  sphere.deleteAttribute("normal");
  sphere.deleteAttribute("uv");
  return mergeVertices(sphere);
}

function instanced(base: BufferGeometry, attributes: Record<string, [number[], number]>) {
  const geometry = new InstancedBufferGeometry();
  geometry.setIndex(base.getIndex());
  geometry.setAttribute("position", base.getAttribute("position"));
  if (base.hasAttribute("normal")) geometry.setAttribute("normal", base.getAttribute("normal"));
  for (const [name, [values, size]] of Object.entries(attributes)) {
    geometry.setAttribute(name, new InstancedBufferAttribute(new Float32Array(values), size));
    geometry.instanceCount = values.length / size;
  }
  return geometry;
}

/**
 * Draws the network. It only renders while something changes, or at a reduced
 * rate while the ambient movement is on, and stops completely off screen.
 */
export class NetworkScene {
  private readonly container: HTMLElement;
  private readonly model: NetworkModel;
  private readonly events: SceneEvents;

  private readonly renderer: WebGLRenderer;
  private readonly canvas: HTMLCanvasElement;
  private readonly scene = new Scene();
  private readonly rig: CameraRig;
  private readonly bodies: Bodies;
  private readonly resizeObserver: ResizeObserver;

  private readonly uniforms: Uniforms;
  private readonly drawOrder: InstancedBufferAttribute;
  private readonly tube = tubeGeometry(56, 10);
  private readonly rungTube = tubeGeometry(1, 8);
  private readonly hexagon = hexagonGeometry(0.066);

  private focus: Focus = { kind: "all" };
  private composition: Composition;
  private linkMeshes: Mesh[] = [];
  private growStart = -Infinity;
  private closeStart = -Infinity;
  private arcMesh: Mesh | null = null;
  private readonly arcGrow: IUniform = { value: 0 };
  private arcStart = -Infinity;

  private hovered: Drug | null = null;
  private pressed: { x: number; y: number } | null = null;
  private movement: Movement;
  private active = true;
  private frame = 0;
  private lastDrawn = 0;
  private moving = false;
  private inertiaUntil = -Infinity;
  private slowFrames = 0;
  private pixelRatio = Math.min(window.devicePixelRatio, MAX_PIXEL_RATIO);

  constructor(
    container: HTMLElement,
    model: NetworkModel,
    resting: Composition,
    events: SceneEvents,
    movement: Movement,
  ) {
    this.container = container;
    this.model = model;
    this.composition = resting;
    this.events = events;
    this.movement = movement;

    this.renderer = new WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(this.pixelRatio);
    this.canvas = this.renderer.domElement;
    this.canvas.setAttribute("aria-hidden", "true");
    container.appendChild(this.canvas);

    const tints = tintsFor(model, this.focus, resting);
    this.bodies = new Bodies(resting, tints, this.startAt(performance.now()));
    this.uniforms = {
      uBodies: { value: this.bodies.places },
      uTints: { value: this.bodies.tints },
      uNear: { value: this.bodies.near },
      uEye: { value: new Vector3() },
      uPixel: { value: DUST_PIXEL * this.pixelRatio },
      uView: { value: new Vector2(1, 1) },
      uReach: { value: new Vector4(0, 0, 0, 1) },
      uMelt: { value: MELT },
      uGrow: { value: 0 },
      uClose: { value: 0 },
      uTwist: { value: 0 },
      uRungs: { value: RUNGS },
    };

    const spheres = instanced(unitSphere(), { aDrug: [model.drugs.map(({ index }) => index), 1] });
    this.drawOrder = spheres.getAttribute("aDrug") as InstancedBufferAttribute;
    this.scene.add(this.mesh(spheres, drugVertex, drugFragment));

    this.rig = new CameraRig(this.canvas, resting, {
      onStart: () => this.coast(),
      onChange: () => this.wake(),
    });
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.listen();
    this.resize();
  }

  show(focus: Focus, composition: Composition) {
    const now = performance.now();
    const start = this.startAt(now);
    const previous = this.focus;
    this.focus = focus;
    this.uniforms.uRungs.value = focus.kind === "regimen" ? REGIMEN_RUNGS : RUNGS;

    // The same drugs with a new score or highlight stay where they are.
    if (sameDrugs(previous, focus)) {
      this.buildLinks();
      this.closeStart = Math.max(start, this.closeStart);
      if (gainedLinks(previous, focus)) this.growStart = Math.max(start, this.growStart);
      this.wake();
      return;
    }

    this.composition = composition;
    this.bodies.moveTo(this.composition, tintsFor(this.model, focus, this.composition), now, start);
    this.growStart = start + MOVE_MS * 0.62;
    this.closeStart = this.growStart + GROW_MS * 0.7;
    this.setHovered(null);
    this.buildLinks();
    this.rig.frame(this.composition, focus.kind === "all", start);
    this.wake();
  }

  /** Lifts a drug and draws its arcs, as if the pointer were on it. Null lets go. */
  point(drug: Drug | null) {
    if (this.pressed) return;
    this.setHovered(drug);
  }

  setMovement(movement: Movement) {
    this.movement = movement;
    this.wake();
  }

  /** Stops drawing while nobody can see the network. */
  setActive(active: boolean) {
    this.active = active;
    this.wake();
  }

  zoom(factor: number) {
    this.rig.zoom(factor, this.startAt(performance.now()));
    this.wake();
  }

  resetView() {
    this.rig.reset(this.startAt(performance.now()));
    this.wake();
  }

  /** Where a drug is on screen, and whether it can be seen. */
  locate(drug: Drug): Spot {
    const [x, y, z, radius] = this.bodies.place(drug.index);
    const spot = this.project([x, y, z], radius);
    return { ...spot, visible: spot.visible && this.drugAt(spot.x, spot.y) === drug };
  }

  project(at: Vec3, radius = 0): Spot {
    const { clientWidth: width, clientHeight: height } = this.container;
    const point = new Vector3(...at);
    const distance = point.distanceTo(this.rig.camera.position);
    point.project(this.rig.camera);
    return {
      x: ((point.x + 1) / 2) * width,
      y: ((1 - point.y) / 2) * height,
      radius: (radius * this.rig.scaleAt(distance) * height) / 2,
      visible: point.z < 1,
    };
  }

  dispose() {
    cancelAnimationFrame(this.frame);
    this.frame = -1;
    this.resizeObserver.disconnect();
    this.rig.dispose();
    this.scene.traverse((object) => {
      if (object instanceof Mesh) release(object);
    });
    this.bodies.dispose();
    for (const geometry of [this.tube, this.rungTube, this.hexagon]) geometry.dispose();
    this.renderer.dispose();
    this.canvas.remove();
  }

  private startAt(now: number) {
    return this.movement.transitions ? now : now - LONG_AGO_MS;
  }

  private mesh(
    geometry: InstancedBufferGeometry,
    vertexShader: string,
    fragmentShader: string,
    uniforms = this.uniforms,
  ) {
    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      uniforms,
      vertexShader,
      fragmentShader,
    });
    const mesh = new Mesh(geometry, material);
    // Positions come from a texture, so three.js cannot tell what is in view.
    mesh.frustumCulled = false;
    return mesh;
  }

  private buildLinks() {
    for (const mesh of this.linkMeshes) {
      this.scene.remove(mesh);
      release(mesh);
    }
    const links = linksFor(this.model, this.focus, this.composition);
    this.linkMeshes = [];
    if (links.rings.length > 0) this.linkMeshes.push(this.ringMesh(links.rings));
    if (links.bonds.length > 0) this.linkMeshes.push(this.bondMesh(links.bonds, this.uniforms));
    if (links.ladders.length > 0) {
      this.linkMeshes.push(...this.ladderMeshes(links.ladders, links.ladderThickness));
    }
    for (const mesh of this.linkMeshes) this.scene.add(mesh);
  }

  private ringMesh(drugs: Drug[]) {
    const rings = instanced(this.hexagon, { aDrug: [drugs.map(({ index }) => index), 1] });
    return this.mesh(rings, ringVertex, tubeFragment);
  }

  private bondMesh(bonds: Bond[], uniforms: Uniforms) {
    const tubes = instanced(this.tube, {
      aEnds: [bonds.flatMap(({ from, to }) => [from.index, to.index]), 2],
      aVia: [bonds.flatMap(({ via, thickness }) => [...via, thickness]), 4],
      aColor: [bonds.flatMap(({ color }) => [...color]), 3],
    });
    return this.mesh(tubes, bondVertex, tubeFragment, uniforms);
  }

  private ladderMeshes(links: PairLink[], thickness: number) {
    const ends = ({ a, b }: PairLink) => [a.index, b.index];
    const look = ({ score, flagged }: PairLink) => [score ?? 0, thickness, flagged ? 1 : 0];
    const rails = links.flatMap((link) => [1, -1].map((rail) => ({ link, rail })));
    const steps = Array.from({ length: this.uniforms.uRungs.value }, (_, step) => step);
    const rungs = rails.flatMap(({ link, rail }) => steps.map((step) => ({ link, rail, step })));
    const railTubes = instanced(this.tube, {
      aEnds: [rails.flatMap(({ link }) => ends(link)), 2],
      aLook: [rails.flatMap(({ link }) => look(link)), 3],
      aRail: [rails.map(({ rail }) => rail), 1],
    });
    const rungTubes = instanced(this.rungTube, {
      aEnds: [rungs.flatMap(({ link }) => ends(link)), 2],
      aLook: [rungs.flatMap(({ link }) => look(link)), 3],
      aRung: [rungs.flatMap(({ step, rail }) => [step, rail]), 2],
    });
    return [
      this.mesh(railTubes, railVertex, tubeFragment),
      this.mesh(rungTubes, rungVertex, tubeFragment),
    ];
  }

  /** At rest, pointing at a drug shows who it is recorded as interacting with. */
  private showArcs(drug: Drug | null) {
    if (this.arcMesh) {
      this.scene.remove(this.arcMesh);
      release(this.arcMesh);
      this.arcMesh = null;
    }
    if (!drug || drug.degree === 0 || this.focus.kind !== "all") return;
    this.arcMesh = this.bondMesh(arcsFrom(this.model, drug, this.composition), {
      ...this.uniforms,
      uGrow: this.arcGrow,
    });
    this.arcStart = this.startAt(performance.now());
    this.scene.add(this.arcMesh);
  }

  private resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (width === 0 || height === 0) return;
    this.renderer.setSize(width, height);
    this.renderer.getDrawingBufferSize(this.uniforms.uView.value);
    this.rig.resize(width / height);
    // Resizing clears the canvas, so draw in the same frame to avoid a flash.
    if (this.active) this.draw(performance.now());
  }

  private listen() {
    const at = (event: PointerEvent) => {
      const bounds = this.canvas.getBoundingClientRect();
      return { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
    };
    this.canvas.addEventListener("pointermove", (event) => {
      const { x, y } = at(event);
      if (event.buttons === 0) this.setHovered(this.drugAt(x, y));
    });
    this.canvas.addEventListener("pointerleave", () => this.setHovered(null));
    this.canvas.addEventListener("pointerdown", (event) => {
      this.pressed = at(event);
    });
    this.canvas.addEventListener("pointercancel", () => {
      this.pressed = null;
    });
    this.canvas.addEventListener("pointerup", (event) => {
      const { x, y } = at(event);
      const pressed = this.pressed;
      this.pressed = null;
      this.coast();
      if (!pressed || Math.hypot(x - pressed.x, y - pressed.y) > CLICK_SLOP) return;
      const drug = this.drugAt(x, y, event.pointerType === "touch" ? TOUCH_SLACK : 0);
      if (drug) this.events.onPick(drug);
    });
    this.canvas.addEventListener("webglcontextrestored", () => this.wake());
  }

  private setHovered(drug: Drug | null) {
    if (drug === this.hovered) return;
    this.hovered = drug;
    this.canvas.style.cursor = drug ? "pointer" : "grab";
    this.bodies.lift(drug ? drug.index : -1);
    this.showArcs(drug);
    this.events.onHover(drug);
    this.wake();
  }

  private drugAt(x: number, y: number, slack = 0): Drug | null {
    const { clientWidth: width, clientHeight: height } = this.container;
    const ray = this.rig.rayThrough((x / width) * 2 - 1, 1 - (y / height) * 2);
    const hit = this.bodies.hit(this.rig.camera.position, ray, slack);
    return hit < 0 ? null : this.model.drugs[hit];
  }

  /** Keeps drawing at full rate while the camera comes to a stop. */
  private coast() {
    this.inertiaUntil = performance.now() + INERTIA_MS;
    this.wake();
  }

  private wake() {
    if (this.frame === 0 && this.active) this.frame = requestAnimationFrame(this.tick);
  }

  private readonly tick = (now: number) => {
    this.frame = 0;
    if (!this.active) return;
    const busy = this.moving || this.rig.gliding || this.pressed !== null || this.animating(now);
    if (busy || now - this.lastDrawn >= AMBIENT_FRAME_MS) this.draw(now);
    if (busy || this.moving || this.movement.ambient) this.wake();
  };

  private animating(now: number): boolean {
    return (
      now < this.inertiaUntil ||
      now < this.closeStart + CLOSE_MS ||
      now < this.growStart + GROW_MS ||
      now < this.arcStart + ARC_MS
    );
  }

  private draw(now: number) {
    const elapsed = Math.min(now - this.lastDrawn, 100);
    this.lastDrawn = now;

    this.moving = this.bodies.step(now, elapsed);
    if (this.movement.ambient) {
      this.uniforms.uTwist.value = Math.sin(now / 2600) * 0.32;
      if (!this.pressed && !this.hovered) this.rig.drift(now, elapsed);
    }
    this.rig.step(now);

    const eye = this.rig.camera.position;
    this.uniforms.uEye.value.copy(eye);
    this.uniforms.uReach.value.set(...this.composition.center, this.composition.radius * 1.9);
    this.uniforms.uGrow.value = easeOut(clamp01((now - this.growStart) / GROW_MS));
    this.uniforms.uClose.value = easeOut(clamp01((now - this.closeStart) / CLOSE_MS));
    this.arcGrow.value = easeOut(clamp01((now - this.arcStart) / ARC_MS));
    this.bodies.sortByDistance(eye, this.drawOrder.array as Float32Array);
    this.drawOrder.needsUpdate = true;

    this.renderer.render(this.scene, this.rig.camera);
    this.events.onFrame();
    if (this.moving) this.easeLoad(elapsed);
  }

  /** Draws at a lower resolution on machines that cannot keep up. */
  private easeLoad(elapsed: number) {
    this.slowFrames = elapsed > SLOW_FRAME_MS ? this.slowFrames + 1 : 0;
    if (this.slowFrames < SLOW_FRAMES || this.pixelRatio <= 1) return;
    this.slowFrames = 0;
    this.pixelRatio = Math.max(1, this.pixelRatio * 0.75);
    this.renderer.setPixelRatio(this.pixelRatio);
    this.uniforms.uPixel.value = DUST_PIXEL * this.pixelRatio;
    this.renderer.getDrawingBufferSize(this.uniforms.uView.value);
  }
}

function release(mesh: Mesh) {
  mesh.geometry.dispose();
  (mesh.material as ShaderMaterial).dispose();
}

function sameDrugs(a: Focus, b: Focus): boolean {
  if (a.kind === "pair" && b.kind === "pair") {
    return a.link.a === b.link.a && a.link.b === b.link.b;
  }
  if (a.kind === "regimen" && b.kind === "regimen") {
    return a.drugs.length === b.drugs.length && a.drugs.every((drug, i) => drug === b.drugs[i]);
  }
  if (a.kind === "drug" && b.kind === "drug") return a.drug === b.drug;
  return a.kind === "all" && b.kind === "all";
}

/** True when a regimen's scores arrive after its drugs are already in place. */
function gainedLinks(before: Focus, after: Focus): boolean {
  return (
    before.kind === "regimen" &&
    after.kind === "regimen" &&
    before.links.length === 0 &&
    after.links.length > 0
  );
}
