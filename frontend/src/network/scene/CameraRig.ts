import { PerspectiveCamera, Spherical, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { Composition } from "../layout";
import { MOVE_MS, clamp01, easeInOut } from "./Bodies";

const FIELD_OF_VIEW = 26;
const SLOPE = Math.tan((FIELD_OF_VIEW * Math.PI) / 360);
const GLIDE_MS = MOVE_MS * 0.9;
const UP = new Vector3(0, 1, 0);

interface Glide {
  from: Spherical;
  to: Spherical;
  targetFrom: Vector3;
  targetTo: Vector3;
  start: number;
}

/** Frames each composition, and lets people turn and zoom from there. */
export class CameraRig {
  readonly camera = new PerspectiveCamera(FIELD_OF_VIEW, 1, 1, 4000);
  private readonly controls: OrbitControls;
  private composition: Composition;
  private roams: boolean;
  private glide: Glide | null = null;
  /** Once someone turns or zooms, resizing the window must not undo it. */
  private adjusted = false;

  constructor(
    canvas: HTMLCanvasElement,
    composition: Composition,
    { onStart, onChange }: { onStart: () => void; onChange: () => void },
  ) {
    this.composition = composition;
    this.roams = true;
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = 0.75;
    this.controls.zoomSpeed = 0.7;
    this.controls.minPolarAngle = 0.35;
    this.controls.maxPolarAngle = Math.PI - 0.35;
    this.controls.addEventListener("start", () => {
      this.glide = null;
      this.adjusted = true;
      this.limitZoom();
      onStart();
    });
    this.controls.addEventListener("change", onChange);
  }

  get gliding() {
    return this.glide !== null;
  }

  /** Glides to a new composition. One that roams keeps turning and is seen from its side. */
  frame(composition: Composition, roams: boolean, start: number) {
    this.composition = composition;
    this.roams = roams;
    this.reset(start);
  }

  reset(start: number) {
    this.adjusted = false;
    const { spherical, target } = this.view();
    this.glideTo(spherical, target, start);
  }

  zoom(factor: number, start: number) {
    this.adjusted = true;
    this.limitZoom();
    const goal = this.current();
    const { minDistance, maxDistance } = this.controls;
    goal.radius = Math.min(Math.max(goal.radius * factor, minDistance), maxDistance);
    this.glideTo(goal, this.controls.target.clone(), start);
  }

  resize(aspect: number) {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
    const { spherical, target } = this.view();
    if (this.glide && !this.adjusted) {
      this.glide.to = spherical;
      this.glide.targetTo = target;
    } else if (!this.adjusted) {
      this.controls.target.copy(target);
      this.place(spherical);
    }
  }

  step(now: number) {
    if (this.glide) {
      const { from, to, targetFrom, targetTo, start } = this.glide;
      const progress = clamp01((now - start) / GLIDE_MS);
      const t = easeInOut(progress);
      this.controls.target.lerpVectors(targetFrom, targetTo, t);
      this.place(
        new Spherical(
          from.radius + (to.radius - from.radius) * t,
          from.phi + (to.phi - from.phi) * t,
          from.theta + (to.theta - from.theta) * t,
        ),
      );
      if (progress >= 1) this.glide = null;
    }
    this.controls.update();
  }

  /** A slow turn while roaming, a gentle sway around a chosen view. */
  drift(now: number, elapsed: number) {
    if (this.glide) return;
    const angle = this.roams ? elapsed * 0.00005 : Math.cos(now / 2300) * elapsed * 0.00003;
    const offset = this.camera.position.clone().sub(this.controls.target);
    this.camera.position.copy(this.controls.target).add(offset.applyAxisAngle(UP, angle));
  }

  /** Direction from the camera through a point given in clip space. */
  rayThrough(x: number, y: number): Vector3 {
    return new Vector3(x, y, 0.5).unproject(this.camera).sub(this.camera.position).normalize();
  }

  /** How much of the view's half height one unit covers at this distance. */
  scaleAt(distance: number): number {
    return 1 / (distance * SLOPE);
  }

  dispose() {
    this.controls.dispose();
  }

  private view(): { spherical: Spherical; target: Vector3 } {
    const { center, half, radius } = this.composition;
    const wide = this.roams ? radius : half[0];
    const deep = this.roams ? radius * 0.6 : half[2] * 0.7;
    const margin = this.roams ? 1.05 : 1.16;
    const fit = Math.max(half[1] / SLOPE, wide / (SLOPE * this.camera.aspect));
    const tilt = this.roams ? 0.2 : 0.1;
    return {
      spherical: new Spherical(fit * margin + deep, Math.PI / 2 - tilt, this.roams ? 0.5 : 0),
      target: new Vector3(...center),
    };
  }

  private current(): Spherical {
    const offset = this.camera.position.clone().sub(this.controls.target);
    return new Spherical().setFromVector3(offset);
  }

  private place(spherical: Spherical) {
    this.camera.position.setFromSpherical(spherical).add(this.controls.target);
    this.camera.lookAt(this.controls.target);
  }

  private glideTo(to: Spherical, target: Vector3, start: number) {
    this.controls.minDistance = 0;
    this.controls.maxDistance = Infinity;
    const from = this.current();
    const turn = from.theta - to.theta;
    from.theta = to.theta + Math.atan2(Math.sin(turn), Math.cos(turn));
    this.glide = {
      from,
      to,
      targetFrom: this.controls.target.clone(),
      targetTo: target,
      start,
    };
  }

  private limitZoom() {
    const { radius } = this.view().spherical;
    this.controls.minDistance = radius * 0.25;
    this.controls.maxDistance = radius * 1.7;
  }
}
