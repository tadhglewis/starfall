/**
 * TACTICAL CAMERA — the Homeworld-style orbit rig.
 *
 * The camera never flies free; it always orbits a *focus point* that sits in the
 * battlespace. Yaw / pitch / distance / focus are four independent targets, each
 * driven through an implicit critically-damped spring, so the rig has weight and
 * momentum but can never overshoot or ring.
 *
 * Scale is the whole point of this game: the same rig has to read a 19 m scout
 * filling the frame and a 46 km battlespace in one continuous gesture. Every
 * speed in here is therefore *proportional to the current orbit distance*:
 *
 *   - zoom is multiplicative (constant screen-space rate at any scale)
 *   - the distance spring runs in LOG space (a decade of zoom feels uniform)
 *   - drag-pan is derived from the exact metres-per-pixel at the focus plane,
 *     so the world stays pinned under the cursor
 *   - key/edge pan is a fraction of the orbit distance per second
 *
 * ANGLE CONVENTION
 *   yaw   — rotation about +Y. yaw = 0 puts the camera on the +Z side of focus.
 *   pitch — elevation above the XZ plane. pitch > 0 = camera above, looking down.
 *
 *     eye = focus + d * (cos(pitch)*sin(yaw), sin(pitch), cos(pitch)*cos(yaw))
 *
 * Yaw is kept UNWRAPPED (never reduced mod 2pi) so the spring can never take the
 * long way round after a fast spin.
 *
 * AUTO PITCH
 *   Zooming out raises the camera toward a top-down tactical plan view; zooming
 *   in drops it to a low cinematic angle. This is applied *differentially* — a
 *   zoom step adds the delta of the auto-pitch curve to whatever the player has
 *   dialled in — so manual pitch is never fought or snapped back.
 *
 * All public mutators are allocation-free and safe to call many times per frame.
 */

import { Matrix4, PerspectiveCamera, Vector3 } from 'three';
import { CONFIG } from '../core/config';
import { SHIP_SPECS } from '../core/registry';
import type { CameraRig } from '../core/contracts';
import type { World } from '../sim/world';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/** Feel constants for the tactical rig. Exported so a debug panel can poke them. */
export const CAM = {
  /** Spring frequencies (rad/s). Higher = snappier. Critically damped, no overshoot. */
  wFocus: 7.5,
  wDist: 8.5,
  wYaw: 10.0,
  wPitch: 10.0,
  /** Frequencies used while the player is actively dragging — tighter, so the
   *  world tracks the cursor 1:1 instead of sliding behind it. */
  wYawDrag: 24.0,
  wPitchDrag: 24.0,
  wFocusDrag: 26.0,

  /** Radians of yaw/pitch per pixel of orbit drag. */
  orbitPerPixel: 0.0068,
  /** Multiplicative zoom per wheel "step" (one notch = 1 step). */
  zoomPerStep: 0.16,
  /** How much of the auto-pitch curve delta a zoom carries into the pitch target. */
  autoPitchGain: 0.9,

  /** Pitch hard limits, radians. Never reach +-90 or lookAt() degenerates. */
  pitchMin: -1.32,
  pitchMax: 1.42,
  /** Auto-pitch curve endpoints: close-up cinematic angle .. far tactical angle. */
  autoPitchNear: 0.17, // ~10 deg
  autoPitchFar: 1.13, // ~65 deg

  /** Key-pan speed as a fraction of orbit distance, per second. */
  keyPanRate: 0.80,
  /** Edge-scroll pan speed as a fraction of orbit distance, per second. */
  edgePanRate: 0.62,
  /** Drag-pan compensation clamp: 1/sin(pitch) blows up at the horizon. */
  panPitchFloor: 0.30,

  /** Framing margin — the bounding sphere occupies 1/this of the frame. */
  frameMargin: 1.45,
  /** Extra pull-back applied to `focusOn` chase framing, in hull radii. */
  chaseRadii: 7.0,
  /** Chase camera trailing pitch, radians. */
  chasePitch: 0.22,

  /** Seconds of no input before the handheld drift reaches full (tiny) amplitude. */
  idleRamp: 2.2,
  /** Peak handheld drift, radians. Deliberately sub-perceptual per frame. */
  driftYaw: 0.0017,
  driftPitch: 0.0011,
  /** Peak idle breathing on distance, as a fraction. */
  driftDolly: 0.0011,

  /** Impact shake decay (per second, exponential) and hard cap in radians. */
  shakeDecay: 3.4,
  shakeMax: 0.0055,
};

// ---------------------------------------------------------------------------
// Implicit critically-damped spring
// ---------------------------------------------------------------------------

/**
 * One scalar axis of critically-damped motion.
 *
 * Uses the *implicit* (backward-Euler) integration of `x'' = -2w x' - w^2 (x-t)`,
 * which is unconditionally stable and exactly frame-rate independent — a 10 ms
 * frame and a 100 ms frame land on the same curve. This is why the rig never
 * jitters when the browser hitches, and why it is not a `lerp(a, b, 0.1)`.
 */
class Spring {
  /** Current value. */
  x = 0;
  /** Current velocity. */
  v = 0;

  /** Hard-set the value and kill all momentum. */
  set(x: number): void {
    this.x = x;
    this.v = 0;
  }

  /** Advance one step toward `target` at angular frequency `w`. Returns the new value. */
  step(target: number, w: number, dt: number): number {
    // D = 1 + 2*w*h + (w*h)^2  — the implicit-solve determinant.
    const wh = w * dt;
    const f = 1 + 2 * wh;
    const hhoo = wh * wh;
    const det = 1 / (f + hhoo);
    const nx = (f * this.x + dt * this.v + hhoo * target) * det;
    const nv = (this.v + dt * w * w * (target - this.x)) * det;
    this.x = nx;
    this.v = nv;
    return nx;
  }
}

// ---------------------------------------------------------------------------
// Module scratch — nothing in this file allocates after construction.
// ---------------------------------------------------------------------------

const _v = new Vector3();
const _eye = new Vector3();
const _look = new Vector3();

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
/** Hermite smoothstep, clamped. */
const smooth = (a: number, b: number, v: number): number => {
  const t = clamp((v - a) / (b - a || 1e-6), 0, 1);
  return t * t * (3 - 2 * t);
};

// ---------------------------------------------------------------------------

/** Ray returned by `TacticalCamera.ray`. The instance is REUSED — copy to keep. */
export interface PickRay {
  ox: number; oy: number; oz: number;
  dx: number; dy: number; dz: number;
}

/** A 2D screen point in normalised device coordinates. Reused by `project`. */
export interface NdcPoint {
  x: number;
  y: number;
}

// ---------------------------------------------------------------------------
// TacticalCamera
// ---------------------------------------------------------------------------

/**
 * The player's camera rig. Implements {@link CameraRig}.
 *
 * Typical wiring in `main.ts`:
 * ```ts
 * const rig = new TacticalCamera(canvas.clientWidth, canvas.clientHeight);
 * // per frame, before rendering:
 * rig.update(dt, world);
 * renderer.render(scene, rig.camera);
 * ```
 */
export class TacticalCamera implements CameraRig {
  readonly camera: PerspectiveCamera;

  // -- targets (what the player asked for) ---------------------------------
  private tFocus = new Vector3();
  private tLogDist: number;
  private tYaw = 0.6;
  private tPitch = 0.55;

  // -- smoothed state ------------------------------------------------------
  private sFx = new Spring();
  private sFy = new Spring();
  private sFz = new Spring();
  private sLogD = new Spring();
  private sYaw = new Spring();
  private sPitch = new Spring();

  /** Live smoothed focus, exposed through the `focus` getter. Never reallocated. */
  private _focus = { x: 0, y: 0, z: 0 };
  private _ray: PickRay = { ox: 0, oy: 0, oz: 0, dx: 0, dy: 0, dz: 1 };
  private _viewProj = new Matrix4();

  // -- viewport ------------------------------------------------------------
  private _viewW = 1920;
  private _viewH = 1080;
  /** Set once someone authoritative (the input layer) reports the canvas size. */
  private viewportExplicit = false;

  // -- feel ----------------------------------------------------------------
  private _dragging = false;
  /** Seconds since the last player input — gates the handheld drift. */
  private idleT = 0;
  /** Seconds since start; drives drift phases. Independent of sim time. */
  private clock = 0;
  private shakeAmp = 0;

  /** Ship id the cinematic chase is locked to, or -1. */
  private chaseId = -1;

  /** False when the camera was handed to us — then the render stage owns the
   *  projection matrix and we must never touch fov / aspect / near / far. */
  private ownsCamera: boolean;

  /**
   * @param camera  Adopt an existing perspective camera (the render stage's).
   *                When omitted the rig creates and owns one from `CONFIG`.
   */
  constructor(camera?: PerspectiveCamera) {
    if (camera) {
      this.camera = camera;
      this.ownsCamera = false;
    } else {
      this.camera = new PerspectiveCamera(CONFIG.camFov, 16 / 9, CONFIG.camNear, CONFIG.camFar);
      this.ownsCamera = true;
    }
    this.camera.up.set(0, 1, 0);
    this.syncViewport();

    // Start at a mid-field establishing distance.
    const d0 = Math.sqrt(CONFIG.camDistMin * CONFIG.camDistMax) * 0.9;
    this.tLogDist = Math.log(d0);
    this.sLogD.set(this.tLogDist);
    this.tPitch = this.autoPitchAt(d0);
    this.sYaw.set(this.tYaw);
    this.sPitch.set(this.tPitch);
    this.applyTransform();
  }

  // -------------------------------------------------------------------------
  // CameraRig surface
  // -------------------------------------------------------------------------

  /** Live smoothed orbit centre. The object is REUSED — read, do not retain. */
  get focus(): { x: number; y: number; z: number } {
    return this._focus;
  }

  /** Current smoothed orbit distance in metres. Assigning sets the *target*. */
  get distance(): number {
    return Math.exp(this.sLogD.x);
  }
  set distance(v: number) {
    this.tLogDist = Math.log(clamp(v, CONFIG.camDistMin, CONFIG.camDistMax));
  }

  /** True while the player is dragging the camera — the input layer suppresses
   *  selection and order clicks while this is set. */
  get dragging(): boolean {
    return this._dragging;
  }

  /** Current smoothed yaw, radians (unwrapped). */
  get yaw(): number {
    return this.sYaw.x;
  }
  /** Current smoothed pitch, radians. */
  get pitch(): number {
    return this.sPitch.x;
  }
  /** Viewport width in CSS pixels. */
  get viewW(): number {
    return this._viewW;
  }
  /** Viewport height in CSS pixels. */
  get viewH(): number {
    return this._viewH;
  }
  /** Ship id the cinematic chase is following, or -1. */
  get chasing(): number {
    return this.chaseId;
  }

  // -------------------------------------------------------------------------
  // Frame update
  // -------------------------------------------------------------------------

  /**
   * Advance every spring and rebuild the camera transform.
   *
   * `dt` is wall-clock seconds; it is clamped internally so an alt-tab stall
   * cannot teleport the rig.
   */
  update(dt: number, world: World): void {
    const h = clamp(dt, 0, 0.1);
    this.clock += h;
    this.idleT += h;
    this.syncViewport();

    // -- cinematic chase overrides the focus target ------------------------
    if (this.chaseId >= 0) {
      const s = world.ship(this.chaseId);
      if (!s) {
        this.chaseId = -1;
      } else {
        this.tFocus.copy(s.pos);
        // Trail behind the hull: yaw derived from the ship's heading, unwrapped
        // to the nearest revolution of the current yaw so we never spin around.
        const want = Math.atan2(-s.fwd.x, -s.fwd.z);
        const turns = Math.round((this.sYaw.x - want) / (Math.PI * 2));
        this.tYaw = want + turns * Math.PI * 2;
        this.tPitch = CAM.chasePitch;
      }
    }

    this.clampFocus();

    // -- springs ------------------------------------------------------------
    const drag = this._dragging;
    const wF = drag ? CAM.wFocusDrag : CAM.wFocus;
    const wY = drag ? CAM.wYawDrag : CAM.wYaw;
    const wP = drag ? CAM.wPitchDrag : CAM.wPitch;

    this._focus.x = this.sFx.step(this.tFocus.x, wF, h);
    this._focus.y = this.sFy.step(this.tFocus.y, wF, h);
    this._focus.z = this.sFz.step(this.tFocus.z, wF, h);
    this.sLogD.step(this.tLogDist, CAM.wDist, h);
    this.sYaw.step(this.tYaw, wY, h);
    this.sPitch.step(this.tPitch, wP, h);

    // -- handheld drift + impact shake --------------------------------------
    // Two incommensurable sine pairs per axis so the motion never visibly loops.
    const idle = smooth(0.5, CAM.idleRamp, this.idleT) * (drag ? 0 : 1);
    const t = this.clock;
    let dYaw = idle * CAM.driftYaw * (Math.sin(t * 0.211) * 0.62 + Math.sin(t * 0.0873 + 1.7) * 0.38);
    let dPitch = idle * CAM.driftPitch * (Math.sin(t * 0.134 + 2.3) * 0.6 + Math.sin(t * 0.0611) * 0.4);
    const dolly = 1 + idle * CAM.driftDolly * Math.sin(t * 0.0714 + 0.9);

    if (this.shakeAmp > 1e-5) {
      this.shakeAmp *= Math.exp(-CAM.shakeDecay * h);
      const a = Math.min(this.shakeAmp, CAM.shakeMax);
      dYaw += a * Math.sin(t * 41.3) * Math.sin(t * 13.7);
      dPitch += a * Math.sin(t * 37.1 + 1.1) * Math.sin(t * 17.3);
    } else {
      this.shakeAmp = 0;
    }

    this.applyTransform(dYaw, dPitch, dolly);
  }

  /** Rebuild eye position, orientation and the cached view-projection matrix. */
  private applyTransform(dYaw = 0, dPitch = 0, dolly = 1): void {
    const d = Math.exp(this.sLogD.x) * dolly;
    const yaw = this.sYaw.x + dYaw;
    const pitch = clamp(this.sPitch.x + dPitch, CAM.pitchMin, CAM.pitchMax);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    _eye.set(
      this._focus.x + d * cp * Math.sin(yaw),
      this._focus.y + d * sp,
      this._focus.z + d * cp * Math.cos(yaw),
    );
    _look.set(this._focus.x, this._focus.y, this._focus.z);

    const cam = this.camera;
    cam.position.copy(_eye);
    cam.up.set(0, 1, 0);
    cam.lookAt(_look);
    cam.updateMatrixWorld(true);
    this._viewProj.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  }

  /** Keep the orbit centre inside the playable volume so the player cannot get lost. */
  private clampFocus(): void {
    const r = CONFIG.mapRadius * 1.15;
    const f = this.tFocus;
    const d2 = f.x * f.x + f.z * f.z;
    if (d2 > r * r) {
      const s = r / Math.sqrt(d2);
      f.x *= s;
      f.z *= s;
    }
    const yLim = CONFIG.mapHeight * 1.6;
    f.y = clamp(f.y, -yLim, yLim);
  }

  // -------------------------------------------------------------------------
  // Viewport
  // -------------------------------------------------------------------------

  /**
   * Notify the rig of a viewport resize, in CSS pixels, and rebuild the
   * projection. Only call this when the rig OWNS the camera — if the render
   * stage created it, use {@link setViewportSize} instead so the two do not
   * fight over the projection matrix.
   */
  resize(width: number, height: number): void {
    this.setViewportSize(width, height);
    this.camera.aspect = this._viewW / this._viewH;
    this.camera.updateProjectionMatrix();
    this._viewProj.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
  }

  /**
   * Tell the rig how large the viewport is, in CSS pixels, WITHOUT touching the
   * projection matrix. This is the authoritative source for every pixel <-> metre
   * conversion (drag panning, framing, the move disc), so the input layer pushes
   * the canvas's real client size in here.
   */
  setViewportSize(width: number, height: number): void {
    this._viewW = Math.max(1, width);
    this._viewH = Math.max(1, height);
    this.viewportExplicit = true;
  }

  /**
   * Fall back to the window size when nobody has told us the viewport size.
   * Cheap (no forced layout) and idempotent; only re-projects when we own the
   * camera and the aspect actually changed.
   */
  private syncViewport(): void {
    if (this.viewportExplicit || typeof window === 'undefined') return;
    const w = window.innerWidth || this._viewW;
    const h = window.innerHeight || this._viewH;
    if (w === this._viewW && h === this._viewH) return;
    this._viewW = Math.max(1, w);
    this._viewH = Math.max(1, h);
    if (this.ownsCamera) {
      this.camera.aspect = this._viewW / this._viewH;
      this.camera.updateProjectionMatrix();
    }
  }

  /**
   * Metres covered by one CSS pixel at distance `dist` from the eye.
   * The exact conversion that makes drag-pan pin the world under the cursor.
   */
  metresPerPixel(dist = this.distance): number {
    const halfFov = (this.camera.fov * Math.PI) / 360;
    return (2 * dist * Math.tan(halfFov)) / this._viewH;
  }

  /** Inverse of {@link metresPerPixel} — projected pixels per metre at `dist`. */
  pixelsPerMetre(dist: number): number {
    return 1 / this.metresPerPixel(Math.max(dist, 1e-3));
  }

  // -------------------------------------------------------------------------
  // Input verbs — every one of these counts as "player is driving".
  // -------------------------------------------------------------------------

  /** Reset the idle timer so the handheld drift stays out of the way. */
  nudge(): void {
    this.idleT = 0;
  }

  /** Set/clear the drag flag. The input layer owns this. */
  setDragging(v: boolean): void {
    this._dragging = v;
    if (v) this.idleT = 0;
  }

  /** Orbit by a mouse delta in CSS pixels. Breaks any cinematic chase. */
  orbitByPixels(dxPixels: number, dyPixels: number): void {
    this.chaseId = -1;
    this.idleT = 0;
    this.tYaw -= dxPixels * CAM.orbitPerPixel;
    this.tPitch = clamp(this.tPitch + dyPixels * CAM.orbitPerPixel, CAM.pitchMin, CAM.pitchMax);
  }

  /** Orbit by explicit radians (keyboard, scripted shots). */
  orbit(dYaw: number, dPitch: number): void {
    this.chaseId = -1;
    this.idleT = 0;
    this.tYaw += dYaw;
    this.tPitch = clamp(this.tPitch + dPitch, CAM.pitchMin, CAM.pitchMax);
  }

  /**
   * Multiplicative zoom. `steps` > 0 zooms OUT, < 0 zooms IN — one wheel notch
   * is one step. Carries the auto-pitch curve delta into the pitch target so
   * pulling back raises the camera toward a plan view without ever snapping.
   */
  zoom(steps: number): void {
    this.idleT = 0;
    const before = Math.exp(this.tLogDist);
    const lo = Math.log(CONFIG.camDistMin);
    const hi = Math.log(CONFIG.camDistMax);
    this.tLogDist = clamp(this.tLogDist + steps * CAM.zoomPerStep, lo, hi);
    const after = Math.exp(this.tLogDist);
    if (this.chaseId >= 0) return; // chase owns the pitch
    const dPitch = this.autoPitchAt(after) - this.autoPitchAt(before);
    this.tPitch = clamp(this.tPitch + dPitch * CAM.autoPitchGain, CAM.pitchMin, CAM.pitchMax);
  }

  /**
   * Screen-locked pan by a mouse delta in CSS pixels.
   *
   * Motion happens on the tactical plane (constant Y) so the camera stays
   * anchored to the battle plane, Homeworld-style. The 1/sin(pitch) term
   * compensates for the plane's foreshortening; it is floored so panning near
   * the horizon does not explode.
   */
  panByPixels(dxPixels: number, dyPixels: number): void {
    const mpp = this.metresPerPixel();
    const sinP = Math.max(Math.abs(Math.sin(this.sPitch.x)), CAM.panPitchFloor);
    this.panAxes(-dxPixels * mpp, (dyPixels * mpp) / sinP);
  }

  /**
   * Pan on the tactical plane in metres. `right` is +X on screen, `forward` is
   * "away from the viewer" along the ground-projected view direction.
   */
  panAxes(right: number, forward: number): void {
    this.chaseId = -1;
    this.idleT = 0;
    const yaw = this.sYaw.x;
    const sy = Math.sin(yaw);
    const cy = Math.cos(yaw);
    // right  = (cos yaw, 0, -sin yaw)
    // forward = (-sin yaw, 0, -cos yaw)   (from the eye toward the focus)
    this.tFocus.x += right * cy - forward * sy;
    this.tFocus.z += right * -sy - forward * cy;
    this.clampFocus();
  }

  /**
   * Continuous pan for WASD / edge scrolling. `rightAxis` and `forwardAxis` are
   * in [-1, 1]; speed scales with the orbit distance so traversal feels the same
   * at 200 m and at 20 km.
   */
  panAxisRate(rightAxis: number, forwardAxis: number, dt: number, rate = CAM.keyPanRate): void {
    if (rightAxis === 0 && forwardAxis === 0) return;
    const v = this.distance * rate * dt;
    this.panAxes(rightAxis * v, forwardAxis * v);
  }

  /** Add an impact shake impulse (explosions, capital-ship deaths). Clamped hard. */
  shake(magnitude: number): void {
    this.shakeAmp = Math.min(this.shakeAmp + magnitude, CAM.shakeMax * 3);
  }

  // -------------------------------------------------------------------------
  // Focus control
  // -------------------------------------------------------------------------

  /** Smoothly move the orbit centre to a world point; `snap` teleports instead. */
  moveTo(x: number, y: number, z: number, snap = false): void {
    this.chaseId = -1;
    this.idleT = 0;
    this.tFocus.set(x, y, z);
    this.clampFocus();
    if (snap) {
      this.sFx.set(this.tFocus.x);
      this.sFy.set(this.tFocus.y);
      this.sFz.set(this.tFocus.z);
      this._focus.x = this.tFocus.x;
      this._focus.y = this.tFocus.y;
      this._focus.z = this.tFocus.z;
      this.applyTransform();
    }
  }

  /**
   * Frame a set of ships: centre on their bounding sphere and pick the distance
   * that fits it inside the *narrower* of the two frustum half-angles, with
   * `CAM.frameMargin` of headroom.
   *
   * No-op for an empty list. Zero allocation.
   */
  frame(ids: number[], world: World): void {
    if (ids.length === 0) return;

    // Pass 1: centroid of the live members.
    let cx = 0, cy = 0, cz = 0, n = 0;
    for (let i = 0; i < ids.length; i++) {
      const s = world.ship(ids[i]);
      if (!s) continue;
      cx += s.pos.x; cy += s.pos.y; cz += s.pos.z;
      n++;
    }
    if (n === 0) return;
    const inv = 1 / n;
    cx *= inv; cy *= inv; cz *= inv;

    // Pass 2: enclosing radius, hull radii included so a lone mothership frames
    // to its silhouette rather than to a point.
    let r = 0;
    for (let i = 0; i < ids.length; i++) {
      const s = world.ship(ids[i]);
      if (!s) continue;
      const dx = s.pos.x - cx, dy = s.pos.y - cy, dz = s.pos.z - cz;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz) + SHIP_SPECS[s.cls].radius;
      if (d > r) r = d;
    }
    r = Math.max(r, 1);

    this.chaseId = -1;
    this.idleT = 0;
    this.tFocus.set(cx, cy, cz);
    this.clampFocus();
    this.distance = this.fitDistance(r) * CAM.frameMargin;
    this.tPitch = clamp(
      this.autoPitchAt(Math.exp(this.tLogDist)),
      CAM.pitchMin,
      CAM.pitchMax,
    );
  }

  /**
   * Lock the rig behind a single ship (cinematic chase). Pass -1 or call any
   * pan/orbit verb to release. Distance is pulled to a flattering multiple of
   * the hull radius the first time the chase engages.
   */
  focusOn(shipId: number, world?: World): void {
    this.chaseId = shipId;
    this.idleT = 0;
    if (shipId < 0 || !world) return;
    const s = world.ship(shipId);
    if (!s) {
      this.chaseId = -1;
      return;
    }
    this.distance = SHIP_SPECS[s.cls].radius * CAM.chaseRadii;
  }

  /** Release the cinematic chase, keeping the current framing. */
  clearChase(): void {
    this.chaseId = -1;
  }

  /** Distance at which a sphere of `radius` exactly fills the frustum. */
  private fitDistance(radius: number): number {
    const halfV = (this.camera.fov * Math.PI) / 360;
    const halfH = Math.atan(Math.tan(halfV) * this.camera.aspect);
    const half = Math.min(halfV, halfH);
    return radius / Math.max(Math.sin(half), 1e-3);
  }

  /**
   * The auto-pitch curve: log-interpolate between the close cinematic angle and
   * the far tactical plan angle across the whole zoom range.
   */
  private autoPitchAt(dist: number): number {
    const lo = Math.log(CONFIG.camDistMin);
    const hi = Math.log(CONFIG.camDistMax);
    const t = smooth(0, 1, (Math.log(clamp(dist, CONFIG.camDistMin, CONFIG.camDistMax)) - lo) / (hi - lo));
    return CAM.autoPitchNear + (CAM.autoPitchFar - CAM.autoPitchNear) * t;
  }

  // -------------------------------------------------------------------------
  // Picking / projection
  // -------------------------------------------------------------------------

  /**
   * Unproject a normalised-device point into a world-space ray.
   *
   * The returned object is REUSED between calls — read the six numbers out
   * immediately, never retain the reference.
   */
  ray(ndcX: number, ndcY: number): PickRay {
    const cam = this.camera;
    const e = cam.matrixWorld.elements;
    const r = this._ray;
    r.ox = e[12];
    r.oy = e[13];
    r.oz = e[14];
    // z = 0.5 lands somewhere between the planes; only the direction matters.
    _v.set(ndcX, ndcY, 0.5).unproject(cam);
    let dx = _v.x - r.ox;
    let dy = _v.y - r.oy;
    let dz = _v.z - r.oz;
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (len > 1e-12) {
      const s = 1 / len;
      dx *= s; dy *= s; dz *= s;
    } else {
      dx = 0; dy = 0; dz = -1;
    }
    r.dx = dx; r.dy = dy; r.dz = dz;
    return r;
  }

  /**
   * Project a world point into NDC, writing into `out`.
   * Returns false when the point is behind the eye (`out` is then meaningless).
   */
  project(x: number, y: number, z: number, out: NdcPoint): boolean {
    const e = this._viewProj.elements;
    const w = e[3] * x + e[7] * y + e[11] * z + e[15];
    if (w <= 1e-6) return false;
    const iw = 1 / w;
    out.x = (e[0] * x + e[4] * y + e[8] * z + e[12]) * iw;
    out.y = (e[1] * x + e[5] * y + e[9] * z + e[13]) * iw;
    return true;
  }

  /** Squared distance from the eye to a world point — for LOD and pick ranking. */
  distanceTo2(x: number, y: number, z: number): number {
    const e = this.camera.matrixWorld.elements;
    const dx = x - e[12], dy = y - e[13], dz = z - e[14];
    return dx * dx + dy * dy + dz * dz;
  }

  /**
   * Intersect a picking ray with the horizontal plane `y = planeY`.
   *
   * Writes the hit into `out` and returns true. If the ray is parallel to the
   * plane or points away from it we still write a usable point — the position at
   * the current orbit distance along the ray — and return false, so callers can
   * always issue an order instead of silently dropping the click.
   */
  rayPlaneY(ray: PickRay, planeY: number, out: Vector3): boolean {
    const t = Math.abs(ray.dy) > 1e-7 ? (planeY - ray.oy) / ray.dy : -1;
    if (t > 0 && t < CONFIG.camFar) {
      out.set(ray.ox + ray.dx * t, planeY, ray.oz + ray.dz * t);
      return true;
    }
    const f = this.distance;
    out.set(ray.ox + ray.dx * f, ray.oy + ray.dy * f, ray.oz + ray.dz * f);
    return false;
  }
}
