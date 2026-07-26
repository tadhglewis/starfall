/**
 * ENGINE FX — drive plumes, nozzle cores, ribbon trails and running lights.
 *
 * ---------------------------------------------------------------------------
 * WHY THIS MODULE MATTERS
 * ---------------------------------------------------------------------------
 * Every ship on screen is running its engines every frame, so this is the most
 * -seen effect in the game by an enormous margin. It is also the only thing
 * that communicates *motion* at fleet zoom, where hulls are a few pixels tall:
 * a wing of interceptors reads as a wing because of five cyan needles and their
 * blinking nav lights, not because of the hull mesh.
 *
 * ---------------------------------------------------------------------------
 * WHAT IS DRAWN (three draw calls total, for any ship count)
 * ---------------------------------------------------------------------------
 *  1. NOZZLE CORE — a camera-facing sprite at every `EngineMount`. Not a flat
 *     disc: a tight incandescent core blown out to white, a wide team-coloured
 *     halo and a hardish rim so it reads as a glowing throat rather than a
 *     gradient blob. Size and intensity track `ship.throttle`.
 *  2. PLUME — an instanced tapered cone in a custom shader. Length scales with
 *     throttle, the silhouette wobbles on seeded 3D fbm (per ship, per frame,
 *     never a global sine), mach-diamond shock banding runs down the axis with
 *     growing spacing, and an edge-fresnel term brightens grazing angles so the
 *     hollow shell reads as volume. Additive, double sided.
 *  3. TRAIL — fighters only: a per-ship position ring buffer emitted as a strip
 *     of camera-facing quads, tapering in width and alpha and cooling from the
 *     team engine colour toward black along its length.
 *  4. RUNNING LIGHTS — sprites in the same batch as the nozzle cores: red port,
 *     green starboard, white strobes, each on a per-ship phase taken from
 *     `ship.seed`. Clamped to a minimum angular size so they survive fleet zoom.
 *  5. AFTERBURNER PUFFS — when throttle spikes, a small retinted `fireball`
 *     burst through the shared `ParticleSystem`.
 *
 * ---------------------------------------------------------------------------
 * BUDGETS AND DEGRADATION
 * ---------------------------------------------------------------------------
 * Buffers are allocated once at the ultra ceiling (a few hundred KB in total)
 * and `setQuality` only lowers the working limits, exactly like the particle
 * engine. Beyond the per-frame detail budget, fighters fall back to the nozzle
 * core alone — no plume, no trail, no lights. Which fighters keep their detail
 * is decided by a distance gate driven by a one-pole feedback controller
 * (`detailRange`): if last frame overran the budget the gate closes a little,
 * otherwise it opens. That keeps the nearest — i.e. the most legible — strike
 * craft fully dressed without ever sorting or allocating.
 *
 * Zero allocation in `update`: every vector, colour and cursor is module-scope
 * scratch or a preallocated typed array.
 */

import * as THREE from 'three';
import { CONFIG } from '../core/config';
import {
  GLSL_NOISE,
  type RenderContext,
  type RenderSystem,
  type TextureFactory,
} from '../core/contracts';
import { PALETTES } from '../core/palette';
import { SHIP_SPECS } from '../core/registry';
import {
  ALL_SHIP_CLASSES,
  HullSize,
  SHIP_CLASS_COUNT,
  type QualitySettings,
  type Ship,
} from '../core/types';
import type { World } from '../sim/world';
import { P, type ParticleSystem } from './particles';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/**
 * `Ship.lod` value the fleet renderer writes for hulls drawn as billboard
 * impostors. Those already carry a baked drive dot in the impostor shader, so
 * engine FX skips them entirely. Mirrors `LOD_IMPOSTOR` in render/fleet.ts;
 * duplicated rather than imported to keep this module's dependencies to
 * core/*, sim/world and its declared FX siblings.
 */
const LOD_IMPOSTOR = 3;

/**
 * Radial segments around the plume cone. Kept deliberately low: the shell is
 * additive and wobbling, so faceting is invisible, and this vertex count is
 * multiplied by every drive on screen.
 */
const PLUME_RADIAL = 10;
/** Segments along the plume axis. More rings = smoother turbulent wobble. */
const PLUME_RINGS = 12;

/** Positions kept per fighter trail. */
const TRAIL_POINTS = 14;
/** Seconds between trail samples. TRAIL_POINTS * TRAIL_STEP = trail duration. */
const TRAIL_STEP = 0.021;
/** Trail slots recycled after this long without being touched, seconds. */
const TRAIL_STALE = 0.45;

/** Max running lights described per hull class. */
const LIGHTS_MAX = 5;
/** Floats per light record: x, y, z, kind, size, phase. */
const LIGHT_STRIDE = 6;
/** Light kinds. */
const LIGHT_PORT = 0;
const LIGHT_STARBOARD = 1;
const LIGHT_STROBE = 2;
const LIGHT_BEACON = 3;

/** Floats per engine record: x, y, z, radius, dx, dy, dz. */
const ENGINE_STRIDE = 7;

/** Throttle floor — a parked hull still has hot, idling nozzles. */
const IDLE_THROTTLE = 0.14;
/** Throttle jump within one frame that triggers an afterburner puff. */
const BURNER_TRIGGER = 0.26;
/** Seconds between afterburner puffs on one hull. */
const BURNER_COOLDOWN = 0.55;

/** Sprite instance ceiling (nozzle cores + running lights), per quality preset. */
const SPRITE_LIMIT = [1600, 3200, 5200, 7200];
/** Plume instance ceiling per quality preset. */
const PLUME_LIMIT = [420, 950, 1700, 2400];
/** Simultaneous fighter trails per quality preset. */
const TRAIL_LIMIT = [24, 72, 150, 220];
/** Fighters allowed full detail (plume + lights + trail) per quality preset. */
const DETAIL_BUDGET = [60, 130, 260, 420];

/** Detail gate travel limits, metres. */
const DETAIL_RANGE_MIN = 350;
const DETAIL_RANGE_MAX = 42000;

/** Nav-light colours, linear HDR. Saturated on purpose — they must pop. */
const COL_PORT = [1.9, 0.06, 0.03];
const COL_STARBOARD = [0.05, 1.7, 0.22];
const COL_WHITE = [1.5, 1.42, 1.3];

/** Sprite shape ids consumed by the fragment shader. */
const SHAPE_NOZZLE = 0;
const SHAPE_LIGHT = 1;

/** Minimum on-screen angular radius, radians. ~0.0022 rad is ~3 px at 1080p. */
const MIN_ANGLE_NOZZLE = 0.0016;
const MIN_ANGLE_LIGHT = 0.0022;

// ---------------------------------------------------------------------------
// Shaders — nozzle cores and running lights
// ---------------------------------------------------------------------------

const SPRITE_VERT = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>

// aP  xyz world position                     w radius in metres
// aC  rgb linear colour                      a HDR intensity
// aX  x shape id  y seed 0..1  z min angular radius  w flare amount
attribute vec4 aP;
attribute vec4 aC;
attribute vec4 aX;

varying vec4 vCol;
varying vec2 vUv;
varying float vShape;
varying float vFlare;

void main() {
  vec4 mv = modelViewMatrix * vec4(aP.xyz, 1.0);
  float dist = max(-mv.z, 1e-3);

  // Angular clamp: below a few pixels a drive glow vanishes into sub-pixel
  // noise and a 400-strong wing reads as empty space. Slightly-too-big is the
  // lesser evil, so the sprite never shrinks past aX.z radians.
  float size = max(aP.w, dist * aX.z);

  // Static billboards read as decals; a fixed per-instance roll breaks the
  // pattern across a fleet without costing a per-frame update.
  float ang = aX.y * 6.2831853;
  float cs = cos(ang), sn = sin(ang);
  vec2 c = position.xy;                     // corners are +/-1
  mv.xy += vec2(c.x * cs - c.y * sn, c.x * sn + c.y * cs) * size;

  vUv = c * 0.5 + 0.5;
  vCol = aC;
  vShape = aX.x;
  vFlare = aX.w;

  gl_Position = projectionMatrix * mv;

  #include <logdepthbuf_vertex>
}
`;

const SPRITE_FRAG = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>

varying vec4 vCol;
varying vec2 vUv;
varying float vShape;
varying float vFlare;

void main() {
  #include <logdepthbuf_fragment>

  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  if (r > 1.0) discard;

  vec3 col;
  float a;

  if (vShape < 0.5) {
    // -- nozzle core -------------------------------------------------------
    // Three stacked terms: a blown-out centre, a broad team-coloured bloom and
    // a rim that keeps the throat from dissolving into a soft gradient blob.
    float core = exp(-r * r * 22.0);
    float bloom = exp(-r * r * 3.6) * 0.55;
    float disc = (1.0 - smoothstep(0.58, 0.92, r)) * 0.20;
    a = clamp(core + bloom + disc, 0.0, 1.0);
    // Hard-ish outer edge: a nozzle has a lip, it does not fade to nothing.
    a *= 1.0 - smoothstep(0.80, 1.0, r);
    col = mix(vCol.rgb, vec3(1.0), pow(core, 0.55));
  } else {
    // -- running light -----------------------------------------------------
    float dot_ = exp(-r * r * 110.0);
    float halo = exp(-r * r * 6.5) * 0.30;
    // Faint diffraction cross — sells the light as a point source at distance.
    float sx = max(0.0, 1.0 - abs(p.x) * 9.0) * exp(-abs(p.y) * 16.0);
    float sy = max(0.0, 1.0 - abs(p.y) * 9.0) * exp(-abs(p.x) * 16.0);
    a = clamp(dot_ + halo + (sx + sy) * vFlare * 0.35, 0.0, 1.0);
    a *= 1.0 - smoothstep(0.7, 1.0, r);
    col = mix(vCol.rgb, vec3(1.0), pow(dot_, 0.7) * 0.75);
  }

  if (a < 0.004) discard;

  // The HDR intensity rides in the colour, not the alpha: additive blending
  // uses src.a as a blend FACTOR, which fixed-point targets clamp to 1 — so an
  // intensity of 3 would silently become 1 on an LDR framebuffer.
  gl_FragColor = vec4(col * vCol.a, clamp(a, 0.0, 1.0));

  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Shaders — plume cone
// ---------------------------------------------------------------------------

const PLUME_VERT = /* glsl */ `
#include <common>
${GLSL_NOISE}
#include <logdepthbuf_pars_vertex>

// Base geometry vertex layout: position = (cos(theta), sin(theta), v), where
// v runs 0 at the nozzle throat to 1 at the tip.
// aPos  xyz nozzle world position   w throat radius, metres
// aDir  xyz unit exhaust axis       w plume length, metres
// aCol  rgb linear colour           a HDR intensity
// aMod  x seed  y throttle  z width scale  w wobble amplitude
attribute vec4 aPos;
attribute vec4 aDir;
attribute vec4 aCol;
attribute vec4 aMod;

uniform float uTime;

varying float vV;
varying float vFres;
varying vec3 vColor;
varying float vI;
varying float vSeed;
varying float vThr;

void main() {
  float v = position.z;
  vec3 ax = aDir.xyz;

  // Orthonormal complement of the axis. Choosing the reference by the smallest
  // component of the axis keeps the cross product far from degenerate.
  vec3 ref = (abs(ax.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 t1 = normalize(cross(ref, ax));
  vec3 t2 = cross(ax, t1);

  float c = position.x, s = position.y;
  vec3 radial = t1 * c + t2 * s;

  // Seeded turbulence. The noise is sampled on the ring itself — (cos, sin)
  // rather than atan(), which would put a discontinuity seam down one side of
  // every plume — and scrolled along the axis by time so the wobble travels
  // outward. The per-ship seed offsets the whole field, so no two drives
  // breathe in step; a global sine would make the fleet pulse as one organism.
  // Two octaves only: this runs on every plume vertex of every drive on screen,
  // and the third octave is invisible under the taper.
  float n = sf_fbm(vec3(c * 1.7, s * 1.7, v * 3.2 + uTime * 2.1 + aMod.x * 97.0), 2, 2.1, 0.55);
  float wobble = 1.0 + (n - 0.5) * aMod.w * (0.30 + v * 0.9);

  // Throat neck then a long taper to a point at the tip.
  float prof = pow(max(1.0 - v, 0.0), 0.62) * (0.74 + 0.26 * smoothstep(0.0, 0.14, v));
  float rad = aPos.w * aMod.z * prof * wobble;

  // Whole-plume length flicker — combustion instability, again per ship.
  float len = aDir.w * (0.90 + 0.20 * sf_noise(vec3(aMod.x * 131.0, uTime * 3.4, aMod.x * 7.0)));

  vec3 wp = aPos.xyz + ax * (v * len) + radial * rad;

  // Cone-slope normal: the side normal tilted by the taper angle. Only used for
  // the fresnel term, so an approximation is plenty.
  float slope = (aPos.w * aMod.z) / max(len, 1e-3);
  vec3 nrm = normalize(radial + ax * slope * 0.75);
  vec3 viewDir = normalize(cameraPosition - wp);

  vFres = 1.0 - abs(dot(nrm, viewDir));
  vV = v;
  vColor = aCol.rgb;
  vI = aCol.a;
  vSeed = aMod.x;
  vThr = aMod.y;

  gl_Position = projectionMatrix * modelViewMatrix * vec4(wp, 1.0);

  #include <logdepthbuf_vertex>
}
`;

const PLUME_FRAG = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>

uniform float uBands;

varying float vV;
varying float vFres;
varying vec3 vColor;
varying float vI;
varying float vSeed;
varying float vThr;

void main() {
  #include <logdepthbuf_fragment>

  float v = vV;

  // Axial density: bright at the throat, gone at the tip.
  float axial = pow(max(1.0 - v, 0.0), 1.25);
  float hot = exp(-v * 6.0);

  // Mach diamonds. In a real underexpanded nozzle the shock cells lengthen
  // downstream, so the phase is pow(v, 0.7) rather than linear in v; the cells
  // also weaken with distance, hence the exponential envelope. Seeded so two
  // adjacent drives never show the same banding.
  float phase = pow(v, 0.7) * uBands;
  float band = 0.5 + 0.5 * sin(phase * 6.2831853 + vSeed * 17.0);
  float diamonds = pow(band, 4.0) * exp(-v * 2.6) * vThr;

  // Colour ramp: white-hot throat -> team engine colour -> deep cool tip. The
  // white is kept short and moderate: several plumes overlap at the throat of
  // a capital ship and an additive blend turns an over-white throat into one
  // featureless bloom ball.
  vec3 col = mix(mix(vColor, vec3(1.0), 0.5), vColor, smoothstep(0.0, 0.13, v));
  col = mix(col, vColor * 0.16, smoothstep(0.35, 1.0, v));
  col += vec3(1.0) * diamonds * 0.5;

  // Edge fresnel: a hollow additive shell only reads as volume if grazing
  // angles accumulate more energy than face-on ones.
  float fres = pow(clamp(vFres, 0.0, 1.0), 1.5) * 0.85 + 0.15;

  float a = clamp(axial * fres * (0.70 + 0.95 * diamonds + 0.30 * hot), 0.0, 1.0);
  if (a < 0.004) discard;

  // Intensity rides in the colour — see the note in the sprite shader.
  gl_FragColor = vec4(col * vI, a);

  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Shaders — trail ribbon
// ---------------------------------------------------------------------------

const TRAIL_VERT = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>

// Base geometry vertex layout: position = (side +/-1, t 0..1, 0).
// aA  xyz newer endpoint   w half width there
// aB  xyz older endpoint   w half width there
// aC  rgb colour           a seed
// aF  x alpha at A  y alpha at B  z age at A  w age at B   (age 0..1 along trail)
attribute vec4 aA;
attribute vec4 aB;
attribute vec4 aC;
attribute vec4 aF;

varying vec3 vColor;
varying float vAlpha;
varying float vAge;
varying float vSide;

void main() {
  float t = position.y;
  vec3 wp = mix(aA.xyz, aB.xyz, t);
  float w = mix(aA.w, aB.w, t);

  vec3 seg = aB.xyz - aA.xyz;
  vec3 toCam = cameraPosition - wp;
  vec3 side = cross(seg, toCam);
  float l = length(side);
  // A degenerate segment (ship at rest, or the freshly advanced head) collapses
  // to zero width instead of producing NaNs from normalising a null vector.
  side = (l > 1e-6) ? side / l : vec3(0.0);

  wp += side * (w * position.x);

  vColor = aC.rgb;
  vAlpha = mix(aF.x, aF.y, t);
  vAge = mix(aF.z, aF.w, t);
  vSide = position.x;

  gl_Position = projectionMatrix * modelViewMatrix * vec4(wp, 1.0);

  #include <logdepthbuf_vertex>
}
`;

const TRAIL_FRAG = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>

varying vec3 vColor;
varying float vAlpha;
varying float vAge;
varying float vSide;

void main() {
  #include <logdepthbuf_fragment>

  // Soft across the ribbon so the quad edges never show as hard lines.
  float across = 1.0 - vSide * vSide;
  float a = vAlpha * across * across;
  if (a < 0.004) discard;

  // Ionised wake cools as it is left behind.
  vec3 col = mix(vColor, vColor * 0.08, vAge);

  gl_FragColor = vec4(col, a);

  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Module-scope scratch — nothing below allocates per frame.
// ---------------------------------------------------------------------------

/** Ship basis, world space: right / up / forward. */
let _rx = 0, _ry = 0, _rz = 0;
let _ux = 0, _uy = 0, _uz = 0;
let _fx = 0, _fy = 0, _fz = 1;
/** Transformed mount position and direction. */
let _wx = 0, _wy = 0, _wz = 0;
let _dx = 0, _dy = 0, _dz = 0;

/**
 * Rebuild the world basis of `s` into the module scratch.
 * Convention (core/registry.ts): right = up x forward, hull faces +Z.
 * `Ship.up` already carries the bank roll, so no extra roll is applied.
 */
function shipBasis(s: Ship): void {
  _fx = s.fwd.x; _fy = s.fwd.y; _fz = s.fwd.z;
  _ux = s.up.x; _uy = s.up.y; _uz = s.up.z;
  _rx = _uy * _fz - _uz * _fy;
  _ry = _uz * _fx - _ux * _fz;
  _rz = _ux * _fy - _uy * _fx;
  // Math.sqrt rather than Math.hypot: this runs per ship per frame and hypot's
  // overflow-safe path is an order of magnitude slower for no benefit here.
  const rl = Math.sqrt(_rx * _rx + _ry * _ry + _rz * _rz);
  if (rl > 1e-6) {
    const k = 1 / rl;
    _rx *= k; _ry *= k; _rz *= k;
  } else {
    // Degenerate up/forward pair: fall back to a stable arbitrary right vector.
    _rx = 1; _ry = 0; _rz = 0;
  }
  // Re-orthogonalise up so a drifting `Ship.up` cannot shear the mounts.
  _ux = _fy * _rz - _fz * _ry;
  _uy = _fz * _rx - _fx * _rz;
  _uz = _fx * _ry - _fy * _rx;
}

/** Transform a local-space point through the current basis into `_wx.._wz`. */
function localPoint(s: Ship, x: number, y: number, z: number): void {
  _wx = s.pos.x + _rx * x + _ux * y + _fx * z;
  _wy = s.pos.y + _ry * x + _uy * y + _fy * z;
  _wz = s.pos.z + _rz * x + _uz * y + _fz * z;
}

/** Transform a local-space direction through the current basis into `_dx.._dz`. */
function localDir(x: number, y: number, z: number): void {
  _dx = _rx * x + _ux * y + _fx * z;
  _dy = _ry * x + _uy * y + _fy * z;
  _dz = _rz * x + _uz * y + _fz * z;
  const l = Math.sqrt(_dx * _dx + _dy * _dy + _dz * _dz);
  if (l > 1e-6) {
    const k = 1 / l;
    _dx *= k; _dy *= k; _dz *= k;
  } else {
    _dx = 0; _dy = 0; _dz = -1;
  }
}

/** Upload the used prefix of an instanced attribute. */
function flush(attr: THREE.InstancedBufferAttribute, count: number): void {
  attr.clearUpdateRanges();
  attr.addUpdateRange(0, count * attr.itemSize);
  attr.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// EngineFx
// ---------------------------------------------------------------------------

/**
 * Drive plumes, nozzle glows, fighter trails and running lights for the whole
 * fleet, in three instanced draw calls.
 *
 * Runs after the fleet renderer each frame: it relies on `Ship.visible` and
 * `Ship.lod` having been written for this frame by `FleetRenderer.update`.
 *
 * ```ts
 * const engineFx = new EngineFx(scene, particles, textures, quality);
 * // per frame, after fleet.update(ctx, world):
 * engineFx.update(ctx, world);
 * ```
 */
export class EngineFx implements RenderSystem {
  private readonly scene: THREE.Scene;
  private readonly particles: ParticleSystem;
  private quality: QualitySettings;

  // -- sprites (nozzle cores + running lights) ------------------------------
  private readonly spriteGeo: THREE.InstancedBufferGeometry;
  private readonly spriteMat: THREE.ShaderMaterial;
  private readonly spriteMesh: THREE.Mesh;
  private readonly sP: Float32Array;
  private readonly sC: Float32Array;
  private readonly sX: Float32Array;
  private readonly saP: THREE.InstancedBufferAttribute;
  private readonly saC: THREE.InstancedBufferAttribute;
  private readonly saX: THREE.InstancedBufferAttribute;
  private readonly spriteCap: number;
  private spriteLimit: number;
  private spriteCount = 0;

  // -- plumes ---------------------------------------------------------------
  private readonly plumeGeo: THREE.InstancedBufferGeometry;
  private readonly plumeMat: THREE.ShaderMaterial;
  private readonly plumeMesh: THREE.Mesh;
  private readonly pPos: Float32Array;
  private readonly pDir: Float32Array;
  private readonly pCol: Float32Array;
  private readonly pMod: Float32Array;
  private readonly paPos: THREE.InstancedBufferAttribute;
  private readonly paDir: THREE.InstancedBufferAttribute;
  private readonly paCol: THREE.InstancedBufferAttribute;
  private readonly paMod: THREE.InstancedBufferAttribute;
  private readonly plumeCap: number;
  private plumeLimit: number;
  private plumeCount = 0;

  // -- trails ---------------------------------------------------------------
  private readonly trailGeo: THREE.InstancedBufferGeometry;
  private readonly trailMat: THREE.ShaderMaterial;
  private readonly trailMesh: THREE.Mesh;
  private readonly tA: Float32Array;
  private readonly tB: Float32Array;
  private readonly tC: Float32Array;
  private readonly tF: Float32Array;
  private readonly taA: THREE.InstancedBufferAttribute;
  private readonly taB: THREE.InstancedBufferAttribute;
  private readonly taC: THREE.InstancedBufferAttribute;
  private readonly taF: THREE.InstancedBufferAttribute;
  private readonly segCap: number;
  private segCount = 0;

  /** Trail ring buffers: `trailPos[slot][point] = xyz`, newest at `trailHead`. */
  private readonly trailPos: Float32Array;
  private readonly trailHead: Int32Array;
  private readonly trailCount: Int32Array;
  private readonly trailTimer: Float32Array;
  private readonly trailSeed: Float32Array;
  private readonly trailShip: Int32Array;
  private readonly trailSeen: Float32Array;
  /** shipId -> trail slot, -1 when the ship has none. */
  private readonly shipTrail: Int32Array;
  private readonly trailFree: Int32Array;
  private trailFreeCount: number;
  private readonly trailCap: number;
  private trailLimit: number;

  // -- per-class constant tables, hoisted out of the frame loop -------------
  private readonly clsEngineCount = new Int32Array(SHIP_CLASS_COUNT);
  private readonly clsEngine: Float32Array;
  /** Row stride of `clsEngine` in engine records — the busiest hull's count. */
  private readonly maxEngines: number;
  private readonly clsLightCount = new Int32Array(SHIP_CLASS_COUNT);
  private readonly clsLight = new Float32Array(SHIP_CLASS_COUNT * LIGHTS_MAX * LIGHT_STRIDE);
  private readonly clsRadius = new Float32Array(SHIP_CLASS_COUNT);
  private readonly clsLength = new Float32Array(SHIP_CLASS_COUNT);
  private readonly clsSpeed = new Float32Array(SHIP_CLASS_COUNT);
  /** 1 for hull sizes that leave a ribbon trail (fighters only). */
  private readonly clsTrail = new Uint8Array(SHIP_CLASS_COUNT);
  /** 1 for hull sizes that are subject to the fighter detail gate. */
  private readonly clsGated = new Uint8Array(SHIP_CLASS_COUNT);

  // -- per-ship state -------------------------------------------------------
  private readonly prevThrottle = new Float32Array(CONFIG.maxShips);
  private readonly burnerCool = new Float32Array(CONFIG.maxShips);

  // -- detail gate ----------------------------------------------------------
  /** Distance inside which a fighter keeps plume + lights + trail, metres. */
  private detailRange = 6000;
  private detailBudget: number;
  private detailCount = 0;

  /**
   * @param scene     where the three FX meshes are parented
   * @param particles shared particle engine, used for afterburner puffs
   * @param textures  shared procedural texture factory (kept for parity with the
   *                  other FX systems; all falloffs here are analytic so the
   *                  plume ramp cannot drift out of sync with the shaders)
   * @param quality   working limits; buffers are always allocated at the ultra
   *                  ceiling so a later quality raise needs no reallocation
   */
  constructor(
    scene: THREE.Scene,
    particles: ParticleSystem,
    textures: TextureFactory,
    quality: QualitySettings,
  ) {
    void textures;
    this.scene = scene;
    this.particles = particles;
    this.quality = quality;

    // -- per-class tables ---------------------------------------------------
    let maxEngines = 1;
    for (const cls of ALL_SHIP_CLASSES) {
      const n = SHIP_SPECS[cls].engines.length;
      if (n > maxEngines) maxEngines = n;
    }
    this.maxEngines = maxEngines;
    this.clsEngine = new Float32Array(SHIP_CLASS_COUNT * maxEngines * ENGINE_STRIDE);
    this.buildClassTables(maxEngines);

    // -- capacities ---------------------------------------------------------
    const top = SPRITE_LIMIT.length - 1;
    this.spriteCap = SPRITE_LIMIT[top];
    this.plumeCap = PLUME_LIMIT[top];
    this.trailCap = TRAIL_LIMIT[top];
    this.segCap = this.trailCap * (TRAIL_POINTS - 1);

    const preset = Math.max(0, Math.min(top, quality.preset | 0));
    this.spriteLimit = SPRITE_LIMIT[preset];
    this.plumeLimit = PLUME_LIMIT[preset];
    this.trailLimit = TRAIL_LIMIT[preset];
    this.detailBudget = DETAIL_BUDGET[preset];

    // -- sprite batch -------------------------------------------------------
    this.sP = new Float32Array(this.spriteCap * 4);
    this.sC = new Float32Array(this.spriteCap * 4);
    this.sX = new Float32Array(this.spriteCap * 4);
    this.spriteMat = new THREE.ShaderMaterial({
      uniforms: {},
      vertexShader: SPRITE_VERT,
      fragmentShader: SPRITE_FRAG,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.spriteMat.name = 'fx.engines.sprites';
    this.spriteGeo = new THREE.InstancedBufferGeometry();
    this.spriteGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0,
    ]), 3));
    this.spriteGeo.setIndex([0, 1, 2, 0, 2, 3]);
    this.saP = mkAttr(this.sP);
    this.saC = mkAttr(this.sC);
    this.saX = mkAttr(this.sX);
    this.spriteGeo.setAttribute('aP', this.saP);
    this.spriteGeo.setAttribute('aC', this.saC);
    this.spriteGeo.setAttribute('aX', this.saX);
    this.spriteGeo.instanceCount = 0;
    this.spriteGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);
    this.spriteMesh = mkMesh(this.spriteGeo, this.spriteMat, 'fx.engines.sprites', 17);

    // -- plume batch --------------------------------------------------------
    this.pPos = new Float32Array(this.plumeCap * 4);
    this.pDir = new Float32Array(this.plumeCap * 4);
    this.pCol = new Float32Array(this.plumeCap * 4);
    this.pMod = new Float32Array(this.plumeCap * 4);
    this.plumeMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uBands: { value: 4.2 },
      },
      vertexShader: PLUME_VERT,
      fragmentShader: PLUME_FRAG,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.plumeMat.name = 'fx.engines.plume';
    this.plumeGeo = buildConeGeometry();
    this.paPos = mkAttr(this.pPos);
    this.paDir = mkAttr(this.pDir);
    this.paCol = mkAttr(this.pCol);
    this.paMod = mkAttr(this.pMod);
    this.plumeGeo.setAttribute('aPos', this.paPos);
    this.plumeGeo.setAttribute('aDir', this.paDir);
    this.plumeGeo.setAttribute('aCol', this.paCol);
    this.plumeGeo.setAttribute('aMod', this.paMod);
    this.plumeGeo.instanceCount = 0;
    this.plumeMesh = mkMesh(this.plumeGeo, this.plumeMat, 'fx.engines.plume', 16);

    // -- trail batch --------------------------------------------------------
    this.tA = new Float32Array(this.segCap * 4);
    this.tB = new Float32Array(this.segCap * 4);
    this.tC = new Float32Array(this.segCap * 4);
    this.tF = new Float32Array(this.segCap * 4);
    this.trailMat = new THREE.ShaderMaterial({
      uniforms: {},
      vertexShader: TRAIL_VERT,
      fragmentShader: TRAIL_FRAG,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    this.trailMat.name = 'fx.engines.trail';
    this.trailGeo = new THREE.InstancedBufferGeometry();
    this.trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      -1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0,
    ]), 3));
    this.trailGeo.setIndex([0, 1, 2, 0, 2, 3]);
    this.taA = mkAttr(this.tA);
    this.taB = mkAttr(this.tB);
    this.taC = mkAttr(this.tC);
    this.taF = mkAttr(this.tF);
    this.trailGeo.setAttribute('aA', this.taA);
    this.trailGeo.setAttribute('aB', this.taB);
    this.trailGeo.setAttribute('aC', this.taC);
    this.trailGeo.setAttribute('aF', this.taF);
    this.trailGeo.instanceCount = 0;
    this.trailGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);
    this.trailMesh = mkMesh(this.trailGeo, this.trailMat, 'fx.engines.trail', 15);

    // -- trail bookkeeping --------------------------------------------------
    this.trailPos = new Float32Array(this.trailCap * TRAIL_POINTS * 3);
    this.trailHead = new Int32Array(this.trailCap);
    this.trailCount = new Int32Array(this.trailCap);
    this.trailTimer = new Float32Array(this.trailCap);
    this.trailSeed = new Float32Array(this.trailCap);
    this.trailShip = new Int32Array(this.trailCap).fill(-1);
    this.trailSeen = new Float32Array(this.trailCap).fill(-1e6);
    this.shipTrail = new Int32Array(CONFIG.maxShips).fill(-1);
    this.trailFree = new Int32Array(this.trailCap);
    for (let i = 0; i < this.trailCap; i++) this.trailFree[i] = this.trailCap - 1 - i;
    this.trailFreeCount = this.trailCap;

    scene.add(this.trailMesh);
    scene.add(this.plumeMesh);
    scene.add(this.spriteMesh);
  }

  // -------------------------------------------------------------------------
  // Class tables
  // -------------------------------------------------------------------------

  /**
   * Flatten `SHIP_SPECS` into typed arrays and synthesise running-light
   * placements. Lights are not in the ship data table, so they are derived from
   * the hull's mount envelope: the outermost engine/hardpoint gives a decent
   * half-width, clamped against the bounding radius so a wide-mounted fighter
   * does not end up with lights floating off its wingtips.
   */
  private buildClassTables(maxEngines: number): void {
    for (const cls of ALL_SHIP_CLASSES) {
      const sp = SHIP_SPECS[cls];
      const c = cls as number;
      this.clsRadius[c] = sp.radius;
      this.clsLength[c] = sp.length;
      this.clsSpeed[c] = sp.speed;
      this.clsTrail[c] = sp.size === HullSize.Fighter ? 1 : 0;
      this.clsGated[c] = sp.size === HullSize.Fighter ? 1 : 0;

      // -- engines ---------------------------------------------------------
      const n = Math.min(sp.engines.length, maxEngines);
      this.clsEngineCount[c] = n;
      for (let i = 0; i < n; i++) {
        const e = sp.engines[i];
        const o = (c * maxEngines + i) * ENGINE_STRIDE;
        this.clsEngine[o] = e.pos[0];
        this.clsEngine[o + 1] = e.pos[1];
        this.clsEngine[o + 2] = e.pos[2];
        this.clsEngine[o + 3] = e.radius;
        const d = e.dir ?? [0, 0, -1];
        this.clsEngine[o + 4] = d[0];
        this.clsEngine[o + 5] = d[1];
        this.clsEngine[o + 6] = d[2];
      }

      // -- mount envelope --------------------------------------------------
      let mx = 0;
      let my = 0;
      for (const e of sp.engines) {
        if (Math.abs(e.pos[0]) > mx) mx = Math.abs(e.pos[0]);
        if (Math.abs(e.pos[1]) > my) my = Math.abs(e.pos[1]);
      }
      for (const h of sp.hardpoints) {
        if (Math.abs(h.pos[0]) > mx) mx = Math.abs(h.pos[0]);
        if (Math.abs(h.pos[1]) > my) my = Math.abs(h.pos[1]);
      }
      const halfW = Math.min(sp.radius * 0.55, Math.max(mx * 1.45, sp.radius * 0.28));
      const dorsal = Math.min(sp.radius * 0.45, Math.max(my * 1.25, sp.radius * 0.16));
      const len = sp.length;
      const lightSize = Math.min(9, Math.max(0.22, sp.radius * 0.055));

      // -- lights ----------------------------------------------------------
      let li = 0;
      const put = (x: number, y: number, z: number, kind: number, phase: number): void => {
        if (li >= LIGHTS_MAX) return;
        const o = (c * LIGHTS_MAX + li) * LIGHT_STRIDE;
        this.clsLight[o] = x;
        this.clsLight[o + 1] = y;
        this.clsLight[o + 2] = z;
        this.clsLight[o + 3] = kind;
        this.clsLight[o + 4] = lightSize;
        this.clsLight[o + 5] = phase;
        li++;
      };
      put(-halfW, 0, len * 0.05, LIGHT_PORT, 0);
      put(halfW, 0, len * 0.05, LIGHT_STARBOARD, 0);
      put(0, dorsal, -len * 0.16, LIGHT_STROBE, 0);
      if (sp.size === HullSize.Frigate || sp.size === HullSize.Capital
        || sp.size === HullSize.SuperCapital) {
        // Big hulls read as big partly because their lights are spread out.
        put(0, dorsal * 0.7, len * 0.42, LIGHT_BEACON, 0.37);
        put(0, -dorsal * 0.8, -len * 0.38, LIGHT_STROBE, 0.5);
      }
      this.clsLightCount[c] = li;
    }
  }

  // -------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------

  /**
   * Rebuild every engine effect for this frame.
   *
   * Must run after `FleetRenderer.update`, which is what writes `Ship.visible`
   * and `Ship.lod`.
   */
  update(ctx: RenderContext, world: World): void {
    const time = ctx.time;
    const dt = ctx.dt > 0 ? (ctx.dt < 0.1 ? ctx.dt : 0.1) : 0;

    const cm = ctx.camera.matrixWorld.elements;
    const camX = cm[12];
    const camY = cm[13];
    const camZ = cm[14];

    this.spriteCount = 0;
    this.plumeCount = 0;
    this.segCount = 0;
    this.detailCount = 0;

    this.releaseStaleTrails(time);

    const maxEngines = this.maxEngines;
    const gate2 = this.detailRange * this.detailRange;
    const pool = world.ships;

    for (let i = 0; i < pool.count; i++) {
      const s = pool.items[i];
      if (!s.alive || !s.visible || s.dockedIn >= 0) continue;
      // Impostor-range hulls already carry a drive dot in the fleet shader.
      if (s.lod >= LOD_IMPOSTOR) continue;

      const c = s.cls as number;
      const dxc = s.pos.x - camX;
      const dyc = s.pos.y - camY;
      const dzc = s.pos.z - camZ;
      const dist2 = dxc * dxc + dyc * dyc + dzc * dzc;

      // -- detail gate ------------------------------------------------------
      let detail = true;
      if (this.clsGated[c] === 1) {
        detail = dist2 < gate2 && this.detailCount < this.detailBudget;
        if (detail) this.detailCount++;
      }

      shipBasis(s);

      const pal = PALETTES[s.team];
      const er = pal.engine.r;
      const eg = pal.engine.g;
      const eb = pal.engine.b;

      // Throttle never reaches zero: an idling drive still glows.
      const raw = s.throttle < 0 ? 0 : s.throttle > 1 ? 1 : s.throttle;
      const thr = IDLE_THROTTLE + (1 - IDLE_THROTTLE) * raw;

      // -- nozzles ----------------------------------------------------------
      const nEng = this.clsEngineCount[c];
      const base = c * maxEngines * ENGINE_STRIDE;
      for (let e = 0; e < nEng; e++) {
        const o = base + e * ENGINE_STRIDE;
        const nr = this.clsEngine[o + 3];
        localDir(this.clsEngine[o + 4], this.clsEngine[o + 5], this.clsEngine[o + 6]);
        const ax = _dx, ay = _dy, az = _dz;
        localPoint(s, this.clsEngine[o], this.clsEngine[o + 1], this.clsEngine[o + 2]);
        // Nudge the glow out of the hull so the nozzle lip cannot z-clip it.
        const push = nr * 0.35;
        const gx = _wx + ax * push;
        const gy = _wy + ay * push;
        const gz = _wz + az * push;

        // The core is the incandescent throat itself, not a lens flare: keeping
        // it close to the real nozzle radius is what stops a fighter reading as
        // two headlights once bloom gets hold of it.
        this.pushSprite(
          gx, gy, gz,
          nr * (0.72 + 0.5 * raw),
          er, eg, eb,
          0.35 + 1.55 * thr,
          SHAPE_NOZZLE, s.seed, MIN_ANGLE_NOZZLE, 0,
        );

        if (detail) {
          this.pushPlume(
            gx, gy, gz, nr,
            ax, ay, az,
            nr * (2.4 + 13.0 * Math.pow(raw, 0.9)),
            er, eg, eb,
            0.42 + 0.95 * thr,
            s.seed, thr,
          );
        }
      }

      if (!detail) {
        this.prevThrottle[s.id] = raw;
        if (this.burnerCool[s.id] > 0) this.burnerCool[s.id] -= dt;
        continue;
      }

      // -- running lights ---------------------------------------------------
      this.pushLights(s, c, time);

      // -- trail ------------------------------------------------------------
      if (this.clsTrail[c] === 1) this.updateTrail(s, c, time, dt, er, eg, eb);
      else if (this.shipTrail[s.id] >= 0) this.releaseTrail(this.shipTrail[s.id]);

      // -- afterburner ------------------------------------------------------
      const prev = this.prevThrottle[s.id];
      let cool = this.burnerCool[s.id];
      if (cool > 0) cool -= dt;
      if (raw - prev > BURNER_TRIGGER && cool <= 0) {
        this.burnerPuff(s, c, maxEngines, er, eg, eb);
        cool = BURNER_COOLDOWN;
      }
      this.burnerCool[s.id] = cool;
      this.prevThrottle[s.id] = raw;
    }

    this.tuneDetailRange();
    this.upload(time);
  }

  // -------------------------------------------------------------------------
  // Emission helpers
  // -------------------------------------------------------------------------

  /** Append one billboard sprite. Silently drops past the working limit. */
  private pushSprite(
    x: number, y: number, z: number, radius: number,
    r: number, g: number, b: number, intensity: number,
    shape: number, seed: number, minAngle: number, flare: number,
  ): void {
    const i = this.spriteCount;
    if (i >= this.spriteLimit) return;
    this.spriteCount = i + 1;
    const o = i * 4;
    this.sP[o] = x; this.sP[o + 1] = y; this.sP[o + 2] = z; this.sP[o + 3] = radius;
    this.sC[o] = r; this.sC[o + 1] = g; this.sC[o + 2] = b; this.sC[o + 3] = intensity;
    this.sX[o] = shape; this.sX[o + 1] = seed; this.sX[o + 2] = minAngle; this.sX[o + 3] = flare;
  }

  /** Append one plume cone. Silently drops past the working limit. */
  private pushPlume(
    x: number, y: number, z: number, throat: number,
    ax: number, ay: number, az: number, length: number,
    r: number, g: number, b: number, intensity: number,
    seed: number, throttle: number,
  ): void {
    const i = this.plumeCount;
    if (i >= this.plumeLimit) return;
    this.plumeCount = i + 1;
    const o = i * 4;
    this.pPos[o] = x; this.pPos[o + 1] = y; this.pPos[o + 2] = z; this.pPos[o + 3] = throat;
    this.pDir[o] = ax; this.pDir[o + 1] = ay; this.pDir[o + 2] = az; this.pDir[o + 3] = length;
    this.pCol[o] = r; this.pCol[o + 1] = g; this.pCol[o + 2] = b; this.pCol[o + 3] = intensity;
    this.pMod[o] = seed;
    this.pMod[o + 1] = throttle;
    // Slightly fatter throat at high throttle, and more wobble when cold.
    this.pMod[o + 2] = 0.92 + 0.18 * throttle;
    this.pMod[o + 3] = 0.30 + 0.22 * (1 - throttle);
  }

  /**
   * Emit the running lights of one ship.
   *
   * Nav lights (red port / green starboard) breathe gently; strobes fire a
   * sharp decaying flash roughly once a second. The phase comes from
   * `ship.seed`, so a formation twinkles asynchronously the way real running
   * lights do — a global sine would make the whole fleet blink in lockstep and
   * instantly read as a shader trick.
   */
  private pushLights(s: Ship, c: number, time: number): void {
    const n = this.clsLightCount[c];
    const seed = s.seed;
    for (let l = 0; l < n; l++) {
      const o = (c * LIGHTS_MAX + l) * LIGHT_STRIDE;
      const kind = this.clsLight[o + 3];
      const size = this.clsLight[o + 4];
      const phase = seed + this.clsLight[o + 5];

      let r: number;
      let g: number;
      let b: number;
      let inten: number;
      let flare = 1;

      if (kind === LIGHT_PORT || kind === LIGHT_STARBOARD) {
        const col = kind === LIGHT_PORT ? COL_PORT : COL_STARBOARD;
        r = col[0]; g = col[1]; b = col[2];
        inten = 0.78 + 0.22 * Math.sin((time * 2.1 + phase * 6.283) % 6.283);
        flare = 0.55;
      } else if (kind === LIGHT_STROBE) {
        r = COL_WHITE[0]; g = COL_WHITE[1]; b = COL_WHITE[2];
        // Sawtooth phase -> exponential decay = a hard flash with a short tail.
        const p = (time * 0.92 + phase) % 1;
        inten = 0.05 + 2.2 * Math.exp(-p * 26);
      } else {
        r = COL_WHITE[0]; g = COL_WHITE[1]; b = COL_WHITE[2];
        inten = 0.5 + 0.3 * Math.sin((time * 1.3 + phase * 6.283) % 6.283);
        flare = 0.4;
      }

      localPoint(s, this.clsLight[o], this.clsLight[o + 1], this.clsLight[o + 2]);
      this.pushSprite(
        _wx, _wy, _wz, size,
        r, g, b, inten,
        SHAPE_LIGHT, seed + l * 0.137, MIN_ANGLE_LIGHT, flare,
      );
    }
  }

  /** Afterburner puff at the ship's nozzles, retinted to the drive colour. */
  private burnerPuff(
    s: Ship, c: number, maxEngines: number,
    r: number, g: number, b: number,
  ): void {
    const nEng = this.clsEngineCount[c];
    const base = c * maxEngines * ENGINE_STRIDE;
    // At most two puffs per event; a six-engine capital does not need six.
    const emit = nEng < 2 ? nEng : 2;
    for (let e = 0; e < emit; e++) {
      const o = base + e * ENGINE_STRIDE;
      const nr = this.clsEngine[o + 3];
      localDir(this.clsEngine[o + 4], this.clsEngine[o + 5], this.clsEngine[o + 6]);
      localPoint(s, this.clsEngine[o], this.clsEngine[o + 1], this.clsEngine[o + 2]);
      // `burst` reads P.vx/vy/vz as the aim axis for directional presets; set it
      // even for the spherical `fireball` so a preset swap stays correct.
      P.vx = _dx; P.vy = _dy; P.vz = _dz;
      this.particles.burst(
        _wx + _dx * nr, _wy + _dy * nr, _wz + _dz * nr,
        5, 'fireball', nr * 1.5, r, g, b,
      );
    }
  }

  // -------------------------------------------------------------------------
  // Trails
  // -------------------------------------------------------------------------

  /** Hand back trail slots whose ship stopped reporting (died, docked, culled). */
  private releaseStaleTrails(time: number): void {
    for (let slot = 0; slot < this.trailCap; slot++) {
      if (this.trailShip[slot] < 0) continue;
      if (time - this.trailSeen[slot] > TRAIL_STALE) this.releaseTrail(slot);
    }
  }

  /** Return `slot` to the free list and unbind it from its ship. */
  private releaseTrail(slot: number): void {
    const id = this.trailShip[slot];
    if (id >= 0 && id < this.shipTrail.length && this.shipTrail[id] === slot) {
      this.shipTrail[id] = -1;
    }
    this.trailShip[slot] = -1;
    this.trailCount[slot] = 0;
    this.trailHead[slot] = 0;
    if (this.trailFreeCount < this.trailCap) this.trailFree[this.trailFreeCount++] = slot;
  }

  /**
   * Advance one fighter's position ring buffer and emit its ribbon segments.
   *
   * The newest point tracks the ship every frame so the ribbon stays welded to
   * the hull; a new point is frozen off every `TRAIL_STEP`. Segment 0 is the
   * freshest, `count-2` the oldest.
   */
  private updateTrail(
    s: Ship, c: number, time: number, dt: number,
    r: number, g: number, b: number,
  ): void {
    const vx = s.vel.x, vy = s.vel.y, vz = s.vel.z;
    const speed = Math.sqrt(vx * vx + vy * vy + vz * vz);
    const cruise = this.clsSpeed[c];
    const fast = cruise > 1 ? speed / cruise : 0;

    let slot = this.shipTrail[s.id];

    if (fast < 0.3) {
      // Too slow to leave a wake: drop the history so it does not snap back
      // into existence stale when the ship accelerates again.
      if (slot >= 0) this.releaseTrail(slot);
      return;
    }

    if (slot < 0) {
      if (this.trailFreeCount === 0) return;
      slot = this.trailFree[--this.trailFreeCount];
      if (slot >= this.trailLimit) {
        // Slot outside the current working limit — put it back, no trail.
        this.trailFree[this.trailFreeCount++] = slot;
        return;
      }
      this.shipTrail[s.id] = slot;
      this.trailShip[slot] = s.id;
      this.trailCount[slot] = 0;
      this.trailHead[slot] = 0;
      this.trailTimer[slot] = 0;
      this.trailSeed[slot] = s.seed;
    } else if (this.trailSeed[slot] !== Math.fround(s.seed)) {
      // The entity pool recycled this ship id into a different hull — drop the
      // history so the new ship does not inherit a wake from the old one.
      // NB: `trailSeed` is a Float32Array, so the stored value is the float32
      // rounding of `s.seed`; comparing against the raw double would report a
      // mismatch every single frame and the trail would never grow past one
      // point.
      this.trailCount[slot] = 0;
      this.trailHead[slot] = 0;
      this.trailTimer[slot] = 0;
      this.trailSeed[slot] = s.seed;
    }
    this.trailSeen[slot] = time;

    // Anchor the ribbon just aft of the hull, on the ship's own axis.
    const aft = this.clsLength[c] * 0.46;
    const ax = s.pos.x - _fx * aft;
    const ay = s.pos.y - _fy * aft;
    const az = s.pos.z - _fz * aft;

    const ringBase = slot * TRAIL_POINTS * 3;
    let head = this.trailHead[slot];
    let count = this.trailCount[slot];

    // The head sample tracks the hull every frame so the ribbon stays welded on.
    writePoint(this.trailPos, ringBase, head, ax, ay, az);
    if (count === 0) count = 1;

    // Freeze a sample off every TRAIL_STEP. Bounded so a long frame hitch
    // cannot spin here.
    let t = this.trailTimer[slot] + dt;
    let steps = 0;
    while (t >= TRAIL_STEP && steps < 3) {
      t -= TRAIL_STEP;
      steps++;
      head = head + 1 >= TRAIL_POINTS ? 0 : head + 1;
      writePoint(this.trailPos, ringBase, head, ax, ay, az);
      if (count < TRAIL_POINTS) count++;
    }
    this.trailTimer[slot] = t;
    this.trailHead[slot] = head;
    this.trailCount[slot] = count;

    if (count < 2) return;

    // -- emit segments ------------------------------------------------------
    // A wake is a wisp, not a searchlight: kept narrow and dim on purpose, so
    // fifty of them cross-fading over each other still read as fifty fighters
    // rather than a sheet of white.
    const w0 = this.clsRadius[c] * 0.10;
    const strength = 0.34 * Math.min(1, (fast - 0.3) / 0.5) * (0.35 + 0.65 * s.throttle);
    const inv = 1 / (count - 1);

    for (let k = 0; k < count - 1; k++) {
      const i = this.segCount;
      if (i >= this.segCap) break;

      // Walk backwards from the head: k = 0 is the freshest sample. The double
      // modulo keeps the index positive for negative `head - k`.
      const ia = (((head - k) % TRAIL_POINTS) + TRAIL_POINTS) % TRAIL_POINTS;
      const ib = (((head - k - 1) % TRAIL_POINTS) + TRAIL_POINTS) % TRAIL_POINTS;
      const pa = ringBase + ia * 3;
      const pb = ringBase + ib * 3;

      const ageA = k * inv;
      const ageB = (k + 1) * inv;
      // Width and alpha both taper, but alpha faster — a wake thins before it
      // narrows, otherwise the tail reads as a solid ribbon that stops dead.
      const wA = w0 * (1 - ageA) * (1 - ageA * 0.35);
      const wB = w0 * (1 - ageB) * (1 - ageB * 0.35);
      const aA = strength * (1 - ageA) * (1 - ageA) * (1 - ageA);
      const aB = strength * (1 - ageB) * (1 - ageB) * (1 - ageB);

      this.segCount = i + 1;
      const o = i * 4;
      this.tA[o] = this.trailPos[pa];
      this.tA[o + 1] = this.trailPos[pa + 1];
      this.tA[o + 2] = this.trailPos[pa + 2];
      this.tA[o + 3] = wA;
      this.tB[o] = this.trailPos[pb];
      this.tB[o + 1] = this.trailPos[pb + 1];
      this.tB[o + 2] = this.trailPos[pb + 2];
      this.tB[o + 3] = wB;
      this.tC[o] = r; this.tC[o + 1] = g; this.tC[o + 2] = b; this.tC[o + 3] = s.seed;
      this.tF[o] = aA; this.tF[o + 1] = aB; this.tF[o + 2] = ageA; this.tF[o + 3] = ageB;
    }
  }

  // -------------------------------------------------------------------------
  // Budget + upload
  // -------------------------------------------------------------------------

  /**
   * One-pole controller on the fighter detail gate. Overrun closes the gate
   * quickly, headroom opens it slowly — fast attack, slow release, so a passing
   * capital ship cannot make the whole fleet's plumes strobe on and off.
   */
  private tuneDetailRange(): void {
    const budget = this.detailBudget;
    if (this.detailCount >= budget) this.detailRange *= 0.90;
    else if (this.detailCount < budget * 0.82) this.detailRange *= 1.05;
    if (this.detailRange < DETAIL_RANGE_MIN) this.detailRange = DETAIL_RANGE_MIN;
    else if (this.detailRange > DETAIL_RANGE_MAX) this.detailRange = DETAIL_RANGE_MAX;
  }

  /** Push the used prefix of every instance buffer and set the draw counts. */
  private upload(time: number): void {
    const sn = this.spriteCount;
    this.spriteGeo.instanceCount = sn;
    this.spriteMesh.visible = sn > 0;
    if (sn > 0) {
      flush(this.saP, sn);
      flush(this.saC, sn);
      flush(this.saX, sn);
    }

    const pn = this.plumeCount;
    this.plumeGeo.instanceCount = pn;
    this.plumeMesh.visible = pn > 0;
    if (pn > 0) {
      flush(this.paPos, pn);
      flush(this.paDir, pn);
      flush(this.paCol, pn);
      flush(this.paMod, pn);
      this.plumeMat.uniforms.uTime.value = time;
    }

    const tn = this.segCount;
    this.trailGeo.instanceCount = tn;
    this.trailMesh.visible = tn > 0;
    if (tn > 0) {
      flush(this.taA, tn);
      flush(this.taB, tn);
      flush(this.taC, tn);
      flush(this.taF, tn);
    }
  }

  // -------------------------------------------------------------------------
  // Lifecycle
  // -------------------------------------------------------------------------

  /**
   * Re-apply working limits. Buffers were allocated at the ultra ceiling, so a
   * raise costs nothing and a drop takes effect on the next frame.
   */
  setQuality(q: QualitySettings): void {
    this.quality = q;
    const top = SPRITE_LIMIT.length - 1;
    const preset = Math.max(0, Math.min(top, q.preset | 0));
    this.spriteLimit = Math.min(this.spriteCap, SPRITE_LIMIT[preset]);
    this.plumeLimit = Math.min(this.plumeCap, PLUME_LIMIT[preset]);
    this.detailBudget = DETAIL_BUDGET[preset];
    const limit = Math.min(this.trailCap, TRAIL_LIMIT[preset]);
    if (limit < this.trailLimit) {
      // Drop trails that fall outside the new working set.
      for (let slot = limit; slot < this.trailCap; slot++) {
        if (this.trailShip[slot] >= 0) this.releaseTrail(slot);
      }
    }
    this.trailLimit = limit;
  }

  /** Live instance counts, for the debug HUD. */
  get stats(): { sprites: number; plumes: number; trailSegments: number } {
    return { sprites: this.spriteCount, plumes: this.plumeCount, trailSegments: this.segCount };
  }

  /** Drop every trail history — call on scene reset so wakes do not teleport. */
  clear(): void {
    for (let slot = 0; slot < this.trailCap; slot++) {
      if (this.trailShip[slot] >= 0) this.releaseTrail(slot);
    }
    this.prevThrottle.fill(0);
    this.burnerCool.fill(0);
    this.spriteCount = 0;
    this.plumeCount = 0;
    this.segCount = 0;
    this.spriteGeo.instanceCount = 0;
    this.plumeGeo.instanceCount = 0;
    this.trailGeo.instanceCount = 0;
  }

  dispose(): void {
    this.scene.remove(this.spriteMesh);
    this.scene.remove(this.plumeMesh);
    this.scene.remove(this.trailMesh);
    this.spriteGeo.dispose();
    this.plumeGeo.dispose();
    this.trailGeo.dispose();
    this.spriteMat.dispose();
    this.plumeMat.dispose();
    this.trailMat.dispose();
  }
}

// ---------------------------------------------------------------------------
// Construction helpers
// ---------------------------------------------------------------------------

/** A dynamic-usage vec4 instance attribute over `arr`. */
function mkAttr(arr: Float32Array): THREE.InstancedBufferAttribute {
  const a = new THREE.InstancedBufferAttribute(arr, 4);
  a.setUsage(THREE.DynamicDrawUsage);
  return a;
}

/** A never-culled, never-transformed FX mesh. */
function mkMesh(
  geo: THREE.BufferGeometry,
  mat: THREE.Material,
  name: string,
  renderOrder: number,
): THREE.Mesh {
  const m = new THREE.Mesh(geo, mat);
  m.name = name;
  m.frustumCulled = false;
  m.matrixAutoUpdate = false;
  m.renderOrder = renderOrder;
  return m;
}

/**
 * Base geometry for the plume: an open cone shell parameterised as
 * `position = (cos(theta), sin(theta), v)`, with `v` from 0 at the throat to 1
 * at the tip. The vertex shader supplies the taper, the wobble and the world
 * basis, so this mesh is shared by every drive in the game.
 *
 * The seam column is duplicated (RADIAL + 1 columns) even though there are no
 * uvs, because it keeps the index arithmetic trivial and costs 17 vertices.
 */
function buildConeGeometry(): THREE.InstancedBufferGeometry {
  const cols = PLUME_RADIAL + 1;
  const rows = PLUME_RINGS + 1;
  const pos = new Float32Array(cols * rows * 3);
  for (let j = 0; j < rows; j++) {
    // Bias the rings toward the throat, where the shock structure lives.
    const v = Math.pow(j / PLUME_RINGS, 1.25);
    for (let i = 0; i < cols; i++) {
      const a = (i / PLUME_RADIAL) * Math.PI * 2;
      const o = (j * cols + i) * 3;
      pos[o] = Math.cos(a);
      pos[o + 1] = Math.sin(a);
      pos[o + 2] = v;
    }
  }

  const idx = new Uint16Array(PLUME_RADIAL * PLUME_RINGS * 6);
  let k = 0;
  for (let j = 0; j < PLUME_RINGS; j++) {
    for (let i = 0; i < PLUME_RADIAL; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      idx[k++] = a; idx[k++] = c; idx[k++] = b;
      idx[k++] = b; idx[k++] = c; idx[k++] = d;
    }
  }

  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  // Plumes are scattered across the battlespace and displaced in the shader;
  // culling this draw would be wrong at any bound.
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);
  return g;
}

/** Write one xyz sample into a trail ring buffer. */
function writePoint(
  buf: Float32Array, base: number, index: number,
  x: number, y: number, z: number,
): void {
  const o = base + index * 3;
  buf[o] = x;
  buf[o + 1] = y;
  buf[o + 2] = z;
}
