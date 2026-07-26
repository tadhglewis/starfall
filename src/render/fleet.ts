/**
 * FLEET RENDERER — the hot path.
 *
 * WHAT: draws every live ship in the world with one instanced draw call per
 * (class, LOD, variant) bucket, plus a single billboard draw for everything far
 * enough away to be a dot.
 *
 * WHY: a Homeworld-scale engagement is 1000-1600 hulls. One Mesh per ship is
 * 1600 draw calls and 1600 matrix updates and it dies at 20 fps. Bucketed
 * instancing turns that into ~20 draws; the impostor pass turns the long tail
 * of distant fighters into a single additive quad batch that still reads as a
 * fleet — team-coloured motes with hot drive dots — instead of vanishing.
 *
 * PERFORMANCE RULES OBSERVED HERE:
 *   - zero allocation inside `update` / `raycast`. Every vector, matrix and
 *     plane is module-scope scratch or a preallocated typed array.
 *   - no `Object3D.updateMatrix` per instance: the instance matrix is written
 *     straight into the InstancedMesh's Float32Array in column-major order.
 *   - frustum planes are extracted once per frame and tested with six dot
 *     products against the ship's bounding sphere.
 *   - GPU uploads are clipped to the used prefix of each buffer via
 *     `addUpdateRange`, so a bucket holding 8 destroyers never uploads its
 *     full 64-instance capacity.
 *
 * COORDINATE CONVENTION (see core/registry.ts): hulls are modelled facing +Z
 * with +Y up, so the instance basis is [right, up, forward] with
 * right = up x forward.
 */

import * as THREE from 'three';
import { CONFIG } from '../core/config';
import { INSTANCE_ATTRS, type RenderContext, type RenderSystem } from '../core/contracts';
import { HULL, PALETTES } from '../core/palette';
import { SHIP_SPECS } from '../core/registry';
import { HullSize, SHIP_CLASS_COUNT, type QualitySettings, type ShipClass } from '../core/types';
import type { World } from '../sim/world';
import { LOD_COUNT, MAX_VARIANTS, type ShipLibrary } from '../ships/library';
import { createHullDepthMaterial } from './hullMaterial';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/** `ship.lod` value written for hulls rendered as billboard impostors. */
export const LOD_IMPOSTOR = 3;

/**
 * Minimum angular size of an impostor, in radians. Below roughly this a ship
 * disappears into sub-pixel noise and a 400-strong wing reads as empty space,
 * which is worse than slightly-too-big dots. ~0.0035 rad is ~5 px at 1080p/45deg.
 */
const IMPOSTOR_MIN_ANGLE = 0.0035;

/** Impostor quad radius as a multiple of the hull's bounding radius. */
const IMPOSTOR_RADIUS_SCALE = 1.15;

/** Seconds a freshly spawned or launching hull takes to dissolve in. */
const SPAWN_FADE = 0.8;
const LAUNCH_FADE = 1.0;

/** Per-bucket instance capacity, by hull size band. */
const CAPACITY_BY_SIZE: Record<HullSize, number> = {
  [HullSize.Fighter]: 640,
  [HullSize.Corvette]: 320,
  [HullSize.Frigate]: 160,
  [HullSize.Capital]: 64,
  [HullSize.SuperCapital]: 12,
  [HullSize.Utility]: 160,
};

/** Subtle per-hull scale variation so a squadron is not a stamped repeat. */
const JITTER_BY_SIZE: Record<HullSize, number> = {
  [HullSize.Fighter]: 0.07,
  [HullSize.Corvette]: 0.05,
  [HullSize.Frigate]: 0.025,
  [HullSize.Capital]: 0,
  [HullSize.SuperCapital]: 0,
  [HullSize.Utility]: 0.04,
};

// Attribute names come from the contract, not from string literals here, so a
// rename in contracts.ts breaks the build instead of silently breaking paint.
const A_PRIMARY = INSTANCE_ATTRS[0];
const A_SECONDARY = INSTANCE_ATTRS[1];
const A_DAMAGE = INSTANCE_ATTRS[2];
const A_SEED = INSTANCE_ATTRS[3];
const A_FADE = INSTANCE_ATTRS[4];
const A_SELECTED = INSTANCE_ATTRS[5];

// ---------------------------------------------------------------------------
// Module-scope scratch — nothing in the frame loop may allocate.
// ---------------------------------------------------------------------------

const _viewInv = /* @__PURE__ */ new THREE.Matrix4();
const _viewProj = /* @__PURE__ */ new THREE.Matrix4();
const _frustum = /* @__PURE__ */ new THREE.Frustum();
/** 6 planes x (nx, ny, nz, d), extracted once per frame. */
const _planes = /* @__PURE__ */ new Float32Array(24);

// ---------------------------------------------------------------------------
// Buckets
// ---------------------------------------------------------------------------

/** One instanced draw: all ships of a class at a LOD sharing a hull variant. */
interface Bucket {
  cls: ShipClass;
  lod: 0 | 1 | 2;
  variant: number;
  mesh: THREE.InstancedMesh;
  capacity: number;
  /** Instances written this frame. */
  count: number;
  /** Instances that wanted in but did not fit — drives deferred growth. */
  wanted: number;

  matrix: Float32Array;
  primary: Float32Array;
  secondary: Float32Array;
  damage: Float32Array;
  seed: Float32Array;
  fade: Float32Array;
  selected: Float32Array;

  aMatrix: THREE.InstancedBufferAttribute;
  aPrimary: THREE.InstancedBufferAttribute;
  aSecondary: THREE.InstancedBufferAttribute;
  aDamage: THREE.InstancedBufferAttribute;
  aSeed: THREE.InstancedBufferAttribute;
  aFade: THREE.InstancedBufferAttribute;
  aSelected: THREE.InstancedBufferAttribute;
}

// ---------------------------------------------------------------------------
// Impostor shader
// ---------------------------------------------------------------------------

const IMPOSTOR_VERT = /* glsl */ `
attribute vec3 iPos;
attribute vec3 iFwd;
attribute vec3 iPrimary;
attribute vec3 iEngine;
attribute float iSize;
attribute float iFade;
attribute float iSeed;

uniform vec3 uHull;

varying vec2 vQuad;
varying vec3 vHull;
varying vec3 vEngine;
varying float vEngX;
varying float vFade;
varying float vSeed;

void main() {
  vec4 mv = modelViewMatrix * vec4(iPos, 1.0);

  // Project the hull's forward axis into view space. Its screen-plane length
  // is the foreshortening factor: 1 = broadside (long blob), 0 = nose-on
  // (round blob). This is what stops a wing of impostors reading as identical
  // circles regardless of heading.
  vec3 fv = (modelViewMatrix * vec4(iFwd, 0.0)).xyz;
  vec2 dir = fv.xy;
  float dl = length(dir);
  vec2 ax = dl > 1e-4 ? dir / dl : vec2(1.0, 0.0);
  float elong = mix(1.0, 2.3, clamp(dl, 0.0, 1.0));

  vQuad = position.xy;
  // Stretch along the projected forward axis, then rotate that 2D frame into
  // view space (ax = local +x, perp(ax) = local +y).
  vec2 s = vec2(position.x * elong, position.y) * iSize;
  mv.xy += ax * s.x + vec2(-ax.y, ax.x) * s.y;

  vHull = mix(uHull, iPrimary, 0.55);
  vEngine = iEngine;
  // Drive dot sits at the aft end, but slides to centre as the ship turns
  // nose-on and the engines hide behind the hull.
  vEngX = -0.52 * clamp((elong - 1.0) / 1.3, 0.0, 1.0);
  vFade = iFade;
  vSeed = iSeed;

  gl_Position = projectionMatrix * mv;
}
`;

const IMPOSTOR_FRAG = /* glsl */ `
uniform float uTime;

varying vec2 vQuad;
varying vec3 vHull;
varying vec3 vEngine;
varying float vEngX;
varying float vFade;
varying float vSeed;

void main() {
  // Elliptical soft body: the quad is stretched in view space but vQuad stays
  // circular, so a plain radial falloff yields the stretched silhouette.
  float r = length(vQuad);
  float body = smoothstep(1.0, 0.12, r);
  body *= body;

  vec3 col = vHull * body;

  // Hot drive core with exponential falloff — a real bloom source, not a flat
  // additive disc.
  float ed = length(vQuad - vec2(vEngX, 0.0));
  float glow = exp(-ed * ed * 22.0);
  float flick = 0.86 + 0.14 * sin(uTime * (7.0 + vSeed * 9.0) + vSeed * 31.4);
  col += vEngine * (glow * 2.3 * flick);

  float a = clamp(body * 0.85 + glow * 0.9, 0.0, 1.0) * vFade;
  if (a < 0.004) discard;

  gl_FragColor = vec4(col, a);

  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// FleetRenderer
// ---------------------------------------------------------------------------

/**
 * Instanced renderer for every ship hull in the world.
 *
 * Owns its InstancedMeshes and the impostor batch; borrows the hull geometry
 * (from `ShipLibrary`) and the hull material, and disposes neither.
 */
export class FleetRenderer implements RenderSystem {
  private readonly scene: THREE.Scene;
  private readonly library: ShipLibrary;
  private readonly material: THREE.MeshStandardMaterial;
  private quality: QualitySettings;

  /** Flat bucket table indexed by `bucketKey`. Buckets are created on demand. */
  private readonly buckets: (Bucket | null)[];
  /** Buckets that overflowed last frame and must be reallocated bigger. */
  private readonly growQueue: Bucket[] = [];
  /** Every live bucket, for cheap per-frame flush / teardown iteration. */
  private readonly live: Bucket[] = [];

  /** Shared custom depth material so shadows match the hull's dissolve. */
  private readonly depthMaterial: THREE.MeshDepthMaterial;

  /**
   * Extra visual roll applied about the forward axis, as a multiple of
   * `Ship.bank`.
   *
   * `Ship.up` is specified to roll with banking already, so double-applying it
   * would over-bank every fighter — hence 0 by default. If the flight model
   * ends up keeping `up` world-referenced instead, set this to 1 and the hulls
   * bank into their turns with no other change.
   */
  bankBlend = 0;

  // -- per-class constants, hoisted out of the frame loop -------------------
  private readonly clsRadius = new Float32Array(SHIP_CLASS_COUNT);
  private readonly clsJitter = new Float32Array(SHIP_CLASS_COUNT);
  /** LOD switch distances (already multiplied by the hull radius). */
  private readonly clsLodDist = new Float32Array(SHIP_CLASS_COUNT * 3);
  /** 1 = capital-scale hull, never allowed to drop to an impostor. */
  private readonly clsNoImpostor = new Uint8Array(SHIP_CLASS_COUNT);
  private readonly clsCapacity = new Int32Array(SHIP_CLASS_COUNT);

  // -- selection lookup ----------------------------------------------------
  private readonly selFlags = new Uint8Array(CONFIG.maxShips);

  // -- impostor batch ------------------------------------------------------
  private readonly impGeo: THREE.InstancedBufferGeometry;
  private readonly impMat: THREE.ShaderMaterial;
  private readonly impMesh: THREE.Mesh;
  private readonly impPos: Float32Array;
  private readonly impFwd: Float32Array;
  private readonly impPrimary: Float32Array;
  private readonly impEngine: Float32Array;
  private readonly impSize: Float32Array;
  private readonly impFade: Float32Array;
  private readonly impSeed: Float32Array;
  private readonly impAttrs: THREE.InstancedBufferAttribute[] = [];

  constructor(
    scene: THREE.Scene,
    library: ShipLibrary,
    material: THREE.MeshStandardMaterial,
    quality: QualitySettings,
  ) {
    this.scene = scene;
    this.library = library;
    this.material = material;
    this.quality = quality;
    this.buckets = new Array<Bucket | null>(SHIP_CLASS_COUNT * LOD_COUNT * MAX_VARIANTS).fill(null);
    this.depthMaterial = createHullDepthMaterial();

    for (let c = 0; c < SHIP_CLASS_COUNT; c++) {
      const spec = SHIP_SPECS[c as ShipClass];
      this.clsRadius[c] = spec.radius;
      this.clsJitter[c] = JITTER_BY_SIZE[spec.size];
      this.clsLodDist[c * 3 + 0] = CONFIG.lodSwitch[0] * spec.radius;
      this.clsLodDist[c * 3 + 1] = CONFIG.lodSwitch[1] * spec.radius;
      this.clsLodDist[c * 3 + 2] = CONFIG.lodSwitch[2] * spec.radius;
      this.clsNoImpostor[c] =
        spec.size === HullSize.Capital || spec.size === HullSize.SuperCapital ? 1 : 0;
      const variants = Math.max(1, library.variantCount(c as ShipClass));
      this.clsCapacity[c] = Math.min(
        CONFIG.maxShips,
        Math.max(8, Math.ceil((CAPACITY_BY_SIZE[spec.size] / variants) * 1.4)),
      );
    }

    // --- impostor batch, allocated once at the world ship cap -------------
    const cap = CONFIG.maxShips;
    this.impPos = new Float32Array(cap * 3);
    this.impFwd = new Float32Array(cap * 3);
    this.impPrimary = new Float32Array(cap * 3);
    this.impEngine = new Float32Array(cap * 3);
    this.impSize = new Float32Array(cap);
    this.impFade = new Float32Array(cap);
    this.impSeed = new Float32Array(cap);

    this.impGeo = new THREE.InstancedBufferGeometry();
    this.impGeo.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(
        [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0],
        3,
      ),
    );
    this.impGeo.setIndex([0, 1, 2, 0, 2, 3]);
    this.impGeo.instanceCount = 0;
    const addImp = (name: string, arr: Float32Array, size: number): void => {
      const a = new THREE.InstancedBufferAttribute(arr, size);
      a.setUsage(THREE.DynamicDrawUsage);
      this.impGeo.setAttribute(name, a);
      this.impAttrs.push(a);
    };
    addImp('iPos', this.impPos, 3);
    addImp('iFwd', this.impFwd, 3);
    addImp('iPrimary', this.impPrimary, 3);
    addImp('iEngine', this.impEngine, 3);
    addImp('iSize', this.impSize, 1);
    addImp('iFade', this.impFade, 1);
    addImp('iSeed', this.impSeed, 1);

    this.impMat = new THREE.ShaderMaterial({
      vertexShader: IMPOSTOR_VERT,
      fragmentShader: IMPOSTOR_FRAG,
      uniforms: {
        uTime: { value: 0 },
        // Distant hulls are lit, not emissive: a dim bone value that the team
        // tint pushes around, so the mote still reads as a metal object.
        uHull: { value: new THREE.Color().copy(HULL.base).multiplyScalar(0.45) },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      toneMapped: true,
    });

    this.impMesh = new THREE.Mesh(this.impGeo, this.impMat);
    this.impMesh.frustumCulled = false;
    this.impMesh.matrixAutoUpdate = false;
    this.impMesh.matrixWorldAutoUpdate = false;
    this.impMesh.renderOrder = 2;
    this.impMesh.visible = false;
    this.scene.add(this.impMesh);
  }

  // -------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------

  update(ctx: RenderContext, world: World): void {
    const camera = ctx.camera;
    camera.updateMatrixWorld();

    // Deferred bucket growth from last frame's overflow. Done here (not at the
    // end of the previous frame) so the old bucket got to draw its full set.
    if (this.growQueue.length > 0) this.flushGrowth();

    // --- frustum planes, once ---------------------------------------------
    _viewInv.copy(camera.matrixWorld).invert();
    _viewProj.multiplyMatrices(camera.projectionMatrix, _viewInv);
    _frustum.setFromProjectionMatrix(_viewProj);
    for (let p = 0; p < 6; p++) {
      const pl = _frustum.planes[p];
      const o = p * 4;
      _planes[o] = pl.normal.x;
      _planes[o + 1] = pl.normal.y;
      _planes[o + 2] = pl.normal.z;
      _planes[o + 3] = pl.constant;
    }

    const cm = camera.matrixWorld.elements;
    const camX = cm[12];
    const camY = cm[13];
    const camZ = cm[14];

    // Guard against a zero/negative bias collapsing every hull to an impostor.
    const bias = this.quality.lodBias > 0.05 ? this.quality.lodBias : 0.05;

    // --- selection lookup table -------------------------------------------
    const sel = this.selFlags;
    sel.fill(0);
    const selIds = world.selection;
    for (let i = 0; i < selIds.length; i++) {
      const id = selIds[i];
      if (id >= 0 && id < sel.length) sel[id] = 1;
    }

    // --- reset counts ------------------------------------------------------
    const live = this.live;
    for (let i = 0; i < live.length; i++) {
      live[i].count = 0;
      live[i].wanted = 0;
    }
    let impCount = 0;
    const impCap = this.impSize.length;

    // --- the loop ----------------------------------------------------------
    const pool = world.ships;
    for (let i = 0; i < pool.count; i++) {
      const s = pool.items[i];
      if (!s.alive) continue;
      if (s.dockedIn >= 0) {
        // Inside a hangar: nothing to draw, and downstream FX must know.
        s.visible = false;
        s.lod = LOD_IMPOSTOR;
        continue;
      }

      const cls = s.cls as number;
      const radius = this.clsRadius[cls];
      const px = s.pos.x;
      const py = s.pos.y;
      const pz = s.pos.z;

      // -- frustum cull (bounding sphere vs 6 planes) ----------------------
      let inside = true;
      for (let p = 0; p < 24; p += 4) {
        if (_planes[p] * px + _planes[p + 1] * py + _planes[p + 2] * pz + _planes[p + 3] < -radius) {
          inside = false;
          break;
        }
      }

      const dx = px - camX;
      const dy = py - camY;
      const dz = pz - camZ;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

      // -- LOD selection ---------------------------------------------------
      const lo = cls * 3;
      let lod: number;
      if (dist < this.clsLodDist[lo] * bias) lod = 0;
      else if (dist < this.clsLodDist[lo + 1] * bias) lod = 1;
      else if (dist < this.clsLodDist[lo + 2] * bias) lod = 2;
      else lod = this.clsNoImpostor[cls] ? 2 : LOD_IMPOSTOR;

      s.lod = lod;
      s.visible = inside;
      if (!inside) continue;

      // -- fades ------------------------------------------------------------
      let fade = s.age < SPAWN_FADE ? s.age / SPAWN_FADE : 1;
      if (s.launchT > 0) {
        const lf = 1 - s.launchT / LAUNCH_FADE;
        if (lf < fade) fade = lf;
      }
      if (fade <= 0) continue;
      if (fade > 1) fade = 1;

      const pal = PALETTES[s.team];

      // -- impostor path ----------------------------------------------------
      if (lod === LOD_IMPOSTOR) {
        if (impCount >= impCap) continue;
        const o3 = impCount * 3;
        this.impPos[o3] = px;
        this.impPos[o3 + 1] = py;
        this.impPos[o3 + 2] = pz;
        this.impFwd[o3] = s.fwd.x;
        this.impFwd[o3 + 1] = s.fwd.y;
        this.impFwd[o3 + 2] = s.fwd.z;
        this.impPrimary[o3] = pal.primary.r;
        this.impPrimary[o3 + 1] = pal.primary.g;
        this.impPrimary[o3 + 2] = pal.primary.b;
        this.impEngine[o3] = pal.engine.r;
        this.impEngine[o3 + 1] = pal.engine.g;
        this.impEngine[o3 + 2] = pal.engine.b;
        // Never let the mote shrink below a readable angular size.
        const minSize = dist * IMPOSTOR_MIN_ANGLE;
        const wanted = radius * IMPOSTOR_RADIUS_SCALE;
        this.impSize[impCount] = wanted > minSize ? wanted : minSize;
        this.impFade[impCount] = fade;
        this.impSeed[impCount] = s.seed;
        impCount++;
        continue;
      }

      // -- mesh path --------------------------------------------------------
      const variants = this.library.variantCount(s.cls);
      let variant = (s.seed * variants) | 0;
      if (variant >= variants) variant = variants - 1;

      const key = (cls * LOD_COUNT + lod) * MAX_VARIANTS + variant;
      let b = this.buckets[key];
      if (!b) b = this.makeBucket(s.cls, lod as 0 | 1 | 2, variant, key);

      const idx = b.count;
      b.wanted++;
      if (idx >= b.capacity) continue; // grows next frame
      b.count = idx + 1;

      // -- orthonormal basis: right = up x fwd, up' = fwd x right ----------
      let fx = s.fwd.x;
      let fy = s.fwd.y;
      let fz = s.fwd.z;
      let l = Math.sqrt(fx * fx + fy * fy + fz * fz);
      if (l > 1e-6) {
        l = 1 / l;
        fx *= l;
        fy *= l;
        fz *= l;
      } else {
        fx = 0;
        fy = 0;
        fz = 1;
      }

      let rx = s.up.y * fz - s.up.z * fy;
      let ry = s.up.z * fx - s.up.x * fz;
      let rz = s.up.x * fy - s.up.y * fx;
      let rl = Math.sqrt(rx * rx + ry * ry + rz * rz);
      if (rl < 1e-5) {
        // `up` is parallel to `fwd` (degenerate sim state) — pick any
        // perpendicular so the hull still draws instead of collapsing.
        const ax = Math.abs(fy) < 0.99 ? 0 : 1;
        const ay = Math.abs(fy) < 0.99 ? 1 : 0;
        rx = ay * fz - 0 * fy;
        ry = 0 * fx - ax * fz;
        rz = ax * fy - ay * fx;
        rl = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
      }
      rl = 1 / rl;
      rx *= rl;
      ry *= rl;
      rz *= rl;

      let ux = fy * rz - fz * ry;
      let uy = fz * rx - fx * rz;
      let uz = fx * ry - fy * rx;

      // Optional extra roll about the forward axis. `Ship.up` is documented to
      // already carry the bank, so `bankBlend` defaults to 0; see the field.
      if (this.bankBlend !== 0 && s.bank !== 0) {
        const ang = s.bank * this.bankBlend;
        const cb = Math.cos(ang);
        const sb = Math.sin(ang);
        const nrx = rx * cb + ux * sb;
        const nry = ry * cb + uy * sb;
        const nrz = rz * cb + uz * sb;
        ux = ux * cb - rx * sb;
        uy = uy * cb - ry * sb;
        uz = uz * cb - rz * sb;
        rx = nrx;
        ry = nry;
        rz = nrz;
      }

      // -- write the instance matrix (column-major, no Matrix4 round-trip) --
      const jitter = this.clsJitter[cls];
      const sc = jitter > 0 ? 1 + (s.seed - 0.5) * 2 * jitter : 1;
      const m = b.matrix;
      const mo = idx * 16;
      m[mo] = rx * sc;
      m[mo + 1] = ry * sc;
      m[mo + 2] = rz * sc;
      m[mo + 3] = 0;
      m[mo + 4] = ux * sc;
      m[mo + 5] = uy * sc;
      m[mo + 6] = uz * sc;
      m[mo + 7] = 0;
      m[mo + 8] = fx * sc;
      m[mo + 9] = fy * sc;
      m[mo + 10] = fz * sc;
      m[mo + 11] = 0;
      m[mo + 12] = px;
      m[mo + 13] = py;
      m[mo + 14] = pz;
      m[mo + 15] = 1;

      const c3 = idx * 3;
      b.primary[c3] = pal.primary.r;
      b.primary[c3 + 1] = pal.primary.g;
      b.primary[c3 + 2] = pal.primary.b;
      b.secondary[c3] = pal.secondary.r;
      b.secondary[c3 + 1] = pal.secondary.g;
      b.secondary[c3 + 2] = pal.secondary.b;
      b.damage[idx] = s.damage;
      b.seed[idx] = s.seed;
      // `fade` is local visibility (1 = fully materialised) but the hull shader's
      // `aFade` is a DISSOLVE AMOUNT (0 = solid, 1 = gone), so invert on write.
      b.fade[idx] = 1 - fade;
      b.selected[idx] = sel[s.id];
    }

    // --- flush buckets -----------------------------------------------------
    for (let i = 0; i < live.length; i++) {
      const b = live[i];
      const n = b.count;
      if (n === 0) {
        b.mesh.visible = false;
      } else {
        b.mesh.visible = true;
        b.mesh.count = n;
        flush(b.aMatrix, n);
        flush(b.aPrimary, n);
        flush(b.aSecondary, n);
        flush(b.aDamage, n);
        flush(b.aSeed, n);
        flush(b.aFade, n);
        flush(b.aSelected, n);
      }
      if (b.wanted > b.capacity) this.growQueue.push(b);
    }

    // --- flush impostors ---------------------------------------------------
    this.impGeo.instanceCount = impCount;
    this.impMesh.visible = impCount > 0;
    if (impCount > 0) {
      const attrs = this.impAttrs;
      for (let i = 0; i < attrs.length; i++) flush(attrs[i], impCount);
      this.impMat.uniforms.uTime.value = ctx.time;
    }
  }

  // -------------------------------------------------------------------------
  // Quality
  // -------------------------------------------------------------------------

  /** Re-apply shadow flags and LOD bias after a settings change. */
  setQuality(q: QualitySettings): void {
    this.quality = q;
    for (let i = 0; i < this.live.length; i++) this.applyShadow(this.live[i]);
  }

  // -------------------------------------------------------------------------
  // Picking
  // -------------------------------------------------------------------------

  /**
   * Ray vs. ship bounding spheres. Returns the id of the nearest hit along the
   * ray or -1.
   *
   * The pick radius grows slightly with distance so a fighter that is four
   * pixels across is still clickable — RTS players expect to hit what they can
   * see, not what the collision hull technically covers. Docked ships are not
   * pickable because they are not drawn.
   */
  raycast(
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number,
    world: World,
  ): number {
    // Normalise defensively; callers may hand us an unnormalised direction.
    let l = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (l < 1e-9) return -1;
    l = 1 / l;
    const ux = dx * l;
    const uy = dy * l;
    const uz = dz * l;

    let best = -1;
    let bestT = Infinity;
    const pool = world.ships;
    for (let i = 0; i < pool.count; i++) {
      const s = pool.items[i];
      if (!s.alive || s.dockedIn >= 0) continue;
      const cx = s.pos.x - ox;
      const cy = s.pos.y - oy;
      const cz = s.pos.z - oz;
      const t = cx * ux + cy * uy + cz * uz;
      if (t <= 0 || t >= bestT) continue; // behind the eye, or already beaten
      const r = this.clsRadius[s.cls as number] + t * 0.006;
      const perp2 = cx * cx + cy * cy + cz * cz - t * t;
      if (perp2 > r * r) continue;
      bestT = t;
      best = s.id;
    }
    return best;
  }

  // -------------------------------------------------------------------------
  // Buckets
  // -------------------------------------------------------------------------

  private makeBucket(cls: ShipClass, lod: 0 | 1 | 2, variant: number, key: number): Bucket {
    const capacity = this.clsCapacity[cls as number];
    const b = this.buildBucket(cls, lod, variant, capacity);
    this.buckets[key] = b;
    this.live.push(b);
    return b;
  }

  private buildBucket(
    cls: ShipClass,
    lod: 0 | 1 | 2,
    variant: number,
    capacity: number,
  ): Bucket {
    const geo = this.library.geometry(cls, lod, variant);
    const mesh = new THREE.InstancedMesh(geo, this.material, capacity);
    mesh.count = 0;
    mesh.frustumCulled = false; // we cull per instance ourselves
    mesh.matrixAutoUpdate = false;
    mesh.matrixWorldAutoUpdate = false;
    mesh.visible = false;
    mesh.name = `fleet_${SHIP_SPECS[cls].tag}_L${lod}_v${variant}`;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    // Dissolve/damage must match in the shadow pass, so shadows use the hull's
    // own depth program rather than the stock MeshDepthMaterial.
    mesh.customDepthMaterial = this.depthMaterial;

    const primary = new Float32Array(capacity * 3);
    const secondary = new Float32Array(capacity * 3);
    const damage = new Float32Array(capacity);
    const seed = new Float32Array(capacity);
    const fade = new Float32Array(capacity);
    const selected = new Float32Array(capacity);

    const mk = (arr: Float32Array, size: number, name: string): THREE.InstancedBufferAttribute => {
      const a = new THREE.InstancedBufferAttribute(arr, size);
      a.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute(name, a);
      return a;
    };

    const b: Bucket = {
      cls,
      lod,
      variant,
      mesh,
      capacity,
      count: 0,
      wanted: 0,
      matrix: mesh.instanceMatrix.array as Float32Array,
      primary,
      secondary,
      damage,
      seed,
      fade,
      selected,
      aMatrix: mesh.instanceMatrix,
      aPrimary: mk(primary, 3, A_PRIMARY),
      aSecondary: mk(secondary, 3, A_SECONDARY),
      aDamage: mk(damage, 1, A_DAMAGE),
      aSeed: mk(seed, 1, A_SEED),
      aFade: mk(fade, 1, A_FADE),
      aSelected: mk(selected, 1, A_SELECTED),
    };

    this.applyShadow(b);
    this.scene.add(mesh);
    return b;
  }

  /**
   * Shadow policy: only the near buckets participate. Casting from LOD2 hulls
   * that are ~2 km out contributes nothing but shadow-map fill cost, and the
   * cascade never resolves them anyway.
   */
  private applyShadow(b: Bucket): void {
    const on = this.quality.shadows;
    b.mesh.castShadow = on && (b.lod === 0 || (b.lod === 1 && this.quality.preset >= 2));
    b.mesh.receiveShadow = on && b.lod === 0;
  }

  /**
   * Reallocate any bucket that ran out of instance slots last frame. Rare (the
   * per-class capacities are sized for a full 1600-ship battle), never inside
   * the write loop, and the replacement keeps the same geometry.
   */
  private flushGrowth(): void {
    for (let i = 0; i < this.growQueue.length; i++) {
      const old = this.growQueue[i];
      const key = ((old.cls as number) * LOD_COUNT + old.lod) * MAX_VARIANTS + old.variant;
      if (this.buckets[key] !== old) continue;
      const capacity = Math.min(CONFIG.maxShips, Math.ceil(old.wanted * 1.5) + 8);
      if (capacity <= old.capacity) continue;
      this.retireBucket(old);
      const fresh = this.buildBucket(old.cls, old.lod, old.variant, capacity);
      this.buckets[key] = fresh;
      this.live.push(fresh);
    }
    this.growQueue.length = 0;
  }

  /** Remove a bucket's mesh from the scene and drop its GPU buffers. */
  private retireBucket(b: Bucket): void {
    const i = this.live.indexOf(b);
    if (i >= 0) this.live.splice(i, 1);
    this.scene.remove(b.mesh);
    // Detach our instance attributes: the geometry belongs to the library and
    // may be handed to the replacement bucket immediately.
    const geo = b.mesh.geometry;
    geo.deleteAttribute(A_PRIMARY);
    geo.deleteAttribute(A_SECONDARY);
    geo.deleteAttribute(A_DAMAGE);
    geo.deleteAttribute(A_SEED);
    geo.deleteAttribute(A_FADE);
    geo.deleteAttribute(A_SELECTED);
    b.mesh.dispose(); // frees instanceMatrix only, never the shared geometry
  }

  // -------------------------------------------------------------------------
  // Teardown
  // -------------------------------------------------------------------------

  /** Drops every mesh this renderer owns. Library geometry and the hull
   * material are borrowed and are NOT disposed here. */
  dispose(): void {
    for (let i = this.live.length - 1; i >= 0; i--) this.retireBucket(this.live[i]);
    this.live.length = 0;
    this.growQueue.length = 0;
    this.buckets.fill(null);
    this.scene.remove(this.impMesh);
    this.impGeo.dispose();
    this.impMat.dispose();
    this.depthMaterial.dispose();
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Mark the used prefix of an instanced attribute dirty.
 *
 * Uploading only `count * itemSize` elements keeps a 12-instance mothership
 * bucket from re-uploading its whole allocation every frame.
 */
function flush(attr: THREE.InstancedBufferAttribute, count: number): void {
  attr.clearUpdateRanges();
  attr.addUpdateRange(0, count * attr.itemSize);
  attr.needsUpdate = true;
}
