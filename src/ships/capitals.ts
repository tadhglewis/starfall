/**
 * STARFALL — capital-hull procedural geometry.
 *
 * WHAT
 *   `buildCapital(cls, lod, rng)` returns a finished, indexed `BufferGeometry`
 *   for the seven big hulls: IonFrigate, AssaultFrigate, Destroyer,
 *   HeavyCruiser, ResourceRefinery, Carrier and Mothership. Output obeys the
 *   GEOMETRY ATTRIBUTE CONTRACT in `core/contracts.ts` exactly:
 *     position / normal / uv / aMask(vec4) / aAO(float), indexed, bounds computed.
 *
 * WHY IT IS BUILT THE WAY IT IS
 *   Scale in a space game is communicated by DETAIL DENSITY, not by numbers.
 *   The governing rule of this file is therefore:
 *
 *       the size of the SMALLEST feature stays constant (~1-3 m) no matter
 *       how long the hull is.
 *
 *   Every dresser below takes its dimensions in METRES, never in fractions of
 *   the hull. A 108 m frigate ends up with a few hundred small features; the
 *   2100 m Mothership ends up with several thousand, which is exactly what
 *   makes it read as two kilometres of ship rather than a big smooth blob.
 *
 *   Construction is a three-stage pipeline:
 *     1. PRIMARY VOLUME — a lofted keel (`loft`) skinned from a 2D cross
 *        section swept along Z. The cross sections carry longitudinal notches,
 *        so deep flank trenches and a raised dorsal spine come for free and
 *        are real geometry, not a texture.
 *     2. STRUCTURE — superstructure, sponsons, outriggers, hangar mouths,
 *        launch tunnels, engine bells and the turrets that every hardpoint in
 *        SHIP_SPECS must land on.
 *     3. DRESSING — a budget-driven pass (`dressHull`) that spends whatever
 *        triangles remain of `LOD_BUDGET` on plate steps, greebles, catwalks,
 *        antenna forests and window rows sampled off the lofted skin.
 *
 *   Stage 3 is why the budget is actually consumed: it keeps adding 10-tri
 *   plates and 12-tri greebles until the LOD budget is nearly full.
 *
 * NOTE FOR THE INTEGRATOR
 *   `src/ships/hullKit.ts` did not exist when this module was written, so the
 *   primitive layer here is self-contained (see PRIMITIVES). Nothing outside
 *   `three`, `core/*` is imported. If hullKit lands later, the private helpers
 *   in the PRIMITIVES / DRESSERS sections are the ones to swap out; the public
 *   API and the per-class builders are unaffected.
 *
 * Local space (per `core/registry.ts`): +Z nose, -Z engines, +Y dorsal,
 * +X starboard. Units are metres. All randomness comes from the passed `Rng`.
 */

import * as THREE from 'three';
import { LOD_BUDGET } from '../core/contracts';
import { SHIP_SPECS } from '../core/registry';
import type { Rng } from '../core/rng';
import { HullSize, ShipClass, type Hardpoint, type ShipSpec } from '../core/types';

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Ship classes this module builds. The fleet renderer uses it to route
 * `ShipGeometryBuilder` calls between the fighter/corvette kit and this one.
 */
export const CAPITAL_CLASSES: ShipClass[] = [
  ShipClass.IonFrigate,
  ShipClass.AssaultFrigate,
  ShipClass.Destroyer,
  ShipClass.HeavyCruiser,
  ShipClass.ResourceRefinery,
  ShipClass.Carrier,
  ShipClass.Mothership,
];

/**
 * Build the hero hull for a capital-class ship.
 *
 * @param cls  one of `CAPITAL_CLASSES` — anything else throws, because a silent
 *             fallback would ship a wrong-looking hull into the game.
 * @param lod  0 = hero, 1 = ~30% triangles, 2 = ~8% but same silhouette and
 *             same emissive masks (so a fleet at range still reads correctly).
 * @param rng  deterministic source for every greeble placement. The same seed
 *             always produces byte-identical geometry.
 */
export function buildCapital(cls: ShipClass, lod: 0 | 1 | 2, rng: Rng): THREE.BufferGeometry {
  const spec = SHIP_SPECS[cls];
  const budget = (LOD_BUDGET[spec.size] ?? LOD_BUDGET[HullSize.Capital])[lod];
  const ctx: Ctx = {
    m: new Mesh(),
    rng,
    lod,
    // Detail multiplier. Drives *counts* of features, never their size — the
    // smallest feature must stay ~1-3 m at every LOD so the hull keeps reading
    // as the same object when it pops down a level.
    d: lod === 0 ? 1 : lod === 1 ? 0.34 : 0.1,
    budget,
    // Radial segment count for tubes/domes. Frigate-scale bells look fine at
    // 14; the Mothership's 62 m bells get bumped per-call.
    seg: lod === 0 ? 14 : lod === 1 ? 9 : 6,
    spec,
  };

  switch (cls) {
    case ShipClass.IonFrigate: buildIonFrigate(ctx); break;
    case ShipClass.AssaultFrigate: buildAssaultFrigate(ctx); break;
    case ShipClass.Destroyer: buildDestroyer(ctx); break;
    case ShipClass.HeavyCruiser: buildHeavyCruiser(ctx); break;
    case ShipClass.ResourceRefinery: buildRefinery(ctx); break;
    case ShipClass.Carrier: buildCarrier(ctx); break;
    case ShipClass.Mothership: buildMothership(ctx); break;
    default:
      throw new Error(`capitals.ts: ShipClass ${cls} is not a capital hull`);
  }

  return ctx.m.toGeometry(spec.length);
}

// ---------------------------------------------------------------------------
// Surface masks — aMask = (teamPaint, emissive, metalnessBias, roughnessBias)
// ---------------------------------------------------------------------------

/** A packed `aMask` value. Immutable so the constants below cannot be aliased. */
type Mask = readonly [number, number, number, number];

/** Bare bone-white hull plate — the default read of every big surface. */
const M_PLATE: Mask = [0.0, 0.0, 0.30, 0.12];
/** Slightly darker / rougher plate, used to break up value across a big flank. */
const M_PLATE_B: Mask = [0.0, 0.0, 0.22, 0.34];
/** Saturated faction stripe. Used sparingly: chevrons, deck edges, fin tips. */
const M_PAINT: Mask = [0.95, 0.0, 0.26, 0.18];
/** Faction trim — half-strength paint for panel borders and registry blocks. */
const M_TRIM: Mask = [0.5, 0.0, 0.3, 0.22];
/** Recessed graphite: trench floors, greeble bodies, cavity structure. */
const M_DARK: Mask = [0.0, 0.0, 0.12, 0.62];
/** Raw exposed machined metal: rails, barrels, gimbals, gantries. */
const M_METAL: Mask = [0.0, 0.0, 0.92, -0.35];
/** Cockpit / bridge glazing — near-black, very polished, faint self-light. */
const M_GLASS: Mask = [0.0, 0.10, 0.05, -0.92];
/** Warm interior window glow — the workhorse for "there are people in there". */
const M_WINDOW: Mask = [0.0, 1.0, 0.0, -0.5];
/** Hangar bay interior: hot, slightly rougher so it bleeds rather than mirrors. */
const M_BAY: Mask = [0.0, 0.85, 0.05, 0.25];
/** Team-coloured navigation / anticollision light. Paint + emissive together. */
const M_NAV: Mask = [1.0, 1.0, 0.0, -0.4];
/** Engine bell throat — incandescent core, allowed to blow out through bloom. */
const M_ENGINE: Mask = [0.0, 1.0, 0.15, -0.1];
/** Engine bell inner liner — hot but falling off toward the lip. */
const M_ENGINE_LIP: Mask = [0.0, 0.45, 0.55, -0.15];
/** Radiator panel: matte, non-metal, runs slightly warm. */
const M_RADIATOR: Mask = [0.0, 0.12, 0.05, 0.85];

// ---------------------------------------------------------------------------
// Small vector helpers (build-time only; geometry construction happens once at
// load, so short-lived tuples here cost nothing at runtime)
// ---------------------------------------------------------------------------

type V3 = readonly [number, number, number];
type V2 = readonly [number, number];

const ORIGIN: V3 = [0, 0, 0];
const AX_X: V3 = [1, 0, 0];
const AX_Y: V3 = [0, 1, 0];
const AX_Z: V3 = [0, 0, 1];

function v3(x: number, y: number, z: number): V3 { return [x, y, z]; }
function add(a: V3, b: V3, s = 1): V3 { return [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]; }
function sub(a: V3, b: V3): V3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function mul(a: V3, s: number): V3 { return [a[0] * s, a[1] * s, a[2] * s]; }
function neg(a: V3): V3 { return [-a[0], -a[1], -a[2]]; }
function dot(a: V3, b: V3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a: V3, b: V3): V3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function len(a: V3): number { return Math.hypot(a[0], a[1], a[2]); }
function norm(a: V3): V3 { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function lerp3(a: V3, b: V3, t: number): V3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
function lerp(a: number, b: number, t: number): number { return a + (b - a) * t; }
function clamp(v: number, a: number, b: number): number { return v < a ? a : v > b ? b : v; }

/** Any two unit vectors perpendicular to `d` (and to each other). */
function perpBasis(d: V3): [V3, V3] {
  const up: V3 = Math.abs(d[1]) > 0.92 ? AX_Z : AX_Y;
  const u = norm(cross(up, d));
  const v = norm(cross(d, u));
  return [u, v];
}

// ---------------------------------------------------------------------------
// Mesh accumulator
// ---------------------------------------------------------------------------

/** UVs are only used for decals; 1 tile = 24 m keeps stencils a sane size. */
const UV_SCALE = 1 / 24;

/**
 * Growable triangle soup that emits the exact attribute set the renderer wants.
 *
 * Vertices are NOT welded: hard-surface hulls want crisp per-face normals, and
 * welding would smear plate steps into mush. The loft is the one exception and
 * shares vertices explicitly (see `loft`).
 */
class Mesh {
  readonly pos: number[] = [];
  readonly nrm: number[] = [];
  readonly uv: number[] = [];
  readonly msk: number[] = [];
  readonly occ: number[] = [];
  readonly idx: number[] = [];

  /** Push one vertex; UV is derived triplanar-style from the dominant normal axis. */
  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, m: Mask, ao: number): number {
    const i = this.pos.length / 3;
    this.pos.push(x, y, z);
    this.nrm.push(nx, ny, nz);
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    if (ax >= ay && ax >= az) this.uv.push(z * UV_SCALE, y * UV_SCALE);
    else if (ay >= az) this.uv.push(x * UV_SCALE, z * UV_SCALE);
    else this.uv.push(x * UV_SCALE, y * UV_SCALE);
    this.msk.push(m[0], m[1], m[2], m[3]);
    this.occ.push(ao);
    return i;
  }

  tri(a: number, b: number, c: number): void { this.idx.push(a, b, c); }
  quad(a: number, b: number, c: number, d: number): void { this.idx.push(a, b, c, a, c, d); }

  /** Triangles emitted so far — the budget governor reads this every pass. */
  get tris(): number { return this.idx.length / 3; }

  /**
   * Finalise. `targetLength` rescales Z so the bounding box spans exactly
   * `-length/2 .. +length/2`, which is the contract in registry.ts. The
   * correction is always within a fraction of a percent, so normals are
   * fixed up with the inverse-transpose scale and renormalised.
   */
  toGeometry(targetLength: number): THREE.BufferGeometry {
    let zMin = Infinity;
    let zMax = -Infinity;
    for (let i = 2; i < this.pos.length; i += 3) {
      const z = this.pos[i];
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;
    }
    const span = zMax - zMin;
    if (span > 1e-3) {
      const k = targetLength / span;
      const mid = (zMax + zMin) * 0.5;
      if (Math.abs(k - 1) < 0.25) {
        const ik = 1 / k;
        for (let i = 0; i < this.pos.length; i += 3) {
          this.pos[i + 2] = (this.pos[i + 2] - mid) * k;
          const nx = this.nrm[i], ny = this.nrm[i + 1], nz = this.nrm[i + 2] * ik;
          const l = Math.hypot(nx, ny, nz) || 1;
          this.nrm[i] = nx / l; this.nrm[i + 1] = ny / l; this.nrm[i + 2] = nz / l;
        }
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.pos), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(this.nrm), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(this.uv), 2));
    g.setAttribute('aMask', new THREE.BufferAttribute(new Float32Array(this.msk), 4));
    g.setAttribute('aAO', new THREE.BufferAttribute(new Float32Array(this.occ), 1));
    const vcount = this.pos.length / 3;
    g.setIndex(new THREE.BufferAttribute(
      vcount > 65535 ? new Uint32Array(this.idx) : new Uint16Array(this.idx), 1,
    ));
    g.computeBoundingBox();
    g.computeBoundingSphere();
    return g;
  }
}

/** Everything a builder needs, threaded through instead of using globals. */
interface Ctx {
  m: Mesh;
  rng: Rng;
  lod: 0 | 1 | 2;
  /** Feature-count multiplier for this LOD (1 / 0.34 / 0.1). */
  d: number;
  /** Triangle budget for this LOD from `LOD_BUDGET`. */
  budget: number;
  /** Default radial segments for round primitives. */
  seg: number;
  spec: ShipSpec;
}

/** Triangles still available before we blow the LOD budget. */
function room(c: Ctx): number { return c.budget - c.m.tris; }
/**
 * Guard for optional structure groups. Builders order their work
 * essential -> nice-to-have -> dressing and gate the middle tier on this, so a
 * tight LOD sheds gantries and antenna forests instead of blowing the budget.
 */
function has(c: Ctx, tris: number): boolean { return room(c) > tris; }
/** Scale a feature count by the LOD detail multiplier (never below 1 if > 0). */
function n(c: Ctx, count: number): number {
  const v = Math.round(count * c.d);
  return count > 0 ? Math.max(1, v) : 0;
}

// ---------------------------------------------------------------------------
// PRIMITIVES
// ---------------------------------------------------------------------------

/** Newell normal — robust for the mildly non-planar quads a loft produces. */
function newell(p0: V3, p1: V3, p2: V3, p3: V3): V3 {
  const p = [p0, p1, p2, p3];
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < 4; i++) {
    const a = p[i], b = p[(i + 1) & 3];
    nx += (a[1] - b[1]) * (a[2] + b[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return norm([nx, ny, nz]);
}

/**
 * One flat quad. If `out` is supplied the winding is auto-corrected so the
 * face points that way — that removes an entire class of "black triangle"
 * bugs from every call site below.
 */
function quadFace(
  m: Mesh, p0: V3, p1: V3, p2: V3, p3: V3, out: V3 | null, mask: Mask,
  a0: number, a1 = a0, a2 = a0, a3 = a0,
): void {
  let nv = newell(p0, p1, p2, p3);
  let flip = false;
  if (out && dot(nv, out) < 0) { nv = neg(nv); flip = true; }
  const i0 = m.vert(p0[0], p0[1], p0[2], nv[0], nv[1], nv[2], mask, a0);
  const i1 = m.vert(p1[0], p1[1], p1[2], nv[0], nv[1], nv[2], mask, a1);
  const i2 = m.vert(p2[0], p2[1], p2[2], nv[0], nv[1], nv[2], mask, a2);
  const i3 = m.vert(p3[0], p3[1], p3[2], nv[0], nv[1], nv[2], mask, a3);
  if (flip) m.quad(i0, i3, i2, i1); else m.quad(i0, i1, i2, i3);
}

/** One flat triangle, same winding-correction contract as `quadFace`. */
function triFace(m: Mesh, p0: V3, p1: V3, p2: V3, out: V3 | null, mask: Mask, ao: number): void {
  let nv = norm(cross(sub(p1, p0), sub(p2, p0)));
  let flip = false;
  if (out && dot(nv, out) < 0) { nv = neg(nv); flip = true; }
  const i0 = m.vert(p0[0], p0[1], p0[2], nv[0], nv[1], nv[2], mask, ao);
  const i1 = m.vert(p1[0], p1[1], p1[2], nv[0], nv[1], nv[2], mask, ao);
  const i2 = m.vert(p2[0], p2[1], p2[2], nv[0], nv[1], nv[2], mask, ao);
  if (flip) m.tri(i0, i2, i1); else m.tri(i0, i1, i2);
}

/**
 * Oriented box. `ax`/`ay`/`az` are HALF-EXTENT VECTORS, so a rotated greeble is
 * just three rotated axes — no matrices, no quaternions, no allocation churn.
 * 12 triangles. `aoBot` darkens the -ay face, which is what sells contact
 * shadowing where a greeble meets the hull.
 */
function boxAxes(m: Mesh, c: V3, ax: V3, ay: V3, az: V3, mask: Mask, ao: number, aoBot = ao * 0.55): void {
  const P = (sx: number, sy: number, sz: number): V3 => [
    c[0] + ax[0] * sx + ay[0] * sy + az[0] * sz,
    c[1] + ax[1] * sx + ay[1] * sy + az[1] * sz,
    c[2] + ax[2] * sx + ay[2] * sy + az[2] * sz,
  ];
  const nx = norm(ax), ny = norm(ay), nz = norm(az);
  quadFace(m, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), nz, mask, ao);
  quadFace(m, P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), neg(nz), mask, ao * 0.9);
  quadFace(m, P(1, -1, -1), P(1, -1, 1), P(1, 1, 1), P(1, 1, -1), nx, mask, ao);
  quadFace(m, P(-1, -1, 1), P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), neg(nx), mask, ao);
  quadFace(m, P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), P(-1, 1, -1), ny, mask, ao);
  quadFace(m, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), neg(ny), mask, aoBot);
}

/** Axis-aligned box from centre + half extents. */
function box(m: Mesh, cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, mask: Mask, ao: number, aoBot?: number): void {
  boxAxes(m, [cx, cy, cz], [hx, 0, 0], [0, hy, 0], [0, 0, hz], mask, ao, aoBot);
}

/**
 * Cone/cylinder shell along an arbitrary axis. `inward` flips the normals,
 * which is how tunnel and engine-bell interiors are built (you must be able to
 * see the far wall from inside the mouth).
 */
function tube(
  m: Mesh, base: V3, dir: V3, length: number, r0: number, r1: number, seg: number,
  mask: Mask, ao: number, cap0 = false, cap1 = false, inward = false,
): void {
  const d = norm(dir);
  const [u, v] = perpBasis(d);
  const tip = add(base, d, length);
  const TAU = Math.PI * 2;
  for (let k = 0; k < seg; k++) {
    const a0 = (k / seg) * TAU, a1 = ((k + 1) / seg) * TAU, am = ((k + 0.5) / seg) * TAU;
    const r0x = add(mul(u, Math.cos(a0)), mul(v, Math.sin(a0)));
    const r1x = add(mul(u, Math.cos(a1)), mul(v, Math.sin(a1)));
    const rm = add(mul(u, Math.cos(am)), mul(v, Math.sin(am)));
    const p0 = add(base, r0x, r0), p1 = add(base, r1x, r0);
    const q1 = add(tip, r1x, r1), q0 = add(tip, r0x, r1);
    // Slope-corrected outward: radial, tilted by the taper of the cone.
    const slope = (r0 - r1) / Math.max(length, 1e-4);
    const outv = norm(add(rm, d, slope));
    quadFace(m, p0, p1, q1, q0, inward ? neg(outv) : outv, mask, ao);
  }
  if (cap0) disc(m, base, inward ? d : neg(d), r0, seg, mask, ao * 0.8);
  if (cap1) disc(m, tip, inward ? neg(d) : d, r1, seg, mask, ao * 0.8);
}

/** Flat capped disc facing `dir`. Triangle fan, `seg` triangles. */
function disc(m: Mesh, c: V3, dir: V3, r: number, seg: number, mask: Mask, ao: number): void {
  const d = norm(dir);
  const [u, v] = perpBasis(d);
  const TAU = Math.PI * 2;
  const ci = m.vert(c[0], c[1], c[2], d[0], d[1], d[2], mask, ao);
  const ring: number[] = [];
  for (let k = 0; k < seg; k++) {
    const a = (k / seg) * TAU;
    const p = add(c, add(mul(u, Math.cos(a)), mul(v, Math.sin(a))), r);
    ring.push(m.vert(p[0], p[1], p[2], d[0], d[1], d[2], mask, ao));
  }
  for (let k = 0; k < seg; k++) m.tri(ci, ring[k], ring[(k + 1) % seg]);
}

/** Low-poly hemisphere — sensor domes, radomes, bridge blisters. */
function dome(m: Mesh, c: V3, up: V3, r: number, seg: number, rings: number, mask: Mask, ao: number): void {
  const d = norm(up);
  const [u, v] = perpBasis(d);
  const TAU = Math.PI * 2;
  const pt = (ri: number, si: number): V3 => {
    const phi = (ri / rings) * (Math.PI * 0.5);
    const a = (si / seg) * TAU;
    const cr = Math.cos(phi) * r, cy = Math.sin(phi) * r;
    return add(add(c, d, cy), add(mul(u, Math.cos(a)), mul(v, Math.sin(a))), cr);
  };
  for (let ri = 0; ri < rings; ri++) {
    for (let si = 0; si < seg; si++) {
      const p0 = pt(ri, si), p1 = pt(ri, si + 1), p2 = pt(ri + 1, si + 1), p3 = pt(ri + 1, si);
      const mid = mul(add(add(p0, p1), add(p2, p3)), 0.25);
      const outv = norm(sub(mid, c));
      if (ri === rings - 1) triFace(m, p0, p1, add(c, d, r), outv, mask, ao);
      else quadFace(m, p0, p1, p2, p3, outv, mask, ao);
    }
  }
}

// ---------------------------------------------------------------------------
// LOFT — the primary hull volume
// ---------------------------------------------------------------------------

/** One cross-section station along Z. `sx`/`sy` scale the unit profile. */
interface Station {
  z: number;
  sx: number;
  sy: number;
  /** Vertical offset of the section centre — this is what bends a keel. */
  yOff: number;
  /** Lateral offset — used to make asymmetric hulls. */
  xOff: number;
}

/** Keyframe form of a station, in normalised hull parameter t (0 = aft, 1 = nose). */
interface Key { t: number; sx: number; sy: number; yOff?: number; xOff?: number }

/**
 * Expand keyframes into `count` interpolated stations, always keeping the exact
 * keyframe parameters so hard structural breaks (a shoulder, a step in the
 * belly) stay crisp instead of being averaged away by uniform sampling.
 */
function stations(keys: readonly Key[], count: number, halfLen: number): Station[] {
  const ts: number[] = [];
  for (const k of keys) ts.push(k.t);
  for (let i = 0; i <= count; i++) ts.push(i / count);
  ts.sort((a, b) => a - b);
  const out: Station[] = [];
  let prev = -1;
  for (const t of ts) {
    if (t - prev < 1e-4) continue;
    prev = t;
    let a = keys[0], b = keys[keys.length - 1];
    for (let i = 0; i < keys.length - 1; i++) {
      if (t >= keys[i].t && t <= keys[i + 1].t) { a = keys[i]; b = keys[i + 1]; break; }
    }
    const span = b.t - a.t;
    const f = span > 1e-6 ? (t - a.t) / span : 0;
    out.push({
      z: (t * 2 - 1) * halfLen,
      sx: lerp(a.sx, b.sx, f),
      sy: lerp(a.sy, b.sy, f),
      yOff: lerp(a.yOff ?? 0, b.yOff ?? 0, f),
      xOff: lerp(a.xOff ?? 0, b.xOff ?? 0, f),
    });
  }
  return out;
}

/**
 * Mirror a half-profile (given right-side-only, bottom to top) into a closed
 * loop. Cross sections are authored as half sections so a notch only has to be
 * described once and the hull stays bilaterally symmetric where it should be.
 */
function mirrorProfile(half: readonly V2[]): V2[] {
  const out: V2[] = half.slice();
  for (let i = half.length - 1; i >= 0; i--) {
    const p = half[i];
    if (Math.abs(p[0]) < 1e-4) continue;
    out.push([-p[0], p[1]]);
  }
  return out;
}

/** Decimate a profile for lower LODs while always keeping the extreme points. */
function decimate(profile: readonly V2[], lod: 0 | 1 | 2): V2[] {
  if (lod === 0) return profile.slice();
  const step = lod === 1 ? 1 : 2;
  if (step === 1) return profile.slice();
  const out: V2[] = [];
  for (let i = 0; i < profile.length; i += step) out.push(profile[i]);
  return out.length >= 5 ? out : profile.slice();
}

/**
 * A skinned lofted surface plus a bilinear sampler.
 *
 * The sampler is the backbone of stage 3: every plate, greeble, window and
 * catwalk is placed by asking the skin "where is the hull at station s, ring
 * index i, and which way does it face?". Because `dsFor`/`diFor` convert
 * METRES into parameter deltas, a dresser can say "a 3 m plate" and get a 3 m
 * plate whether it is on a frigate or on the Mothership.
 */
class Skin {
  constructor(
    readonly rings: V3[][],
    readonly norms: V3[][],
  ) {}

  get ns(): number { return this.rings.length; }
  get nr(): number { return this.rings[0].length; }

  private wrapI(i: number): number { const k = this.nr; return ((i % k) + k) % k; }

  /** Bilinear surface point; `s` clamps, `i` wraps around the section. */
  pt(s: number, i: number): V3 {
    const s0 = clamp(Math.floor(s), 0, this.ns - 1);
    const s1 = clamp(s0 + 1, 0, this.ns - 1);
    const sf = clamp(s - s0, 0, 1);
    const i0 = Math.floor(i);
    const if_ = i - i0;
    const a = this.wrapI(i0), b = this.wrapI(i0 + 1);
    const p0 = lerp3(this.rings[s0][a], this.rings[s0][b], if_);
    const p1 = lerp3(this.rings[s1][a], this.rings[s1][b], if_);
    return lerp3(p0, p1, sf);
  }

  /** Bilinear surface normal (renormalised). */
  nm(s: number, i: number): V3 {
    const s0 = clamp(Math.floor(s), 0, this.ns - 1);
    const s1 = clamp(s0 + 1, 0, this.ns - 1);
    const sf = clamp(s - s0, 0, 1);
    const i0 = Math.floor(i);
    const if_ = i - i0;
    const a = this.wrapI(i0), b = this.wrapI(i0 + 1);
    const p0 = lerp3(this.norms[s0][a], this.norms[s0][b], if_);
    const p1 = lerp3(this.norms[s1][a], this.norms[s1][b], if_);
    return norm(lerp3(p0, p1, sf));
  }

  /** Station-parameter delta that spans ~`metres` along the hull axis at (s,i). */
  dsFor(s: number, i: number, metres: number): number {
    const a = this.pt(s, i), b = this.pt(Math.min(s + 1, this.ns - 1), i);
    return metres / Math.max(len(sub(b, a)), 1e-3);
  }

  /** Ring-parameter delta that spans ~`metres` around the section at (s,i). */
  diFor(s: number, i: number, metres: number): number {
    const a = this.pt(s, i), b = this.pt(s, i + 1);
    return metres / Math.max(len(sub(b, a)), 1e-3);
  }
}

/**
 * Skin a profile along a station list.
 *
 * Vertices ARE shared here (unlike everything else in this file) so the hull
 * shades as one continuous surface; the crisp hard-surface reading comes from
 * the plate steps laid on top in stage 3, not from faceting the base volume.
 *
 * `aoRing` bakes cavity occlusion per profile index — points that sit further
 * inside the section (the trench notches) get darker, which is what makes the
 * longitudinal trenches read as deep grooves rather than painted lines.
 */
function loft(
  ctx: Ctx, profile: readonly V2[], st: readonly Station[], mask: Mask,
  opts: { capNose?: boolean; capTail?: boolean; aoBias?: number } = {},
): Skin {
  const m = ctx.m;
  const nr = profile.length;
  const ns = st.length;

  // Cavity AO from how deeply a profile point is recessed relative to the
  // section's outer envelope. Notch points end up dark, corners stay bright.
  let rMax = 1e-4;
  for (const p of profile) rMax = Math.max(rMax, Math.hypot(p[0], p[1]));
  const aoRing: number[] = [];
  for (const p of profile) {
    const r = Math.hypot(p[0], p[1]) / rMax;
    aoRing.push(clamp(0.34 + 0.66 * ((r - 0.62) / 0.38), 0.3, 1) * (opts.aoBias ?? 1));
  }

  const rings: V3[][] = [];
  for (let s = 0; s < ns; s++) {
    const q = st[s];
    const ring: V3[] = [];
    for (let i = 0; i < nr; i++) {
      ring.push([q.xOff + profile[i][0] * q.sx, q.yOff + profile[i][1] * q.sy, q.z]);
    }
    rings.push(ring);
  }

  // Per-vertex normals from the two surface tangents, with an outward check
  // against the section axis so a concave notch never inverts.
  const norms: V3[][] = [];
  for (let s = 0; s < ns; s++) {
    const ring: V3[] = [];
    for (let i = 0; i < nr; i++) {
      const ip = (i + 1) % nr, im = (i - 1 + nr) % nr;
      const tR = sub(rings[s][ip], rings[s][im]);
      const tS = sub(rings[Math.min(s + 1, ns - 1)][i], rings[Math.max(s - 1, 0)][i]);
      let nv = cross(tS, tR);
      if (len(nv) < 1e-6) nv = [profile[i][0], profile[i][1], 0];
      nv = norm(nv);
      const q = st[s];
      let ref: V3 = [rings[s][i][0] - q.xOff, rings[s][i][1] - q.yOff, 0];
      if (len(ref) < 1e-3) ref = [profile[i][0], profile[i][1], 0.35];
      if (dot(nv, ref) < 0) nv = neg(nv);
      ring.push(nv);
    }
    norms.push(ring);
  }

  // Emit shared vertices, then quads with winding matched to the vertex normals.
  const grid: number[][] = [];
  for (let s = 0; s < ns; s++) {
    const row: number[] = [];
    for (let i = 0; i < nr; i++) {
      const p = rings[s][i], nv = norms[s][i];
      row.push(m.vert(p[0], p[1], p[2], nv[0], nv[1], nv[2], mask, aoRing[i]));
    }
    grid.push(row);
  }
  for (let s = 0; s < ns - 1; s++) {
    for (let i = 0; i < nr; i++) {
      const ip = (i + 1) % nr;
      const i0 = grid[s][i], i1 = grid[s + 1][i], i2 = grid[s + 1][ip], i3 = grid[s][ip];
      const fn = newell(rings[s][i], rings[s + 1][i], rings[s + 1][ip], rings[s][ip]);
      const avg = norm(add(add(norms[s][i], norms[s + 1][i]), add(norms[s + 1][ip], norms[s][ip])));
      if (dot(fn, avg) >= 0) m.quad(i0, i1, i2, i3); else m.quad(i0, i3, i2, i1);
    }
  }

  const skin = new Skin(rings, norms);

  if (opts.capNose !== false) capRing(m, rings[ns - 1], AX_Z, mask, 0.9);
  if (opts.capTail !== false) capRing(m, rings[0], neg(AX_Z), M_DARK, 0.42);

  return skin;
}

/** Close a ring with a triangle fan to its centroid. */
function capRing(m: Mesh, ring: readonly V3[], out: V3, mask: Mask, ao: number): void {
  let cx = 0, cy = 0, cz = 0;
  for (const p of ring) { cx += p[0]; cy += p[1]; cz += p[2]; }
  const k = ring.length;
  const c: V3 = [cx / k, cy / k, cz / k];
  for (let i = 0; i < k; i++) triFace(m, c, ring[i], ring[(i + 1) % k], out, mask, ao);
}

// ---------------------------------------------------------------------------
// DRESSERS — everything below places features sized in METRES
// ---------------------------------------------------------------------------

/**
 * A raised hull plate lifted off the skin.
 *
 * This is the single highest-value primitive in the file: 10 triangles buys a
 * real silhouette step with its own contact shadow, and a few thousand of them
 * is what turns a smooth loft into two kilometres of armoured warship.
 */
function plate(
  ctx: Ctx, sk: Skin, s0: number, s1: number, i0: number, i1: number, h: number,
  mask: Mask, ao: number,
): void {
  const m = ctx.m;
  const b00 = sk.pt(s0, i0), b10 = sk.pt(s1, i0), b11 = sk.pt(s1, i1), b01 = sk.pt(s0, i1);
  const nv = norm(add(add(sk.nm(s0, i0), sk.nm(s1, i0)), add(sk.nm(s1, i1), sk.nm(s0, i1))));
  // Lift the base a hair so the plate never z-fights with the skin it sits on.
  const e = 0.06;
  const p00 = add(b00, nv, e), p10 = add(b10, nv, e), p11 = add(b11, nv, e), p01 = add(b01, nv, e);
  const t00 = add(p00, nv, h), t10 = add(p10, nv, h), t11 = add(p11, nv, h), t01 = add(p01, nv, h);
  const c = mul(add(add(p00, p11), add(p10, p01)), 0.25);
  quadFace(m, t00, t10, t11, t01, nv, mask, ao);
  const side = (a: V3, b: V3, ta: V3, tb: V3): void => {
    const mid = mul(add(a, b), 0.5);
    quadFace(m, a, b, tb, ta, norm(sub(mid, c)), mask, ao * 0.6, ao * 0.6, ao, ao);
  };
  side(p00, p10, t00, t10);
  side(p10, p11, t10, t11);
  side(p11, p01, t11, t01);
  side(p01, p00, t01, t00);
}

/** A small oriented greeble box sitting on the skin, sized in metres. */
function greeble(
  ctx: Ctx, sk: Skin, s: number, i: number, alongZ: number, alongRing: number, h: number,
  mask: Mask, ao: number,
): void {
  const p = sk.pt(s, i);
  const nv = sk.nm(s, i);
  const ds = sk.dsFor(s, i, 1), di = sk.diFor(s, i, 1);
  let tS = sub(sk.pt(s + ds, i), p);
  let tI = sub(sk.pt(s, i + di), p);
  if (len(tS) < 1e-4) tS = AX_Z;
  if (len(tI) < 1e-4) tI = AX_X;
  tS = norm(tS); tI = norm(sub(tI, mul(tS, dot(tI, tS))));
  boxAxes(ctx.m, add(p, nv, h * 0.5), mul(tI, alongRing * 0.5), mul(nv, h * 0.5), mul(tS, alongZ * 0.5), mask, ao);
}

/** A single lit window/porthole quad floated just off the hull. */
function windowQuad(ctx: Ctx, sk: Skin, s: number, i: number, wZ: number, wR: number, mask: Mask = M_WINDOW): void {
  const ds = sk.dsFor(s, i, wZ) * 0.5, di = sk.diFor(s, i, wR) * 0.5;
  const nv = sk.nm(s, i);
  const p0 = add(sk.pt(s - ds, i - di), nv, 0.16);
  const p1 = add(sk.pt(s + ds, i - di), nv, 0.16);
  const p2 = add(sk.pt(s + ds, i + di), nv, 0.16);
  const p3 = add(sk.pt(s - ds, i + di), nv, 0.16);
  quadFace(ctx.m, p0, p1, p2, p3, nv, mask, 1.0);
}

/**
 * A run of windows along the hull at a fixed ring index.
 *
 * Window pitch is fixed in metres (default 6 m), so a longer deck simply gets
 * more windows — the constant-feature-size rule again, and the cheapest way
 * (2 tris each) to make a hull feel inhabited and enormous.
 */
function windowRun(
  ctx: Ctx, sk: Skin, sFrom: number, sTo: number, i: number, pitchM: number,
  wZ = 2.2, wR = 1.4, mask: Mask = M_WINDOW,
): void {
  const step = Math.max(sk.dsFor(sFrom, i, pitchM), 1e-4);
  const count = Math.min(Math.floor((sTo - sFrom) / step), 400);
  for (let k = 0; k <= count; k++) {
    if (room(ctx) < 24) return;
    windowQuad(ctx, sk, sFrom + k * step, i, wZ, wR, mask);
  }
}

/**
 * Free-floating window band on a flat surface (superstructure, decks, towers).
 * Two triangles per window — deliberately flat, because a lit window is read
 * entirely by its emissive value and paying 12 triangles for a box would eat
 * budget that plate steps use far better.
 */
function windowStrip(
  ctx: Ctx, from: V3, to: V3, out: V3, up: V3, count: number, w: number, h: number,
  mask: Mask = M_WINDOW,
): void {
  const dir = sub(to, from);
  const u = norm(dir);
  const o = norm(out), vu = norm(up);
  for (let k = 0; k < count; k++) {
    if (room(ctx) < 8) return;
    const t = (k + 0.5) / count;
    const c = add(add(from, dir, t), o, 0.14);
    const a = mul(u, w * 0.5), b = mul(vu, h * 0.5);
    quadFace(ctx.m, sub(sub(c, a), b), sub(add(c, a), b), add(add(c, a), b), add(sub(c, a), b), o, mask, 1);
  }
}

/**
 * Turret assembly: sunken barbette, turntable, faceted housing, mantlet and
 * barrels, plus a handful of greebles so it survives a close-up. Every entry
 * in `SHIP_SPECS[cls].hardpoints` gets one of these, so the sim's muzzle
 * positions coincide with real modelled hardware.
 */
function turret(ctx: Ctx, pos: V3, size: number, up: V3, fwd: V3, kind: string): void {
  const m = ctx.m;
  const u = norm(up);
  let f = norm(sub(fwd, mul(u, dot(fwd, u))));
  if (len(f) < 0.2) f = norm(sub(AX_Z, mul(u, dot(AX_Z, u))));
  const r = norm(cross(f, u));
  const seg = ctx.lod === 0 ? 12 : ctx.lod === 1 ? 8 : 6;
  const s = size;

  // Barbette sunk into the hull, with a machined turntable lip on top.
  tube(m, add(pos, u, -s * 0.55), u, s * 0.75, s * 1.3, s * 1.16, seg, M_DARK, 0.5, false, false);
  tube(m, add(pos, u, s * 0.2), u, s * 0.2, s * 1.1, s * 1.02, seg, M_METAL, 0.75, false, true);

  if (ctx.lod === 2) {
    // LOD2: keep the silhouette (a block and a barrel) and nothing else — but
    // paint the housing, because at LOD2 range faction colour is the only way
    // a player tells two fleets apart.
    boxAxes(m, add(pos, u, s * 0.6), mul(r, s * 0.85), mul(u, s * 0.45), mul(f, s * 0.95), M_PAINT, 0.85);
    tube(m, add(add(pos, u, s * 0.65), f, s * 0.7), f, s * 2.2, s * 0.2, s * 0.15, 5, M_METAL, 0.8, false, true);
    return;
  }

  const hubC = add(pos, u, s * 0.62);
  // Faceted housing: a main block plus a sloped forward mantlet cheek.
  boxAxes(m, hubC, mul(r, s * 0.88), mul(u, s * 0.46), mul(f, s * 0.98), M_PLATE, 0.9);
  boxAxes(m, add(add(hubC, f, s * 0.86), u, -s * 0.06), mul(r, s * 0.62), mul(u, s * 0.34), mul(f, s * 0.3), M_PLATE_B, 0.85);
  boxAxes(m, add(hubC, f, -s * 0.98), mul(r, s * 0.7), mul(u, s * 0.38), mul(f, s * 0.28), M_DARK, 0.6);
  // Faction stripe on the housing shoulder so turrets read as team hardware.
  boxAxes(m, add(add(hubC, u, s * 0.47), f, -s * 0.2), mul(r, s * 0.86), mul(u, 0.14), mul(f, s * 0.3), M_PAINT, 1);

  const barrels = kind === 'flak' ? 3 : kind === 'ion' ? 1 : 2;
  const bLen = kind === 'ion' ? s * 3.4 : kind === 'flak' ? s * 1.9 : s * 2.9;
  const bR = kind === 'ion' ? s * 0.3 : s * 0.155;
  for (let b = 0; b < barrels; b++) {
    const off = barrels === 1 ? 0 : (b / (barrels - 1) - 0.5) * s * 0.82;
    const base = add(add(hubC, r, off), f, s * 0.9);
    tube(m, base, f, bLen, bR, bR * 0.86, seg >> 1 || 5, M_METAL, 0.85, false, true);
    // Muzzle brake + a dark bore so the barrel tip is not a flat metal disc.
    tube(m, add(base, f, bLen * 0.86), f, bLen * 0.16, bR * 1.35, bR * 1.2, seg >> 1 || 5, M_DARK, 0.7);
    disc(m, add(base, f, bLen * 0.995), f, bR * 0.62, 5, M_DARK, 0.2);
    // Recoil sleeve.
    tube(m, add(base, f, -bLen * 0.06), f, bLen * 0.26, bR * 1.5, bR * 1.42, seg >> 1 || 5, M_DARK, 0.62);
  }

  if (ctx.lod === 0) {
    // Ammo hoist, rangefinder ears, ladder rungs, blast vents — the stuff that
    // stops a turret from looking like a cylinder with a stick in it.
    boxAxes(m, add(add(hubC, r, s * 0.9), u, s * 0.1), mul(r, s * 0.14), mul(u, s * 0.3), mul(f, s * 0.5), M_DARK, 0.55);
    boxAxes(m, add(add(hubC, r, -s * 0.9), u, s * 0.1), mul(r, s * 0.14), mul(u, s * 0.3), mul(f, s * 0.5), M_DARK, 0.55);
    dome(m, add(add(hubC, u, s * 0.46), f, s * 0.35), u, s * 0.2, 8, 3, M_GLASS, 0.9);
    const rr = ctx.rng;
    for (let k = 0; k < 5; k++) {
      const px = rr.range(-0.7, 0.7), pz = rr.range(-0.8, 0.6);
      boxAxes(m, add(add(add(hubC, r, px * s), f, pz * s), u, s * 0.47),
        mul(r, rr.range(0.6, 1.8)), mul(u, rr.range(0.3, 1.1)), mul(f, rr.range(0.6, 2.0)), M_DARK, 0.62);
    }
    // Anticollision light on the housing roof.
    boxAxes(m, add(add(hubC, u, s * 0.5), f, -s * 0.6), mul(r, 0.5), mul(u, 0.5), mul(f, 0.5), M_NAV, 1);
  }
}

/**
 * Engine bell: armoured housing, flared skirt, an inward-facing incandescent
 * liner and a white-hot throat disc, ringed with gimbal actuators and cooling
 * ribs. `pos`/`radius` come straight from `SHIP_SPECS[cls].engines` so plume FX
 * spawn exactly at the nozzle exit.
 */
function engineBell(ctx: Ctx, pos: V3, radius: number, aft: V3 = neg(AX_Z)): void {
  const m = ctx.m;
  const R = radius;
  const d = norm(aft);
  const [u, v] = perpBasis(d);
  // Big bells deserve more segments; a 62 m Mothership nozzle must not facet.
  const seg = ctx.lod === 2 ? 7 : ctx.lod === 1 ? 12 : R > 30 ? 26 : R > 12 ? 20 : 16;

  // Thrust housing buried in the hull, then the flared skirt.
  tube(m, add(pos, d, -R * 1.5), d, R * 1.3, R * 1.02, R * 1.24, seg, M_PLATE_B, 0.7);
  tube(m, add(pos, d, -R * 0.24), d, R * 1.0, R * 1.24, R * 1.02, seg, M_METAL, 0.8);
  // Inward-facing liner: this is what you see when you look up the pipe.
  tube(m, add(pos, d, -R * 0.3), d, R * 1.06, R * 0.96, R * 0.72, seg, M_ENGINE_LIP, 0.4, false, false, true);
  // Incandescent core, recessed so bloom bleeds out of a cavity, not a decal.
  tube(m, add(pos, d, -R * 1.0), d, R * 0.62, R * 0.7, R * 0.4, seg, M_ENGINE, 0.9, false, false, true);
  disc(m, add(pos, d, -R * 1.62), d, R * 0.42, seg, M_ENGINE, 1);
  // Lip ring — a crisp bright edge reads as heat-glazed metal.
  tube(m, add(pos, d, R * 0.74), d, R * 0.1, R * 1.03, R * 1.0, seg, M_METAL, 0.95, false, true);

  if (ctx.lod === 2) return;

  // Gimbal actuators and cooling ribs around the skirt.
  const ribs = ctx.lod === 0 ? (R > 30 ? 22 : 14) : 8;
  for (let k = 0; k < ribs; k++) {
    const a = (k / ribs) * Math.PI * 2;
    const rad = add(mul(u, Math.cos(a)), mul(v, Math.sin(a)));
    const c = add(add(pos, rad, R * 1.1), d, -R * 0.2);
    boxAxes(m, c, mul(rad, R * 0.14), mul(norm(cross(rad, d)), Math.min(1.6, R * 0.08)), mul(d, R * 0.62), M_DARK, 0.55);
  }
  const struts = ctx.lod === 0 ? 6 : 4;
  for (let k = 0; k < struts; k++) {
    const a = (k / struts) * Math.PI * 2 + 0.4;
    const rad = add(mul(u, Math.cos(a)), mul(v, Math.sin(a)));
    const c = add(add(pos, rad, R * 1.22), d, -R * 1.0);
    boxAxes(m, c, mul(rad, R * 0.22), mul(norm(cross(rad, d)), R * 0.1), mul(d, R * 0.4), M_METAL, 0.7);
  }
  if (ctx.lod === 0 && R > 8) {
    // Fuel/coolant runs feeding the bell from the hull.
    for (let k = 0; k < 4; k++) {
      const a = (k / 4) * Math.PI * 2 + 0.8;
      const rad = add(mul(u, Math.cos(a)), mul(v, Math.sin(a)));
      tube(m, add(add(pos, rad, R * 1.16), d, -R * 1.9), d, R * 1.9, R * 0.1, R * 0.09, 6, M_METAL, 0.6);
    }
  }
}

/**
 * A recessed hangar mouth with a lit interior.
 *
 * Modelled as a real cavity — lip frame, four receding inward-facing walls, a
 * glowing back wall and internal gantries — because a flat emissive rectangle
 * is exactly the "additive blob" failure the art director rejects.
 */
function hangarMouth(
  ctx: Ctx, c: V3, right: V3, up: V3, into: V3, hw: number, hh: number, depth: number,
): void {
  const m = ctx.m;
  const r = norm(right), u = norm(up), n = norm(into);
  const out = neg(n);
  const P = (x: number, y: number, z: number): V3 => add(add(add(c, r, x), u, y), n, z);

  // Lip frame — four raised rails around the opening.
  const lip = Math.max(1.2, Math.min(hw, hh) * 0.14);
  boxAxes(m, P(0, hh + lip, -lip * 0.4), mul(r, hw + lip * 2), mul(u, lip), mul(n, lip * 1.4), M_PLATE, 0.8);
  boxAxes(m, P(0, -hh - lip, -lip * 0.4), mul(r, hw + lip * 2), mul(u, lip), mul(n, lip * 1.4), M_PLATE, 0.8);
  boxAxes(m, P(hw + lip, 0, -lip * 0.4), mul(r, lip), mul(u, hh), mul(n, lip * 1.4), M_PLATE, 0.8);
  boxAxes(m, P(-hw - lip, 0, -lip * 0.4), mul(r, lip), mul(u, hh), mul(n, lip * 1.4), M_PLATE, 0.8);

  // Cavity walls, normals pointing inward so the interior is visible.
  quadFace(m, P(-hw, hh, 0), P(hw, hh, 0), P(hw, hh, depth), P(-hw, hh, depth), neg(u), M_DARK, 0.3, 0.3, 0.14, 0.14);
  quadFace(m, P(-hw, -hh, 0), P(hw, -hh, 0), P(hw, -hh, depth), P(-hw, -hh, depth), u, M_DARK, 0.45, 0.45, 0.2, 0.2);
  quadFace(m, P(hw, -hh, 0), P(hw, hh, 0), P(hw, hh, depth), P(hw, -hh, depth), neg(r), M_DARK, 0.34, 0.34, 0.16, 0.16);
  quadFace(m, P(-hw, -hh, 0), P(-hw, hh, 0), P(-hw, hh, depth), P(-hw, -hh, depth), r, M_DARK, 0.34, 0.34, 0.16, 0.16);
  // Lit back wall.
  quadFace(m, P(-hw, -hh, depth), P(hw, -hh, depth), P(hw, hh, depth), P(-hw, hh, depth), out, M_BAY, 1);

  if (ctx.lod === 2) return;

  // Interior structure: deck, overhead gantries, service rigs, guide lights.
  quadFace(m, P(-hw, -hh * 0.72, depth * 0.98), P(hw, -hh * 0.72, depth * 0.98), P(hw, -hh * 0.72, depth * 0.2), P(-hw, -hh * 0.72, depth * 0.2), u, M_DARK, 0.28);
  const bays = Math.max(2, n2(ctx, Math.round(hw / Math.max(6, hw * 0.18))));
  for (let k = 0; k < bays; k++) {
    const x = lerp(-hw * 0.86, hw * 0.86, bays === 1 ? 0.5 : k / (bays - 1));
    boxAxes(m, P(x, hh * 0.62, depth * 0.6), mul(r, Math.max(0.8, hw * 0.03)), mul(u, hh * 0.3), mul(n, depth * 0.36), M_DARK, 0.3);
    boxAxes(m, P(x, -hh * 0.55, depth * 0.45), mul(r, Math.max(0.8, hw * 0.05)), mul(u, hh * 0.1), mul(n, depth * 0.3), M_METAL, 0.4);
  }
  // Approach guide light rails top and bottom of the mouth.
  const lights = Math.max(3, n2(ctx, Math.round(hw / 5)));
  for (let k = 0; k < lights; k++) {
    const x = lerp(-hw * 0.92, hw * 0.92, k / (lights - 1));
    boxAxes(m, P(x, hh * 0.94, depth * 0.06), mul(r, 0.6), mul(u, 0.4), mul(n, 0.4), M_NAV, 1);
    boxAxes(m, P(x, -hh * 0.94, depth * 0.06), mul(r, 0.6), mul(u, 0.4), mul(n, 0.4), M_NAV, 1);
  }
}

/** LOD-scaled integer count helper for dressers that need at least 1. */
function n2(ctx: Ctx, count: number): number { return Math.max(1, Math.round(count * (ctx.lod === 0 ? 1 : ctx.lod === 1 ? 0.5 : 0.25))); }

/**
 * A through-hull launch tunnel: inward-facing walls, rib frames, runway strip
 * lights and lit mouths at both ends. This is the Carrier's signature feature.
 */
function launchTunnel(
  ctx: Ctx, from: V3, to: V3, right: V3, up: V3, hw: number, hh: number,
): void {
  const m = ctx.m;
  const axis = sub(to, from);
  const L = len(axis);
  const d = norm(axis);
  const r = norm(right), u = norm(up);
  const P = (x: number, y: number, t: number): V3 => add(add(add(from, d, L * t), r, x), u, y);

  quadFace(m, P(-hw, hh, 0), P(hw, hh, 0), P(hw, hh, 1), P(-hw, hh, 1), neg(u), M_DARK, 0.22);
  quadFace(m, P(-hw, -hh, 0), P(hw, -hh, 0), P(hw, -hh, 1), P(-hw, -hh, 1), u, M_DARK, 0.34);
  quadFace(m, P(hw, -hh, 0), P(hw, hh, 0), P(hw, hh, 1), P(hw, -hh, 1), neg(r), M_DARK, 0.26);
  quadFace(m, P(-hw, -hh, 0), P(-hw, hh, 0), P(-hw, hh, 1), P(-hw, -hh, 1), r, M_DARK, 0.26);

  // Rib frames every ~14 m keep the tunnel from reading as a smooth box.
  const ribs = Math.max(3, n2(ctx, Math.round(L / 14)));
  for (let k = 0; k < ribs; k++) {
    const t = (k + 0.5) / ribs;
    boxAxes(m, P(0, hh * 0.94, t), mul(r, hw), mul(u, hh * 0.06), mul(d, 0.9), M_METAL, 0.35);
    boxAxes(m, P(hw * 0.94, 0, t), mul(r, hw * 0.06), mul(u, hh), mul(d, 0.9), M_METAL, 0.35);
    boxAxes(m, P(-hw * 0.94, 0, t), mul(r, hw * 0.06), mul(u, hh), mul(d, 0.9), M_METAL, 0.35);
  }
  // Runway strip lights along the floor and the ceiling spine.
  const lights = Math.max(4, n2(ctx, Math.round(L / 9)));
  for (let k = 0; k < lights; k++) {
    const t = (k + 0.5) / lights;
    boxAxes(m, P(0, -hh * 0.92, t), mul(r, hw * 0.5), mul(u, 0.35), mul(d, 1.2), M_BAY, 1);
    boxAxes(m, P(hw * 0.8, hh * 0.8, t), mul(r, 0.5), mul(u, 0.5), mul(d, 0.9), M_NAV, 1);
    boxAxes(m, P(-hw * 0.8, hh * 0.8, t), mul(r, 0.5), mul(u, 0.5), mul(d, 0.9), M_NAV, 1);
  }
}

/**
 * A radiator bank: thin panel plus stiffening ribs and a root manifold.
 * Radiators are one of the few large, flat, matte surfaces on a warship — they
 * give the eye somewhere to rest between the greeble fields.
 */
function radiator(ctx: Ctx, c: V3, right: V3, up: V3, thick: V3, hw: number, hh: number): void {
  const m = ctx.m;
  const r = norm(right), u = norm(up), t = norm(thick);
  boxAxes(m, c, mul(r, hw), mul(u, hh), mul(t, Math.max(0.35, hw * 0.02)), M_RADIATOR, 0.92);
  if (ctx.lod === 2) return;
  const ribs = Math.max(3, n2(ctx, Math.round(hw / 4)));
  for (let k = 0; k < ribs; k++) {
    const x = lerp(-hw * 0.92, hw * 0.92, k / (ribs - 1));
    boxAxes(m, add(add(c, r, x), t, Math.max(0.4, hw * 0.03)), mul(r, 0.4), mul(u, hh * 0.95), mul(t, 0.3), M_METAL, 0.55);
  }
  boxAxes(m, add(c, u, -hh), mul(r, hw * 0.5), mul(u, Math.max(0.9, hh * 0.09)), mul(t, Math.max(1.0, hw * 0.06)), M_DARK, 0.5);
}

/** Truss girder: two rails plus zig-zag diagonals. Gantries, masts, cradles. */
function truss(ctx: Ctx, from: V3, to: V3, side: V3, width: number, rail: number): void {
  const m = ctx.m;
  const axis = sub(to, from);
  const L = len(axis);
  const d = norm(axis);
  const sN = norm(sub(side, mul(d, dot(side, d))));
  const other = norm(cross(d, sN));
  const a = add(from, sN, width * 0.5), b = add(from, sN, -width * 0.5);
  boxAxes(m, add(a, d, L * 0.5), mul(sN, rail), mul(other, rail), mul(d, L * 0.5), M_METAL, 0.7);
  boxAxes(m, add(b, d, L * 0.5), mul(sN, rail), mul(other, rail), mul(d, L * 0.5), M_METAL, 0.7);
  if (ctx.lod === 2) return;
  const bays = Math.max(2, n2(ctx, Math.round(L / Math.max(4, width * 1.2))));
  for (let k = 0; k < bays; k++) {
    const t0 = k / bays, t1 = (k + 1) / bays;
    const p0 = add(add(from, d, L * t0), sN, width * 0.5 * (k % 2 ? -1 : 1));
    const p1 = add(add(from, d, L * t1), sN, width * 0.5 * (k % 2 ? 1 : -1));
    const mid = mul(add(p0, p1), 0.5);
    const diag = sub(p1, p0);
    const dl = len(diag) * 0.5;
    const dn = norm(diag);
    boxAxes(m, mid, mul(norm(cross(dn, other)), rail * 0.7), mul(other, rail * 0.7), mul(dn, dl), M_METAL, 0.6);
  }
}

/** Antenna / comms mast: tapered spar, collar rings, dish, and a strobe. */
function mast(ctx: Ctx, base: V3, dir: V3, length: number, r: number): void {
  const m = ctx.m;
  const d = norm(dir);
  const seg = ctx.lod === 0 ? 7 : 5;
  tube(m, base, d, length, r, r * 0.35, seg, M_METAL, 0.72, false, true);
  if (ctx.lod === 2) return;
  const collars = ctx.lod === 0 ? 4 : 2;
  for (let k = 0; k < collars; k++) {
    const t = 0.18 + 0.72 * (k / Math.max(1, collars - 1));
    tube(m, add(base, d, length * t), d, Math.max(0.5, length * 0.035), r * 1.6 * (1 - t * 0.5), r * 1.5 * (1 - t * 0.5), seg, M_DARK, 0.55, true, true);
  }
  const [u] = perpBasis(d);
  if (ctx.lod === 0) {
    boxAxes(m, add(add(base, d, length * 0.55), u, r * 3), mul(u, r * 3), mul(d, Math.max(0.6, length * 0.02)), mul(norm(cross(d, u)), Math.max(0.4, r * 0.5)), M_METAL, 0.7);
  }
  boxAxes(m, add(base, d, length * 1.01), mul(u, r * 0.6), mul(d, r * 0.6), mul(norm(cross(d, u)), r * 0.6), M_NAV, 1);
}

/** Pressure tank: capsule body with end caps, straps and a valve stack. */
function tank(ctx: Ctx, c: V3, axis: V3, length: number, r: number): void {
  const m = ctx.m;
  const d = norm(axis);
  const seg = ctx.lod === 0 ? 12 : ctx.lod === 1 ? 8 : 6;
  const half = length * 0.5;
  tube(m, add(c, d, -half), d, length, r, r, seg, M_PLATE_B, 0.85);
  dome(m, add(c, d, half), d, r, seg, ctx.lod === 0 ? 3 : 2, M_PLATE_B, 0.85);
  dome(m, add(c, d, -half), neg(d), r, seg, ctx.lod === 0 ? 3 : 2, M_PLATE_B, 0.85);
  if (ctx.lod === 2) return;
  const straps = ctx.lod === 0 ? 4 : 2;
  for (let k = 0; k < straps; k++) {
    const t = lerp(-half * 0.7, half * 0.7, k / Math.max(1, straps - 1));
    tube(m, add(c, d, t - r * 0.06), d, r * 0.12, r * 1.07, r * 1.07, seg, M_DARK, 0.6);
  }
  const [u] = perpBasis(d);
  boxAxes(m, add(add(c, u, r * 1.05), d, half * 0.4), mul(u, r * 0.18), mul(d, r * 0.4), mul(norm(cross(d, u)), r * 0.32), M_METAL, 0.6);
}

/**
 * Budget-driven surface dressing: plate steps, greebles, window runs and
 * catwalk rails, all placed by sampling the lofted skin.
 *
 * `share` is the fraction of the REMAINING budget this call is allowed to eat,
 * so a hull can dress its flanks, then its dorsal spine, then its belly and
 * still leave room for the passes after it.
 */
function dressHull(
  ctx: Ctx, sk: Skin, opts: {
    share: number;
    sMin?: number; sMax?: number;
    /** Ring indices to avoid (hangar mouths, tunnel bores, turret barbettes). */
    avoid?: readonly [number, number][];
    /** Extra window rows at these ring indices. */
    windowRings?: readonly number[];
    windowPitch?: number;
    paintChance?: number;
  },
): void {
  const rng = ctx.rng;
  const sMin = opts.sMin ?? 0.35;
  const sMax = opts.sMax ?? sk.ns - 1.35;
  if (sMax <= sMin) return;
  const target = ctx.m.tris + Math.max(0, room(ctx)) * clamp(opts.share, 0, 1);
  const paintChance = opts.paintChance ?? 0.06;

  // Window rows first: 2 tris each, the highest visual value per triangle in
  // the whole file, and the reason LOD2 still reads as a lit, inhabited hull.
  // Lower LODs widen the pitch and fatten each window so the emissive mask
  // survives decimation instead of vanishing.
  if (opts.windowRings) {
    const wp = (opts.windowPitch ?? 7) * (ctx.lod === 0 ? 1 : ctx.lod === 1 ? 1.8 : 4.5);
    const ws = ctx.lod === 2 ? 2.4 : ctx.lod === 1 ? 1.3 : 1;
    for (const ri of opts.windowRings) {
      windowRun(ctx, sk, sMin, sMax, ri, wp, 2.2 * ws, 1.4 * ws);
    }
  }

  const blocked = (i: number): boolean => {
    if (!opts.avoid) return false;
    const w = sk.nr;
    const ii = ((i % w) + w) % w;
    for (const [a, b] of opts.avoid) if (ii >= a && ii <= b) return true;
    return false;
  };

  // Main plate/greeble loop. Every iteration is a fixed metre-scale feature, so
  // longer hulls simply get more of them.
  let guard = 0;
  while (ctx.m.tris < target && room(ctx) > 40 && guard++ < 40000) {
    const s = rng.range(sMin, sMax);
    const i = rng.range(0, sk.nr);
    if (blocked(i)) continue;
    const roll = rng.next();
    if (roll < 0.58) {
      // Armour plate: 3-14 m long, 2-9 m wide, 0.3-1.4 m proud.
      const lz = rng.range(3, 14), lw = rng.range(2, 9);
      const ds = sk.dsFor(s, i, lz), di = sk.diFor(s, i, lw);
      // Reject anything that would smear across the hull: two nearly-coincident
      // stations make `dsFor` blow up, and an unbounded plate would read as a
      // kilometre-long sliver rather than a 14 m armour panel.
      if (!isFinite(ds) || !isFinite(di)) continue;
      if (ds > (sMax - sMin) * 0.2 || di > sk.nr * 0.3) continue;
      const mk = rng.next() < paintChance ? M_PAINT : rng.next() < 0.28 ? M_PLATE_B : M_PLATE;
      plate(ctx, sk, s, s + ds, i, i + di, rng.range(0.3, 1.4), mk, rng.range(0.82, 1));
    } else if (roll < 0.84) {
      // Surface hardware: vents, junction boxes, conduit runs, hatches.
      greeble(ctx, sk, s, i, rng.range(1.2, 5.5), rng.range(1.0, 4.2), rng.range(0.8, 3.2),
        rng.next() < 0.7 ? M_DARK : M_METAL, rng.range(0.5, 0.8));
    } else if (roll < 0.93) {
      // A short ribbed run — pipework / cable trays, 3 ribs of ~2 m.
      const di = sk.diFor(s, i, 2.4);
      for (let k = 0; k < 3 && room(ctx) > 40; k++) {
        greeble(ctx, sk, s, i + k * di, rng.range(6, 16), 1.6, rng.range(0.6, 1.5), M_METAL, 0.62);
      }
    } else {
      // Registry block / stencil panel — a flat painted rectangle.
      const ds = sk.dsFor(s, i, rng.range(5, 11)), di = sk.diFor(s, i, rng.range(2.5, 5));
      plate(ctx, sk, s, s + ds, i, i + di, 0.12, rng.next() < 0.5 ? M_TRIM : M_PAINT, 1);
    }
  }
}

/**
 * Longitudinal catwalk with stanchions and floodlights, laid along the hull at
 * a fixed ring index. Human-scale railings are the clearest possible cue that
 * the thing they are bolted to is enormous.
 */
function catwalk(ctx: Ctx, sk: Skin, s0: number, s1: number, i: number, height = 2.2, pitchM = 9): void {
  const stepM = pitchM;
  const step = Math.max(sk.dsFor(s0, i, stepM), 1e-4);
  const count = Math.min(Math.floor((s1 - s0) / step), 220);
  if (count < 2) return;
  for (let k = 0; k <= count; k++) {
    if (room(ctx) < 60) return;
    const s = s0 + k * step;
    const p = sk.pt(s, i);
    const nv = sk.nm(s, i);
    const di = sk.diFor(s, i, 1);
    const tI = norm(sub(sk.pt(s, i + di), p));
    const tS = norm(sub(sk.pt(Math.min(s + step, s1), i), p));
    // Stanchion + deck plate + handrail.
    boxAxes(ctx.m, add(p, nv, height * 0.5), mul(tI, 0.28), mul(nv, height * 0.5), mul(tS, 0.28), M_METAL, 0.55);
    boxAxes(ctx.m, add(add(p, nv, height), tI, 0), mul(tI, 1.7), mul(nv, 0.18), mul(tS, stepM * 0.5), M_METAL, 0.7);
    boxAxes(ctx.m, add(add(p, nv, height + 1.1), tI, 1.5), mul(tI, 0.14), mul(nv, 0.14), mul(tS, stepM * 0.5), M_METAL, 0.75);
    if (k % 4 === 0 && ctx.lod === 0) {
      boxAxes(ctx.m, add(add(p, nv, height + 1.6), tI, -1.2), mul(tI, 0.4), mul(nv, 0.4), mul(tS, 0.4), M_WINDOW, 1);
    }
  }
}

/** Ribbed dorsal spine: a run of transverse frames straddling the keel ridge. */
function ribSpine(ctx: Ctx, sk: Skin, s0: number, s1: number, i: number, pitchM: number, hw: number, h: number): void {
  const step = Math.max(sk.dsFor(s0, i, pitchM), 1e-4);
  const count = Math.min(Math.floor((s1 - s0) / step), 260);
  for (let k = 0; k <= count; k++) {
    if (room(ctx) < 40) return;
    const s = s0 + k * step;
    const p = sk.pt(s, i);
    const nv = sk.nm(s, i);
    const di = sk.diFor(s, i, 1);
    const tI = norm(sub(sk.pt(s, i + di), p));
    const tS = norm(cross(tI, nv));
    boxAxes(ctx.m, add(p, nv, h * 0.5), mul(tI, hw), mul(nv, h * 0.5), mul(tS, Math.max(0.6, pitchM * 0.14)), M_PLATE_B, 0.78);
  }
}

// ---------------------------------------------------------------------------
// Hardpoint + engine mounting
// ---------------------------------------------------------------------------

/**
 * Decide which way "up" is for a hardpoint from its position alone.
 *
 * A mount well off the centreline vertically is dorsal/ventral; otherwise it is
 * a broadside sponson. The 1.7 bias was tuned against every hardpoint in
 * SHIP_SPECS so each one lands the way the class silhouette wants it.
 */
function mountUp(h: Hardpoint): V3 {
  const x = h.pos[0], y = h.pos[1];
  if (Math.abs(y) * 1.7 >= Math.abs(x)) return y >= 0 ? AX_Y : neg(AX_Y);
  return x >= 0 ? AX_X : neg(AX_X);
}

/** Place a real turret on every hardpoint except the indices in `skip`. */
function mountTurrets(ctx: Ctx, skip: ReadonlySet<number> = new Set()): void {
  const spec = ctx.spec;
  for (let i = 0; i < spec.hardpoints.length; i++) {
    if (skip.has(i)) continue;
    const h = spec.hardpoints[i];
    const size = h.size && h.size > 0 ? h.size : Math.max(1.5, spec.radius * 0.03);
    const kind = spec.weapons[h.weapon]?.kind ?? 'massdriver';
    turret(ctx, [h.pos[0], h.pos[1], h.pos[2]], size, mountUp(h), [h.dir[0], h.dir[1], h.dir[2]], kind);
  }
}

/**
 * Place a real nozzle on every engine mount in the spec.
 *
 * `EngineMount.dir` is the thrust EXIT direction and the registry writes
 * [0, 0, -1] for it, matching "-Z = aft (engines exit here)" — so it is passed
 * to `engineBell` as the aft axis unchanged, not negated.
 */
function mountEngines(ctx: Ctx): void {
  for (const e of ctx.spec.engines) {
    const aft: V3 = e.dir ? [e.dir[0], e.dir[1], e.dir[2]] : neg(AX_Z);
    engineBell(ctx, [e.pos[0], e.pos[1], e.pos[2]], e.radius, aft);
  }
}

/**
 * The armoured block the nozzles sit in, plus radiator wings and cooling
 * towers. Every hull gets a readable "back" this way.
 */
function engineBlock(ctx: Ctx, z0: number, z1: number, hw: number, hh: number, yOff = 0): void {
  const m = ctx.m;
  const cz = (z0 + z1) * 0.5, hz = Math.abs(z1 - z0) * 0.5;
  box(m, 0, yOff, cz, hw, hh, hz, M_PLATE_B, 0.72);
  if (ctx.lod === 2) return;
  // Transverse frames across the block.
  const frames = n2(ctx, Math.max(3, Math.round(hz / 6)));
  for (let k = 0; k < frames; k++) {
    const z = lerp(z0 + hz * 0.15, z1 - hz * 0.15, k / Math.max(1, frames - 1));
    box(m, 0, yOff, z, hw * 1.035, hh * 1.03, Math.max(0.6, hz * 0.035), M_DARK, 0.55);
  }
  // Radiator wings port and starboard.
  const rw = Math.max(4, hw * 0.55), rh = Math.max(3, hh * 0.8);
  radiator(ctx, [hw + rw * 0.9, yOff + hh * 0.35, cz], AX_X, AX_Y, AX_Z, rw, rh);
  radiator(ctx, [-hw - rw * 0.9, yOff + hh * 0.35, cz], AX_X, AX_Y, AX_Z, rw, rh);
}

// ---------------------------------------------------------------------------
// Cross-section profiles (right half, bottom -> top, in unit space)
// ---------------------------------------------------------------------------

/** Slim gun-carrier section — Ion Frigate. */
const HALF_SLIM: V2[] = [
  [0.36, -1.0], [0.78, -0.78], [1.0, -0.28], [1.0, 0.1],
  [0.72, 0.2], [0.72, 0.36], [0.98, 0.46], [0.8, 0.76], [0.34, 0.98], [0.06, 1.0],
];

/** Boxy armoured brick — Assault Frigate. */
const HALF_BRICK: V2[] = [
  [0.6, -1.0], [0.94, -0.86], [1.0, -0.5], [1.0, -0.08],
  [0.8, 0.0], [0.8, 0.16], [1.0, 0.26], [0.96, 0.62], [0.66, 0.9], [0.22, 1.0],
];

/** Lean arrowhead — Destroyer. */
const HALF_ARROW: V2[] = [
  [0.28, -1.0], [0.7, -0.82], [0.96, -0.4], [1.0, -0.02],
  [0.7, 0.1], [0.7, 0.28], [0.98, 0.4], [0.86, 0.62], [0.6, 0.8], [0.4, 0.94], [0.1, 1.0],
];

/** Broad armoured wedge — Heavy Cruiser. */
const HALF_WEDGE: V2[] = [
  [0.3, -1.0], [0.68, -0.86], [0.94, -0.5], [1.0, -0.14],
  [0.66, -0.02], [0.66, 0.16], [1.0, 0.3], [0.9, 0.5],
  [0.62, 0.6], [0.48, 0.7], [0.5, 0.84], [0.3, 0.94], [0.08, 1.0],
];

/** Industrial section with a service trench — Refinery. */
const HALF_INDUSTRIAL: V2[] = [
  [0.62, -1.0], [1.0, -0.76], [1.0, -0.24], [0.7, -0.12],
  [0.7, 0.08], [1.0, 0.2], [0.96, 0.62], [0.6, 0.9], [0.16, 1.0],
];

/** Flat hangar-barge deck section — Carrier. */
const HALF_DECK: V2[] = [
  [0.72, -1.0], [0.96, -0.84], [1.0, -0.42], [1.0, -0.06],
  [0.78, 0.04], [0.78, 0.22], [1.0, 0.32], [0.99, 0.62],
  [0.86, 0.78], [0.5, 0.92], [0.14, 1.0],
];

/**
 * Cathedral keel — Mothership. Two deep flank notches become kilometre-long
 * floodlit trenches, and the stepped shoulder above them becomes the deck
 * terraces. Flat ventral belly, narrow raised dorsal ridge.
 */
const HALF_CATHEDRAL: V2[] = [
  [0.5, -1.0], [0.84, -0.9], [0.98, -0.6], [1.0, -0.26],
  [0.74, -0.16], [0.74, 0.0], [1.0, 0.08],      // lower flank trench
  [0.98, 0.26], [0.76, 0.34], [0.76, 0.48], [0.96, 0.56], // upper flank trench
  [0.84, 0.7], [0.56, 0.78], [0.4, 0.8],
  [0.36, 0.92], [0.2, 1.0], [0.06, 1.0],
];

// ---------------------------------------------------------------------------
// ION FRIGATE — "a gun with engines strapped on"
// ---------------------------------------------------------------------------

/**
 * Silhouette: a single enormous spinal ion cannon with a thin hull slung under
 * it and two engine outriggers. The cannon is the ship; everything else is
 * plumbing bolted to it.
 */
function buildIonFrigate(ctx: Ctx): void {
  const m = ctx.m;
  const spec = ctx.spec;
  const HL = spec.length * 0.5; // 54
  const prof = mirrorProfile(decimate(HALF_SLIM, ctx.lod));

  // --- primary hull: aft-heavy, tapering forward under the gun ---------------
  const keys: Key[] = [
    { t: 0.00, sx: 9.5, sy: 7.6, yOff: -1.0 },
    { t: 0.08, sx: 11.5, sy: 9.2, yOff: -0.8 },
    { t: 0.30, sx: 12.4, sy: 9.8, yOff: -0.5 },
    { t: 0.52, sx: 11.0, sy: 8.6, yOff: -0.6 },
    { t: 0.66, sx: 8.4, sy: 6.6, yOff: -1.4 },
    { t: 0.80, sx: 5.4, sy: 4.4, yOff: -2.2 },
    { t: 0.92, sx: 3.0, sy: 2.6, yOff: -2.8 },
    { t: 1.00, sx: 0.7, sy: 0.7, yOff: -3.0 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 22 : ctx.lod === 1 ? 12 : 7, HL);
  const sk = loft(ctx, prof, st, M_PLATE);

  // --- spinal ion cannon ----------------------------------------------------
  const gunZ0 = -HL * 0.55, gunZ1 = 48;
  const seg = ctx.lod === 0 ? 14 : ctx.lod === 1 ? 9 : 6;
  tube(m, [0, 2.6, gunZ0], AX_Z, gunZ1 - gunZ0 - 6, 5.4, 4.4, seg, M_PLATE, 0.9, true, false);
  // Accelerator ring stacks — the read that says "this is a beam weapon".
  const rings = ctx.lod === 0 ? 7 : ctx.lod === 1 ? 4 : 2;
  for (let k = 0; k < rings; k++) {
    const z = lerp(gunZ0 + 8, gunZ1 - 12, k / Math.max(1, rings - 1));
    const rr = lerp(6.6, 5.4, k / Math.max(1, rings - 1));
    tube(m, [0, 2.6, z], AX_Z, 2.4, rr, rr, seg, M_METAL, 0.6, false, false);
    tube(m, [0, 2.6, z + 2.4], AX_Z, 0.7, rr * 1.06, rr * 0.98, seg, M_DARK, 0.45);
    if (ctx.lod === 0) {
      for (let j = 0; j < 6; j++) {
        const a = (j / 6) * Math.PI * 2 + k * 0.3;
        const rad: V3 = [Math.cos(a), Math.sin(a), 0];
        boxAxes(m, [rad[0] * rr * 1.1, 2.6 + rad[1] * rr * 1.1, z + 1.2],
          mul(rad, 1.0), mul(norm(cross(rad, AX_Z)), 0.6), [0, 0, 1.6], M_DARK, 0.55);
      }
    }
  }
  // Muzzle: armoured shroud, cooling fins, and a hot aperture at the hardpoint.
  tube(m, [0, 2.6, gunZ1 - 12], AX_Z, 9, 4.6, 6.2, seg, M_PLATE_B, 0.9);
  tube(m, [0, 2.6, gunZ1 - 3], AX_Z, 3.4, 6.2, 5.6, seg, M_METAL, 0.95, false, false);
  tube(m, [0, 2.6, gunZ1 - 3.4], AX_Z, 3.6, 3.4, 3.0, seg, M_ENGINE_LIP, 0.5, false, false, true);
  disc(m, [0, 2.6, gunZ1 - 3.6], AX_Z, 3.0, seg, M_ENGINE, 1);
  if (ctx.lod < 2) {
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * Math.PI * 2;
      const rad: V3 = [Math.cos(a), Math.sin(a), 0];
      boxAxes(m, [rad[0] * 6.4, 2.6 + rad[1] * 6.4, gunZ1 - 8],
        mul(rad, 1.4), mul(norm(cross(rad, AX_Z)), 0.4), [0, 0, 5], M_DARK, 0.6);
    }
  }
  // Capacitor banks flanking the barrel, ribbed so they read as machinery.
  for (const sx of [-1, 1]) {
    tube(m, [sx * 8.2, 3.2, -18], AX_Z, 34, 2.6, 2.4, ctx.lod === 0 ? 9 : 6, M_PLATE_B, 0.8, true, true);
    if (ctx.lod < 2) {
      for (let k = 0; k < n(ctx, 9); k++) {
        box(m, sx * 8.2, 3.2, -16 + k * (30 / Math.max(1, n(ctx, 9))), 3.0, 3.0, 0.5, M_DARK, 0.55);
      }
    }
  }

  // --- engine outriggers ----------------------------------------------------
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 7.5, 1.0, -30], [4.6, 0, 0], [0, 4.4, 0], [0, 0, 18], M_PLATE, 0.85);
    boxAxes(m, [sx * 7.5, 1.0, -13], [3.4, 0, 0], [0, 3.4, 0], [0, 0, 6], M_PLATE_B, 0.8);
  }
  // Dorsal engine pylon carrying the spec's centreline nozzle.
  boxAxes(m, [0, 6.5, -34], [3.2, 0, 0], [0, 3.6, 0], [0, 0, 12], M_PLATE_B, 0.82);
  mountEngines(ctx);

  // --- turrets (hardpoint 0 is the spinal cannon, already modelled) ---------
  mountTurrets(ctx, new Set([0]));

  // --- superstructure + dressing -------------------------------------------
  if (ctx.lod < 2) {
    // Offset bridge blister to starboard — kills the mirror-boring profile.
    boxAxes(m, [4.2, 8.4, 6], [3.0, 0, 0], [0, 2.4, 0], [0, 0, 6.5], M_PLATE, 0.9);
    quadFace(m, [1.4, 9.6, 12], [7.0, 9.6, 12], [7.0, 7.6, 13.6], [1.4, 7.6, 13.6], norm([0, 0.6, 0.8]), M_GLASS, 1);
    dome(ctx.m, [-5.0, 8.0, -2], AX_Y, 2.2, 9, 3, M_GLASS, 0.95);
    mast(ctx, [-4.0, 8.6, -22], norm([-0.25, 1, -0.1]), 16, 0.5);
    radiator(ctx, [0, -8.4, -26], AX_X, AX_Z, AX_Y, 7.5, 12);
    // Running lights on the extremities.
    box(m, 12.4, 0, 8, 0.5, 0.5, 0.5, M_NAV, 1);
    box(m, -12.4, 0, 8, 0.5, 0.5, 0.5, M_NAV, 1);
    box(m, 0, 9.6, -46, 0.6, 0.6, 0.6, M_NAV, 1);
  }

  dressHull(ctx, sk, {
    share: 0.94,
    windowRings: [4, prof.length - 4],
    windowPitch: 5.5,
    paintChance: 0.08,
  });
}

// ---------------------------------------------------------------------------
// ASSAULT FRIGATE — "stubby armoured brick bristling with turrets"
// ---------------------------------------------------------------------------

/**
 * Silhouette: short, wide, slab-sided and deliberately ugly. Layered bolt-on
 * armour, a blunt ram prow and turrets on every face.
 */
function buildAssaultFrigate(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 50.5
  const prof = mirrorProfile(decimate(HALF_BRICK, ctx.lod));

  const keys: Key[] = [
    { t: 0.00, sx: 12.0, sy: 8.4, yOff: 0 },
    { t: 0.06, sx: 14.4, sy: 10.0, yOff: 0 },
    { t: 0.34, sx: 15.2, sy: 10.6, yOff: 0.2 },
    { t: 0.62, sx: 14.6, sy: 10.2, yOff: 0.2 },
    { t: 0.78, sx: 12.4, sy: 9.0, yOff: 0 },
    { t: 0.90, sx: 8.6, sy: 6.4, yOff: -0.6 },
    { t: 1.00, sx: 3.6, sy: 3.0, yOff: -1.2 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 20 : ctx.lod === 1 ? 11 : 6, HL);
  const sk = loft(ctx, prof, st, M_PLATE);

  // --- bolt-on armour belt: big slab plates that break the flank ------------
  const belts = n(ctx, 9);
  for (let k = 0; k < belts; k++) {
    const z = lerp(-HL * 0.85, HL * 0.7, k / Math.max(1, belts - 1));
    for (const sx of [-1, 1]) {
      boxAxes(m, [sx * 15.4, 1.5, z], [1.5, 0, 0], [0, 6.4, 0], [0, 0, 3.6], M_PLATE_B, 0.88);
    }
  }
  // Ram prow: a wedge of layered armour.
  for (let k = 0; k < 3; k++) {
    const t = k / 3;
    boxAxes(m, [0, lerp(2.0, -1.0, t), lerp(HL * 0.86, HL * 0.98, t)],
      [lerp(7.5, 3.0, t), 0, 0], [0, lerp(5.5, 2.4, t), 0], [0, 0, 2.2], M_PLATE_B, 0.9);
  }

  // --- superstructure: asymmetric bridge tower and missile deck -------------
  if (ctx.lod < 2) {
    boxAxes(m, [-3.4, 11.6, -12], [5.4, 0, 0], [0, 3.4, 0], [0, 0, 8.5], M_PLATE, 0.9);
    boxAxes(m, [-3.4, 14.4, -14], [3.6, 0, 0], [0, 2.2, 0], [0, 0, 5.5], M_PLATE_B, 0.92);
    windowStrip(ctx, [-7.6, 14.6, -9.5], [0.8, 14.6, -9.5], AX_Z, AX_Y, 6, 0.9, 0.7);
    mast(ctx, [-3.4, 16.4, -16], norm([-0.15, 1, -0.2]), 13, 0.42);
    // Missile cell block, starboard aft — 3x6 of lit tubes.
    const cells = ctx.lod === 0 ? 18 : 8;
    for (let k = 0; k < cells; k++) {
      const cx = 5.0 + (k % 3) * 2.4;
      const cz = -26 + Math.floor(k / 3) * 2.6;
      box(m, cx, 10.6, cz, 1.0, 0.5, 1.0, M_DARK, 0.4);
      box(m, cx, 11.0, cz, 0.7, 0.15, 0.7, M_BAY, 1);
    }
  }

  // --- engines --------------------------------------------------------------
  engineBlock(ctx, -HL * 0.97, -HL * 0.66, 11.5, 7.4, 0.5);
  mountEngines(ctx);
  mountTurrets(ctx);

  if (ctx.lod < 2) {
    box(m, 16.0, 2, 20, 0.55, 0.55, 0.55, M_NAV, 1);
    box(m, -16.0, 2, 20, 0.55, 0.55, 0.55, M_NAV, 1);
    catwalk(ctx, sk, 2, sk.ns - 4, 5, 1.8);
  }

  dressHull(ctx, sk, {
    share: 0.95,
    windowRings: [3, prof.length - 3],
    windowPitch: 5,
    paintChance: 0.1,
  });
}

// ---------------------------------------------------------------------------
// DESTROYER — "lean arrowhead with dorsal batteries"
// ---------------------------------------------------------------------------

/**
 * Silhouette: a narrow blade of a ship. Sharp prow, dorsal spine carrying two
 * big plasma barbettes in line, broadside sponsons, four nozzles in an aft
 * block, and an asymmetric sensor tower to port.
 */
function buildDestroyer(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 122.5
  const prof = mirrorProfile(decimate(HALF_ARROW, ctx.lod));

  const keys: Key[] = [
    { t: 0.00, sx: 17.0, sy: 12.0, yOff: 0.5 },
    { t: 0.05, sx: 21.0, sy: 14.5, yOff: 0.5 },
    { t: 0.20, sx: 22.5, sy: 15.0, yOff: 0.8 },
    { t: 0.34, sx: 24.0, sy: 14.0, yOff: 0.6 },
    { t: 0.50, sx: 22.0, sy: 13.0, yOff: 0.4 },
    { t: 0.66, sx: 18.0, sy: 11.4, yOff: 0.2 },
    { t: 0.80, sx: 13.0, sy: 9.0, yOff: -0.4 },
    { t: 0.90, sx: 8.4, sy: 6.4, yOff: -1.4 },
    { t: 1.00, sx: 1.6, sy: 1.8, yOff: -2.6 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 30 : ctx.lod === 1 ? 16 : 8, HL);
  const sk = loft(ctx, prof, st, M_PLATE);

  // --- dorsal spine + gun deck ---------------------------------------------
  boxAxes(m, [0, 12.0, 30], [8.6, 0, 0], [0, 3.4, 0], [0, 0, 62], M_PLATE_B, 0.86);
  boxAxes(m, [0, 14.6, 61], [6.2, 0, 0], [0, 1.6, 0], [0, 0, 30], M_PLATE, 0.9);
  if (ctx.lod < 2) ribSpine(ctx, sk, sk.ns * 0.42, sk.ns * 0.86, 0, 7, 5.5, 1.1);

  // --- broadside sponsons carrying the massdriver mounts --------------------
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 16.5, 6, -36], [4.5, 0, 0], [0, 7.0, 0], [0, 0, 30], M_PLATE, 0.86);
    boxAxes(m, [sx * 19.0, 6, -36], [2.2, 0, 0], [0, 5.0, 0], [0, 0, 24], M_PLATE_B, 0.88);
  }

  // --- asymmetric sensor / comms tower to port, boat bay to starboard -------
  if (ctx.lod < 2) {
    boxAxes(m, [-7.5, 16.5, -8], [5.0, 0, 0], [0, 5.0, 0], [0, 0, 13], M_PLATE, 0.9);
    boxAxes(m, [-7.5, 22.0, -11], [3.2, 0, 0], [0, 3.0, 0], [0, 0, 8], M_PLATE_B, 0.92);
    windowStrip(ctx, [-12.0, 23.0, -4.5], [-3.0, 23.0, -4.5], AX_Z, AX_Y, 7, 1.0, 0.8);
    dome(m, [-7.5, 25.4, -11], AX_Y, 3.0, 10, 3, M_GLASS, 0.95);
    mast(ctx, [-7.5, 25.0, -18], norm([-0.2, 1, -0.15]), 26, 0.6);
    mast(ctx, [5.0, 15.5, -52], norm([0.2, 1, 0]), 18, 0.45);
    hangarMouth(ctx, [21.5, -2, 22], AX_Z, AX_Y, neg(AX_X), 9, 5.5, 13);
    radiator(ctx, [0, 17.5, -78], AX_X, AX_Z, AX_Y, 16, 22);
  }

  // --- engines --------------------------------------------------------------
  engineBlock(ctx, -HL, -HL * 0.62, 18.0, 11.5, 1.0);
  mountEngines(ctx);
  mountTurrets(ctx);

  if (ctx.lod < 2) {
    catwalk(ctx, sk, 3, sk.ns - 5, 4, 2.0);
    catwalk(ctx, sk, 3, sk.ns - 5, prof.length - 4, 2.0);
    box(m, 25.5, 4, 10, 0.7, 0.7, 0.7, M_NAV, 1);
    box(m, -25.5, 4, 10, 0.7, 0.7, 0.7, M_NAV, 1);
    box(m, 0, 16.6, 92, 0.7, 0.7, 0.7, M_NAV, 1);
  }

  dressHull(ctx, sk, {
    share: 0.96,
    windowRings: [3, 4, prof.length - 4, prof.length - 3],
    windowPitch: 6,
    paintChance: 0.07,
  });
}

// ---------------------------------------------------------------------------
// HEAVY CRUISER — "spinal-lance wedge with flanking sponsons"
// ---------------------------------------------------------------------------

/**
 * Silhouette: a 430 m armoured wedge built around one weapon. The lance runs
 * the entire length as a visible dorsal raceway and exits through a layered
 * muzzle shroud at the prow; huge sponson blocks hang off both flanks.
 */
function buildHeavyCruiser(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 215
  const prof = mirrorProfile(decimate(HALF_WEDGE, ctx.lod));

  const keys: Key[] = [
    { t: 0.00, sx: 34, sy: 25, yOff: 1 },
    { t: 0.05, sx: 44, sy: 30, yOff: 1 },
    { t: 0.18, sx: 52, sy: 32, yOff: 1.5 },
    { t: 0.34, sx: 56, sy: 31, yOff: 1.5 },
    { t: 0.50, sx: 52, sy: 29, yOff: 1 },
    { t: 0.64, sx: 44, sy: 26, yOff: 0.5 },
    { t: 0.76, sx: 35, sy: 22, yOff: 0 },
    { t: 0.88, sx: 24, sy: 16, yOff: -1 },
    { t: 0.96, sx: 14, sy: 10, yOff: -2 },
    { t: 1.00, sx: 3, sy: 3.5, yOff: -3 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 34 : ctx.lod === 1 ? 18 : 9, HL);
  const sk = loft(ctx, prof, st, M_PLATE);

  // --- the spinal lance -----------------------------------------------------
  const seg = ctx.lod === 0 ? 16 : ctx.lod === 1 ? 10 : 6;
  const lanceZ0 = -HL * 0.72, lanceZ1 = 196;
  // Dorsal raceway trough the lance sits in.
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 12.5, 20, (lanceZ0 + lanceZ1) * 0.5],
      [3.2, 0, 0], [0, 7.5, 0], [0, 0, (lanceZ1 - lanceZ0) * 0.5], M_PLATE_B, 0.84);
  }
  tube(m, [0, 20, lanceZ0], AX_Z, lanceZ1 - lanceZ0 - 14, 9.0, 7.2, seg, M_METAL, 0.72, true, false);
  const coils = ctx.lod === 0 ? 12 : ctx.lod === 1 ? 6 : 3;
  for (let k = 0; k < coils; k++) {
    const z = lerp(lanceZ0 + 16, lanceZ1 - 30, k / Math.max(1, coils - 1));
    const rr = lerp(11.5, 9.6, k / Math.max(1, coils - 1));
    tube(m, [0, 20, z], AX_Z, 5.0, rr, rr, seg, M_PLATE, 0.86, false, false);
    tube(m, [0, 20, z + 5.0], AX_Z, 1.4, rr * 1.05, rr * 0.96, seg, M_DARK, 0.42);
    if (ctx.lod === 0) {
      // Charge conduits glowing between the coils.
      for (let j = 0; j < 4; j++) {
        const a = (j / 4) * Math.PI * 2 + 0.4;
        box(m, Math.cos(a) * rr * 0.98, 20 + Math.sin(a) * rr * 0.98, z + 2.5, 0.9, 0.9, 2.4, M_BAY, 1);
      }
    }
  }
  // Muzzle shroud at the hardpoint, layered like a cathedral buttress.
  for (let k = 0; k < 3; k++) {
    const t = k / 3;
    tube(m, [0, lerp(20, 8, t), lerp(lanceZ1 - 34, lanceZ1 - 6, t)], AX_Z, 12,
      lerp(13.5, 10.5, t), lerp(12.5, 9.5, t), seg, M_PLATE_B, 0.9);
  }
  tube(m, [0, 6, lanceZ1 - 12], AX_Z, 14, 8.0, 7.0, seg, M_ENGINE_LIP, 0.5, false, false, true);
  disc(m, [0, 6, lanceZ1 - 12.4], AX_Z, 7.0, seg, M_ENGINE, 1);

  // --- flanking sponsons ----------------------------------------------------
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 44, 18, 30], [12, 0, 0], [0, 11, 0], [0, 0, 78], M_PLATE, 0.86);
    boxAxes(m, [sx * 52, 18, 30], [5.5, 0, 0], [0, 8, 0], [0, 0, 68], M_PLATE_B, 0.88);
    boxAxes(m, [sx * 40, -16, -70], [11, 0, 0], [0, 9, 0], [0, 0, 52], M_PLATE, 0.84);
    // Sponson greeble spine.
    if (ctx.lod < 2) {
      for (let k = 0; k < n(ctx, 10); k++) {
        const z = lerp(-40, 96, k / Math.max(1, n(ctx, 10) - 1));
        boxAxes(m, [sx * 56.5, 18, z], [1.6, 0, 0], [0, 5.5, 0], [0, 0, 3.0], M_DARK, 0.6);
      }
    }
  }

  // --- superstructure -------------------------------------------------------
  if (ctx.lod < 2) {
    // Command citadel, offset to starboard.
    boxAxes(m, [11, 33, -46], [10, 0, 0], [0, 8, 0], [0, 0, 24], M_PLATE, 0.9);
    boxAxes(m, [11, 43, -52], [6.5, 0, 0], [0, 5, 0], [0, 0, 15], M_PLATE_B, 0.92);
    windowStrip(ctx, [3, 45, -38], [19, 45, -38], AX_Z, AX_Y, 10, 1.2, 0.9);
    windowStrip(ctx, [3, 36, -25], [19, 36, -25], AX_Z, AX_Y, 10, 1.2, 0.9);
    dome(m, [11, 48.5, -52], AX_Y, 5, 12, 3, M_GLASS, 0.95);
    mast(ctx, [11, 48, -62], norm([0.1, 1, -0.2]), 44, 1.0);
    mast(ctx, [-16, 30, -70], norm([-0.25, 1, -0.1]), 34, 0.8);
    // Hangar bays for the cruiser's boat deck.
    hangarMouth(ctx, [56, -6, -18], AX_Z, AX_Y, neg(AX_X), 15, 8, 22);
    hangarMouth(ctx, [-56, -6, -18], AX_Z, AX_Y, AX_X, 15, 8, 22);
    radiator(ctx, [0, 34, -130], AX_X, AX_Z, AX_Y, 30, 44);
    radiator(ctx, [0, -30, -130], AX_X, AX_Z, AX_Y, 26, 40);
  }

  // --- engines --------------------------------------------------------------
  engineBlock(ctx, -HL, -HL * 0.72, 34, 24, 1);
  mountEngines(ctx);
  mountTurrets(ctx, new Set([0]));

  if (ctx.lod < 2) {
    catwalk(ctx, sk, 3, sk.ns - 6, 5, 2.4);
    catwalk(ctx, sk, 3, sk.ns - 6, prof.length - 5, 2.4);
    catwalk(ctx, sk, 4, sk.ns - 7, prof.length >> 1, 2.4);
    box(m, 58, 20, 60, 1.1, 1.1, 1.1, M_NAV, 1);
    box(m, -58, 20, 60, 1.1, 1.1, 1.1, M_NAV, 1);
    box(m, 0, 33, 150, 1.1, 1.1, 1.1, M_NAV, 1);
  }

  dressHull(ctx, sk, {
    share: 0.96,
    windowRings: [4, 5, 9, prof.length - 5, prof.length - 4],
    windowPitch: 7,
    paintChance: 0.06,
  });
}

// ---------------------------------------------------------------------------
// RESOURCE REFINERY — "industrial: tanks, cranes, an open processing bay"
// ---------------------------------------------------------------------------

/**
 * Silhouette: unmistakably not a warship. A spine with a wide-open processing
 * bay cut through the middle, a tank farm on the dorsal, two manipulator
 * cranes and a forward docking cradle for collectors.
 */
function buildRefinery(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 98
  const prof = mirrorProfile(decimate(HALF_INDUSTRIAL, ctx.lod));

  // Two hull segments with an open bay between them (z ~ -6 .. +46).
  const aftKeys: Key[] = [
    { t: 0.00, sx: 22, sy: 15, yOff: 0 },
    { t: 0.10, sx: 26, sy: 18, yOff: 0 },
    { t: 0.55, sx: 27, sy: 19, yOff: 0 },
    { t: 1.00, sx: 24, sy: 17, yOff: 0 },
  ];
  const stAft = stations(aftKeys, ctx.lod === 0 ? 14 : ctx.lod === 1 ? 8 : 5, 1);
  for (const s of stAft) s.z = lerp(-HL, -6, (s.z + 1) * 0.5);
  const skAft = loft(ctx, prof, stAft, M_PLATE, { capNose: true });

  const fwdKeys: Key[] = [
    { t: 0.00, sx: 21, sy: 15, yOff: 0 },
    { t: 0.45, sx: 22, sy: 15.5, yOff: 0 },
    { t: 0.80, sx: 17, sy: 12, yOff: -1 },
    { t: 1.00, sx: 8, sy: 6, yOff: -2 },
  ];
  const stFwd = stations(fwdKeys, ctx.lod === 0 ? 12 : ctx.lod === 1 ? 7 : 4, 1);
  for (const s of stFwd) s.z = lerp(46, HL, (s.z + 1) * 0.5);
  const skFwd = loft(ctx, prof, stFwd, M_PLATE, { capTail: true });

  // --- the open processing bay ---------------------------------------------
  // Two side keels bridge the gap; between them sits the smelter.
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 20, -4, 20], [6.5, 0, 0], [0, 10, 0], [0, 0, 27], M_PLATE, 0.82);
    if (ctx.lod < 2) {
      boxAxes(m, [sx * 26, -4, 20], [1.6, 0, 0], [0, 7, 0], [0, 0, 24], M_PLATE_B, 0.86);
      truss(ctx, [sx * 14, 12, -4], [sx * 14, 12, 44], AX_X, 5, 0.8);
    }
  }
  // Smelter core: a hot ribbed drum slung under the bay with venting glow.
  tube(m, [0, -2, -2], AX_Z, 46, 8.5, 8.5, ctx.lod === 0 ? 14 : 8, M_DARK, 0.4, true, true);
  if (ctx.lod < 2) {
    for (let k = 0; k < n(ctx, 10); k++) {
      const z = lerp(0, 42, k / Math.max(1, n(ctx, 10) - 1));
      tube(m, [0, -2, z], AX_Z, 1.6, 9.6, 9.6, ctx.lod === 0 ? 14 : 8, M_METAL, 0.55);
      box(m, 0, 6.6, z + 0.8, 6.0, 0.4, 1.2, M_BAY, 1);
    }
    // Crucible glow slots down both flanks of the drum.
    for (const sx of [-1, 1]) {
      for (let k = 0; k < n(ctx, 7); k++) {
        const z = lerp(2, 40, k / Math.max(1, n(ctx, 7) - 1));
        box(m, sx * 8.7, -2, z, 0.4, 3.4, 2.0, M_BAY, 1);
      }
    }
  }
  // Bay ceiling with conveyor rails.
  boxAxes(m, [0, 12.5, 20], [14, 0, 0], [0, 2.2, 0], [0, 0, 26], M_PLATE_B, 0.7);

  // --- forward docking cradle for collectors -------------------------------
  if (ctx.lod < 2) {
    for (const sy of [-1, 1]) {
      for (const sx of [-1, 1]) {
        truss(ctx, [sx * 12, sy * 16, 62], [sx * 20, sy * 22, 92], AX_Y, 4, 0.9);
      }
    }
    for (const sx of [-1, 1]) {
      boxAxes(m, [sx * 21, 0, 88], [2.5, 0, 0], [0, 12, 0], [0, 0, 6], M_METAL, 0.72);
      box(m, sx * 21, 0, 94, 1.2, 6.0, 0.5, M_BAY, 1);
    }
  }

  // --- dorsal tank farm -----------------------------------------------------
  const tanks = ctx.lod === 0 ? 7 : ctx.lod === 1 ? 4 : 2;
  for (let k = 0; k < tanks; k++) {
    const z = lerp(-HL * 0.86, -14, k / Math.max(1, tanks - 1));
    const sx = k % 2 ? 1 : -1;
    tank(ctx, [sx * 10.5, 21, z], AX_Z, 16, 6.5);
    if (ctx.lod === 0) tank(ctx, [-sx * 6.5, 26.5, z + 4], AX_Z, 10, 3.6);
  }
  if (ctx.lod < 2) {
    // Pipe runs tying the farm back to the smelter.
    for (const sx of [-1, 1]) {
      tube(m, [sx * 15.5, 17, -HL * 0.9], AX_Z, HL * 0.9 + 40, 1.5, 1.5, 7, M_METAL, 0.62);
      tube(m, [sx * 18.5, 15, -HL * 0.9], AX_Z, HL * 0.9 + 30, 1.0, 1.0, 6, M_METAL, 0.62);
    }
  }

  // --- cranes ---------------------------------------------------------------
  if (ctx.lod < 2) {
    for (const sx of [-1, 1]) {
      const base: V3 = [sx * 24, 14, sx > 0 ? 6 : 34];
      tube(m, base, AX_Y, 16, 3.0, 2.4, 8, M_METAL, 0.75, false, true);
      const jib: V3 = [sx * 24, 30, sx > 0 ? 6 : 34];
      truss(ctx, jib, add(jib, norm([sx * 0.75, -0.2, sx > 0 ? 0.6 : -0.6]), 34), AX_Y, 4.4, 0.9);
      const tip = add(jib, norm([sx * 0.75, -0.2, sx > 0 ? 0.6 : -0.6]), 34);
      boxAxes(m, tip, [2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0], M_DARK, 0.6);
      box(m, tip[0], tip[1] - 2.6, tip[2], 0.6, 0.6, 0.6, M_NAV, 1);
    }
    // Control tower, deliberately off-centre.
    boxAxes(m, [-9, 26, 40], [5.5, 0, 0], [0, 5.5, 0], [0, 0, 7], M_PLATE, 0.9);
    windowStrip(ctx, [-14, 29, 46.6], [-4, 29, 46.6], AX_Z, AX_Y, 7, 1.1, 1.0);
    dome(m, [-9, 32, 40], AX_Y, 3.2, 10, 3, M_GLASS, 0.95);
    mast(ctx, [8, 24, -60], norm([0.2, 1, 0]), 22, 0.55);
    radiator(ctx, [0, -20, -50], AX_X, AX_Z, AX_Y, 18, 24);
    hangarMouth(ctx, [0, -17.5, -46], AX_X, AX_Z, AX_Y, 12, 9, 16);
  }

  engineBlock(ctx, -HL, -HL * 0.72, 20, 14, 0);
  mountEngines(ctx);
  mountTurrets(ctx);

  if (ctx.lod < 2) {
    catwalk(ctx, skAft, 2, skAft.ns - 3, 4, 2.0);
    catwalk(ctx, skFwd, 1, skFwd.ns - 2, prof.length - 4, 2.0);
    box(m, 28, 0, 60, 0.7, 0.7, 0.7, M_NAV, 1);
    box(m, -28, 0, 60, 0.7, 0.7, 0.7, M_NAV, 1);
  }

  dressHull(ctx, skAft, {
    share: 0.62,
    windowRings: [3, prof.length - 3],
    windowPitch: 6,
    paintChance: 0.12,
  });
  dressHull(ctx, skFwd, {
    share: 0.9,
    windowRings: [3, prof.length - 3],
    windowPitch: 6,
    paintChance: 0.12,
  });
}

// ---------------------------------------------------------------------------
// CARRIER — "flat-decked hangar barge with two enormous launch tunnels"
// ---------------------------------------------------------------------------

/**
 * Silhouette: 630 m of flight deck. Two launch tunnels run clean through the
 * hull bow to stern so you can see daylight (or fighters) through the ship;
 * the island superstructure sits far to starboard, which is what stops the
 * profile from being mirror-boring.
 */
function buildCarrier(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 315
  const prof = mirrorProfile(decimate(HALF_DECK, ctx.lod));

  // Aft-most station stays narrow: at z = -315 a wide tail would push the
  // bounding sphere past the 330 m in SHIP_SPECS (the tall island drags the
  // bounding-box centre upward, so ventral-aft corners are the worst case).
  const keys: Key[] = [
    { t: 0.00, sx: 54, sy: 24, yOff: 0 },
    { t: 0.02, sx: 84, sy: 36, yOff: 0 },
    { t: 0.05, sx: 96, sy: 40, yOff: 0 },
    { t: 0.16, sx: 108, sy: 43, yOff: 0 },
    { t: 0.38, sx: 116, sy: 44, yOff: 0 },
    { t: 0.58, sx: 114, sy: 43, yOff: 0 },
    { t: 0.74, sx: 104, sy: 40, yOff: -0.5 },
    { t: 0.86, sx: 86, sy: 34, yOff: -1 },
    { t: 0.95, sx: 58, sy: 24, yOff: -2 },
    { t: 1.00, sx: 16, sy: 9, yOff: -3 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 36 : ctx.lod === 1 ? 19 : 10, HL);
  const sk = loft(ctx, prof, st, M_PLATE, { capNose: true, capTail: true });

  // --- the two launch tunnels ----------------------------------------------
  // Bow mouths at z = +286, stern mouths at z = -250: a genuine through-deck.
  for (const sx of [-1, 1]) {
    const x = sx * 58;
    launchTunnel(ctx, [x, 4, 284], [x, 4, -248], AX_X, AX_Y, 21, 15);
    hangarMouth(ctx, [x, 4, 284], AX_X, AX_Y, neg(AX_Z), 21, 15, 10);
    hangarMouth(ctx, [x, 4, -248], AX_X, AX_Y, AX_Z, 21, 15, 10);
    // Tunnel shoulder fairings so the mouths do not look punched out of a slab.
    for (const s2 of [-1, 1]) {
      boxAxes(m, [x + s2 * 24, 4, 20], [3.5, 0, 0], [0, 17, 0], [0, 0, 250], M_PLATE_B, 0.86);
    }
  }
  // Ventral hangar bays feeding the tunnels.
  if (ctx.lod < 2) {
    for (const sx of [-1, 1]) {
      hangarMouth(ctx, [sx * 92, -34, 60], AX_Z, AX_Y, neg(mul(AX_X, sx)), 26, 12, 30);
      hangarMouth(ctx, [sx * 92, -34, -120], AX_Z, AX_Y, neg(mul(AX_X, sx)), 22, 11, 26);
    }
  }

  // --- flight deck ----------------------------------------------------------
  boxAxes(m, [0, 44, 20], [96, 0, 0], [0, 3.0, 0], [0, 0, 232], M_PLATE, 0.9);
  // Painted deck centreline and edge stripes.
  boxAxes(m, [0, 47.2, 20], [5.0, 0, 0], [0, 0.3, 0], [0, 0, 220], M_PAINT, 1);
  for (const sx of [-1, 1]) {
    boxAxes(m, [sx * 90, 47.2, 20], [3.0, 0, 0], [0, 0.3, 0], [0, 0, 224], M_TRIM, 1);
  }
  if (ctx.lod < 2) {
    // Tie-down grid + deck lighting: the density that gives the deck its scale.
    const rows = n(ctx, 26), cols = n(ctx, 11);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (room(ctx) < 200) break;
        const z = lerp(-206, 246, r / Math.max(1, rows - 1));
        const x = lerp(-86, 86, c / Math.max(1, cols - 1));
        if (Math.abs(Math.abs(x) - 58) < 24) continue; // tunnel throats
        box(m, x, 47.4, z, 1.3, 0.35, 1.3, M_DARK, 0.5);
      }
    }
    const lights = n(ctx, 34);
    for (let k = 0; k < lights; k++) {
      const z = lerp(-210, 250, k / Math.max(1, lights - 1));
      box(m, 96.5, 47.6, z, 0.7, 0.5, 0.7, M_NAV, 1);
      box(m, -96.5, 47.6, z, 0.7, 0.5, 0.7, M_NAV, 1);
    }
    // Deck elevators.
    for (const sx of [-1, 1]) {
      boxAxes(m, [sx * 78, 47.6, -70], [14, 0, 0], [0, 0.5, 0], [0, 0, 20], M_METAL, 0.8);
      boxAxes(m, [sx * 78, 47.6, 110], [14, 0, 0], [0, 0.5, 0], [0, 0, 20], M_METAL, 0.8);
    }
  }

  // --- starboard island superstructure --------------------------------------
  if (ctx.lod < 2) {
    boxAxes(m, [72, 58, -40], [16, 0, 0], [0, 12, 0], [0, 0, 46], M_PLATE, 0.9);
    boxAxes(m, [72, 76, -52], [11, 0, 0], [0, 8, 0], [0, 0, 26], M_PLATE_B, 0.92);
    boxAxes(m, [72, 88, -56], [7, 0, 0], [0, 5, 0], [0, 0, 16], M_PLATE, 0.94);
    windowStrip(ctx, [58, 82, -28], [86, 82, -28], AX_Z, AX_Y, 14, 1.4, 1.1);
    windowStrip(ctx, [58, 66, -2], [86, 66, -2], AX_Z, AX_Y, 14, 1.4, 1.1);
    windowStrip(ctx, [88.5, 70, -60], [88.5, 70, -18], AX_X, AX_Y, 12, 1.4, 1.1);
    dome(m, [72, 93.5, -56], AX_Y, 6, 12, 3, M_GLASS, 0.95);
    mast(ctx, [72, 93, -66], norm([0.05, 1, -0.15]), 62, 1.3);
    mast(ctx, [60, 70, -66], norm([-0.2, 1, -0.1]), 40, 0.9);
    // Air-traffic control gallery cantilevered over the deck.
    boxAxes(m, [56, 60, -40], [4, 0, 0], [0, 2.5, 0], [0, 0, 14], M_METAL, 0.8);
    windowStrip(ctx, [52.5, 60, -52], [52.5, 60, -28], AX_X, AX_Y, 8, 1.6, 1.6, M_GLASS);
    // Port-side counterweight block keeps it from looking like it will tip.
    boxAxes(m, [-84, 52, 90], [10, 0, 0], [0, 7, 0], [0, 0, 40], M_PLATE_B, 0.88);
    radiator(ctx, [0, 60, -212], AX_X, AX_Z, AX_Y, 46, 60);
    radiator(ctx, [110, 10, -160], AX_Z, AX_Y, AX_X, 40, 26);
    radiator(ctx, [-110, 10, -160], AX_Z, AX_Y, AX_X, 40, 26);
  }

  // --- engines --------------------------------------------------------------
  engineBlock(ctx, -HL * 0.985, -HL * 0.78, 56, 30, 2);
  mountEngines(ctx);
  mountTurrets(ctx);

  if (ctx.lod < 2) {
    catwalk(ctx, sk, 3, sk.ns - 5, 4, 2.6);
    catwalk(ctx, sk, 3, sk.ns - 5, prof.length - 5, 2.6);
    ribSpine(ctx, sk, 3, sk.ns - 5, prof.length >> 1, 12, 9, 1.4);
    box(m, 120, 6, 120, 1.4, 1.4, 1.4, M_NAV, 1);
    box(m, -120, 6, 120, 1.4, 1.4, 1.4, M_NAV, 1);
    box(m, 0, 48, 262, 1.4, 1.4, 1.4, M_NAV, 1);
  }

  dressHull(ctx, sk, {
    share: 0.97,
    windowRings: [4, 5, 6, prof.length - 6, prof.length - 5, prof.length - 4],
    windowPitch: 7,
    paintChance: 0.05,
  });
}

// ---------------------------------------------------------------------------
// MOTHERSHIP — "a cathedral"
// ---------------------------------------------------------------------------

/**
 * Silhouette: 2.1 km. A vast keel with a layered cathedral bow, five stepped
 * dorsal deck terraces, kilometre-long floodlit flank trenches, six hangar
 * bays and an aft engine block carrying nozzles 124 m across.
 *
 * This is the hull the whole detail-density rule exists for: at 70k triangles
 * and ~2 m minimum feature size it ends up carrying several thousand discrete
 * features, which is what makes it read as a city rather than a big ship.
 */
function buildMothership(ctx: Ctx): void {
  const m = ctx.m;
  const HL = ctx.spec.length * 0.5; // 1050
  const prof = mirrorProfile(decimate(HALF_CATHEDRAL, ctx.lod));
  const NR = prof.length;

  // The aft-most stations are kept deliberately small: at |z| = 1050 anything
  // wide would push the bounding sphere past the 1060 m in SHIP_SPECS.
  const keys: Key[] = [
    { t: 0.000, sx: 50, sy: 46, yOff: 0 },
    { t: 0.016, sx: 132, sy: 120, yOff: 0 },
    { t: 0.030, sx: 168, sy: 146, yOff: 0 },
    { t: 0.090, sx: 190, sy: 160, yOff: 2 },
    { t: 0.200, sx: 200, sy: 168, yOff: 4 },
    { t: 0.330, sx: 206, sy: 176, yOff: 6 },
    { t: 0.460, sx: 202, sy: 178, yOff: 6 },
    { t: 0.580, sx: 192, sy: 172, yOff: 4 },
    { t: 0.700, sx: 172, sy: 158, yOff: 0 },
    { t: 0.800, sx: 146, sy: 138, yOff: -6 },
    { t: 0.880, sx: 114, sy: 112, yOff: -14 },
    { t: 0.940, sx: 78, sy: 82, yOff: -22 },
    { t: 0.978, sx: 42, sy: 50, yOff: -30 },
    { t: 1.000, sx: 6, sy: 10, yOff: -36 },
  ];
  const st = stations(keys, ctx.lod === 0 ? 52 : ctx.lod === 1 ? 26 : 12, HL);
  const sk = loft(ctx, prof, st, M_PLATE);

  // -------------------------------------------------------------------------
  // Cathedral bow: layered wedge buttresses stepping up to a command spire.
  // -------------------------------------------------------------------------
  const bowLayers = ctx.lod === 0 ? 6 : ctx.lod === 1 ? 4 : 2;
  for (let k = 0; k < bowLayers; k++) {
    const t = k / bowLayers;
    const z = lerp(700, 990, t);
    const hw = lerp(96, 26, t), hh = lerp(70, 22, t);
    boxAxes(m, [0, lerp(30, -6, t), z], [hw, 0, 0], [0, hh, 0], [0, 0, lerp(58, 26, t)],
      k % 2 ? M_PLATE_B : M_PLATE, 0.9);
    if (ctx.lod < 2) {
      // Buttress fins on each layer — the cathedral read.
      for (const sx of [-1, 1]) {
        boxAxes(m, [sx * (hw + 5), lerp(46, 10, t), z], [5, 0, 0], [0, lerp(30, 12, t), 0], [0, 0, lerp(40, 18, t)], M_PLATE, 0.88);
      }
    }
  }
  if (ctx.lod < 2) {
    // Forward command spire and its sensor crown.
    boxAxes(m, [0, 128, 806], [26, 0, 0], [0, 46, 0], [0, 0, 40], M_PLATE, 0.92);
    boxAxes(m, [0, 178, 796], [16, 0, 0], [0, 22, 0], [0, 0, 26], M_PLATE_B, 0.94);
    dome(m, [0, 202, 796], AX_Y, 15, 14, 4, M_GLASS, 0.96);
    windowStrip(ctx, [-24, 150, 846], [24, 150, 846], AX_Z, AX_Y, 16, 1.8, 2.6);
    windowStrip(ctx, [-24, 122, 846], [24, 122, 846], AX_Z, AX_Y, 16, 1.8, 2.6);
    windowStrip(ctx, [-14, 184, 822], [14, 184, 822], AX_Z, AX_Y, 10, 1.8, 2.2, M_GLASS);
    mast(ctx, [0, 216, 790], norm([0, 1, 0.12]), 130, 2.4);
    mast(ctx, [30, 150, 770], norm([0.3, 1, 0]), 78, 1.6);
    mast(ctx, [-30, 150, 770], norm([-0.3, 1, 0]), 78, 1.6);
    // Prow beacon.
    box(m, 0, -4, 1004, 2.2, 2.2, 2.2, M_NAV, 1);
  }

  // -------------------------------------------------------------------------
  // Layered dorsal deck terraces — hundreds of windows each.
  // -------------------------------------------------------------------------
  const terraces: Array<[number, number, number, number, number]> = [
    // [z0, z1, y, halfWidth, halfHeight]
    [-420, 620, 186, 92, 16],
    [-300, 480, 214, 68, 14],
    [-180, 340, 240, 46, 12],
    [-60, 190, 262, 28, 10],
  ];
  const tCount = ctx.lod === 0 ? terraces.length : ctx.lod === 1 ? 3 : 2;
  for (let k = 0; k < tCount; k++) {
    const [z0, z1, y, hw, hh] = terraces[k];
    boxAxes(m, [0, y, (z0 + z1) * 0.5], [hw, 0, 0], [0, hh, 0], [0, 0, (z1 - z0) * 0.5], k % 2 ? M_PLATE_B : M_PLATE, 0.9);
    if (ctx.lod === 2) continue;
    // Window bands down both flanks of every terrace. At 11 m pitch a single
    // terrace carries ~90 lit windows per side; four terraces plus the flank
    // runs put well over a thousand on the ship.
    const wc = Math.round((z1 - z0) / 11) * (ctx.lod === 0 ? 1 : 0.55);
    for (const sx of [-1, 1]) {
      windowStrip(ctx, [sx * (hw + 0.3), y + hh * 0.35, z0 + 12], [sx * (hw + 0.3), y + hh * 0.35, z1 - 12], mul(AX_X, sx), AX_Y, Math.round(wc), 3.0, 2.4);
      windowStrip(ctx, [sx * (hw + 0.3), y - hh * 0.35, z0 + 12], [sx * (hw + 0.3), y - hh * 0.35, z1 - 12], mul(AX_X, sx), AX_Y, Math.round(wc), 3.0, 2.4);
    }
    // Terrace edge trim in faction paint + transverse frames.
    boxAxes(m, [0, y + hh, (z0 + z1) * 0.5], [hw * 1.01, 0, 0], [0, 0.6, 0], [0, 0, (z1 - z0) * 0.5], M_TRIM, 1);
    const frames = n(ctx, Math.round((z1 - z0) / 42));
    for (let f = 0; f < frames; f++) {
      const z = lerp(z0 + 14, z1 - 14, f / Math.max(1, frames - 1));
      boxAxes(m, [0, y, z], [hw * 1.04, 0, 0], [0, hh * 1.03, 0], [0, 0, 2.2], M_DARK, 0.6);
    }
  }

  // -------------------------------------------------------------------------
  // Hangar bays — six of them, flanks and ventral, all with lit interiors.
  // -------------------------------------------------------------------------
  const bayW = 52, bayH = 26;
  for (const sx of [-1, 1]) {
    hangarMouth(ctx, [sx * 204, 20, 250], AX_Z, AX_Y, neg(mul(AX_X, sx)), bayW, bayH, 74);
    hangarMouth(ctx, [sx * 200, 20, -110], AX_Z, AX_Y, neg(mul(AX_X, sx)), bayW, bayH, 74);
    if (ctx.lod < 2) {
      hangarMouth(ctx, [sx * 120, -170, 60], AX_Z, AX_X, AX_Y, 40, 22, 56);
      // Launch-approach light corridor on the hull beside each flank bay.
      for (let k = 0; k < n(ctx, 12); k++) {
        const z = 250 + bayW + 14 + k * 16;
        box(m, sx * 198, 20 + bayH + 6, z, 1.2, 1.0, 1.2, M_NAV, 1);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Floodlit flank trenches: the profile already recessed them, now light them.
  // -------------------------------------------------------------------------
  if (ctx.lod < 2) {
    // Profile indices 5 (lower notch) and 9 (upper notch) on the right half,
    // plus their mirrors on the left: two kilometre-long lit service trenches
    // per side, each with its own catwalk run.
    const notchR = [5, 9];
    for (const ri of notchR) {
      const mirror = NR - 1 - ri;
      for (const idx of [ri, mirror]) {
        windowRun(ctx, sk, 2, sk.ns - 4, idx, 26, 5.0, 3.0, M_BAY);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Dorsal spine ribs and the ventral keel rail.
  // -------------------------------------------------------------------------
  if (ctx.lod < 2) {
    ribSpine(ctx, sk, 2, sk.ns - 4, 0, 30, 30, 3.0);
    ribSpine(ctx, sk, 3, sk.ns - 5, NR >> 1, 40, 40, 2.4);
  }

  // -------------------------------------------------------------------------
  // Aft engine block: 6 nozzles, cooling towers, radiator wings. Kept inside
  // z >= -0.965 * HL and lifted 10 m so the bounding sphere stays <= 1060.
  // -------------------------------------------------------------------------
  engineBlock(ctx, -HL * 0.965, -HL * 0.80, 150, 100, 10);
  if (ctx.lod < 2) {
    // Thrust frame around the two enormous main bells.
    for (const sx of [-1, 1]) {
      tube(m, [sx * 150, 10, -880], neg(AX_Z), 60, 78, 74, ctx.lod === 0 ? 22 : 12, M_PLATE_B, 0.8);
      for (let k = 0; k < n(ctx, 10); k++) {
        const a = (k / n(ctx, 10)) * Math.PI * 2;
        const rad: V3 = [Math.cos(a), Math.sin(a), 0];
        boxAxes(m, [sx * 150 + rad[0] * 80, 10 + rad[1] * 80, -890],
          mul(rad, 9), mul(norm(cross(rad, AX_Z)), 3.5), [0, 0, 26], M_DARK, 0.6);
      }
    }
    // Cooling towers on the aft dorsal.
    for (let k = 0; k < n(ctx, 6); k++) {
      const x = lerp(-120, 120, k / Math.max(1, n(ctx, 6) - 1));
      tube(m, [x, 130, -760], AX_Y, 62, 13, 9, 10, M_PLATE_B, 0.82, false, true);
      tube(m, [x, 192, -760], AX_Y, 6, 10, 10, 10, M_METAL, 0.7, false, true);
      disc(m, [x, 197, -760], AX_Y, 8, 10, M_BAY, 1);
    }
    radiator(ctx, [0, 190, -560], AX_X, AX_Z, AX_Y, 130, 170);
    radiator(ctx, [244, 0, -520], AX_Z, AX_Y, AX_X, 150, 100);
    radiator(ctx, [-244, 0, -520], AX_Z, AX_Y, AX_X, 150, 100);
  }
  mountEngines(ctx);

  // -------------------------------------------------------------------------
  // Turrets + secondary structure
  // -------------------------------------------------------------------------
  mountTurrets(ctx);

  // --- nice-to-have tier: gated so a tight LOD sheds it rather than overrun --
  if (ctx.lod < 2 && has(ctx, 4000)) {
    // Docking gantries reaching off the flanks — visitors moor here.
    for (const sx of [-1, 1]) {
      for (const z of [430, -330]) {
        truss(ctx, [sx * 206, -40, z], [sx * 300, -60, z], AX_Y, 16, 3.0);
        boxAxes(m, [sx * 300, -60, z], [14, 0, 0], [0, 10, 0], [0, 0, 26], M_PLATE_B, 0.86);
        box(m, sx * 314, -60, z, 1.6, 1.6, 1.6, M_NAV, 1);
      }
    }
    // Numbered registry blocks on the bow flanks.
    for (const sx of [-1, 1]) {
      for (let k = 0; k < 5; k++) {
        boxAxes(m, [sx * 196, 60, 560 + k * 22], [1.0, 0, 0], [0, 9, 0], [0, 0, 7], M_PAINT, 1);
      }
    }
  }
  if (ctx.lod < 2 && has(ctx, 4000)) {
    // Tank farm tucked along the ventral shoulder.
    const tanks = n(ctx, 10);
    for (let k = 0; k < tanks; k++) {
      const z = lerp(-560, 380, k / Math.max(1, tanks - 1));
      const sx = k % 2 ? 1 : -1;
      tank(ctx, [sx * 150, -150, z], AX_Z, 62, 20);
    }
  }
  if (ctx.lod === 0 && has(ctx, 12000)) {
    // Catwalks down all four service trenches. 30 m stanchion pitch keeps a
    // 2 km run affordable while the human-scale handrail still sells the size.
    for (const ri of [5, 9]) {
      for (const idx of [ri, NR - 1 - ri]) catwalk(ctx, sk, 3, sk.ns - 5, idx, 3.0, 30);
    }
  }
  if (ctx.lod < 2 && has(ctx, 3000)) {
    // Antenna forest — clusters of masts, not one lonely spike.
    const rngA = ctx.rng;
    for (let k = 0; k < n(ctx, 26); k++) {
      if (room(ctx) < 2400) break;
      const z = rngA.range(-700, 640);
      const x = rngA.range(-150, 150);
      const y = 200 + rngA.range(0, 40);
      mast(ctx, [x, y, z], norm([rngA.range(-0.2, 0.2), 1, rngA.range(-0.2, 0.2)]), rngA.range(24, 74), rngA.range(0.7, 1.8));
    }
  }

  // -------------------------------------------------------------------------
  // Dressing — spends every remaining triangle in the 70k budget.
  // -------------------------------------------------------------------------
  dressHull(ctx, sk, {
    share: 0.55,
    sMin: 1.0,
    sMax: sk.ns * 0.55,
    windowRings: [3, 4, 7, 8, NR - 8, NR - 7, NR - 4, NR - 3],
    windowPitch: 9,
    paintChance: 0.05,
  });
  dressHull(ctx, sk, {
    share: 0.98,
    sMin: sk.ns * 0.5,
    sMax: sk.ns - 1.4,
    windowRings: [3, 4, 7, 8, NR - 8, NR - 7, NR - 4, NR - 3],
    windowPitch: 9,
    paintChance: 0.05,
  });
}
