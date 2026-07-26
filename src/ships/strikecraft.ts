/**
 * STRIKECRAFT HULLS — hero-quality procedural geometry for the small ships.
 *
 * Covers Scout, Interceptor, Bomber, AssaultCorvette, MissileCorvette and the
 * ResourceCollector. Every hull is built from hard-surface primitives (beveled
 * lofts, faceted tubes, chamfered blocks, struts) so that edges catch a crisp
 * specular line instead of reading as a smooth untextured blob.
 *
 * DESIGN LANGUAGE (Kushan/Hiigaran):
 *   - long flat-sided fuselages with visible plate steps and a structural spine
 *   - wings with REAL thickness and a beveled leading edge, never flat sheets
 *   - recessed canopies with a dark glass mask and a raised frame
 *   - ordnance racked on the outside where you can see it
 *   - radiator fins, intake mouths, RCS clusters at the extremities, antenna whips
 *   - engine nozzles are hollow: outer flare, dark throat, incandescent core disc
 *
 * CONVENTIONS
 *   +Z nose, -Z engines, +Y dorsal, +X starboard (see core/registry.ts).
 *   Attributes emitted: position / normal / uv / aMask(vec4) / aAO(float),
 *   indexed, bounding sphere computed (see GEOMETRY ATTRIBUTE CONTRACT).
 *
 * Z-FIGHTING POLICY: there is NO coplanar decal geometry anywhere in this file.
 * Every panel step, strip and greeble is a solid with real thickness that sinks
 * into the parent volume, so nothing ever shares a plane with the hull skin.
 *
 * DETERMINISM: silhouette-defining volumes are hard-coded; only greeble
 * placement, sizes and running-light jitter are drawn from the passed-in `Rng`.
 * Two different seeds therefore give two visually distinct sister ships of the
 * same class — which is exactly what the fleet renderer wants for variants.
 *
 * LOD: `bev` collapses to 0 at LOD2, which makes every chamfer quad degenerate;
 * degenerate faces are dropped by the accumulator, so profiles silently fall
 * from 8-sided to 4-sided without a second code path. Greebles are gated on
 * `hero`, secondary structure on `mid`.
 */

import { BufferAttribute, BufferGeometry, Euler, Matrix4, Quaternion, Vector3 } from 'three';
import { LOD_BUDGET } from '../core/contracts';
import type { Rng } from '../core/rng';
import { SHIP_SPECS } from '../core/registry';
import { ShipClass } from '../core/types';

// ---------------------------------------------------------------------------
// Surface masks — aMask = (teamPaint, emissive, metalnessBias, roughnessBias)
// ---------------------------------------------------------------------------

/** A single `aMask` vertex value. */
type Mask = readonly [number, number, number, number];

/**
 * The material vocabulary for every strikecraft. Keeping the whole fleet on one
 * short list is what makes a squadron read as built in the same shipyard.
 */
const M = {
  /** Bone-white sunlit plating — the default skin. */
  hull: [0.0, 0.0, 0.2, 0.0],
  /** Same plate, scuffed: used on leading edges and around exhausts. */
  hullWorn: [0.0, 0.0, 0.35, 0.4],
  /** Full faction stripe. Wings, tails, engine collars. */
  paint: [1.0, 0.0, 0.1, -0.1],
  /** Half-strength paint for wide bands that would otherwise scream. */
  paintSoft: [0.6, 0.0, 0.15, 0.0],
  /** Recessed structure, panel gaps, cavity interiors. */
  graphite: [0.0, 0.0, 0.5, 0.5],
  /** Exposed machinery: pistons, pipe runs, turbo plumbing. */
  mech: [0.0, 0.0, 0.9, 0.2],
  /** Deep machinery in shadow (intake throats, launch tubes). */
  darkMech: [0.0, 0.0, 0.7, 0.6],
  /** Canopy glass — dielectric, polished, a whisper of interior glow. */
  glass: [0.0, 0.12, -1.0, -0.95],
  /** Nozzle flare metal: hot, polished, slightly discoloured. */
  bellLip: [0.0, 0.04, 0.95, -0.3],
  /** Incandescent nozzle core. Allowed to blow out. */
  bellHot: [0.0, 1.0, 0.3, 0.15],
  /** Running / formation lights. */
  glow: [0.0, 0.9, 0.0, 0.1],
  /** Racked ordnance casing. */
  ord: [0.3, 0.0, 0.35, -0.2],
  /** Radiator panel — faintly warm, matte, high metal. */
  rad: [0.0, 0.08, 0.65, 0.35],
} as const satisfies Record<string, Mask>;

/** Metres of hull covered by one unit of UV. Only decals use uv (triplanar does not). */
const UV_SCALE = 0.25;

/** Blocks with a half-extent below this get no chamfer — it would never resolve. */
const MIN_CHAMFER_M = 0.34;

// ---------------------------------------------------------------------------
// Module-scope scratch — geometry building allocates once, not per primitive.
// ---------------------------------------------------------------------------

const VA = new Vector3();
const VB = new Vector3();
const VC = new Vector3();
const VD = new Vector3();
const V_POS = new Vector3();
const V_DIR = new Vector3();
const V_SCALE = new Vector3(1, 1, 1);
const V_ONE = new Vector3(1, 1, 1);
const AXIS_Z = new Vector3(0, 0, 1);
const M_TMP = new Matrix4();
const Q_TMP = new Quaternion();
const E_TMP = new Euler();
const M_MIRROR = new Matrix4().makeScale(-1, 1, 1);

// ---------------------------------------------------------------------------
// Mesh accumulator
// ---------------------------------------------------------------------------

/**
 * Collects flat-shaded, indexed hard-surface geometry with a transform stack.
 *
 * Flat shading is deliberate: hard-surface hulls want a discrete normal per
 * facet so every chamfer produces its own specular band. Degenerate faces are
 * dropped, which is what lets the LOD system kill chamfers by zeroing a bevel.
 * Winding is auto-reversed under a mirrored transform, so `mirrorX` never
 * produces inside-out normals.
 */
class MeshAcc {
  readonly pos: number[] = [];
  readonly nrm: number[] = [];
  readonly uvs: number[] = [];
  readonly msk: number[] = [];
  readonly occ: number[] = [];
  readonly idx: number[] = [];

  private readonly stack: Matrix4[] = [new Matrix4()];
  private sp = 0;
  private flip = false;

  private readonly q0 = new Vector3();
  private readonly q1 = new Vector3();
  private readonly q2 = new Vector3();
  private readonly q3 = new Vector3();
  private readonly e1 = new Vector3();
  private readonly e2 = new Vector3();
  private readonly nn = new Vector3();
  private readonly n2 = new Vector3();
  /** Private swap temp. MUST NOT be a module-scope vector: callers such as
   *  `fanCap` hold one of those live across a whole triangle loop. */
  private readonly sw = new Vector3();

  /** Concatenate `m` onto the current transform. */
  push(m: Matrix4): void {
    this.sp++;
    if (this.stack.length <= this.sp) this.stack.push(new Matrix4());
    this.stack[this.sp].multiplyMatrices(this.stack[this.sp - 1], m);
    this.flip = this.stack[this.sp].determinant() < 0;
  }

  /** Pop back to the previous transform. */
  pop(): void {
    this.sp--;
    this.flip = this.sp > 0 ? this.stack[this.sp].determinant() < 0 : false;
  }

  /**
   * Emit one quad, vertices given CCW as seen from outside.
   * `aoAB` shades the a/b edge and `aoCD` the c/d edge, which gives free
   * gradient occlusion along lofts (dark at the root, open at the tip).
   */
  quad(a: Vector3, b: Vector3, c: Vector3, d: Vector3, mask: Mask, aoAB: number, aoCD = aoAB): void {
    const x = this.stack[this.sp];
    this.q0.copy(a).applyMatrix4(x);
    this.q1.copy(b).applyMatrix4(x);
    this.q2.copy(c).applyMatrix4(x);
    this.q3.copy(d).applyMatrix4(x);
    let o0 = aoAB, o1 = aoAB, o2 = aoCD, o3 = aoCD;
    if (this.flip) {
      // reverse [a,b,c,d] -> [d,c,b,a] so the face still points outward
      this.sw.copy(this.q0); this.q0.copy(this.q3); this.q3.copy(this.sw);
      this.sw.copy(this.q1); this.q1.copy(this.q2); this.q2.copy(this.sw);
      o0 = aoCD; o1 = aoCD; o2 = aoAB; o3 = aoAB;
    }
    // Test both halves so a chamfer collapsed by LOD degrades to a triangle (or
    // vanishes entirely) instead of leaking zero-area faces into the index buffer.
    this.e1.subVectors(this.q1, this.q0);
    this.e2.subVectors(this.q2, this.q0);
    this.nn.crossVectors(this.e1, this.e2);
    const l1 = this.nn.length();
    this.e1.subVectors(this.q2, this.q0);
    this.e2.subVectors(this.q3, this.q0);
    this.n2.crossVectors(this.e1, this.e2);
    const l2 = this.n2.length();
    if (l1 < 1e-9 && l2 < 1e-9) return;
    const i = this.pos.length / 3;
    if (l1 < 1e-9) {
      this.nn.copy(this.n2).multiplyScalar(1 / l2);
      this.vert(this.q0, o0, mask);
      this.vert(this.q2, o2, mask);
      this.vert(this.q3, o3, mask);
      this.idx.push(i, i + 1, i + 2);
      return;
    }
    this.nn.multiplyScalar(1 / l1);
    if (l2 < 1e-9) {
      this.vert(this.q0, o0, mask);
      this.vert(this.q1, o1, mask);
      this.vert(this.q2, o2, mask);
      this.idx.push(i, i + 1, i + 2);
      return;
    }
    this.vert(this.q0, o0, mask);
    this.vert(this.q1, o1, mask);
    this.vert(this.q2, o2, mask);
    this.vert(this.q3, o3, mask);
    this.idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }

  /** Emit one triangle, CCW as seen from outside. */
  tri(a: Vector3, b: Vector3, c: Vector3, mask: Mask, ao: number): void {
    const x = this.stack[this.sp];
    this.q0.copy(a).applyMatrix4(x);
    this.q1.copy(b).applyMatrix4(x);
    this.q2.copy(c).applyMatrix4(x);
    if (this.flip) { this.sw.copy(this.q0); this.q0.copy(this.q2); this.q2.copy(this.sw); }
    this.e1.subVectors(this.q1, this.q0);
    this.e2.subVectors(this.q2, this.q0);
    this.nn.crossVectors(this.e1, this.e2);
    const len = this.nn.length();
    if (len < 1e-9) return;
    this.nn.multiplyScalar(1 / len);
    const i = this.pos.length / 3;
    this.vert(this.q0, ao, mask);
    this.vert(this.q1, ao, mask);
    this.vert(this.q2, ao, mask);
    this.idx.push(i, i + 1, i + 2);
  }

  /** Triangle count emitted so far (LOD budget bookkeeping). */
  get tris(): number {
    return this.idx.length / 3;
  }

  private vert(v: Vector3, ao: number, mask: Mask): void {
    this.pos.push(v.x, v.y, v.z);
    const n = this.nn;
    this.nrm.push(n.x, n.y, n.z);
    // Box projection off the dominant normal axis keeps decals unstretched.
    const ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
    if (ax >= ay && ax >= az) this.uvs.push(v.z * UV_SCALE, v.y * UV_SCALE);
    else if (ay >= az) this.uvs.push(v.x * UV_SCALE, v.z * UV_SCALE);
    else this.uvs.push(v.x * UV_SCALE, v.y * UV_SCALE);
    this.msk.push(mask[0], mask[1], mask[2], mask[3]);
    this.occ.push(ao);
  }

  /** Bake into an indexed BufferGeometry with the contract attribute set. */
  toGeometry(): BufferGeometry {
    const g = new BufferGeometry();
    const vcount = this.pos.length / 3;
    g.setAttribute('position', new BufferAttribute(new Float32Array(this.pos), 3));
    g.setAttribute('normal', new BufferAttribute(new Float32Array(this.nrm), 3));
    g.setAttribute('uv', new BufferAttribute(new Float32Array(this.uvs), 2));
    g.setAttribute('aMask', new BufferAttribute(new Float32Array(this.msk), 4));
    g.setAttribute('aAO', new BufferAttribute(new Float32Array(this.occ), 1));
    g.setIndex(new BufferAttribute(
      vcount > 65535 ? new Uint32Array(this.idx) : new Uint16Array(this.idx), 1,
    ));
    g.computeBoundingSphere();
    g.computeBoundingBox();
    return g;
  }
}

// ---------------------------------------------------------------------------
// Cross-section profiles
// ---------------------------------------------------------------------------

/** Flat `[x0,y0,x1,y1,...]` ring, wound CCW as seen from +Z. */
type Prof = number[];

/**
 * Beveled rectangle — the workhorse fuselage/wing section. Always 8 points; at
 * `bev = 0` the four chamfer points collapse onto their neighbours and the
 * resulting degenerate faces are dropped, yielding a plain 4-sided box.
 */
function rectProf(hw: number, hh: number, bev: number): Prof {
  const bx = Math.max(0, Math.min(bev, hw * 0.85));
  const by = Math.max(0, Math.min(bev, hh * 0.85));
  return [
    hw, -hh + by, hw, hh - by, hw - bx, hh, -hw + bx, hh,
    -hw, hh - by, -hw, -hh + by, -hw + bx, -hh, hw - bx, -hh,
  ];
}

/** Regular n-gon ring, CCW from +Z. `phase` rotates it (use PI/4 with n=4 for a square). */
function ngonProf(n: number, r: number, phase = 0, ky = 1): Prof {
  const p: Prof = [];
  for (let i = 0; i < n; i++) {
    const a = phase + (i / n) * Math.PI * 2;
    p.push(Math.cos(a) * r, Math.sin(a) * r * ky);
  }
  return p;
}

/** Translate a profile in its own plane (used for sweep, dihedral, offsets). */
function offProf(p: Prof, dx: number, dy: number): Prof {
  const o: Prof = new Array(p.length);
  for (let i = 0; i < p.length; i += 2) { o[i] = p[i] + dx; o[i + 1] = p[i + 1] + dy; }
  return o;
}

/** One station of a loft. `mask`/`ao` override the loft defaults from here aft-to-fore. */
interface Sec {
  z: number;
  prof: Prof;
  mask?: Mask;
  ao?: number;
}

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

/** Triangle-fan cap over a profile. `dir` +1 faces +Z, -1 faces -Z. */
function fanCap(a: MeshAcc, s: Sec, dir: 1 | -1, mask: Mask, ao: number): void {
  const p = s.prof;
  const k = p.length >> 1;
  VA.set(p[0], p[1], s.z);
  for (let j = 1; j < k - 1; j++) {
    VB.set(p[j * 2], p[j * 2 + 1], s.z);
    VC.set(p[(j + 1) * 2], p[(j + 1) * 2 + 1], s.z);
    if (dir > 0) a.tri(VA, VB, VC, mask, ao);
    else a.tri(VA, VC, VB, mask, ao);
  }
}

/**
 * Skin a series of cross-sections into a closed hull.
 *
 * INVARIANTS (violating either turns the surface inside out):
 *   - all sections share a point count and CCW-from-+Z winding;
 *   - sections are ordered by ASCENDING z.
 */
function loft(
  a: MeshAcc, secs: Sec[], mask: Mask, ao: number,
  capBack = true, capFront = true,
): void {
  const n = secs.length;
  if (n < 2) return;
  const k = secs[0].prof.length >> 1;
  for (let i = 0; i < n - 1; i++) {
    const A = secs[i], B = secs[i + 1];
    const mk = A.mask ?? mask;
    const oa = A.ao ?? ao, ob = B.ao ?? ao;
    for (let j = 0; j < k; j++) {
      const j2 = (j + 1) % k;
      VA.set(A.prof[j * 2], A.prof[j * 2 + 1], A.z);
      VB.set(A.prof[j2 * 2], A.prof[j2 * 2 + 1], A.z);
      VC.set(B.prof[j2 * 2], B.prof[j2 * 2 + 1], B.z);
      VD.set(B.prof[j * 2], B.prof[j * 2 + 1], B.z);
      a.quad(VA, VB, VC, VD, mk, oa, ob);
    }
  }
  if (capFront) { const s = secs[n - 1]; fanCap(a, s, 1, s.mask ?? mask, s.ao ?? ao); }
  if (capBack) { const s = secs[0]; fanCap(a, s, -1, s.mask ?? mask, (s.ao ?? ao) * 0.85); }
}

/** One station of a circular tube. `ky` squashes the ring vertically. */
interface Ring {
  z: number;
  r: number;
  ky?: number;
  ox?: number;
  oy?: number;
  mask?: Mask;
  ao?: number;
}

/**
 * Faceted tube of revolution about local +Z; rings must ascend in z.
 * `inward` reverses the winding so the surface faces the axis — that is how
 * intake throats and nozzle interiors are built without a second primitive.
 */
function tube(
  a: MeshAcc, rings: Ring[], sides: number, mask: Mask, ao: number,
  inward = false, phase = 0, capBack = false, capFront = false,
): void {
  const secs: Sec[] = [];
  for (const r of rings) {
    let p = ngonProf(sides, r.r, phase, r.ky ?? 1);
    if (r.ox || r.oy) p = offProf(p, r.ox ?? 0, r.oy ?? 0);
    if (inward) {
      // Reverse point order -> faces point at the axis instead of away from it.
      const q: Prof = [];
      for (let i = p.length - 2; i >= 0; i -= 2) q.push(p[i], p[i + 1]);
      p = q;
    }
    secs.push({ z: r.z, prof: p, mask: r.mask, ao: r.ao });
  }
  loft(a, secs, mask, ao, capBack, capFront);
}

/** Flat disc facing +Z (`dir` 1) or -Z (`dir` -1) — nozzle cores, tube bottoms. */
function disc(
  a: MeshAcc, z: number, r: number, sides: number, mask: Mask, ao: number,
  dir: 1 | -1 = 1, ox = 0, oy = 0,
): void {
  fanCap(a, { z, prof: offProf(ngonProf(sides, r), ox, oy) }, dir, mask, ao);
}

/** Cheap axis-aligned solid box: 12 triangles, for small greebles. */
function boxSolid(
  a: MeshAcc, cx: number, cy: number, cz: number,
  hw: number, hh: number, hd: number, mask: Mask, ao: number,
): void {
  loft(a, [
    { z: cz - hd, prof: offProf(rectProf(hw, hh, 0), cx, cy) },
    { z: cz + hd, prof: offProf(rectProf(hw, hh, 0), cx, cy) },
  ], mask, ao);
}

/**
 * Chamfered block — the good box. Every one of its twelve edges gets a bevel,
 * so it holds a specular line from any angle.
 *
 * Two automatic degradations, both about pixels rather than policy: a zero
 * bevel (LOD1/2) and any block whose smallest half-extent is under
 * `MIN_CHAMFER_M` fall back to the 12-triangle `boxSolid`, because a chamfer
 * that thin never resolves on screen.
 */
function boxBev(
  a: MeshAcc, cx: number, cy: number, cz: number,
  hw: number, hh: number, hd: number, bev: number, mask: Mask, ao: number,
): void {
  if (bev <= 0.004 || Math.min(hw, hh, hd) < MIN_CHAMFER_M) {
    boxSolid(a, cx, cy, cz, hw, hh, hd, mask, ao);
    return;
  }
  const e = Math.max(0, Math.min(bev, hw * 0.7, hh * 0.7, hd * 0.7));
  const mid = rectProf(hw, hh, e);
  const end = rectProf(Math.max(0.001, hw - e), Math.max(0.001, hh - e), e * 0.6);
  loft(a, [
    { z: cz - hd, prof: offProf(end, cx, cy) },
    { z: cz - hd + e, prof: offProf(mid, cx, cy) },
    { z: cz + hd - e, prof: offProf(mid, cx, cy) },
    { z: cz + hd, prof: offProf(end, cx, cy) },
  ], mask, ao);
}

/**
 * Tapered tube between two arbitrary points — pylons, struts, mandible limbs,
 * pipe runs, antenna whips. `sides = 4, phase = PI/4` gives a square beam.
 */
function strut(
  a: MeshAcc,
  x0: number, y0: number, z0: number, x1: number, y1: number, z1: number,
  r0: number, r1: number, sides: number, mask: Mask, ao: number,
  phase = 0, caps = true,
): void {
  V_DIR.set(x1 - x0, y1 - y0, z1 - z0);
  const len = V_DIR.length();
  if (len < 1e-5) return;
  V_DIR.multiplyScalar(1 / len);
  Q_TMP.setFromUnitVectors(AXIS_Z, V_DIR);
  M_TMP.compose(V_POS.set(x0, y0, z0), Q_TMP, V_ONE);
  a.push(M_TMP);
  tube(a, [{ z: 0, r: r0 }, { z: len, r: r1 }], sides, mask, ao, false, phase, caps, caps);
  a.pop();
}

/** Octahedral gem — 8 triangles. Used for running lights and tiny sensor nubs. */
function gem(
  a: MeshAcc, cx: number, cy: number, cz: number, r: number, mask: Mask, ao: number,
): void {
  const eq: Array<[number, number]> = [[r, 0], [0, r], [-r, 0], [0, -r]];
  for (let i = 0; i < 4; i++) {
    const p = eq[i], q = eq[(i + 1) % 4];
    VA.set(cx, cy + r, cz);
    VB.set(cx + q[0], cy, cz + q[1]);
    VC.set(cx + p[0], cy, cz + p[1]);
    a.tri(VA, VB, VC, mask, ao);
    VA.set(cx, cy - r, cz);
    a.tri(VA, VC, VB, mask, ao);
  }
}

// ---------------------------------------------------------------------------
// Build context
// ---------------------------------------------------------------------------

/** Per-build state handed to every part function. */
interface Ctx {
  a: MeshAcc;
  rng: Rng;
  lod: 0 | 1 | 2;
  /** LOD0 — full greeble pass. */
  hero: boolean;
  /** LOD0/1 — secondary structure kept, greebles dropped. */
  mid: boolean;
  /** Facet count for major volumes of revolution. */
  sides: number;
  /** Facet count for small details. */
  fine: number;
  /** Bevel multiplier: 1 for LOD0/1, 0 for LOD2 (chamfers vanish). */
  bev: number;
}

/**
 * Thin out loft stations for the reduced LODs while always keeping both end
 * stations, so overall length and the nose/tail shape never change.
 */
function dec(secs: Sec[], c: Ctx): Sec[] {
  if (c.lod === 0 || secs.length <= 3) return secs;
  const step = c.lod === 1 ? 2 : 3;
  const out: Sec[] = [];
  for (let i = 0; i < secs.length; i += step) out.push(secs[i]);
  if (out[out.length - 1] !== secs[secs.length - 1]) out.push(secs[secs.length - 1]);
  return out;
}

/** Same thinning for tubes of revolution. */
function decRings(rings: Ring[], c: Ctx): Ring[] {
  if (c.lod === 0 || rings.length <= 3) return rings;
  const step = c.lod === 1 ? 2 : 3;
  const out: Ring[] = [];
  for (let i = 0; i < rings.length; i += step) out.push(rings[i]);
  if (out[out.length - 1] !== rings[rings.length - 1]) out.push(rings[rings.length - 1]);
  return out;
}

/** Run `fn` twice: as authored, then mirrored to port. Winding is fixed automatically. */
function mirrorX(a: MeshAcc, fn: () => void): void {
  fn();
  a.push(M_MIRROR);
  fn();
  a.pop();
}

/**
 * Build a translate/rotate/uniform-scale matrix in shared scratch.
 * The result is only valid until the next call — `MeshAcc.push` copies it.
 */
function trs(
  x: number, y: number, z: number,
  rx = 0, ry = 0, rz = 0, s = 1,
): Matrix4 {
  Q_TMP.setFromEuler(E_TMP.set(rx, ry, rz));
  return M_TMP.compose(V_POS.set(x, y, z), Q_TMP, V_SCALE.set(s, s, s));
}

// ---------------------------------------------------------------------------
// Shared ship parts
// ---------------------------------------------------------------------------

/**
 * Hollow engine nozzle. The exit plane sits exactly on the `EngineMount` centre
 * with the given exit radius, the flare and throat run forward into the hull,
 * and an incandescent disc caps the throat so the bell reads hot from behind.
 */
function nozzle(c: Ctx, x: number, y: number, z: number, r: number): void {
  const a = c.a;
  // Small bells never justify ten facets; big ones carry the ship's scale.
  const s = Math.max(5, c.sides - (r < 1.5 ? 2 : 0));
  a.push(trs(x, y, z));

  if (!c.mid) {
    // LOD2: silhouette + emissive core only.
    tube(a, [{ z: 0, r: r * 1.18 }, { z: 1.6 * r, r: r * 0.94 }], s, M.bellLip, 0.7);
    disc(a, 0.55 * r, r * 1.0, s, M.bellHot, 0.4, -1);
    a.pop();
    return;
  }

  // Outer flare, aft to fore: lip -> waist -> collar. The lip overhangs the
  // waist so the rim always catches a bright specular arc from behind.
  tube(a, decRings([
    { z: 0.0, r: r * 1.2, ao: 0.9 },
    { z: 0.42 * r, r: r * 1.06, ao: 0.75 },
    { z: 1.5 * r, r: r * 0.9, ao: 0.6 },
    { z: 2.6 * r, r: r * 1.02, ao: 0.55 },
  ], c), s, M.bellLip, 0.8);
  // Rim: a flat annulus so the bell has thickness instead of a paper edge.
  ringAnnulus(a, 0, r * 1.2, r * 0.98, s, M.bellLip, 0.7, -1);
  // Inner throat, facing the axis, darkening forward into the machinery.
  tube(a, decRings([
    { z: 0.0, r: r * 0.98, ao: 0.5 },
    { z: 0.9 * r, r: r * 0.62, ao: 0.3 },
    { z: 1.9 * r, r: r * 0.46, ao: 0.22 },
  ], c), s, M.darkMech, 0.4, true);
  // Incandescent core.
  disc(a, 1.9 * r, r * 0.46, s, M.bellHot, 0.35, -1);
  if (c.hero) {
    // Hot inner ring just inside the lip — reads as light bleeding onto metal.
    tube(a, [
      { z: 0.9 * r, r: r * 0.6 },
      { z: 1.05 * r, r: r * 0.56 },
    ], s, M.bellHot, 0.4, true);
    // Cooling vanes, only where the bell is big enough to show them.
    if (r >= 1.7) {
      const n = 6;
      for (let i = 0; i < n; i++) {
        const ang = (i / n) * Math.PI * 2 + 0.2;
        boxSolid(a, Math.cos(ang) * r * 1.02, Math.sin(ang) * r * 1.02, 1.9 * r,
          r * 0.1, r * 0.1, r * 0.55, M.mech, 0.5);
      }
    }
  }
  a.pop();
}

/** Flat annulus (washer) in the local XY plane — nozzle rims, collar faces. */
function ringAnnulus(
  a: MeshAcc, z: number, rOuter: number, rInner: number, sides: number,
  mask: Mask, ao: number, dir: 1 | -1,
): void {
  for (let i = 0; i < sides; i++) {
    const a0 = (i / sides) * Math.PI * 2;
    const a1 = ((i + 1) / sides) * Math.PI * 2;
    VA.set(Math.cos(a0) * rOuter, Math.sin(a0) * rOuter, z);
    VB.set(Math.cos(a1) * rOuter, Math.sin(a1) * rOuter, z);
    VC.set(Math.cos(a1) * rInner, Math.sin(a1) * rInner, z);
    VD.set(Math.cos(a0) * rInner, Math.sin(a0) * rInner, z);
    if (dir > 0) a.quad(VA, VB, VC, VD, mask, ao);
    else a.quad(VD, VC, VB, VA, mask, ao);
  }
}

/**
 * Recessed cockpit canopy: a graphite well sunk into the hull, a dark glass
 * blister inside it and a raised frame rib down the centre. Never a bare dome.
 */
function canopy(
  c: Ctx, z0: number, z1: number, hw: number, yBase: number, rise: number,
): void {
  const a = c.a;
  const zm = (z0 + z1) * 0.5;
  const b = 0.1 * c.bev;
  if (!c.mid) {
    // LOD2: the glass mask still has to read, the moulding does not.
    boxSolid(a, 0, yBase + rise * 0.45, zm, hw * 0.9, rise * 0.55, (z1 - z0) * 0.42,
      M.glass, 0.85);
    return;
  }
  // Sunken surround (slightly wider than the glass) reads as a recess.
  boxBev(a, 0, yBase - 0.12, zm, hw * 1.28, 0.22, (z1 - z0) * 0.5 + 0.28, b, M.graphite, 0.5);
  // Glass: a low faceted canopy, wide at the base, tapering forward.
  const g: Sec[] = [
    { z: z0, prof: canopyProf(hw * 0.55, rise * 0.35, yBase) },
    { z: z0 + (z1 - z0) * 0.3, prof: canopyProf(hw, rise, yBase) },
    { z: z0 + (z1 - z0) * 0.72, prof: canopyProf(hw * 0.86, rise * 0.9, yBase) },
    { z: z1, prof: canopyProf(hw * 0.4, rise * 0.42, yBase) },
  ];
  loft(a, dec(g, c), M.glass, 0.85);
  if (c.mid) {
    // Frame spine + two ribs so the glass has structure rather than floating.
    boxSolid(a, 0, yBase + rise * 0.72, zm, 0.055, rise * 0.42, (z1 - z0) * 0.5, M.graphite, 0.6);
  }
  if (c.hero) {
    const n = 2;
    for (let i = 0; i < n; i++) {
      const t = (i + 1) / (n + 1);
      boxSolid(a, 0, yBase + rise * 0.5, z0 + (z1 - z0) * t,
        hw * 0.92, rise * 0.5, 0.05, M.graphite, 0.55);
    }
  }
}

/** Half-hex canopy cross-section (flat base, faceted crown). */
function canopyProf(hw: number, rise: number, y: number): Prof {
  return [
    hw, y, hw * 0.86, y + rise * 0.55, hw * 0.44, y + rise,
    -hw * 0.44, y + rise, -hw * 0.86, y + rise * 0.55, -hw, y,
    -hw * 0.6, y - 0.16, hw * 0.6, y - 0.16,
  ];
}

/**
 * Forward-facing intake: a bevelled lip ring with a dark throat behind it.
 * Placed on nacelle noses; gives the hull a real hole instead of a painted one.
 */
function intake(c: Ctx, x: number, y: number, z: number, r: number, depth: number): void {
  const a = c.a;
  if (!c.mid) return; // at LOD2 the mouth is a couple of pixels — skip it
  a.push(trs(x, y, z));
  tube(a, [
    { z: -0.18 * r, r: r * 0.98, ao: 0.7 },
    { z: 0, r: r * 1.06, ao: 0.9 },
  ], c.sides, M.hullWorn, 0.8);
  ringAnnulus(a, -0.18 * r, r * 0.98, r * 0.82, c.sides, M.hullWorn, 0.6, 1);
  tube(a, [
    { z: -depth, r: r * 0.55, ao: 0.2 },
    { z: -0.18 * r, r: r * 0.82, ao: 0.42 },
  ], c.sides, M.darkMech, 0.3, true);
  disc(a, -depth, r * 0.55, c.sides, M.darkMech, 0.16, 1);
  if (c.hero && r >= 0.7) {
    // Splitter vanes across the mouth — only where the mouth is big enough.
    for (let i = 0; i < 3; i++) {
      const t = (i - 1) * r * 0.45;
      boxSolid(a, t, 0, -depth * 0.45, r * 0.045, r * 0.78, depth * 0.42, M.mech, 0.35);
    }
  }
  a.pop();
}

/**
 * Gun barrel whose MUZZLE lands exactly on the hardpoint. The barrel, its
 * shroud and the mount block run aft from there into the hull.
 */
function barrel(
  c: Ctx, x: number, y: number, z: number, len: number, r: number, mask: Mask = M.mech,
): void {
  const a = c.a;
  a.push(trs(x, y, z));
  if (!c.mid) {
    // LOD2: a stub that keeps the barrel in the silhouette, nothing more.
    tube(a, [{ z: -len, r: r * 1.4 }, { z: 0, r: r }], 4, mask, 0.7, false, 0, true, true);
    a.pop();
    return;
  }
  tube(a, decRings([
    { z: -len, r: r * 1.55, ao: 0.5 },
    { z: -len * 0.62, r: r * 1.35, ao: 0.6 },
    { z: -len * 0.5, r: r * 0.95, ao: 0.7 },
    { z: -len * 0.12, r: r * 0.9, ao: 0.85 },
    { z: -len * 0.06, r: r * 1.12, ao: 0.9 },
    { z: 0, r: r * 1.05, ao: 0.95 },
  ], c), c.fine, mask, 0.7, false, 0, true, false);
  // Bore: a dark hole at the muzzle, not a flat cap.
  tube(a, [{ z: -r * 1.6, r: r * 0.6 }, { z: 0, r: r * 0.95 }], c.fine, M.darkMech, 0.2, true);
  disc(a, -r * 1.6, r * 0.6, c.fine, M.darkMech, 0.12, 1);
  a.pop();
}

/**
 * Wing: a real solid with thickness, taper, sweep, dihedral and a beveled
 * leading edge. Lofted along its own +Z then rotated so span runs to +X.
 */
interface WingOpts {
  x: number; y: number; z: number;
  span: number;
  rootChord: number; tipChord: number;
  rootThick: number; tipThick: number;
  /** World +Z offset of the tip chord centre. Negative = swept back. */
  sweep: number;
  /** World +Y offset of the tip. */
  dihedral: number;
  segments: number;
  mask: Mask;
  /** Optional band applied to the outer third — team paint stripes live here. */
  tipMask?: Mask;
  ao: number;
  bev: number;
  capRoot?: boolean;
}

function wing(c: Ctx, o: WingOpts): void {
  const a = c.a;
  const segs = c.lod === 0 ? o.segments : 2;
  const secs: Sec[] = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const chord = o.rootChord + (o.tipChord - o.rootChord) * t;
    const thick = o.rootThick + (o.tipThick - o.rootThick) * t;
    // Local x maps to world -Z after the +90 deg Y rotation, hence the sign.
    const prof = offProf(
      rectProf(chord * 0.5, thick * 0.5, o.bev * (1 - 0.45 * t)),
      -o.sweep * t, o.dihedral * t,
    );
    secs.push({
      z: o.span * t,
      prof,
      mask: o.tipMask && t > 0.6 ? o.tipMask : undefined,
      ao: o.ao * (0.72 + 0.28 * t),
    });
  }
  a.push(trs(o.x, o.y, o.z, 0, Math.PI * 0.5, 0));
  loft(a, secs, o.mask, o.ao, o.capRoot ?? false, true);
  a.pop();
}

/**
 * RCS thruster cluster: a small chamfered pad with four dark ports.
 * Always placed at extremities — that is where the eye looks for scale cues.
 */
function rcs(c: Ctx, x: number, y: number, z: number, s: number, axis: 'x' | 'y' | 'z'): void {
  const a = c.a;
  const hw = axis === 'x' ? s * 0.32 : s;
  const hh = axis === 'y' ? s * 0.32 : s;
  const hd = axis === 'z' ? s * 0.32 : s;
  boxBev(a, x, y, z, hw, hh, hd, s * 0.22 * c.bev, M.graphite, 0.55);
  if (!c.hero) return;
  const off = s * 0.5;
  // Small pads only carry a pair of ports; the four-port cluster is for capitals.
  const ports = s >= 0.34 ? 4 : 2;
  for (let i = 0; i < ports; i++) {
    const dx = (i & 1 ? off : -off);
    const dy = (i & 2 ? off : -off);
    if (axis === 'x') boxSolid(a, x + hw * 0.55, y + dx, z + dy, s * 0.1, s * 0.2, s * 0.2, M.darkMech, 0.3);
    else if (axis === 'y') boxSolid(a, x + dx, y + hh * 0.55, z + dy, s * 0.2, s * 0.1, s * 0.2, M.darkMech, 0.3);
    else boxSolid(a, x + dx, y + dy, z + hd * 0.55, s * 0.2, s * 0.2, s * 0.1, M.darkMech, 0.3);
  }
}

/** Antenna whip with a base insulator and a tip beacon. Silhouette spice. */
function whip(
  c: Ctx, x: number, y: number, z: number, dx: number, dy: number, dz: number, r = 0.05,
): void {
  const a = c.a;
  boxBev(a, x, y, z, r * 3, r * 3, r * 3, r * c.bev, M.graphite, 0.5);
  strut(a, x, y, z, x + dx, y + dy, z + dz, r, r * 0.35, 3, M.mech, 0.7);
  gem(a, x + dx, y + dy, z + dz, r * 2.2, M.glow, 1);
}

/** Ribbed radiator panel — thin slab plus fins, angled by the caller. */
function radiator(
  c: Ctx, x: number, y: number, z: number, hw: number, hd: number, ribs: number, rot: number,
): void {
  const a = c.a;
  a.push(trs(x, y, z, 0, 0, rot));
  boxBev(a, 0, 0, 0, hw, hw * 0.09, hd, hw * 0.07 * c.bev, M.rad, 0.55);
  if (c.hero) {
    for (let i = 0; i < ribs; i++) {
      const t = (i + 0.5) / ribs;
      boxSolid(a, 0, 0, -hd + t * hd * 2, hw * 1.02, hw * 0.16, hd * 0.055, M.graphite, 0.45);
    }
  }
  a.pop();
}

/** Low sensor blister / dome — two rings and a cap. */
function blister(
  c: Ctx, x: number, y: number, z: number, r: number, h: number, mask: Mask = M.hull,
): void {
  const a = c.a;
  a.push(trs(x, y, z, -Math.PI * 0.5, 0, 0));
  tube(a, [
    { z: 0, r: r, ao: 0.6 },
    { z: h * 0.55, r: r * 0.86, ao: 0.9 },
    { z: h, r: r * 0.5, ao: 1 },
  ], c.fine + 2, mask, 0.9, false, 0, false, true);
  a.pop();
}

/**
 * Scatter chamfer-less greeble blocks along a line, sitting proud of a surface.
 * Every block sinks into the parent volume, so no coplanar faces are created.
 */
function greebleLine(
  c: Ctx,
  x0: number, y0: number, z0: number,
  x1: number, y1: number, z1: number,
  count: number, up: 'x' | 'y' | 'z', height: number, spread: number,
  mask: Mask, ao: number,
): void {
  const a = c.a, rng = c.rng;
  for (let i = 0; i < count; i++) {
    const t = (i + 0.5) / count + rng.sign() * (0.35 / count);
    const x = x0 + (x1 - x0) * t;
    const y = y0 + (y1 - y0) * t;
    const z = z0 + (z1 - z0) * t;
    const h = height * rng.range(0.45, 1.15);
    const w = spread * rng.range(0.5, 1.25);
    const d = spread * rng.range(0.5, 1.35);
    if (up === 'y') boxSolid(a, x, y + h * 0.35, z, w, h, d, mask, ao * rng.range(0.85, 1));
    else if (up === 'x') boxSolid(a, x + h * 0.35, y, z, h, w, d, mask, ao * rng.range(0.85, 1));
    else boxSolid(a, x, y, z + h * 0.35, w, d, h, mask, ao * rng.range(0.85, 1));
  }
}

/** Torpedo/missile round with a nose cone and tail fins. Tip lands on `z`. */
function round(
  c: Ctx, x: number, y: number, z: number, len: number, r: number, fins: boolean,
): void {
  const a = c.a;
  a.push(trs(x, y, z));
  tube(a, decRings([
    { z: -len, r: r * 0.55, ao: 0.5 },
    { z: -len * 0.88, r: r, ao: 0.6 },
    { z: -len * 0.14, r: r, ao: 0.85 },
    { z: 0, r: r * 0.12, ao: 1 },
  ], c), c.fine, M.ord, 0.8, false, 0, true, true);
  if (c.hero) {
    if (fins) {
      for (let i = 0; i < 2; i++) {
        const ang = Math.PI * (0.25 + i);
        a.push(trs(0, 0, 0, 0, 0, ang));
        boxSolid(a, r * 1.35, 0, -len * 0.86, r * 0.75, r * 0.06, len * 0.11, M.ord, 0.55);
        a.pop();
      }
    }
    gem(a, 0, 0, -len * 0.02, r * 0.16, M.glow, 1);
  }
  a.pop();
}

/**
 * Grid of recessed launch tubes on a forward-facing block face — the missile
 * corvette's identity. Cell mouths are real holes with a dark throat.
 */
function cellArray(
  c: Ctx, x: number, y: number, z: number, cols: number, rows: number,
  pitch: number, r: number, depth: number,
): void {
  const a = c.a;
  if (!c.mid) return; // LOD2: the launcher block reads, the cells do not
  for (let i = 0; i < cols; i++) {
    for (let j = 0; j < rows; j++) {
      const cx = x + (i - (cols - 1) * 0.5) * pitch;
      const cy = y + (j - (rows - 1) * 0.5) * pitch;
      a.push(trs(cx, cy, z));
      tube(a, [
        { z: 0, r: r, ao: 0.5 },
        { z: 0.04, r: r * 1.08, ao: 0.65 },
      ], 6, M.graphite, 0.6);
      tube(a, [
        { z: -depth, r: r * 0.9, ao: 0.15 },
        { z: 0, r: r, ao: 0.35 },
      ], 6, M.darkMech, 0.25, true);
      disc(a, -depth, r * 0.9, 6, M.darkMech, 0.12, 1);
      a.pop();
    }
  }
}

// ---------------------------------------------------------------------------
// SCOUT — "Probe Scout", 19 m. Silhouette: needle nose, dorsal sensor mast,
// wide-set engine booms on thin stalks, single tall tail fin. Reads as recon.
// ---------------------------------------------------------------------------

function buildScout(c: Ctx): void {
  const a = c.a, b = c.bev;

  // --- central fuselage: narrow, tall, faceted ---
  loft(a, dec([
    { z: -7.9, prof: rectProf(0.82, 0.74, 0.24 * b), ao: 0.68 },
    { z: -6.1, prof: rectProf(1.06, 0.94, 0.3 * b), ao: 0.8 },
    { z: -3.2, prof: rectProf(1.3, 1.1, 0.36 * b), ao: 0.94 },
    { z: -0.4, prof: rectProf(1.34, 1.14, 0.36 * b), ao: 1 },
    { z: 2.6, prof: rectProf(1.16, 0.96, 0.32 * b), ao: 1 },
    { z: 4.9, prof: rectProf(0.8, 0.66, 0.24 * b), ao: 1 },
    { z: 6.5, prof: rectProf(0.42, 0.4, 0.14 * b), ao: 0.95 },
  ], c), M.hull, 1);

  // --- long sensor probe: the single strongest silhouette cue ---
  tube(a, decRings([
    { z: 6.3, r: 0.34, ao: 0.9 },
    { z: 7.2, r: 0.26, ao: 1 },
    { z: 7.45, r: 0.36, ao: 1, mask: M.graphite },
    { z: 7.7, r: 0.22, ao: 1 },
    { z: 9.5, r: 0.05, ao: 1 },
  ], c), c.fine, M.mech, 0.95, false, 0, false, true);
  gem(a, 0, 0, 9.5, 0.14, M.glow, 1);

  // --- dorsal sensor mast + canted scanning panel ---
  if (c.mid) {
    boxBev(a, 0, 1.55, -1.4, 0.28, 0.75, 0.75, 0.12 * b, M.graphite, 0.6);
    a.push(trs(0, 2.5, -1.6, -0.34, 0, 0));
    boxBev(a, 0, 0, 0, 1.15, 0.11, 0.85, 0.09 * b, M.paintSoft, 0.95);
    if (c.hero) {
      boxSolid(a, 0, -0.16, 0, 0.5, 0.1, 0.4, M.mech, 0.5);
      greebleLine(c, -0.9, 0.13, -0.6, 0.9, 0.13, 0.6, 4, 'y', 0.07, 0.12, M.graphite, 0.8);
    }
    a.pop();
  }

  // --- cockpit ---
  canopy(c, 1.9, 4.6, 0.62, 0.92, 0.44);

  // --- canards: small forward-swept planes at the shoulders ---
  mirrorX(a, () => {
    wing(c, {
      x: 1.15, y: -0.05, z: 1.6, span: 3.1,
      rootChord: 3.0, tipChord: 1.5, rootThick: 0.42, tipThick: 0.16,
      sweep: -1.4, dihedral: 0.35, segments: 3,
      mask: M.hull, tipMask: M.paint, ao: 0.95, bev: 0.14 * b,
    });
    // Wing-tip pod with a nav light.
    if (c.mid) {
      boxBev(a, 4.25, 0.35, 0.3, 0.16, 0.16, 0.7, 0.07 * b, M.graphite, 0.8);
      gem(a, 4.25, 0.35, 1.05, 0.11, M.glow, 1);
    }
  });

  // --- engine booms on thin outrigger stalks (mounts: +-2.1, 0.1, -8.2) ---
  mirrorX(a, () => {
    strut(a, 1.15, 0.1, -3.4, 2.1, 0.1, -3.9, 0.2, 0.24, 4, M.mech, 0.55, Math.PI * 0.25);
    loft(a, dec([
      { z: -8.3, prof: rectProf(0.78, 0.72, 0.2 * b), ao: 0.6 },
      { z: -6.6, prof: rectProf(0.86, 0.8, 0.24 * b), ao: 0.75 },
      { z: -1.6, prof: rectProf(0.8, 0.74, 0.22 * b), ao: 0.9 },
      { z: 0.6, prof: rectProf(0.62, 0.58, 0.18 * b), ao: 1 },
      { z: 1.5, prof: rectProf(0.36, 0.34, 0.1 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 2.1, 0.1) })), M.hull, 0.9);
    intake(c, 2.1, 0.1, 1.5, 0.34, 0.9);
    nozzle(c, 2.1, 0.1, -8.2, 0.85);
    if (c.hero) {
      greebleLine(c, 2.1, 0.85, -6.6, 2.1, 0.85, -2.0, 5, 'y', 0.1, 0.16, M.graphite, 0.7);
      boxSolid(a, 2.85, 0.1, -4.4, 0.09, 0.3, 1.4, M.mech, 0.6);
    }
  });

  // --- single tall tail fin ---
  a.push(trs(0, 0, 0, 0, 0, Math.PI * 0.5));
  wing(c, {
    x: 0, y: 0, z: -6.0, span: 2.9,
    rootChord: 4.4, tipChord: 1.25, rootThick: 0.34, tipThick: 0.14,
    sweep: -2.9, dihedral: 0, segments: 3,
    mask: M.hull, tipMask: M.paint, ao: 0.92, bev: 0.12 * b,
  });
  a.pop();

  // --- ventral fins + hardpoints (+-1.6, -0.2, 7.5) ---
  if (c.mid) {
    mirrorX(a, () => {
      boxBev(a, 0.95, -1.1, -4.6, 0.1, 0.62, 1.3, 0.07 * b, M.paintSoft, 0.7);
      boxBev(a, 1.55, -0.25, 6.3, 0.32, 0.3, 1.5, 0.12 * b, M.graphite, 0.75);
      barrel(c, 1.6, -0.2, 7.5, 1.9, 0.13);
    });
  }

  if (c.hero) {
    // Spine ribs, access hatches, RCS, whips.
    greebleLine(c, 0, 1.12, -5.6, 0, 1.12, -2.4, 4, 'y', 0.13, 0.24, M.graphite, 0.7);
    greebleLine(c, 0, -1.12, -3.0, 0, -1.12, 3.2, 5, 'y', -0.1, 0.28, M.graphite, 0.6);
    mirrorX(a, () => {
      greebleLine(c, 1.3, 0.2, -3.0, 1.3, 0.2, 2.2, 4, 'x', 0.08, 0.2, M.graphite, 0.7);
      rcs(c, 1.05, 0.5, 5.6, 0.2, 'x');
      rcs(c, 3.7, 0.4, 0.2, 0.16, 'y');
      gem(a, 1.28, -0.5, -1.2, 0.08, M.glow, 1);
    });
    whip(c, 0, 1.05, -3.6, 0, 1.7, -0.9, 0.045);
    whip(c, 0.5, -1.0, -1.2, 0.35, -0.95, 0.4, 0.035);
    boxBev(a, 0, 1.2, 3.0, 0.3, 0.16, 0.5, 0.06 * b, M.mech, 0.7);
  }
}

// ---------------------------------------------------------------------------
// INTERCEPTOR — "Talon", 23 m. Silhouette: forward-swept wings with dihedral,
// twin canted tail fins, cockpit well forward, fused twin nacelles.
// ---------------------------------------------------------------------------

function buildInterceptor(c: Ctx): void {
  const a = c.a, b = c.bev;

  // --- fuselage: chisel-nosed, flat-sided, widest at the wing box ---
  loft(a, dec([
    { z: -9.9, prof: rectProf(1.0, 0.88, 0.28 * b), ao: 0.6 },
    { z: -7.4, prof: rectProf(1.36, 1.14, 0.34 * b), ao: 0.76 },
    { z: -3.4, prof: rectProf(1.66, 1.34, 0.4 * b), ao: 0.92 },
    { z: 0.4, prof: rectProf(1.72, 1.36, 0.42 * b), ao: 1 },
    { z: 4.2, prof: rectProf(1.5, 1.12, 0.36 * b), ao: 1 },
    { z: 7.6, prof: rectProf(1.06, 0.8, 0.28 * b), ao: 1 },
    { z: 10.0, prof: rectProf(0.6, 0.5, 0.2 * b), ao: 0.95 },
    { z: 11.5, prof: rectProf(0.26, 0.22, 0.09 * b), ao: 0.9 },
  ], c), M.hull, 1);

  // --- dorsal structural spine, exposed ribs ---
  if (c.mid) {
    loft(a, dec([
      { z: -8.4, prof: rectProf(0.44, 0.3, 0.1 * b), ao: 0.5 },
      { z: -5.0, prof: rectProf(0.52, 0.42, 0.12 * b), ao: 0.6 },
      { z: 1.4, prof: rectProf(0.55, 0.46, 0.12 * b), ao: 0.7 },
      { z: 4.4, prof: rectProf(0.44, 0.34, 0.1 * b), ao: 0.8 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, 1.28) })), M.graphite, 0.65);
  }
  if (c.hero) {
    greebleLine(c, 0, 1.62, -7.8, 0, 1.62, 3.8, 5, 'y', 0.12, 0.34, M.mech, 0.6);
  }

  // --- cockpit, well forward, with a blended headrest fairing ---
  canopy(c, 4.4, 8.1, 0.8, 1.02, 0.6);
  if (c.mid) {
    loft(a, [
      { z: 2.2, prof: canopyProf(0.85, 0.5, 1.02) },
      { z: 4.4, prof: canopyProf(0.86, 0.62, 1.02) },
    ], M.hull, 0.85, true, false);
  }

  // --- forward-swept main wings ---
  mirrorX(a, () => {
    wing(c, {
      x: 1.5, y: -0.15, z: -1.2, span: 5.0,
      rootChord: 6.6, tipChord: 2.6, rootThick: 0.86, tipThick: 0.24,
      sweep: 2.6, dihedral: 0.95, segments: 4,
      mask: M.hull, tipMask: M.paint, ao: 0.95, bev: 0.2 * b,
    });
    // Leading-edge root extension so the wing has a real join, not a butt cut.
    if (c.mid) {
      wing(c, {
        x: 1.55, y: -0.1, z: 1.9, span: 1.5,
        rootChord: 3.4, tipChord: 1.2, rootThick: 0.6, tipThick: 0.3,
        sweep: 0.9, dihedral: 0.2, segments: 2,
        mask: M.hull, ao: 0.9, bev: 0.16 * b,
      });
    }
    // Wing-tip: canted winglet + pod + nav light.
    if (c.mid) {
      a.push(trs(6.5, 0.9, 1.35, 0, 0, -0.42));
      boxBev(a, 0, 0.62, 0, 0.11, 0.72, 1.15, 0.09 * b, M.paint, 0.95);
      a.pop();
    }
    if (c.mid) {
      boxBev(a, 6.5, 0.85, 0.5, 0.24, 0.24, 1.5, 0.1 * b, M.graphite, 0.85);
      gem(a, 6.5, 0.85, 2.05, 0.13, M.glow, 1);
    }
    if (c.hero) {
      // Under-wing panel steps and a pylon stub.
      greebleLine(c, 2.6, -0.42, 0.4, 5.6, 0.2, 1.6, 3, 'y', -0.12, 0.3, M.graphite, 0.55);
      boxBev(a, 3.4, -0.55, 0.2, 0.4, 0.2, 1.1, 0.08 * b, M.mech, 0.6);
    }
  });

  // --- twin nacelles fused to the flanks (mounts +-2.6, 0.15, -9.6) ---
  mirrorX(a, () => {
    loft(a, dec([
      { z: -9.7, prof: rectProf(1.06, 1.0, 0.28 * b), ao: 0.55 },
      { z: -7.8, prof: rectProf(1.18, 1.12, 0.32 * b), ao: 0.7 },
      { z: -3.0, prof: rectProf(1.1, 1.06, 0.3 * b), ao: 0.85 },
      { z: 1.0, prof: rectProf(0.9, 0.9, 0.26 * b), ao: 0.95 },
      { z: 3.0, prof: rectProf(0.62, 0.62, 0.18 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 2.6, 0.15) })), M.hull, 0.9);
    intake(c, 2.6, 0.15, 3.0, 0.58, 1.5);
    nozzle(c, 2.6, 0.15, -9.6, 1.05);
    // Paint collar around the exhaust.
    loft(a, [
      { z: -8.9, prof: offProf(rectProf(1.2, 1.14, 0.3 * b), 2.6, 0.15) },
      { z: -8.2, prof: offProf(rectProf(1.2, 1.14, 0.3 * b), 2.6, 0.15) },
    ], M.paint, 0.72);
    if (c.hero) {
      greebleLine(c, 2.6, 1.15, -7.6, 2.6, 1.15, -1.0, 3, 'y', 0.12, 0.3, M.graphite, 0.6);
      boxSolid(a, 2.6, -1.1, -5.6, 0.5, 0.12, 1.5, M.graphite, 0.5);
    }
  });

  // --- twin canted tail fins ---
  mirrorX(a, () => {
    a.push(trs(1.9, 1.0, -7.2, 0, 0, -0.36));
    wing(c, {
      x: 0, y: 0, z: 0, span: 2.8,
      rootChord: 5.6, tipChord: 1.8, rootThick: 0.34, tipThick: 0.14,
      sweep: -3.4, dihedral: 0, segments: 3,
      mask: M.hull, tipMask: M.paint, ao: 0.9, bev: 0.12 * b,
    });
    a.pop();
  });

  // --- chin gun fairing + barrels at (+-2.4, -0.35, 8.4) ---
  if (c.mid) {
    boxBev(a, 0, -0.72, 7.0, 1.15, 0.42, 2.1, 0.16 * b, M.graphite, 0.7);
    mirrorX(a, () => {
      boxBev(a, 2.4, -0.35, 6.4, 0.36, 0.34, 1.6, 0.12 * b, M.hullWorn, 0.8);
      barrel(c, 2.4, -0.35, 8.4, 2.4, 0.17);
    });
  }

  if (c.hero) {
    mirrorX(a, () => {
      greebleLine(c, 1.35, -0.9, -4.4, 1.35, -0.9, 2.6, 3, 'y', -0.12, 0.34, M.graphite, 0.55);
      rcs(c, 1.15, 0.9, 9.2, 0.22, 'x');
      rcs(c, 0.9, -1.1, -8.4, 0.2, 'y');
      gem(a, 1.5, 1.2, 5.4, 0.09, M.glow, 1);
    });
    whip(c, 0, 1.55, -4.4, 0, 2.1, -1.6, 0.05);
    whip(c, 0, -1.3, 4.0, 0.0, -1.9, 5.0, 0.04);

  }
}

// ---------------------------------------------------------------------------
// BOMBER — "Lance", 27 m. Silhouette: broad low delta, blunt armoured nose,
// externally racked torpedoes, twin heavy engines, twin outboard fins.
// ---------------------------------------------------------------------------

function buildBomber(c: Ctx): void {
  const a = c.a, b = c.bev;

  // --- fuselage: wide, flat, armoured. Deliberately squat vs the interceptor.
  loft(a, dec([
    { z: -11.4, prof: rectProf(2.0, 1.24, 0.34 * b), ao: 0.58 },
    { z: -8.4, prof: rectProf(2.34, 1.42, 0.4 * b), ao: 0.72 },
    { z: -3.0, prof: rectProf(2.6, 1.52, 0.44 * b), ao: 0.9 },
    { z: 2.4, prof: rectProf(2.5, 1.44, 0.42 * b), ao: 1 },
    { z: 7.0, prof: rectProf(2.0, 1.2, 0.36 * b), ao: 1 },
    { z: 10.8, prof: rectProf(1.4, 0.92, 0.28 * b), ao: 1 },
    { z: 13.5, prof: rectProf(0.9, 0.66, 0.22 * b), ao: 0.9 },
  ], c), M.hull, 1);

  // --- bolt-on nose armour: a stepped brow over the cockpit ---
  if (c.mid) {
    loft(a, dec([
      { z: 7.2, prof: rectProf(1.72, 0.5, 0.2 * b) },
      { z: 10.6, prof: rectProf(1.3, 0.42, 0.16 * b) },
      { z: 13.2, prof: rectProf(0.82, 0.3, 0.12 * b) },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, 0.72), ao: 0.95 })), M.paintSoft, 0.95);
  }

  // --- broad delta wing ---
  mirrorX(a, () => {
    wing(c, {
      x: 2.3, y: -0.5, z: -1.6, span: 6.9,
      rootChord: 13.2, tipChord: 3.4, rootThick: 1.15, tipThick: 0.3,
      sweep: -3.4, dihedral: 0.5, segments: 3,
      mask: M.hull, tipMask: M.paint, ao: 0.95, bev: 0.26 * b,
    });
    // Outboard fin standing on the wing — breaks the flat delta silhouette.
    a.push(trs(6.6, -0.15, -3.6, 0, 0, -0.2));
    wing(c, {
      x: 0, y: 0, z: 0, span: 2.5,
      rootChord: 4.2, tipChord: 1.6, rootThick: 0.36, tipThick: 0.14,
      sweep: -1.6, dihedral: 0, segments: 3,
      mask: M.hull, tipMask: M.paint, ao: 0.92, bev: 0.12 * b,
    });
    a.pop();
    if (c.mid) {
      boxBev(a, 8.9, -0.3, -3.2, 0.28, 0.28, 1.7, 0.11 * b, M.graphite, 0.85);
      gem(a, 8.9, -0.3, -1.4, 0.14, M.glow, 1);
    }
    if (c.hero) {
      greebleLine(c, 3.4, -1.0, -4.0, 7.4, -0.7, -3.0, 3, 'y', -0.14, 0.4, M.graphite, 0.5);
      greebleLine(c, 3.2, 0.42, 1.4, 6.4, 0.72, -2.4, 3, 'y', 0.13, 0.42, M.graphite, 0.7);
      rcs(c, 8.9, -0.3, -4.8, 0.26, 'y');
    }
  });

  // --- external torpedo racks: tips land exactly on (+-3.2, -1.4, 5.0) ---
  mirrorX(a, () => {
    // Pylon down from the wing root box.
    boxBev(a, 3.2, -0.9, 2.4, 0.34, 0.62, 2.6, 0.12 * b, M.graphite, 0.55);
    round(c, 3.2, -1.4, 5.0, 6.4, 0.5, true);
    if (c.mid) {
      // Second round of the pair, staggered aft and outboard.
      boxBev(a, 4.35, -0.85, 1.2, 0.3, 0.55, 2.2, 0.1 * b, M.graphite, 0.5);
      round(c, 4.35, -1.32, 3.6, 5.6, 0.44, true);
    }
    if (c.hero) {
      // Rack cradles.
      boxSolid(a, 3.2, -1.05, 3.6, 0.42, 0.2, 0.16, M.mech, 0.5);
      boxSolid(a, 3.2, -1.05, 1.2, 0.42, 0.2, 0.16, M.mech, 0.5);
    }
  });

  // --- ventral bomb bay: a recessed well with a raised door lip ---
  if (c.mid) boxBev(a, 0, -1.42, 0.6, 1.24, 0.2, 3.6, 0.1 * b, M.graphite, 0.35);
  if (c.hero) {
    mirrorX(a, () => {
      boxSolid(a, 0.72, -1.62, 0.6, 0.6, 0.08, 3.5, M.darkMech, 0.3);
      greebleLine(c, 1.4, -1.5, -2.4, 1.4, -1.5, 3.4, 2, 'y', -0.1, 0.28, M.mech, 0.4);
    });
  }

  // --- armoured cockpit, small and set low between the brow and the spine ---
  canopy(c, 7.4, 10.2, 0.72, 0.9, 0.4);

  // --- twin heavy engines (mounts +-3.0, 0.2, -11.0) ---
  mirrorX(a, () => {
    loft(a, dec([
      { z: -11.1, prof: rectProf(1.4, 1.3, 0.3 * b), ao: 0.5 },
      { z: -9.0, prof: rectProf(1.55, 1.44, 0.34 * b), ao: 0.68 },
      { z: -4.6, prof: rectProf(1.45, 1.35, 0.32 * b), ao: 0.85 },
      { z: -0.6, prof: rectProf(1.1, 1.05, 0.26 * b), ao: 0.95 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 3.0, 0.2) })), M.hull, 0.9);
    nozzle(c, 3.0, 0.2, -11.0, 1.25);
    loft(a, [
      { z: -10.2, prof: offProf(rectProf(1.6, 1.5, 0.32 * b), 3.0, 0.2) },
      { z: -9.4, prof: offProf(rectProf(1.6, 1.5, 0.32 * b), 3.0, 0.2) },
    ], M.paint, 0.7);
    if (c.hero) {
      greebleLine(c, 3.0, 1.6, -9.4, 3.0, 1.6, -2.4, 3, 'y', 0.15, 0.38, M.mech, 0.6);
    }
  });

  // --- aft avionics block between the nacelles, plus a rudder ---
  boxBev(a, 0, 0.25, -12.2, 1.55, 1.15, 1.35, 0.3 * b, M.hull, 0.62);
  if (c.mid) {
    boxBev(a, 0, 1.5, -12.0, 0.34, 0.95, 1.3, 0.14 * b, M.paintSoft, 0.8);
    gem(a, 0, 2.5, -12.2, 0.16, M.glow, 1);
  }

  // --- dorsal: radiators, turret blister, whips ---
  if (c.mid) {
    mirrorX(a, () => {
      radiator(c, 1.5, 1.75, -6.0, 1.0, 2.4, 2, -0.28);
    });
    boxBev(a, 0, 1.72, 3.4, 0.62, 0.3, 1.1, 0.12 * b, M.mech, 0.75);
  }

  if (c.hero) {
    greebleLine(c, 0, 1.6, -8.6, 0, 1.6, -3.4, 3, 'y', 0.16, 0.42, M.graphite, 0.6);
    mirrorX(a, () => {
      greebleLine(c, 2.1, 0.4, 5.6, 2.1, 0.4, 10.4, 3, 'x', 0.12, 0.32, M.graphite, 0.7);
      rcs(c, 1.6, 1.0, 12.0, 0.26, 'x');
      gem(a, 2.3, 1.3, 0.4, 0.1, M.glow, 1);
    });
    whip(c, 0.4, 1.6, -4.4, 0.5, 2.4, -2.6, 0.055);
    whip(c, -0.4, 1.6, -4.4, -0.5, 2.3, -2.2, 0.05);
  }
}

// ---------------------------------------------------------------------------
// ASSAULT CORVETTE — "Hammer", 44 m. Silhouette: slab-sided brawler, armoured
// ram prow, four gun pods on sponsons, exposed aft trusses and radiators.
// ---------------------------------------------------------------------------

function buildAssaultCorvette(c: Ctx): void {
  const a = c.a, b = c.bev;

  // --- main hull: heavy rectangular block with a stepped waist ---
  loft(a, dec([
    { z: -18.4, prof: rectProf(3.0, 2.3, 0.5 * b), ao: 0.55 },
    { z: -14.0, prof: rectProf(3.5, 2.7, 0.6 * b), ao: 0.68 },
    { z: -6.0, prof: rectProf(3.8, 2.9, 0.66 * b), ao: 0.85 },
    { z: 2.0, prof: rectProf(3.7, 2.8, 0.64 * b), ao: 1 },
    { z: 8.0, prof: rectProf(3.3, 2.5, 0.58 * b), ao: 1 },
    { z: 13.0, prof: rectProf(2.6, 2.0, 0.48 * b), ao: 1 },
    { z: 17.5, prof: rectProf(1.7, 1.4, 0.36 * b), ao: 0.95 },
    { z: 22.0, prof: rectProf(0.7, 0.62, 0.2 * b), ao: 0.9 },
  ], c), M.hull, 1);

  // --- ram prow: an armour wedge bolted over the nose ---
  if (c.mid) {
    loft(a, dec([
      { z: 10.5, prof: rectProf(2.5, 1.05, 0.34 * b), ao: 0.9 },
      { z: 15.0, prof: rectProf(1.9, 0.85, 0.28 * b), ao: 0.95 },
      { z: 19.0, prof: rectProf(1.15, 0.6, 0.2 * b), ao: 1 },
      { z: 21.8, prof: rectProf(0.42, 0.32, 0.1 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, 0.5) })), M.paintSoft, 0.95);
    loft(a, dec([
      { z: 10.5, prof: rectProf(2.3, 0.8, 0.3 * b), ao: 0.6 },
      { z: 16.0, prof: rectProf(1.6, 0.6, 0.22 * b), ao: 0.7 },
      { z: 20.5, prof: rectProf(0.7, 0.34, 0.12 * b), ao: 0.75 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, -1.3) })), M.hullWorn, 0.7);
  }

  // --- dorsal command block + sensor ridge ---
  boxBev(a, 0, 2.95, 5.6, 1.9, 1.05, 4.2, 0.42 * b, M.hull, 0.95);
  canopy(c, 7.2, 9.6, 1.0, 3.75, 0.55);
  if (c.mid) {
    loft(a, dec([
      { z: -12.0, prof: rectProf(1.05, 0.62, 0.2 * b), ao: 0.6 },
      { z: -4.0, prof: rectProf(1.25, 0.8, 0.24 * b), ao: 0.7 },
      { z: 1.6, prof: rectProf(1.15, 0.72, 0.22 * b), ao: 0.8 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, 3.1), mask: M.graphite })), M.graphite, 0.7);
    blister(c, 0, 3.85, -2.0, 0.85, 0.6, M.graphite);
    boxBev(a, 0, 4.4, -8.4, 0.5, 1.1, 1.4, 0.16 * b, M.mech, 0.6);
  }

  // --- sponsons + dorsal gun pods at (+-4.6, 2.2, 9.0), size 1.6 ---
  mirrorX(a, () => {
    boxBev(a, 3.9, 1.9, 8.4, 1.15, 0.9, 3.4, 0.28 * b, M.paintSoft, 0.85);
    // Barbette ring centred on the hardpoint, twin barrels forward of it.
    a.push(trs(4.6, 2.2, 9.0));
    tube(a, [
      { z: -1.5, r: 1.5, ao: 0.6 },
      { z: -0.5, r: 1.55, ao: 0.75 },
      { z: 0.1, r: 1.25, ao: 0.9 },
    ], c.sides, M.graphite, 0.8, false, 0, false, true);
    a.pop();
    barrel(c, 4.1, 2.35, 11.6, 2.9, 0.24);
    barrel(c, 5.1, 2.35, 11.6, 2.9, 0.24);
    if (c.hero) {
      boxSolid(a, 4.6, 3.15, 8.2, 0.7, 0.2, 1.0, M.mech, 0.6);
      greebleLine(c, 3.4, 1.0, 6.6, 3.4, 1.0, 10.4, 4, 'x', 0.14, 0.28, M.graphite, 0.55);
    }
  });

  // --- ventral gun pods at (+-3.9, -2.4, 2.0) ---
  if (c.mid) {
    mirrorX(a, () => {
      boxBev(a, 3.5, -2.2, 1.4, 1.0, 0.85, 3.0, 0.26 * b, M.paintSoft, 0.8);
      a.push(trs(3.9, -2.4, 2.0));
      tube(a, [
        { z: -1.4, r: 1.4, ao: 0.5 },
        { z: -0.4, r: 1.45, ao: 0.65 },
        { z: 0.1, r: 1.15, ao: 0.8 },
      ], c.sides, M.graphite, 0.7, false, 0, false, true);
      a.pop();
      barrel(c, 3.55, -2.4, 4.4, 2.6, 0.22);
      barrel(c, 4.35, -2.4, 4.4, 2.6, 0.22);
    });
  }

  // --- engines (mounts +-4.4, 0.4, -18.0) on flank nacelles ---
  mirrorX(a, () => {
    loft(a, dec([
      { z: -18.2, prof: rectProf(2.1, 2.0, 0.42 * b), ao: 0.5 },
      { z: -15.0, prof: rectProf(2.35, 2.2, 0.48 * b), ao: 0.65 },
      { z: -8.0, prof: rectProf(2.2, 2.1, 0.46 * b), ao: 0.8 },
      { z: -2.0, prof: rectProf(1.75, 1.7, 0.38 * b), ao: 0.92 },
      { z: 1.6, prof: rectProf(1.15, 1.15, 0.28 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 4.4, 0.4) })), M.hull, 0.9);
    intake(c, 4.4, 0.4, 1.6, 1.05, 2.4);
    nozzle(c, 4.4, 0.4, -18.0, 1.9);
    loft(a, [
      { z: -16.8, prof: offProf(rectProf(2.42, 2.28, 0.46 * b), 4.4, 0.4) },
      { z: -15.4, prof: offProf(rectProf(2.42, 2.28, 0.46 * b), 4.4, 0.4) },
    ], M.paint, 0.7);
    if (c.hero) {
      greebleLine(c, 4.4, 2.5, -16.0, 4.4, 2.5, -3.0, 5, 'y', 0.22, 0.5, M.mech, 0.6);
      greebleLine(c, 6.7, 0.4, -14.0, 6.7, 0.4, -3.0, 4, 'x', 0.18, 0.44, M.graphite, 0.6);
      greebleLine(c, 4.4, -1.9, -14.0, 4.4, -1.9, -4.0, 3, 'y', -0.16, 0.42, M.graphite, 0.45);
    }
  });

  // --- exposed aft structure: trusses between the hull and nacelles ---
  if (c.mid) {
    mirrorX(a, () => {
      strut(a, 3.4, 1.6, -12.0, 4.4, 1.4, -12.0, 0.26, 0.26, 4, M.mech, 0.5, Math.PI * 0.25);
      strut(a, 3.4, -1.4, -9.0, 4.4, -1.2, -9.0, 0.24, 0.24, 4, M.mech, 0.5, Math.PI * 0.25);
      strut(a, 3.5, 0.4, -16.5, 4.4, 0.4, -14.0, 0.2, 0.2, 4, M.mech, 0.45, Math.PI * 0.25);
      radiator(c, 3.4, 2.2, -15.0, 1.5, 3.0, 6, -0.5);
    });
    // Aft armour cap + docking bumper carries the hull back to -22.
    boxBev(a, 0, 0.2, -20.2, 2.4, 1.9, 1.9, 0.4 * b, M.graphite, 0.5);
    boxBev(a, 0, 0.2, -21.7, 1.5, 1.2, 0.5, 0.2 * b, M.mech, 0.45);
  }

  if (c.hero) {
    // Heavy plate steps, ladder rails, vents, lights.
    greebleLine(c, 0, 2.35, -14.0, 0, 2.35, -2.0, 5, 'y', 0.2, 0.52, M.graphite, 0.6);
    mirrorX(a, () => {
      greebleLine(c, 3.9, 1.2, -4.0, 3.9, 1.2, 10.0, 5, 'x', 0.18, 0.5, M.graphite, 0.7);
      greebleLine(c, 3.6, -1.6, -6.0, 3.6, -1.6, 8.0, 4, 'x', 0.16, 0.46, M.graphite, 0.55);
      greebleLine(c, 1.6, -2.95, -10.0, 1.6, -2.95, 6.0, 4, 'y', -0.18, 0.48, M.mech, 0.45);
      gem(a, 3.9, 2.6, 1.0, 0.13, M.glow, 1);
      gem(a, 3.9, -2.5, -6.0, 0.13, M.glow, 1);
      rcs(c, 2.4, 2.9, 15.0, 0.4, 'y');
      rcs(c, 3.9, 1.0, -17.4, 0.34, 'x');
      whip(c, 1.0, 4.0, -6.0, 0.9, 5.4, -4.4, 0.07);
    });
    whip(c, 0, 4.9, -8.4, 0, 6.6, -7.4, 0.08);
    blister(c, 0, -3.0, 4.0, 0.7, 0.5, M.graphite);
  }
}

// ---------------------------------------------------------------------------
// MISSILE CORVETTE — "Quiver", 47 m. Silhouette: slim spine, two stepped
// shoulder launcher blocks with visible cells, big forward radar panel.
// ---------------------------------------------------------------------------

function buildMissileCorvette(c: Ctx): void {
  const a = c.a, b = c.bev;

  // --- fuselage: long and narrow, deliberately slimmer than the Hammer ---
  loft(a, dec([
    { z: -19.8, prof: rectProf(2.2, 1.9, 0.42 * b), ao: 0.55 },
    { z: -15.4, prof: rectProf(2.6, 2.2, 0.5 * b), ao: 0.68 },
    { z: -7.0, prof: rectProf(2.85, 2.35, 0.54 * b), ao: 0.85 },
    { z: 1.0, prof: rectProf(2.8, 2.25, 0.52 * b), ao: 1 },
    { z: 8.0, prof: rectProf(2.4, 1.95, 0.46 * b), ao: 1 },
    { z: 14.0, prof: rectProf(1.7, 1.45, 0.36 * b), ao: 1 },
    { z: 18.6, prof: rectProf(1.0, 0.9, 0.26 * b), ao: 0.95 },
    { z: 21.4, prof: rectProf(0.5, 0.46, 0.16 * b), ao: 0.9 },
  ], c), M.hull, 1);

  // --- long nose sensor boom out to the 23.5 m mark ---
  tube(a, [
    { z: 21.2, r: 0.42, ao: 0.9 },
    { z: 22.2, r: 0.3, ao: 1 },
    { z: 22.5, r: 0.44, ao: 1, mask: M.graphite },
    { z: 22.8, r: 0.24, ao: 1 },
    { z: 23.5, r: 0.07, ao: 1 },
  ], c.fine, M.mech, 0.95, false, 0, false, true);

  // --- forward phased-array radar panel: unmistakable class marker ---
  a.push(trs(0, 2.9, 12.0, -0.3, 0, 0));
  boxBev(a, 0, 0, 0, 2.0, 0.2, 1.5, 0.16 * b, M.graphite, 0.85);
  boxBev(a, 0, 0.24, 0, 1.75, 0.1, 1.28, 0.1 * b, M.paintSoft, 1);
  if (c.hero) {
    for (let i = 0; i < 4; i++) {
      boxSolid(a, 0, 0.3, -1.0 + i * 0.66, 1.7, 0.05, 0.11, M.mech, 0.7);
    }
  }
  a.pop();
  boxBev(a, 0, 2.2, 12.0, 0.7, 0.8, 0.9, 0.2 * b, M.mech, 0.6);

  // --- cockpit, low and forward ---
  canopy(c, 14.4, 17.2, 0.86, 1.3, 0.5);

  // --- stepped shoulder launchers. Front faces land on the hardpoints:
  //     block A front face z = +1.0, block B front face z = -4.0 (both y = 3.0)
  mirrorX(a, () => {
    // Shoulder pylon tying the launcher to the hull.
    boxBev(a, 4.0, 2.0, -3.0, 1.3, 1.0, 5.4, 0.3 * b, M.paintSoft, 0.75);
    // Block A (forward, shallower) — its face is hardpoint 1.
    boxBev(a, 5.2, 3.0, -2.2, 1.55, 1.45, 3.2, 0.3 * b, M.hull, 0.95);
    cellArray(c, 5.2, 3.0, 1.02, 2, 2, 1.4, 0.5, 1.1);
    // Block B (aft, taller, so its face reads above and below block A).
    boxBev(a, 5.2, 3.0, -7.9, 1.7, 2.3, 3.9, 0.32 * b, M.hull, 0.88);
    cellArray(c, 5.2, 4.05, -3.98, 2, 1, 1.4, 0.5, 1.1);
    cellArray(c, 5.2, 1.95, -3.98, 2, 1, 1.4, 0.5, 1.1);
    if (c.mid) {
      // Blast deflector rails on top of the launchers.
      boxSolid(a, 5.2, 4.55, -2.4, 1.5, 0.12, 3.0, M.graphite, 0.6);
      boxBev(a, 6.9, 3.0, -6.4, 0.16, 1.5, 2.6, 0.1 * b, M.paint, 0.9);
    }
    if (c.hero) {
      greebleLine(c, 5.2, 4.6, -10.6, 5.2, 4.6, -5.6, 5, 'y', 0.2, 0.4, M.mech, 0.6);
      greebleLine(c, 6.9, 2.4, -10.4, 6.9, 2.4, -5.4, 4, 'x', 0.16, 0.34, M.graphite, 0.6);
      greebleLine(c, 3.9, 1.2, -5.6, 3.9, 1.2, 0.4, 4, 'x', 0.14, 0.3, M.graphite, 0.55);
      gem(a, 5.2, 4.7, -0.4, 0.13, M.glow, 1);
    }
  });

  // --- dorsal spine between the launchers ---
  if (c.mid) {
    loft(a, dec([
      { z: -14.0, prof: rectProf(0.9, 0.6, 0.2 * b), ao: 0.6 },
      { z: -4.0, prof: rectProf(1.1, 0.78, 0.24 * b), ao: 0.7 },
      { z: 6.0, prof: rectProf(0.95, 0.66, 0.22 * b), ao: 0.8 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 0, 2.5) })), M.graphite, 0.7);
  }

  // --- engines (mounts +-4.8, 0.3, -19.5) ---
  mirrorX(a, () => {
    loft(a, dec([
      { z: -19.7, prof: rectProf(2.2, 2.1, 0.44 * b), ao: 0.5 },
      { z: -16.6, prof: rectProf(2.45, 2.3, 0.5 * b), ao: 0.66 },
      { z: -9.0, prof: rectProf(2.3, 2.15, 0.46 * b), ao: 0.82 },
      { z: -3.0, prof: rectProf(1.8, 1.7, 0.4 * b), ao: 0.94 },
      { z: 0.6, prof: rectProf(1.2, 1.15, 0.3 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 4.8, 0.3) })), M.hull, 0.9);
    intake(c, 4.8, 0.3, 0.6, 1.1, 2.6);
    nozzle(c, 4.8, 0.3, -19.5, 2.0);
    loft(a, [
      { z: -18.4, prof: offProf(rectProf(2.52, 2.38, 0.48 * b), 4.8, 0.3) },
      { z: -17.0, prof: offProf(rectProf(2.52, 2.38, 0.48 * b), 4.8, 0.3) },
    ], M.paint, 0.7);
    if (c.hero) {
      greebleLine(c, 7.2, 0.3, -15.0, 7.2, 0.3, -4.0, 6, 'x', 0.18, 0.36, M.mech, 0.6);
      greebleLine(c, 4.8, -2.3, -15.0, 4.8, -2.3, -5.0, 5, 'y', -0.16, 0.34, M.graphite, 0.45);
    }
  });

  // --- ventral fins + aft structure back to -23.5 ---
  if (c.mid) {
    mirrorX(a, () => {
      a.push(trs(1.8, -1.9, -13.0, 0, 0, 0.5));
      wing(c, {
        x: 0, y: 0, z: 0, span: 2.8,
        rootChord: 6.0, tipChord: 2.2, rootThick: 0.42, tipThick: 0.16,
        sweep: -2.4, dihedral: 0, segments: 3,
        mask: M.hull, tipMask: M.paint, ao: 0.85, bev: 0.14 * b,
      });
      a.pop();
      radiator(c, 3.0, 2.4, -16.0, 1.3, 2.6, 6, -0.45);
      strut(a, 2.7, 0.4, -14.0, 4.8, 0.4, -14.0, 0.24, 0.24, 4, M.mech, 0.5, Math.PI * 0.25);
    });
    boxBev(a, 0, 0.3, -21.4, 1.9, 1.7, 1.7, 0.36 * b, M.graphite, 0.5);
    boxBev(a, 0, 0.3, -23.0, 1.1, 1.0, 0.5, 0.18 * b, M.mech, 0.45);
  }

  if (c.hero) {
    greebleLine(c, 0, -2.4, -12.0, 0, -2.4, 8.0, 8, 'y', -0.18, 0.42, M.graphite, 0.5);
    mirrorX(a, () => {
      greebleLine(c, 2.9, 0.6, 2.0, 2.9, 0.6, 13.0, 6, 'x', 0.16, 0.34, M.graphite, 0.7);
      rcs(c, 1.8, 1.6, 19.0, 0.36, 'x');
      rcs(c, 2.9, -1.9, -17.0, 0.34, 'y');
      gem(a, 2.9, 1.8, 6.0, 0.11, M.glow, 1);
    });
    whip(c, 0.6, 3.2, -8.0, 0.8, 5.0, -6.4, 0.07);
    whip(c, -0.6, 3.2, -8.0, -0.8, 4.7, -5.8, 0.06);
    blister(c, 0, -2.6, 10.0, 0.8, 0.55, M.graphite);
  }
}

// ---------------------------------------------------------------------------
// RESOURCE COLLECTOR — "Ladle", 56 m. Not a fighter: a working tug. Fat cargo
// drum, articulated mining mandibles, exposed plumbing, offset cockpit blister.
// ---------------------------------------------------------------------------

function buildCollector(c: Ctx): void {
  const a = c.a, b = c.bev;
  const S = c.lod === 0 ? 12 : c.lod === 1 ? 9 : 6;

  // --- cargo drum: the body of the ship, a fat faceted cylinder ---
  tube(a, decRings([
    { z: -19.0, r: 4.2, ao: 0.5 },
    { z: -17.2, r: 5.0, ao: 0.6 },
    { z: -10.0, r: 5.2, ao: 0.8 },
    { z: 0.0, r: 5.3, ao: 0.95 },
    { z: 5.0, r: 5.0, ao: 1 },
    { z: 7.2, r: 4.3, ao: 1 },
  ], c), S, M.hull, 0.9, false, 0, true, false);

  // --- hoop ribs: the drum must read as a pressure vessel, not a pipe ---
  if (c.mid) {
    const hoops = [-14.5, -7.0, 0.5, 5.4];
    for (let i = 0; i < hoops.length; i++) {
      const hz = hoops[i];
      const rr = hz > 4 ? 5.05 : hz > -12 ? 5.35 : 5.15;
      // One hoop carries the faction stripe around the cargo drum.
      tube(a, [
        { z: hz - 0.45, r: rr },
        { z: hz - 0.3, r: rr + 0.34 },
        { z: hz + 0.3, r: rr + 0.34 },
        { z: hz + 0.45, r: rr },
      ], S, i === 1 ? M.paint : M.graphite, 0.62);
    }
  }

  // --- longitudinal plumbing on the drum flanks ---
  if (c.mid) {
    const pipes = c.hero ? 7 : 4;
    for (let i = 0; i < pipes; i++) {
      const ang = -1.35 + (i / (pipes - 1)) * 2.7;
      const px = Math.cos(ang) * 5.5, py = Math.sin(ang) * 5.5;
      strut(a, px, py, -16.0, px * 1.02, py * 1.02, 4.4, 0.24, 0.2, 5, M.mech, 0.6);
      if (c.hero) {
        // Pipe clamps.
        for (let k = 0; k < 3; k++) {
          const z = -13.0 + k * 6.0;
          boxSolid(a, px, py, z, 0.34, 0.34, 0.24, M.graphite, 0.5);
        }
      }
    }
  }

  // --- mining head: armoured collar then a flared intake funnel ---
  tube(a, decRings([
    { z: 7.0, r: 4.4, ao: 0.85 },
    { z: 8.6, r: 4.6, ao: 0.9 },
    { z: 11.6, r: 4.3, ao: 0.95 },
    { z: 13.0, r: 4.6, ao: 1 },
    { z: 16.0, r: 5.4, ao: 1 },
    { z: 17.4, r: 5.9, ao: 1 },
  ], c), S, M.hullWorn, 0.9);
  // Funnel throat: an actual hole with a hot conveyor glow at the bottom.
  tube(a, decRings([
    { z: 9.5, r: 2.6, ao: 0.16 },
    { z: 13.0, r: 3.3, ao: 0.3 },
    { z: 17.4, r: 5.6, ao: 0.55 },
  ], c), S, M.darkMech, 0.3, true);
  ringAnnulus(a, 17.4, 5.9, 5.6, S, M.paint, 0.95, 1);
  disc(a, 9.5, 2.6, S, M.bellHot, 0.3, 1);
  if (c.mid) {
    // Grinder teeth ringing the funnel mouth.
    const teeth = c.hero ? 12 : 6;
    for (let i = 0; i < teeth; i++) {
      const ang = (i / teeth) * Math.PI * 2;
      const px = Math.cos(ang), py = Math.sin(ang);
      a.push(trs(px * 5.5, py * 5.5, 17.2, 0, 0, ang));
      boxBev(a, 0, 0, 0, 0.3, 0.42, 0.7, 0.12 * b, M.mech, 0.75);
      a.pop();
    }
  }

  // --- three articulated mandibles reaching to +28 m ---
  const arms = [Math.PI * 0.5, Math.PI * 1.17, Math.PI * 1.83];
  for (let i = 0; i < arms.length; i++) {
    a.push(trs(0, 0, 0, 0, 0, arms[i]));
    // Shoulder housing on the collar.
    boxBev(a, 0, 5.3, 12.6, 0.85, 0.9, 1.6, 0.28 * b, M.paintSoft, 0.7);
    // Upper limb: outward and forward.
    strut(a, 0, 5.5, 13.4, 0, 6.6, 19.6, 0.62, 0.5, 5, M.mech, 0.75);
    if (c.mid) {
      // Elbow pivot drum, cross-axled.
      a.push(trs(0, 6.6, 19.6, 0, Math.PI * 0.5, 0));
      tube(a, [{ z: -0.75, r: 0.62 }, { z: 0.75, r: 0.62 }],
        c.fine + 1, M.darkMech, 0.55, false, 0, true, true);
      a.pop();
      // Hydraulic ram bridging the joint — the "articulated" read.
      strut(a, 0.42, 5.6, 14.2, 0.42, 6.2, 18.4, 0.2, 0.16, 4, M.mech, 0.6, Math.PI * 0.25);
    }
    // Forearm: converging back toward the axis.
    strut(a, 0, 6.6, 19.6, 0, 4.4, 25.6, 0.5, 0.34, 5, M.hull, 0.85);
    // Claw tip.
    strut(a, 0, 4.4, 25.6, 0, 2.6, 28.0, 0.36, 0.1, 4, M.mech, 0.95);
    if (c.hero) {
      gem(a, 0, 2.6, 28.0, 0.2, M.glow, 1);
      greebleLine(c, 0.4, 5.9, 15.0, 0.4, 6.5, 18.6, 3, 'x', 0.16, 0.2, M.graphite, 0.6);
      boxSolid(a, 0, 5.9, 16.4, 0.28, 0.62, 0.5, M.graphite, 0.6);
    }
    a.pop();
  }

  // --- cockpit blister, offset to starboard on a short pylon ---
  boxBev(a, 4.4, 3.3, 4.2, 0.7, 0.9, 1.0, 0.26 * b, M.graphite, 0.6);
  a.push(trs(5.3, 4.3, 5.4, 0, 0.28, 0.22));
  boxBev(a, 0, 0, 0, 1.15, 0.95, 1.7, 0.34 * b, M.hull, 0.95);
  canopy(c, -0.4, 1.9, 0.85, 0.85, 0.55);
  if (c.hero) {
    greebleLine(c, 0, -0.9, -1.2, 0, -0.9, 1.2, 3, 'y', -0.14, 0.3, M.mech, 0.5);
    gem(a, 1.2, 0.6, 1.6, 0.12, M.glow, 1);
  }
  a.pop();

  // --- twin engine nacelles on outriggers (mounts +-6.0, -1.0, -23.0) ---
  mirrorX(a, () => {
    strut(a, 3.6, -2.4, -12.0, 6.0, -1.0, -12.6, 0.55, 0.6, 4, M.mech, 0.5, Math.PI * 0.25);
    strut(a, 3.4, -1.0, -17.0, 6.0, -1.0, -17.4, 0.45, 0.5, 4, M.mech, 0.45, Math.PI * 0.25);
    loft(a, dec([
      { z: -23.2, prof: rectProf(2.7, 2.6, 0.5 * b), ao: 0.5 },
      { z: -20.4, prof: rectProf(3.0, 2.85, 0.56 * b), ao: 0.65 },
      { z: -14.0, prof: rectProf(2.85, 2.7, 0.52 * b), ao: 0.82 },
      { z: -9.0, prof: rectProf(2.3, 2.2, 0.44 * b), ao: 0.94 },
      { z: -6.6, prof: rectProf(1.5, 1.5, 0.32 * b), ao: 1 },
    ], c).map((s) => ({ ...s, prof: offProf(s.prof, 6.0, -1.0) })), M.hull, 0.9);
    intake(c, 6.0, -1.0, -6.6, 1.35, 3.0);
    nozzle(c, 6.0, -1.0, -23.0, 2.6);
    loft(a, [
      { z: -21.8, prof: offProf(rectProf(3.08, 2.94, 0.54 * b), 6.0, -1.0) },
      { z: -20.2, prof: offProf(rectProf(3.08, 2.94, 0.54 * b), 6.0, -1.0) },
    ], M.paint, 0.7);
    if (c.hero) {
      greebleLine(c, 6.0, 1.9, -20.0, 6.0, 1.9, -9.0, 6, 'y', 0.24, 0.44, M.mech, 0.6);
      greebleLine(c, 9.0, -1.0, -19.0, 9.0, -1.0, -9.0, 5, 'x', 0.2, 0.4, M.graphite, 0.6);
    }
  });

  // --- aft frame, docking collar and industrial clutter ---
  if (c.mid) {
    tube(a, [
      { z: -22.6, r: 3.6, ao: 0.4 },
      { z: -20.5, r: 4.1, ao: 0.5 },
    ], S, M.graphite, 0.5, false, 0, true, false);
    boxBev(a, 0, 0, -25.0, 2.6, 2.6, 2.4, 0.5 * b, M.mech, 0.45);
    mirrorX(a, () => {
      strut(a, 1.9, 1.9, -22.8, 2.4, 2.4, -26.6, 0.28, 0.22, 4, M.mech, 0.5, Math.PI * 0.25);
      strut(a, 1.9, -1.9, -22.8, 2.4, -2.4, -26.6, 0.28, 0.22, 4, M.mech, 0.5, Math.PI * 0.25);
    });
    // Ventral docking collar for offloading at the refinery.
    a.push(trs(0, -5.2, -4.0, Math.PI * 0.5, 0, 0));
    tube(a, [
      { z: 0, r: 2.3, ao: 0.7 },
      { z: 0.7, r: 2.5, ao: 0.6 },
      { z: 1.1, r: 2.1, ao: 0.5 },
    ], c.fine + 4, M.graphite, 0.6);
    tube(a, [{ z: 0.2, r: 1.6 }, { z: 1.1, r: 2.1 }], c.fine + 4, M.darkMech, 0.25, true);
    disc(a, 0.2, 1.6, c.fine + 4, M.bellHot, 0.3, 1);
    a.pop();
    // Dorsal machinery stack + radiators.
    boxBev(a, 0, 5.6, -6.0, 1.6, 1.1, 4.4, 0.36 * b, M.mech, 0.7);
    mirrorX(a, () => radiator(c, 3.0, 6.4, -12.0, 1.6, 3.2, 6, -0.7));
  }

  if (c.hero) {
    // Warning strobes, handrails, hatches, vents — the working-machine layer.
    greebleLine(c, 0, 6.6, -9.6, 0, 6.6, -2.6, 6, 'y', 0.24, 0.5, M.graphite, 0.6);
    greebleLine(c, 0, -5.5, -14.0, 0, -5.5, -8.0, 4, 'y', -0.2, 0.44, M.mech, 0.45);
    mirrorX(a, () => {
      greebleLine(c, 4.8, 2.6, -14.0, 4.8, 2.6, 2.0, 7, 'x', 0.2, 0.42, M.graphite, 0.65);
      greebleLine(c, 4.4, -3.2, -12.0, 4.4, -3.2, 2.0, 6, 'x', 0.18, 0.4, M.graphite, 0.5);
      boxBev(a, 3.6, 4.0, 1.0, 0.9, 0.6, 1.4, 0.2 * b, M.mech, 0.7);
      gem(a, 5.4, 1.6, -2.0, 0.16, M.glow, 1);
      gem(a, 5.4, 1.6, 8.6, 0.16, M.glow, 1);
      rcs(c, 4.2, 4.2, 10.4, 0.44, 'y');
      rcs(c, 4.6, -3.4, -18.0, 0.42, 'y');
    });
    whip(c, 1.2, 6.5, -3.0, 1.6, 8.6, -1.6, 0.09);
    whip(c, -1.2, 6.5, -3.0, -1.7, 8.2, -2.6, 0.08);
    blister(c, -4.0, 3.6, 3.0, 1.0, 0.7, M.graphite);
    boxBev(a, 0, 5.9, 2.0, 1.0, 0.7, 1.2, 0.24 * b, M.graphite, 0.7);
  }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** The hulls this module owns. Anything else must go to another ship builder. */
export const STRIKECRAFT_CLASSES: ShipClass[] = [
  ShipClass.Scout,
  ShipClass.Interceptor,
  ShipClass.Bomber,
  ShipClass.AssaultCorvette,
  ShipClass.MissileCorvette,
  ShipClass.ResourceCollector,
];

/**
 * Build a strikecraft hull.
 *
 * WHAT: returns an indexed `BufferGeometry` carrying position/normal/uv/aMask/aAO
 * for `cls` at `lod` (0 = hero, 1 ≈ 35% tris, 2 ≈ 10%), sized to
 * `SHIP_SPECS[cls].length` with every engine mount and hardpoint landing on real
 * modelled geometry (nozzle bells and gun muzzles respectively).
 *
 * WHY: the fleet renderer instances one geometry per (class, lod, variant); the
 * `rng` seed selects a variant, changing greeble/light placement but never the
 * silhouette, so a squadron reads as sister ships rather than clones.
 *
 * Throws for classes this module does not own — see `STRIKECRAFT_CLASSES`.
 */
export function buildStrikecraft(cls: ShipClass, lod: 0 | 1 | 2, rng: Rng): BufferGeometry {
  const a = new MeshAcc();
  const c: Ctx = {
    a,
    rng,
    lod,
    hero: lod === 0,
    mid: lod <= 1,
    sides: lod === 0 ? 10 : lod === 1 ? 6 : 5,
    fine: lod === 0 ? 6 : 4,
    // Chamfers are sub-pixel past the LOD0 switch distance, so they are the
    // first thing to go: zeroing this collapses every bevel quad automatically.
    bev: lod === 0 ? 1 : 0,
  };

  switch (cls) {
    case ShipClass.Scout: buildScout(c); break;
    case ShipClass.Interceptor: buildInterceptor(c); break;
    case ShipClass.Bomber: buildBomber(c); break;
    case ShipClass.AssaultCorvette: buildAssaultCorvette(c); break;
    case ShipClass.MissileCorvette: buildMissileCorvette(c); break;
    case ShipClass.ResourceCollector: buildCollector(c); break;
    default:
      throw new Error(`buildStrikecraft: ${ShipClass[cls]} is not a strikecraft hull`);
  }

  const g = a.toGeometry();

  if (import.meta.env?.DEV) {
    const s = SHIP_SPECS[cls];
    const budget = LOD_BUDGET[s.size][lod];
    if (a.tris > budget * 1.3) {
      console.warn(`[strikecraft] ${s.name} LOD${lod}: ${a.tris} tris over budget ${budget}`);
    }
    // Picking and collision use a sphere centred on the hull origin, so that is
    // what must fit inside `spec.radius` — not three's optimal bounding sphere.
    let maxR2 = 0;
    const pa = g.getAttribute('position');
    for (let i = 0; i < pa.count; i++) {
      const d = pa.getX(i) ** 2 + pa.getY(i) ** 2 + pa.getZ(i) ** 2;
      if (d > maxR2) maxR2 = d;
    }
    if (Math.sqrt(maxR2) > s.radius) {
      console.warn(
        `[strikecraft] ${s.name} LOD${lod}: reaches ${Math.sqrt(maxR2).toFixed(1)}m, ` +
        `spec radius is ${s.radius}m`,
      );
    }
  }

  return g;
}
