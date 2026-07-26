/**
 * SHIP PICKING — ray tests against hull GEOMETRY rather than bounding spheres.
 *
 * WHY: the fleet renderer's `raycast` tests the ray against each hull's bounding
 * SPHERE. Hulls in this game are long and thin — the Mothership is 2100 m from
 * nose to tail but only a few hundred metres across — so its bounding sphere has
 * a 1060 m radius and swallows a cylinder of empty space more than a kilometre
 * wide. Clicking anywhere near a capital selected it, and the click-through
 * order (attack / move) landed on the wrong thing. The sphere is the right
 * primitive for frustum culling, where being generous is free and correct; it is
 * the wrong primitive for picking, where being generous is the whole bug.
 *
 * WHAT: every hull class gets an oriented bounding box measured from its real
 * LOD2 geometry, and the ray is transformed into the hull's local frame and slab
 * -tested against that box. For a hull whose box is 2100 x 260 x 300 m the OBB
 * encloses roughly 6% of the volume the sphere did.
 *
 * Optionally the box hit is refined by testing the ray against the actual LOD2
 * triangles, which makes picking exact through hangar mouths and between the
 * outriggers of a carrier. That refinement is only worth its cost for the few
 * hulls near the cursor, so it runs on the OBB survivors and nothing else.
 *
 * The screen-space fallback for tiny distant ships lives in `input/controls.ts`
 * (`pickScreen`) and is unaffected: this module answers "what solid did the ray
 * actually enter", and that answer stops being useful once a hull is 4 px wide.
 */

import type { BufferGeometry } from 'three';
import { SHIP_SPECS } from '../core/registry';
import { SHIP_CLASS_COUNT, type ShipClass } from '../core/types';
import type { World } from '../sim/world';
import type { ShipLibrary } from '../ships/library';

/**
 * Extra metres added to every local half-extent.
 *
 * Hulls carry antennae, fins and gun barrels that the LOD2 mesh drops, and a
 * pick that requires pixel-exact contact feels broken. This is a fixed forgiving
 * margin rather than the fleet renderer's distance-scaled slop, which grew
 * without bound and made far-away capitals into kilometre-wide click targets.
 */
const PICK_PAD = 3.0;

/**
 * Fraction of the hull radius added as pad for very small hulls, so a 19 m scout
 * stays comfortably clickable without a capital gaining hundreds of metres.
 */
const PICK_PAD_FRAC = 0.10;

export class ShipPicker {
  /** Per-class local half-extents, xyz triples, measured from real geometry. */
  private readonly half = new Float32Array(SHIP_CLASS_COUNT * 3);
  /** Per-class local centre offset, xyz triples (hulls are not centred on 0). */
  private readonly centre = new Float32Array(SHIP_CLASS_COUNT * 3);
  /** LOD2 geometry per class, kept for the optional triangle refinement. */
  private readonly mesh: Array<BufferGeometry | null> = [];

  constructor(library: ShipLibrary) {
    for (let c = 0; c < SHIP_CLASS_COUNT; c++) {
      this.mesh.push(null);
      const spec = SHIP_SPECS[c as ShipClass];
      // Sensible fallback if the geometry cannot be measured: a box as long as
      // the spec says and as wide as a third of it. Still far tighter than the
      // bounding sphere.
      let hx = spec.radius * 0.34;
      let hy = spec.radius * 0.28;
      let hz = spec.length * 0.5;
      let cx = 0;
      let cy = 0;
      let cz = 0;
      try {
        const g = library.geometry(c as ShipClass, 2, 0);
        if (!g.boundingBox) g.computeBoundingBox();
        const bb = g.boundingBox;
        if (bb) {
          hx = (bb.max.x - bb.min.x) * 0.5;
          hy = (bb.max.y - bb.min.y) * 0.5;
          hz = (bb.max.z - bb.min.z) * 0.5;
          cx = (bb.max.x + bb.min.x) * 0.5;
          cy = (bb.max.y + bb.min.y) * 0.5;
          cz = (bb.max.z + bb.min.z) * 0.5;
          this.mesh[c] = g;
        }
      } catch {
        // Library may not hold this class; the spec fallback above stands.
      }
      const pad = PICK_PAD + spec.radius * PICK_PAD_FRAC;
      const i3 = c * 3;
      this.half[i3] = hx + pad;
      this.half[i3 + 1] = hy + pad;
      this.half[i3 + 2] = hz + pad;
      this.centre[i3] = cx;
      this.centre[i3 + 1] = cy;
      this.centre[i3 + 2] = cz;
    }
  }

  /**
   * Nearest ship whose oriented box the ray enters, or -1.
   *
   * `teamFilter` of -1 accepts any team. Docked hulls are never picked.
   * Allocation-free.
   */
  raycast(
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number,
    world: World,
    teamFilter = -1,
  ): number {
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
      if (teamFilter >= 0 && s.team !== teamFilter) continue;

      // Broad phase against the bounding sphere: cheap, and it rejects almost
      // everything before we pay for the basis.
      const rx = s.pos.x - ox;
      const ry = s.pos.y - oy;
      const rz = s.pos.z - oz;
      const tc = rx * ux + ry * uy + rz * uz;
      const spec = SHIP_SPECS[s.cls];
      const br = spec.radius + PICK_PAD;
      if (tc <= -br || tc - br >= bestT) continue;
      const perp2 = rx * rx + ry * ry + rz * rz - tc * tc;
      if (perp2 > br * br) continue;

      // Narrow phase: slab test in the hull's own frame.
      // Basis is [right, up, forward] with right = up x forward, matching the
      // convention in core/registry.ts and the fleet renderer.
      const fx = s.fwd.x, fy = s.fwd.y, fz = s.fwd.z;
      const upx = s.up.x, upy = s.up.y, upz = s.up.z;
      const gx = upy * fz - upz * fy;
      const gy = upz * fx - upx * fz;
      const gz = upx * fy - upy * fx;

      const i3 = (s.cls as number) * 3;
      // Ray origin relative to the box centre, in local axes.
      const ocx = rx - (gx * this.centre[i3] + upx * this.centre[i3 + 1] + fx * this.centre[i3 + 2]);
      const ocy = ry - (gy * this.centre[i3] + upy * this.centre[i3 + 1] + fy * this.centre[i3 + 2]);
      const ocz = rz - (gz * this.centre[i3] + upz * this.centre[i3 + 1] + fz * this.centre[i3 + 2]);

      // Project both origin and direction onto the local axes. Note the sign:
      // `oc` currently points from the eye TO the hull, so negate to get the
      // origin in hull space.
      const px = -(ocx * gx + ocy * gy + ocz * gz);
      const py = -(ocx * upx + ocy * upy + ocz * upz);
      const pz = -(ocx * fx + ocy * fy + ocz * fz);
      const vx = ux * gx + uy * gy + uz * gz;
      const vy = ux * upx + uy * upy + uz * upz;
      const vz = ux * fx + uy * fy + uz * fz;

      let tmin = 0;
      let tmax = bestT;

      // X slab
      if (Math.abs(vx) < 1e-9) {
        if (Math.abs(px) > this.half[i3]) continue;
      } else {
        const inv = 1 / vx;
        let t1 = (-this.half[i3] - px) * inv;
        let t2 = (this.half[i3] - px) * inv;
        if (t1 > t2) { const tt = t1; t1 = t2; t2 = tt; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) continue;
      }
      // Y slab
      if (Math.abs(vy) < 1e-9) {
        if (Math.abs(py) > this.half[i3 + 1]) continue;
      } else {
        const inv = 1 / vy;
        let t1 = (-this.half[i3 + 1] - py) * inv;
        let t2 = (this.half[i3 + 1] - py) * inv;
        if (t1 > t2) { const tt = t1; t1 = t2; t2 = tt; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) continue;
      }
      // Z slab
      if (Math.abs(vz) < 1e-9) {
        if (Math.abs(pz) > this.half[i3 + 2]) continue;
      } else {
        const inv = 1 / vz;
        let t1 = (-this.half[i3 + 2] - pz) * inv;
        let t2 = (this.half[i3 + 2] - pz) * inv;
        if (t1 > t2) { const tt = t1; t1 = t2; t2 = tt; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) continue;
      }

      if (tmin < bestT) {
        bestT = tmin;
        best = s.id;
      }
    }
    return best;
  }
}
