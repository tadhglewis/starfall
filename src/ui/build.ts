/**
 * THE PRODUCTION PANEL — build grid, live queue, rally control, research tree.
 *
 * WHAT: the left-hand command panel. It shows what the currently selected
 * producer (mothership / carrier / refinery) can build, why anything greyed out
 * is greyed out, what is on the line right now with a progress arc per item,
 * where new hulls will fly to, and the research tree as a real dependency graph
 * with a progress bar on the active project.
 *
 * WHY procedural icons: shipping a folder of hand-drawn ship portraits means the
 * icon and the hull drift apart the moment either changes, and it is the single
 * fastest way to make an RTS look like a hobby project. Every icon here is a
 * top-down plan view rasterised from that class's *actual* `ShipSpec` — length,
 * bounding radius, engine mounts and hardpoint positions all feed the drawing —
 * so the silhouette in the panel is always the silhouette on the battlefield.
 *
 * HOW: the DOM is built once in the constructor and only ever mutated when a
 * value actually changes (every readout keeps its last-written primitive and
 * compares before touching the document). Structural refreshes run at 15 Hz;
 * queue arcs animate every frame because they are three style writes each.
 *
 * The panel is read-only with respect to the sim with exactly two exceptions,
 * both explicit player actions: clearing a rally point, and the three callbacks
 * handed in through `opts`. It never issues orders itself.
 */

import type { Camera } from 'three';
import { bus } from '../core/bus';
import type { UiLayer } from '../core/contracts';
import { PALETTES, UI } from '../core/palette';
import { RESEARCH, RESEARCH_BY_ID, SHIP_SPECS, STARTING_UNLOCKS } from '../core/registry';
import {
  ALL_SHIP_CLASSES,
  HullSize,
  ShipClass,
  type Producer,
  type ResearchSpec,
  type ShipSpec,
  type Team,
} from '../core/types';
import type { World } from '../sim/world';
import './panels.css';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/** Queue slots rendered; anything past this collapses into a "+N" chip. */
const QUEUE_SLOTS = 8;
/** Soft cap on queue depth — used only to explain why a tile is disabled. */
const QUEUE_LIMIT = 12;
/** Icon raster size in CSS pixels. */
const ICON_PX = 74;
/** Structural refresh rate. Progress arcs still animate every frame. */
const REFRESH_HZ = 15;

/** Radius of the queue progress arc, in SVG user units. */
const ARC_R = 15;
const ARC_C = 2 * Math.PI * ARC_R;

const SVG_NS = 'http://www.w3.org/2000/svg';

// ---------------------------------------------------------------------------
// Buildability
// ---------------------------------------------------------------------------

/** Why a tile is disabled. 0 means it is buildable right now. */
const enum Block {
  None = 0,
  Research = 1,
  Resources = 2,
  Supply = 3,
  QueueFull = 4,
}

// ---------------------------------------------------------------------------
// Procedural ship icons
// ---------------------------------------------------------------------------

/**
 * Top-down half-silhouettes, as `[t, w]` pairs walking nose (t=0) to tail (t=1).
 * `w` is the half-beam as a fraction of the class's derived beam. Mirrored about
 * the centreline at draw time. One profile per hull size band — the bands are
 * exactly the visual families the fleet renderer builds, so the icons and the
 * meshes agree on what a "frigate" looks like from above.
 */
const PROFILES: Record<HullSize, number[][]> = {
  // Dart fuselage, hard-swept delta peaking aft of centre, clipped trailing edge.
  [HullSize.Fighter]: [
    [0.00, 0.16], [0.06, 0.22], [0.18, 0.24], [0.34, 0.23],
    [0.42, 0.44], [0.52, 0.74], [0.66, 1.00], [0.75, 0.96],
    [0.78, 0.40], [0.88, 0.36], [1.00, 0.28],
  ],
  // Blocky brawler: heavy shoulders, stub wings, wide engine deck.
  [HullSize.Corvette]: [
    [0.00, 0.18], [0.08, 0.30], [0.20, 0.38], [0.33, 0.44],
    [0.40, 0.78], [0.50, 0.92], [0.60, 1.00], [0.72, 0.93],
    [0.78, 0.52], [0.88, 0.50], [1.00, 0.40],
  ],
  // Narrow spinal bow that swells into a broad drive block.
  [HullSize.Frigate]: [
    [0.00, 0.16], [0.06, 0.23], [0.16, 0.29], [0.30, 0.36],
    [0.46, 0.47], [0.58, 0.70], [0.68, 0.91], [0.78, 1.00],
    [0.88, 0.88], [0.95, 0.72], [1.00, 0.60],
  ],
  // Wedge prow, stepped midbody, flared engine bank with stern fins.
  [HullSize.Capital]: [
    [0.00, 0.10], [0.05, 0.18], [0.14, 0.30], [0.26, 0.39],
    [0.38, 0.46], [0.47, 0.54], [0.55, 0.88], [0.62, 1.00],
    [0.72, 0.95], [0.78, 0.70], [0.88, 0.76], [0.96, 0.66],
    [1.00, 0.52],
  ],
  // Slab hull with forward hangar shoulders and outrigger drive pods.
  [HullSize.SuperCapital]: [
    [0.00, 0.16], [0.04, 0.28], [0.12, 0.42], [0.22, 0.53],
    [0.31, 0.62], [0.37, 0.93], [0.46, 1.00], [0.58, 0.98],
    [0.66, 0.76], [0.75, 0.83], [0.87, 0.88], [0.95, 0.74],
    [1.00, 0.54],
  ],
  // Bulbous hull split by a forward collection maw.
  [HullSize.Utility]: [
    [0.00, 0.40], [0.05, 0.58], [0.10, 0.34], [0.19, 0.42],
    [0.31, 0.66], [0.45, 0.80], [0.59, 0.88], [0.71, 1.00],
    [0.83, 0.92], [0.91, 0.64], [1.00, 0.52],
  ],
};

/**
 * Target beam-to-length ratio per size band. The spec-solved aspect (see
 * {@link beamOf}) is pulled 65% of the way toward this, which keeps a Sovereign
 * visibly longer than a Destroyer while guaranteeing that the six families never
 * collapse into the same thin bottle at 68 px.
 */
const ASPECT: Record<HullSize, number> = {
  [HullSize.Fighter]: 0.82,
  [HullSize.Corvette]: 0.62,
  [HullSize.Frigate]: 0.50,
  [HullSize.Capital]: 0.44,
  [HullSize.SuperCapital]: 0.52,
  [HullSize.Utility]: 0.58,
};

/**
 * Hull appendages drawn *under* the main silhouette as `[t0, t1, x0, x1]`,
 * mirrored port and starboard. `t` runs nose to tail, `x` is a multiple of the
 * half-beam. These are what make a carrier read as a carrier at thumbnail size —
 * a single convex outline cannot carry that much information.
 */
const PODS: Partial<Record<HullSize, number[][]>> = {
  [HullSize.Corvette]: [[0.44, 0.66, 0.95, 1.28]], // stub weapon pods
  [HullSize.Frigate]: [[0.62, 0.86, 1.00, 1.22]], // drive nacelles
  [HullSize.Capital]: [[0.40, 0.60, 1.00, 1.30], [0.80, 0.96, 0.72, 1.05]], // sponsons + fins
  [HullSize.SuperCapital]: [[0.52, 0.94, 0.96, 1.34]], // full-length outriggers
  [HullSize.Utility]: [[0.02, 0.26, 0.55, 0.95]], // collection arms
};

/** Icon raster cache, keyed by ship class. Built lazily, once per class. */
const ICON_CACHE = new Map<ShipClass, string>();

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Beam (full width) of a hull in metres, inferred from its spec.
 *
 * The bounding sphere is the only width information a `ShipSpec` carries, so we
 * solve it against the hull length: a sphere of `radius` around a body of
 * `length` implies a half-beam of `sqrt(r^2 - (L/2)^2)`. Long thin hulls make
 * that term collapse (or go imaginary), so it is floored at 13% of length, then
 * blended toward the band's target aspect and clamped to +-22% of it. The result
 * still varies per class — it is just guaranteed to stay legible.
 */
function beamOf(spec: ShipSpec): number {
  const half = spec.length * 0.5;
  const floor = spec.length * 0.13;
  const solved = (Math.sqrt(Math.max(spec.radius * spec.radius - half * half, floor * floor)) * 2)
    / spec.length;
  const target = ASPECT[spec.size];
  const blended = solved + (target - solved) * 0.65;
  return clamp(blended, target * 0.78, target * 1.22) * spec.length;
}

/** Sample the half-width profile at `t`, linearly interpolated. */
function profileAt(p: number[][], t: number): number {
  if (t <= p[0][0]) return p[0][1];
  for (let i = 1; i < p.length; i++) {
    if (t <= p[i][0]) {
      const a = p[i - 1];
      const b = p[i];
      const k = (t - a[0]) / Math.max(b[0] - a[0], 1e-5);
      return a[1] + (b[1] - a[1]) * k;
    }
  }
  return p[p.length - 1][1];
}

/** Trace an axis-aligned box with corner radii proportional to its short side. */
function roundedBox(
  g: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number,
): void {
  const r = Math.min(Math.abs(x1 - x0), Math.abs(y1 - y0)) * 0.42;
  const ya = Math.min(y0, y1);
  const yb = Math.max(y0, y1);
  g.beginPath();
  g.moveTo(x0, ya + r);
  g.lineTo(x0, yb - r);
  g.quadraticCurveTo(x0, yb, x0 + r, yb);
  g.lineTo(x1 - r, yb);
  g.quadraticCurveTo(x1, yb, x1, yb - r);
  g.lineTo(x1, ya + r);
  g.quadraticCurveTo(x1, ya, x1 - r, ya);
  g.lineTo(x0 + r, ya);
  g.quadraticCurveTo(x0, ya, x0, ya + r);
  g.closePath();
}

/**
 * Rasterise the top-down plan view of `cls` and return it as a data URL.
 *
 * Drawn nose-up. Hull is a soft vertical gradient (lit dorsal, shadowed flanks)
 * with a team-coloured contour, a spine, two structural chords, engine bells
 * taken from `spec.engines` and hardpoint ticks from `spec.hardpoints`.
 */
function buildIcon(cls: ShipClass, accent: string): string {
  const cached = ICON_CACHE.get(cls);
  if (cached) return cached;

  const spec = SHIP_SPECS[cls];
  const dpr = Math.min(2, (typeof window !== 'undefined' && window.devicePixelRatio) || 1);
  const cv = document.createElement('canvas');
  cv.width = Math.round(ICON_PX * dpr);
  cv.height = Math.round(ICON_PX * dpr);
  const g = cv.getContext('2d');
  if (!g) return '';
  g.scale(dpr, dpr);

  const pad = ICON_PX * 0.09;
  const usableH = ICON_PX - pad * 2;
  const beam = beamOf(spec);
  // Fit the longer of the two dimensions into the box.
  const pxPerMetre = Math.min(usableH / spec.length, (ICON_PX - pad * 2) / beam);
  const drawL = spec.length * pxPerMetre;
  const halfBeamPx = beam * 0.5 * pxPerMetre;
  const top = (ICON_PX - drawL) * 0.5;
  const cx = ICON_PX * 0.5;
  const prof = PROFILES[spec.size];

  const yAt = (t: number): number => top + t * drawL;
  const xAt = (t: number, side: number): number => cx + side * profileAt(prof, t) * halfBeamPx;

  // --- appendages (under the hull, so they read as attached structure) ----
  const pods = PODS[spec.size];
  if (pods) {
    g.fillStyle = 'rgba(74, 84, 96, 0.95)';
    g.strokeStyle = 'rgba(130, 190, 235, 0.45)';
    g.lineWidth = 1;
    for (let i = 0; i < pods.length; i++) {
      const [t0, t1, x0, x1] = pods[i];
      for (let side = -1; side <= 1; side += 2) {
        const ax = cx + side * x0 * halfBeamPx;
        const bx = cx + side * x1 * halfBeamPx;
        roundedBox(g, Math.min(ax, bx), yAt(t0), Math.max(ax, bx), yAt(t1));
        g.fill();
        g.stroke();
      }
    }
  }

  // --- hull silhouette ----------------------------------------------------
  g.beginPath();
  g.moveTo(cx, yAt(0));
  const steps = 48;
  for (let i = 0; i <= steps; i++) g.lineTo(xAt(i / steps, 1), yAt(i / steps));
  for (let i = steps; i >= 0; i--) g.lineTo(xAt(i / steps, -1), yAt(i / steps));
  g.closePath();

  const grad = g.createLinearGradient(cx - halfBeamPx, 0, cx + halfBeamPx, 0);
  grad.addColorStop(0, 'rgba(70, 80, 92, 0.95)');
  grad.addColorStop(0.42, 'rgba(158, 168, 178, 0.95)');
  grad.addColorStop(0.62, 'rgba(112, 122, 134, 0.95)');
  grad.addColorStop(1, 'rgba(52, 60, 70, 0.95)');
  g.fillStyle = grad;
  g.fill();
  g.save();
  g.globalAlpha = 0.85;
  g.strokeStyle = accent;
  g.lineWidth = 1;
  g.lineJoin = 'round';
  g.stroke();
  g.restore();

  // --- structure ----------------------------------------------------------
  g.strokeStyle = 'rgba(16, 22, 30, 0.55)';
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(cx, yAt(0.08));
  g.lineTo(cx, yAt(0.96));
  g.stroke();

  for (const t of [0.36, 0.62, 0.82]) {
    const w = profileAt(prof, t) * halfBeamPx * 0.72;
    if (w < 1.2) continue;
    g.beginPath();
    g.moveTo(cx - w, yAt(t));
    g.lineTo(cx + w, yAt(t));
    g.stroke();
  }

  // --- hardpoints ---------------------------------------------------------
  g.fillStyle = 'rgba(24, 32, 42, 0.75)';
  for (let i = 0; i < spec.hardpoints.length && i < 16; i++) {
    const m = spec.hardpoints[i];
    const t = clamp(0.5 - m.pos[2] / spec.length, 0.02, 0.98);
    const x = cx + clamp(m.pos[0] / (beam * 0.5), -1, 1) * halfBeamPx * 0.86;
    g.fillRect(x - 0.9, yAt(t) - 0.9, 1.8, 1.8);
  }

  // --- engines: the only saturated thing on the icon ----------------------
  const engineCss = '#8fe6ff';
  for (let i = 0; i < spec.engines.length && i < 10; i++) {
    const m = spec.engines[i];
    const t = clamp(0.5 - m.pos[2] / spec.length, 0.02, 1.0);
    const x = cx + clamp(m.pos[0] / (beam * 0.5), -1, 1) * halfBeamPx * 0.9;
    const y = yAt(t);
    const r = clamp((m.radius * pxPerMetre) * 0.9, 1.1, 4.2);
    const glow = g.createRadialGradient(x, y, 0, x, y, r * 2.1);
    glow.addColorStop(0, 'rgba(200, 245, 255, 0.80)');
    glow.addColorStop(0.35, 'rgba(120, 215, 255, 0.38)');
    glow.addColorStop(1, 'rgba(120, 215, 255, 0)');
    g.fillStyle = glow;
    g.beginPath();
    g.arc(x, y, r * 2.1, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = engineCss;
    g.beginPath();
    g.arc(x, y, r * 0.55, 0, Math.PI * 2);
    g.fill();
  }

  const url = cv.toDataURL('image/png');
  ICON_CACHE.set(cls, url);
  return url;
}

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, parent?: HTMLElement,
): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (parent) parent.appendChild(n);
  return n;
}

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K, cls?: string, parent?: Element,
): SVGElementTagNameMap[K] {
  const n = document.createElementNS(SVG_NS, tag);
  if (cls) n.setAttribute('class', cls);
  if (parent) parent.appendChild(n);
  return n;
}

/** "Strike Craft Doctrine" -> "STRIKE CRAFT D." so nodes stay one line. */
function shortName(name: string): string {
  const up = name.toUpperCase();
  if (up.length <= 15) return up;
  const words = up.split(' ');
  if (words.length === 1) return up.slice(0, 14) + '.';
  let out = words[0];
  for (let i = 1; i < words.length; i++) {
    const next = out + ' ' + words[i];
    if (next.length <= 15) out = next;
    else { out += ' ' + words[i][0] + '.'; break; }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Internal view models
// ---------------------------------------------------------------------------

interface Tile {
  cls: ShipClass;
  root: HTMLDivElement;
  reason: HTMLDivElement;
  /** Last written block code, so the DOM is only touched on change. */
  lastBlock: number;
  lastShown: boolean;
  lastOrder: number;
}

interface Slot {
  root: HTMLDivElement;
  icon: HTMLImageElement;
  arc: SVGCircleElement;
  label: HTMLDivElement;
  lastCls: number;
  lastPct: number;
  lastShown: boolean;
}

interface ResNode {
  spec: ResearchSpec;
  group: SVGGElement;
  fill: SVGRectElement;
  width: number;
  lastState: number;
  lastPct: number;
}

// ---------------------------------------------------------------------------
// BuildPanel
// ---------------------------------------------------------------------------

/**
 * Production + research command panel for one team.
 *
 * Construction builds the whole DOM under `root`; `update()` only refreshes
 * values. Player intent leaves through the three callbacks in `opts`.
 */
export class BuildPanel implements UiLayer {
  private root: HTMLElement;
  private world: World;
  private team: Team;
  private onBuild: (cls: ShipClass) => void;
  private onResearch: (id: string) => void;
  private onCancel: (index: number) => void;

  private panel: HTMLDivElement;
  private econRes: HTMLSpanElement;
  private econSup: HTMLSpanElement;
  private producerName: HTMLDivElement;
  private grid: HTMLDivElement;
  private detailName: HTMLDivElement;
  private detailStats: HTMLDivElement;
  private detailNote: HTMLDivElement;
  private queueRow: HTMLDivElement;
  private queueMore: HTMLDivElement;
  private rallyVal: HTMLSpanElement;
  private resActive: HTMLDivElement;

  private tiles: Tile[] = [];
  private tileByCls = new Map<ShipClass, Tile>();
  private slots: Slot[] = [];
  private resNodes: ResNode[] = [];

  /** Ship class each tile's cost/time/supply line describes, for the detail box. */
  private hovered: ShipClass = ShipClass.Interceptor;
  private lastDetail = -1;
  private lastDetailBlock = -1;

  /** Which research each ship class waits on. Built once from RESEARCH. */
  private gateOf = new Map<ShipClass, string>();

  /** Cached producer resolution — re-resolved only when the selection moves. */
  private producer: Producer | null = null;
  private lastSelSig = -1;

  // Cached readouts (primitives, compared before every DOM write).
  private lastRes = -1;
  private lastSup = -1;
  private lastCap = -1;
  private lastProducerId = -2;
  private lastQueueLen = -1;
  private lastRallyKey = '';
  private lastActiveId = '';
  private lastActivePct = -1;

  private acc = 0;
  private disposers: Array<() => void> = [];

  constructor(
    root: HTMLElement,
    world: World,
    opts: {
      team: Team;
      onBuild(cls: ShipClass): void;
      onResearch(id: string): void;
      onCancel(index: number): void;
    },
  ) {
    this.root = root;
    this.world = world;
    this.team = opts.team;
    this.onBuild = opts.onBuild;
    this.onResearch = opts.onResearch;
    this.onCancel = opts.onCancel;

    for (const r of RESEARCH) {
      for (const u of r.unlocks) if (!this.gateOf.has(u)) this.gateOf.set(u, r.id);
    }

    const accent = PALETTES[this.team].uiCss;

    // ---- shell -----------------------------------------------------------
    this.panel = el('div', 'sf-panel sf-build', root);
    this.panel.style.setProperty('--sf-accent', accent);
    this.panel.style.setProperty('--sf-font', UI.font);
    this.panel.style.setProperty('--sf-mono', UI.mono);

    const head = el('div', 'sf-build-head', this.panel);
    const title = el('div', 'sf-build-title', head);
    title.textContent = 'PRODUCTION';
    const econ = el('div', 'sf-build-econ', head);
    this.econRes = el('span', 'sf-econ-res', econ);
    el('span', 'sf-econ-sep', econ).textContent = '·';
    this.econSup = el('span', 'sf-econ-sup', econ);

    this.producerName = el('div', 'sf-build-producer', this.panel);

    // ---- build grid ------------------------------------------------------
    this.grid = el('div', 'sf-grid', this.panel);
    for (const cls of ALL_SHIP_CLASSES) {
      const spec = SHIP_SPECS[cls];
      if (cls === ShipClass.Mothership) continue; // never produced
      const tileEl = el('div', 'sf-tile', this.grid);
      tileEl.dataset.cls = String(cls);
      tileEl.style.display = 'none';

      const img = el('img', 'sf-tile-icon', tileEl);
      img.src = buildIcon(cls, accent);
      img.alt = spec.name;
      img.draggable = false;

      const tag = el('div', 'sf-tile-tag', tileEl);
      tag.textContent = spec.tag;

      const cost = el('div', 'sf-tile-cost', tileEl);
      cost.textContent = String(spec.cost);

      const reason = el('div', 'sf-tile-reason', tileEl);

      const tile: Tile = { cls, root: tileEl, reason, lastBlock: -1, lastShown: false, lastOrder: -1 };
      this.tiles.push(tile);
      this.tileByCls.set(cls, tile);
    }

    const onGridClick = (e: MouseEvent): void => {
      const t = (e.target as HTMLElement).closest('.sf-tile') as HTMLElement | null;
      if (!t || t.classList.contains('is-locked')) return;
      this.onBuild(Number(t.dataset.cls) as ShipClass);
    };
    const onGridOver = (e: MouseEvent): void => {
      const t = (e.target as HTMLElement).closest('.sf-tile') as HTMLElement | null;
      if (!t) return;
      this.hovered = Number(t.dataset.cls) as ShipClass;
    };
    this.grid.addEventListener('click', onGridClick);
    this.grid.addEventListener('mouseover', onGridOver);
    this.disposers.push(() => this.grid.removeEventListener('click', onGridClick));
    this.disposers.push(() => this.grid.removeEventListener('mouseover', onGridOver));

    // ---- detail ----------------------------------------------------------
    const detail = el('div', 'sf-detail', this.panel);
    this.detailName = el('div', 'sf-detail-name', detail);
    this.detailStats = el('div', 'sf-detail-stats', detail);
    this.detailNote = el('div', 'sf-detail-note', detail);

    // ---- queue -----------------------------------------------------------
    const qWrap = el('div', 'sf-section', this.panel);
    el('div', 'sf-section-label', qWrap).textContent = 'BUILD QUEUE';
    this.queueRow = el('div', 'sf-queue', qWrap);
    for (let i = 0; i < QUEUE_SLOTS; i++) {
      const slotEl = el('div', 'sf-slot', this.queueRow);
      slotEl.dataset.idx = String(i);
      slotEl.style.display = 'none';

      const s = svg('svg', 'sf-slot-arc', slotEl);
      s.setAttribute('viewBox', '0 0 36 36');
      const track = svg('circle', 'sf-arc-track', s);
      track.setAttribute('cx', '18');
      track.setAttribute('cy', '18');
      track.setAttribute('r', String(ARC_R));
      const arc = svg('circle', 'sf-arc-fill', s);
      arc.setAttribute('cx', '18');
      arc.setAttribute('cy', '18');
      arc.setAttribute('r', String(ARC_R));
      arc.setAttribute('stroke-dasharray', String(ARC_C));
      arc.setAttribute('stroke-dashoffset', String(ARC_C));

      const icon = el('img', 'sf-slot-icon', slotEl);
      icon.draggable = false;
      const label = el('div', 'sf-slot-label', slotEl);

      this.slots.push({ root: slotEl, icon, arc, label, lastCls: -1, lastPct: -1, lastShown: false });
    }
    this.queueMore = el('div', 'sf-queue-more', this.queueRow);
    this.queueMore.style.display = 'none';

    const onQueueClick = (e: MouseEvent): void => {
      const t = (e.target as HTMLElement).closest('.sf-slot') as HTMLElement | null;
      if (!t || t.style.display === 'none') return;
      this.onCancel(Number(t.dataset.idx));
    };
    this.queueRow.addEventListener('click', onQueueClick);
    this.disposers.push(() => this.queueRow.removeEventListener('click', onQueueClick));

    // ---- rally -----------------------------------------------------------
    const rally = el('div', 'sf-rally', this.panel);
    el('span', 'sf-rally-label', rally).textContent = 'RALLY';
    this.rallyVal = el('span', 'sf-rally-val', rally);
    const setBtn = el('button', 'sf-btn', rally);
    setBtn.type = 'button';
    setBtn.textContent = 'SET';
    setBtn.title = 'Arm rally placement, then click a point in space';
    const clrBtn = el('button', 'sf-btn', rally);
    clrBtn.type = 'button';
    clrBtn.textContent = 'CLR';
    clrBtn.title = 'Clear the rally point — new hulls hold at the hangar';

    const onSet = (): void => {
      if (!this.producer) return;
      // The panel does not own the pointer. It publishes intent; the input
      // layer may listen for this event on `root` and arm placement mode.
      this.root.dispatchEvent(new CustomEvent('sf-rally-request', {
        bubbles: true,
        detail: { shipId: this.producer.shipId, team: this.team },
      }));
      bus.emit('notice', { text: 'RALLY: select a destination', kind: 'info' });
    };
    const onClr = (): void => {
      if (!this.producer) return;
      this.producer.rally = null;
      bus.emit('notice', { text: 'RALLY POINT CLEARED', kind: 'info' });
    };
    setBtn.addEventListener('click', onSet);
    clrBtn.addEventListener('click', onClr);
    this.disposers.push(() => setBtn.removeEventListener('click', onSet));
    this.disposers.push(() => clrBtn.removeEventListener('click', onClr));

    // ---- research --------------------------------------------------------
    const resWrap = el('div', 'sf-section sf-research', this.panel);
    el('div', 'sf-section-label', resWrap).textContent = 'RESEARCH';
    this.resActive = el('div', 'sf-res-active', resWrap);
    this.buildResearchGraph(resWrap);
  }

  // -------------------------------------------------------------------------
  // Research graph
  // -------------------------------------------------------------------------

  /**
   * Lay the research list out as a layered DAG that flows DOWNWARD: row =
   * dependency depth, column = order of appearance within that depth. Edges are
   * cubic beziers from the bottom of the prerequisite to the top of the
   * dependant.
   *
   * Downward rather than rightward because the panel is a tall narrow column:
   * a left-to-right tree with four depth levels has to scale to ~55% to fit,
   * which drops the labels below 5 px and makes the whole thing decorative.
   * Flowing down means the tree's *width* is bounded by the widest sibling set
   * (3 here) and the type stays at its authored size.
   */
  private buildResearchGraph(parent: HTMLElement): void {
    const NODE_W = 100;
    const NODE_H = 28;
    const COL_GAP = 10;
    const ROW_GAP = 16;

    const depth = new Map<string, number>();
    const depthOf = (id: string): number => {
      const cached = depth.get(id);
      if (cached !== undefined) return cached;
      const r = RESEARCH_BY_ID.get(id);
      if (!r) return 0;
      depth.set(id, 0); // cycle guard
      let d = 0;
      for (const req of r.requires) d = Math.max(d, depthOf(req) + 1);
      depth.set(id, d);
      return d;
    };

    const colIn: number[] = [];
    const xs = new Map<string, number>();
    const ys = new Map<string, number>();
    let rows = 0;
    for (const r of RESEARCH) {
      const d = depthOf(r.id);
      rows = Math.max(rows, d + 1);
      const col = colIn[d] ?? 0;
      colIn[d] = col + 1;
      xs.set(r.id, col * (NODE_W + COL_GAP));
      ys.set(r.id, d * (NODE_H + ROW_GAP));
    }
    let maxCols = 0;
    for (const n of colIn) maxCols = Math.max(maxCols, n ?? 0);

    // Centre each depth band so a lone node (the capstone) sits under the tree
    // rather than hugging the left margin.
    const fullW = maxCols * (NODE_W + COL_GAP) - COL_GAP;
    for (const r of RESEARCH) {
      const d = depthOf(r.id);
      const bandW = (colIn[d] ?? 1) * (NODE_W + COL_GAP) - COL_GAP;
      xs.set(r.id, xs.get(r.id)! + (fullW - bandW) * 0.5);
    }

    const w = fullW;
    const h = rows * (NODE_H + ROW_GAP) - ROW_GAP;

    const s = svg('svg', 'sf-res-svg', parent);
    s.setAttribute('viewBox', `-2 -2 ${w + 4} ${h + 4}`);
    s.setAttribute('preserveAspectRatio', 'xMidYMin meet');

    // Edges first so nodes paint over the joins.
    const edges = svg('g', 'sf-res-edges', s);
    for (const r of RESEARCH) {
      const x1 = xs.get(r.id)! + NODE_W * 0.5;
      const y1 = ys.get(r.id)!;
      for (const req of r.requires) {
        const x0 = (xs.get(req) ?? 0) + NODE_W * 0.5;
        const y0 = (ys.get(req) ?? 0) + NODE_H;
        const mid = (y0 + y1) * 0.5;
        const p = svg('path', 'sf-res-edge', edges);
        p.setAttribute('d', `M ${x0} ${y0} C ${x0} ${mid}, ${x1} ${mid}, ${x1} ${y1}`);
        p.dataset.from = req;
        p.dataset.to = r.id;
      }
    }

    for (const r of RESEARCH) {
      const g = svg('g', 'sf-res-node', s);
      g.dataset.id = r.id;
      g.setAttribute('transform', `translate(${xs.get(r.id)} ${ys.get(r.id)})`);

      const box = svg('rect', 'sf-res-box', g);
      box.setAttribute('width', String(NODE_W));
      box.setAttribute('height', String(NODE_H));
      box.setAttribute('rx', '2');

      const fill = svg('rect', 'sf-res-fill', g);
      fill.setAttribute('x', '1');
      fill.setAttribute('y', '1');
      fill.setAttribute('height', String(NODE_H - 2));
      fill.setAttribute('width', '0');

      // Two lines: name above, cost + time below. Stacking them lets the name
      // use the full node width instead of fighting the cost for horizontal room.
      const label = svg('text', 'sf-res-text', g);
      label.setAttribute('x', '6');
      label.setAttribute('y', '12');
      label.textContent = shortName(r.name);

      const cost = svg('text', 'sf-res-cost', g);
      cost.setAttribute('x', '6');
      cost.setAttribute('y', '22.5');
      cost.textContent = `${r.cost} RU · ${r.time}s`;

      const tip = svg('title', undefined, g);
      tip.textContent = `${r.name} — ${r.desc} (${r.cost} RU, ${r.time}s)`;

      this.resNodes.push({ spec: r, group: g, fill, width: NODE_W - 2, lastState: -1, lastPct: -1 });
    }

    const onClick = (e: MouseEvent): void => {
      const n = (e.target as Element).closest('.sf-res-node') as SVGGElement | null;
      if (!n || !n.dataset.id) return;
      if (n.classList.contains('is-locked') || n.classList.contains('is-done')) return;
      this.onResearch(n.dataset.id);
    };
    s.addEventListener('click', onClick);
    this.disposers.push(() => s.removeEventListener('click', onClick));
  }

  // -------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------

  update(world: World, camera: Camera, dt: number): void {
    void camera;
    this.resolveProducer(world);
    this.refreshQueueProgress();

    this.acc += dt;
    if (this.acc < 1 / REFRESH_HZ) return;
    this.acc = 0;

    this.refreshEconomy(world);
    this.refreshProducer(world);
    this.refreshGrid(world);
    this.refreshDetail(world);
    this.refreshQueueStructure();
    this.refreshRally();
    this.refreshResearch(world);
  }

  dispose(): void {
    for (const d of this.disposers) d();
    this.disposers.length = 0;
    this.panel.remove();
  }

  // -------------------------------------------------------------------------
  // Refresh passes
  // -------------------------------------------------------------------------

  /**
   * Pick the producer whose queue the panel drives: the first selected hull that
   * owns a queue, else the team mothership, else any owned producer. Re-resolved
   * only when the selection changes or the cached producer dies, so the hot path
   * never iterates the producer map.
   */
  private resolveProducer(world: World): void {
    const sel = world.selection;
    let sig = sel.length * 0x9e3779b1;
    for (let i = 0; i < sel.length; i++) sig = (sig ^ Math.imul(sel[i] + 1, 0x85ebca6b)) | 0;
    const stale = this.producer !== null && !world.producers.has(this.producer.shipId);
    if (sig === this.lastSelSig && !stale) return;
    this.lastSelSig = sig;

    for (let i = 0; i < sel.length; i++) {
      const p = world.producers.get(sel[i]);
      if (!p) continue;
      const s = world.ship(p.shipId);
      if (s && s.team === this.team) { this.producer = p; return; }
    }
    const mid = world.motherships[this.team];
    if (mid >= 0) {
      const p = world.producers.get(mid);
      if (p) { this.producer = p; return; }
    }
    this.producer = null;
    world.producers.forEach((p) => {
      if (this.producer) return;
      const s = world.ship(p.shipId);
      if (s && s.team === this.team) this.producer = p;
    });
  }

  private refreshEconomy(world: World): void {
    const f = world.factions[this.team];
    const res = f.resources | 0;
    if (res !== this.lastRes) {
      this.lastRes = res;
      this.econRes.textContent = `${res} RU`;
    }
    const sup = f.supply | 0;
    const cap = f.supplyCap | 0;
    if (sup !== this.lastSup || cap !== this.lastCap) {
      this.lastSup = sup;
      this.lastCap = cap;
      this.econSup.textContent = `${sup}/${cap} SUP`;
      this.econSup.style.color = sup >= cap ? UI.bad : sup > cap * 0.85 ? UI.warn : '';
    }
  }

  private refreshProducer(world: World): void {
    const p = this.producer;
    const id = p ? p.shipId : -1;
    if (id === this.lastProducerId) return;
    this.lastProducerId = id;
    const s = p ? world.ship(p.shipId) : undefined;
    if (!s) {
      this.producerName.textContent = 'NO PRODUCTION FACILITY';
      this.panel.classList.add('is-idle');
    } else {
      this.producerName.textContent = SHIP_SPECS[s.cls].name.toUpperCase();
      this.panel.classList.remove('is-idle');
    }
    // Tile visibility follows the producer's build list.
    const builds = s ? SHIP_SPECS[s.cls].builds : null;
    for (let i = 0; i < this.tiles.length; i++) {
      const t = this.tiles[i];
      const order = builds ? builds.indexOf(t.cls) : -1;
      const shown = order >= 0;
      if (shown !== t.lastShown) {
        t.lastShown = shown;
        t.root.style.display = shown ? '' : 'none';
      }
      if (shown && order !== t.lastOrder) {
        t.lastOrder = order;
        t.root.style.order = String(order);
      }
    }
  }

  /** Why can this team not build `cls` right now? */
  private blockOf(world: World, cls: ShipClass): Block {
    const f = world.factions[this.team];
    const spec = SHIP_SPECS[cls];
    const gate = this.gateOf.get(cls);
    const startable = STARTING_UNLOCKS.indexOf(cls) >= 0;
    if (!startable && gate !== undefined && !f.research.has(gate)) return Block.Research;
    if (this.producer && this.producer.queue.length >= QUEUE_LIMIT) return Block.QueueFull;
    if (f.resources < spec.cost) return Block.Resources;
    if (f.supply + spec.supply > f.supplyCap) return Block.Supply;
    return Block.None;
  }

  private reasonText(block: Block, cls: ShipClass): string {
    switch (block) {
      case Block.Research: {
        const gate = this.gateOf.get(cls);
        const r = gate ? RESEARCH_BY_ID.get(gate) : undefined;
        return r ? `NEEDS ${shortName(r.name)}` : 'LOCKED';
      }
      case Block.Resources: return 'NO RESOURCES';
      case Block.Supply: return 'SUPPLY CAP';
      case Block.QueueFull: return 'QUEUE FULL';
      default: return '';
    }
  }

  private refreshGrid(world: World): void {
    for (let i = 0; i < this.tiles.length; i++) {
      const t = this.tiles[i];
      if (!t.lastShown) continue;
      const block = this.blockOf(world, t.cls);
      if (block === t.lastBlock) continue;
      t.lastBlock = block;
      t.root.classList.toggle('is-locked', block !== Block.None);
      t.root.classList.toggle('is-gated', block === Block.Research);
      t.reason.textContent = this.reasonText(block, t.cls);
    }
  }

  private refreshDetail(world: World): void {
    const cls = this.hovered;
    const tile = this.tileByCls.get(cls);
    const block = tile && tile.lastShown ? tile.lastBlock : this.blockOf(world, cls);
    if (cls === this.lastDetail && block === this.lastDetailBlock) return;
    this.lastDetail = cls;
    this.lastDetailBlock = block;

    const spec = SHIP_SPECS[cls];
    this.detailName.textContent = spec.name.toUpperCase();
    this.detailStats.textContent =
      `${spec.cost} RU   ·   ${spec.buildTime}s   ·   ${spec.supply} SUP   ·   ${spec.maxHp} HP`;
    const note = this.reasonText(block as Block, cls);
    this.detailNote.textContent = note || describeRole(spec);
    this.detailNote.classList.toggle('is-bad', !!note);
  }

  /**
   * Structural queue refresh — which slots exist and what class they hold.
   * Compares per slot rather than trusting the queue length, because a job can
   * complete and another be enqueued inside one refresh window.
   */
  private refreshQueueStructure(): void {
    const q = this.producer ? this.producer.queue : null;
    const len = q ? q.length : 0;
    for (let i = 0; i < QUEUE_SLOTS; i++) {
      const slot = this.slots[i];
      const shown = q !== null && i < len;
      if (shown !== slot.lastShown) {
        slot.lastShown = shown;
        slot.root.style.display = shown ? '' : 'none';
      }
      if (!shown) continue;
      const job = q![i];
      if (job.cls !== slot.lastCls) {
        slot.lastCls = job.cls;
        slot.lastPct = -1; // force the arc to re-sync to the new job
        slot.icon.src = buildIcon(job.cls, PALETTES[this.team].uiCss);
        slot.label.textContent = SHIP_SPECS[job.cls].tag;
      }
    }
    if (len === this.lastQueueLen) return;
    this.lastQueueLen = len;
    const extra = len - QUEUE_SLOTS;
    this.queueMore.style.display = extra > 0 ? '' : 'none';
    if (extra > 0) this.queueMore.textContent = `+${extra}`;
    this.queueRow.classList.toggle('is-empty', len === 0);
  }

  /** Per-frame arc animation. Three attribute writes per visible slot, at most. */
  private refreshQueueProgress(): void {
    const q = this.producer ? this.producer.queue : null;
    if (!q) return;
    const n = Math.min(q.length, QUEUE_SLOTS);
    for (let i = 0; i < n; i++) {
      const slot = this.slots[i];
      const job = q[i];
      const pct = job.total > 0 ? Math.round((1 - job.remaining / job.total) * 100) : 0;
      if (pct === slot.lastPct) continue;
      slot.lastPct = pct;
      slot.arc.setAttribute('stroke-dashoffset', String(ARC_C * (1 - pct / 100)));
    }
  }

  private refreshRally(): void {
    const p = this.producer;
    const r = p ? p.rally : null;
    const key = r ? `${r.x | 0}:${r.y | 0}:${r.z | 0}` : p ? 'hold' : 'none';
    if (key === this.lastRallyKey) return;
    this.lastRallyKey = key;
    if (!p) this.rallyVal.textContent = '—';
    else if (!r) this.rallyVal.textContent = 'HOLD AT HANGAR';
    else this.rallyVal.textContent = `${(r.x / 1000).toFixed(1)}k / ${(r.y / 1000).toFixed(1)}k / ${(r.z / 1000).toFixed(1)}k`;
  }

  private refreshResearch(world: World): void {
    const f = world.factions[this.team];
    const active = f.researching;

    // Header line for the project in progress.
    const aid = active ? active.id : '';
    const apct = active && active.total > 0
      ? Math.round((1 - active.remaining / active.total) * 100)
      : -1;
    if (aid !== this.lastActiveId || apct !== this.lastActivePct) {
      this.lastActiveId = aid;
      this.lastActivePct = apct;
      if (!active) {
        this.resActive.textContent = 'NO ACTIVE PROJECT';
        this.resActive.classList.remove('is-active');
      } else {
        const r = RESEARCH_BY_ID.get(active.id);
        this.resActive.textContent =
          `${(r ? r.name : active.id).toUpperCase()}  ${apct}%  ·  ${Math.ceil(active.remaining)}s`;
        this.resActive.classList.add('is-active');
      }
    }

    for (let i = 0; i < this.resNodes.length; i++) {
      const n = this.resNodes[i];
      const id = n.spec.id;
      const done = f.research.has(id);
      let ready = true;
      for (let k = 0; k < n.spec.requires.length; k++) {
        if (!f.research.has(n.spec.requires[k])) { ready = false; break; }
      }
      const isActive = active !== null && active.id === id;
      // 0 locked, 1 available, 2 unaffordable-but-available, 3 active, 4 done
      const state = done ? 4
        : isActive ? 3
          : !ready ? 0
            : f.resources < n.spec.cost ? 2 : 1;

      if (state !== n.lastState) {
        n.lastState = state;
        const g = n.group;
        g.classList.toggle('is-done', state === 4);
        g.classList.toggle('is-active', state === 3);
        g.classList.toggle('is-locked', state === 0);
        g.classList.toggle('is-poor', state === 2);
        if (state === 4) n.fill.setAttribute('width', String(n.width));
      }
      const pct = state === 3 && active && active.total > 0
        ? (1 - active.remaining / active.total)
        : state === 4 ? 1 : 0;
      const q = Math.round(pct * 100);
      if (q !== n.lastPct) {
        n.lastPct = q;
        n.fill.setAttribute('width', String(n.width * pct));
      }
    }
  }
}

// ---------------------------------------------------------------------------

/** One-line role blurb, derived from the spec so it never goes stale. */
function describeRole(spec: ShipSpec): string {
  if (spec.harvest) return 'RESOURCE COLLECTION';
  if (spec.builds.length > 0) return `PRODUCTION · HANGAR ${spec.hangar}`;
  if (spec.weapons.length === 0) return 'SUPPORT';
  const w = spec.weapons[0];
  const best = pickBestTarget(spec);
  return `${w.kind.toUpperCase()} · ${Math.round(w.range)} m · BEST VS ${best}`;
}

/** Which hull band the primary weapon's damage table favours. */
function pickBestTarget(spec: ShipSpec): string {
  const names = ['FIGHTERS', 'CORVETTES', 'FRIGATES', 'CAPITALS', 'SUPERCAPS', 'UTILITY'];
  const vs = spec.weapons[0].vs;
  if (!vs) return 'ALL HULLS';
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < names.length; i++) {
    const v = vs[i as HullSize] ?? 1;
    if (v > bestVal) { bestVal = v; bestIdx = i; }
  }
  return names[bestIdx];
}
