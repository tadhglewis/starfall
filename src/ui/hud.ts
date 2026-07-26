/**
 * THE HUD — Starfall's DOM interface layer.
 *
 * WHAT: a fixed chrome (top status bar, left selection panel, bottom command
 * bar, right event log) plus a worldspace marker overlay (selection brackets,
 * health pips, attack reticles, off-screen combat arrows) driven from the sim
 * once per rendered frame.
 *
 * WHY DOM AND NOT CANVAS: text is the bulk of an RTS HUD, and the browser's
 * text stack beats anything hand-rolled on a canvas at 4K — subpixel metrics,
 * font fallback, ellipsis, backdrop blur, clip-path chamfers all come free and
 * stay crisp at any device pixel ratio. The cost is DOM churn, which this
 * module avoids by construction: every node is created once in the ctor and
 * `update()` only writes a property when the value it derives has actually
 * changed (see `Txt` / `Bar` / `Marker`, which each cache their last write).
 *
 * The HUD is READ-ONLY with respect to the world. It never mutates `World`;
 * player intent leaves through `opts.onCommand` and the caller decides what a
 * command means. The command vocabulary is:
 *
 *   'move' | 'attack' | 'stop' | 'harvest' | 'dock'   arg: undefined
 *   'formation'                                       arg: Formation
 *   'stance'                                          arg: Stance
 *   'select'                                          arg: number[] (ship ids)
 *   'focus'                                           arg: number[] (ship ids)
 *
 * `'move'` and `'attack'` are MODE requests — the caller is expected to arm a
 * targeting cursor, not to teleport anything.
 *
 * Layout, colour and motion live in `src/style.css`; this file only ever
 * toggles class names and writes numbers.
 */

import * as THREE from 'three';
import type { UiLayer } from '../core/contracts';
import { bus } from '../core/bus';
import { PALETTES, UI } from '../core/palette';
import { SHIP_SPECS } from '../core/registry';
import {
  Formation,
  HullSize,
  SHIP_CLASS_COUNT,
  ShipClass,
  Stance,
  Team,
  type GameEvents,
  type Ship,
} from '../core/types';
import type { World } from '../sim/world';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/** Marker pool sizes. Beyond these the overlay degrades by dropping markers,
 *  never by allocating — 200 selected interceptors still cost a fixed budget. */
const MAX_BRACKETS = 128;
const MAX_PIPS = 72;
const MAX_RETICLES = 12;
const MAX_ARROWS = 10;

/** Event-log capacity and lifetime, seconds. */
const LOG_LINES = 9;
const LOG_HOLD = 7.0;
const LOG_FADE = 2.5;

/** Seconds between full fleet-strength sweeps (O(ship pool), not per-frame). */
const STRENGTH_PERIOD = 0.3;

/** Seconds a burst of losses is aggregated before it becomes one log line. */
const LOSS_FLUSH = 1.4;

/** Supply ratio at which the supply readout goes amber / red. */
const SUPPLY_WARN = 0.85;
const SUPPLY_FULL = 0.99;

/** Mothership hull fraction below which the critical banner latches on. */
const CRITICAL_HULL = 0.35;

/** Combat hotspot bookkeeping for off-screen indicators. */
const MAX_HOTSPOTS = 8;
const HOTSPOT_MERGE = 2600; // metres — hits inside this reinforce one hotspot
const HOTSPOT_DECAY = 0.55; // weight lost per second
const HOTSPOT_SHOW = 0.35; // weight above which an arrow is drawn

/** Resource counter easing — units per second is wrong (a 5000 delta would
 *  crawl), so ease proportionally with a floor so the last few units land. */
const RES_EASE = 5.5;
const RES_MIN_RATE = 40;

// ---------------------------------------------------------------------------
// Projection — shared, allocation-free
// ---------------------------------------------------------------------------

/** Result of `projectToScreen`. Reused; copy anything you need to keep. */
export interface ScreenPoint {
  /** Pixel x within the HUD root, valid whenever `behind` is false. */
  x: number;
  /** Pixel y within the HUD root. */
  y: number;
  /** Normalised device x, sign-corrected so it always points at the subject. */
  ndcX: number;
  /** Normalised device y, sign-corrected. */
  ndcY: number;
  /** Distance from the camera along its view axis, metres. */
  dist: number;
  /** True when the point is behind the near plane (x/y are meaningless). */
  behind: boolean;
  /** True when the point lands inside the viewport rectangle. */
  onScreen: boolean;
}

const _pv = new THREE.Vector3();

/**
 * Project a world point into HUD pixels.
 *
 * Two-stage on purpose: the world→view transform tells us the sign of the
 * depth BEFORE the perspective divide, which is the only reliable way to know
 * a point is behind the camera (after the divide, a point at -w mirrors into
 * the frame and looks perfectly valid). Points behind the camera still get a
 * usable direction, sign-flipped back, so edge arrows can point at them.
 *
 * Allocation-free: uses one module-scope scratch vector and writes into `out`.
 * `camera.matrixWorldInverse` must be current — `Hud.update` refreshes it.
 */
export function projectToScreen(
  camera: THREE.Camera,
  x: number,
  y: number,
  z: number,
  w: number,
  h: number,
  out: ScreenPoint,
): ScreenPoint {
  _pv.set(x, y, z).applyMatrix4(camera.matrixWorldInverse);
  // View space is right-handed with the camera looking down -Z.
  const viewZ = _pv.z;
  const behind = viewZ > -1e-4;
  out.dist = -viewZ;
  out.behind = behind;
  _pv.applyMatrix4(camera.projectionMatrix); // divides by w = -viewZ
  const s = behind ? -1 : 1;
  const nx = _pv.x * s;
  const ny = _pv.y * s;
  out.ndcX = nx;
  out.ndcY = ny;
  out.x = (nx * 0.5 + 0.5) * w;
  out.y = (-ny * 0.5 + 0.5) * h;
  out.onScreen = !behind && nx >= -1 && nx <= 1 && ny >= -1 && ny <= 1;
  return out;
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/** Constructor options for {@link Hud}. */
export interface HudOptions {
  /** Player intent sink. See the module header for the command vocabulary. */
  onCommand(cmd: string, arg?: unknown): void;
}

// ---------------------------------------------------------------------------
// Tiny DOM helpers — every one of these exists to avoid redundant writes.
// ---------------------------------------------------------------------------

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cls?: string,
  parent?: HTMLElement,
): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (parent) parent.appendChild(n);
  return n;
}

/** A text node whose content is only touched when the string changes. */
class Txt {
  private last: string | null = null;
  constructor(readonly node: HTMLElement) {}
  set(s: string): void {
    if (s === this.last) return;
    this.last = s;
    this.node.textContent = s;
  }
}

/** A fill bar. Width writes are quantised to 0.25% to kill style thrash. */
class Bar {
  private lastW = -1;
  private lastCls: string | null = null;
  readonly fill: HTMLElement;
  constructor(readonly node: HTMLElement, cls = '') {
    this.fill = el('i', cls, node);
  }
  set(frac: number): void {
    const w = Math.round(Math.max(0, Math.min(1, frac)) * 400) * 0.25;
    if (w === this.lastW) return;
    this.lastW = w;
    this.fill.style.width = w + '%';
  }
  /** Swap the state class on the owning bar element ('', 'is-warn', ...). */
  state(cls: string): void {
    if (cls === this.lastCls) return;
    this.lastCls = cls;
    this.node.className = 'sf-bar' + (cls ? ' ' + cls : '');
  }
}

/**
 * A pooled worldspace marker. Holds its own last-written transform so a static
 * camera writes nothing at all. Transform strings are the one unavoidable
 * per-frame allocation in this module — the change gate keeps them rare.
 */
class Marker {
  visible = false;
  private lx = -1e9;
  private ly = -1e9;
  private ls = -1e9;
  private lrot = -1e9;
  constructor(readonly node: HTMLElement) {}

  place(x: number, y: number, scale: number): void {
    if (!this.visible) {
      this.visible = true;
      this.node.style.visibility = 'visible';
    }
    // Sub-half-pixel and sub-1% moves are invisible; skip the write.
    if (Math.abs(x - this.lx) < 0.4 && Math.abs(y - this.ly) < 0.4 && Math.abs(scale - this.ls) < 0.01) return;
    this.lx = x;
    this.ly = y;
    this.ls = scale;
    this.node.style.transform =
      scale === 1
        ? `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,0)`
        : `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,0) scale(${scale.toFixed(3)})`;
  }

  /** Rotate an inner child (arrows) without disturbing the outer translate. */
  rotate(child: HTMLElement, deg: number): void {
    if (Math.abs(deg - this.lrot) < 1) return;
    this.lrot = deg;
    child.style.transform = `rotate(${deg.toFixed(0)}deg)`;
  }

  hide(): void {
    if (!this.visible) return;
    this.visible = false;
    this.node.style.visibility = 'hidden';
  }
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

/** Thousands-separated integer, e.g. 12 400 → "12 400". Thin space, no comma:
 *  commas read as decimal points to half the planet and this is a HUD. */
function fmtInt(n: number): string {
  const v = Math.max(0, Math.round(n));
  if (v < 1000) return String(v);
  const s = String(v);
  let out = '';
  for (let i = 0; i < s.length; i++) {
    if (i > 0 && (s.length - i) % 3 === 0) out += ' ';
    out += s[i];
  }
  return out;
}

/** Compact strength readout: 940, 12.4k, 180k. */
function fmtCompact(n: number): string {
  if (n < 1000) return String(Math.round(n));
  if (n < 10000) return (n / 1000).toFixed(1) + 'k';
  return Math.round(n / 1000) + 'k';
}

/** mm:ss elapsed clock. Hours roll into the minute field on purpose — a match
 *  that runs past 99 minutes is a stalemate, not a formatting problem. */
function fmtClock(t: number): string {
  const s = Math.max(0, Math.floor(t));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return (m < 10 ? '0' : '') + m + ':' + (r < 10 ? '0' : '') + r;
}

// ---------------------------------------------------------------------------
// Static tables
// ---------------------------------------------------------------------------

/** Selection-panel ordering: heaviest hull first, economy last. Homeworld's
 *  reading order — you scan for capitals, then strike craft, then collectors. */
const GROUP_ORDER: ShipClass[] = [
  ShipClass.Mothership,
  ShipClass.Carrier,
  ShipClass.HeavyCruiser,
  ShipClass.Destroyer,
  ShipClass.AssaultFrigate,
  ShipClass.IonFrigate,
  ShipClass.MissileCorvette,
  ShipClass.AssaultCorvette,
  ShipClass.Bomber,
  ShipClass.Interceptor,
  ShipClass.Scout,
  ShipClass.ResourceRefinery,
  ShipClass.ResourceCollector,
];

const SVG_HEAD = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" stroke-linecap="round">';

/** Line glyph per hull, drawn head-on so silhouettes stay distinguishable. */
const ICONS: Record<ShipClass, string> = {
  [ShipClass.Scout]: SVG_HEAD + '<path d="M12 4 L20 19 L12 15.5 L4 19 Z"/></svg>',
  [ShipClass.Interceptor]: SVG_HEAD + '<path d="M12 3 L21 19 L12 15 L3 19 Z"/><path d="M12 8 V15"/></svg>',
  [ShipClass.Bomber]: SVG_HEAD + '<path d="M12 4 L20 18 L12 16 L4 18 Z"/><path d="M8 18 V21 M16 18 V21"/></svg>',
  [ShipClass.AssaultCorvette]: SVG_HEAD + '<path d="M12 3 L17 9 V20 H7 V9 Z"/><path d="M7 13 H3 M17 13 H21"/></svg>',
  [ShipClass.MissileCorvette]: SVG_HEAD + '<path d="M12 3 L17 9 V20 H7 V9 Z"/><path d="M7 11 H3 V16 M17 11 H21 V16"/></svg>',
  [ShipClass.IonFrigate]: SVG_HEAD + '<path d="M12 2 L16 7 V17 L12 22 L8 17 V7 Z"/><path d="M12 2 V22"/></svg>',
  [ShipClass.AssaultFrigate]: SVG_HEAD + '<path d="M12 2 L16 7 V17 L12 22 L8 17 V7 Z"/><path d="M8 10 H16 M8 14 H16"/></svg>',
  [ShipClass.Destroyer]: SVG_HEAD + '<path d="M12 2 L15 8 V20 H9 V8 Z"/><path d="M9 10 L4 13 V19 H9"/><path d="M15 10 L20 13 V19 H15"/></svg>',
  [ShipClass.HeavyCruiser]: SVG_HEAD + '<path d="M12 2 L15.5 8 V21 H8.5 V8 Z"/><path d="M8.5 10 L3 14 V21 H8.5"/><path d="M15.5 10 L21 14 V21 H15.5"/><path d="M12 5 V21"/></svg>',
  [ShipClass.ResourceCollector]: SVG_HEAD + '<path d="M6 7 H18 V14 H6 Z"/><path d="M9 14 V19 H15 V14"/><path d="M12 3 V7"/></svg>',
  [ShipClass.ResourceRefinery]: SVG_HEAD + '<path d="M3 21 V11 L9 14 V11 L15 14 V6 H21 V21 Z"/><path d="M7 21 V17 M13 21 V17"/></svg>',
  [ShipClass.Carrier]: SVG_HEAD + '<path d="M12 2 L16 9 V21 H8 V9 Z"/><path d="M8 11 H3 V20 H8"/><path d="M16 11 H21 V20 H16"/></svg>',
  [ShipClass.Mothership]: SVG_HEAD + '<path d="M12 1 L17 8 V22 H7 V8 Z"/><path d="M7 12 H2 V21 H7"/><path d="M17 12 H22 V21 H17"/><path d="M9.5 8 H14.5 M9.5 15 H14.5"/></svg>',
};

interface CmdDef {
  cmd: string;
  key: string;
  label: string;
  tipTitle: string;
  tipBody: string;
}

/**
 * KEY HINTS ARE DISPLAY ONLY.
 *
 * `src/input/controls.ts` owns every keyboard binding in the game; the HUD
 * deliberately installs no `keydown` handler of its own, because two listeners
 * on the same key would issue every order twice. The strings below mirror the
 * bindings that module already implements — if a binding moves there, move the
 * label here too.
 */

const ORDER_BUTTONS: CmdDef[] = [
  {
    cmd: 'move', key: 'M', label: 'Move',
    tipTitle: 'Move',
    tipBody: 'Fly the selection to a point. Hold and drag vertically at the cursor to set altitude before releasing.',
  },
  {
    cmd: 'attack', key: 'A', label: 'Attack',
    tipTitle: 'Attack',
    tipBody: 'Force-fire a target, or attack-move to a point and engage anything hostile on the way.',
  },
  {
    cmd: 'stop', key: 'S', label: 'Stop',
    tipTitle: 'Stop',
    tipBody: 'Cancel every queued order and hold station. Stance still governs whether they return fire.',
  },
  {
    cmd: 'harvest', key: 'H', label: 'Harvest',
    tipTitle: 'Harvest',
    tipBody: 'Send collectors to the nearest worked resource field and cycle cargo automatically.',
  },
  {
    cmd: 'dock', key: 'D', label: 'Dock',
    tipTitle: 'Dock',
    tipBody: 'Return to the nearest carrier or mothership to repair, rearm and refuel.',
  },
];

const FORMATIONS: Array<{ f: Formation; tag: string; key: string; name: string; body: string }> = [
  { f: Formation.Delta, tag: 'DLT', key: '1', name: 'Delta', body: 'Tight arrowhead. Best transit speed, poor spread against splash.' },
  { f: Formation.Broad, tag: 'BRD', key: '2', name: 'Broad', body: 'Wide echelon. Every hull keeps a clean firing arc forward.' },
  { f: Formation.Wall, tag: 'WAL', key: '3', name: 'Wall', body: 'Flat line abreast. Maximum broadside, minimum depth.' },
  { f: Formation.Sphere, tag: 'SPH', key: '4', name: 'Sphere', body: 'Shell around the centre of mass. Escort posture for capitals.' },
  { f: Formation.Claw, tag: 'CLW', key: '5', name: 'Claw', body: 'Split pincer. Splits fire across two approach vectors.' },
  { f: Formation.Line, tag: 'LIN', key: '6', name: 'Line', body: 'Column astern. Narrow profile through contested space.' },
];

const STANCES: Array<{ s: Stance; tag: string; key: string; name: string; body: string }> = [
  { s: Stance.Aggressive, tag: 'AGR', key: 'Z', name: 'Aggressive', body: 'Break formation to chase anything in sensor range.' },
  { s: Stance.Neutral, tag: 'NEU', key: 'X', name: 'Neutral', body: 'Hold the order, engage whatever comes inside weapons range.' },
  { s: Stance.Passive, tag: 'PAS', key: 'C', name: 'Passive', body: 'Return fire only. Never breaks off to pursue.' },
  { s: Stance.Evasive, tag: 'EVA', key: 'V', name: 'Evasive', body: 'Do not fire. Run from contact and rejoin the fleet.' },
];

const ORDER_LABEL: Record<string, string> = {
  idle: 'holding',
  move: 'moving',
  attackMove: 'attack move',
  attack: 'engaging',
  guard: 'guarding',
  harvest: 'harvesting',
  dock: 'docking',
  launch: 'launching',
  formUp: 'forming up',
};

/** Fleet value of a hull. The mothership costs nothing to build but is worth
 *  the whole match, so it gets a synthetic value or strength reads as zero. */
function shipValue(cls: ShipClass): number {
  const sp = SHIP_SPECS[cls];
  return sp.cost > 0 ? sp.cost : 8000;
}

/** True if the hull is small enough to dock inside a carrier or mothership. */
function dockable(cls: ShipClass): boolean {
  const sz = SHIP_SPECS[cls].size;
  return sz === HullSize.Fighter || sz === HullSize.Corvette || sz === HullSize.Utility;
}

// ---------------------------------------------------------------------------
// Internal row / line records
// ---------------------------------------------------------------------------

interface GroupRow {
  cls: ShipClass;
  node: HTMLElement;
  name: Txt;
  count: Txt;
  bar: Bar;
  shown: boolean;
}

interface LogLine {
  node: HTMLElement;
  time: Txt;
  text: Txt;
  born: number;
  used: boolean;
  lastOpacity: number;
  kind: string;
}

interface Hotspot {
  x: number;
  y: number;
  z: number;
  w: number;
}

// ---------------------------------------------------------------------------
// Hud
// ---------------------------------------------------------------------------

/**
 * The main heads-up display. Construct once against the `#ui` root, call
 * `update` every rendered frame, `dispose` on teardown.
 */
export class Hud implements UiLayer {
  private readonly root: HTMLElement;
  private readonly opts: HudOptions;
  private world: World;

  // -- layers --
  private readonly worldLayer: HTMLElement;
  private readonly hitFlash: HTMLElement;
  private readonly alertBanner: HTMLElement;
  private readonly alertTxt: Txt;

  // -- top bar --
  private readonly resTxt: Txt;
  private readonly resGain: HTMLElement;
  private readonly gainTxt: Txt;
  private readonly supplyCell: HTMLElement;
  private readonly supplyTxt: Txt;
  private readonly supplyBar: Bar;
  private readonly clockTxt: Txt;
  private readonly strPlayerTxt: Txt;
  private readonly strEnemyTxt: Txt;
  private readonly strPlayerBar: Bar;
  private readonly strEnemyBar: Bar;

  // -- selection --
  private readonly selPanel: HTMLElement;
  private readonly selCount: Txt;
  private readonly selTitle: Txt;
  private readonly rows: GroupRow[] = [];
  private readonly soloBox: HTMLElement;
  private readonly soloName: Txt;
  private readonly soloHull: Txt;
  private readonly soloShield: Txt;
  private readonly soloOrder: Txt;
  private readonly soloHullBar: Bar;
  private readonly soloShieldBar: Bar;
  private soloOn = false;
  private selOn = false;

  // -- command bar --
  private readonly orderBtns: HTMLButtonElement[] = [];
  private readonly formBtns: HTMLButtonElement[] = [];
  private readonly stanceBtns: HTMLButtonElement[] = [];
  private readonly tip: HTMLElement;
  private readonly tipTitle: Txt;
  private readonly tipBody: Txt;
  private readonly tips = new WeakMap<HTMLElement, { t: string; b: string }>();
  private tipOn = false;
  private lastDisabled = new Int8Array(ORDER_BUTTONS.length).fill(-1);
  private lastFormation = -2;
  private lastStance = -2;

  // -- log --
  private readonly logRoot: HTMLElement;
  private readonly logLines: LogLine[] = [];

  // -- marker pools --
  private readonly brackets: Marker[] = [];
  private readonly bracketCls: string[] = [];
  private readonly pips: Marker[] = [];
  private readonly pipHull: HTMLElement[] = [];
  private readonly pipShield: HTMLElement[] = [];
  private readonly pipShieldRow: HTMLElement[] = [];
  private readonly pipState: string[] = [];
  private readonly pipHullW: number[] = [];
  private readonly pipShieldW: number[] = [];
  private readonly pipShieldOn: number[] = [];
  private readonly reticles: Marker[] = [];
  private readonly arrows: Marker[] = [];
  private readonly arrowHead: HTMLElement[] = [];

  // -- scratch (module-lifetime, never reallocated) --
  private readonly sp: ScreenPoint = { x: 0, y: 0, ndcX: 0, ndcY: 0, dist: 0, behind: true, onScreen: false };
  private readonly grpCount = new Int32Array(SHIP_CLASS_COUNT);
  private readonly grpHp = new Float64Array(SHIP_CLASS_COUNT);
  private readonly grpHpMax = new Float64Array(SHIP_CLASS_COUNT);
  private readonly retTargets = new Int32Array(MAX_RETICLES);
  private readonly losses = new Int32Array(SHIP_CLASS_COUNT);
  private readonly kills = new Int32Array(SHIP_CLASS_COUNT);
  private readonly hotspots: Hotspot[] = [];

  // -- running state --
  private vw = 1;
  private vh = 1;
  private pxPerM = 500;
  private resShown = -1;
  private resGainPending = 0;
  private resGainTimer = 0;
  private strengthT = 0;
  private strPlayer = 0;
  private strEnemy = 0;
  private lossT = 0;
  private lastMotherPool = -1;
  private flash = 0;
  private lastFlashWritten = -1;
  private alertOn = false;
  private sawMothership = false;
  private now = 0;
  private booted = false;

  private readonly offs: Array<() => void> = [];
  private readonly onResize = (): void => this.measure();
  /** Top-level nodes this HUD appended to the shared root, for a clean
   *  teardown that leaves sibling UI layers (build panel, tactical) intact. */
  private readonly owned: HTMLElement[] = [];

  constructor(root: HTMLElement, world: World, opts: HudOptions) {
    this.root = root;
    this.world = world;
    this.opts = opts;

    this.applyPaletteVars();
    root.classList.add('sf-root');
    // The root is shared with the other UI layers; remember where our nodes
    // start so `dispose` can remove ours and only ours.
    const ownedFrom = root.children.length;

    // -- worldspace overlay sits under the chrome ---------------------------
    this.worldLayer = el('div', 'sf-world', root);
    this.hitFlash = el('div', 'sf-hit', root);

    this.buildMarkerPools();

    // -- chrome ------------------------------------------------------------
    const top = this.buildTop(root);
    this.resTxt = top.res;
    this.resGain = top.gain;
    this.gainTxt = top.gainTxt;
    this.supplyCell = top.supplyCell;
    this.supplyTxt = top.supply;
    this.supplyBar = top.supplyBar;
    this.clockTxt = top.clock;
    this.strPlayerTxt = top.strP;
    this.strEnemyTxt = top.strE;
    this.strPlayerBar = top.barP;
    this.strEnemyBar = top.barE;

    const sel = this.buildSelection(root);
    this.selPanel = sel.panel;
    this.selCount = sel.count;
    this.selTitle = sel.title;
    this.soloBox = sel.soloBox;
    this.soloName = sel.soloName;
    this.soloHull = sel.soloHull;
    this.soloShield = sel.soloShield;
    this.soloOrder = sel.soloOrder;
    this.soloHullBar = sel.soloHullBar;
    this.soloShieldBar = sel.soloShieldBar;

    this.buildCommandBar(root);

    this.logRoot = el('div', 'sf-log', root);
    for (let i = 0; i < LOG_LINES; i++) {
      const node = el('div', 'sf-log-line', this.logRoot);
      node.style.display = 'none';
      const t = el('span', 't', node);
      const x = el('span', 'x', node);
      this.logLines.push({
        node, time: new Txt(t), text: new Txt(x),
        born: -1e9, used: false, lastOpacity: -1, kind: '',
      });
    }

    // -- alerts ------------------------------------------------------------
    this.alertBanner = el('div', 'sf-alert', root);
    this.alertTxt = new Txt(this.alertBanner);

    // -- tooltip -----------------------------------------------------------
    this.tip = el('div', 'sf-tip', root);
    this.tipTitle = new Txt(el('b', '', this.tip));
    this.tipBody = new Txt(el('span', '', this.tip));

    // -- texture layers on top of everything, non-interactive --------------
    el('div', 'sf-scan', root);
    el('div', 'sf-grain', root);

    for (let i = 0; i < MAX_HOTSPOTS; i++) this.hotspots.push({ x: 0, y: 0, z: 0, w: 0 });

    for (let i = ownedFrom; i < root.children.length; i++) {
      this.owned.push(root.children[i] as HTMLElement);
    }

    // -- wiring ------------------------------------------------------------
    this.offs.push(bus.on('notice', (p) => this.onNotice(p)));
    this.offs.push(bus.on('death', (p) => this.onDeath(p)));
    this.offs.push(bus.on('delivered', (p) => this.onDelivered(p)));
    this.offs.push(bus.on('hit', (p) => this.onHit(p)));

    window.addEventListener('resize', this.onResize);
    this.measure();
  }

  // -------------------------------------------------------------------------
  // Construction
  // -------------------------------------------------------------------------

  /** Push the palette module's colours into CSS custom properties so
   *  `src/core/palette.ts` stays the single source of truth for HUD colour. */
  private applyPaletteVars(): void {
    const s = document.documentElement.style;
    s.setProperty('--ui-bg', UI.bg);
    s.setProperty('--ui-bg-solid', UI.bgSolid);
    s.setProperty('--ui-line', UI.line);
    s.setProperty('--ui-line-bright', UI.lineBright);
    s.setProperty('--ui-text', UI.text);
    s.setProperty('--ui-dim', UI.textDim);
    s.setProperty('--ui-good', UI.good);
    s.setProperty('--ui-warn', UI.warn);
    s.setProperty('--ui-bad', UI.bad);
    s.setProperty('--ui-res', UI.resource);
    s.setProperty('--font', UI.font);
    s.setProperty('--mono', UI.mono);
    s.setProperty('--team-player', PALETTES[Team.Player].uiCss);
    s.setProperty('--team-enemy', PALETTES[Team.Enemy].uiCss);
  }

  private panel(parent: HTMLElement, cls: string): HTMLElement {
    const p = el('div', 'sf-panel ' + cls, parent);
    return el('div', 'sf-in', p);
  }

  private buildTop(root: HTMLElement): {
    res: Txt; gain: HTMLElement; gainTxt: Txt;
    supplyCell: HTMLElement; supply: Txt; supplyBar: Bar;
    clock: Txt; strP: Txt; strE: Txt; barP: Bar; barE: Bar;
  } {
    const inner = this.panel(root, 'sf-top cut-b');

    // resources
    const resCell = el('div', 'sf-cell', inner);
    el('div', 'sf-cap', resCell).textContent = 'Resource Units';
    const resWrap = el('div', 'sf-res-wrap', resCell);
    const resVal = el('div', 'sf-val res', resWrap);
    const gain = el('div', 'sf-gain', resWrap);

    el('div', 'sf-rule', inner);

    // supply
    const supplyCell = el('div', 'sf-cell sf-supply', inner);
    el('div', 'sf-cap', supplyCell).textContent = 'Fleet Supply';
    const supplyVal = el('div', 'sf-val', supplyCell);
    const supplyBarEl = el('div', 'sf-bar', supplyCell);
    const supplyBar = new Bar(supplyBarEl);

    el('div', 'sf-rule', inner);

    // strength (grows)
    const strCell = el('div', 'sf-cell grow', inner);
    const strHead = el('div', 'sf-strength', strCell);
    const pTag = el('div', 'sf-cap sf-tag-p', strHead);
    pTag.textContent = 'Fleet';
    const pNum = el('div', 'sf-cap sf-tag-p sf-num', strHead);
    const spacer = el('div', 'sf-cap', strHead);
    spacer.style.flex = '1 1 auto';
    const eNum = el('div', 'sf-cap sf-tag-e sf-num', strHead);
    const eTag = el('div', 'sf-cap sf-tag-e', strHead);
    eTag.textContent = 'Hostile';

    const strBars = el('div', 'sf-strength', strCell);
    const bp = el('div', 'sf-bar p', strBars);
    const barP = new Bar(bp);
    el('div', 'tick', strBars);
    const be = el('div', 'sf-bar e', strBars);
    const barE = new Bar(be);

    el('div', 'sf-rule', inner);

    // clock
    const clockCell = el('div', 'sf-cell', inner);
    el('div', 'sf-cap', clockCell).textContent = 'Elapsed';
    const clockVal = el('div', 'sf-clock sf-num', clockCell);

    return {
      res: new Txt(resVal), gain, gainTxt: new Txt(gain),
      supplyCell, supply: new Txt(supplyVal), supplyBar,
      clock: new Txt(clockVal),
      strP: new Txt(pNum), strE: new Txt(eNum), barP, barE,
    };
  }

  private buildSelection(root: HTMLElement): {
    panel: HTMLElement; count: Txt; title: Txt;
    soloBox: HTMLElement; soloName: Txt; soloHull: Txt; soloShield: Txt; soloOrder: Txt;
    soloHullBar: Bar; soloShieldBar: Bar;
  } {
    const p = el('div', 'sf-panel sf-sel cut-r', root);
    const inner = el('div', 'sf-in', p);

    const head = el('div', 'sf-sel-head', inner);
    const title = el('div', 'sf-cap', head);
    const count = el('div', 'sf-cap sf-num', head);

    // Single-ship detail block.
    const soloBox = el('div', 'sf-solo', inner);
    const nameRow = el('div', 'sf-solo-row', soloBox);
    const soloName = el('span', '', nameRow);
    soloName.style.color = 'var(--ui-text)';
    soloName.style.fontWeight = '600';
    const soloOrder = el('b', '', nameRow);
    const hullRow = el('div', 'sf-solo-row', soloBox);
    hullRow.appendChild(document.createTextNode('Hull'));
    const soloHull = el('b', '', hullRow);
    const hullBar = new Bar(el('div', 'sf-bar', soloBox));
    const shRow = el('div', 'sf-solo-row', soloBox);
    shRow.appendChild(document.createTextNode('Shield'));
    const soloShield = el('b', '', shRow);
    const shBar = new Bar(el('div', 'sf-bar', soloBox), 'sh-full');

    // Grouped rows — one per class, created once and shown/hidden.
    const list = el('div', 'sf-sel-list sf-scroll', inner);
    for (const cls of GROUP_ORDER) {
      const row = el('div', 'sf-grp hidden', list);
      const ico = el('div', 'sf-grp-ico', row);
      ico.innerHTML = ICONS[cls];
      const name = el('div', 'sf-grp-name', row);
      const n = el('div', 'sf-grp-n', row);
      const bar = new Bar(el('div', 'sf-bar sf-grp-bar', row));
      row.addEventListener('click', () => this.selectSubgroup(cls));
      row.addEventListener('dblclick', () => this.focusSubgroup(cls));
      this.rows.push({
        cls, node: row, name: new Txt(name), count: new Txt(n), bar, shown: false,
      });
    }

    return {
      panel: p, count: new Txt(count), title: new Txt(title),
      soloBox, soloName: new Txt(soloName), soloHull: new Txt(soloHull),
      soloShield: new Txt(soloShield), soloOrder: new Txt(soloOrder),
      soloHullBar: hullBar, soloShieldBar: shBar,
    };
  }

  private buildCommandBar(root: HTMLElement): void {
    const inner = this.panel(root, 'sf-cmd cut-t');

    const orders = el('div', 'sf-cmd-grp', inner);
    for (const d of ORDER_BUTTONS) {
      const b = el('button', 'sf-btn', orders);
      b.type = 'button';
      el('span', '', b).textContent = d.label;
      el('span', 'k', b).textContent = d.key;
      this.tips.set(b, { t: d.tipTitle, b: d.tipBody + '  [' + d.key + ']' });
      this.bindTip(b);
      b.addEventListener('click', () => {
        if (!b.disabled) this.opts.onCommand(d.cmd);
      });
      this.orderBtns.push(b);
    }

    el('div', 'sf-rule', inner);

    const formCol = el('div', 'sf-cmd-col', inner);
    el('div', 'sf-cap', formCol).textContent = 'Formation  [alt + n]';
    const formRow = el('div', 'sf-cmd-row', formCol);
    for (const f of FORMATIONS) {
      const b = el('button', 'sf-btn sm', formRow);
      b.type = 'button';
      el('span', '', b).textContent = f.tag;
      el('span', 'k', b).textContent = f.key;
      this.tips.set(b, { t: f.name + ' formation', b: f.body + '  [alt + ' + f.key + ']' });
      this.bindTip(b);
      b.addEventListener('click', () => {
        if (!b.disabled) this.opts.onCommand('formation', f.f);
      });
      this.formBtns.push(b);
    }

    el('div', 'sf-rule', inner);

    const stanceCol = el('div', 'sf-cmd-col', inner);
    el('div', 'sf-cap', stanceCol).textContent = 'Stance';
    const stanceRow = el('div', 'sf-cmd-row', stanceCol);
    for (const s of STANCES) {
      const b = el('button', 'sf-btn sm', stanceRow);
      b.type = 'button';
      el('span', '', b).textContent = s.tag;
      el('span', 'k', b).textContent = s.key;
      this.tips.set(b, { t: s.name + ' stance', b: s.body + '  [' + s.key + ']' });
      this.bindTip(b);
      b.addEventListener('click', () => {
        if (!b.disabled) this.opts.onCommand('stance', s.s);
      });
      this.stanceBtns.push(b);
    }
  }

  private bindTip(b: HTMLElement): void {
    b.addEventListener('mouseenter', () => this.showTip(b));
    b.addEventListener('mouseleave', () => this.hideTip());
  }

  private buildMarkerPools(): void {
    for (let i = 0; i < MAX_BRACKETS; i++) {
      const n = el('div', 'sf-mark sf-brk', this.worldLayer);
      for (let k = 0; k < 4; k++) el('s', '', n);
      this.brackets.push(new Marker(n));
      this.bracketCls.push('sf-mark sf-brk');
    }
    for (let i = 0; i < MAX_PIPS; i++) {
      const n = el('div', 'sf-mark sf-pip', this.worldLayer);
      const hullRow = el('b', '', n);
      const hullFill = el('i', '', hullRow);
      const shRow = el('b', 'sh', n);
      const shFill = el('i', '', shRow);
      this.pips.push(new Marker(n));
      this.pipHull.push(hullFill);
      this.pipShield.push(shFill);
      this.pipShieldRow.push(shRow);
      this.pipState.push('sf-mark sf-pip');
      this.pipHullW.push(-1);
      this.pipShieldW.push(-1);
      this.pipShieldOn.push(1);
    }
    for (let i = 0; i < MAX_RETICLES; i++) {
      const n = el('div', 'sf-mark sf-ret', this.worldLayer);
      el('u', '', n);
      for (let k = 0; k < 4; k++) el('s', '', n);
      this.reticles.push(new Marker(n));
    }
    for (let i = 0; i < MAX_ARROWS; i++) {
      const n = el('div', 'sf-mark sf-arrow', this.worldLayer);
      const head = el('p', '', n);
      this.arrows.push(new Marker(n));
      this.arrowHead.push(head);
    }
  }

  private measure(): void {
    this.vw = this.root.clientWidth || window.innerWidth;
    this.vh = this.root.clientHeight || window.innerHeight;
  }

  // -------------------------------------------------------------------------
  // Bus handlers
  // -------------------------------------------------------------------------

  private onNotice(p: GameEvents['notice']): void {
    this.pushLog(p.text, p.kind);
  }

  private onDeath(p: GameEvents['death']): void {
    // Payload objects are reused by the emitter — read fields, keep nothing.
    if (p.team === Team.Player) {
      this.losses[p.cls]++;
      this.flash = Math.min(1, this.flash + (SHIP_SPECS[p.cls].size >= HullSize.Frigate ? 0.5 : 0.14));
    } else if (p.team === Team.Enemy) {
      this.kills[p.cls]++;
    }
    this.addHotspot(p.x, p.y, p.z, 1.2);
  }

  private onDelivered(p: GameEvents['delivered']): void {
    if (p.team !== Team.Player) return;
    this.resGainPending += p.amount;
  }

  private onHit(p: GameEvents['hit']): void {
    // Weight by impact scale so a torpedo hit outranks a pulse tracer.
    this.addHotspot(p.x, p.y, p.z, 0.18 + Math.min(0.5, p.scale * 0.1));
  }

  /** Fold a combat event into the hotspot table (fixed size, no allocation). */
  private addHotspot(x: number, y: number, z: number, w: number): void {
    const merge2 = HOTSPOT_MERGE * HOTSPOT_MERGE;
    let weakest = 0;
    for (let i = 0; i < MAX_HOTSPOTS; i++) {
      const h = this.hotspots[i];
      if (h.w > 0.01) {
        const dx = h.x - x, dy = h.y - y, dz = h.z - z;
        if (dx * dx + dy * dy + dz * dz < merge2) {
          // Drift the centroid towards the new event rather than jumping.
          const k = Math.min(0.5, w / (h.w + w));
          h.x += (x - h.x) * k;
          h.y += (y - h.y) * k;
          h.z += (z - h.z) * k;
          h.w = Math.min(4, h.w + w);
          return;
        }
      }
      if (h.w < this.hotspots[weakest].w) weakest = i;
    }
    const h = this.hotspots[weakest];
    h.x = x; h.y = y; h.z = z; h.w = w;
  }

  // -------------------------------------------------------------------------
  // Log
  // -------------------------------------------------------------------------

  private pushLog(text: string, kind: string): void {
    // Recycle the oldest slot rather than creating nodes.
    let oldest = 0;
    for (let i = 1; i < this.logLines.length; i++) {
      if (this.logLines[i].born < this.logLines[oldest].born) oldest = i;
    }
    const l = this.logLines[oldest];
    l.born = this.now;
    l.used = true;
    l.text.set(text.toUpperCase());
    l.time.set(fmtClock(this.world.time));
    const cls = 'sf-log-line ' + (kind === 'info' ? '' : kind);
    if (l.kind !== cls) {
      l.kind = cls;
      l.node.className = cls;
    }
    l.node.style.display = 'flex';
    l.node.style.opacity = '1';
    l.lastOpacity = 1;
    // Restart the slide-in without a reflow-forcing class dance.
    l.node.classList.remove('in');
    void l.node.offsetWidth;
    l.node.classList.add('in');
    this.logRoot.prepend(l.node);
  }

  /** Roll the aggregated loss/kill counters into readable log lines. */
  private flushLosses(): void {
    for (let c = 0; c < SHIP_CLASS_COUNT; c++) {
      const n = this.losses[c];
      if (n <= 0) continue;
      this.losses[c] = 0;
      const sp = SHIP_SPECS[c as ShipClass];
      const big = sp.size >= HullSize.Frigate;
      this.pushLog(
        n === 1 ? sp.name + ' lost' : n + ' × ' + sp.tag + ' lost',
        big ? 'alert' : 'warn',
      );
    }
    for (let c = 0; c < SHIP_CLASS_COUNT; c++) {
      const n = this.kills[c];
      if (n <= 0) continue;
      this.kills[c] = 0;
      const sp = SHIP_SPECS[c as ShipClass];
      if (sp.size < HullSize.Frigate && n < 3) continue; // don't spam fighter kills
      this.pushLog(
        n === 1 ? 'hostile ' + sp.name + ' destroyed' : n + ' × hostile ' + sp.tag + ' destroyed',
        'info',
      );
    }
  }

  private updateLog(): void {
    for (let i = 0; i < this.logLines.length; i++) {
      const l = this.logLines[i];
      if (!l.used) continue;
      const age = this.now - l.born;
      let o: number;
      if (age <= LOG_HOLD) o = 1;
      else if (age >= LOG_HOLD + LOG_FADE) o = 0;
      else o = 1 - (age - LOG_HOLD) / LOG_FADE;
      if (Math.abs(o - l.lastOpacity) < 0.02) continue;
      l.lastOpacity = o;
      if (o <= 0) {
        l.used = false;
        l.node.style.display = 'none';
      } else {
        l.node.style.opacity = o.toFixed(2);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Input
  // -------------------------------------------------------------------------

  private selectSubgroup(cls: ShipClass): void {
    const ids: number[] = [];
    const sel = this.world.selection;
    for (let i = 0; i < sel.length; i++) {
      const s = this.world.ship(sel[i]);
      if (s && s.cls === cls) ids.push(s.id);
    }
    if (ids.length) this.opts.onCommand('select', ids);
  }

  private focusSubgroup(cls: ShipClass): void {
    const ids: number[] = [];
    const sel = this.world.selection;
    for (let i = 0; i < sel.length; i++) {
      const s = this.world.ship(sel[i]);
      if (s && s.cls === cls) ids.push(s.id);
    }
    if (ids.length) this.opts.onCommand('focus', ids);
  }

  private showTip(b: HTMLElement): void {
    const d = this.tips.get(b);
    if (!d) return;
    this.tipTitle.set(d.t);
    this.tipBody.set(d.b);
    // Layout read only happens on hover, never in the frame loop.
    const r = b.getBoundingClientRect();
    this.tip.style.left = '0px';
    this.tip.style.top = '0px';
    this.tip.style.visibility = 'hidden';
    this.tip.classList.add('on');
    const tw = this.tip.offsetWidth;
    const th = this.tip.offsetHeight;
    const x = Math.max(8, Math.min(this.vw - tw - 8, r.left + r.width * 0.5 - tw * 0.5));
    const y = Math.max(8, r.top - th - 10);
    this.tip.style.left = x.toFixed(0) + 'px';
    this.tip.style.top = y.toFixed(0) + 'px';
    this.tip.style.visibility = 'visible';
    this.tipOn = true;
  }

  private hideTip(): void {
    if (!this.tipOn) return;
    this.tipOn = false;
    this.tip.classList.remove('on');
  }

  // -------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------

  /** Drive the whole HUD. Call once per rendered frame, after the sim step. */
  update(world: World, camera: THREE.Camera, dt: number): void {
    this.world = world;
    this.now += dt;

    if (!this.booted) {
      this.booted = true;
      const boot = document.getElementById('boot');
      if (boot) boot.classList.add('done');
    }

    // The renderer refreshes these too, but the HUD may run before it.
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    const persp = camera as THREE.PerspectiveCamera;
    this.pxPerM = persp.isPerspectiveCamera
      ? this.vh / (2 * Math.tan((persp.fov * Math.PI) / 360))
      : this.vh * 0.5;

    this.updateTop(world, dt);
    this.updateSelection(world);
    this.updateCommands(world);

    this.lossT += dt;
    if (this.lossT >= LOSS_FLUSH) {
      this.lossT = 0;
      this.flushLosses();
    }
    this.updateLog();

    this.updateOverlay(world, camera, dt);
    this.updateAlerts(world, dt);
  }

  // -- top bar --------------------------------------------------------------

  private updateTop(world: World, dt: number): void {
    const f = world.factions[Team.Player];

    // Resource count-up. Proportional easing with a floor so the tail lands.
    if (this.resShown < 0) this.resShown = f.resources;
    const diff = f.resources - this.resShown;
    if (diff !== 0) {
      const step = Math.max(Math.abs(diff) * RES_EASE, RES_MIN_RATE) * dt;
      if (Math.abs(diff) <= step) this.resShown = f.resources;
      else this.resShown += Math.sign(diff) * step;
    }
    this.resTxt.set(fmtInt(this.resShown));

    // Delivery chips are coalesced so five collectors landing together read as
    // one number instead of five overlapping ghosts.
    if (this.resGainPending > 0) {
      this.resGainTimer -= dt;
      if (this.resGainTimer <= 0) {
        this.gainTxt.set('+' + fmtInt(this.resGainPending));
        this.resGainPending = 0;
        this.resGainTimer = 1.5;
        this.resGain.classList.remove('play');
        void this.resGain.offsetWidth;
        this.resGain.classList.add('play');
      }
    } else if (this.resGainTimer > 0) {
      this.resGainTimer -= dt;
    }

    // Supply.
    const cap = Math.max(1, f.supplyCap);
    const ratio = f.supply / cap;
    this.supplyTxt.set(Math.round(f.supply) + ' / ' + Math.round(f.supplyCap));
    this.supplyBar.set(ratio);
    this.supplyBar.state(ratio >= SUPPLY_FULL ? 'is-bad' : ratio >= SUPPLY_WARN ? 'is-warn' : '');
    const supplyCls = 'sf-cell sf-supply' + (ratio >= SUPPLY_FULL ? ' full' : ratio >= SUPPLY_WARN ? ' near' : '');
    if (this.supplyCell.className !== supplyCls) this.supplyCell.className = supplyCls;

    this.clockTxt.set(fmtClock(world.time));

    // Fleet strength — O(ship pool), so it runs on its own slow cadence.
    this.strengthT -= dt;
    if (this.strengthT <= 0) {
      this.strengthT = STRENGTH_PERIOD;
      let p = 0;
      let e = 0;
      const ships = world.ships;
      for (let i = 0; i < ships.count; i++) {
        const s = ships.items[i];
        if (!s.alive) continue;
        const sp = SHIP_SPECS[s.cls];
        const pool = sp.maxHp + sp.maxShield;
        const health = pool > 0 ? (s.hp + s.shield) / pool : 0;
        const v = shipValue(s.cls) * health;
        if (s.team === Team.Player) p += v;
        else if (s.team === Team.Enemy) e += v;
      }
      this.strPlayer = p;
      this.strEnemy = e;
    }
    const total = Math.max(1, this.strPlayer + this.strEnemy);
    this.strPlayerTxt.set(fmtCompact(this.strPlayer));
    this.strEnemyTxt.set(fmtCompact(this.strEnemy));
    this.strPlayerBar.set(this.strPlayer / total);
    this.strEnemyBar.set(this.strEnemy / total);
  }

  // -- selection panel ------------------------------------------------------

  private updateSelection(world: World): void {
    const sel = world.selection;
    const n = sel.length;

    if ((n > 0) !== this.selOn) {
      this.selOn = n > 0;
      this.selPanel.classList.toggle('on', this.selOn);
    }
    if (n === 0) {
      this.hideAllRows();
      if (this.soloOn) {
        this.soloOn = false;
        this.soloBox.classList.remove('on');
      }
      return;
    }

    this.selTitle.set('Selection');
    this.selCount.set(n + (n === 1 ? ' unit' : ' units'));

    // Single hull: show the detail block instead of a one-row list.
    if (n === 1) {
      const s = world.ship(sel[0]);
      if (s) {
        if (!this.soloOn) {
          this.soloOn = true;
          this.soloBox.classList.add('on');
        }
        const sp = SHIP_SPECS[s.cls];
        this.soloName.set(sp.name);
        this.soloOrder.set(ORDER_LABEL[s.order.kind] ?? s.order.kind);
        const hf = sp.maxHp > 0 ? s.hp / sp.maxHp : 0;
        this.soloHull.set(Math.round(hf * 100) + '%');
        this.soloHullBar.set(hf);
        this.soloHullBar.state(hf < 0.3 ? 'is-bad' : hf < 0.6 ? 'is-warn' : 'is-good');
        if (sp.maxShield > 0) {
          const sf = s.shield / sp.maxShield;
          this.soloShield.set(Math.round(sf * 100) + '%');
          this.soloShieldBar.set(sf);
        } else {
          this.soloShield.set('none');
          this.soloShieldBar.set(0);
        }
      }
    } else if (this.soloOn) {
      this.soloOn = false;
      this.soloBox.classList.remove('on');
    }

    // Aggregate by class. Linear in the selection; 200 hulls is a rounding
    // error next to a single draw call, so no throttling is needed.
    this.grpCount.fill(0);
    this.grpHp.fill(0);
    this.grpHpMax.fill(0);
    for (let i = 0; i < n; i++) {
      const s = world.ship(sel[i]);
      if (!s) continue;
      const sp = SHIP_SPECS[s.cls];
      this.grpCount[s.cls]++;
      this.grpHp[s.cls] += s.hp + s.shield;
      this.grpHpMax[s.cls] += sp.maxHp + sp.maxShield;
    }

    for (let i = 0; i < this.rows.length; i++) {
      const r = this.rows[i];
      const c = this.grpCount[r.cls];
      const show = c > 0 && n > 1;
      if (show !== r.shown) {
        r.shown = show;
        r.node.className = show ? 'sf-grp' : 'sf-grp hidden';
      }
      if (!show) continue;
      const sp = SHIP_SPECS[r.cls];
      r.name.set(sp.name);
      r.count.set(String(c));
      const max = this.grpHpMax[r.cls];
      const frac = max > 0 ? this.grpHp[r.cls] / max : 0;
      r.bar.set(frac);
      r.bar.state(frac < 0.3 ? 'is-bad' : frac < 0.6 ? 'is-warn' : 'is-good');
    }
  }

  private hideAllRows(): void {
    for (let i = 0; i < this.rows.length; i++) {
      const r = this.rows[i];
      if (!r.shown) continue;
      r.shown = false;
      r.node.className = 'sf-grp hidden';
    }
  }

  // -- command bar ----------------------------------------------------------

  private currentFormation(): Formation {
    const sel = this.world.selection;
    for (let i = 0; i < sel.length; i++) {
      const s = this.world.ship(sel[i]);
      if (!s || s.squad < 0) continue;
      const sq = this.world.squad(s.squad);
      if (sq) return sq.formation;
    }
    return Formation.None;
  }

  private currentStance(): Stance {
    const sel = this.world.selection;
    for (let i = 0; i < sel.length; i++) {
      const s = this.world.ship(sel[i]);
      if (s) return s.stance;
    }
    return Stance.Aggressive;
  }

  private updateCommands(world: World): void {
    const sel = world.selection;
    const n = sel.length;
    let canHarvest = false;
    let canDock = false;
    let canAttack = false;
    let canMove = n > 0;

    for (let i = 0; i < n; i++) {
      const s = world.ship(sel[i]);
      if (!s) continue;
      const sp = SHIP_SPECS[s.cls];
      if (sp.harvest) canHarvest = true;
      if (dockable(s.cls)) canDock = true;
      if (sp.weapons.length > 0) canAttack = true;
      if (canHarvest && canDock && canAttack) break;
    }

    this.setDisabled(0, !canMove);
    this.setDisabled(1, !canAttack);
    this.setDisabled(2, n === 0);
    this.setDisabled(3, !canHarvest);
    this.setDisabled(4, !canDock);

    const form = n > 0 ? this.currentFormation() : -1;
    if (form !== this.lastFormation) {
      this.lastFormation = form;
      for (let i = 0; i < this.formBtns.length; i++) {
        const b = this.formBtns[i];
        b.disabled = n === 0;
        b.classList.toggle('on', FORMATIONS[i].f === form);
      }
    } else if (n === 0 && !this.formBtns[0].disabled) {
      for (const b of this.formBtns) b.disabled = true;
    }

    const stance = n > 0 ? this.currentStance() : -1;
    if (stance !== this.lastStance) {
      this.lastStance = stance;
      for (let i = 0; i < this.stanceBtns.length; i++) {
        const b = this.stanceBtns[i];
        b.disabled = n === 0;
        b.classList.toggle('on', STANCES[i].s === stance);
      }
    } else if (n === 0 && !this.stanceBtns[0].disabled) {
      for (const b of this.stanceBtns) b.disabled = true;
    }
  }

  private setDisabled(i: number, off: boolean): void {
    const v = off ? 1 : 0;
    if (this.lastDisabled[i] === v) return;
    this.lastDisabled[i] = v;
    this.orderBtns[i].disabled = off;
    if (off) this.hideTip();
  }

  // -- worldspace overlay ---------------------------------------------------

  private updateOverlay(world: World, camera: THREE.Camera, dt: number): void {
    const w = this.vw;
    const h = this.vh;
    const sp = this.sp;

    let brk = 0;
    let ret = 0;
    let retN = 0;

    // 1. Selection brackets + attack reticles for whatever the selection is
    //    shooting at. Brackets first: they are the thing the player is
    //    tracking with their eyes.
    const sel = world.selection;
    for (let i = 0; i < sel.length && brk < MAX_BRACKETS; i++) {
      const s = world.ship(sel[i]);
      if (!s || s.dockedIn >= 0) continue;
      projectToScreen(camera, s.pos.x, s.pos.y, s.pos.z, w, h, sp);
      if (!sp.onScreen) continue;
      const spec = SHIP_SPECS[s.cls];
      const rpx = (spec.radius * this.pxPerM) / Math.max(1, sp.dist);
      const scale = Math.max(0.28, Math.min(3.2, (rpx * 2.5) / 64));
      const m = this.brackets[brk];
      const cls = 'sf-mark sf-brk' + (s.team === Team.Enemy ? ' enemy' : s.team === Team.Neutral ? ' neutral' : '');
      if (this.bracketCls[brk] !== cls) {
        this.bracketCls[brk] = cls;
        m.node.className = cls;
      }
      m.place(sp.x, sp.y, scale);
      brk++;

      // Collect distinct attack targets for reticles.
      if (s.order.kind === 'attack' && s.target >= 0 && retN < MAX_RETICLES) {
        let dup = false;
        for (let k = 0; k < retN; k++) if (this.retTargets[k] === s.target) { dup = true; break; }
        if (!dup) this.retTargets[retN++] = s.target;
      }
    }
    for (let i = brk; i < MAX_BRACKETS; i++) this.brackets[i].hide();

    for (let i = 0; i < retN && ret < MAX_RETICLES; i++) {
      const t = world.ship(this.retTargets[i]);
      if (!t) continue;
      projectToScreen(camera, t.pos.x, t.pos.y, t.pos.z, w, h, sp);
      if (!sp.onScreen) continue;
      const spec = SHIP_SPECS[t.cls];
      const rpx = (spec.radius * this.pxPerM) / Math.max(1, sp.dist);
      this.reticles[ret].place(sp.x, sp.y, Math.max(0.4, Math.min(3.4, (rpx * 3.2) / 72)));
      ret++;
    }
    for (let i = ret; i < MAX_RETICLES; i++) this.reticles[i].hide();

    // 2. Health / shield pips over anything that has taken damage. Scans the
    //    whole pool but touches the DOM only for on-screen, hurt hulls.
    let pip = 0;
    const ships = world.ships;
    for (let i = 0; i < ships.count && pip < MAX_PIPS; i++) {
      const s = ships.items[i];
      if (!s.alive || s.dockedIn >= 0) continue;
      const spec = SHIP_SPECS[s.cls];
      const hurtHull = s.hp < spec.maxHp * 0.995;
      const hurtShield = spec.maxShield > 0 && s.shield < spec.maxShield * 0.995;
      if (!hurtHull && !hurtShield) continue;
      // Float the pip above the hull by its own radius so it never sits on
      // top of the model.
      projectToScreen(camera, s.pos.x, s.pos.y + spec.radius * 1.5, s.pos.z, w, h, sp);
      if (!sp.onScreen) continue;
      // Cull hulls that are only a few pixels across — the pip would be the
      // only thing visible and the screen turns into a bar chart.
      const rpx = (spec.radius * this.pxPerM) / Math.max(1, sp.dist);
      if (rpx < 4) continue;
      this.writePip(pip, s, spec.maxHp, spec.maxShield);
      this.pips[pip].place(sp.x, sp.y, 1);
      pip++;
    }
    for (let i = pip; i < MAX_PIPS; i++) this.pips[i].hide();

    // 3. Off-screen combat arrows.
    let arrow = 0;
    for (let i = 0; i < MAX_HOTSPOTS; i++) {
      const hs = this.hotspots[i];
      if (hs.w <= 0) continue;
      hs.w = Math.max(0, hs.w - HOTSPOT_DECAY * dt);
      if (hs.w < HOTSPOT_SHOW || arrow >= MAX_ARROWS) continue;
      projectToScreen(camera, hs.x, hs.y, hs.z, w, h, sp);
      if (sp.onScreen) continue;
      // Push the NDC direction out to the viewport edge, keeping a margin so
      // the arrow never half-hangs off the screen.
      const mx = 0.94;
      let dx = sp.ndcX;
      let dy = sp.ndcY;
      const len = Math.hypot(dx, dy);
      if (len < 1e-4) continue;
      dx /= len;
      dy /= len;
      const tx = Math.abs(dx) > 1e-4 ? mx / Math.abs(dx) : 1e9;
      const ty = Math.abs(dy) > 1e-4 ? mx / Math.abs(dy) : 1e9;
      const t = Math.min(tx, ty);
      const ex = dx * t;
      const ey = dy * t;
      const px = (ex * 0.5 + 0.5) * w;
      const py = (-ey * 0.5 + 0.5) * h;
      const m = this.arrows[arrow];
      m.place(px, py, Math.max(0.7, Math.min(1.5, 0.7 + hs.w * 0.3)));
      // Screen y grows downward, so the angle is negated against NDC y.
      m.rotate(this.arrowHead[arrow], (Math.atan2(-dy, dx) * 180) / Math.PI);
      arrow++;
    }
    for (let i = arrow; i < MAX_ARROWS; i++) this.arrows[i].hide();
  }

  /** Write one pip's fills, skipping any bar whose width has not moved. */
  private writePip(i: number, s: Ship, maxHp: number, maxShield: number): void {
    const hf = maxHp > 0 ? Math.max(0, Math.min(1, s.hp / maxHp)) : 0;
    const w = Math.round(hf * 100);
    if (this.pipHullW[i] !== w) {
      this.pipHullW[i] = w;
      this.pipHull[i].style.width = w + '%';
    }
    const cls = 'sf-mark sf-pip' + (hf < 0.3 ? ' bad' : hf < 0.6 ? ' warn' : '');
    if (this.pipState[i] !== cls) {
      this.pipState[i] = cls;
      this.pips[i].node.className = cls;
    }
    // Pips are recycled between hulls, so the shield row's visibility has to
    // be tracked independently of its width — a shielded frigate reusing the
    // slot a fighter just vacated must get its row back.
    if (maxShield > 0) {
      const sw = Math.round(Math.max(0, Math.min(1, s.shield / maxShield)) * 100);
      if (this.pipShieldW[i] !== sw) {
        this.pipShieldW[i] = sw;
        this.pipShield[i].style.width = sw + '%';
      }
      if (this.pipShieldOn[i] !== 1) {
        this.pipShieldOn[i] = 1;
        this.pipShieldRow[i].style.display = '';
      }
    } else if (this.pipShieldOn[i] !== 0) {
      this.pipShieldOn[i] = 0;
      this.pipShieldRow[i].style.display = 'none';
    }
  }

  // -- alerts ---------------------------------------------------------------

  private updateAlerts(world: World, dt: number): void {
    const mid = world.motherships[Team.Player];
    const ms = mid >= 0 ? world.ship(mid) : undefined;

    if (ms) {
      this.sawMothership = true;
      const spec = SHIP_SPECS[ms.cls];
      const pool = ms.hp + ms.shield;
      if (this.lastMotherPool >= 0 && pool < this.lastMotherPool - 0.5) {
        // Scale the flash so a torpedo salvo reads harder than point defence
        // chip damage, but any hit at all is instantly visible.
        const frac = (this.lastMotherPool - pool) / Math.max(1, spec.maxHp * 0.01);
        this.flash = Math.min(1, this.flash + 0.12 + Math.min(0.6, frac * 0.35));
      }
      this.lastMotherPool = pool;

      const hf = ms.hp / spec.maxHp;
      const crit = hf < CRITICAL_HULL;
      if (crit !== this.alertOn) {
        this.alertOn = crit;
        this.alertBanner.classList.toggle('on', crit);
      }
      if (crit) this.alertTxt.set('Mothership hull critical — ' + Math.max(0, Math.round(hf * 100)) + '%');
    } else {
      // Only mourn a mothership we actually saw. Sandbox / turntable
      // scenarios start with an empty map and must not raise the banner.
      this.lastMotherPool = -1;
      const lost = this.sawMothership;
      if (lost !== this.alertOn) {
        this.alertOn = lost;
        this.alertBanner.classList.toggle('on', lost);
      }
      if (lost) this.alertTxt.set('Mothership lost');
    }

    // Exponential falloff: sharp attack, readable tail.
    this.flash *= Math.exp(-dt * 3.4);
    if (this.flash < 0.004) this.flash = 0;
    const o = Math.round(this.flash * 100) / 100;
    if (o !== this.lastFlashWritten) {
      this.lastFlashWritten = o;
      this.hitFlash.style.opacity = o === 0 ? '0' : o.toFixed(2);
    }
  }

  // -------------------------------------------------------------------------

  /** Detach every listener and remove this HUD's DOM. Sibling UI layers that
   *  share the root are left alone. Safe to call twice. */
  dispose(): void {
    for (const off of this.offs) off();
    this.offs.length = 0;
    window.removeEventListener('resize', this.onResize);
    for (const n of this.owned) if (n.parentNode === this.root) this.root.removeChild(n);
    this.owned.length = 0;
    this.rows.length = 0;
    this.brackets.length = 0;
    this.pips.length = 0;
    this.reticles.length = 0;
    this.arrows.length = 0;
    this.logLines.length = 0;
  }
}
