/**
 * Global tuning constants. One place to change scale, pacing and limits.
 */

export const CONFIG = {
  /** Fixed simulation step, seconds. */
  simStep: 1 / 60,
  /** Max sim steps run per frame before we drop time (avoids death spirals). */
  maxCatchupSteps: 4,

  /** Battlespace radius in metres. Ships are clamped inside this. */
  mapRadius: 46000,
  /** Soft vertical band — the sim is fully 3D but content clusters near y = 0. */
  mapHeight: 9000,

  // --- camera ---
  camNear: 1,
  camFar: 4.0e7,
  camFov: 45,
  /** Orbit distance limits, metres. */
  camDistMin: 90,
  camDistMax: 34000,

  // --- entity budgets ---
  maxShips: 1600,
  maxProjectiles: 6000,
  maxBeams: 256,
  maxAsteroids: 900,

  // --- economy ---
  startResources: 2600,
  supplyCapBase: 60,
  supplyPerCarrier: 20,

  // --- combat feel ---
  autoAcquireRange: 2400,
  /** Extra spacing multiplier so ships do not intersect while formed up. */
  separationPad: 1.9,

  // --- rendering ---
  bloomThreshold: 0.72,
  bloomStrength: 0.62,
  bloomRadius: 0.55,
  exposure: 1.06,

  /**
   * LOD switch distances expressed as multiples of the ship's bounding radius.
   * lod0 (hero) below [0], lod1 below [1], lod2 below [2], billboard beyond.
   */
  lodSwitch: [26, 70, 190] as [number, number, number],

  /** Direction TO the sun (normalised at load). */
  sunDir: [-0.42, 0.26, 0.87] as [number, number, number],
  sunColour: 0xfff1d8,
  sunIntensity: 4.4,
  /** Cool bounce fill from the nebula. */
  fillColour: 0x2b4a72,
  fillIntensity: 0.55,
  ambientColour: 0x141d2e,
  ambientIntensity: 0.35,
};

export type Config = typeof CONFIG;
