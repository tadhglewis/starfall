/**
 * THE MASTER HULL SHADER.
 *
 * Every ship, station and hull-like prop in Starfall is drawn with the single
 * material built here, so this file carries the entire "look" of the game. It
 * is a stock `MeshStandardMaterial` surgically extended through
 * `onBeforeCompile`, which means we inherit — for free and correctly — three's
 * PBR BRDF, image-based lighting, shadow mapping, fog, logarithmic depth and
 * tone mapping, and we only pay for the parts we actually author:
 *
 *   1. TRIPLANAR surface detail in LOCAL space at two scales (plate + rivet)
 *      blended by screen footprint, so a hull holds up in a hero close-up and
 *      does not sizzle into aliased noise at fleet zoom. Local space (not world)
 *      means the detail is welded to the hull and does not swim as it flies.
 *   2. Faction paint masked by `aMask.x`, with a noise-broken edge and wear
 *      along geometric creases, so team colour reads as sprayed paint rather
 *      than a decal.
 *   3. Window / drive emission from `aMask.y`, hashed per window cell so no two
 *      windows match and some are simply dark, plus a per-ship flicker.
 *   4. Progressive battle damage from `aDamage`: soot, stripped paint showing
 *      bare metal around the burn edge, and glowing rifts at high damage.
 *   5. A noise dissolve on `aFade` with a hot rim, used for spawn / despawn.
 *   6. A restrained fresnel selection rim on `aSelected`.
 *   7. Baked cavity occlusion `aAO` applied to BOTH diffuse and specular —
 *      occluding the specular is what actually sells crevices in vacuum light.
 *
 * PERFORMANCE NOTES
 *   - One shared uniforms object holds the animated values, so
 *     `updateHullMaterial` is O(1) no matter how many materials exist.
 *   - `customProgramCacheKey` is constant, so every hull material compiles to a
 *     single GPU program.
 *   - The expensive procedural noise is wrapped in instance-coherent branches
 *     (damage / dissolve / paint). Whole ships take the same side of those
 *     branches, so they cost nothing on real hardware, and an undamaged hull
 *     evaluates exactly one noise call per pixel.
 *   - Zero per-frame allocation: no closures are created per frame, no vectors
 *     are constructed, `updateHullMaterial` writes a single number.
 *
 * ASSUMPTIONS THE INTEGRATOR MUST KNOW
 *   - `aFade` is a DISSOLVE AMOUNT: 0 = solid, intact ship; 1 = fully dissolved
 *     (nothing rendered). The default value of an unset instanced attribute is
 *     0, so a ship that never touches the attribute renders normally.
 *   - Geometry MUST carry `aMask` (vec4) and `aAO` (float) per the geometry
 *     attribute contract. A missing `aAO` reads back as 0 and the hull will go
 *     black — that is the contract failing loudly rather than silently.
 *   - Instance matrices must be rigid (rotation + uniform scale, right-handed).
 *     The fragment shader rebuilds the object->view rotation from two basis
 *     vectors plus a cross product, which is exact for rigid transforms and
 *     wrong for mirrored ones.
 *   - Shadow / depth passes need `mesh.customDepthMaterial = createHullDepthMaterial()`
 *     for the dissolve to be reflected in shadows.
 */

import * as THREE from 'three';
import { GLSL_NOISE, GLSL_UTIL, type HullTextureSet } from '../core/contracts';
import { CONFIG } from '../core/config';
import { HULL } from '../core/palette';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/**
 * Ratio between the fine (rivet / weld) tile and the coarse (plate) tile.
 * 0.16 means the fine layer repeats ~6x more often than the plate layer, which
 * is roughly the ratio between a hull plate and the fasteners holding it on.
 */
const FINE_TILE_RATIO = 0.16;

/** Base PBR values before per-pixel modulation. Painted metal, lightly worn. */
const BASE_ROUGHNESS = 0.46;
const BASE_METALNESS = 0.34;

/** Metres between window cells in the emissive hash grid. */
const WINDOW_CELL = 1.55;

/** Env fill colour used when there is genuinely no IBL in the scene. */
const FILL_COLOR = new THREE.Color(CONFIG.fillColour).convertSRGBToLinear();

// ---------------------------------------------------------------------------
// Shared, animated uniforms
// ---------------------------------------------------------------------------

/**
 * The ONE mutable uniform every hull material references by identity. Because
 * each compiled shader stores the same object, writing `.value` once updates
 * every hull in the scene — that is why `updateHullMaterial` is O(1).
 */
const SHARED_TIME: { value: number } = { value: 0 };

// ---------------------------------------------------------------------------
// GLSL — vertex
// ---------------------------------------------------------------------------

/**
 * Declarations shared by the hull vertex shader. Instanced attributes follow
 * INSTANCE_ATTRS exactly; per-vertex attributes follow the geometry contract.
 *
 * Varying budget (8 slots) is deliberately tight so we stay well inside the
 * guaranteed WebGL2 limit once three's own varyings (view position, normal,
 * shadow coords, fog depth) are added.
 */
const SF_VERT_PARS = /* glsl */ `
// --- per instance (INSTANCE_ATTRS) ---
attribute vec3  aTeamPrimary;
attribute vec3  aTeamSecondary;
attribute float aDamage;
attribute float aSeed;
attribute float aFade;
attribute float aSelected;
// --- per vertex (GEOMETRY ATTRIBUTE CONTRACT) ---
attribute vec4  aMask;
attribute float aAO;

varying vec3 vSfLocal;    // local-space position, metres — triplanar domain
varying vec3 vSfNormalL;  // local-space normal — triplanar blend weights
varying vec3 vSfTanX;     // object +X axis expressed in view space
varying vec3 vSfTanY;     // object +Y axis expressed in view space
varying vec4 vSfMask;     // aMask passthrough
varying vec4 vSfTeamA;    // rgb = team primary, a = baked cavity AO
varying vec3 vSfTeamB;    // team secondary
varying vec4 vSfInst;     // x = damage, y = seed, z = fade, w = selected
`;

/** Captures the local-space surface frame. Injected after `<begin_vertex>`. */
const SF_VERT_LOCAL = /* glsl */ `
  vSfLocal  = transformed;
  vSfMask   = aMask;
  vSfTeamA  = vec4(aTeamPrimary, aAO);
  vSfTeamB  = aTeamSecondary;
  vSfInst   = vec4(aDamage, aSeed, aFade, aSelected);
`;

/**
 * Builds the object->view rotation columns. three's `<defaultnormal_vertex>`
 * has already folded the instance matrix into `transformedNormal`; we redo the
 * same chain on the basis vectors so the fragment shader can rotate a
 * triplanar object-space normal into view space without a full mat3 varying.
 * The third column is recovered with a cross product (valid because the
 * transform is rigid and right-handed).
 */
const SF_VERT_BASIS = /* glsl */ `
  mat3 sfObjRot = mat3(1.0);
  #ifdef USE_INSTANCING
    mat3 sfIm = mat3(instanceMatrix);
    // strip uniform scale so the basis stays orthonormal
    sfIm[0] = normalize(sfIm[0]); sfIm[1] = normalize(sfIm[1]); sfIm[2] = normalize(sfIm[2]);
    sfObjRot = sfIm;
  #endif
  vSfTanX = normalize(normalMatrix * (sfObjRot * vec3(1.0, 0.0, 0.0)));
  vSfTanY = normalize(normalMatrix * (sfObjRot * vec3(0.0, 1.0, 0.0)));
`;

// ---------------------------------------------------------------------------
// GLSL — fragment
// ---------------------------------------------------------------------------

/** Uniform + varying declarations, noise library and triplanar helpers. */
const SF_FRAG_PARS = /* glsl */ `
uniform float     uSfTime;
uniform sampler2D uSfDetail;    // r panel line, g plate value, b grime, a rivets
uniform sampler2D uSfNormalTex; // tangent-space micro normal
uniform sampler2D uSfSurface;   // r roughness, g metalness mod, b edge wear, a decal
uniform float     uSfTile;      // metres per tile, coarse plate layer
uniform float     uSfFineTile;  // metres per tile, fine rivet layer
uniform vec3      uSfHullDark;  // recessed panel / greeble graphite
uniform vec3      uSfHullMetal; // bare metal under chipped paint
uniform vec3      uSfGlass;     // unlit window glass
uniform vec3      uSfWindow;    // interior window glow
uniform vec3      uSfFill;      // fake nebula fill when the scene has no IBL
uniform float     uSfWindowCell;

varying vec3 vSfLocal;
varying vec3 vSfNormalL;
varying vec3 vSfTanX;
varying vec3 vSfTanY;
varying vec4 vSfMask;
varying vec4 vSfTeamA;
varying vec3 vSfTeamB;
varying vec4 vSfInst;

${GLSL_NOISE}
${GLSL_UTIL}

// --- state produced by sfShadeHull(), consumed by the later chunk hooks ------
vec3  sfAlbedo;
vec3  sfEmissive;
float sfRough;
float sfMetal;
float sfAO;
float sfDissolveRim;
// triplanar state, computed once and reused by the colour and normal passes
vec3  sfW;        // blend weights
vec2  sfUxC, sfUyC, sfUzC;  // coarse (plate) uv set
vec2  sfUxF, sfUyF, sfUzF;  // fine (rivet) uv set
float sfFine;     // 0..1 how much of the fine layer survives at this distance
float sfCoarse;   // 0..1 same, for the plate layer (kills shimmer at extremes)

/** Triplanar fetch: three projections blended by the sharpened normal weights. */
vec4 sfTri(sampler2D t, vec2 ux, vec2 uy, vec2 uz){
  return texture2D(t, ux) * sfW.x + texture2D(t, uy) * sfW.y + texture2D(t, uz) * sfW.z;
}

/**
 * Triplanar normal mapping, whiteout blend (Golus), evaluated at both scales.
 * Each projection's tangent normal is folded into the interpolated surface
 * normal in that projection's plane, then the three results are swizzled back
 * to object space and blended. Returns an OBJECT-space normal.
 */
vec3 sfTriNormal(vec3 n, float kC, float kF){
  vec3 nx = texture2D(uSfNormalTex, sfUxC).xyz * 2.0 - 1.0;
  vec3 ny = texture2D(uSfNormalTex, sfUyC).xyz * 2.0 - 1.0;
  vec3 nz = texture2D(uSfNormalTex, sfUzC).xyz * 2.0 - 1.0;
  nx.xy *= kC; ny.xy *= kC; nz.xy *= kC;
  // fine layer only contributes tangent slope; its z is irrelevant after blend
  nx.xy += (texture2D(uSfNormalTex, sfUxF).xy * 2.0 - 1.0) * kF;
  ny.xy += (texture2D(uSfNormalTex, sfUyF).xy * 2.0 - 1.0) * kF;
  nz.xy += (texture2D(uSfNormalTex, sfUzF).xy * 2.0 - 1.0) * kF;
  // whiteout blend: add the base normal inside each projection plane
  nx = vec3(nx.xy + n.zy, abs(nx.z) * n.x);
  ny = vec3(ny.xy + n.xz, abs(ny.z) * n.y);
  nz = vec3(nz.xy + n.xy, abs(nz.z) * n.z);
  return normalize(nx.zyx * sfW.x + ny.xzy * sfW.y + nz.xyz * sfW.z);
}

/** Horizon-aware specular occlusion (Frostbite-style) so cavities kill highlights. */
float sfSpecOcclusion(float dotNV, float ao, float rough){
  return clamp(pow(dotNV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

/**
 * The whole hull surface, evaluated once per fragment. Writes the sf* globals
 * rather than returning, because three's chunk order forces us to hand the
 * results to four different injection points.
 */
void sfShadeHull(){
  vec3  p    = vSfLocal;
  vec3  n    = normalize(vSfNormalL);
  float dmg  = vSfInst.x;
  float seed = vSfInst.y;

  // -- triplanar setup ------------------------------------------------------
  // Power the weights up hard so the cross-fade band between projections is a
  // few degrees wide; a soft blend reads as blurry mush on hard-surface hulls.
  vec3 w = abs(n);
  w = pow(w, vec3(6.0));
  sfW = w / max(w.x + w.y + w.z, 1e-4);

  // Mirror the uv on the sign of the axis so detail does not visibly mirror
  // across the ship's symmetry plane.
  vec3 s = sign(n) + vec3(1e-6);
  vec3 pc = p / uSfTile;
  vec3 pf = p / uSfFineTile;
  sfUxC = vec2(pc.z * s.x, pc.y);
  sfUyC = vec2(pc.x * s.y, pc.z);
  sfUzC = vec2(pc.x * -s.z, pc.y);
  sfUxF = vec2(pf.z * s.x, pf.y);
  sfUyF = vec2(pf.x * s.y, pf.z);
  sfUzF = vec2(pf.x * -s.z, pf.y);

  // Screen footprint in LOCAL metres: how much hull one pixel covers. This is a
  // cheap, correct mip-level proxy and it is what lets us fade the fine layer
  // out exactly when it would start to alias instead of at an arbitrary range.
  float foot = max(max(fwidth(p.x), fwidth(p.y)), fwidth(p.z));
  sfFine   = 1.0 - smoothstep(uSfFineTile * 0.18, uSfFineTile * 0.85, foot);
  sfCoarse = 1.0 - smoothstep(uSfTile * 0.30, uSfTile * 1.40, foot) * 0.85;

  // -- surface sampling -----------------------------------------------------
  vec4 dC = sfTri(uSfDetail,  sfUxC, sfUyC, sfUzC);
  vec4 sC = sfTri(uSfSurface, sfUxC, sfUyC, sfUzC);
  vec4 dF = sfTri(uSfDetail,  sfUxF, sfUyF, sfUzF);

  float panel = max(dC.r, dF.r * sfFine * 0.55);            // recessed seams
  float plate = mix(dC.g, dC.g * (0.86 + 0.28 * dF.g), sfFine); // plate value break-up
  float grime = dC.b;
  float rivet = mix(dC.a, max(dC.a, dF.a), sfFine);

  // Curvature from the screen-space rate of change of the interpolated normal,
  // normalised by the footprint so it is a real 1/metres curvature and does not
  // drift with distance. Creases and rims come out at 1, flat plate at 0.
  float curv = clamp(length(fwidth(n)) / max(foot, 1e-5) * 0.16, 0.0, 1.0);

  // -- base hull ------------------------------------------------------------
  vec3 base = diffuse;
  base *= mix(0.80, 1.13, plate);                  // plate-to-plate value shift
  base = mix(base, uSfHullDark, panel * 0.62);     // panel lines read as dark seams
  base = mix(base, base * 0.68, grime * 0.55);     // soot and streaking
  base *= mix(1.0, 1.06, rivet * 0.5);             // fastener heads catch light

  // -- team paint -----------------------------------------------------------
  // The edge is broken by the plate/grime fields (so paint follows the plating,
  // which is how a real hull is masked off) plus one octave of large-scale
  // noise for overspray drift, then worn away along geometric edges.
  float maskRaw = vSfMask.x;
  float wear = clamp(sC.b * 1.20 + curv * 0.95 - 0.14, 0.0, 1.0);
  float paint = 0.0;
  vec3  teamCol = vSfTeamA.rgb;
  if (maskRaw > 0.02) {
    float jitter = (plate - 0.5) * 0.34 + (grime - 0.5) * 0.22
                 + (sf_noise(p * 0.17 + seed * 41.0) - 0.5) * 0.44;
    paint = smoothstep(0.30, 0.58, maskRaw + jitter);
    // Two-tone: trim colour on the shoulder of the mask, identity colour in the
    // core of the stripe. Gives every hull a free secondary accent.
    teamCol = mix(vSfTeamB, vSfTeamA.rgb, smoothstep(0.42, 0.84, maskRaw));
    paint *= 1.0 - wear * 0.88;
    base = mix(base, teamCol * mix(0.86, 1.06, plate), paint);
  }
  // bare metal where any paint (team or factory bone) has been rubbed through
  float bare = wear * (0.30 + 0.70 * maskRaw);
  base = mix(base, uSfHullMetal, bare * 0.72);

  // -- battle damage --------------------------------------------------------
  // Instance-coherent branch: entire ships take the same path, so the noise is
  // free for the 90% of the fleet that is undamaged.
  float core = 0.0;
  float burnRim = 0.0;
  vec3 hotEmissive = vec3(0.0);
  if (dmg > 0.004) {
    // Two absolute frequencies so scorch reads at fighter scale (~1 m blobs) and
    // at capital scale (~9 m blobs) without knowing the hull size.
    float field = sf_fbm(p * 0.105 + seed * 91.0, 2, 2.3, 0.5) * 0.6
                + sf_fbm(p * 0.85  + seed * 17.0, 2, 2.1, 0.5) * 0.4;
    field = field * 0.86 + grime * 0.14;                    // grime seeds the burn
    float thr  = mix(1.06, 0.17, dmg);
    float burn = smoothstep(thr - 0.07, thr + 0.07, field);
    core = smoothstep(thr + 0.09, thr + 0.28, field);
    burnRim = clamp(burn - core, 0.0, 1.0);

    base = mix(base, uSfHullMetal * 1.18, burnRim * 0.80);     // paint boiled off
    base = mix(base, vec3(0.020, 0.017, 0.015), core * 0.92);  // soot

    // Hot rifts only once the plate has actually failed.
    float hotAmt = smoothstep(0.50, 1.0, dmg);
    if (hotAmt > 0.001) {
      float rift = sf_ridge(p * 0.55 + seed * 13.0, 3);
      float cracks = smoothstep(0.78, 0.96, rift) * core * hotAmt;
      float pulse = 0.72 + 0.28 * sin(uSfTime * (1.6 + seed * 2.4) + p.z * 0.30);
      hotEmissive = sf_blackbody(0.05 + 0.09 * pulse) * (cracks * 7.5 * pulse);
    }
  }

  // -- windows and drive glow ----------------------------------------------
  float em = vSfMask.y;
  vec3 emis = vec3(0.0);
  float winMask = 0.0;
  if (em > 0.02) {
    float drive = smoothstep(0.70, 0.95, em);          // engine bells, big vents
    float win   = smoothstep(0.10, 0.52, em) * (1.0 - drive);

    // Per-window hash: quantise local space into cells, hash the cell id with
    // the ship seed. Two hashes give "is it lit" and "how bright", so no two
    // windows match and roughly a quarter of them are dead.
    vec3 cell = floor(p / uSfWindowCell);
    float h  = sf_hash11(dot(cell, vec3(1.0, 113.0, 271.0)) + seed * 311.0);
    float h2 = sf_hash11(h * 97.3 + 4.1);
    float lit = step(0.26, h);
    float winI = mix(0.28, 1.40, h2);
    // mullions: darken the cell borders so the panel reads as separate panes
    vec3 fc = abs(fract(p / uSfWindowCell + 0.5) - 0.5);
    float pane = 1.0 - smoothstep(0.34, 0.48, max(max(fc.x, fc.y), fc.z));
    // slow per-window breathing plus a rare blink from a time-bucket hash
    float fl = 0.90 + 0.10 * sin(uSfTime * (0.55 + h2 * 2.3) + h * 43.0);
    fl *= mix(1.0, 0.32, step(0.965, sf_hash11(floor(uSfTime * 2.0) * 0.371 + h * 57.0)));

    winMask = win * pane;
    float shipFl = 0.94 + 0.06 * sin(uSfTime * (3.0 + seed * 5.0) + seed * 60.0);
    vec3 winCol   = mix(uSfWindow, vSfTeamB, 0.42);
    vec3 driveCol = mix(vSfTeamB, vec3(0.92, 0.97, 1.0), 0.34);

    emis = winCol * (winMask * lit * winI * fl * 2.4)
         + driveCol * (drive * shipFl * 6.5);
    emis *= 1.0 - core * 0.88;                       // burnt-out sections go dark
    // unlit glass is near-black, and that contrast is what makes lit windows pop
    base = mix(base, uSfGlass, win * pane * 0.80);
  }
  sfEmissive = emis + hotEmissive;

  // -- PBR response ---------------------------------------------------------
  float rough = clamp(roughness + (sC.r - 0.5) * 0.55 + vSfMask.w * 0.32, 0.05, 1.0);
  rough = mix(rough, rough * 0.84, paint * 0.6);      // fresh paint is smoother
  rough = mix(rough, 1.0, grime * 0.16);
  rough = mix(rough, 0.30, burnRim * 0.5);            // heat-polished bare metal
  rough = mix(rough, 0.94, core * 0.9);               // soot is dead matte
  rough = mix(rough, 0.10, winMask * 0.85);           // glass

  float metal = clamp(metalness + vSfMask.z * 0.5 + (sC.g - 0.5) * 0.40, 0.0, 1.0);
  metal = mix(metal, 0.04, paint * 0.85);             // paint is a dielectric coat
  metal = mix(metal, 0.95, max(bare, burnRim) * 0.80);
  metal = mix(metal, 0.0, core * 0.70);
  metal = mix(metal, 0.0, winMask * 0.85);

  // -- cavity ---------------------------------------------------------------
  float ao = clamp(vSfTeamA.w, 0.0, 1.0);
  ao *= mix(1.0, 0.52, panel * 0.85);                 // seams occlude themselves
  ao *= mix(1.0, 0.82, grime * 0.45);
  sfAO = ao;
  base *= mix(1.0, ao, 0.85);

  sfAlbedo = max(base, vec3(0.0));
  sfRough  = rough;
  sfMetal  = metal;
}
`;

/**
 * Dissolve clip. Runs before anything else in `main` so discarded pixels cost
 * almost nothing, and is skipped entirely on ships that are not fading.
 */
const SF_FRAG_DISSOLVE = /* glsl */ `
  sfDissolveRim = 0.0;
  if (vSfInst.z > 0.002) {
    float d = sf_fbm(vSfLocal * 0.42 + vSfInst.y * 53.0, 2, 2.2, 0.55) * 0.72
            + sf_noise(vSfLocal * 2.6 + vSfInst.y * 7.0) * 0.28;
    // threshold overshoots 1.0 so aFade == 1 removes the hull completely
    float thr = vSfInst.z * 1.20;
    if (d < thr) discard;
    // Narrow band: the burning edge must stay a thin filigree line, otherwise
    // the whole hull just glows white as it fades.
    sfDissolveRim = (1.0 - smoothstep(0.0, 0.055, d - thr))
                  * smoothstep(0.0, 0.05, vSfInst.z);
  }
`;

// ---------------------------------------------------------------------------
// Chunk surgery helper
// ---------------------------------------------------------------------------

/**
 * Replace a three shader chunk include, warning loudly (once) if three has
 * renamed it — a silently missing injection would show up as a mystery visual
 * regression on the next engine bump.
 */
const warned = new Set<string>();
function inject(src: string, token: string, code: string): string {
  if (src.indexOf(token) === -1) {
    if (!warned.has(token)) {
      warned.add(token);
      console.warn('[hullMaterial] shader chunk not found, look changed:', token);
    }
    return src;
  }
  return src.replace(token, code);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** Everything the hull shader needs from the rest of the render layer. */
export interface HullMaterialOpts {
  /** The single procedurally baked hull texture set, shared by every ship. */
  textures: HullTextureSet;
  /** PMREM environment for IBL. Null is handled with a cheap analytic fill. */
  envMap?: THREE.Texture | null;
}

/**
 * Build the master hull material.
 *
 * Returns a real `MeshStandardMaterial`, so it participates in shadows,
 * envmaps, fog and tone mapping exactly like any stock three material, and can
 * be assigned straight onto an `InstancedMesh`.
 *
 * WHY a factory rather than a singleton: different environments (system A vs
 * system B envmap) and different texture sets can coexist, while the animated
 * uniform stays shared so ticking is still O(1).
 */
export function createHullMaterial(opts: HullMaterialOpts): THREE.MeshStandardMaterial {
  const tex = opts.textures;

  const mat = new THREE.MeshStandardMaterial({
    color: HULL.base,
    roughness: BASE_ROUGHNESS,
    metalness: BASE_METALNESS,
    envMap: opts.envMap ?? null,
    envMapIntensity: 1.0,
    // Dithering hides banding in the huge smooth falloffs on capital ship flanks.
    dithering: true,
  });

  // Per-material uniform bag. Only `uSfTime` is shared by identity; the rest are
  // constants for the lifetime of the material, so nothing here is per-frame.
  const uniforms: Record<string, THREE.IUniform> = {
    uSfTime: SHARED_TIME,
    uSfDetail: { value: tex.detail },
    uSfNormalTex: { value: tex.normal },
    uSfSurface: { value: tex.surface },
    uSfTile: { value: tex.tileMetres },
    uSfFineTile: { value: tex.tileMetres * FINE_TILE_RATIO },
    uSfHullDark: { value: HULL.dark },
    uSfHullMetal: { value: HULL.metal },
    uSfGlass: { value: HULL.glass },
    uSfWindow: { value: HULL.windowGlow },
    uSfFill: { value: FILL_COLOR },
    uSfWindowCell: { value: WINDOW_CELL },
  };

  mat.onBeforeCompile = (shader) => {
    for (const k in uniforms) shader.uniforms[k] = uniforms[k];

    // ---- vertex ----------------------------------------------------------
    let v = shader.vertexShader;
    v = inject(v, '#include <common>', '#include <common>\n' + SF_VERT_PARS);
    v = inject(
      v,
      '#include <beginnormal_vertex>',
      '#include <beginnormal_vertex>\n  vSfNormalL = objectNormal;',
    );
    v = inject(
      v,
      '#include <defaultnormal_vertex>',
      '#include <defaultnormal_vertex>\n' + SF_VERT_BASIS,
    );
    v = inject(v, '#include <begin_vertex>', '#include <begin_vertex>\n' + SF_VERT_LOCAL);
    shader.vertexShader = v;

    // ---- fragment --------------------------------------------------------
    let f = shader.fragmentShader;
    f = inject(f, '#include <common>', '#include <common>\n' + SF_FRAG_PARS);

    // dissolve first: cheapest possible reject
    f = inject(
      f,
      '#include <clipping_planes_fragment>',
      '#include <clipping_planes_fragment>\n' + SF_FRAG_DISSOLVE,
    );

    // the whole surface is evaluated in place of the (unused) base colour map
    f = inject(
      f,
      '#include <map_fragment>',
      /* glsl */ `
  sfShadeHull();
  diffuseColor.rgb = sfAlbedo;
`,
    );

    f = inject(
      f,
      '#include <roughnessmap_fragment>',
      /* glsl */ `
  float roughnessFactor = sfRough;
`,
    );

    f = inject(
      f,
      '#include <metalnessmap_fragment>',
      /* glsl */ `
  float metalnessFactor = sfMetal;
`,
    );

    // Triplanar micro-normal. `faceDirection` comes from <normal_fragment_begin>
    // and keeps double-sided geometry lighting correctly.
    f = inject(
      f,
      '#include <normal_fragment_maps>',
      /* glsl */ `
#include <normal_fragment_maps>
  {
    // Fine slope is faded by footprint so rivets dissolve into the plate value
    // instead of turning into specular sparkle at fleet range.
    vec3 sfObjN = sfTriNormal(normalize(vSfNormalL), 0.85 * sfCoarse, 0.75 * sfFine);
    vec3 tX = normalize(vSfTanX);
    vec3 tY = normalize(vSfTanY);
    vec3 tZ = cross(tX, tY);            // exact for a rigid right-handed basis
    normal = normalize(tX * sfObjN.x + tY * sfObjN.y + tZ * sfObjN.z) * faceDirection;
  }
`,
    );

    // Emission: hull glow + hot damage + dissolve rim + selection fresnel.
    f = inject(
      f,
      '#include <emissivemap_fragment>',
      /* glsl */ `
#include <emissivemap_fragment>
  totalEmissiveRadiance += sfEmissive;
  {
    float sfNV = clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0);
    // dissolve boundary: cherry red at the outside of the band running up to
    // white hot at the cut itself, so the edge reads as material burning away
    float sfBurn = sfDissolveRim * sfDissolveRim;
    totalEmissiveRadiance += sf_blackbody(0.14 + 0.55 * sfBurn) * (sfBurn * 5.0);
    // selection: a thin rim in faction colour, lifted toward white so it reads
    // on dark hulls without turning into a neon outline
    float sfFres = pow(1.0 - sfNV, 3.0);
    totalEmissiveRadiance += mix(vSfTeamA.rgb, vec3(1.0), 0.22) * (sfFres * vSfInst.w * 0.85);
  }
`,
    );

    // Cavity occlusion applied to every lighting term, plus the no-IBL fallback.
    f = inject(
      f,
      '#include <aomap_fragment>',
      /* glsl */ `
#include <aomap_fragment>
  {
    float sfNV = clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0);
    reflectedLight.indirectDiffuse  *= sfAO;
    reflectedLight.indirectSpecular *= sfSpecOcclusion(sfNV, sfAO, roughnessFactor);
    // Direct specular is only partly occluded: a crevice still catches the key
    // light, it just cannot see the whole hemisphere.
    reflectedLight.directSpecular   *= mix(1.0, sfAO, 0.55);
    #ifndef USE_ENVMAP
      // No IBL in the scene: fake the nebula bounce with a grazing-angle fill so
      // shadowed flanks are lifted and read as volume instead of black cutouts.
      float sfRim = pow(1.0 - sfNV, 4.0);
      reflectedLight.indirectSpecular += uSfFill * (sfRim * (1.0 - roughnessFactor) * 0.55) * sfAO;
      reflectedLight.indirectDiffuse  += uSfFill * (0.16 * sfAO) * diffuseColor.rgb;
    #endif
  }
`,
    );

    shader.fragmentShader = f;
  };

  // Constant key: every hull material compiles to exactly one GPU program.
  mat.customProgramCacheKey = () => 'starfall-hull-v1';

  return mat;
}

/**
 * Tick the shared animated uniform. Call once per frame with seconds since
 * start; O(1) regardless of how many hull materials or ships exist.
 */
export function updateHullMaterial(time: number): void {
  SHARED_TIME.value = time;
}

/**
 * Matching depth material.
 *
 * Assign it as `mesh.customDepthMaterial` (and `customDistanceMaterial` if the
 * scene ever uses point-light shadows) so that instanced hulls cast shadows and
 * so that a dissolving ship's shadow dissolves with it instead of hanging in
 * space as a solid silhouette.
 */
export function createHullDepthMaterial(): THREE.MeshDepthMaterial {
  const mat = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });

  mat.onBeforeCompile = (shader) => {
    let v = shader.vertexShader;
    v = inject(
      v,
      '#include <common>',
      /* glsl */ `
#include <common>
attribute float aFade;
attribute float aSeed;
varying vec3 vSfLocal;
varying vec2 vSfFade;   // x = dissolve amount, y = seed
`,
    );
    v = inject(
      v,
      '#include <begin_vertex>',
      /* glsl */ `
#include <begin_vertex>
  vSfLocal = transformed;
  vSfFade  = vec2(aFade, aSeed);
`,
    );
    shader.vertexShader = v;

    let f = shader.fragmentShader;
    f = inject(
      f,
      '#include <common>',
      '#include <common>\nvarying vec3 vSfLocal;\nvarying vec2 vSfFade;\n' + GLSL_NOISE,
    );
    // Must match SF_FRAG_DISSOLVE exactly or shadows will disagree with the hull.
    f = inject(
      f,
      '#include <clipping_planes_fragment>',
      /* glsl */ `
#include <clipping_planes_fragment>
  if (vSfFade.x > 0.002) {
    float d = sf_fbm(vSfLocal * 0.42 + vSfFade.y * 53.0, 2, 2.2, 0.55) * 0.72
            + sf_noise(vSfLocal * 2.6 + vSfFade.y * 7.0) * 0.28;
    if (d < vSfFade.x * 1.20) discard;
  }
`,
    );
    shader.fragmentShader = f;
  };

  mat.customProgramCacheKey = () => 'starfall-hull-depth-v1';

  return mat;
}
