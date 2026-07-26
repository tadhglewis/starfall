/**
 * BACKDROP — the deep-space environment.
 *
 * This is 60% of every screenshot. It owns five layers, drawn back to front:
 *
 *   1. SKY        a camera-locked inverted sphere carrying an all-procedural
 *                 nebula (domain-warped fbm, three colour strata, dust lanes,
 *                 a galactic band and a distant galaxy disc) plus the primary
 *                 star with corona and anamorphic flare.
 *   2. STARS      one Points draw with tens of thousands of blackbody-coloured
 *                 stars, a realistic magnitude distribution and a dense band
 *                 along the galactic plane.
 *   3. SHEETS     (quality.volumetrics) enormous additive nebula cards sitting
 *                 inside the play space so ships fly THROUGH nebula.
 *   4. MOTES      2-9k camera-relative dust particles that wrap around the
 *                 camera in a moving box. Cheapest, strongest motion cue we own.
 *   5. ENVMAP     the sky is baked to a cube render target once at startup and
 *                 run through PMREMGenerator, so hull shadows are lifted by
 *                 nebula-coloured ambient instead of dying to black.
 *
 * WHY THE CUBE BAKE: the nebula shader costs ~45 noise evaluations per pixel.
 * Paying that per frame over a full screen is unaffordable, and we need the sky
 * in a cube map for IBL anyway. So the expensive low-frequency nebula is
 * rasterised once into a half-float cube (RGB = radiance, A = cloud density) and
 * the runtime sky shader just samples it and re-adds cheap high-frequency
 * filaments modulated by that density — so zooming never reveals cube texels.
 * The sun disc/corona/flare is drawn analytically at runtime (a cube texel is
 * far coarser than the solar disc) and only a soft version is baked for IBL.
 *
 * Everything procedural is deterministic through the injected Rng. The update
 * loop allocates nothing: the wrap/parallax maths for the dust field lives in
 * the vertex shader, so per frame we only push a handful of uniforms.
 */

import * as THREE from 'three';
import { CONFIG } from '../core/config';
import { GLSL_NOISE, type RenderContext, type RenderSystem, type TextureFactory } from '../core/contracts';
import { SPACE } from '../core/palette';
import type { Rng } from '../core/rng';
import type { QualitySettings } from '../core/types';
import type { World } from '../sim/world';

// ---------------------------------------------------------------------------
// Module-scope scratch — never allocate inside update().
// ---------------------------------------------------------------------------

const _bufSize = new THREE.Vector2();
const _dir = new THREE.Vector3();
const _tmpA = new THREE.Vector3();
const _tmpB = new THREE.Vector3();
const _basis = new THREE.Matrix3();
const _quat = new THREE.Quaternion();

/** Angular radius of the primary star, radians (~0.27 deg, slightly tighter than Sol). */
const SUN_ANGULAR_RADIUS = 0.0047;

/** Base wrap-box edge for the dust field, metres. Tiers scale off this. */
const MOTE_BOX = 2600;

/**
 * Per-mote parallax tiers: near haze, mid field, far drift. One draw, three
 * depths. The pattern repeats every 5 motes and is biased toward the near
 * tiers, which are the ones that actually streak past the camera. Because it
 * is a fixed cycle, ANY prefix of the buffer keeps the same tier mix, which is
 * what lets `setQuality` shrink the field with a draw range.
 */
const MOTE_TIERS = [0.16, 0.16, 0.55, 0.55, 2.2];

// ---------------------------------------------------------------------------
// Quality tiers
// ---------------------------------------------------------------------------

interface BackdropTier {
  stars: number;
  motes: number;
  /** Cube face resolution for the baked sky. Fixed at construction. */
  cube: number;
  /** Octaves of runtime high-frequency nebula detail. 0 disables the layer. */
  detailOct: number;
  flare: number;
}

const TIERS: Record<number, BackdropTier> = {
  0: { stars: 11000, motes: 2000, cube: 512, detailOct: 0, flare: 0.0 },
  1: { stars: 20000, motes: 4000, cube: 768, detailOct: 2, flare: 0.7 },
  2: { stars: 32000, motes: 6500, cube: 1024, detailOct: 3, flare: 1.0 },
  3: { stars: 46000, motes: 9000, cube: 1024, detailOct: 4, flare: 1.0 },
};

const MAX_STARS = TIERS[3].stars;
const MAX_MOTES = TIERS[3].motes;

// ---------------------------------------------------------------------------
// CPU mirror of GLSL_UTIL's sf_blackbody so star colours match anything the
// shaders tint later. t in 0..1 maps roughly 1000K..12000K.
// ---------------------------------------------------------------------------

function blackbody(t: number, out: THREE.Vector3): THREE.Vector3 {
  const k = 1 + 11 * Math.min(1, Math.max(0, t));
  out.x = Math.min(1, Math.max(0, 1.4 - 0.06 * k)) + 0.25;
  out.y = Math.min(1, Math.max(0, 0.35 + 0.1 * k - 0.004 * k * k));
  out.z = Math.min(1, Math.max(0, -0.35 + 0.2 * k));
  return out;
}

// ---------------------------------------------------------------------------
// Sky shaders
// ---------------------------------------------------------------------------

/**
 * The sky sphere is parented to a rig that tracks the camera, so the offset from
 * the camera to the vertex IS the view direction. That holds for the bake pass
 * too (cube camera and bake sphere both sit at the origin).
 */
const SKY_VERT = /* glsl */ `
varying vec3 vDir;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vDir = wp.xyz - cameraPosition;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const SKY_FRAG = /* glsl */ `
${GLSL_NOISE}

uniform vec3 uSunDir;      // direction TO the primary star, unit
uniform vec3 uSunColour;   // linear radiance tint of the star
uniform float uSeed;       // scrambles the whole nebula deterministically
uniform mat3 uGalBasis;    // world -> galactic frame; row 1 (y) is the band normal
uniform vec3 uGalaxyC;     // centre direction of the distant galaxy disc
uniform vec3 uGalaxyX;     // its in-plane major axis
uniform vec3 uGalaxyY;     // its in-plane minor axis
uniform vec3 uCoreA;       // emission core directions — these give the cloud a
uniform vec3 uCoreB;       // light source inside it, which is what reads as volume

#ifndef SF_BAKE
uniform samplerCube uSky;  // the baked low-frequency nebula (rgb) + density (a)
uniform float uTime;
uniform float uFlare;
uniform int uDetailOct;
#endif

varying vec3 vDir;

void main() {
  vec3 d = normalize(vDir);
  vec3 col;
  float dens;

#ifdef SF_BAKE
  // ---- domain-warped fbm ------------------------------------------------
  // Warping the sample point by another fbm is what turns "grey clouds" into
  // sheared, stretched, filamentary gas. The warp amplitude (1.35) is roughly
  // half a period of the base frequency — past that it dissolves into mush.
  vec3 p = d * 2.35 + uSeed;
  vec3 w = vec3(
    sf_fbm(p + vec3(0.0, 1.7, 4.2), 4, 2.05, 0.52),
    sf_fbm(p + vec3(5.2, 1.3, 2.8), 4, 2.05, 0.52),
    sf_fbm(p + vec3(3.1, 6.6, 1.1), 4, 2.05, 0.52)) * 2.0 - 1.0;
  vec3 q = p + w * 1.35;

  float base = sf_fbm(q, 6, 2.07, 0.53);              // main cloud body
  float mid  = sf_fbm(q * 1.85 + 11.3, 5, 2.11, 0.5); // secondary stratum
  float fil  = sf_ridge(q * 0.85 + 23.7, 5);          // shock fronts / filaments
  float huge = sf_fbm(p * 0.42 + 7.9, 3, 2.0, 0.55);  // WHERE in the sky gas lives

  // ---- three colour strata ---------------------------------------------
  // Linear radiance, deliberately TINY. A tone-mapped frame washes out fast:
  // the brightest nebula pixel must sit an order of magnitude under a sunlit
  // hull plate, and most of the sky must fall to near black or the ships and
  // the engine glow stop reading. Contrast here is everything.
  const vec3 cDeep = vec3(0.0065, 0.0082, 0.0190);  // deep indigo base
  const vec3 cCool = vec3(0.0300, 0.0900, 0.1500);  // cool blue-teal mid
  const vec3 cWarm = vec3(0.2000, 0.0480, 0.1100);  // warm magenta/rose accent
  const vec3 cHot  = vec3(0.3200, 0.2150, 0.1750);  // ionisation core, warm bone

  // The presence mask carves the sky into gas and genuine emptiness — without
  // it the fbm covers everything in an even milky haze.
  float presence = smoothstep(0.30, 0.74, huge);
  float deepMask = 0.20 + 0.80 * smoothstep(0.26, 0.88, base);
  float coolMask = smoothstep(0.40, 0.82, base * (0.55 + 0.80 * huge)) * presence;
  float warmMask = smoothstep(0.56, 0.95, fil * (0.45 + 0.85 * mid))
                 * smoothstep(0.42, 0.80, huge);

  // Emission cores: a couple of tight lobes the cloud is lit from within by.
  float core = pow(max(dot(d, uCoreA), 0.0), 30.0)
             + 0.60 * pow(max(dot(d, uCoreB), 0.0), 70.0);
  core *= 0.25 + 0.75 * base;

  col  = cDeep * deepMask * (0.20 + 0.80 * presence);
  col += cCool * coolMask * 1.15;
  col += cWarm * warmMask * 0.95;
  col += cHot  * core * 0.55;

  // ---- dark dust lanes ---------------------------------------------------
  // Ridged noise gives thin, branching occluders rather than blobs. They
  // multiply the emission, so they read as foreground dust eating the glow.
  float lane = smoothstep(0.55, 0.92, sf_ridge(q * 1.45 + 41.0, 4));
  lane *= smoothstep(0.28, 0.66, huge);
  col *= 1.0 - 0.82 * lane;

  // ---- galactic band (unresolved starlight) ------------------------------
  vec3 g = uGalBasis * d;
  float bh = g.y;                                   // signed distance from the plane
  float band = exp(-bh * bh * 46.0);
  band *= 0.55 + 0.75 * sf_fbm(d * 3.6 + 17.0, 4, 2.1, 0.5);
  // A dark lane splits the band down the middle, the way the Milky Way's does.
  float split = bh - 0.010 * (sf_fbm(d * 6.0 + 31.0, 3, 2.0, 0.5) * 2.0 - 1.0);
  band *= 1.0 - 0.72 * exp(-split * split * 900.0);
  col += vec3(0.0240, 0.0248, 0.0310) * band;

  // ---- distant galaxy disc ----------------------------------------------
  // Gnomonic projection about uGalaxyC, squashed on the minor axis to fake an
  // inclined disc, with two spiral arms swept by a radius-dependent phase.
  float cd = dot(d, uGalaxyC);
  if (cd > 0.90) {
    vec2 t = vec2(dot(d, uGalaxyX), dot(d, uGalaxyY)) / cd;
    t.y /= 0.34;
    float rr = length(t) / 0.055;
    float ang = atan(t.y, t.x);
    float arms = 0.5 + 0.5 * sin(2.0 * ang + rr * 6.5 + 1.2);
    float disc = exp(-rr * rr * 1.6) * (0.35 + 0.65 * arms)
               + 2.20 * exp(-rr * rr * 26.0);          // bulge
    vec3 gc = mix(vec3(0.16, 0.19, 0.30), vec3(0.34, 0.30, 0.22),
                  1.0 - smoothstep(0.0, 0.9, rr));      // blue arms, gold core
    col += gc * disc * 0.075;
  }

  // ---- primary star, soft ------------------------------------------------
  // Only the IBL cares about this copy, so it is deliberately blurry: a hard
  // disc at cube resolution would alias into a cross of hot texels. The corona
  // is kept very tight — the runtime pass draws the glare the player sees, and
  // baking a wide one too washes the whole sky in a warm haze.
  float ang = acos(clamp(dot(d, uSunDir), -1.0, 1.0));
  col += uSunColour * (26.0 * exp(-ang * ang * 22000.0)
                     + 0.11 * exp(-ang * 26.0)
                     + 0.012 * exp(-ang * 3.0));

  // Density drives the runtime detail layer, so it must track visible gas.
  dens = clamp(coolMask * 0.6 + warmMask * 0.7 + smoothstep(0.40, 0.92, base) * 0.5, 0.0, 1.0);
  dens *= 1.0 - 0.70 * lane;

#else
  // ---- runtime: baked radiance + cheap high-frequency detail -------------
  vec4 s = textureCube(uSky, d);
  col = s.rgb;
  dens = s.a;

  if (uDetailOct > 0) {
    // Frequency 11 with lacunarity 2.3 spans ~5 deg down to ~0.5 deg, which is
    // exactly the octave range the cube bake throws away. Without this the gas
    // is soft-focus mush the moment the player zooms in.
    vec3 fp = d * 11.0 + uSeed;
    float fine  = sf_fbm(fp, uDetailOct, 2.30, 0.50);
    float sharp = sf_ridge(fp * 2.4 + 3.0, 3);
    // Modulate only where there is gas, otherwise empty sky picks up noise.
    col *= mix(1.0, 0.52 + 0.94 * fine, dens);
    col += vec3(0.100, 0.048, 0.078) * dens * dens * pow(sharp, 3.0) * 2.20;
  }

  // ---- primary star, crisp ----------------------------------------------
  float cs = dot(d, uSunDir);
  float ang = acos(clamp(cs, -1.0, 1.0));
  float disc = 1.0 - smoothstep(${SUN_ANGULAR_RADIUS.toFixed(5)} * 0.90,
                                ${SUN_ANGULAR_RADIUS.toFixed(5)} * 1.10, ang);
  col += uSunColour * disc * 42.0;
  // Three-scale corona: hot rim, mid halo, wide vacuum glare. The wide term is
  // kept below the nebula's own radiance so it reads as glare, not as fog.
  col += uSunColour * (0.85 * exp(-ang / 0.009)
                     + 0.15 * exp(-ang / 0.050)
                     + 0.016 * exp(-ang / 0.320));

  // ---- anamorphic flare --------------------------------------------------
  // Done in view space: project both the sun and this fragment onto the near
  // plane and streak along screen X. Never baked (it is view dependent).
  if (uFlare > 0.0) {
    vec3 vsun = (viewMatrix * vec4(uSunDir, 0.0)).xyz;
    vec3 vfrag = (viewMatrix * vec4(d, 0.0)).xyz;
    if (vsun.z < -0.05 && vfrag.z < -0.05) {
      vec2 o = vfrag.xy / -vfrag.z - vsun.xy / -vsun.z;
      float sx = exp(-abs(o.y) * 220.0) * exp(-abs(o.x) * 3.6);   // long thin streak
      float sw = exp(-abs(o.y) * 60.0)  * exp(-abs(o.x) * 11.0);  // soft body
      float sv = exp(-abs(o.x) * 140.0) * exp(-abs(o.y) * 26.0);  // short vertical
      col += uSunColour * (sx * 0.50 + sw * 0.20 + sv * 0.07) * uFlare;
    }
  }

  // Sub-LSB dither: the nebula gradients are extremely smooth and will band on
  // 8-bit output no matter how good the HDR pipeline is.
  col += (sf_hash11(dot(gl_FragCoord.xy, vec2(0.0173, 0.0331))) - 0.5) * 0.0016;
  dens = 1.0;   // opaque on screen; density only matters in the baked cube
#endif

  gl_FragColor = vec4(col, dens);

  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Star field shaders
// ---------------------------------------------------------------------------

const STAR_VERT = /* glsl */ `
attribute vec3 aColor;
attribute float aSize;
uniform float uPix;
uniform float uGain;
varying vec3 vCol;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  // Stars are at infinity: no size attenuation, size is purely magnitude.
  gl_PointSize = aSize * uPix;
  vCol = aColor * uGain;
}
`;

const STAR_FRAG = /* glsl */ `
uniform sampler2D uSprite;
varying vec3 vCol;
void main() {
  vec4 t = texture2D(uSprite, gl_PointCoord);
  // Works whether the sprite carries its shape in alpha, in rgb, or in both.
  float i = t.a * max(t.r, max(t.g, t.b));
  if (i <= 0.002) discard;
  gl_FragColor = vec4(vCol * i, i);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Dust mote shaders
// ---------------------------------------------------------------------------

const MOTE_VERT = /* glsl */ `
attribute float aSize;   // world radius in metres
attribute float aScale;  // parallax tier multiplier
attribute float aSeed;
uniform vec3 uSunDir;
uniform vec3 uCool;
uniform vec3 uWarm;
uniform float uBox;
uniform float uTime;
uniform float uHalfH;    // drawing buffer height * 0.5, for pixel-exact sizing
uniform float uOpacity;
varying vec3 vCol;
varying float vFade;

void main() {
  // Each mote wraps inside its OWN box (uBox * aScale) so a single draw call
  // yields three parallax depths. mod() with a positive modulus is always
  // positive in GLSL, so this is branch-free and stable for any camera position.
  float cell = uBox * aScale;
  vec3 drift = vec3(uTime * 0.90, uTime * 0.18, uTime * 0.55) * aScale;
  vec3 wob = vec3(sin(uTime * 0.13 + aSeed * 17.0),
                  sin(uTime * 0.11 + aSeed * 29.0),
                  sin(uTime * 0.17 + aSeed * 41.0)) * cell * 0.004;
  vec3 p = position * cell + drift + wob;
  vec3 rel = mod(p - cameraPosition + cell * 0.5, cell) - cell * 0.5;

  vec4 mv = viewMatrix * vec4(cameraPosition + rel, 1.0);
  float dist = max(-mv.z, 1.0);
  gl_Position = projectionMatrix * mv;
  // Perspective point size: projectionMatrix[1][1] = 1/tan(fov/2).
  gl_PointSize = clamp(aSize * aScale * projectionMatrix[1][1] * uHalfH / dist, 1.0, 20.0);

  // Fade at the wrap boundary so motes never pop in or out.
  float e = max(max(abs(rel.x), abs(rel.y)), abs(rel.z)) / (cell * 0.5);
  vFade = (1.0 - smoothstep(0.72, 1.0, e)) * smoothstep(3.0, 22.0, dist) * uOpacity;

  // Forward scattering: dust catches the key light when we look toward it.
  vec3 vd = rel / max(length(rel), 1e-3);
  float ph = pow(max(dot(vd, uSunDir), 0.0), 5.0);
  // A wide brightness spread stops the field reading as uniform snow: most
  // motes are barely there, a few catch the key light hard.
  vCol = mix(uCool, uWarm, ph) * (0.40 + 2.20 * ph) * (0.25 + 1.15 * aSeed * aSeed);
}
`;

const MOTE_FRAG = /* glsl */ `
uniform sampler2D uSprite;
varying vec3 vCol;
varying float vFade;
void main() {
  vec4 t = texture2D(uSprite, gl_PointCoord);
  float i = t.a * max(t.r, max(t.g, t.b)) * vFade;
  if (i <= 0.002) discard;
  gl_FragColor = vec4(vCol * i, i);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Nebula sheet shaders
// ---------------------------------------------------------------------------

const SHEET_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vWorld;
varying float vDist;
void main() {
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorld = wp.xyz;
  vec4 mv = viewMatrix * wp;
  vDist = -mv.z;
  gl_Position = projectionMatrix * mv;
}
`;

const SHEET_FRAG = /* glsl */ `
${GLSL_NOISE}
uniform vec3 uTint;
uniform float uSeed;
uniform float uTime;
uniform float uOpacity;
uniform float uFreq;  // 1 / feature size in metres
uniform vec4 uFade;   // (nearOut, nearIn, farIn, farOut) in metres
varying vec2 vUv;
varying vec3 vWorld;
varying float vDist;

void main() {
  // Noise is evaluated in WORLD space, not card space: the cards are tens of
  // kilometres across, so card-space noise would smear into a flat wash across
  // any single view. World-space keeps the feature size fixed in metres, which
  // is also what makes the gas parallax correctly as you fly through it.
  vec3 sp = vWorld * uFreq + uSeed;
  float n = sf_fbm(sp, 5, 2.15, 0.52);
  float m = sf_ridge(sp * 2.2 + 5.0, 3);
  float a = smoothstep(0.30, 0.64, n) * (0.30 + 0.90 * m * m);

  // Radial falloff kills the card's straight edges — nothing gives a billboard
  // away faster than a horizon-straight nebula boundary.
  vec2 c = vUv * 2.0 - 1.0;
  a *= 1.0 - smoothstep(0.25, 1.05, length(c));

  // Depth fade stands in for a real soft-particle depth read: the sheet melts
  // away as the camera approaches, so we never see the flat plane cross-section.
  a *= smoothstep(uFade.x, uFade.y, vDist);
  a *= 1.0 - smoothstep(uFade.z, uFade.w, vDist);
  a *= uOpacity;
  if (a <= 0.002) discard;

  vec3 col = uTint * (0.45 + 1.05 * n);
  gl_FragColor = vec4(col * a, a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Backdrop
// ---------------------------------------------------------------------------

/**
 * The deep-space environment: sky, stars, sun, dust and (optionally) nebula
 * sheets, plus the PMREM environment map derived from the sky itself.
 *
 * Construction is heavy (one cube render + one PMREM pass) and must happen
 * before the first frame; after that the whole system costs four uniform
 * writes per frame.
 */
export class Backdrop implements RenderSystem {
  /** PMREM environment map generated from the backdrop, for IBL on hulls. */
  readonly envMap: THREE.Texture;
  /** Direction TO the primary star, so the Stage can align its key light. */
  readonly sunDir = new THREE.Vector3(
    CONFIG.sunDir[0], CONFIG.sunDir[1], CONFIG.sunDir[2],
  ).normalize();

  private readonly scene: THREE.Scene;
  private readonly renderer: THREE.WebGLRenderer;

  /** Everything that must stay pinned to the camera (sky sphere + stars). */
  private readonly rig = new THREE.Object3D();

  private readonly skyMesh: THREE.Mesh;
  private readonly skyMat: THREE.ShaderMaterial;
  private readonly skyGeo: THREE.SphereGeometry;

  private readonly stars: THREE.Points;
  private readonly starMat: THREE.ShaderMaterial;
  private readonly starGeo: THREE.BufferGeometry;

  private readonly motes: THREE.Points;
  private readonly moteMat: THREE.ShaderMaterial;
  private readonly moteGeo: THREE.BufferGeometry;

  private readonly sheets: THREE.Mesh[] = [];
  private readonly sheetMats: THREE.ShaderMaterial[] = [];
  private readonly sheetGeo: THREE.PlaneGeometry;

  private readonly cubeRT: THREE.WebGLCubeRenderTarget;
  private readonly envRT: THREE.WebGLRenderTarget;

  private quality: QualitySettings;
  private tier: BackdropTier;

  constructor(
    scene: THREE.Scene,
    renderer: THREE.WebGLRenderer,
    textures: TextureFactory,
    rng: Rng,
    quality: QualitySettings,
  ) {
    this.scene = scene;
    this.renderer = renderer;
    this.quality = quality;
    this.tier = TIERS[quality.preset] ?? TIERS[2];

    // -- shared sky parameters, drawn once so bake and runtime agree ---------
    const seed = rng.range(0, 64);
    const sunColour = new THREE.Color(CONFIG.sunColour).convertSRGBToLinear();

    // Galactic frame: a plane tilted well away from the sun so the band and the
    // star never fight for the same part of the sky.
    const galNormal = new THREE.Vector3(rng.sign(), 0.55 + rng.next() * 0.35, rng.sign()).normalize();
    if (Math.abs(galNormal.dot(this.sunDir)) > 0.75) galNormal.set(0.18, 0.86, -0.48).normalize();
    const galX = new THREE.Vector3(0, 1, 0).cross(galNormal);
    if (galX.lengthSq() < 1e-4) galX.set(1, 0, 0);
    galX.normalize();
    const galZ = new THREE.Vector3().crossVectors(galNormal, galX).normalize();
    // Rows of the world -> galactic matrix; row y is the band normal.
    _basis.set(
      galX.x, galX.y, galX.z,
      galNormal.x, galNormal.y, galNormal.z,
      galZ.x, galZ.y, galZ.z,
    );
    const galBasis = new THREE.Matrix3().copy(_basis);

    // Distant galaxy disc: somewhere off the galactic plane, away from the sun.
    const galaxyC = new THREE.Vector3();
    for (let i = 0; i < 24; i++) {
      rng.onSphere(galaxyC);
      if (galaxyC.dot(this.sunDir) < 0.5 && Math.abs(galaxyC.dot(galNormal)) > 0.35) break;
    }
    galaxyC.normalize();
    const galaxyX = new THREE.Vector3().crossVectors(galaxyC, galNormal).normalize();
    const galaxyY = new THREE.Vector3().crossVectors(galaxyC, galaxyX).normalize();

    // Emission cores: bright lobes inside the cloud, kept off-sun so the sky has
    // more than one centre of interest.
    const coreA = new THREE.Vector3();
    const coreB = new THREE.Vector3();
    for (let i = 0; i < 24; i++) {
      rng.onSphere(coreA);
      if (coreA.dot(this.sunDir) < 0.35) break;
    }
    for (let i = 0; i < 24; i++) {
      rng.onSphere(coreB);
      if (coreB.dot(this.sunDir) < 0.35 && coreB.dot(coreA) < 0.4) break;
    }
    coreA.normalize();
    coreB.normalize();

    const skyUniforms = (): Record<string, THREE.IUniform> => ({
      uSunDir: { value: this.sunDir },
      uSunColour: { value: sunColour },
      uSeed: { value: seed },
      uGalBasis: { value: galBasis },
      uGalaxyC: { value: galaxyC },
      uGalaxyX: { value: galaxyX },
      uGalaxyY: { value: galaxyY },
      uCoreA: { value: coreA },
      uCoreB: { value: coreB },
    });

    // -----------------------------------------------------------------------
    // 1. Bake the expensive sky into a cube render target.
    // -----------------------------------------------------------------------
    const bakeMat = new THREE.ShaderMaterial({
      defines: { SF_BAKE: '' },
      uniforms: skyUniforms(),
      vertexShader: SKY_VERT,
      fragmentShader: SKY_FRAG,
      side: THREE.BackSide,
      depthTest: false,
      depthWrite: false,
      fog: false,
    });
    const bakeGeo = new THREE.SphereGeometry(10, 48, 32);
    const bakeMesh = new THREE.Mesh(bakeGeo, bakeMat);
    bakeMesh.frustumCulled = false;
    const bakeScene = new THREE.Scene();
    bakeScene.add(bakeMesh);

    this.cubeRT = new THREE.WebGLCubeRenderTarget(this.tier.cube, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      generateMipmaps: false,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      colorSpace: THREE.LinearSRGBColorSpace,
      depthBuffer: false,
    });
    const cubeCam = new THREE.CubeCamera(1, 100, this.cubeRT);
    cubeCam.update(renderer, bakeScene);

    bakeScene.remove(bakeMesh);
    bakeGeo.dispose();
    bakeMat.dispose();

    // -----------------------------------------------------------------------
    // 2. PMREM the baked cube. This is what keeps hull shadows nebula-tinted
    //    instead of dead black.
    // -----------------------------------------------------------------------
    const pmrem = new THREE.PMREMGenerator(renderer);
    this.envRT = pmrem.fromCubemap(this.cubeRT.texture);
    this.envMap = this.envRT.texture;
    pmrem.dispose();

    // -----------------------------------------------------------------------
    // 3. Runtime sky sphere. Unit radius; the rig scales it to sit just inside
    //    the camera far plane and re-centres it on the camera every frame.
    // -----------------------------------------------------------------------
    this.skyMat = new THREE.ShaderMaterial({
      uniforms: {
        ...skyUniforms(),
        uSky: { value: this.cubeRT.texture },
        uTime: { value: 0 },
        uFlare: { value: this.tier.flare },
        uDetailOct: { value: this.tier.detailOct },
      },
      vertexShader: SKY_VERT,
      fragmentShader: SKY_FRAG,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: true,
      transparent: false,
      fog: false,
    });
    this.skyGeo = new THREE.SphereGeometry(1.02, 64, 40);
    this.skyMesh = new THREE.Mesh(this.skyGeo, this.skyMat);
    this.skyMesh.frustumCulled = false;
    // Opaque queue, first thing drawn; writes no depth so the scene overwrites it.
    this.skyMesh.renderOrder = -10000;
    this.rig.add(this.skyMesh);

    // -----------------------------------------------------------------------
    // 4. Stars.
    // -----------------------------------------------------------------------
    this.starGeo = this.buildStars(rng, galNormal, galX, galZ);
    this.starMat = new THREE.ShaderMaterial({
      uniforms: {
        uSprite: { value: textures.starSprite() },
        uPix: { value: renderer.getPixelRatio() },
        // Global star exposure. Trimmed hard: a star field reads as confetti
        // the moment too many mid-magnitude points cross the visible threshold.
        uGain: { value: 0.52 },
      },
      vertexShader: STAR_VERT,
      fragmentShader: STAR_FRAG,
      blending: THREE.AdditiveBlending,
      // The shaders output premultiplied colour (rgb already scaled by alpha),
      // so this must be set or three blends with SrcAlpha and squares it.
      premultipliedAlpha: true,
      transparent: true,
      depthWrite: false,
      // Depth-tested: the stars sit at the rig radius, further than any ship, so
      // the scene occludes them for free without a second pass.
      depthTest: true,
      fog: false,
    });
    this.stars = new THREE.Points(this.starGeo, this.starMat);
    this.stars.frustumCulled = false;
    this.stars.renderOrder = -9999;
    this.starGeo.setDrawRange(0, this.tier.stars);
    this.rig.add(this.stars);

    this.rig.matrixAutoUpdate = true;
    scene.add(this.rig);

    // -----------------------------------------------------------------------
    // 5. Dust motes — camera-relative parallax field.
    // -----------------------------------------------------------------------
    this.moteGeo = this.buildMotes(rng);
    const cool = new THREE.Vector3(SPACE.dust.r, SPACE.dust.g, SPACE.dust.b);
    const warm = new THREE.Vector3(sunColour.r, sunColour.g, sunColour.b);
    this.moteMat = new THREE.ShaderMaterial({
      uniforms: {
        uSprite: { value: textures.soft() },
        uSunDir: { value: this.sunDir },
        uCool: { value: cool },
        uWarm: { value: warm },
        uBox: { value: MOTE_BOX },
        uTime: { value: 0 },
        uHalfH: { value: 540 },
        uOpacity: { value: 1 },
      },
      vertexShader: MOTE_VERT,
      fragmentShader: MOTE_FRAG,
      blending: THREE.AdditiveBlending,
      // The shaders output premultiplied colour (rgb already scaled by alpha),
      // so this must be set or three blends with SrcAlpha and squares it.
      premultipliedAlpha: true,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      fog: false,
    });
    this.motes = new THREE.Points(this.moteGeo, this.moteMat);
    this.motes.frustumCulled = false;
    this.motes.renderOrder = 20;
    this.moteGeo.setDrawRange(0, this.tier.motes);
    scene.add(this.motes);

    // -----------------------------------------------------------------------
    // 6. Nebula sheets inside the play space.
    // -----------------------------------------------------------------------
    this.sheetGeo = new THREE.PlaneGeometry(1, 1, 1, 1);
    this.buildSheets(rng);
    this.setSheetsVisible(quality.volumetrics);
  }

  // -------------------------------------------------------------------------
  // Generation
  // -------------------------------------------------------------------------

  /**
   * Build the star field: a single Points buffer, ordered so that ANY prefix is
   * a representative sample (that is what lets `setQuality` just shrink the draw
   * range). Indices 0..HERO-1 are the bright, spiked hero stars.
   */
  private buildStars(
    rng: Rng,
    galNormal: THREE.Vector3,
    galX: THREE.Vector3,
    galZ: THREE.Vector3,
  ): THREE.BufferGeometry {
    const HERO = 42;
    const pos = new Float32Array(MAX_STARS * 3);
    const col = new Float32Array(MAX_STARS * 3);
    const size = new Float32Array(MAX_STARS);
    const c = _tmpA;
    const d = _tmpB;

    for (let i = 0; i < MAX_STARS; i++) {
      const hero = i < HERO;

      // -- direction --------------------------------------------------------
      // 55% of stars cluster into the galactic band; the rest are halo. Both
      // kinds are interleaved by the rng so any prefix keeps the structure.
      if (!hero && rng.chance(0.55)) {
        const a = rng.range(0, Math.PI * 2);
        const h = rng.gauss() * 0.085;
        d.copy(galX).multiplyScalar(Math.cos(a));
        d.addScaledVector(galZ, Math.sin(a));
        d.addScaledVector(galNormal, h);
        d.normalize();
      } else {
        rng.onSphere(d);
        if (hero) {
          // Keep hero stars off the sun so they are not swallowed by the glare.
          for (let k = 0; k < 12 && d.dot(this.sunDir) > 0.55; k++) rng.onSphere(d);
        }
      }

      // -- magnitude --------------------------------------------------------
      // A steep power law: pow(u, 5) means the overwhelming majority land near
      // zero (faint) and only a handful approach 1 (bright). That is what makes
      // a star field read as a star field rather than as confetti.
      const m = hero ? 0.78 + rng.next() * 0.22 : Math.pow(rng.next(), 5.0);
      const px = hero ? 4.6 + m * 4.6 : 1.05 + m * 3.2;
      const gain = hero ? 2.6 + m * 4.5 : 0.10 + m * 2.55;

      // -- colour -----------------------------------------------------------
      // Temperature is roughly gaussian around G/K, biased hotter (bluer) for
      // the bright end because luminous stars really are hot.
      let t = 0.46 + rng.gauss() * 0.20 + m * 0.34;
      t = Math.min(1, Math.max(0.04, t));
      blackbody(t, c);
      // Normalise so temperature shifts hue, not exposure.
      const lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
      c.multiplyScalar(1 / Math.max(lum, 0.08));

      const o3 = i * 3;
      pos[o3] = d.x;
      pos[o3 + 1] = d.y;
      pos[o3 + 2] = d.z;
      col[o3] = c.x * gain;
      col[o3 + 1] = c.y * gain;
      col[o3 + 2] = c.z * gain;
      size[i] = px;
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1.1);
    return g;
  }

  /**
   * Build the dust field. Positions live in the unit cube; the vertex shader
   * scales them by the per-mote tier and wraps them around the camera, so this
   * buffer is uploaded exactly once and never touched again.
   */
  private buildMotes(rng: Rng): THREE.BufferGeometry {
    const pos = new Float32Array(MAX_MOTES * 3);
    const size = new Float32Array(MAX_MOTES);
    const scale = new Float32Array(MAX_MOTES);
    const seed = new Float32Array(MAX_MOTES);

    for (let i = 0; i < MAX_MOTES; i++) {
      const o3 = i * 3;
      pos[o3] = rng.next();
      pos[o3 + 1] = rng.next();
      pos[o3 + 2] = rng.next();
      const tier = MOTE_TIERS[i % MOTE_TIERS.length];
      scale[i] = tier;
      // World radius in metres. Sized so that a mote at its tier's typical
      // viewing distance lands at 2-4 px: any smaller and the field vanishes,
      // any larger and it reads as snow.
      size[i] = 1.8 + Math.pow(rng.next(), 2.4) * 5.4;
      seed[i] = rng.next();
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    g.setAttribute('aScale', new THREE.BufferAttribute(scale, 1));
    g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1);
    return g;
  }

  /**
   * Enormous translucent nebula cards placed inside the battlespace so ships
   * cross in front of AND behind volumetric gas rather than a flat wallpaper.
   */
  private buildSheets(rng: Rng): void {
    const tints = [
      new THREE.Vector3(SPACE.nebulaCool.r, SPACE.nebulaCool.g, SPACE.nebulaCool.b),
      new THREE.Vector3(SPACE.nebulaWarm.r, SPACE.nebulaWarm.g, SPACE.nebulaWarm.b),
      new THREE.Vector3(SPACE.nebulaDeep.r, SPACE.nebulaDeep.g, SPACE.nebulaDeep.b),
    ];

    for (let i = 0; i < 3; i++) {
      const span = CONFIG.mapRadius * (0.85 + rng.next() * 0.9);
      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uTint: { value: tints[i].clone().multiplyScalar(0.60 + rng.next() * 0.55) },
          uSeed: { value: rng.range(0, 40) },
          uTime: { value: 0 },
          uOpacity: { value: 0.40 + rng.next() * 0.26 },
          uFreq: { value: 1 / (1900 + rng.next() * 2400) },
          // Melt out within a few km of the camera, hold, then fade well before
          // the sheet could compete with the sky.
          uFade: {
            value: new THREE.Vector4(900, 4200, span * 1.5, span * 3.0),
          },
        },
        vertexShader: SHEET_VERT,
        fragmentShader: SHEET_FRAG,
        blending: THREE.AdditiveBlending,
        premultipliedAlpha: true,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        side: THREE.DoubleSide,
        fog: false,
      });

      const mesh = new THREE.Mesh(this.sheetGeo, mat);
      mesh.scale.set(span, span * (0.6 + rng.next() * 0.5), 1);

      // Ring them around the play space, roughly facing the origin so the player
      // usually sees them broadside, with a healthy random tilt.
      const a = (i / 3) * Math.PI * 2 + rng.range(-0.5, 0.5);
      const r = CONFIG.mapRadius * (0.18 + rng.next() * 0.34);
      mesh.position.set(
        Math.cos(a) * r,
        rng.sign() * CONFIG.mapHeight * 0.75,
        Math.sin(a) * r,
      );
      _dir.copy(mesh.position).multiplyScalar(-1).normalize();
      _quat.setFromUnitVectors(_tmpA.set(0, 0, 1), _dir);
      mesh.quaternion.copy(_quat);
      mesh.rotateZ(rng.range(-Math.PI, Math.PI));
      mesh.rotateX(rng.range(-0.5, 0.5));
      mesh.rotateY(rng.range(-0.5, 0.5));
      mesh.renderOrder = 10;

      this.sheets.push(mesh);
      this.sheetMats.push(mat);
      this.scene.add(mesh);
    }
  }

  private setSheetsVisible(v: boolean): void {
    for (let i = 0; i < this.sheets.length; i++) this.sheets[i].visible = v;
  }

  // -------------------------------------------------------------------------
  // Frame
  // -------------------------------------------------------------------------

  /**
   * Pin the sky rig to the camera, size it inside the far plane, and push the
   * four time/viewport uniforms. No allocation, no buffer uploads.
   */
  update(ctx: RenderContext, _world: World): void {
    const cam = ctx.camera;

    // The sky must sit well beyond every ship (so depth testing occludes it
    // correctly) and well inside the far plane (so it is never clipped).
    const radius = Math.min(Math.max(cam.far * 0.02, 2.2e5), 5e6);
    this.rig.position.copy(cam.position);
    this.rig.scale.setScalar(radius);

    this.skyMat.uniforms.uTime.value = ctx.time;

    this.renderer.getDrawingBufferSize(_bufSize);
    this.moteMat.uniforms.uHalfH.value = _bufSize.y * 0.5;
    this.moteMat.uniforms.uTime.value = ctx.time;
    this.starMat.uniforms.uPix.value = this.renderer.getPixelRatio();

    if (this.quality.volumetrics) {
      for (let i = 0; i < this.sheetMats.length; i++) {
        this.sheetMats[i].uniforms.uTime.value = ctx.time;
      }
    }
  }

  /** Re-tier star/mote counts, detail octaves and the sheet layer. */
  setQuality(q: QualitySettings): void {
    this.quality = q;
    this.tier = TIERS[q.preset] ?? TIERS[2];
    this.starGeo.setDrawRange(0, this.tier.stars);
    this.moteGeo.setDrawRange(0, this.tier.motes);
    this.skyMat.uniforms.uDetailOct.value = this.tier.detailOct;
    this.skyMat.uniforms.uFlare.value = this.tier.flare;
    this.setSheetsVisible(q.volumetrics);
    // NOTE: the baked cube resolution is fixed at construction — changing it
    // would need a re-bake, which is not worth a hitch mid-session.
  }

  dispose(): void {
    this.scene.remove(this.rig);
    this.scene.remove(this.motes);
    for (let i = 0; i < this.sheets.length; i++) {
      this.scene.remove(this.sheets[i]);
      this.sheetMats[i].dispose();
    }
    this.sheets.length = 0;
    this.sheetMats.length = 0;

    this.skyGeo.dispose();
    this.skyMat.dispose();
    this.starGeo.dispose();
    this.starMat.dispose();
    this.moteGeo.dispose();
    this.moteMat.dispose();
    this.sheetGeo.dispose();

    this.cubeRT.dispose();
    this.envRT.dispose();
    // Textures came from the TextureFactory; it owns their lifetime.
  }
}
