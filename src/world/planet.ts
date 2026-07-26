/**
 * The hero planet backdrop — the single object that gives the fleet its sense of
 * scale.
 *
 * Nothing here is a "textured sphere": every pixel of the planet is evaluated
 * analytically in the fragment shader, so the coastlines, cloud decks and city
 * lights keep resolving as the planet grows to fill a third of the frame. The
 * object is built from four concentric shells plus satellites:
 *
 *   1. SURFACE   opaque, domain-warped ridged fbm continents with latitude
 *                banding (ice caps -> boreal -> temperate -> arid belt ->
 *                equatorial), specular ocean vs matte land, terrain normal from
 *                the height derivative, cloud shadows, night-side city lights
 *                clustered on the coasts, and polar aurora.
 *   2. CLOUDS    a thin translucent shell 0.7% above the surface, advected by a
 *                slightly different spin so the shadows it casts crawl over the
 *                ground. Zonal banding (ITCZ, storm tracks, subtropical highs)
 *                plus latitude shear gives it real weather structure.
 *   3. ATMOSPHERE  a 7%-larger shell carrying a genuine single-scattering
 *                integration (Rayleigh + Mie, optical depth marched toward the
 *                sun) so the limb is bright blue, the terminator is a soft warm
 *                scattering gradient rather than a lambert edge, and the whole
 *                rim lights up in forward scatter when the star is behind.
 *   4. RINGS     optional dusty bands with reflection/transmission lobes and the
 *                planet's own shadow cut into them.
 *   5. MOONS     small cratered bodies, Minnaert-lit by the same star.
 *
 * Everything is deterministic through the injected `Rng`, all shells share a
 * handful of module-scope scratch vectors, and `update` allocates nothing.
 *
 * Units are metres. The planet sits at `distance` from the origin (where the
 * battlespace lives) so it must survive `logarithmicDepthBuffer`; every material
 * therefore includes three's logdepth chunks.
 */

import {
  AdditiveBlending,
  BackSide,
  Color,
  DoubleSide,
  FrontSide,
  Group,
  Matrix4,
  Mesh,
  NormalBlending,
  Quaternion,
  RingGeometry,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
  type BufferGeometry,
  type Scene,
} from 'three';
import { CONFIG } from '../core/config';
import { GLSL_NOISE, type RenderContext, type RenderSystem } from '../core/contracts';
import type { Rng } from '../core/rng';
import type { QualitySettings } from '../core/types';
import type { World } from '../sim/world';

// ---------------------------------------------------------------------------
// Tuning
// ---------------------------------------------------------------------------

/** Default hero-planet radius in metres (roughly Mars-sized). */
const DEFAULT_RADIUS = 900_000;
/** Default distance from the battlespace origin, metres. */
const DEFAULT_DISTANCE = 3_500_000;

/** Cloud shell altitude as a multiple of the surface radius. */
const CLOUD_ALT = 1.007;
/** Top of the scattering shell as a multiple of the surface radius. */
const ATMO_ALT = 1.070;

/** Sidereal periods in seconds — slow enough to feel massive, fast enough to see. */
const SPIN_PERIOD = 1800;
const CLOUD_PERIOD = 1460;

/**
 * Target cosine between the direction to the planet and the direction to the
 * star. Slightly negative puts the terminator just off centre of the disc, which
 * is the classic Homeworld composition: a big gibbous planet with a visible
 * night sliver for the city lights to live on.
 */
const TARGET_PHASE_DOT = -0.18;

// ---------------------------------------------------------------------------
// Module-scope scratch — `update` must never allocate.
// ---------------------------------------------------------------------------

const _camLocal = new Vector3();
const _tmp = new Vector3();
const _sunWorld = new Vector3();
const _sunLocal = new Vector3();
const _quat = new Quaternion();

// ---------------------------------------------------------------------------
// Shared GLSL
// ---------------------------------------------------------------------------

/** Small helpers every planet shell needs. */
const GLSL_COMMON = /* glsl */ `
const float SF_PI = 3.14159265359;

/** Rotate about the body's spin axis (+Y in planet-local space). */
vec3 sfRotY(vec3 p, float a){
  float s = sin(a), c = cos(a);
  return vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}

/**
 * Ray vs sphere centred on the origin. Returns (tNear, tFar); a miss is encoded
 * as tFar < tNear so callers can branch on (t.y <= 0.0) for "nothing in front".
 */
vec2 sfRaySphere(vec3 ro, vec3 rd, float r){
  float b = dot(ro, rd);
  float c = dot(ro, ro) - r * r;
  float d = b * b - c;
  if (d < 0.0) return vec2(1.0, -1.0);
  d = sqrt(d);
  return vec2(-b - d, -b + d);
}

/** sRGB literal -> linear, so the colour constants below stay readable. */
vec3 sfSrgb(vec3 c){ return pow(c, vec3(2.2)); }

/** GGX specular lobe, already multiplied by N.L. Used for the ocean glint. */
float sfGGX(vec3 n, vec3 v, vec3 l, float rough){
  vec3 h = normalize(v + l);
  float a = max(rough * rough, 1e-4);
  float nh = max(dot(n, h), 0.0);
  float den = nh * nh * (a * a - 1.0) + 1.0;
  float d = (a * a) / (SF_PI * den * den);
  float nl = max(dot(n, l), 0.0);
  float nv = max(dot(n, v), 1e-3);
  float k = a * 0.5;
  float g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
  // Schlick Fresnel with a water-ish F0.
  float f = 0.02 + 0.98 * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  return d * g * f / (4.0 * nv);
}
`;

/**
 * The terrain field. Shared by the surface shader only, but kept separate so the
 * height function and its derivative provably sample the same thing.
 *
 * `sfContinents` is the expensive low-frequency part (domain-warped fbm); it is
 * evaluated ONCE and reused by the derivative taps, because at planet scale the
 * continental slope contributes nothing to shading — all the visible relief comes
 * from `sfRelief`, which is cheap enough to evaluate three times.
 */
const GLSL_TERRAIN = /* glsl */ `
/** Low-frequency warp vector: what turns fbm blobs into fractal coastlines. */
vec3 sfTerrainWarp(vec3 p){
#if PLANET_WARP
  return vec3(
    sf_fbm(p * 1.9 + 11.3, 3, 2.10, 0.50),
    sf_fbm(p * 1.9 + 47.7, 3, 2.10, 0.50),
    sf_fbm(p * 1.9 + 83.1, 3, 2.10, 0.50)) * 1.10 - 0.55;
#else
  return vec3(0.0);
#endif
}

/** Continental plates. Contrast-stretched so the coastline gradient is steep. */
float sfContinents(vec3 p, vec3 w){
  float b = sf_fbm(p * 1.05 + w * 0.85, PLANET_CONT_OCT, 2.11, 0.53);
  return (b - 0.5) * 2.05 + 0.5;
}

/**
 * Mountain chains + coastline crenellation. Ridged noise gives the sharp linear
 * cordilleras that plain fbm cannot; the fine fbm term is what keeps the
 * shoreline believable when the planet fills the frame.
 */
float sfRelief(vec3 p, vec3 w){
  float r = sf_ridge(p * 3.30 + w * 1.20, PLANET_RIDGE_OCT);
  float d = sf_fbm(p * 13.0 + w * 0.4, PLANET_DETAIL_OCT, 2.30, 0.50) - 0.5;
  return r * 0.185 + d * 0.070;
}
`;

/**
 * The cloud field, shared verbatim by the cloud shell (to draw it) and by the
 * surface (to sample it a second time along the light ray, which is what makes
 * the deck cast a real soft shadow onto the ground).
 */
const GLSL_CLOUDS = /* glsl */ `
/** Cloud coverage in 0..1 for a point on the unit sphere in cloud-body space. */
float sfCloudField(vec3 p){
  float lat = clamp(p.y, -1.0, 1.0);
  float al = abs(lat);
  // Zonal shear: equatorial air runs ahead of polar air, which is what shreds
  // cloud masses into the long streaks real planets show.
  vec3 q = sfRotY(p, (1.0 - lat * lat) * 1.15 - 0.45);
  vec3 w = vec3(
    sf_fbm(q * 2.6 + 5.1, 3, 2.10, 0.50),
    sf_fbm(q * 2.6 + 19.7, 3, 2.10, 0.50),
    sf_fbm(q * 2.6 + 31.3, 3, 2.10, 0.50)) - 0.5;
  float d = sf_fbm(q * 2.2 + w * 1.6, PLANET_CLOUD_OCT, 2.17, 0.55);
  // Formation threshold per latitude band: ITCZ at the equator and the mid
  // latitude storm tracks form easily, the subtropical highs stay clear.
  float e0 = al / 0.12, e1 = (al - 0.72) / 0.16, e2 = (al - 0.43) / 0.13;
  float t = 0.545
    - 0.100 * exp(-e0 * e0)
    - 0.060 * exp(-e1 * e1)
    + 0.100 * exp(-e2 * e2)
    + 0.075 * smoothstep(0.86, 0.99, al);
  return smoothstep(t, t + 0.150, d);
}

/**
 * Cloud coverage seen from a surface point looking at the star: step along the
 * light ray to the cloud shell and sample there. Unit-sphere maths, so the
 * surface point is |n| = 1 and the shell is at |q| = shellR.
 */
float sfCloudShadow(vec3 n, vec3 L, float shellR, float spin){
  float b = dot(n, L);
  float t = -b + sqrt(max(b * b + shellR * shellR - 1.0, 0.0));
  return sfCloudField(sfRotY(normalize(n + L * t), spin));
}
`;

/** Vertex stage shared by every unit-sphere shell. */
const VERT_SPHERE = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vObj;
varying vec3 vWorld;
void main(){
  vObj = position;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorld = wp.xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  #include <logdepthbuf_vertex>
}
`;

// ---------------------------------------------------------------------------
// Surface
// ---------------------------------------------------------------------------

const FRAG_SURFACE = /* glsl */ `
#include <logdepthbuf_pars_fragment>
${GLSL_NOISE}
${GLSL_COMMON}
${GLSL_TERRAIN}
${GLSL_CLOUDS}

uniform vec3 uSunDir;        // unit, planet-local, points TO the star
uniform vec3 uSunIrradiance; // star colour * intensity
uniform vec3 uAmbient;       // cool nebula fill so the night side is not black
uniform vec3 uCamObj;        // camera in object space (unit-sphere units)
uniform float uSpin;
uniform float uCloudSpin;
uniform float uCloudShellR;
uniform float uSeaLevel;
uniform float uTime;
uniform float uCityGain;

varying vec3 vObj;
varying vec3 vWorld;

void main(){
  vec3 n = normalize(vObj);
  vec3 V = normalize(uCamObj - n);
  vec3 L = uSunDir;
  // Latitude is taken from the unspun normal: the spin is about +Y so it does
  // not move the climate bands, only the terrain under them.
  float al = abs(n.y);

  vec3 p = sfRotY(n, uSpin);

  vec3 w = sfTerrainWarp(p);
  float cont = sfContinents(p, w);
  // Relief is damped under the sea (only the coastline detail survives) so
  // ocean basins stay smooth and the shelf reads cleanly.
  float landMix = mix(0.35, 1.0, smoothstep(uSeaLevel - 0.06, uSeaLevel + 0.06, cont));
  float h = cont + sfRelief(p, w) * landMix;

  float land = smoothstep(uSeaLevel - 0.010, uSeaLevel + 0.010, h);
  float elev = max(h - uSeaLevel, 0.0) * 2.2;   // 0 at the shore, ~1 on peaks

  // --- terrain normal from the height derivative --------------------------
  vec3 nrm = n;
#if PLANET_NORMALS
  if (land > 0.002) {
    // Tangent frame on the sphere. eps is ~0.15 degrees of arc, i.e. a couple of
    // kilometres of ground — the scale the relief octaves actually live at.
    vec3 t = normalize(cross(abs(n.y) > 0.95 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0), n));
    vec3 b = cross(n, t);
    const float eps = 0.0026;
    float hx = cont + sfRelief(sfRotY(normalize(n + t * eps), uSpin), w) * landMix;
    float hy = cont + sfRelief(sfRotY(normalize(n + b * eps), uSpin), w) * landMix;
    // Slope in height-units per radian of arc. The terrain field is normalised
    // to 0..1, so it has to be scaled down hard before it can perturb a unit
    // normal: at full strength the slopes exceed 60 degrees and mountain faces
    // light up across the whole night side.
    vec3 grad = (t * (hx - h) + b * (hy - h)) / eps;
    nrm = normalize(n - grad * 0.20 * land);
  }
#endif

  // --- biomes -------------------------------------------------------------
  // Humidity breaks the latitude bands up so nothing looks striped.
  float humid = sf_fbm(p * 2.2 + 17.0, PLANET_DETAIL_OCT, 2.10, 0.52);
  float dry = (al - 0.42) / 0.16;
  float arid = clamp(exp(-dry * dry) * 0.95 + (0.52 - humid) * 1.30, 0.0, 1.0);

  vec3 cJungle = sfSrgb(vec3(0.150, 0.235, 0.115));
  vec3 cTemper = sfSrgb(vec3(0.255, 0.310, 0.160));
  vec3 cBoreal = sfSrgb(vec3(0.190, 0.230, 0.175));
  vec3 cDesert = sfSrgb(vec3(0.640, 0.520, 0.330));
  vec3 cRock   = sfSrgb(vec3(0.360, 0.335, 0.300));
  vec3 cSnow   = sfSrgb(vec3(0.900, 0.930, 0.960));
  vec3 cShelf  = sfSrgb(vec3(0.075, 0.290, 0.330));
  vec3 cAbyss  = sfSrgb(vec3(0.050, 0.115, 0.260));

  vec3 veg = mix(cJungle, cTemper, smoothstep(0.10, 0.55, al));
  veg = mix(veg, cBoreal, smoothstep(0.60, 0.88, al));
  vec3 ground = mix(veg, cDesert, arid);
  ground = mix(ground, cRock, smoothstep(0.26, 0.52, elev) * 0.85);
  // Snow line drops toward the poles. Kept high so permanent snow is confined
  // to real summits instead of frosting every hill.
  float snowLine = 0.98 - al * 0.62;
  ground = mix(ground, cSnow, smoothstep(snowLine, snowLine + 0.09, elev));

  // Shelves are a narrow fringe; everything else drops to abyssal blue fast,
  // otherwise the whole ocean reads as one flat turquoise sheet.
  float depth = clamp((uSeaLevel - h) * 7.5, 0.0, 1.0);
  vec3 sea = mix(cShelf, cAbyss, smoothstep(0.012, 0.16, depth));

  vec3 albedo = mix(sea, ground, land);

  // Ice caps: jittered so the margin is ragged, and they reach further over
  // ocean (sea ice) than over warm land.
  float iceEdge = al + (sf_fbm(p * 6.0 + 3.7, 3, 2.1, 0.5) - 0.5) * 0.11 + elev * 0.06;
  float ice = smoothstep(0.895, 0.968, iceEdge) * mix(0.95, 1.0, land);
  albedo = mix(albedo, cSnow, ice);

  // --- direct light -------------------------------------------------------
  float ndl = dot(nrm, L);
  float gnl = dot(n, L);             // geometric term, drives night/atmosphere
  // Wrap the terminator: the atmosphere really does light the ground well past
  // the geometric edge, and without this the day/night boundary reads as a
  // stencil cut rather than a scattering gradient.
  float diff = clamp((ndl + 0.14) / 1.14, 0.0, 1.0);

  // Terminator light has crossed a huge air mass, so it is both reddened AND
  // dimmed (the 0.30). Reddening alone paints a saturated orange stripe across
  // the disc instead of reading as a sunset.
  vec3 sunset = sfSrgb(vec3(1.0, 0.60, 0.34)) * 0.30;
  vec3 sunTint = mix(sunset, vec3(1.0), smoothstep(-0.060, 0.130, gnl));

  float shadow = 1.0;
  if (gnl > -0.16) {
    float fade = smoothstep(-0.16, 0.02, gnl);
    shadow = 1.0 - sfCloudShadow(n, L, uCloudShellR, uCloudSpin) * 0.70 * fade;
  }

  vec3 irr = uSunIrradiance * sunTint * shadow;
  vec3 color = albedo * (1.0 / SF_PI) * irr * diff;
  color += albedo * uAmbient;

  // Ocean glint. Roughness is modulated by a wind field so the highlight breaks
  // into a real sun-glitter patch instead of a plastic dot.
  // The early-out has to fade the term to zero before it closes, or the glint
  // stops dead along a straight line at the terminator.
  if (land < 0.98 && gnl > -0.22) {
    float wind = sf_fbm(p * 9.0 + uTime * 0.004, 3, 2.1, 0.5);
    float rough = mix(0.300 + wind * 0.20, 0.65, land);
    float spec = sfGGX(n, V, L, rough) * mix(1.0, 0.04, land) * (1.0 - ice);
    color += spec * irr * 0.55 * smoothstep(-0.22, -0.02, gnl);
  }

  // --- night side ---------------------------------------------------------
  float night = smoothstep(0.10, -0.11, gnl);
  if (night > 0.001) {
#if PLANET_CITY
    // Population density: heavily coastal, thinning inland, none on ice, in
    // deserts or above the tree line.
    float coastBand = exp(-(elev / 0.085) * (elev / 0.085));
    float habit = (1.0 - ice) * (1.0 - smoothstep(0.76, 0.95, al)) * (1.0 - arid * 0.65);
    float pop = land * habit * (coastBand * 0.90 + 0.10);
    // Two scales: regional clustering, then discrete settlement dots.
    float region = sf_fbm(p * 34.0, 3, 2.2, 0.55);
    float dots = sf_noise(p * 165.0);
    float cities = smoothstep(0.56, 0.79, region) * smoothstep(0.60, 0.95, dots);
    vec3 sodium = sfSrgb(vec3(1.0, 0.76, 0.45));
    vec3 mercury = sfSrgb(vec3(0.72, 0.86, 1.0));
    vec3 lampC = mix(sodium, mercury, smoothstep(0.74, 0.94, dots));
    color += lampC * cities * pop * night * uCityGain * (1.0 - ice) * shadow;
#endif

    // Auroral oval: a curtained ring around the magnetic latitude, drifting.
    float ao = (al - 0.910) / 0.045;
    float band = exp(-ao * ao);
    if (band > 0.004) {
      vec3 ap = vec3(p.x * 7.0, p.y * 26.0 + uTime * 0.02, p.z * 7.0);
      float curt = sf_fbm(ap, 4, 2.20, 0.55);
      // night squared: the oval must not bleed into the twilight band, where it
      // would read as a green stain rather than an aurora.
      float a = band * smoothstep(0.44, 0.80, curt) * night * night;
      vec3 aurC = mix(sfSrgb(vec3(0.16, 1.0, 0.50)), sfSrgb(vec3(0.42, 0.30, 0.95)),
                      smoothstep(0.66, 0.95, curt));
      color += aurC * a * 0.13;
    }
  }

  gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
  #include <logdepthbuf_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Cloud shell
// ---------------------------------------------------------------------------

const FRAG_CLOUD = /* glsl */ `
#include <logdepthbuf_pars_fragment>
${GLSL_NOISE}
${GLSL_COMMON}
${GLSL_CLOUDS}

uniform vec3 uSunDir;
uniform vec3 uSunIrradiance;
uniform vec3 uAmbient;
uniform vec3 uCamObj;
uniform float uCloudSpin;
uniform float uOpacity;

varying vec3 vObj;
varying vec3 vWorld;

void main(){
  vec3 n = normalize(vObj);
  vec3 V = normalize(uCamObj - n);
  vec3 L = uSunDir;

  float cov = sfCloudField(sfRotY(n, uCloudSpin));
  if (cov <= 0.002) discard;

  float ndl = dot(n, L);
  float nv = max(dot(n, V), 0.0);

  // Slant path: away from the sub-camera point we look through more cloud, so
  // the deck thickens. Capped, because an uncapped 1/nv makes the shell fully
  // opaque and pure white right at the silhouette.
  float slant = min(1.0 / max(nv, 0.22), 2.2);
  float alpha = clamp(1.0 - exp(-cov * 2.4 * slant), 0.0, 1.0) * uOpacity;
  // The limb belongs to the atmosphere, not to the cloud deck: fade the shell
  // out edge-on so it cannot draw a hard white ring around the planet.
  alpha *= smoothstep(0.0, 0.22, nv);

  // Thick cloud is a strong forward scatterer: a bright silver lining wherever
  // the star is behind the deck relative to the eye.
  float mu = dot(V, L);
  float fwd = pow(clamp(mu, 0.0, 1.0), 5.0);
  float lit = clamp((ndl + 0.16) / 1.16, 0.0, 1.0);
  // Multiple scattering inside the deck flattens the falloff.
  float ms = mix(lit, sqrt(lit), 0.30);

  vec3 sunset = sfSrgb(vec3(1.0, 0.56, 0.30)) * 0.34;
  vec3 tint = mix(sunset, vec3(1.0), smoothstep(-0.05, 0.14, ndl));
  vec3 body = vec3(0.74, 0.76, 0.82);

  vec3 color = body * uSunIrradiance * tint * (1.0 / SF_PI) * (ms * 0.62 + fwd * 0.22);
  color += body * uAmbient * 1.4;

  gl_FragColor = vec4(max(color, vec3(0.0)), alpha);
  #include <logdepthbuf_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Atmosphere — analytic single scattering
// ---------------------------------------------------------------------------

const FRAG_ATMO = /* glsl */ `
#include <logdepthbuf_pars_fragment>
${GLSL_COMMON}

uniform vec3 uCenter;         // planet centre, world space
uniform vec3 uSunWorld;       // unit, world space, points TO the star
uniform vec3 uSunIrradiance;
uniform vec3 uBetaR;          // Rayleigh coefficients, per planet radius
uniform float uBetaM;         // Mie coefficient, per planet radius
uniform float uHR;            // Rayleigh scale height, fraction of shell depth
uniform float uHM;            // Mie scale height, fraction of shell depth
uniform float uMieG;
uniform float uSurfR;
uniform float uAtmoR;
uniform float uExposure;

varying vec3 vObj;
varying vec3 vWorld;

void main(){
  // The whole integration runs in units of planet radii centred on the planet.
  // That keeps every exp() argument in a sane range even though the body is
  // ~1e6 m across and the camera is ~3.5e6 m away.
  vec3 ro = (cameraPosition - uCenter) / uSurfR;
  vec3 rd = normalize(vWorld - cameraPosition);
  float ra = uAtmoR / uSurfR;
  float thick = ra - 1.0;

  vec2 ta = sfRaySphere(ro, rd, ra);
  if (ta.y <= 0.0) discard;
  float t0 = max(ta.x, 0.0);
  float t1 = ta.y;
  // Stop the march at the ground so the shell also lays correct aerial haze
  // over the lit disc rather than only ringing the limb.
  vec2 tp = sfRaySphere(ro, rd, 1.0);
  if (tp.y > 0.0 && tp.x > 0.0) t1 = min(t1, tp.x);
  if (t1 <= t0 + 1e-6) discard;

  float seg = (t1 - t0) / float(PLANET_ATMO_VIEW);
  vec3 stepV = rd * seg;
  // Interleaved-gradient dither: trades ray-march banding for fine noise, which
  // the bloom pass swallows.
  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  vec3 sp = ro + rd * (t0 + seg * jitter);

  float odR = 0.0, odM = 0.0;      // optical depth accumulated along the eye ray
  vec3 inR = vec3(0.0), inM = vec3(0.0);

  for (int i = 0; i < PLANET_ATMO_VIEW; i++){
    float alt = clamp((length(sp) - 1.0) / thick, 0.0, 1.0);
    float dR = exp(-alt / uHR) * seg;
    float dM = exp(-alt / uHM) * seg;
    odR += dR;
    odM += dM;

    // Soft planet shadow: distance of the light ray from the planet centre.
    // b < 0 means the closest approach lies ahead of the sample, i.e. the body
    // can actually occlude it. Both factors must ramp smoothly - a hard branch
    // on the sign of b draws a dead-straight seam down the terminator, because
    // dc is still ~1 there and the occlusion would jump from 0 to ~0.8.
    float b = dot(sp, uSunWorld);
    float dc = sqrt(max(dot(sp, sp) - b * b, 0.0));
    float behind = smoothstep(0.0, -0.16, b);
    float shade = 1.0 - (1.0 - smoothstep(0.980, 1.030, dc)) * behind;

    if (shade > 0.002) {
      // Optical depth from the sample out to space along the light ray.
      vec2 tl = sfRaySphere(sp, uSunWorld, ra);
      float lseg = max(tl.y, 0.0) / float(PLANET_ATMO_LIGHT);
      vec3 lp = sp + uSunWorld * (lseg * 0.5);
      float lR = 0.0, lM = 0.0;
      for (int j = 0; j < PLANET_ATMO_LIGHT; j++){
        float la = clamp((length(lp) - 1.0) / thick, 0.0, 1.0);
        lR += exp(-la / uHR) * lseg;
        lM += exp(-la / uHM) * lseg;
        lp += uSunWorld * lseg;
      }
      // Transmittance star -> sample -> eye. The 1.1 on Mie is the usual
      // extinction-over-scattering fudge for aerosols.
      vec3 tr = exp(-(uBetaR * (odR + lR) + uBetaM * 1.1 * (odM + lM)));
      inR += tr * dR * shade;
      inM += tr * dM * shade;
    }
    sp += stepV;
  }

  float mu = dot(rd, uSunWorld);
  // Rayleigh phase, normalised over the sphere.
  float pR = 3.0 / (16.0 * SF_PI) * (1.0 + mu * mu);
  // Henyey-Greenstein-ish Cornette-Shanks Mie phase: the forward lobe is what
  // makes the rim blaze when the star sits behind the planet.
  float g = uMieG;
  float pM = 3.0 / (8.0 * SF_PI) * ((1.0 - g * g) * (1.0 + mu * mu)) /
             ((2.0 + g * g) * pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5));

  vec3 color = uSunIrradiance * uExposure * (inR * uBetaR * pR + inM * uBetaM * pM);

  gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
  #include <logdepthbuf_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Rings
// ---------------------------------------------------------------------------

const VERT_RING = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vObj;
varying vec3 vWorld;
varying vec3 vNrmW;
void main(){
  vObj = position;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorld = wp.xyz;
  vNrmW = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  #include <logdepthbuf_vertex>
}
`;

const FRAG_RING = /* glsl */ `
#include <logdepthbuf_pars_fragment>
${GLSL_NOISE}
${GLSL_COMMON}

uniform vec3 uCenter;
uniform vec3 uSunWorld;
uniform vec3 uSunIrradiance;
uniform vec3 uAmbient;
uniform vec3 uDust;
uniform float uSurfR;
uniform float uInner;
uniform float uOuter;
uniform float uTau;
uniform float uSeed;
uniform vec3 uGaps;     // normalised radii of the major divisions
uniform vec3 uGapW;     // their half widths

varying vec3 vObj;
varying vec3 vWorld;
varying vec3 vNrmW;

void main(){
  // RingGeometry lives in its own XY plane, so the radial coordinate is just
  // the object-space length. No UVs needed.
  float r = length(vObj.xy);
  float u = (r - uInner) / max(uOuter - uInner, 1.0);
  if (u < 0.0 || u > 1.0) discard;

  // Banding: three octaves of 1D-ish noise plus hard-edged divisions.
  vec3 s = vec3(uSeed, 0.0, 0.0);
  float d = sf_fbm(vec3(u * 7.0, 0.0, 0.0) + s, 5, 2.30, 0.55);
  d = d * 0.75 + sf_fbm(vec3(u * 31.0, 0.0, 0.0) + s * 1.7, 3, 2.10, 0.50) * 0.25;
  d = smoothstep(0.34, 0.72, d);
  // Divisions and the soft inner/outer margins.
  d *= smoothstep(uGapW.x, uGapW.x * 2.4, abs(u - uGaps.x));
  d *= smoothstep(uGapW.y, uGapW.y * 2.4, abs(u - uGaps.y));
  d *= smoothstep(uGapW.z, uGapW.z * 2.4, abs(u - uGaps.z));
  d *= smoothstep(0.0, 0.10, u) * (1.0 - smoothstep(0.86, 1.0, u));
  if (d <= 0.002) discard;

  vec3 N = normalize(vNrmW);
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 L = uSunWorld;
  float nl = abs(dot(N, L));
  float nv = abs(dot(N, V));

  // Grazing views punch through more dust, so the bands go opaque at the ansae.
  float tau = d * uTau / max(nv, 0.17);
  float alpha = 1.0 - exp(-tau);

  float mu = dot(V, L);
  float fwd = pow(clamp(mu, 0.0, 1.0), 6.0);        // diffraction forward lobe
  float back = pow(clamp(-mu, 0.0, 1.0), 3.0);      // opposition surge

  // Lit from the eye's side -> we see reflected light. Lit from behind -> we see
  // light transmitted through the dust, which darkens the dense bands.
  float sameSide = step(0.0, dot(N, L) * dot(N, V));
  vec3 refl = uDust * (nl * 0.80 + 0.05 + back * 0.28);
  vec3 trans = uDust * (0.22 + fwd * 2.00) * exp(-d * 2.2);
  vec3 color = mix(trans, refl, sameSide) * uSunIrradiance * (1.0 / SF_PI);

  // The planet's own shadow, cut in with a penumbra. Same continuity rule as
  // the atmosphere: ramp on both the "behind the planet" and "inside the
  // shadow cylinder" tests so the edge cannot become a straight hard cut.
  vec3 sp = (vWorld - uCenter) / uSurfR;
  float b = dot(sp, L);
  float dc = sqrt(max(dot(sp, sp) - b * b, 0.0));
  float behind = smoothstep(0.0, -0.35, b);
  float shade = 1.0 - (1.0 - smoothstep(0.960, 1.090, dc)) * behind;
  color *= mix(0.045, 1.0, shade);
  color += uDust * uAmbient * 0.5;

  gl_FragColor = vec4(max(color, vec3(0.0)), alpha);
  #include <logdepthbuf_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Moons
// ---------------------------------------------------------------------------

const FRAG_MOON = /* glsl */ `
#include <logdepthbuf_pars_fragment>
${GLSL_NOISE}
${GLSL_COMMON}

uniform vec3 uSunDir;         // planet-local, unit
uniform vec3 uSunIrradiance;
uniform vec3 uAmbient;
uniform vec3 uCamObj;
uniform vec3 uTintA;
uniform vec3 uTintB;
uniform float uSpin;
uniform float uSeed;

varying vec3 vObj;
varying vec3 vWorld;

/**
 * Crater field: distance to jittered feature points in a 3D lattice, shaped into
 * a bowl -> raised rim -> ejecta blanket profile and accumulated so overlapping
 * impacts of different ages layer the way a real regolith does.
 */
float sfCraters(vec3 p, float scale, float salt){
  vec3 q = p * scale + salt;
  vec3 ip = floor(q);
  vec3 fp = fract(q);
  float acc = 0.0;
  for (int x = -1; x <= 1; x++){
    for (int y = -1; y <= 1; y++){
      for (int z = -1; z <= 1; z++){
        vec3 o = vec3(float(x), float(y), float(z));
        vec3 rnd = sf_hash33(ip + o + salt) * 0.5 + 0.5;
        float dist = length(fp - (o + rnd));
        // Radius stays under half a cell so the 3x3x3 neighbourhood is enough.
        float rad = 0.16 + 0.30 * rnd.x;
        float x01 = dist / rad;
        if (x01 < 1.70) {
          float prof = (x01 < 1.0)
            ? (-0.55 * sqrt(max(1.0 - x01 * x01, 0.0)) + 0.90 * pow(x01, 6.0))
            : (0.90 * exp(-(x01 - 1.0) * (x01 - 1.0) * 14.0));
          prof *= smoothstep(1.70, 1.00, x01);
          acc += prof * (0.35 + 0.65 * rnd.y);
        }
      }
    }
  }
  return acc;
}

/** Total surface height: big basins, small craters, and regolith grain. */
float sfMoonHeight(vec3 p){
  float h = sfCraters(p, 3.6, uSeed) * 1.00;
#if PLANET_MOON_OCT > 1
  h += sfCraters(p, 11.5, uSeed + 4.0) * 0.34;
#endif
  h += (sf_fbm(p * 26.0, 3, 2.1, 0.5) - 0.5) * 0.18;
  return h;
}

void main(){
  vec3 n = normalize(vObj);
  vec3 V = normalize(uCamObj - n);
  vec3 L = uSunDir;
  vec3 p = sfRotY(n, uSpin);

  float h = sfMoonHeight(p);

  // Normal from the height derivative in the sphere tangent frame.
  vec3 t = normalize(cross(abs(n.y) > 0.95 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0), n));
  vec3 b = cross(n, t);
  const float eps = 0.010;
  float hx = sfMoonHeight(sfRotY(normalize(n + t * eps), uSpin));
  float hy = sfMoonHeight(sfRotY(normalize(n + b * eps), uSpin));
  vec3 grad = (t * (hx - h) + b * (hy - h)) / eps;
  vec3 nrm = normalize(n - grad * 0.05);

  // Maria: low-frequency basaltic flooding that also erases small craters.
  float mare = smoothstep(0.50, 0.63, sf_fbm(p * 1.7 + uSeed, 4, 2.10, 0.52));
  vec3 albedo = mix(uTintA, uTintB, mare);
  albedo *= 0.86 + 0.28 * sf_fbm(p * 8.0 + uSeed * 2.0, 3, 2.10, 0.50);
  // Fresh ejecta is brighter than the surrounding regolith.
  albedo *= 1.0 + clamp(h, 0.0, 1.0) * 0.35;

  // Minnaert: airless bodies backscatter, which is why a full moon looks like a
  // flat disc instead of a shaded ball. Lambert alone reads like plastic.
  float nl = max(dot(nrm, L), 0.0);
  float nv = max(dot(nrm, V), 1e-3);
  const float k = 0.68;
  float diff = pow(nl, k) * pow(nv, k - 1.0);
  // Cavity shadowing so crater floors sit dark near the terminator.
  float cav = clamp(1.0 - max(-h, 0.0) * 0.9, 0.25, 1.0);

  vec3 color = albedo * (1.0 / SF_PI) * uSunIrradiance * diff * cav;
  color += albedo * uAmbient * 0.8;

  gl_FragColor = vec4(max(color, vec3(0.0)), 1.0);
  #include <logdepthbuf_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ---------------------------------------------------------------------------
// Quality -> shader defines
// ---------------------------------------------------------------------------

/** Octave counts and march step counts per quality preset. */
function shaderDefines(q: QualitySettings): Record<string, number> {
  const p = q.preset;
  return {
    PLANET_WARP: p >= 1 ? 1 : 0,
    PLANET_NORMALS: p >= 1 ? 1 : 0,
    PLANET_CITY: p >= 1 ? 1 : 0,
    PLANET_CONT_OCT: [4, 5, 6, 7][p],
    PLANET_RIDGE_OCT: [3, 4, 5, 6][p],
    PLANET_DETAIL_OCT: [2, 3, 4, 5][p],
    PLANET_CLOUD_OCT: [3, 4, 5, 6][p],
    PLANET_ATMO_VIEW: [6, 8, 11, 14][p],
    PLANET_ATMO_LIGHT: [3, 4, 5, 6][p],
    PLANET_MOON_OCT: [1, 1, 2, 2][p],
  };
}

// ---------------------------------------------------------------------------
// Moon bookkeeping
// ---------------------------------------------------------------------------

interface MoonState {
  mesh: Mesh;
  mat: ShaderMaterial;
  /** Orbit radius in metres. */
  orbit: number;
  /** Orbital angular rate, rad/s. */
  rate: number;
  /** Phase at t = 0, radians. */
  phase: number;
  /** Orbit inclination, radians (about the local X axis). */
  incl: number;
  /** Body spin rate, rad/s. */
  spin: number;
}

/** Options for composing the backdrop. */
export interface PlanetOptions {
  /** Surface radius in metres. Default 900,000. */
  radius?: number;
  /** Distance from the world origin in metres. Default 3,500,000. */
  distance?: number;
  /** Set false to skip the ring system. Default true. */
  rings?: boolean;
  /** Number of moons, 0..2. Default 2. */
  moons?: number;
}

// ---------------------------------------------------------------------------
// Planet
// ---------------------------------------------------------------------------

/**
 * The hero planet: surface + clouds + scattering atmosphere + optional rings +
 * moons, parented under one tilted group. Purely a backdrop — it never reads or
 * writes the simulation, it just needs `RenderContext.time` to spin.
 */
export class Planet implements RenderSystem {
  /** World position of the planet centre, so the camera can compose around it. */
  readonly position = new Vector3();
  /** Surface radius in metres. */
  readonly radius: number;

  private readonly scene: Scene;
  private readonly group = new Group();
  /**
   * Inverse of the group's world matrix. Per-instance (not module scratch) so a
   * second Planet cannot stomp the first one's transform, and allocated once so
   * `update` stays allocation-free.
   */
  private readonly invGroup = new Matrix4();

  private readonly geoSurface: SphereGeometry;
  private readonly geoAtmo: SphereGeometry;
  private readonly geoMoon: SphereGeometry;
  private readonly geoRing: RingGeometry | null;

  private readonly surfaceMat: ShaderMaterial;
  private readonly cloudMat: ShaderMaterial;
  private readonly atmoMat: ShaderMaterial;
  private readonly ringMat: ShaderMaterial | null;

  private readonly surfaceMesh: Mesh;
  private readonly cloudMesh: Mesh;
  private readonly atmoMesh: Mesh;
  private readonly ringMesh: Mesh | null;

  private readonly moons: MoonState[] = [];

  private quality: QualitySettings;
  /** True while the camera is inside the scattering shell (flips the cull side). */
  private insideAtmo = false;

  constructor(scene: Scene, rng: Rng, quality: QualitySettings, opts?: PlanetOptions) {
    this.scene = scene;
    this.quality = quality;
    const R = opts?.radius ?? DEFAULT_RADIUS;
    const dist = opts?.distance ?? DEFAULT_DISTANCE;
    this.radius = R;

    // --- placement --------------------------------------------------------
    _sunWorld.set(CONFIG.sunDir[0], CONFIG.sunDir[1], CONFIG.sunDir[2]).normalize();
    const dir = pickPlanetDirection(rng, _sunWorld);
    this.position.copy(dir).multiplyScalar(dist);
    this.group.position.copy(this.position);

    // Axial tilt: a randomised but modest obliquity, so the ice caps and the
    // ring plane read at an angle rather than edge-on.
    const tilt = rng.range(0.12, 0.42);
    const tiltAz = rng.range(0, Math.PI * 2);
    _tmp.set(Math.cos(tiltAz), 0, Math.sin(tiltAz)).normalize();
    this.group.quaternion.setFromAxisAngle(_tmp, tilt);
    this.group.updateMatrixWorld(true);
    this.invGroup.copy(this.group.matrixWorld).invert();

    // Star direction expressed in the planet's local frame — constant, so it is
    // computed once here rather than every frame.
    _quat.copy(this.group.quaternion).invert();
    _sunLocal.copy(_sunWorld).applyQuaternion(_quat).normalize();

    const sunCol = new Color(CONFIG.sunColour).convertSRGBToLinear();
    const irradiance = new Vector3(
      sunCol.r * CONFIG.sunIntensity,
      sunCol.g * CONFIG.sunIntensity,
      sunCol.b * CONFIG.sunIntensity,
    );
    const fill = new Color(CONFIG.fillColour).convertSRGBToLinear();
    const amb = new Color(CONFIG.ambientColour).convertSRGBToLinear();
    const ambient = new Vector3(
      fill.r * CONFIG.fillIntensity * 0.35 + amb.r * CONFIG.ambientIntensity,
      fill.g * CONFIG.fillIntensity * 0.35 + amb.g * CONFIG.ambientIntensity,
      fill.b * CONFIG.fillIntensity * 0.35 + amb.b * CONFIG.ambientIntensity,
    );

    const defines = shaderDefines(quality);

    // --- surface ----------------------------------------------------------
    // Unit spheres scaled per shell so every shader works in unit-sphere space.
    this.geoSurface = new SphereGeometry(1, 192, 96);
    this.geoAtmo = new SphereGeometry(1, 128, 64);
    this.geoMoon = new SphereGeometry(1, 64, 32);

    this.surfaceMat = new ShaderMaterial({
      defines: { ...defines },
      uniforms: {
        uSunDir: { value: _sunLocal.clone() },
        uSunIrradiance: { value: irradiance.clone() },
        uAmbient: { value: ambient.clone() },
        uCamObj: { value: new Vector3(0, 0, 4) },
        uSpin: { value: 0 },
        uCloudSpin: { value: 0 },
        uCloudShellR: { value: CLOUD_ALT },
        uSeaLevel: { value: rng.range(0.495, 0.545) },
        uTime: { value: 0 },
        uCityGain: { value: 3.2 },
      },
      vertexShader: VERT_SPHERE,
      fragmentShader: FRAG_SURFACE,
      side: FrontSide,
      transparent: false,
      depthWrite: true,
    });
    this.surfaceMesh = new Mesh(this.geoSurface, this.surfaceMat);
    this.surfaceMesh.name = 'planet.surface';
    this.surfaceMesh.scale.setScalar(R);
    this.surfaceMesh.renderOrder = -6;
    this.group.add(this.surfaceMesh);

    // --- clouds -----------------------------------------------------------
    this.cloudMat = new ShaderMaterial({
      defines: { ...defines },
      uniforms: {
        uSunDir: { value: _sunLocal.clone() },
        uSunIrradiance: { value: irradiance.clone() },
        uAmbient: { value: ambient.clone() },
        uCamObj: { value: new Vector3(0, 0, 4) },
        uCloudSpin: { value: 0 },
        uOpacity: { value: 0.94 },
      },
      vertexShader: VERT_SPHERE,
      fragmentShader: FRAG_CLOUD,
      side: FrontSide,
      transparent: true,
      depthWrite: false,
      blending: NormalBlending,
    });
    this.cloudMesh = new Mesh(this.geoSurface, this.cloudMat);
    this.cloudMesh.name = 'planet.clouds';
    this.cloudMesh.scale.setScalar(R * CLOUD_ALT);
    this.cloudMesh.renderOrder = -5;
    this.group.add(this.cloudMesh);

    // --- atmosphere -------------------------------------------------------
    // Coefficients are expressed per planet radius; the blue/red ratio is the
    // usual 1/lambda^4 split, scaled so the vertical optical depth is thin and
    // the limb (~29x longer) saturates.
    this.atmoMat = new ShaderMaterial({
      defines: { ...defines },
      uniforms: {
        uCenter: { value: this.position.clone() },
        uSunWorld: { value: _sunWorld.clone() },
        uSunIrradiance: { value: irradiance.clone() },
        uBetaR: { value: new Vector3(1.95, 4.55, 9.80) },
        uBetaM: { value: 3.4 },
        uHR: { value: 0.240 },
        uHM: { value: 0.130 },
        uMieG: { value: 0.80 },
        uSurfR: { value: R },
        uAtmoR: { value: R * ATMO_ALT },
        uExposure: { value: 1.9 },
      },
      vertexShader: VERT_SPHERE,
      fragmentShader: FRAG_ATMO,
      // Front faces: the camera lives far outside the shell, and marching from
      // the front intersection is what lets the same pass lay haze over the disc
      // as well as ring the limb. `update` flips to BackSide if the camera ever
      // enters the shell.
      side: FrontSide,
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending,
    });
    this.atmoMesh = new Mesh(this.geoAtmo, this.atmoMat);
    this.atmoMesh.name = 'planet.atmosphere';
    this.atmoMesh.scale.setScalar(R * ATMO_ALT);
    this.atmoMesh.renderOrder = -3;
    this.group.add(this.atmoMesh);

    // --- rings ------------------------------------------------------------
    if (opts?.rings !== false) {
      const inner = R * rng.range(1.34, 1.44);
      const outer = inner * rng.range(1.55, 1.78);
      this.geoRing = new RingGeometry(inner, outer, 256, 3);
      this.ringMat = new ShaderMaterial({
        defines: { ...defines },
        uniforms: {
          uCenter: { value: this.position.clone() },
          uSunWorld: { value: _sunWorld.clone() },
          uSunIrradiance: { value: irradiance.clone() },
          uAmbient: { value: ambient.clone() },
          uDust: { value: new Vector3(0.34, 0.31, 0.27) },
          uSurfR: { value: R },
          uInner: { value: inner },
          uOuter: { value: outer },
          uTau: { value: rng.range(0.30, 0.55) },
          uSeed: { value: rng.range(0, 40) },
          uGaps: {
            value: new Vector3(rng.range(0.20, 0.31), rng.range(0.46, 0.58), rng.range(0.70, 0.80)),
          },
          uGapW: {
            value: new Vector3(rng.range(0.006, 0.014), rng.range(0.010, 0.022), rng.range(0.004, 0.010)),
          },
        },
        vertexShader: VERT_RING,
        fragmentShader: FRAG_RING,
        side: DoubleSide,
        transparent: true,
        depthWrite: false,
        blending: NormalBlending,
      });
      this.ringMesh = new Mesh(this.geoRing, this.ringMat);
      this.ringMesh.name = 'planet.rings';
      // RingGeometry is built in XY; lay it into the planet's equatorial plane.
      this.ringMesh.rotation.x = -Math.PI / 2;
      this.ringMesh.renderOrder = -4;
      this.group.add(this.ringMesh);
    } else {
      this.geoRing = null;
      this.ringMat = null;
      this.ringMesh = null;
    }

    // --- moons ------------------------------------------------------------
    const moonCount = Math.max(0, Math.min(2, opts?.moons ?? 2));
    for (let i = 0; i < moonCount; i++) {
      const mr = R * (i === 0 ? rng.range(0.22, 0.29) : rng.range(0.12, 0.17));
      const tintA = new Color(0x8f8b83).convertSRGBToLinear();
      const tintB = new Color(0x4c4e54).convertSRGBToLinear();
      const mat = new ShaderMaterial({
        defines: { ...defines },
        uniforms: {
          uSunDir: { value: _sunLocal.clone() },
          uSunIrradiance: { value: irradiance.clone() },
          uAmbient: { value: ambient.clone() },
          uCamObj: { value: new Vector3(0, 0, 40) },
          uTintA: { value: new Vector3(tintA.r, tintA.g, tintA.b) },
          uTintB: { value: new Vector3(tintB.r, tintB.g, tintB.b) },
          uSpin: { value: 0 },
          uSeed: { value: rng.range(0, 12) },
        },
        vertexShader: VERT_SPHERE,
        fragmentShader: FRAG_MOON,
        side: FrontSide,
        transparent: false,
        depthWrite: true,
      });
      const mesh = new Mesh(this.geoMoon, mat);
      mesh.name = 'planet.moon' + i;
      mesh.scale.setScalar(mr);
      mesh.renderOrder = -6;
      this.group.add(mesh);
      // Orbits sit outside the rings; periods are long (20-45 min) so the moons
      // read as majestic rather than as spinning props.
      const orbit = R * (i === 0 ? rng.range(2.55, 2.85) : rng.range(3.05, 3.35));
      this.moons.push({
        mesh,
        mat,
        orbit,
        rate: (Math.PI * 2) / rng.range(1250, 2700) * (i === 0 ? 1 : -1),
        phase: rng.range(0, Math.PI * 2),
        incl: rng.range(-0.42, 0.42),
        spin: (Math.PI * 2) / rng.range(2600, 5200),
      });
    }

    this.group.matrixAutoUpdate = false;
    this.group.updateMatrix();
    this.group.updateMatrixWorld(true);
    scene.add(this.group);
  }

  /**
   * Advance the spin, feed the camera position into every shell and keep the
   * moons on their orbits. Allocation-free; `world` is unused because the
   * backdrop is not simulated.
   */
  update(ctx: RenderContext, world: World): void {
    void world;
    const t = ctx.time;

    // Camera in the planet's local frame — every shell shader works in local or
    // unit-sphere space, so this is the only transform needed per frame.
    _camLocal.copy(ctx.camera.position).applyMatrix4(this.invGroup);

    const spin = (t / SPIN_PERIOD) * Math.PI * 2;
    const cloudSpin = (t / CLOUD_PERIOD) * Math.PI * 2;

    const su = this.surfaceMat.uniforms;
    su.uSpin.value = spin;
    su.uCloudSpin.value = cloudSpin;
    su.uTime.value = t;
    (su.uCamObj.value as Vector3).copy(_camLocal).divideScalar(this.radius);

    const cu = this.cloudMat.uniforms;
    cu.uCloudSpin.value = cloudSpin;
    (cu.uCamObj.value as Vector3).copy(_camLocal).divideScalar(this.radius * CLOUD_ALT);

    // Flip the scattering shell's cull side if the camera ever crosses into it,
    // otherwise the front faces would be behind the near plane and vanish.
    const inside = _camLocal.lengthSq() < (this.radius * ATMO_ALT) ** 2;
    if (inside !== this.insideAtmo) {
      this.insideAtmo = inside;
      this.atmoMat.side = inside ? BackSide : FrontSide;
      this.atmoMat.needsUpdate = true;
    }

    for (let i = 0; i < this.moons.length; i++) {
      const m = this.moons[i];
      const a = m.phase + t * m.rate;
      const x = Math.cos(a) * m.orbit;
      const z = Math.sin(a) * m.orbit;
      // Inclination is a rotation of the orbit plane about the local X axis.
      const ci = Math.cos(m.incl);
      const si = Math.sin(m.incl);
      m.mesh.position.set(x, -z * si, z * ci);
      m.mat.uniforms.uSpin.value = t * m.spin;
      const mu = m.mat.uniforms.uCamObj.value as Vector3;
      mu.copy(_camLocal).sub(m.mesh.position).divideScalar(m.mesh.scale.x);
    }
  }

  /** Re-derive the shader octave/step budgets for a new preset. */
  setQuality(q: QualitySettings): void {
    if (q.preset === this.quality.preset) {
      this.quality = q;
      return;
    }
    this.quality = q;
    const d = shaderDefines(q);
    const mats: (ShaderMaterial | null)[] = [
      this.surfaceMat, this.cloudMat, this.atmoMat, this.ringMat,
    ];
    for (const m of this.moons) mats.push(m.mat);
    for (const m of mats) {
      if (!m) continue;
      m.defines = { ...d };
      m.needsUpdate = true;
    }
  }

  dispose(): void {
    this.scene.remove(this.group);
    const geos: (BufferGeometry | null)[] = [
      this.geoSurface, this.geoAtmo, this.geoMoon, this.geoRing,
    ];
    for (const g of geos) if (g) g.dispose();
    const mats: (ShaderMaterial | null)[] = [
      this.surfaceMat, this.cloudMat, this.atmoMat, this.ringMat,
    ];
    for (const m of this.moons) mats.push(m.mat);
    for (const m of mats) if (m) m.dispose();
    this.moons.length = 0;
  }
}

// ---------------------------------------------------------------------------
// Placement helper
// ---------------------------------------------------------------------------

/**
 * Choose a unit direction from the battlespace origin to the planet.
 *
 * The elevation is pinned low so the planet hangs under the fleet, and the
 * azimuth is searched (deterministically, 128 candidates) for the one whose
 * angle to the star lands closest to `TARGET_PHASE_DOT` — that is what
 * guarantees a gibbous disc with the terminator on screen instead of a flat
 * fully-lit ball or an unreadable crescent, whatever the seed.
 */
function pickPlanetDirection(rng: Rng, sun: Vector3): Vector3 {
  const elev = rng.range(-0.50, -0.14); // radians below the battle plane
  const y = Math.sin(elev);
  const r = Math.cos(elev);
  const start = rng.range(0, Math.PI * 2);
  const out = new Vector3(r, y, 0);
  let bestErr = Infinity;
  for (let i = 0; i < 128; i++) {
    const a = start + (i / 128) * Math.PI * 2;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    const d = x * sun.x + y * sun.y + z * sun.z;
    const err = Math.abs(d - TARGET_PHASE_DOT);
    if (err < bestErr) {
      bestErr = err;
      out.set(x, y, z);
    }
  }
  return out.normalize();
}
