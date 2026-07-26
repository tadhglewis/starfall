/**
 * RENDERER — the Stage.
 *
 * Owns the WebGL device, the scene graph root, the camera, the two lights the
 * art direction allows, and the post-processing chain. Everything else in the
 * game renders INTO this; nothing else touches the device.
 *
 * ---------------------------------------------------------------------------
 * WHY THE PIPELINE LOOKS LIKE THIS
 * ---------------------------------------------------------------------------
 * SCALE. The battlespace runs from a 1 m greeble on a fighter's spine to a
 * 40,000 km camera far plane. A conventional [near, far] depth buffer cannot
 * hold that: at far/near = 4e7 the first 99% of the buffer's precision is spent
 * inside the first few metres. So `logarithmicDepthBuffer` is MANDATORY here,
 * not a preference. It costs a per-fragment gl_FragDepth write (which disables
 * early-Z on some drivers) and it is still cheaper than the alternative, which
 * is a cascaded depth-range renderer.
 *
 * HDR. The scene is authored in linear radiance with no upper clamp: a sunlit
 * hull plate sits near 0.5, an engine core sits at 40+. Everything up to the
 * OutputPass therefore runs in a half-float target. Tone mapping and the sRGB
 * transfer happen exactly ONCE, in the OutputPass, at the very end. This is why
 * scene materials must not tone map themselves — three automatically disables
 * `TONE_MAPPING` for any material drawn into a render target, so the shader
 * chunks the world modules already include (`<tonemapping_fragment>`) become
 * no-ops inside the composer. Do not "fix" them.
 *
 * BLOOM IS A LIGHT SOURCE, NOT A FILTER. Homeworld's glow reads as physical
 * incandescence because only genuinely hot things glow. The threshold is kept
 * high (CONFIG.bloomThreshold, in LINEAR luminance — a bone-white sunlit plate
 * at 0.78 sRGB is only ~0.57 linear and stays out of it), so drives, beams,
 * impacts and lit windows are the only things that bleed. When they do, they
 * bleed generously and warm — the large mips are tinted toward amber so the
 * halo feels like hot gas rather than a lens smear.
 *
 * DEPTH FOR SOFT PARTICLES. The composer ping-pongs its two buffers and does
 * NOT reset the read/write assignment between frames, so which buffer the scene
 * lands in alternates with the parity of the swapping passes. A depth texture
 * bolted onto either of them would be clobbered by SMAA's blend pass on half
 * the frames. Instead the scene is rendered into a Stage-owned target that no
 * post pass ever writes to, then blitted into the chain. One extra fullscreen
 * triangle buys a depth attachment that is stable, readable for the whole
 * frame, and survives any pass reconfiguration.
 *
 * ---------------------------------------------------------------------------
 * PASS CHAIN (ultra)
 * ---------------------------------------------------------------------------
 *   ScenePass  ->  UnrealBloomPass  ->  filmic  ->  SMAAPass  ->  OutputPass
 *   linear HDR ....................................................|  sRGB 8bit
 *
 * Lower presets drop passes rather than weakening them — a cheap-looking bloom
 * is worse than no bloom.
 */

import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { Pass, FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';

import { CONFIG } from '../core/config';
import type { QualitySettings } from '../core/types';

// ---------------------------------------------------------------------------
// Module-scope scratch — `render` and `updateShadowFrustum` allocate nothing.
// ---------------------------------------------------------------------------

const WORLD_UP = new THREE.Vector3(0, 1, 0);

/** Shadow-camera basis, rebuilt in place every frustum update. */
const _sx = new THREE.Vector3();
const _sy = new THREE.Vector3();
const _sz = new THREE.Vector3();
const _snap = new THREE.Vector3();

/** Lowest preset that gets a scene depth texture (and therefore soft particles). */
const DEPTH_TEXTURE_MIN_PRESET = 2;

/**
 * Shadow coverage is clamped: the ortho box tracks the camera focus, and past
 * this radius the texels are so large the shadows read as mud. Beyond it we
 * keep sharp shadows on the ships the player is actually looking at and let the
 * far field go unshadowed, which nobody notices at that zoom.
 */
const SHADOW_RADIUS_MIN = 300;
const SHADOW_RADIUS_MAX = 9000;

// ---------------------------------------------------------------------------
// Filmic grade
// ---------------------------------------------------------------------------

/**
 * The grade pass. Runs in linear HDR, BEFORE tone mapping, and does five
 * things, all of them deliberately near the threshold of perception:
 *
 *   1. radius-scaled chromatic aberration — sells "this is a lens", 1-2 px
 *      at the corners and literally zero in the middle third of the frame;
 *   2. split toning — shadows pulled cool, highlights pulled warm, which is
 *      what separates a hull in shadow from the nebula behind it;
 *   3. a whisper of saturation and contrast around a 0.18 linear pivot;
 *   4. vignette, soft and late, to stop the eye walking off the frame;
 *   5. animated film grain plus an 8x8 Bayer dither.
 *
 * ON THE DITHER. The nebula is a 40-degree-wide gradient of near-black blues;
 * on an 8-bit display it WILL band no matter how clean the HDR path is. We are
 * upstream of the tone map here, so the dither has to be pre-compensated: one
 * display LSB corresponds to a linear step of roughly
 *
 *     d(linear)/d(display) * (1/255)  =  2.2/255 * display^1.2  ~=  0.0086 * sqrt(linear)
 *
 * hence the `sqrt(colour)` weighting below. A flat-amplitude dither would be
 * invisible in the highlights and a snowstorm in the shadows.
 */
const FILMIC_SHADER = {
  name: 'StarfallFilmicShader',

  defines: {} as Record<string, string>,

  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    /** Drawing-buffer size in device pixels. */
    uResolution: { value: new THREE.Vector2(1, 1) },
    /** Seconds since start; drives the grain only. */
    uTime: { value: 0 },
    /** Radial colour split at the frame corner, in UV units. */
    uAberration: { value: 0.00055 },
    /** Corner darkening, 0..1. */
    uVignette: { value: 0.26 },
    /** Normalised radius at which the vignette starts (1 = corner). */
    uVignetteSoft: { value: 0.34 },
    /** Multiplicative grain amplitude. */
    uGrain: { value: 0.03 },
    /** Split-tone strength, 0 = neutral. */
    uSplit: { value: 0.55 },
    /** Linear tint multiplied into the shadows. */
    uShadowTint: { value: new THREE.Vector3(0.86, 0.95, 1.14) },
    /** Linear tint multiplied into the highlights. */
    uHighlightTint: { value: new THREE.Vector3(1.1, 1.02, 0.9) },
    /** 1 = untouched. */
    uSaturation: { value: 1.05 },
    /** 1 = untouched; pivots on 0.18 linear (an 18% grey card). */
    uContrast: { value: 1.03 },
    /** Ordered-dither amplitude, expressed as ~1 LSB of the 8-bit output. */
    uDither: { value: 0.011 },
  },

  vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`,

  fragmentShader: /* glsl */ `
uniform sampler2D tDiffuse;
uniform vec2  uResolution;
uniform float uTime;
uniform float uAberration;
uniform float uVignette;
uniform float uVignetteSoft;
uniform float uGrain;
uniform float uSplit;
uniform vec3  uShadowTint;
uniform vec3  uHighlightTint;
uniform float uSaturation;
uniform float uContrast;
uniform float uDither;

varying vec2 vUv;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

// Recursive 2x2 -> 8x8 ordered dither. Four ALU ops per level, no lookup table,
// and the pattern is stable in screen space so it never crawls.
float sf_bayer2(vec2 a) { a = floor(a); return fract(a.x * 0.5 + a.y * a.y * 0.75); }
float sf_bayer4(vec2 a) { return sf_bayer2(a * 0.5) * 0.25 + sf_bayer2(a); }
float sf_bayer8(vec2 a) { return sf_bayer4(a * 0.5) * 0.25 + sf_bayer2(a); }

void main() {
  vec2 uv = vUv;
  // q spans -1..1 on each axis; |q| is 1.4142 at the corners.
  vec2 q = (uv - 0.5) * 2.0;
  float rn = length(q) * 0.70710678;   // 0 at centre, 1 at the corner

  // -- 1. chromatic aberration --------------------------------------------
  // Quadratic in radius, so the centre third of the frame is untouched and the
  // split only shows where a real lens would actually show it.
  #ifdef SF_CHROMA
    vec2 off = q * (uAberration * rn * rn);
    vec3 col = vec3(
      texture2D(tDiffuse, uv + off).r,
      texture2D(tDiffuse, uv).g,
      texture2D(tDiffuse, uv - off).b);
  #else
    vec3 col = texture2D(tDiffuse, uv).rgb;
  #endif
  col = max(col, vec3(0.0));

  float lum = dot(col, LUMA);
  // Reinhard-normalised luma: the grade weights need a bounded 0..1 handle even
  // though the input is unbounded HDR.
  float ln = lum / (1.0 + lum);

  // -- 2. split toning ------------------------------------------------------
  #ifdef SF_SPLIT
    float shadowW    = (1.0 - smoothstep(0.02, 0.42, ln)) * uSplit;
    float highlightW = smoothstep(0.45, 0.95, ln) * uSplit;
    col *= mix(vec3(1.0), uShadowTint, shadowW);
    col *= mix(vec3(1.0), uHighlightTint, highlightW);
  #endif

  // -- 3. saturation + contrast --------------------------------------------
  col = mix(vec3(lum), col, uSaturation);
  col = max(vec3(0.0), (col - 0.18) * uContrast + 0.18);

  // -- 4. vignette ----------------------------------------------------------
  col *= 1.0 - uVignette * smoothstep(uVignetteSoft, 1.0, rn);

  // -- 5. grain -------------------------------------------------------------
  // Multiplicative and biased into the low end: grain on a blown-out engine
  // core looks like a compression artefact, grain in the gas looks like film.
  #ifdef SF_GRAIN
    vec2 gp = uv * uResolution + fract(uTime * 61.0) * 311.7;
    float g = fract(sin(dot(gp, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    col *= 1.0 + g * uGrain * (0.30 + 0.70 * (1.0 - ln));
  #endif

  // -- 6. dither ------------------------------------------------------------
  col += (sf_bayer8(gl_FragCoord.xy) - 0.5) * uDither * sqrt(col);

  gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
}
`,
};

// ---------------------------------------------------------------------------
// ScenePass
// ---------------------------------------------------------------------------

/**
 * Draws the world into a Stage-owned half-float target (so the depth
 * attachment can be a texture the FX layers read next frame) and blits the
 * colour into the composer chain.
 *
 * With `target === null` it degenerates into a plain RenderPass: the scene goes
 * straight into the composer's read buffer and no blit happens. That is the
 * path used at low presets, where soft particles are off anyway.
 */
class ScenePass extends Pass {
  /** Off-chain scene target, or null to render straight into the chain. */
  target: THREE.WebGLRenderTarget | null = null;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.Camera;
  private readonly blitMaterial: THREE.ShaderMaterial;
  private readonly quad: FullScreenQuad;

  constructor(scene: THREE.Scene, camera: THREE.Camera) {
    super();
    this.scene = scene;
    this.camera = camera;
    // The scene render leaves its own result in `target`; this pass never hands
    // the composer a different buffer than it was given, so no swap.
    this.needsSwap = false;

    this.blitMaterial = new THREE.ShaderMaterial({
      name: 'StarfallSceneBlit',
      uniforms: { tDiffuse: { value: null } },
      vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`,
      fragmentShader: /* glsl */ `
uniform sampler2D tDiffuse;
varying vec2 vUv;
void main() { gl_FragColor = texture2D(tDiffuse, vUv); }
`,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
    });
    this.quad = new FullScreenQuad(this.blitMaterial);
  }

  /** Keeps the off-chain target (and its depth texture) matched to the buffer. */
  setSize(width: number, height: number): void {
    const t = this.target;
    if (t === null) return;
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    t.setSize(w, h);
    if (t.depthTexture !== null) {
      // RenderTarget.setSize does not touch the depth attachment's image, and a
      // stale size there means the depth texture is reallocated at the wrong
      // resolution on the next bind.
      t.depthTexture.image.width = w;
      t.depthTexture.image.height = h;
      t.depthTexture.needsUpdate = true;
    }
  }

  render(
    renderer: THREE.WebGLRenderer,
    _writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget,
    _deltaTime: number,
    _maskActive: boolean,
  ): void {
    const chainTarget = this.renderToScreen ? null : readBuffer;

    if (this.target === null) {
      renderer.setRenderTarget(chainTarget);
      renderer.render(this.scene, this.camera);
      return;
    }

    renderer.setRenderTarget(this.target);
    renderer.render(this.scene, this.camera);

    this.blitMaterial.uniforms.tDiffuse.value = this.target.texture;
    renderer.setRenderTarget(chainTarget);
    this.quad.render(renderer);
  }

  dispose(): void {
    this.quad.dispose();
    this.blitMaterial.dispose();
  }
}

// ---------------------------------------------------------------------------
// Stage
// ---------------------------------------------------------------------------

/**
 * The render device and everything bolted to it.
 *
 * Construction is cheap (no texture baking happens here); the heavy world
 * modules are built afterwards against `scene` and `renderer`. The consumer
 * drives exactly four methods per frame at most: `resize`, `updateShadowFrustum`,
 * `render` and — rarely — `setQuality`.
 */
export class Stage {
  /** The device. Antialiasing is off on purpose: SMAA does it in the chain. */
  readonly renderer: THREE.WebGLRenderer;
  /** Scene graph root. `scene.environment` is owned by the Backdrop, not by us. */
  readonly scene: THREE.Scene;
  /** The one camera. Near/far/fov come from CONFIG. */
  readonly camera: THREE.PerspectiveCamera;
  /** The single hard key light. Its direction is read back from `sun.position`. */
  readonly sun: THREE.DirectionalLight;
  /** Sky/ground fill so shadow sides are nebula-tinted instead of dead black. */
  readonly fill: THREE.HemisphereLight;
  /** The post chain. Rebuilt by `setQuality`; the instance itself is stable. */
  readonly composer: EffectComposer;

  private quality: QualitySettings;

  private readonly canvas: HTMLCanvasElement;
  private width = 1;
  private height = 1;

  /** Off-chain scene target carrying the depth attachment, or null. */
  private sceneTarget: THREE.WebGLRenderTarget | null = null;
  private _depthTexture: THREE.DepthTexture | null = null;

  private readonly scenePass: ScenePass;
  private readonly outputPass: OutputPass;
  private bloomPass: UnrealBloomPass | null = null;
  private filmicPass: ShaderPass | null = null;
  private smaaPass: SMAAPass | null = null;

  /** Uniform bag of `filmicPass`, cached so `render` does no lookups. */
  private filmicUniforms: { [name: string]: { value: any } } | null = null;

  /** Mip-0 scale for the bloom chain (UnrealBloomPass halves this again). */
  private bloomScale = 1;

  /**
   * Direction TO the sun, unit. Kept in sync with `sun.position`: the boot
   * sequence aims the key light by writing `sun.position` directly, and
   * `updateShadowFrustum` then moves that same position around the focus point,
   * so we re-read the direction whenever someone else has touched it.
   */
  private readonly sunDir = new THREE.Vector3();
  private readonly appliedSunPos = new THREE.Vector3();

  /** Last shadow box half-extent, so the ortho projection is rebuilt only on change. */
  private shadowRadius = -1;

  private contextLost = false;
  private readonly onContextLost: (e: Event) => void;
  private readonly onContextRestored: () => void;

  constructor(canvas: HTMLCanvasElement, quality: QualitySettings) {
    this.canvas = canvas;
    this.quality = quality;

    // -- device -------------------------------------------------------------
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      // Post handles AA. MSAA on the default framebuffer would also be thrown
      // away the moment we render through a composer target.
      antialias: false,
      alpha: false,
      // No stencil anywhere in the game; dropping it keeps the depth attachment
      // a clean 24/32-bit depth format instead of a packed depth-stencil.
      stencil: false,
      depth: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
      // MANDATORY. See the module header: 1 m to 4e7 m in one depth buffer.
      logarithmicDepthBuffer: true,
    });
    this.renderer.setClearColor(0x000000, 1);
    this.renderer.setPixelRatio(quality.pixelRatio);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = CONFIG.exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = quality.shadows;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.info.autoReset = true;

    // -- scene / camera -----------------------------------------------------
    this.scene = new THREE.Scene();
    // No background and no fog: the Backdrop owns the sky sphere, and fog at
    // these distances would fight the nebula sheets.
    this.scene.background = null;
    this.scene.fog = null;

    this.camera = new THREE.PerspectiveCamera(
      CONFIG.camFov, 1, CONFIG.camNear, CONFIG.camFar,
    );
    this.camera.position.set(0, 0, 1);
    this.scene.add(this.camera);

    // -- lighting -----------------------------------------------------------
    // Exactly two lights. Bounce, ambient and every specular highlight that is
    // not the key comes from `scene.environment` (the Backdrop's PMREM cube).
    this.sunDir.set(CONFIG.sunDir[0], CONFIG.sunDir[1], CONFIG.sunDir[2]).normalize();

    this.sun = new THREE.DirectionalLight(CONFIG.sunColour, CONFIG.sunIntensity);
    this.sun.position.copy(this.sunDir).multiplyScalar(1e6);
    this.appliedSunPos.copy(this.sun.position);
    this.sun.castShadow = quality.shadows;
    this.sun.shadow.mapSize.setScalar(quality.shadowResolution);
    // Slope-scaled bias is set per-frustum; this constant term only has to kill
    // the quantisation acne on surfaces facing the light head-on.
    this.sun.shadow.bias = -0.00016;
    this.sun.shadow.camera.near = 1;
    this.sun.shadow.camera.far = 20000;
    this.scene.add(this.sun);
    this.scene.add(this.sun.target);

    // HemisphereLight, not AmbientLight: a flat ambient term destroys form.
    // Sky colour is the nebula bounce, ground colour is the void's own faint
    // scatter, so a hull's underside is tinted rather than merely darker.
    this.fill = new THREE.HemisphereLight(
      CONFIG.fillColour, CONFIG.ambientColour, CONFIG.fillIntensity,
    );
    this.fill.position.set(0, 1, 0);
    this.scene.add(this.fill);

    // -- composer -----------------------------------------------------------
    this.composer = new EffectComposer(this.renderer);
    this.composer.setPixelRatio(quality.pixelRatio);

    this.scenePass = new ScenePass(this.scene, this.camera);
    this.outputPass = new OutputPass();

    this.rebuildSceneTarget();
    this.rebuildPasses();

    // -- context loss -------------------------------------------------------
    this.onContextLost = (e: Event): void => {
      e.preventDefault();
      this.contextLost = true;
      console.error(
        '[starfall/stage] WEBGL CONTEXT LOST — rendering halted. '
        + 'The GPU process crashed or the driver reset. Waiting for restore.',
      );
    };
    this.onContextRestored = (): void => {
      console.warn('[starfall/stage] WebGL context restored — resuming.');
      this.contextLost = false;
      // Force every GPU resource to be re-uploaded and the shadow map re-baked.
      this.renderer.shadowMap.needsUpdate = true;
      this.shadowRadius = -1;
      this.resize(this.width, this.height);
    };
    canvas.addEventListener('webglcontextlost', this.onContextLost, false);
    canvas.addEventListener('webglcontextrestored', this.onContextRestored, false);

    // Sane initial size; main.ts calls resize() again before the first frame.
    this.resize(
      canvas.clientWidth || window.innerWidth || 1,
      canvas.clientHeight || window.innerHeight || 1,
    );
  }

  // -------------------------------------------------------------------------
  // Public surface
  // -------------------------------------------------------------------------

  /**
   * Scene depth for soft particles, or null when the preset does not allocate
   * one. Contents are the LOGARITHMIC depth written by the previous frame's
   * scene pass (`logarithmicDepthBuffer` is on), so consumers must linearise
   * with `z = exp2(d * log2(far + 1)) - 1`, not with the usual perspective
   * reciprocal. Reading it during the scene pass of the SAME frame is undefined
   * — it is the frame-behind copy that is safe.
   */
  get depthTexture(): THREE.DepthTexture | null {
    return this._depthTexture;
  }

  /** Resize the device, the camera aspect and every buffer in the chain. */
  resize(w: number, h: number): void {
    this.width = Math.max(1, Math.floor(w));
    this.height = Math.max(1, Math.floor(h));

    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();

    this.renderer.setPixelRatio(this.quality.pixelRatio);
    // updateStyle = false: style.css already pins #viewport to the viewport, and
    // letting three write inline width/height fights the CSS on DPR changes.
    this.renderer.setSize(this.width, this.height, false);

    this.composer.setPixelRatio(this.quality.pixelRatio);
    this.composer.setSize(this.width, this.height);

    const pr = this.renderer.getPixelRatio();
    const bw = Math.max(1, Math.round(this.width * pr));
    const bh = Math.max(1, Math.round(this.height * pr));

    // composer.setSize already forwarded the buffer size to every pass; the
    // bloom chain is the one that wants a different one.
    if (this.bloomPass !== null) {
      this.bloomPass.setSize(
        Math.max(2, Math.round(bw * this.bloomScale)),
        Math.max(2, Math.round(bh * this.bloomScale)),
      );
    }
    if (this.filmicUniforms !== null) {
      (this.filmicUniforms.uResolution.value as THREE.Vector2).set(bw, bh);
    }
  }

  /**
   * Draw one frame. Allocates nothing.
   *
   * @param dt   wall-clock delta in seconds (forwarded to time-based passes)
   * @param time seconds since start (drives the grain phase)
   */
  render(dt: number, time: number): void {
    if (this.contextLost) return;
    if (this.filmicUniforms !== null) this.filmicUniforms.uTime.value = time;
    this.composer.render(dt);
  }

  /**
   * Retarget the key light's shadow frustum onto a box of half-extent `radius`
   * centred on (cx, cy, cz) — in practice the camera focus point.
   *
   * TEXEL SNAPPING. The box centre is quantised to whole shadow-map texels
   * along the light's own screen axes before the light is placed. Without it
   * the shadow map resamples on a sub-texel grid every frame and every shadow
   * edge in the scene crawls as the camera moves; with it they are rock solid.
   * The basis used here must match the one three's shadow map builds internally
   * (`camera.lookAt` with a world +Y up), or the snap is along the wrong axes
   * and does nothing.
   */
  updateShadowFrustum(cx: number, cy: number, cz: number, radius: number): void {
    const sun = this.sun;
    if (!sun.castShadow) return;

    // Someone (the boot sequence aligning the key light with the backdrop star)
    // may have written sun.position directly. Treat that as "set the direction".
    if (!sun.position.equals(this.appliedSunPos)) {
      this.sunDir.copy(sun.position).sub(sun.target.position);
      if (this.sunDir.lengthSq() < 1e-12) this.sunDir.set(0, 1, 0);
      this.sunDir.normalize();
    }

    const r = Math.min(SHADOW_RADIUS_MAX, Math.max(SHADOW_RADIUS_MIN, radius));
    const shadow = sun.shadow;
    const mapSize = shadow.mapSize.width;

    // Basis of the shadow camera: +Z points back at the light, X = up x Z,
    // Y = Z x X. Mirrors Object3D.lookAt for cameras.
    _sz.copy(this.sunDir);
    _sx.copy(WORLD_UP).cross(_sz);
    if (_sx.lengthSq() < 1e-8) _sx.set(1, 0, 0);
    else _sx.normalize();
    _sy.copy(_sz).cross(_sx);

    const texel = (2 * r) / mapSize;
    let px = cx * _sx.x + cy * _sx.y + cz * _sx.z;
    let py = cx * _sy.x + cy * _sy.y + cz * _sy.z;
    const pz = cx * _sz.x + cy * _sz.y + cz * _sz.z;
    px = Math.round(px / texel) * texel;
    py = Math.round(py / texel) * texel;

    _snap.set(0, 0, 0)
      .addScaledVector(_sx, px)
      .addScaledVector(_sy, py)
      .addScaledVector(_sz, pz);

    // Stand the light off far enough that anything plausibly above the box
    // still casts into it, but not so far that near/far precision suffers.
    const dist = r * 5;

    sun.target.position.copy(_snap);
    sun.target.updateMatrixWorld();
    sun.position.copy(_snap).addScaledVector(this.sunDir, dist);
    this.appliedSunPos.copy(sun.position);
    sun.updateMatrixWorld();

    if (this.shadowRadius !== r) {
      this.shadowRadius = r;
      const cam = shadow.camera;
      cam.left = -r;
      cam.right = r;
      cam.top = r;
      cam.bottom = -r;
      cam.near = Math.max(1, dist - r * 3);
      cam.far = dist + r * 3;
      cam.updateProjectionMatrix();
      // Normal-offset bias scales with texel size in world units, which is the
      // only thing that keeps acne away across a 30x range of shadow radii.
      shadow.normalBias = Math.min(14, Math.max(0.35, texel * 1.6));
    }
  }

  /**
   * Apply a new quality preset. This genuinely rewires the pipeline — passes
   * are created and destroyed, the shadow map is reallocated and the depth
   * attachment appears or disappears — rather than merely storing the object.
   *
   * Callers must also forward the settings to every RenderSystem; the Stage
   * only owns the device-level half.
   */
  setQuality(q: QualitySettings): void {
    this.quality = q;

    this.renderer.setPixelRatio(q.pixelRatio);
    this.renderer.shadowMap.enabled = q.shadows;
    this.sun.castShadow = q.shadows;

    if (this.sun.shadow.mapSize.width !== q.shadowResolution) {
      this.sun.shadow.mapSize.setScalar(q.shadowResolution);
      // The allocated map is the old size; drop it so three reallocates.
      this.sun.shadow.map?.dispose();
      this.sun.shadow.map = null;
      this.shadowRadius = -1;
    }
    this.renderer.shadowMap.needsUpdate = true;

    this.rebuildSceneTarget();
    this.rebuildPasses();
    this.resize(this.width, this.height);
  }

  /** Release every GPU resource the Stage owns. Does not touch world modules. */
  dispose(): void {
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);

    this.disposeChainPasses();
    this.scenePass.dispose();
    this.outputPass.dispose();
    this.composer.passes.length = 0;
    this.composer.dispose();

    this.sceneTarget?.dispose();
    this._depthTexture?.dispose();
    this.sceneTarget = null;
    this._depthTexture = null;

    this.sun.shadow.map?.dispose();
    this.sun.shadow.dispose();
    this.scene.remove(this.sun, this.sun.target, this.fill, this.camera);

    this.renderer.dispose();
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  /**
   * Allocate (or release) the off-chain scene target. Only the top presets pay
   * for it — below that there are no soft particles to feed and the extra blit
   * is not worth it.
   */
  private rebuildSceneTarget(): void {
    const want = this.quality.preset >= DEPTH_TEXTURE_MIN_PRESET;
    if (want === (this.sceneTarget !== null)) return;

    if (!want) {
      this.sceneTarget?.dispose();
      this._depthTexture?.dispose();
      this.sceneTarget = null;
      this._depthTexture = null;
      this.scenePass.target = null;
      return;
    }

    // DEPTH_COMPONENT24. No stencil anywhere in the game, so a packed
    // depth-stencil format would only cost bandwidth, and 24 bits is ample once
    // the distribution is logarithmic.
    const depth = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType);
    depth.name = 'Stage.sceneDepth';
    depth.format = THREE.DepthFormat;
    depth.minFilter = THREE.NearestFilter;
    depth.magFilter = THREE.NearestFilter;
    depth.generateMipmaps = false;

    const rt = new THREE.WebGLRenderTarget(1, 1, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      colorSpace: THREE.LinearSRGBColorSpace,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      generateMipmaps: false,
      depthBuffer: true,
      stencilBuffer: false,
      depthTexture: depth,
      samples: 0,
    });
    rt.texture.name = 'Stage.sceneColor';

    this.sceneTarget = rt;
    this._depthTexture = depth;
    this.scenePass.target = rt;
  }

  /** Destroy the quality-dependent passes. `scenePass`/`outputPass` survive. */
  private disposeChainPasses(): void {
    this.bloomPass?.dispose();
    this.filmicPass?.dispose();
    this.smaaPass?.dispose();
    this.bloomPass = null;
    this.filmicPass = null;
    this.smaaPass = null;
    this.filmicUniforms = null;
  }

  /**
   * Assemble the pass chain for the current preset.
   *
   *   preset 0  scene -> output                       (no post at all)
   *   preset 1  scene -> bloom(1/4) -> filmic(lite) -> [aa] -> output
   *   preset 2+ scene -> bloom(1/2) -> filmic(full) -> [aa] -> output
   */
  private rebuildPasses(): void {
    const q = this.quality;
    const composer = this.composer;

    this.disposeChainPasses();
    composer.passes.length = 0;
    composer.addPass(this.scenePass);

    // -- bloom --------------------------------------------------------------
    if (q.bloom && q.preset >= 1) {
      // UnrealBloomPass already halves whatever size it is given for mip 0, so
      // scale 1 is a half-res chain and scale 0.5 is quarter-res.
      this.bloomScale = q.preset >= 3 ? 1 : 0.5;

      const bloom = new UnrealBloomPass(
        new THREE.Vector2(1, 1),
        CONFIG.bloomStrength,
        CONFIG.bloomRadius,
        CONFIG.bloomThreshold,
      );
      // Warm the halo outward. Mip 0 stays neutral so a cyan drive core keeps
      // its own hue at the source; the wide mips drift toward amber, which is
      // what makes the glow read as hot gas instead of a lens defect.
      const tints = bloom.bloomTintColors;
      if (tints.length >= 5) {
        tints[0].set(1.0, 1.0, 1.0);
        tints[1].set(1.02, 0.99, 0.95);
        tints[2].set(1.06, 0.98, 0.9);
        tints[3].set(1.12, 0.96, 0.84);
        tints[4].set(1.18, 0.94, 0.78);
      }
      this.bloomPass = bloom;
      composer.addPass(bloom);
    }

    // -- filmic grade -------------------------------------------------------
    if (q.preset >= 1) {
      const defines: Record<string, string> = { SF_SPLIT: '1' };
      if (q.preset >= 1) defines.SF_GRAIN = '1';
      // The aberration costs two extra texture fetches; it is the first thing
      // to go when we are counting bandwidth.
      if (q.preset >= 2) defines.SF_CHROMA = '1';
      FILMIC_SHADER.defines = defines;

      const filmic = new ShaderPass(FILMIC_SHADER);
      filmic.material.depthTest = false;
      filmic.material.depthWrite = false;
      this.filmicPass = filmic;
      this.filmicUniforms = filmic.uniforms;
      composer.addPass(filmic);
    }

    // -- antialias ----------------------------------------------------------
    // SMAA operates in linear-srgb and therefore MUST sit before OutputPass.
    // 'fxaa' and 'taa' both resolve to SMAA here: FXAA needs sRGB input (so it
    // would have to follow OutputPass, and it smears the star field), and TAA
    // needs velocity buffers the fleet renderer does not produce. Only 'none'
    // actually leaves the frame aliased.
    if (q.antialias !== 'none') {
      const smaa = new SMAAPass();
      this.smaaPass = smaa;
      composer.addPass(smaa);
    }

    // -- tone map + transfer function --------------------------------------
    // The only place in the whole pipeline where linear becomes sRGB.
    composer.addPass(this.outputPass);
  }
}
