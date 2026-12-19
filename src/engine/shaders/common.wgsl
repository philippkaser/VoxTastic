// ---------------------------------------------------------------------------
// Shared WGSL: voxel encoding, indexing, hashing, materials.
// Constants (WX, WY, WZ, BX..., MAT_*, K_*, RC_*) are injected by lib.ts.
// ---------------------------------------------------------------------------

struct Mat {
  color: vec4f, // rgb albedo (linear), a = per-voxel variation
  emit: vec4f,  // rgb emission, a = roughness
  p0: vec4f,    // density, flammability, absorption, move probability
  p1: vec4u,    // kind, render class, burnInto, debris | playerSolid<<8 | hardness<<16
};

struct Frame {
  camPos: vec3f, time: f32,
  camFwd: vec3f, frame: u32,
  camRight: vec3f, tanHalfFov: f32,
  camUp: vec3f, aspect: f32,
  prevCamPos: vec3f, dt: f32,
  prevFwd: vec3f, giStride: u32,
  prevRight: vec3f, flags: u32,
  prevUp: vec3f, nLights: u32,
  sunDir: vec3f, sunVis: f32,
  sunColor: vec3f, cloudCover: f32,
  skyAmbient: vec3f, night: f32,
  skySun: vec3f, starVis: f32,
  res: vec2f, jitter: vec2f,
  prevJitter: vec2f, exposure: f32, underwater: f32,
  wind: vec2f, fogDensity: f32, giDistance: f32,
};

struct Light {
  pos: vec3f, radius: f32,
  color: vec3f, kind: u32,
  pos2: vec3f, width: f32,
};

struct LightBuf {
  count: u32, p0: u32, p1: u32, p2: u32,
  items: array<Light, 32>,
};

const WSIZE: vec3i = vec3i(WX, WY, WZ);
const WSIZEF: vec3f = vec3f(f32(WX), f32(WY), f32(WZ));
const BDIM: vec3i = vec3i(BX, BY, BZ);
const NUM_BRICKS: u32 = u32(BX * BY * BZ);
const CDIM: vec3i = vec3i(CX, CY, CZ);
const NUM_CHUNKS: u32 = u32(CX * CY * CZ);
// brick info word: non-air voxel count | uniform flag | uniform material
const BI_COUNT: u32 = 0x3FFu;
const BI_UNIFORM: u32 = 0x400u;
// chunk word: non-empty bricks (low 16) | uniform-water bricks (high 16)
const PARTICLE_BIT: u32 = 0x80000000u;
const PI: f32 = 3.14159265359;

fn vmat(w: u32) -> u32 { return w & 0xFFu; }
fn vdata(w: u32) -> u32 { return (w >> 8u) & 0xFFu; }
fn vtint(w: u32) -> u32 { return (w >> 16u) & 0xFFu; }
fn vsupport(w: u32) -> u32 { return (w >> 24u) & 0x7Fu; }
fn visParticle(w: u32) -> bool { return (w & PARTICLE_BIT) != 0u; }
fn mkvox(m: u32, d: u32, t: u32) -> u32 { return (m & 0xFFu) | ((d & 0xFFu) << 8u) | ((t & 0xFFu) << 16u); }
fn withData(w: u32, d: u32) -> u32 { return (w & 0xFFFF00FFu) | ((d & 0xFFu) << 8u); }
fn withMat(w: u32, m: u32) -> u32 { return (w & 0xFFFFFF00u) | (m & 0xFFu); }
fn withSupport(w: u32, s: u32) -> u32 { return (w & 0x80FFFFFFu) | ((s & 0x7Fu) << 24u); }

fn inWorld(p: vec3i) -> bool { return all(p >= vec3i(0)) && all(p < WSIZE); }
fn brickIndex(b: vec3i) -> u32 { return u32(b.x + BX * (b.y + BY * b.z)); }
fn chunkIndex(c: vec3i) -> u32 { return u32(c.x + CX * (c.y + CY * c.z)); }
fn brickCoord(i: u32) -> vec3i {
  let x = i32(i) % BX;
  let y = (i32(i) / BX) % BY;
  let z = i32(i) / (BX * BY);
  return vec3i(x, y, z);
}
fn vidx(p: vec3i) -> u32 {
  let b = p >> vec3u(3u);
  let l = p & vec3i(7);
  return (brickIndex(b) << 9u) | u32(l.x | (l.y << 3) | (l.z << 6));
}
fn colIndex(x: i32, z: i32) -> u32 { return u32(x + z * WX); }

// --- hashing -------------------------------------------------------------
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hash2i(x: i32, y: i32) -> u32 { return pcg(u32(x) ^ pcg(u32(y) + SEED)); }
fn hash3i(p: vec3i) -> u32 { return pcg(u32(p.x) ^ pcg(u32(p.y) ^ pcg(u32(p.z) + SEED))); }
fn u2f(h: u32) -> f32 { return f32(h >> 8u) * (1.0 / 16777216.0); }
fn rnd(s: ptr<function, u32>) -> f32 { *s = pcg(*s); return u2f(*s); }
fn rndU(s: ptr<function, u32>) -> u32 { *s = pcg(*s); return *s; }

fn luminance(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn faceNormal(face: u32) -> vec3f {
  switch face {
    case 0u: { return vec3f(1.0, 0.0, 0.0); }
    case 1u: { return vec3f(-1.0, 0.0, 0.0); }
    case 2u: { return vec3f(0.0, 1.0, 0.0); }
    case 3u: { return vec3f(0.0, -1.0, 0.0); }
    case 4u: { return vec3f(0.0, 0.0, 1.0); }
    default: { return vec3f(0.0, 0.0, -1.0); }
  }
}
fn faceNormalI(face: u32) -> vec3i { return vec3i(faceNormal(face)); }
