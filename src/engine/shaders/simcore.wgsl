// ---------------------------------------------------------------------------
// Shared bindings + helpers for all world-mutating compute passes.
// ---------------------------------------------------------------------------

struct SimParams {
  frame: u32, iter: u32, seed: u32, flags: u32,
  offset: vec3i, nIter: u32,
  playerPos: vec3f, dt: f32,
  attractor: vec4f,   // xyz target, w strength (0 = off)
  release: vec4f,     // xyz throw velocity, w = 1 on release frame
  region: vec4i,      // occupancy readback origin
  gravity: f32, fireSpread: f32, time: f32, waterFlow: f32,
};

struct Particle {
  pos: vec3f, word: u32,
  vel: vec3f, info: u32, // info: age(16) | mode(4)<<16 | bounces(8)<<20
};

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<uniform> mats: array<Mat, 64>;
@group(0) @binding(2) var<storage, read_write> voxA: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> bricks: array<atomic<u32>>; // info | masks | chunks
@group(0) @binding(4) var<storage, read_write> brickActive: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> activeList: array<u32>;
@group(0) @binding(6) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(7) var<storage, read_write> misc: array<atomic<u32>>;

const ACTIVE_FRAMES: u32 = 3u;
const M_PCOUNTER: u32 = 0u;
const M_FIRE: u32 = 1u;
const M_ACTIVE: u32 = 2u;
const M_GEDIT: u32 = 3u;
const M_EVENTS: u32 = 4u;
const M_PALIVE: u32 = 5u;
const M_LAVA: u32 = 6u;
const M_WATERMOVE: u32 = 7u;
const M_DETACH: u32 = 8u; // rising-support candidate for the rigid-body detach test (see support pass)
const M_GEDIT_BASE: u32 = 16u;
const M_EVENT_BASE: u32 = 272u;
const MAX_GEDITS: u32 = 16u;
const MAX_EVENTS: u32 = 32u;

const PMODE_BALLISTIC: u32 = 0u;
const PMODE_ATTRACT: u32 = 1u;
const PMODE_STREAM: u32 = 2u;

fn loadVox(i: u32) -> u32 { return atomicLoad(&voxA[i]); }
fn loadBrick(i: u32) -> u32 { return atomicLoad(&bricks[i]); }
fn loadAux(i: u32) -> u32 { return atomicLoad(&bricks[i]); }
fn voxAtA(c: vec3i) -> u32 {
  if (!inWorld(c)) { return mkvox(MAT_BEDROCK, 0u, 0u); }
  return atomicLoad(&voxA[vidx(c)]);
}

fn markBrick(b: vec3i) {
  if (any(b < vec3i(0)) || any(b >= BDIM)) { return; }
  atomicMax(&brickActive[brickIndex(b)], P.frame + ACTIVE_FRAMES);
}
fn markActive(c: vec3i) {
  let b = c >> vec3u(3u);
  markBrick(b);
  let l = c & vec3i(7);
  if (l.x == 0) { markBrick(b - vec3i(1, 0, 0)); }
  if (l.x == 7) { markBrick(b + vec3i(1, 0, 0)); }
  if (l.y == 0) { markBrick(b - vec3i(0, 1, 0)); }
  if (l.y == 7) { markBrick(b + vec3i(0, 1, 0)); }
  if (l.z == 0) { markBrick(b - vec3i(0, 0, 1)); }
  if (l.z == 7) { markBrick(b + vec3i(0, 0, 1)); }
}

fn casStore(i: u32, expected: u32, v: u32) -> bool {
  for (var k = 0; k < 16; k++) {
    let r = atomicCompareExchangeWeak(&voxA[i], expected, v);
    if (r.exchanged) { return true; }
    if (r.old_value != expected) { return false; }
  }
  return false;
}

// What a flying particle becomes when it lands.
fn depositWord(w: u32) -> u32 {
  let m = vmat(w);
  let dm = matDebris(m);
  var d = vdata(w);
  if (matKind(dm) == K_LIQUID) { d = 255u; }
  if (dm == MAT_EMBER) { d = max(d, 200u); }
  return mkvox(dm, d, vtint(w));
}

// Particle is passable for: air, gases, plants (crushed).
fn particleFree(w: u32) -> bool {
  if (visParticle(w)) { return false; }
  let k = matKind(vmat(w));
  return k == K_AIR || k == K_GAS || k == K_PLANT;
}

fn retireParticle(slot: u32) {
  let old = particles[slot];
  if (old.word == 0u) { return; }
  let oc = vec3i(floor(old.pos));
  if (inWorld(oc)) {
    let i = vidx(oc);
    casStore(i, old.word | PARTICLE_BIT, depositWord(old.word));
    markActive(oc);
  }
  particles[slot].word = 0u;
}

fn spawnParticle(cell: vec3i, word: u32, vel: vec3f, mode: u32) {
  let n = arrayLength(&particles);
  let slot = atomicAdd(&misc[M_PCOUNTER], 1u) % n;
  retireParticle(slot);
  // support bits are cleared: on a flagged cell they would read as a rigid-body tag
  let w = withSupport(word & ~PARTICLE_BIT, 0u);
  var p: Particle;
  p.pos = vec3f(cell) + vec3f(0.5);
  p.word = w;
  p.vel = vel;
  p.info = mode << 16u;
  particles[slot] = p;
  atomicStore(&voxA[vidx(cell)], w | PARTICLE_BIT);
  markActive(cell);
}

fn pushEvent(kind: u32, pos: vec3f, a: f32, b: f32) {
  let i = atomicAdd(&misc[M_EVENTS], 1u);
  if (i >= MAX_EVENTS) { return; }
  let o = M_EVENT_BASE + i * 8u;
  atomicStore(&misc[o], kind);
  atomicStore(&misc[o + 1u], bitcast<u32>(pos.x));
  atomicStore(&misc[o + 2u], bitcast<u32>(pos.y));
  atomicStore(&misc[o + 3u], bitcast<u32>(pos.z));
  atomicStore(&misc[o + 4u], bitcast<u32>(a));
  atomicStore(&misc[o + 5u], bitcast<u32>(b));
}

// GPU-side edit queue (projectile impacts, beams, lightning)
fn pushEdit(kind: u32, flags: u32, mat: u32, center: vec3f, radius: f32, dir: vec3f, power: f32) {
  let i = atomicAdd(&misc[M_GEDIT], 1u);
  if (i >= MAX_GEDITS) { return; }
  let o = M_GEDIT_BASE + i * 16u;
  atomicStore(&misc[o], kind);
  atomicStore(&misc[o + 1u], flags);
  atomicStore(&misc[o + 2u], mat);
  atomicStore(&misc[o + 3u], pcg(P.seed + i * 7919u));
  atomicStore(&misc[o + 4u], bitcast<u32>(center.x));
  atomicStore(&misc[o + 5u], bitcast<u32>(center.y));
  atomicStore(&misc[o + 6u], bitcast<u32>(center.z));
  atomicStore(&misc[o + 7u], bitcast<u32>(radius));
  atomicStore(&misc[o + 8u], bitcast<u32>(dir.x));
  atomicStore(&misc[o + 9u], bitcast<u32>(dir.y));
  atomicStore(&misc[o + 10u], bitcast<u32>(dir.z));
  atomicStore(&misc[o + 11u], bitcast<u32>(power));
}

// no-op: gameplay rays never integrate volumes
fn volumeSegment(m: u32, w: u32, dt: f32, r: ptr<function, TraceResult>) {}
