// ===================== Rigid bodies (falling trees and other loose structures) =====================
// A body is a small dense voxel grid owned by the CPU physics (Bodies.ts). Every frame its voxels are
// stamped into the world at the body's current pose, flagged with PARTICLE_BIT so the cellular automaton
// leaves them alone, and the previous stamp is removed. The 7 support bits of a stamped voxel hold a tag:
// bit 6 = body, bits 1..5 = body slot, bit 0 = "this cell held water before" (restored on removal).
// When the body comes to rest it is frozen back into ordinary voxels.
//
// Shared header for every entry below.
//#entry bodyCommon
struct BodyOp {
  r0: vec4f, // rows of the world -> local affine map (local = M * (p, 1))
  r1: vec4f,
  r2: vec4f,
  aMin: vec3i, slot: u32, // world box the op scans
  aSize: vec3i, poolOff: u32, // box size; offset of the body grid in the pool (or of the region output)
  dims: vec3i, flags: u32, // body grid size; region ops: cell size | mode << 8
  origin: vec3i, pad: u32, // claim: world cell of local (0,0,0)
};

@group(0) @binding(8) var<storage, read_write> pool: array<u32>;
@group(0) @binding(9) var<uniform> B: BodyOp;
@group(0) @binding(10) var<storage, read_write> regionOut: array<u32>;

const BODY_TAG: u32 = 0x40u;

fn bodyTag(slot: u32) -> u32 { return BODY_TAG | ((slot & 31u) << 1u); }
fn isBodyCell(w: u32, slot: u32) -> bool { return visParticle(w) && (vsupport(w) & 0x7Eu) == bodyTag(slot); }
fn localIndex(l: vec3i) -> u32 { return u32(l.x + B.dims.x * (l.y + B.dims.y * l.z)); }

// Thread -> cell of the op's world box (workgroups of 4x4x4).
fn opCell(gid: vec3u, c: ptr<function, vec3i>) -> bool {
  if (any(vec3i(gid) >= B.aSize)) { return false; }
  *c = B.aMin + vec3i(gid);
  return inWorld(*c);
}

// Body voxel covering world cell c at the op's pose (0 = none).
fn sampleBody(c: vec3i) -> u32 {
  let p = vec4f(vec3f(c) + 0.5, 1.0);
  let l = vec3i(floor(vec3f(dot(B.r0, p), dot(B.r1, p), dot(B.r2, p))));
  if (any(l < vec3i(0)) || any(l >= B.dims)) { return 0u; }
  return pool[B.poolOff + localIndex(l)];
}

//#entry bodyClaim
// Lifts a detached structure out of the world: the CPU uploaded a 0/1 mask of its cells; every cell that is
// still a structural voxel becomes the body's voxel and is re-flagged in place as a stamped body cell.
@compute @workgroup_size(4, 4, 4)
fn bodyClaim(@builtin(global_invocation_id) gid: vec3u) {
  if (any(vec3i(gid) >= B.dims)) { return; }
  let li = B.poolOff + localIndex(vec3i(gid));
  if (pool[li] == 0u) { return; }
  let c = B.origin + vec3i(gid);
  if (!inWorld(c)) { pool[li] = 0u; return; }
  let vi = vidx(c);
  let w = atomicLoad(&voxA[vi]);
  if (visParticle(w) || matKind(vmat(w)) != K_STRUCT) { pool[li] = 0u; return; }
  let bw = withSupport(w, 0u);
  pool[li] = bw;
  atomicStore(&voxA[vi], withSupport(bw, bodyTag(B.slot)) | PARTICLE_BIT);
  markActive(c);
}

//#entry bodyUnstamp
// Removes this body's stamp from the box, restoring water where the body had displaced it.
@compute @workgroup_size(4, 4, 4)
fn bodyUnstamp(@builtin(global_invocation_id) gid: vec3u) {
  var c: vec3i;
  if (!opCell(gid, &c)) { return; }
  let vi = vidx(c);
  let w = atomicLoad(&voxA[vi]);
  if (!isBodyCell(w, B.slot)) { return; }
  var rest = 0u;
  if ((vsupport(w) & 1u) != 0u) { rest = mkvox(MAT_WATER, 40u, hash3i(c) & 0xFFu); }
  if (casStore(vi, w, rest)) { markActive(c); }
}

//#entry bodyStamp
// Draws the body at its new pose into free cells (air, gas, small plants, water).
@compute @workgroup_size(4, 4, 4)
fn bodyStamp(@builtin(global_invocation_id) gid: vec3u) {
  var c: vec3i;
  if (!opCell(gid, &c)) { return; }
  let bw = sampleBody(c);
  if (bw == 0u) { return; }
  let vi = vidx(c);
  let w = atomicLoad(&voxA[vi]);
  if (visParticle(w)) { return; }
  let m = vmat(w);
  let k = matKind(m);
  var stash = 0u;
  if (m == MAT_WATER) { stash = 1u; }
  else if (!(k == K_AIR || k == K_GAS || k == K_PLANT)) { return; }
  if (casStore(vi, w, withSupport(bw, bodyTag(B.slot) | stash) | PARTICLE_BIT)) { markActive(c); }
}

//#entry bodyFreeze
// Turns the resting body back into ordinary world voxels (support recomputed by the support pass).
@compute @workgroup_size(4, 4, 4)
fn bodyFreeze(@builtin(global_invocation_id) gid: vec3u) {
  var c: vec3i;
  if (!opCell(gid, &c)) { return; }
  let bw = sampleBody(c);
  if (bw == 0u) { return; }
  let vi = vidx(c);
  let w = atomicLoad(&voxA[vi]);
  if (visParticle(w)) { return; }
  let k = matKind(vmat(w));
  if (!(k == K_AIR || k == K_GAS || k == K_PLANT || k == K_LIQUID)) { return; }
  if (casStore(vi, w, withSupport(bw, 0u))) { markActive(c); }
}

//#entry regionMask
// Packs a box of the world into 2-bit codes for the CPU, 16 cells per word along x.
// mode 0 (detach test): 0 other, 1 anchor (ground), 2 heavy structure (wood), 3 light structure (leaves)
// mode 1 (collision):   0 free, 1 ground, 2 structure, 3 liquid
fn regionCode(c: vec3i, mode: u32) -> u32 {
  if (c.y < 0) { return 1u; }
  if (!inWorld(c)) { return 0u; }
  let w = atomicLoad(&voxA[vidx(c)]);
  if (visParticle(w)) { return 0u; }
  let m = vmat(w);
  let k = matKind(m);
  if (k == K_STATIC || k == K_SEMI || k == K_GRANULAR) { return select(1u, 0u, mode == 0u && isTreeDebris(m)); }
  if (k == K_STRUCT) {
    if (mode == 1u) { return 2u; }
    return select(2u, 3u, matDebris(m) == MAT_LEAF_LITTER || m == MAT_BURNING_LEAVES);
  }
  if (k == K_LIQUID && mode == 1u) { return 3u; }
  return 0u;
}

@compute @workgroup_size(64)
fn regionMask(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wi = (wg.x + wg.y * 256u) * 64u + li;
  let nxw = u32(B.aSize.x + 15) / 16u;
  let total = nxw * u32(B.aSize.y) * u32(B.aSize.z);
  if (wi >= total) { return; }
  let xw = wi % nxw;
  let y = (wi / nxw) % u32(B.aSize.y);
  let z = wi / (nxw * u32(B.aSize.y));
  let g = i32(B.flags & 0xFFu);
  let mode = (B.flags >> 8u) & 0xFFu;
  let half = g / 2;
  var v = 0u;
  for (var i = 0u; i < 16u; i++) {
    let x = xw * 16u + i;
    if (x >= u32(B.aSize.x)) { break; }
    let c = B.aMin + vec3i(i32(x), i32(y), i32(z)) * g + vec3i(half);
    v |= regionCode(c, mode) << (i * 2u);
  }
  regionOut[B.poolOff + wi] = v;
}
