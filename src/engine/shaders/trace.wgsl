// ---------------------------------------------------------------------------
// Hierarchical DDA voxel traversal: 32^3 chunks -> 8^3 bricks -> voxels.
// Empty space is skipped a chunk or a brick at a time; inside a brick the
// 512-bit occupancy mask is tested before any voxel word is fetched, and
// bricks / chunks made entirely of water are integrated as one segment.
// Requires: fn loadVox(i: u32) -> u32, fn loadBrick(i: u32) -> u32 (brick info),
//           fn loadAux(i: u32) -> u32 (packed masks / chunk words),
//           fn volumeSegment(m: u32, w: u32, dt: f32, r: ptr<function, TraceResult>)
// Modes:
//   TM_PRIMARY : water/glass are surfaces, gases are volumes
//   TM_MEDIUM  : water/glass are absorbing volumes (refraction, GI)
//   TM_SHADOW  : like medium, opaque surfaces terminate with trans = 0
//   TM_SOLID   : gameplay ray: stops at anything but air/gas/particles, water is a surface
// ---------------------------------------------------------------------------

const TM_PRIMARY: u32 = 0u;
const TM_MEDIUM: u32 = 1u;
const TM_SHADOW: u32 = 2u;
const TM_SOLID: u32 = 3u;

struct TraceResult {
  hit: bool,
  t: f32,
  cell: vec3i,
  face: u32,
  voxel: u32,
  trans: vec3f,
  inscat: vec3f,
};

fn faceFromAxis(axis: i32, stp: vec3i, rd: vec3f) -> u32 {
  var a = axis;
  if (a < 0) {
    let ad = abs(rd);
    a = select(select(2, 1, ad.y >= ad.z), 0, ad.x >= ad.y && ad.x >= ad.z);
  }
  return u32(a) * 2u + select(0u, 1u, stp[a] > 0);
}

fn brickIsWater(info: u32) -> bool {
  return (info & BI_UNIFORM) != 0u && ((info >> 16u) & 0xFFu) == MAT_WATER;
}

fn traceRay(ro: vec3f, rdIn: vec3f, tMaxIn: f32, mode: u32) -> TraceResult {
  var r: TraceResult;
  r.hit = false;
  r.t = tMaxIn;
  r.trans = vec3f(1.0);
  r.inscat = vec3f(0.0);
  r.face = 2u;
  r.voxel = 0u;
  r.cell = vec3i(0);
  let sgn = select(vec3f(-1.0), vec3f(1.0), rdIn >= vec3f(0.0));
  let rd = select(rdIn, sgn * 1e-6, abs(rdIn) < vec3f(1e-6));
  let inv = 1.0 / rd;
  let stp = vec3i(sgn);
  let ta = (vec3f(0.0) - ro) * inv;
  let tb = (WSIZEF - ro) * inv;
  let tmn = min(ta, tb);
  let tmx = max(ta, tb);
  let tEnter = max(max(max(tmn.x, tmn.y), tmn.z), 0.0);
  let tExit = min(min(min(tmx.x, tmx.y), tmx.z), tMaxIn);
  if (tEnter >= tExit) { return r; }
  var axis: i32 = -1;
  if (tEnter > 0.0) {
    axis = select(select(2, 1, tmn.y >= tmn.z), 0, tmn.x >= tmn.y && tmn.x >= tmn.z);
  }
  let stepPos = vec3f(max(stp, vec3i(0)));
  let adt = abs(inv);
  let waterVol = mode == TM_MEDIUM || mode == TM_SHADOW;
  let maxIter = select(640, 1600, mode == TM_PRIMARY || mode == TM_SOLID);

  var t = tEnter;
  var lvl = 2u;
  var cs = 32.0;
  var c = clamp(vec3i(floor((ro + rd * (t + 1e-4)) * (1.0 / 32.0))), vec3i(0), CDIM - vec3i(1));
  var tm = (vec3f(c) * 32.0 + stepPos * 32.0 - ro) * inv;
  var chunkC = c;
  var brickC = vec3i(0);
  var bIdx = 0u;

  for (var it = 0; it < maxIter; it++) {
    if (lvl == 0u) {
      // ---- voxel level: mask first, then the voxel word
      let l = c & vec3i(7);
      let li = u32(l.x | (l.y << 3) | (l.z << 6));
      if (((loadAux(MASK_OFF + bIdx * 16u + (li >> 5u)) >> (li & 31u)) & 1u) != 0u) {
        let w = loadVox((bIdx << 9u) | li);
        let m = w & 0xFFu;
        if (m != 0u) {
          let rc = matRClass(m);
          if (mode == TM_SOLID) {
            if (rc != RC_VOLUME && !visParticle(w)) {
              r.hit = true; r.t = t; r.cell = c; r.voxel = w; r.face = faceFromAxis(axis, stp, rd);
              return r;
            }
          } else {
            var isVolume = rc == RC_VOLUME;
            if (mode != TM_PRIMARY && (rc == RC_WATER || rc == RC_GLASS)) { isVolume = true; }
            if (isVolume) {
              let tn = min(min(tm.x, tm.y), tm.z);
              volumeSegment(m, w, max(min(tn, tExit) - t, 0.0), &r);
              if (max(max(r.trans.x, r.trans.y), r.trans.z) < 0.015) {
                r.t = t; r.trans = vec3f(0.0);
                return r;
              }
            } else if (rc != RC_PASS) {
              if (mode == TM_SHADOW) { r.trans = vec3f(0.0); r.hit = true; r.t = t; return r; }
              r.hit = true; r.t = t; r.cell = c; r.voxel = w; r.face = faceFromAxis(axis, stp, rd);
              return r;
            }
          }
        }
      }
    } else if (lvl == 1u) {
      // ---- brick level
      let bi = brickIndex(c);
      let info = loadBrick(bi);
      if ((info & BI_COUNT) != 0u) {
        if (waterVol && brickIsWater(info)) {
          let tn = min(min(tm.x, tm.y), tm.z);
          volumeSegment(MAT_WATER, MAT_WATER, max(min(tn, tExit) - t, 0.0), &r);
          if (max(max(r.trans.x, r.trans.y), r.trans.z) < 0.015) {
            r.t = t; r.trans = vec3f(0.0);
            return r;
          }
        } else {
          lvl = 0u; cs = 1.0; brickC = c; bIdx = bi;
          c = clamp(vec3i(floor(ro + rd * (t + 1e-4))), brickC * 8, brickC * 8 + vec3i(7));
          tm = (vec3f(c) + stepPos - ro) * inv;
          continue;
        }
      }
    } else {
      // ---- chunk level
      let cw = loadAux(CHUNK_OFF + chunkIndex(c));
      if ((cw & 0xFFFFu) != 0u) {
        if (waterVol && (cw >> 16u) == 64u) {
          let tn = min(min(tm.x, tm.y), tm.z);
          volumeSegment(MAT_WATER, MAT_WATER, max(min(tn, tExit) - t, 0.0), &r);
          if (max(max(r.trans.x, r.trans.y), r.trans.z) < 0.015) {
            r.t = t; r.trans = vec3f(0.0);
            return r;
          }
        } else {
          lvl = 1u; cs = 8.0; chunkC = c;
          c = clamp(vec3i(floor((ro + rd * (t + 1e-4)) * 0.125)), chunkC * 4, chunkC * 4 + vec3i(3));
          tm = (vec3f(c) * 8.0 + stepPos * 8.0 - ro) * inv;
          continue;
        }
      }
    }

    // ---- advance one cell at the current level
    if (tm.x < tm.y && tm.x < tm.z) { t = tm.x; c.x += stp.x; tm.x += adt.x * cs; axis = 0; }
    else if (tm.y < tm.z) { t = tm.y; c.y += stp.y; tm.y += adt.y * cs; axis = 1; }
    else { t = tm.z; c.z += stp.z; tm.z += adt.z * cs; axis = 2; }
    if (t >= tExit) { break; }

    // ---- climb back up once we leave the parent brick / chunk
    if (lvl == 0u && any((c >> vec3u(3u)) != brickC)) {
      lvl = 1u; cs = 8.0;
      c = c >> vec3u(3u);
      tm = (vec3f(c) * 8.0 + stepPos * 8.0 - ro) * inv;
    }
    if (lvl == 1u && any((c >> vec3u(2u)) != chunkC)) {
      lvl = 2u; cs = 32.0;
      c = c >> vec3u(2u);
      tm = (vec3f(c) * 32.0 + stepPos * 32.0 - ro) * inv;
    }
    if (lvl == 2u && (any(c < vec3i(0)) || any(c >= CDIM))) { break; }
  }
  return r;
}
