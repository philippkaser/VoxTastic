// ---------------------------------------------------------------------------
// Hierarchical DDA voxel traversal (8^3 bricks -> voxels).
// Requires: fn loadVox(i: u32) -> u32, fn loadBrick(i: u32) -> u32,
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
  var t = tEnter;
  let stepPos = vec3f(max(stp, vec3i(0)));
  let p0 = ro + rd * (t + 1e-4);
  var bc = clamp(vec3i(floor(p0 * 0.125)), vec3i(0), BDIM - vec3i(1));
  var btm = (vec3f(bc * 8) + stepPos * 8.0 - ro) * inv;
  let bdt = abs(inv) * 8.0;
  let vdt = abs(inv);

  for (var bi = 0; bi < 512; bi++) {
    var exited = false;
    if (loadBrick(brickIndex(bc)) != 0u) {
      let p = ro + rd * (t + 1e-4);
      let bmin = bc * 8;
      let bmax = bmin + vec3i(7);
      var vc = clamp(vec3i(floor(p)), bmin, bmax);
      var vtm = (vec3f(vc) + stepPos - ro) * inv;
      var tv = t;
      var vaxis = axis;
      for (var vi = 0; vi < 40; vi++) {
        let w = loadVox(vidx(vc));
        let m = w & 0xFFu;
        if (m != 0u) {
          let rc = matRClass(m);
          var isVolume = rc == RC_VOLUME;
          if (mode == TM_SOLID) {
            isVolume = false;
            if (rc != RC_VOLUME && !visParticle(w)) {
              r.hit = true; r.t = tv; r.cell = vc; r.voxel = w; r.face = faceFromAxis(vaxis, stp, rd);
              return r;
            }
          } else {
            if (mode != TM_PRIMARY && (rc == RC_WATER || rc == RC_GLASS)) { isVolume = true; }
            if (isVolume) {
              let tn = min(min(vtm.x, vtm.y), vtm.z);
              volumeSegment(m, w, max(min(tn, tExit) - tv, 0.0), &r);
              if (max(max(r.trans.x, r.trans.y), r.trans.z) < 0.015) {
                r.t = tv; r.trans = vec3f(0.0);
                return r;
              }
            } else if (rc != RC_PASS) {
              if (mode == TM_SHADOW) { r.trans = vec3f(0.0); r.hit = true; r.t = tv; return r; }
              r.hit = true; r.t = tv; r.cell = vc; r.voxel = w; r.face = faceFromAxis(vaxis, stp, rd);
              return r;
            }
          }
        }
        if (vtm.x < vtm.y && vtm.x < vtm.z) { tv = vtm.x; vc.x += stp.x; vtm.x += vdt.x; vaxis = 0; }
        else if (vtm.y < vtm.z) { tv = vtm.y; vc.y += stp.y; vtm.y += vdt.y; vaxis = 1; }
        else { tv = vtm.z; vc.z += stp.z; vtm.z += vdt.z; vaxis = 2; }
        if (tv >= tExit) { return r; }
        if (any(vc < bmin) || any(vc > bmax)) { exited = true; break; }
      }
      if (exited) {
        if (any(vc < vec3i(0)) || any(vc >= WSIZE)) { break; }
        bc = vc >> vec3u(3u);
        t = tv;
        axis = vaxis;
        btm = (vec3f(bc * 8) + stepPos * 8.0 - ro) * inv;
        continue;
      }
    }
    if (btm.x < btm.y && btm.x < btm.z) { t = btm.x; bc.x += stp.x; btm.x += bdt.x; axis = 0; }
    else if (btm.y < btm.z) { t = btm.y; bc.y += stp.y; btm.y += bdt.y; axis = 1; }
    else { t = btm.z; bc.z += stp.z; btm.z += bdt.z; axis = 2; }
    if (t >= tExit) { break; }
    if (any(bc < vec3i(0)) || any(bc >= BDIM)) { break; }
  }
  return r;
}
