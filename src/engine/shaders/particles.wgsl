// ===================== Debris particles =====================
// Each live particle owns exactly one grid cell (flagged with PARTICLE_BIT),
// so it is ray traced, casts shadows and receives GI like any other voxel.
//#entry particleUpdate
fn kill(i: u32) { particles[i].word = 0u; }

@compute @workgroup_size(256)
fn particleUpdate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&particles)) { return; }
  var p = particles[i];
  if (p.word == 0u) { return; }
  atomicAdd(&misc[M_PALIVE], 1u);
  let dt = min(P.dt, 0.05);
  var mode = (p.info >> 16u) & 15u;
  var bounces = (p.info >> 20u) & 255u;
  var age = min((p.info & 0xFFFFu) + 1u, 65535u);
  let c0 = vec3i(floor(p.pos));
  let myW = p.word | PARTICLE_BIT;
  if (!inWorld(c0)) { kill(i); return; }
  let i0 = vidx(c0);
  if (atomicLoad(&voxA[i0]) != myW) { kill(i); return; }
  var s = pcg(i * 9781u + P.seed);
  let mat = vmat(p.word);
  let liquid = matKind(matDebris(mat)) == K_LIQUID;

  var v = p.vel;
  if (mode == PMODE_ATTRACT) {
    if (P.release.w > 0.5) {
      v = P.release.xyz + (vec3f(rnd(&s), rnd(&s), rnd(&s)) - 0.5) * 14.0 * VS;
      mode = PMODE_BALLISTIC;
      age = 0u;
      bounces = 0u;
    } else if (P.attractor.w > 0.0) {
      let to = P.attractor.xyz - p.pos;
      let d = length(to);
      let dn = to / max(d, 1e-3);
      let swirl = normalize(cross(dn, vec3f(0.0, 1.0, 0.0)) + vec3f(0.0, 0.3, 0.0)) * 18.0 * VS * clamp(d / (5.0 * VS), 0.3, 1.2);
      let desired = dn * min(d * 5.0, 55.0 * VS) + swirl;
      v = mix(v, desired, 1.0 - exp(-dt * 5.0));
    } else {
      mode = PMODE_BALLISTIC;
    }
  }
  if (mode != PMODE_ATTRACT) {
    v.y -= P.gravity * dt;
    v *= exp(-dt * select(0.12, 0.5, liquid));
  }

  var disp = v * dt;
  let L = length(disp);
  let maxDisp = 7.0 * VS;
  if (L > maxDisp) { disp *= maxDisp / L; }
  let Ld = length(disp);
  var lastFree = c0;
  var blocked = false;
  var hitLiquid = false;
  var hitAxis = -1;
  var tHit = Ld;
  if (Ld > 1e-5) {
    let rd = disp / Ld;
    let sgn = select(vec3f(-1.0), vec3f(1.0), rd >= vec3f(0.0));
    let rdd = select(rd, sgn * 1e-6, abs(rd) < vec3f(1e-6));
    let inv = 1.0 / rdd;
    let stp = vec3i(sgn);
    var cell = c0;
    var tm = (vec3f(cell) + vec3f(max(stp, vec3i(0))) - p.pos) * inv;
    let dtv = abs(inv);
    for (var k = 0; k < 64; k++) {
      var ax = 2;
      if (tm.x < tm.y && tm.x < tm.z) { ax = 0; } else if (tm.y < tm.z) { ax = 1; }
      let t = tm[ax];
      if (t > Ld) { break; }
      cell[ax] += stp[ax];
      tm[ax] += dtv[ax];
      let w = voxAtA(cell);
      if (inWorld(cell) && (particleFree(w) || (visParticle(w) && w != myW))) {
        if (particleFree(w)) { lastFree = cell; }
        continue;
      }
      blocked = true;
      hitAxis = ax;
      tHit = t;
      hitLiquid = inWorld(cell) && !visParticle(w) && matKind(vmat(w)) == K_LIQUID;
      break;
    }
  }
  var newPos = p.pos + disp;
  if (blocked) { newPos = p.pos + disp * (max(tHit - 0.02, 0.0) / max(Ld, 1e-5)); }
  newPos = clamp(newPos, vec3f(lastFree) + 0.001, vec3f(lastFree) + 0.999);

  var deposit = false;
  if (blocked) {
    let speed = length(v);
    if (mode == PMODE_ATTRACT) {
      v[hitAxis] = -v[hitAxis] * 0.2;
    } else if (liquid || hitLiquid || speed < 7.0 * VS || bounces >= 3u || (hitAxis == 1 && v.y < 0.0 && v.y > -14.0 * VS)) {
      deposit = true;
    } else {
      v[hitAxis] = -v[hitAxis] * 0.32;
      let fr = vec3f(0.65);
      var keep = vec3f(1.0);
      keep[hitAxis] = 1.0;
      v *= select(fr, keep, vec3<bool>(hitAxis == 0, hitAxis == 1, hitAxis == 2));
      bounces += 1u;
    }
  }
  if (mode == PMODE_BALLISTIC && age > 900u) { deposit = true; }
  if (mode == PMODE_STREAM && age > 400u) { deposit = true; }

  var owned = c0;
  if (any(lastFree != c0)) {
    let i1 = vidx(lastFree);
    let v1 = atomicLoad(&voxA[i1]);
    var ok = false;
    if (particleFree(v1)) {
      let r = atomicCompareExchangeWeak(&voxA[i1], v1, myW);
      ok = r.exchanged;
    }
    if (ok) {
      casStore(i0, myW, 0u);
      markActive(c0);
      markActive(lastFree); // keep the destination brick's occupancy mask current
      owned = lastFree;
    } else {
      newPos = clamp(newPos, vec3f(c0) + 0.001, vec3f(c0) + 0.999);
      v *= 0.3;
    }
  }
  if (deposit) {
    casStore(vidx(owned), myW, depositWord(p.word));
    markActive(owned);
    p.word = 0u;
    particles[i] = p;
    return;
  }
  p.pos = newPos;
  p.vel = v;
  p.info = age | (mode << 16u) | (min(bounces, 255u) << 20u);
  particles[i] = p;
}

// ===================== Conjured streams (water / sand / lava jets) =====================
//#entry stream
struct StreamParams {
  origin: vec4f, // xyz, count
  dir: vec4f,    // xyz, speed
  info: vec4u,   // material, mode, seed, -
  spread: vec4f, // cone jitter, path length covered this frame, jet radius, -
};
@group(0) @binding(8) var<uniform> S: StreamParams;

@compute @workgroup_size(64)
fn stream(@builtin(global_invocation_id) gid: vec3u) {
  let li = gid.x;
  if (f32(li) >= S.origin.w) { return; }
  var s = pcg(S.info.z * 31u + li * 7919u);
  let j = (vec3f(rnd(&s), rnd(&s), rnd(&s)) - 0.5) * 2.0 * S.spread.x;
  let dir = normalize(S.dir.xyz + j);
  // fill a short cylinder along the jet so each frame emits into fresh cells
  let fw = normalize(S.dir.xyz);
  let t1 = normalize(cross(fw, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(fw.y) > 0.9)));
  let t2 = cross(fw, t1);
  let ang = rnd(&s) * 6.2831853;
  let rad = sqrt(rnd(&s)) * S.spread.z;
  let pos = S.origin.xyz + fw * (rnd(&s) * S.spread.y) + (t1 * cos(ang) + t2 * sin(ang)) * rad;
  let c = vec3i(floor(pos));
  if (!inWorld(c)) { return; }
  let ci = vidx(c);
  let w = atomicLoad(&voxA[ci]);
  if (!particleFree(w)) { return; }
  var d = 0u;
  if (matKind(S.info.x) == K_LIQUID) { d = 255u; }
  let word = mkvox(S.info.x, d, u32(rnd(&s) * 255.0));
  let r = atomicCompareExchangeWeak(&voxA[ci], w, word | PARTICLE_BIT);
  if (!r.exchanged) { return; }
  let n = arrayLength(&particles);
  let slot = atomicAdd(&misc[M_PCOUNTER], 1u) % n;
  retireParticle(slot);
  var p: Particle;
  p.pos = pos;
  p.word = word;
  p.vel = dir * S.dir.w * (0.85 + rnd(&s) * 0.3);
  p.info = S.info.y << 16u;
  particles[slot] = p;
  markActive(c);
}
