// ===================== Spell projectiles, beams, lightning =====================
//#entry projectiles
struct Proj {
  pos: vec3f, kind: u32,
  vel: vec3f, life: f32,
};
struct Spawn { pos: vec4f, vel: vec4f };
struct ProjParams {
  nSpawn: u32, spawnBase: u32, beamOn: u32, boltOn: u32,
  spawns: array<Spawn, 4>,
  beamOrigin: vec4f,
  beamDir: vec4f,     // xyz, range
  boltTarget: vec4f,  // xyz, seed
  boltParams: vec4f,  // age, intensity, strike (1 on first frame), -
  hand: vec4f,        // wand position, intensity
  handColor: vec4f,
};
struct LightW {
  pos: vec3f, radius: f32,
  color: vec3f, kind: u32,
  pos2: vec3f, width: f32,
};
struct LightBufW {
  count: atomic<u32>, p0: u32, p1: u32, p2: u32,
  items: array<LightW, 32>,
};

@group(0) @binding(8) var<storage, read_write> proj: array<Proj, 64>;
@group(0) @binding(9) var<storage, read_write> lightsW: LightBufW;
@group(0) @binding(10) var<uniform> PP: ProjParams;

const PK_FIREBALL: u32 = 1u;
const PK_METEOR: u32 = 2u;
const PK_WATER: u32 = 3u;
const PK_LAVA: u32 = 4u;
const PK_FROST: u32 = 5u;
const PK_SEED: u32 = 6u;
const PK_ARCANE: u32 = 7u;

// radius / width are given in units and stored in voxels
fn addLight(pos: vec3f, radius: f32, color: vec3f, kind: u32, pos2: vec3f, width: f32) {
  let i = atomicAdd(&lightsW.count, 1u);
  if (i >= 32u) { return; }
  lightsW.items[i] = LightW(pos, radius * VS, color, kind, pos2, width * VS);
}

fn projColor(k: u32) -> vec3f {
  switch (k) {
    case 1u: { return vec3f(1.0, 0.45, 0.1) * 60.0; }
    case 2u: { return vec3f(1.0, 0.35, 0.08) * 140.0; }
    case 3u: { return vec3f(0.2, 0.55, 1.0) * 30.0; }
    case 4u: { return vec3f(1.0, 0.3, 0.05) * 50.0; }
    case 5u: { return vec3f(0.5, 0.85, 1.0) * 35.0; }
    case 6u: { return vec3f(0.4, 1.0, 0.35) * 30.0; }
    default: { return vec3f(0.75, 0.4, 1.0) * 45.0; }
  }
}
// in units
fn projRadius(k: u32) -> f32 {
  switch (k) {
    case 2u: { return 3.2; }
    case 3u: { return 1.4; }
    default: { return 0.9; }
  }
}
fn projGravity(k: u32) -> f32 {
  switch (k) {
    case 1u: { return 6.0; }
    case 2u: { return 0.0; }
    case 7u: { return 0.0; }
    default: { return 22.0; }
  }
}

fn impact(k: u32, pos: vec3f, n: vec3f, vel: vec3f) {
  switch (k) {
    case 1u: { pushEdit(1u, 1u, 0u, pos, 5.5 * VS, n, 30.0 * VS); pushEvent(1u, pos, 5.5, 0.0); }
    case 2u: {
      pushEdit(1u, 3u, 0u, pos, 13.0 * VS, n, 48.0 * VS);
      pushEvent(1u, pos, 13.0, 0.0);
    }
    case 3u: { pushEdit(2u, 0u, MAT_WATER, pos + n * 2.0 * VS, 4.8 * VS, vec3f(0.0), 0.0); pushEvent(2u, pos, 4.8, 0.0); }
    case 4u: {
      pushEdit(2u, 0u, MAT_LAVA, pos + n * 1.5 * VS, 3.4 * VS, vec3f(0.0), 0.0);
      pushEdit(1u, 1u, 0u, pos, 2.2 * VS, n, 14.0 * VS);
      pushEvent(2u, pos, 3.0, 1.0);
    }
    case 5u: { pushEdit(3u, 0u, 0u, pos, 9.0 * VS, n, 0.0); pushEvent(4u, pos, 9.0, 0.0); }
    case 6u: {
      let h = pcg(bitcast<u32>(pos.x) ^ bitcast<u32>(pos.z));
      var kinds = array<u32, 6>(0u, 1u, 2u, 3u, 0u, 6u);
      let kind = kinds[h % 6u];
      pushEdit(8u, 0u, 0u, pos + vec3f(0.0, VS, 0.0), 11.0 * VS, vec3f(0.0), 0.0);
      pushEdit(7u, 0u, kind, pos + n * 0.5, 0.0, vec3f(0.0), 0.0);
      pushEvent(5u, pos, 10.0, 0.0);
    }
    default: { pushEdit(1u, 0u, 0u, pos, 3.6 * VS, n, 24.0 * VS); pushEvent(1u, pos, 3.0, 1.0); }
  }
}

@compute @workgroup_size(64)
fn projectiles(@builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&lightsW.count, 0u);
    atomicStore(&misc[M_GEDIT], 0u);
    atomicStore(&misc[M_EVENTS], 0u);
    atomicStore(&misc[M_PALIVE], 0u);
  }
  if (li < PP.nSpawn && li < 4u) {
    let sp = PP.spawns[li];
    let slot = (PP.spawnBase + li) % 64u;
    proj[slot] = Proj(sp.pos.xyz, u32(sp.pos.w), sp.vel.xyz, sp.vel.w);
  }
  storageBarrier();
  workgroupBarrier();

  var pr = proj[li];
  if (pr.kind != 0u) {
    let dt = min(P.dt, 0.05);
    let k = pr.kind;
    pr.life -= dt;
    var v = pr.vel;
    v.y -= projGravity(k) * VS * dt;
    let stepv = v * dt;
    let L = length(stepv);
    let rd = stepv / max(L, 1e-5);
    var done = false;
    let rad = projRadius(k) * VS;
    if (L > 1e-4) {
      let h = traceRay(pr.pos, rd, L + rad * 0.6, TM_SOLID);
      if (h.hit) {
        let hp = pr.pos + rd * max(h.t - 0.3 * VS, 0.0);
        impact(k, hp, faceNormal(h.face), v);
        done = true;
      }
    }
    if (!done && (pr.life <= 0.0 || pr.pos.y < 0.0 || any(pr.pos.xz < vec2f(-50.0 * VS)) || any(pr.pos.xz > vec2f(f32(WX), f32(WZ)) + 50.0 * VS))) {
      if (inWorld(vec3i(floor(pr.pos)))) { impact(k, pr.pos, vec3f(0.0, 1.0, 0.0), v); }
      done = true;
    }
    if (done) {
      pr.kind = 0u;
    } else {
      pr.pos += stepv;
      pr.vel = v;
      // trails
      let c = vec3i(floor(pr.pos - rd * (rad + 0.6 * VS)));
      if (inWorld(c)) {
        var s = pcg(bitcast<u32>(pr.pos.x) ^ P.seed ^ li);
        let ci = vidx(c);
        let w = atomicLoad(&voxA[ci]);
        if (vmat(w) == MAT_AIR && !visParticle(w)) {
          if ((k == PK_FIREBALL && rnd(&s) < 0.6) || k == PK_METEOR) {
            atomicStore(&voxA[ci], mkvox(MAT_FIRE, 200u + u32(rnd(&s) * 55.0), 0u));
            markActive(c);
          } else if (k == PK_FROST && rnd(&s) < 0.3) {
            atomicStore(&voxA[ci], mkvox(MAT_STEAM, 60u, 0u));
            markActive(c);
          }
        }
        if (k == PK_METEOR) {
          let c2 = c + vec3i(i32(rnd(&s) * 3.0) - 1, 1, i32(rnd(&s) * 3.0) - 1);
          if (inWorld(c2) && vmat(atomicLoad(&voxA[vidx(c2)])) == MAT_AIR) {
            atomicStore(&voxA[vidx(c2)], mkvox(MAT_SMOKE, 255u, 0u));
            markActive(c2);
          }
        }
      }
      addLight(pr.pos, projRadius(k), projColor(k), 0u, pr.pos, 0.0);
    }
    proj[li] = pr;
  }

  // disintegration beam
  if (li == 0u && PP.beamOn != 0u) {
    let o = PP.beamOrigin.xyz;
    let d = normalize(PP.beamDir.xyz);
    let h = traceRay(o, d, PP.beamDir.w, TM_SOLID);
    var end = o + d * PP.beamDir.w;
    if (h.hit) {
      end = o + d * h.t;
      pushEdit(5u, 0u, 0u, vec3f(h.cell) + 0.5, 2.1 * VS, faceNormal(h.face), 0.55);
      addLight(end, 1.2, vec3f(0.8, 0.4, 1.0) * 30.0, 0u, end, 0.0);
    }
    addLight(o + d * 0.8 * VS, 0.0, vec3f(0.7, 0.35, 1.0) * 8.0, 1u, end, 0.35);
  }

  // lightning bolt
  if (li == 1u && PP.boltOn != 0u) {
    let tgt = PP.boltTarget.xyz;
    var s = u32(PP.boltTarget.w);
    let top = vec3f(tgt.x + (rnd(&s) - 0.5) * 30.0 * VS, f32(WY) + 70.0 * VS, tgt.z + (rnd(&s) - 0.5) * 30.0 * VS);
    // find strike point straight below the target column
    let h = traceRay(vec3f(tgt.x, f32(WY) - 0.5, tgt.z), vec3f(0.0, -1.0, 0.0), f32(WY), TM_SOLID);
    var hit = tgt;
    if (h.hit) { hit = vec3f(tgt.x, f32(WY) - 0.5 - h.t, tgt.z); }
    let inten = PP.boltParams.y;
    var prev = top;
    let segs = 9;
    for (var i = 1; i <= segs; i++) {
      let f = f32(i) / f32(segs);
      var q = mix(top, hit, f);
      if (i < segs) { q += vec3f(rnd(&s) - 0.5, 0.0, rnd(&s) - 0.5) * 14.0 * VS * (1.0 - f * 0.7); }
      addLight(prev, 0.0, vec3f(0.65, 0.75, 1.0) * 40.0 * inten, 1u, q, 0.55);
      prev = q;
    }
    addLight(hit + vec3f(0.0, 3.0 * VS, 0.0), 2.5, vec3f(0.6, 0.7, 1.0) * 400.0 * inten, 0u, hit, 0.0);
    if (PP.boltParams.z > 0.5) {
      pushEdit(6u, 0u, 0u, hit, 3.0 * VS, vec3f(0.0, 1.0, 0.0), 0.0);
      pushEvent(3u, hit, 1.0, 0.0);
    }
  }

  if (li == 2u && PP.hand.w > 0.0) {
    addLight(PP.hand.xyz, 0.25, PP.handColor.rgb * PP.hand.w, 2u, PP.hand.xyz, 0.0);
  }
  if (li == 3u && P.attractor.w > 0.0) {
    addLight(P.attractor.xyz, 0.8, vec3f(0.6, 0.3, 1.0) * 25.0, 0u, P.attractor.xyz, 0.0);
  }
}
