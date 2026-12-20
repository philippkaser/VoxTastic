// ===================== Spell / world edits =====================
//#entry applyEdits
struct Edit {
  a: vec4u, // type, flags, material, seed
  p: vec4f, // center, radius
  d: vec4f, // direction / segment, power
  e: vec4f, // extra
};
struct EditList {
  count: vec4u,
  items: array<Edit, 16>,
};
@group(0) @binding(8) var<uniform> EL: EditList;

const E_EXPLODE: u32 = 1u;
const E_FILL: u32 = 2u;
const E_FREEZE: u32 = 3u;
const E_RIP: u32 = 4u;
const E_SPRAY: u32 = 5u;
const E_LIGHTNING: u32 = 6u;
const E_TREE: u32 = 7u;
const E_GROW: u32 = 8u;

const EF_FIRE: u32 = 1u;
const EF_LAVA: u32 = 2u;

var<workgroup> E: Edit;
var<workgroup> eType: u32;

fn wload(i: u32) -> u32 { return atomicLoad(&voxA[i]); }
fn wstore(i: u32, v: u32) { atomicStore(&voxA[i], v); }

fn setCell(c: vec3i, w: u32) {
  atomicStore(&voxA[vidx(c)], w);
  markActive(c);
}

fn fireWord(s: ptr<function, u32>) -> u32 { return mkvox(MAT_FIRE, 150u + u32(rnd(s) * 105.0), u32(rnd(s) * 255.0)); }

fn igniteW(w: u32, s: ptr<function, u32>) -> u32 {
  let m = vmat(w);
  let into = matBurnInto(m);
  if (into == MAT_FIRE) { return fireWord(s); }
  if (into == MAT_BURNING_WOOD) { return (w & 0x7F000000u) | mkvox(MAT_BURNING_WOOD, 190u + u32(rnd(s) * 65.0), vtint(w)); }
  if (into == MAT_BURNING_LEAVES) { return (w & 0x7F000000u) | mkvox(MAT_BURNING_LEAVES, 140u + u32(rnd(s) * 100.0), vtint(w)); }
  if (into == MAT_DIRT) { return mkvox(MAT_DIRT, 0u, 10u + u32(rnd(s) * 40.0)); }
  if (into == MAT_EMBER) { return mkvox(MAT_EMBER, 255u, vtint(w)); }
  return w;
}

// Big edits are split across several workgroups ("slices", the y dimension of the dispatch).
var<private> gSlice: u32;
var<private> gSlices: u32;

fn cubeCell(idx: u32, r: i32, c: vec3f) -> vec3i {
  let ext = 2 * r + 1;
  let i = i32(idx);
  let l = vec3i(i % ext, (i / ext) % ext, i / (ext * ext));
  return vec3i(floor(c)) - vec3i(r) + l;
}

fn explode(li: u32) {
  let c = E.p.xyz;
  let R = E.p.w;
  let power = E.d.w;
  let flags = E.a.y;
  let r = i32(ceil(R * 1.35)) + 1;
  let ext = 2 * r + 1;
  let n = u32(ext * ext * ext);
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = cubeCell(i, r, c);
    if (!inWorld(q)) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    let off = vec3f(q) + 0.5 - c;
    let d = length(off) / R + (u2f(hash3i(q)) - 0.5) * 0.18;
    if (d > 1.35) { continue; }
    let vi = vidx(q);
    let w = atomicLoad(&voxA[vi]);
    if (visParticle(w)) { continue; }
    let m = vmat(w);
    let k = matKind(m);
    if (m == MAT_BEDROCK) { continue; }
    if (m == MAT_AIR) {
      if ((flags & EF_FIRE) != 0u && d < 0.95 && rnd(&s) < 0.06) { setCell(q, fireWord(&s)); }
      continue;
    }
    let hard = matHardness(m);
    if (d < 1.0 - hard * 0.3) {
      if (k == K_LIQUID) {
        if (m == MAT_LAVA && rnd(&s) < 0.35) {
          let dir = normalize(off + vec3f(0.0, 1.5, 0.0));
          spawnParticle(q, w, dir * power * (0.4 + rnd(&s) * 0.6), PMODE_BALLISTIC);
        } else {
          setCell(q, select(0u, mkvox(MAT_STEAM, 120u + u32(rnd(&s) * 120.0), 0u), rnd(&s) < 0.3));
        }
      } else if (k == K_GAS) {
        setCell(q, 0u);
      } else {
        let debrisChance = select(0.32, 0.0, (flags & 4u) != 0u) * (1.0 - d * 0.4);
        if (rnd(&s) < debrisChance) {
          let dir = normalize(off + (vec3f(rnd(&s), rnd(&s), rnd(&s)) - 0.5) * 1.2 + vec3f(0.0, 0.7, 0.0));
          var dw = w;
          if ((flags & EF_FIRE) != 0u && matFlam(m) > 0.0 && rnd(&s) < 0.5) { dw = igniteW(w, &s); if (vmat(dw) == MAT_FIRE) { dw = mkvox(MAT_EMBER, 255u, vtint(w)); } }
          if ((flags & EF_FIRE) != 0u && (m == MAT_STONE || m == MAT_BASALT) && rnd(&s) < 0.25) { dw = mkvox(MAT_EMBER, 255u, 30u); }
          spawnParticle(q, dw, dir * power * (1.15 - d) * (0.5 + rnd(&s) * 0.8), PMODE_BALLISTIC);
        } else if ((flags & EF_LAVA) != 0u && d < 0.55 && off.y < 0.0) {
          setCell(q, mkvox(MAT_LAVA, 255u, u32(rnd(&s) * 255.0)));
        } else if ((flags & EF_FIRE) != 0u && rnd(&s) < 0.12) {
          setCell(q, fireWord(&s));
        } else {
          setCell(q, 0u);
        }
      }
    } else {
      // blast shell: scorch, ignite, crack, wake liquids
      if (k == K_LIQUID) {
        setCell(q, withData(w, 255u));
      } else if ((flags & EF_FIRE) != 0u && matFlam(m) > 0.0 && rnd(&s) < 0.55) {
        setCell(q, igniteW(w, &s));
      } else if (m == MAT_STONE && rnd(&s) < 0.22) {
        setCell(q, mkvox(MAT_GRAVEL, 0u, vtint(w)));
      } else if ((flags & EF_FIRE) != 0u && (m == MAT_GRASS || m == MAT_MAGIC_GRASS)) {
        setCell(q, mkvox(MAT_DIRT, 0u, 10u + u32(rnd(&s) * 40.0)));
      } else if ((flags & EF_LAVA) != 0u && (m == MAT_STONE || m == MAT_DIRT) && off.y < 0.0 && rnd(&s) < 0.3) {
        setCell(q, mkvox(MAT_BASALT, 0u, vtint(w)));
      } else {
        markActive(q);
      }
    }
  }
}

fn fillCapsule(li: u32) {
  let a = E.p.xyz;
  let b = a + E.d.xyz;
  let R = E.p.w;
  let m = E.a.z;
  let mn = vec3i(floor(min(a, b) - R - 1.0));
  let mx = vec3i(ceil(max(a, b) + R + 1.0));
  let ext = mx - mn + vec3i(1);
  let n = u32(ext.x * ext.y * ext.z);
  let ab = b - a;
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = mn + vec3i(i32(i) % ext.x, (i32(i) / ext.x) % ext.y, i32(i) / (ext.x * ext.y));
    if (!inWorld(q)) { continue; }
    let p = vec3f(q) + 0.5;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-5), 0.0, 1.0);
    let d = length(p - (a + ab * t)) + (u2f(hash3i(q)) - 0.5) * 0.6 * VS;
    if (d > R) { continue; }
    let w = atomicLoad(&voxA[vidx(q)]);
    if (!particleFree(w)) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    var dd = 0u;
    if (matKind(m) == K_LIQUID) { dd = 255u; }
    setCell(q, mkvox(m, dd, u32(rnd(&s) * 255.0)));
  }
}

fn freeze(li: u32) {
  let c = E.p.xyz;
  let R = E.p.w;
  let r = i32(ceil(R)) + 1;
  let ext = 2 * r + 1;
  let n = u32(ext * ext * ext);
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = cubeCell(i, r, c);
    if (!inWorld(q)) { continue; }
    let off = vec3f(q) + 0.5 - c;
    let d = length(off) / R;
    if (d > 1.0) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    let w = atomicLoad(&voxA[vidx(q)]);
    if (visParticle(w)) { continue; }
    let m = vmat(w);
    let t = vtint(w);
    switch (m) {
      case MAT_WATER: { setCell(q, mkvox(MAT_ICE, 0u, t)); }
      case MAT_LAVA: { setCell(q, mkvox(select(MAT_OBSIDIAN, MAT_BASALT, rnd(&s) < 0.3), 0u, t)); }
      case MAT_FIRE, MAT_SMOKE: { setCell(q, 0u); }
      case MAT_STEAM: { setCell(q, mkvox(MAT_SNOW, 0u, t)); }
      case MAT_BURNING_WOOD, MAT_BURNING_LEAVES: { setCell(q, (w & 0x7F000000u) | mkvox(MAT_CHARCOAL, 0u, t)); }
      case MAT_EMBER: { setCell(q, mkvox(MAT_ASH, 0u, t)); }
      case MAT_CHARCOAL: { setCell(q, withData(w, 0u)); }
      case MAT_AIR: {
        let below = voxAtA(q - vec3i(0, 1, 0));
        let bk = matKind(vmat(below));
        if (!visParticle(below) && (bk == K_STATIC || bk == K_SEMI || bk == K_STRUCT || bk == K_GRANULAR) && vmat(below) != MAT_SNOW && rnd(&s) < 0.85 * (1.0 - d * 0.6)) {
          setCell(q, mkvox(MAT_SNOW, 0u, u32(rnd(&s) * 255.0)));
        }
      }
      case MAT_TALLGRASS, MAT_FLOWER: { setCell(q, mkvox(MAT_SNOW, 0u, t)); }
      default: {}
    }
  }
}

fn rip(li: u32, spray: bool) {
  let c = E.p.xyz;
  let R = E.p.w;
  let rate = E.d.w;
  let r = i32(ceil(R)) + 1;
  let ext = 2 * r + 1;
  let n = u32(ext * ext * ext);
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = cubeCell(i, r, c);
    if (!inWorld(q)) { continue; }
    let off = vec3f(q) + 0.5 - c;
    let d = length(off) / R;
    if (d > 1.0) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    let w = atomicLoad(&voxA[vidx(q)]);
    if (visParticle(w)) { continue; }
    let m = vmat(w);
    let k = matKind(m);
    if (m == MAT_AIR || m == MAT_BEDROCK || k == K_GAS) { continue; }
    if (rnd(&s) > rate * (1.0 - d * 0.5)) { continue; }
    if (spray) {
      if (rnd(&s) < matHardness(m) * 0.6) { continue; }
      if (rnd(&s) < 0.45) {
        setCell(q, select(0u, mkvox(MAT_SMOKE, 60u, 0u), rnd(&s) < 0.15));
      } else {
        let dir = normalize(E.d.xyz * 1.2 + (vec3f(rnd(&s), rnd(&s), rnd(&s)) - 0.5) * 1.6);
        spawnParticle(q, w, dir * (10.0 + rnd(&s) * 22.0) * VS, PMODE_BALLISTIC);
      }
    } else {
      let v = vec3f((rnd(&s) - 0.5) * 6.0, 8.0 + rnd(&s) * 8.0, (rnd(&s) - 0.5) * 6.0) * VS;
      spawnParticle(q, w, v, PMODE_ATTRACT);
    }
  }
}

fn lightning(li: u32) {
  let c = E.p.xyz;
  let r = i32(ceil(7.0 * VS));
  let ext = 2 * r + 1;
  let n = u32(ext * ext * ext);
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = cubeCell(i, r, c);
    if (!inWorld(q)) { continue; }
    let off = vec3f(q) + 0.5 - c;
    let d = length(off) / VS; // in units
    if (d > 7.0) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    let w = atomicLoad(&voxA[vidx(q)]);
    if (visParticle(w)) { continue; }
    let m = vmat(w);
    if (m == MAT_BEDROCK) { continue; }
    if (d < 2.6 && m != MAT_AIR) {
      if (rnd(&s) < 0.35 && matKind(m) != K_LIQUID) {
        spawnParticle(q, w, normalize(off + vec3f(0.0, 2.0 * VS, 0.0)) * (14.0 + rnd(&s) * 16.0) * VS, PMODE_BALLISTIC);
      } else { setCell(q, select(0u, fireWord(&s), rnd(&s) < 0.3)); }
      continue;
    }
    if (m == MAT_SAND && rnd(&s) < 0.85 - d * 0.08) { setCell(q, mkvox(MAT_GLASS, 0u, vtint(w))); continue; }
    if (m == MAT_WATER && d < 5.0 && rnd(&s) < 0.25) { setCell(q, mkvox(MAT_STEAM, 200u, 0u)); continue; }
    if (matFlam(m) > 0.0 && d < 5.5 && rnd(&s) < 0.7) { setCell(q, igniteW(w, &s)); continue; }
    if ((m == MAT_GRASS || m == MAT_MAGIC_GRASS) && d < 4.0) { setCell(q, mkvox(MAT_DIRT, 0u, 15u)); continue; }
    if (m == MAT_AIR && d < 4.0 && rnd(&s) < 0.05) { setCell(q, fireWord(&s)); }
  }
}

fn grow(li: u32) {
  let c = E.p.xyz;
  let R = E.p.w;
  let r = i32(ceil(R)) + 1;
  let ext = 2 * r + 1;
  let n = u32(ext * ext * ext);
  for (var i = li + gSlice * 256u; i < n; i += 256u * gSlices) {
    let q = cubeCell(i, r, c);
    if (!inWorld(q)) { continue; }
    let off = vec3f(q) + 0.5 - c;
    let d = length(off * vec3f(1.0, 1.5, 1.0)) / R;
    if (d > 1.0) { continue; }
    var s = pcg(vidx(q) ^ E.a.w);
    let w = atomicLoad(&voxA[vidx(q)]);
    if (visParticle(w)) { continue; }
    let m = vmat(w);
    let above = voxAtA(q + vec3i(0, 1, 0));
    let am = vmat(above);
    let aOpen = am == MAT_AIR || matKind(am) == K_PLANT;
    if ((m == MAT_DIRT || m == MAT_ASH || m == MAT_SNOW) && aOpen) {
      setCell(q, mkvox(MAT_GRASS, 0u, 100u + u32(rnd(&s) * 100.0)));
    } else if (m == MAT_AIR) {
      let below = voxAtA(q - vec3i(0, 1, 0));
      let bm = vmat(below);
      if (!visParticle(below) && (bm == MAT_DIRT || bm == MAT_GRASS || bm == MAT_ASH || bm == MAT_MAGIC_GRASS)) {
        let r0 = rnd(&s);
        if (r0 < 0.09) { setCell(q, mkvox(MAT_FLOWER, 0u, u32(rnd(&s) * 255.0))); }
        else if (r0 < 0.5) { setCell(q, mkvox(MAT_TALLGRASS, 0u, 120u + u32(rnd(&s) * 80.0))); }
        else if (r0 < 0.53) { setCell(q, mkvox(MAT_MUSHROOM, 0u, u32(rnd(&s) * 255.0))); }
      }
    } else if (m == MAT_CHARCOAL && rnd(&s) < 0.5) {
      setCell(q, (w & 0x7F000000u) | mkvox(MAT_WOOD, 0u, vtint(w)));
    }
  }
}

@compute @workgroup_size(256)
fn applyEdits(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  gSlice = wg.y;
  gSlices = nwg.y;
  if (li == 0u) {
    eType = 0u;
    let nc = EL.count.x;
    if (wg.x < nc) {
      E = EL.items[wg.x];
      eType = E.a.x;
    } else {
      let gi = wg.x - nc;
      let ng = min(atomicLoad(&misc[M_GEDIT]), MAX_GEDITS);
      if (gi < ng) {
        let o = M_GEDIT_BASE + gi * 16u;
        E.a = vec4u(atomicLoad(&misc[o]), atomicLoad(&misc[o + 1u]), atomicLoad(&misc[o + 2u]), atomicLoad(&misc[o + 3u]));
        E.p = vec4f(bitcast<f32>(atomicLoad(&misc[o + 4u])), bitcast<f32>(atomicLoad(&misc[o + 5u])), bitcast<f32>(atomicLoad(&misc[o + 6u])), bitcast<f32>(atomicLoad(&misc[o + 7u])));
        E.d = vec4f(bitcast<f32>(atomicLoad(&misc[o + 8u])), bitcast<f32>(atomicLoad(&misc[o + 9u])), bitcast<f32>(atomicLoad(&misc[o + 10u])), bitcast<f32>(atomicLoad(&misc[o + 11u])));
        E.e = vec4f(0.0);
        eType = E.a.x;
      }
    }
    nprims = 0u;
    wgValid = 0u;
    wgSnowy = 0u;
  }
  let t = workgroupUniformLoad(&eType);
  if (t == 0u) { return; }
  switch (t) {
    case 1u: { explode(li); }
    case 2u: { fillCapsule(li); }
    case 3u: { freeze(li); }
    case 4u: { rip(li, false); }
    case 5u: { rip(li, true); }
    case 6u: { lightning(li); }
    case 8u: { grow(li); }
    default: {}
  }
  if (t == E_TREE) {
    if (li == 0u) {
      var s = E.a.w;
      let base = floor(E.p.xyz) + vec3f(0.5, 0.0, 0.5);
      buildTree(E.a.z, base, &s, 1.0);
      if (nprims > 0u) { primBounds(); wgValid = 1u; }
    }
    let ok = workgroupUniformLoad(&wgValid);
    if (ok == 0u) { return; }
    fillPrims(li + gSlice * 256u, 256u * gSlices);
    workgroupBarrier();
    let bmn = bbMin >> vec3u(3u);
    let bmx = bbMax >> vec3u(3u);
    let be = bmx - bmn + vec3i(1);
    let nb = u32(be.x * be.y * be.z);
    for (var i = li + gSlice * 256u; i < nb; i += 256u * gSlices) {
      markBrick(bmn + vec3i(i32(i) % be.x, (i32(i) / be.x) % be.y, i32(i) / (be.x * be.y)));
    }
  }
}
