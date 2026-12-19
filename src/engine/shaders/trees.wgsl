// Tree / boulder / ruin builder shared by world generation and the Verdant Growth spell.
// Requires: fn wload(i: u32) -> u32, fn wstore(i: u32, v: u32)
// ------------------------------------------------------------------ trees
struct Prim {
  a: vec4f,  // xyz, radius a / ellipsoid radius
  b: vec4f,  // xyz, radius b / squash
  info: vec4u, // kind (0 capsule, 1 blob, 2 box), material, priority, flags
};

var<workgroup> prims: array<Prim, 64>;
var<workgroup> nprims: u32;
var<workgroup> bbMin: vec3i;
var<workgroup> bbMax: vec3i;
var<workgroup> wgValid: u32;
var<workgroup> wgSnowy: u32;

// Shapes are authored in 25 cm units and stored in voxels.
fn addCapsule(a: vec3f, b: vec3f, ra: f32, rb: f32, m: u32) {
  if (nprims >= 64u) { return; }
  prims[nprims] = Prim(vec4f(a * VS, ra * VS), vec4f(b * VS, rb * VS), vec4u(0u, m, 2u, 0u));
  nprims += 1u;
}
fn addBlob(c: vec3f, r: f32, squash: f32, m: u32) {
  if (nprims >= 64u) { return; }
  prims[nprims] = Prim(vec4f(c * VS, r * VS), vec4f(c * VS, squash), vec4u(1u, m, 1u, 0u));
  nprims += 1u;
}
fn addBox(mn: vec3f, mx: vec3f, m: u32) {
  if (nprims >= 64u) { return; }
  prims[nprims] = Prim(vec4f(mn * VS, 0.0), vec4f(mx * VS, 0.0), vec4u(2u, m, 3u, 0u));
  nprims += 1u;
}

fn randDirXZ(s: ptr<function, u32>) -> vec2f {
  let a = rnd(s) * 6.2831853;
  return vec2f(cos(a), sin(a));
}

// Tree types
const T_OAK: u32 = 0u;
const T_BIRCH: u32 = 1u;
const T_PINE: u32 = 2u;
const T_SPIRIT: u32 = 3u;
const T_PALM: u32 = 4u;
const T_DEAD: u32 = 5u;
const T_GIANT: u32 = 6u;
const T_BOULDER: u32 = 7u;
const T_RUIN: u32 = 8u;

fn buildTree(kind: u32, baseVox: vec3f, s: ptr<function, u32>, scale: f32) {
  let base = baseVox / VS; // everything below is in units
  let maxH = f32(WY) / VS - base.y - 4.0;
  switch (kind) {
    case 0u, 6u: {
      let giant = kind == T_GIANT;
      var H = (16.0 + rnd(s) * 12.0) * scale;
      var R = 1.4 + rnd(s) * 0.8;
      if (giant) { H = 46.0 + rnd(s) * 14.0; R = 4.0 + rnd(s) * 1.4; }
      H = min(H, maxH - (select(8.0, 14.0, giant)));
      let wm = select(MAT_WOOD, MAT_WOOD, giant);
      var p = base + vec3f(0.0, -2.0, 0.0);
      let segs = 3;
      var lean = randDirXZ(s) * (0.15 + rnd(s) * 0.2);
      for (var i = 0; i < segs; i++) {
        let f0 = f32(i) / f32(segs);
        let f1 = f32(i + 1) / f32(segs);
        let q = base + vec3f(lean.x * H * f1 * 0.5, H * f1, lean.y * H * f1 * 0.5) + vec3f((rnd(s) - 0.5) * 1.5, 0.0, (rnd(s) - 0.5) * 1.5);
        addCapsule(p, q, R * mix(1.25, 0.75, f0), R * mix(1.25, 0.75, f1), wm);
        p = q;
      }
      let top = p;
      let nroot = select(4, 6, giant);
      for (var i = 0; i < nroot; i++) {
        let d = randDirXZ(s);
        let L = R * (2.5 + rnd(s) * 1.8);
        addCapsule(base + vec3f(0.0, R * 0.8, 0.0), base + vec3f(d.x * L, -1.5, d.y * L), R * 0.75, R * 0.3, wm);
      }
      let nb = select(3 + i32(rnd(s) * 3.0), 6 + i32(rnd(s) * 3.0), giant);
      let blobR = select(5.0 + rnd(s) * 2.0, 9.0 + rnd(s) * 2.0, giant) * scale;
      for (var i = 0; i < nb; i++) {
        let hf = 0.5 + rnd(s) * 0.42;
        let st = base + vec3f(lean.x * H * hf * 0.5, H * hf, lean.y * H * hf * 0.5);
        let d = randDirXZ(s);
        let L = select(6.0 + rnd(s) * 5.0, 14.0 + rnd(s) * 8.0, giant) * scale;
        let up = 0.45 + rnd(s) * 0.5;
        let en = st + vec3f(d.x * L, L * up, d.y * L);
        addCapsule(st, en, R * 0.5, R * 0.28, wm);
        addBlob(en + vec3f(0.0, 1.0, 0.0), blobR * (0.8 + rnd(s) * 0.4), 0.72, MAT_LEAVES);
      }
      addBlob(top + vec3f(0.0, blobR * 0.4, 0.0), blobR * 1.15, 0.75, MAT_LEAVES);
    }
    case 1u: {
      let H = min((20.0 + rnd(s) * 10.0) * scale, maxH - 6.0);
      let R = 0.9 + rnd(s) * 0.35;
      let lean = randDirXZ(s) * 0.12;
      let top = base + vec3f(lean.x * H, H, lean.y * H);
      addCapsule(base + vec3f(0.0, -2.0, 0.0), top, R * 1.2, R * 0.6, MAT_BIRCH);
      let n = 4 + i32(rnd(s) * 3.0);
      for (var i = 0; i < n; i++) {
        let hf = 0.55 + rnd(s) * 0.45;
        let d = randDirXZ(s) * (1.0 + rnd(s) * 2.5);
        let c = base + vec3f(lean.x * H * hf + d.x, H * hf, lean.y * H * hf + d.y);
        addBlob(c, 3.0 + rnd(s) * 1.8, 0.9, MAT_LEAVES);
      }
    }
    case 2u: {
      let H = min((24.0 + rnd(s) * 14.0) * scale, maxH - 3.0);
      let R = 1.1 + rnd(s) * 0.5;
      let top = base + vec3f(0.0, H, 0.0);
      addCapsule(base + vec3f(0.0, -2.0, 0.0), top, R * 1.3, R * 0.5, MAT_WOOD);
      let layers = 6 + i32(rnd(s) * 3.0);
      for (var i = 0; i < layers; i++) {
        let f = f32(i) / f32(layers - 1);
        let y = mix(H * 0.28, H * 1.02, f);
        let r = mix(7.5 * scale, 1.6, f) * (0.9 + rnd(s) * 0.2);
        addBlob(base + vec3f((rnd(s) - 0.5) * 0.8, y, (rnd(s) - 0.5) * 0.8), r, 0.36, MAT_PINE_LEAVES);
      }
    }
    case 3u: {
      let H = min((18.0 + rnd(s) * 12.0) * scale, maxH - 8.0);
      let R = 1.3 + rnd(s) * 0.6;
      var p = base + vec3f(0.0, -2.0, 0.0);
      let segs = 5;
      let ph = rnd(s) * 6.28;
      for (var i = 0; i < segs; i++) {
        let f1 = f32(i + 1) / f32(segs);
        let a = ph + f1 * 3.5;
        let q = base + vec3f(cos(a) * 3.0 * f1, H * f1, sin(a) * 3.0 * f1);
        addCapsule(p, q, R * mix(1.3, 0.6, f1 - 0.2), R * mix(1.3, 0.6, f1), MAT_SPIRIT_WOOD);
        p = q;
      }
      let nb = 4 + i32(rnd(s) * 3.0);
      for (var i = 0; i < nb; i++) {
        let hf = 0.45 + rnd(s) * 0.5;
        let a = ph + hf * 3.5;
        let st = base + vec3f(cos(a) * 3.0 * hf, H * hf, sin(a) * 3.0 * hf);
        let d = randDirXZ(s);
        let L = 5.0 + rnd(s) * 6.0;
        let en = st + vec3f(d.x * L, L * (0.2 + rnd(s) * 0.5), d.y * L);
        addCapsule(st, en, R * 0.45, R * 0.25, MAT_SPIRIT_WOOD);
        addBlob(en, 4.0 + rnd(s) * 2.5, 0.6, MAT_MAGIC_LEAVES);
      }
      addBlob(p + vec3f(0.0, 2.0, 0.0), 5.5 + rnd(s) * 1.5, 0.7, MAT_MAGIC_LEAVES);
      for (var i = 0; i < 3; i++) {
        let d = randDirXZ(s) * (3.0 + rnd(s) * 4.0);
        let c = base + vec3f(d.x, 0.0, d.y);
        addCapsule(c + vec3f(0.0, -1.0, 0.0), c + vec3f((rnd(s) - 0.5) * 2.0, 2.0 + rnd(s) * 4.0, (rnd(s) - 0.5) * 2.0), 0.9, 0.3, MAT_CRYSTAL);
      }
    }
    case 4u: {
      let H = min(16.0 + rnd(s) * 10.0, maxH - 6.0);
      let lean = randDirXZ(s);
      var p = base + vec3f(0.0, -2.0, 0.0);
      let segs = 5;
      for (var i = 0; i < segs; i++) {
        let f = f32(i + 1) / f32(segs);
        let q = base + vec3f(lean.x * f * f * H * 0.45, H * f, lean.y * f * f * H * 0.45);
        addCapsule(p, q, 1.15, 1.0, MAT_WOOD);
        p = q;
      }
      let nf = 7 + i32(rnd(s) * 3.0);
      for (var i = 0; i < nf; i++) {
        let a = f32(i) / f32(nf) * 6.2831853 + rnd(s) * 0.4;
        let d = vec2f(cos(a), sin(a));
        let L = 6.0 + rnd(s) * 3.0;
        let mid = p + vec3f(d.x * L * 0.55, 1.5, d.y * L * 0.55);
        let en = p + vec3f(d.x * L, -2.5 - rnd(s) * 2.0, d.y * L);
        addCapsule(p, mid, 0.8, 0.7, MAT_PALM_LEAVES);
        addCapsule(mid, en, 0.7, 0.4, MAT_PALM_LEAVES);
      }
    }
    case 5u: {
      let H = min(10.0 + rnd(s) * 10.0, maxH - 4.0);
      let R = 1.0 + rnd(s) * 0.6;
      let top = base + vec3f(0.0, H, 0.0);
      addCapsule(base + vec3f(0.0, -2.0, 0.0), top, R * 1.2, R * 0.5, MAT_CHARCOAL);
      let nb = 2 + i32(rnd(s) * 3.0);
      for (var i = 0; i < nb; i++) {
        let hf = 0.4 + rnd(s) * 0.5;
        let st = base + vec3f(0.0, H * hf, 0.0);
        let d = randDirXZ(s);
        let L = 3.0 + rnd(s) * 5.0;
        addCapsule(st, st + vec3f(d.x * L, L * 0.6, d.y * L), R * 0.45, 0.35, MAT_CHARCOAL);
      }
    }
    case 7u: {
      let r = 2.5 + rnd(s) * 3.5;
      addBlob(base + vec3f(0.0, r * 0.2 - 1.0, 0.0), r, 0.7, select(MAT_STONE, MAT_MOSS, rnd(s) < 0.4));
      if (rnd(s) < 0.5) {
        let d = randDirXZ(s) * r;
        addBlob(base + vec3f(d.x, -0.5, d.y), r * 0.6, 0.8, MAT_STONE);
      }
    }
    case 8u: {
      let n = 4 + i32(rnd(s) * 3.0);
      let rad = 7.0 + rnd(s) * 5.0;
      let ph = rnd(s) * 6.28;
      for (var i = 0; i < n; i++) {
        let a = ph + f32(i) / f32(n) * 6.2831853;
        let c = base + vec3f(cos(a) * rad, 0.0, sin(a) * rad);
        let h = select(8.0 + rnd(s) * 9.0, 2.0 + rnd(s) * 4.0, rnd(s) < 0.35);
        addBox(c + vec3f(-1.0, -3.0, -1.0), c + vec3f(2.0, h, 2.0), MAT_BRICK);
        if (h > 8.0) {
          addBox(c + vec3f(-1.5, h, -1.5), c + vec3f(2.5, h + 1.0, 2.5), MAT_BRICK);
          if (rnd(s) < 0.6) { addBox(c + vec3f(0.0, h + 1.0, 0.0), c + vec3f(1.0, h + 2.0, 1.0), MAT_RUNE); }
        }
      }
      addBox(base + vec3f(-2.0, -1.0, -2.0), base + vec3f(3.0, 0.0, 3.0), MAT_BRICK);
      addBox(base + vec3f(0.0, 0.0, 0.0), base + vec3f(1.0, 2.0, 1.0), MAT_RUNE);
      // fallen pillar
      let d = randDirXZ(s);
      let c0 = base + vec3f(d.x * rad * 0.5, 0.0, d.y * rad * 0.5);
      addBox(c0 + vec3f(-1.0, 0.0, -1.0), c0 + vec3f(select(2.0, 9.0, abs(d.x) > 0.7), 2.0, select(9.0, 2.0, abs(d.x) > 0.7)), MAT_BRICK);
    }
    default: {}
  }
}

fn primBounds() {
  var mn = vec3f(1e9);
  var mx = vec3f(-1e9);
  for (var i = 0u; i < nprims; i++) {
    let P = prims[i];
    if (P.info.x == 0u) {
      let r = max(P.a.w, P.b.w) + 1.0;
      mn = min(mn, min(P.a.xyz, P.b.xyz) - r);
      mx = max(mx, max(P.a.xyz, P.b.xyz) + r);
    } else if (P.info.x == 1u) {
      let e = vec3f(P.a.w, P.a.w * P.b.w, P.a.w) * 1.35 + 1.0;
      mn = min(mn, P.a.xyz - e);
      mx = max(mx, P.a.xyz + e);
    } else {
      mn = min(mn, P.a.xyz);
      mx = max(mx, P.b.xyz);
    }
  }
  bbMin = max(vec3i(floor(mn)), vec3i(0));
  bbMax = min(vec3i(ceil(mx)), WSIZE - vec3i(1));
}

fn capsuleDist(p: vec3f, a: vec3f, b: vec3f, ra: f32, rb: f32) -> f32 {
  let ab = b - a;
  let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-5), 0.0, 1.0);
  return length(p - (a + ab * t)) - mix(ra, rb, t);
}

fn canOverwrite(cur: u32, m: u32, kind: u32) -> bool {
  let cm = vmat(cur);
  if (cm == MAT_AIR) { return true; }
  let ck = matKind(cm);
  if (ck == K_PLANT) { return true; }
  if (kind == 0u && (m == MAT_WOOD || m == MAT_BIRCH || m == MAT_SPIRIT_WOOD || m == MAT_CHARCOAL) &&
      (cm == MAT_DIRT || cm == MAT_GRASS || cm == MAT_SAND || cm == MAT_SNOW || cm == MAT_MAGIC_GRASS || cm == MAT_ASH)) { return true; }
  if (kind == 2u && (ck == K_SEMI || ck == K_GRANULAR)) { return true; }
  if (kind == 1u && (m == MAT_STONE || m == MAT_MOSS) && ck == K_SEMI) { return true; }
  return false;
}

fn fillPrims(first: u32, stride: u32) {
  let ext = bbMax - bbMin + vec3i(1);
  if (any(ext <= vec3i(0))) { return; }
  let n = u32(ext.x * ext.y * ext.z);
  for (var i = first; i < n; i += stride) {
    let lp = vec3i(i32(i) % ext.x, (i32(i) / ext.x) % ext.y, i32(i) / (ext.x * ext.y));
    let c = bbMin + lp;
    let p = vec3f(c) + 0.5;
    var best = 0u;
    var bestPri = 0u;
    var bestKind = 0u;
    var isTopLeaf = false;
    for (var k = 0u; k < nprims; k++) {
      let P = prims[k];
      if (P.info.z <= bestPri) { continue; }
      if (P.info.x == 0u) {
        if (capsuleDist(p, P.a.xyz, P.b.xyz, P.a.w, P.b.w) < 0.0) { best = P.info.y; bestPri = P.info.z; bestKind = 0u; }
      } else if (P.info.x == 1u) {
        let q = (p - P.a.xyz) / vec3f(P.a.w, P.a.w * P.b.w, P.a.w);
        let d0 = length(q);
        if (d0 < 1.4) {
          var nz = gnoise3(p * (0.22 / VS) + vec3f(f32(k) * 3.1)) * 0.32;
          if (VS > 1.0) { nz += gnoise3(p * 0.5 + vec3f(7.0)) * 0.1; } // leafy fine detail
          if (d0 + nz < 1.0) {
            let isStone = P.info.y == MAT_STONE || P.info.y == MAT_MOSS;
            if (isStone || u2f(hash3i(c)) > 0.1) {
              best = P.info.y; bestPri = P.info.z; bestKind = 1u;
              isTopLeaf = q.y > 0.35 && d0 + nz > 0.72;
            }
          }
        }
      } else {
        if (all(p >= P.a.xyz) && all(p < P.b.xyz)) {
          // weathering: chip away some edge voxels
          let edge = any(p < P.a.xyz + 1.0) || any(p > P.b.xyz - 1.0);
          if (!edge || u2f(hash3i(c)) > 0.18) { best = P.info.y; bestPri = P.info.z; bestKind = 2u; }
        }
      }
    }
    if (best == 0u) { continue; }
    if (wgSnowy != 0u && isTopLeaf && best == MAT_PINE_LEAVES) { best = MAT_SNOW; }
    if (best == MAT_MOSS && p.y < prims[0].a.y) { best = MAT_STONE; }
    let vi = vidx(c);
    let cur = wload(vi);
    if (!canOverwrite(cur, best, bestKind)) { continue; }
    var tint = u32(u2f(hash3i(c)) * 255.0);
    if (best == MAT_LEAVES || best == MAT_PINE_LEAVES || best == MAT_MAGIC_LEAVES || best == MAT_PALM_LEAVES) {
      tint = u32(clamp(128.0 + gnoise3(p * (0.15 / VS)) * 70.0 + (u2f(hash3i(c)) - 0.5) * 70.0, 0.0, 255.0));
    }
    wstore(vi, mkvox(best, 0u, tint));
  }
}

