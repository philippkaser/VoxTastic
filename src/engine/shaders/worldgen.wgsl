// ---------------------------------------------------------------------------
// Procedural fantasy island: terrain columns, caves, lakes, a volcano,
// floating islands, plants; then trees / boulders / ruins per workgroup.
// ---------------------------------------------------------------------------

// All lengths in GenParams and in terrain() are in 25 cm units; columns convert to voxels (x VS).
const WXU: f32 = f32(WX) / VS;
const WZU: f32 = f32(WZ) / VS;
const SEAU: f32 = f32(SEA_LEVEL) / VS;

struct GenParams {
  volcano: vec4f,  // x, z, radius, peak height
  lake: vec4f,     // x, z, radius, -
  grove: vec4f,    // x, z, radius, -
  isl: array<vec4f, 4>, // x, z, radius, top (radius 0 = none)
  giant: array<vec4f, 2>, // x, z, enabled
  misc: vec4f,     // tree density, cave amount, -, -
};

@group(0) @binding(0) var<uniform> G: GenParams;
@group(0) @binding(1) var<uniform> mats: array<Mat, 64>;
@group(0) @binding(2) var<storage, read_write> vox: array<u32>;
@group(0) @binding(3) var<storage, read_write> colInfo: array<u32>;
@group(0) @binding(4) var<storage, read_write> hbuf: array<vec4f>; // per column: h, water, lava, volc

const B_OCEAN: u32 = 0u;
const B_BEACH: u32 = 1u;
const B_MEADOW: u32 = 2u;
const B_WOODLAND: u32 = 3u;
const B_FOREST: u32 = 4u;
const B_MOUNTAIN: u32 = 5u;
const B_SNOW: u32 = 6u;
const B_VOLCANIC: u32 = 7u;
const B_GROVE: u32 = 8u;

fn baseHeight(p: vec2f) -> f32 {
  let c = p / vec2f(WXU, WZU) - 0.5;
  let warp = vec2f(fbm2(p * 0.004 + vec2f(3.1, 1.7), 3), fbm2(p * 0.004 + vec2f(9.7, 4.2), 3)) * 38.0;
  let q = p + warp;
  let r = length(c * 2.0) + fbm2(q * 0.0045 + vec2f(1.3, 8.8), 3) * 0.24;
  let land = smoothstep(0.98, 0.6, r);
  let hills = fbm2(q * 0.0075, 5) * 0.5 + 0.5;
  let mtn = smoothstep(0.1, 0.6, fbm2(q * 0.003 + vec2f(7.7, 2.2), 3) * 0.5 + 0.5);
  let ridges = ridge2(q * 0.0062 + vec2f(4.4, 5.5), 5);
  var h = SEAU - 18.0 + land * (21.0 + hills * 13.0 + mtn * ridges * 52.0 * smoothstep(0.75, 0.35, r));
  // gentle beaches
  let sh = SEAU + 1.0;
  if (h > sh - 3.0 && h < sh + 4.0) {
    h = mix(h, sh + (h - sh) * 0.45, 0.6);
  }
  return h;
}

struct Terrain {
  h: f32,
  water: f32,  // lake water level (or -1)
  lava: f32,   // lava level (or -1)
  volc: f32,   // volcanic influence 0..1
};

fn lakeCenterLevel() -> f32 {
  return floor(baseHeight(G.lake.xy)) + 2.0;
}

fn terrain(p: vec2f) -> Terrain {
  var t: Terrain;
  t.h = baseHeight(p);
  t.water = -1.0;
  t.lava = -1.0;
  t.volc = 0.0;

  // volcano cone with crater lava lake
  if (G.volcano.z > 0.0) {
    let d = length(p - G.volcano.xy);
    let rv = G.volcano.z;
    if (d < rv * 1.4) {
      t.volc = smoothstep(rv * 1.4, rv * 0.6, d);
    }
    if (d < rv) {
      let tt = d / rv;
      let n = fbm2(p * 0.05, 3) * 3.0 + ridge2(p * 0.03, 3) * 4.0 * tt;
      let cone = mix(G.volcano.w, SEAU + 4.0, pow(tt, 0.75)) + n;
      t.h = max(t.h, mix(t.h, cone, smoothstep(1.0, 0.75, tt)));
      // Crater: a bowl sunk into the cone top. Its rim follows the cone's own height at the crater edge
      // (plus a small lip) and the lava lake has one flat level well below the lowest rim point, so the
      // lake stays put instead of pouring down the flank as soon as the world starts.
      let cr = rv * 0.22;
      if (d < cr * 1.15) {
        let coneEdge = mix(G.volcano.w, SEAU + 4.0, pow(cr * 1.15 / rv, 0.75));
        let rim = coneEdge + n * 0.3 + 2.0;
        t.h = rim - 14.0 * smoothstep(cr * 1.15, cr * 0.5, d);
        if (d < cr) { t.lava = coneEdge - 6.0; }
      }
    }
  }

  // highland lake with guaranteed rim
  if (G.lake.z > 0.0) {
    let d = length(p - G.lake.xy) + fbm2(p * 0.03 + 5.0, 2) * G.lake.z * 0.18;
    let m = 1.0 - d / G.lake.z;
    if (m > 0.0) {
      let L = lakeCenterLevel();
      if (m > 0.22) {
        let k = clamp((m - 0.22) / 0.78, 0.0, 1.0);
        t.h = min(t.h, L - 1.0 - sqrt(k) * 9.0);
        t.water = L;
      } else {
        t.h = max(t.h, L + 1.0 + (m / 0.22) * 0.5);
      }
    }
  }
  return t;
}

fn tintNoise(p: vec3i, base: f32, amp: f32) -> u32 {
  let n = gnoise2(vec2f(f32(p.x), f32(p.z)) * (0.06 / VS)) * amp;
  let r = (u2f(hash3i(p)) - 0.5) * 60.0;
  return u32(clamp(base + n + r, 0.0, 255.0));
}

fn isCave(p: vec3i, hv: f32, roof: f32) -> bool {
  if (f32(p.y) > roof) { return false; }
  let y = f32(p.y) / VS;
  let h = hv / VS;
  if (y < 3.0 || y > h - 5.0) { return false; }
  let q = vec3f(f32(p.x) / VS, y * 1.4, f32(p.z) / VS);
  let a = gnoise3(q * 0.028);
  let b = gnoise3(q * 0.028 + vec3f(31.4, 17.2, 9.9));
  let tunnel = a * a + b * b < 0.010 * G.misc.y;
  let cham = gnoise3(q * 0.012 + vec3f(5.0, 2.0, 8.0)) > 0.42 - 0.08 * smoothstep(40.0, 8.0, y);
  return tunnel || (cham && y < h - 10.0);
}

// Pass 1: terrain height field (kept separate so the column pass stays small).
@compute @workgroup_size(8, 8)
fn genHeights(@builtin(global_invocation_id) gid: vec3u) {
  let x = i32(gid.x);
  let z = i32(gid.y);
  if (x >= WX || z >= WZ) { return; }
  let pu = (vec2f(f32(x), f32(z)) + 0.5) / VS;
  let T = terrain(pu);
  var h = T.h * VS;
  // sub-unit relief: finer voxels get small bumps and rills instead of perfectly smooth slopes
  if (VS > 1.0 && T.h > SEAU + 2.0) {
    h += (gnoise2(pu * 0.9) * 0.6 + gnoise2(pu * 2.3) * 0.25) * smoothstep(SEAU + 2.0, SEAU + 5.0, T.h) * (VS - 1.0);
  }
  hbuf[colIndex(x, z)] = vec4f(h, select(-1.0, T.water * VS, T.water >= 0.0), select(-1.0, T.lava * VS, T.lava >= 0.0), T.volc);
}

fn hAt(x: i32, z: i32) -> f32 {
  return hbuf[colIndex(clamp(x, 0, WX - 1), clamp(z, 0, WZ - 1))].x;
}

// Pass 2: fill every voxel of a column.
@compute @workgroup_size(8, 8)
fn genColumns(@builtin(global_invocation_id) gid: vec3u) {
  let x = i32(gid.x);
  let z = i32(gid.y);
  if (x >= WX || z >= WZ) { return; }
  let p = (vec2f(f32(x), f32(z)) + 0.5) / VS; // unit space for all noise lookups
  let T4 = hbuf[colIndex(x, z)];
  var T: Terrain;
  T.h = T4.x;
  T.water = T4.y;
  T.lava = T4.z;
  T.volc = T4.w;
  let so = max(2, i32(round(2.0 * VS)));
  let slope = max(abs(hAt(x + so, z) - hAt(x - so, z)), abs(hAt(x, z + so) - hAt(x, z - so))) / f32(2 * so);
  let hi = i32(floor(T.h));
  let sea = SEA_LEVEL;

  // biome
  var biome = B_WOODLAND;
  let forest = fbm2(p * 0.006 + vec2f(77.0, 13.0), 3);
  if (forest > 0.12) { biome = B_FOREST; } else if (forest < -0.22) { biome = B_MEADOW; }
  let gd = length(p - G.grove.xy) + fbm2(p * 0.02, 2) * 18.0;
  if (G.grove.z > 0.0 && gd < G.grove.z) { biome = B_GROVE; }
  if (f32(hi) > f32(WY) * 0.6) { biome = B_MOUNTAIN; }
  if (f32(hi) > f32(WY) * 0.73 + fbm2(p * 0.05, 2) * 4.0 * VS) { biome = B_SNOW; }
  if (T.volc > 0.35) { biome = B_VOLCANIC; }
  let iv = i32(round(VS));
  if (hi <= sea + 2 * iv && T.water < 0.0) { biome = B_BEACH; }
  if (hi < sea - iv && T.water < 0.0) { biome = B_OCEAN; }

  let cliff = slope > 1.25;
  var topM = MAT_GRASS;
  var subM = MAT_DIRT;
  var deepM = MAT_STONE;
  var soil = i32((3.0 + u2f(hash2i(x, z)) * 2.0) * VS);
  switch (biome) {
    case 0u: { topM = select(MAT_SAND, MAT_GRAVEL, hi < sea - 10 * iv); subM = MAT_SAND; }
    case 1u: { topM = MAT_SAND; subM = MAT_SAND; soil = 5 * iv; }
    case 5u: { topM = select(MAT_GRASS, MAT_STONE, slope > 0.8); }
    case 6u: { topM = MAT_SNOW; subM = select(MAT_DIRT, MAT_STONE, slope > 0.8); }
    case 7u: {
      topM = select(MAT_BASALT, MAT_ASH, fbm2(p * 0.08, 2) > 0.1);
      subM = MAT_BASALT;
      deepM = MAT_BASALT;
      if (fbm2(p * 0.05 + 9.0, 2) > 0.35) { topM = MAT_OBSIDIAN; }
    }
    case 8u: { topM = MAT_MAGIC_GRASS; }
    default: {}
  }
  if (T.water >= 0.0 && hi < i32(T.water) + iv) { topM = select(MAT_SAND, MAT_GRAVEL, hi < i32(T.water) - 4 * iv); subM = MAT_SAND; }
  // Sand, gravel and ash are only stable up to ~45 degrees. Steeper beds (drop-offs under the sea, lake
  // banks, volcano flanks) would avalanche for minutes after generation and keep the simulation busy,
  // so they become rock, including the layer underneath, which would otherwise be exposed sideways.
  let granTop = topM == MAT_SAND || topM == MAT_GRAVEL || topM == MAT_ASH;
  if (granTop && slope > 0.85) {
    topM = select(MAT_STONE, MAT_BASALT, biome == B_VOLCANIC);
    if (subM == MAT_SAND || subM == MAT_GRAVEL) { subM = topM; }
  }
  if (cliff && biome != B_BEACH && biome != B_OCEAN) {
    topM = select(MAT_STONE, MAT_MOSS, fbm2(p * 0.07, 2) > 0.25 && biome != B_VOLCANIC && biome != B_SNOW);
    subM = select(MAT_STONE, MAT_BASALT, biome == B_VOLCANIC);
  }

  // floating islands
  var islTop = -1;
  var islBot = 0;
  for (var i = 0; i < 4; i++) {
    let I = G.isl[i];
    if (I.z <= 0.0) { continue; }
    let d = length(p - I.xy) + fbm2(p * 0.04 + f32(i) * 7.0, 3) * I.z * 0.22;
    if (d < I.z) {
      let k = 1.0 - (d / I.z) * (d / I.z);
      let top = I.w + fbm2(p * 0.05, 2) * 2.0;
      let thick = pow(k, 0.7) * I.z * 0.9 + fbm2(p * 0.09 + 3.0, 3) * 4.0;
      islTop = i32(top * VS);
      islBot = i32((top - max(thick, 1.0)) * VS);
    }
  }

  var hangLen = 0;
  let hh = hash2i(x * 3 + 11, z * 5 + 2);
  if (islTop > 0 && u2f(hh) < 0.1) { hangLen = i32((1.0 + u2f(pcg(hh)) * 5.0) * VS); }
  var groundTop = hi + 1;
  var isWater = 0u;
  var crystalLeft = 0;
  var prevSolid = true;
  // Caves stay sealed: their roof is below the lowest surface around the column, minus the deepest
  // soil (sand on beaches, sea and lake beds), minus two units of static stone. Otherwise sand drops
  // into the cave and the sea or a lake drains after it, keeping the world busy forever.
  var hmin = T.h;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dx = -1; dx <= 1; dx++) {
      hmin = min(hmin, hAt(x + dx, z + dz));
      hmin = min(hmin, hAt(x + dx * so, z + dz * so));
    }
  }
  let caveRoof = hmin - 7.0 * VS;
  var caveNext = isCave(vec3i(x, 1, z), T.h, caveRoof);
  let r0 = hash2i(x * 7 + 1, z * 13 + 5);
  let plantRoll = u2f(r0);
  let plantH = max(1, i32((0.8 + u2f(pcg(r0)) * 2.4) * VS));
  let flowerH = min(plantH, max(2, i32(2.0 * VS)));
  for (var y = 0; y < WY; y++) {
    let c = vec3i(x, y, z);
    var m = MAT_AIR;
    var d = 0u;
    var tint = u32(u2f(hash3i(c)) * 255.0);
    let cave = caveNext;
    caveNext = isCave(vec3i(x, y + 1, z), T.h, caveRoof);
    if (y == 0) {
      m = MAT_BEDROCK;
    } else if (y <= hi) {
      let depth = hi - y;
      if (depth == 0) { m = topM; }
      else if (depth < soil) { m = subM; }
      else {
        m = deepM;
        if (deepM == MAT_STONE && gnoise3(vec3f(c) * (0.09 / VS)) > 0.62) { m = MAT_GOLD; }
        if (y < 10 * iv && deepM == MAT_STONE && gnoise3(vec3f(c) * (0.05 / VS) + 3.0) > 0.5) { m = MAT_BASALT; }
      }
      if (cave && depth > 3 * iv) {
        m = MAT_AIR;
        if (prevSolid) {
          let rr = u2f(hash3i(c + vec3i(11, 0, 3)));
          if (rr < 0.035) { m = MAT_MUSHROOM; }
          else if (rr < 0.05) { crystalLeft = i32((1.0 + u2f(pcg(hash3i(c))) * 5.0) * VS); }
          else if (y < 14 * iv && rr < 0.08) { m = MAT_LAVA; }
        }
        if (crystalLeft > 0) { m = MAT_CRYSTAL; crystalLeft -= 1; }
        if (!caveNext && y + 1 <= hi - 4 * iv && u2f(hash3i(c + vec3i(5, 9, 1))) < 0.04) { m = MAT_CRYSTAL; }
      }
    } else {
      if (y <= sea) { m = MAT_WATER; isWater = 1u; }
      else if (T.water >= 0.0 && f32(y) <= T.water) { m = MAT_WATER; isWater = 1u; }
      else if (T.lava >= 0.0 && f32(y) <= T.lava) { m = MAT_LAVA; isWater = 1u; }
      else if (y <= hi + plantH && (topM == MAT_GRASS || topM == MAT_MAGIC_GRASS) && !cliff) {
        let k = y - hi;
        var gp = 0.0; var fp = 0.0; var mp = 0.0;
        switch (biome) {
          case 2u: { gp = 0.34; fp = 0.06; }
          case 3u: { gp = 0.18; fp = 0.015; mp = 0.002; }
          case 4u: { gp = 0.08; fp = 0.004; mp = 0.012; }
          case 5u: { gp = 0.10; fp = 0.01; }
          case 8u: { gp = 0.0; mp = 0.05; fp = 0.0; }
          default: {}
        }
        if (plantRoll < fp) {
          if (k == flowerH) { m = MAT_FLOWER; tint = r0 >> 8u; } else if (k < flowerH) { m = MAT_TALLGRASS; }
        } else if (plantRoll < fp + mp) {
          if (k <= max(1, iv - 1)) { m = MAT_MUSHROOM; }
        } else if (plantRoll < fp + mp + gp) {
          m = MAT_TALLGRASS;
          tint = tintNoise(c, 120.0 + f32(k) / VS * 30.0, 60.0);
        }
      }
    }
    // floating island body
    if (islTop > 0 && y >= islBot && y <= islTop) {
      let dd = islTop - y;
      if (dd == 0) { m = MAT_GRASS; }
      else if (dd < 3 * iv) { m = MAT_DIRT; }
      else { m = MAT_STONE; }
    }
    if (islTop > 0 && y > islTop && y <= islTop + iv && u2f(hash2i(x + 3, z + 9)) < 0.25) { m = MAT_TALLGRASS; }
    if (islTop > 0 && y < islBot && y >= islBot - hangLen) { m = MAT_CRYSTAL; }

    if (m == MAT_GRASS || m == MAT_LEAVES || m == MAT_MAGIC_GRASS || m == MAT_SAND) {
      tint = tintNoise(c, 128.0, 70.0);
    }
    if (m == MAT_WATER || m == MAT_LAVA) { d = 0u; }
    if (m == MAT_CHARCOAL) { d = 0u; }
    prevSolid = m != MAT_AIR && matKind(m) != K_PLANT && matKind(m) != K_LIQUID;
    vox[vidx(c)] = mkvox(m, d, tint);
  }
  if (islTop > 0) { groundTop = islTop + 1; isWater = 0u; }
  // ground top (10 bits) | biome (4) | water | cliff | terrain height (10 bits)
  let hcl = u32(clamp(groundTop, 0, 1023));
  colInfo[colIndex(x, z)] = hcl | (biome << 10u) | (isWater << 14u) | (select(0u, 1u, cliff) << 15u) | (u32(clamp(hi, 0, 1023)) << 16u);
}

// one tree candidate per 9 x 9 unit cell (dispatch size must match, see World.ts)
const TREE_CELL: i32 = i32(round(9.0 * VS));
fn wload(i: u32) -> u32 { return vox[i]; }
fn wstore(i: u32, v: u32) { vox[i] = v; }

@compute @workgroup_size(256)
fn genTrees(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    nprims = 0u;
    wgValid = 0u;
    wgSnowy = 0u;
    let cell = TREE_CELL;
    let iv = i32(round(VS));
    var s = hash2i(i32(wg.x) * 31 + 7, i32(wg.y) * 17 + 3);
    let px = i32(wg.x) * cell + i32(rnd(&s) * f32(cell));
    let pz = i32(wg.y) * cell + i32(rnd(&s) * f32(cell));
    let m4 = 4 * iv;
    if (px >= m4 && pz >= m4 && px < WX - m4 && pz < WZ - m4) {
      let ci = colInfo[colIndex(px, pz)];
      let top = i32(ci & 0x3FFu);
      let biome = (ci >> 10u) & 0xFu;
      let water = (ci >> 14u) & 1u;
      let cliff = (ci >> 15u) & 1u;
      let o3 = 3 * iv;
      let hN = i32(colInfo[colIndex(px, pz - o3)] & 0x3FFu);
      let hS = i32(colInfo[colIndex(px, pz + o3)] & 0x3FFu);
      let hE = i32(colInfo[colIndex(px + o3, pz)] & 0x3FFu);
      let hW = i32(colInfo[colIndex(px - o3, pz)] & 0x3FFu);
      let rough = max(max(abs(hN - top), abs(hS - top)), max(abs(hE - top), abs(hW - top))) / iv;
      let r = rnd(&s);
      let dens = G.misc.x;
      var kind = 99u;
      if (water == 0u && cliff == 0u && rough < 5 && top > SEA_LEVEL + iv) {
        switch (biome) {
          case 1u: { if (r < 0.05 * dens) { kind = T_PALM; } }
          case 2u: {
            if (r < 0.035 * dens) { kind = T_OAK; }
            else if (r < 0.05 * dens) { kind = T_BIRCH; }
            else if (r < 0.065) { kind = T_BOULDER; }
            else if (r < 0.071) { kind = T_RUIN; }
          }
          case 3u: {
            if (r < 0.16 * dens) { kind = select(T_OAK, T_BIRCH, rnd(&s) < 0.35); }
            else if (r < 0.19) { kind = T_BOULDER; }
            else if (r < 0.194) { kind = T_RUIN; }
          }
          case 4u: {
            if (r < 0.5 * dens) {
              let q = rnd(&s);
              kind = select(select(T_OAK, T_BIRCH, q < 0.25), T_PINE, q > 0.8);
            } else if (r < 0.53) { kind = T_BOULDER; }
          }
          case 5u: { if (r < 0.22 * dens) { kind = T_PINE; } else if (r < 0.3) { kind = T_BOULDER; } }
          case 6u: { if (r < 0.08 * dens) { kind = T_PINE; wgSnowy = 1u; } }
          case 7u: { if (r < 0.05) { kind = T_DEAD; } else if (r < 0.09) { kind = T_BOULDER; } }
          case 8u: { if (r < 0.3 * dens) { kind = T_SPIRIT; } else if (r < 0.36) { kind = T_BOULDER; } }
          default: {}
        }
      }
      // floating island tops get a few trees regardless of biome
      if (water == 0u && top > i32(f32(WY) * 0.72) && biome != 6u && biome != 5u && r < 0.12) { kind = T_OAK; }
      // hand-placed giant trees
      for (var g = 0; g < 2; g++) {
        let gp = G.giant[g];
        if (gp.z > 0.5) {
          let gx = i32(gp.x * VS) / cell;
          let gz = i32(gp.y * VS) / cell;
          if (gx == i32(wg.x) && gz == i32(wg.y) && water == 0u && top > SEA_LEVEL + iv) {
            kind = T_GIANT;
          }
        }
      }
      if (kind != 99u) {
        let scale = select(1.0, 0.85, biome == 6u);
        buildTree(kind, vec3f(f32(px) + 0.5, f32(top), f32(pz) + 0.5), &s, scale);
        if (nprims > 0u) {
          primBounds();
          wgValid = 1u;
        }
      }
    }
  }
  workgroupBarrier();
  if (workgroupUniformLoad(&wgValid) == 0u) { return; }
  fillPrims(li, 256u);
}
