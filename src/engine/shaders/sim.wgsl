// ===================== Active-brick list =====================
//#entry compactClear
@compute @workgroup_size(1)
fn compactClear() {
  atomicStore(&misc[M_ACTIVE], 0u);
  atomicStore(&misc[M_FIRE], 0u);
  atomicStore(&misc[M_LAVA], 0u);
  atomicStore(&misc[M_WATERMOVE], 0u);
  atomicStore(&misc[M_DETACH], 0u);
}

//#entry compact
@compute @workgroup_size(256)
fn compact(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= NUM_BRICKS) { return; }
  if (atomicLoad(&brickActive[b]) >= P.frame) {
    let k = atomicAdd(&misc[M_ACTIVE], 1u);
    activeList[1u + k] = b;
  }
}

//#entry compactFinal
@group(0) @binding(8) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1)
fn compactFinal() {
  let n = atomicLoad(&misc[M_ACTIVE]);
  activeList[0] = n;
  args[0] = min(n, 256u);
  args[1] = (n + 255u) / 256u;
  args[2] = 1u;
  if (n == 0u) { args[0] = 0u; args[1] = 1u; }
}

// ===================== Cellular automaton step (Margolus 2x2x2) =====================
//#entry step
fn isGas(m: u32) -> bool { return matKind(m) == K_GAS; }
fn isLiquid(m: u32) -> bool { return matKind(m) == K_LIQUID; }

// can `mover` (top) sink into `below`?
fn canSink(wt: u32, wb: u32) -> bool {
  let mt = vmat(wt);
  let mb = vmat(wb);
  let kt = matKind(mt);
  let kb = matKind(mb);
  if (kt != K_SEMI && kt != K_GRANULAR && kt != K_LIQUID) { return false; }
  if (!(kb == K_AIR || kb == K_GAS || kb == K_LIQUID || kb == K_PLANT || (kb == K_GRANULAR && kt == K_LIQUID))) { return false; }
  if (kt == K_SEMI && kb == K_GRANULAR) { return false; }
  return matDensity(mt) > matDensity(mb);
}
// can a gas (below) rise into `above`?
fn canRise(wb: u32, wt: u32) -> bool {
  let mb = vmat(wb);
  let mt = vmat(wt);
  if (!isGas(mb)) { return false; }
  let kt = matKind(mt);
  if (kt == K_AIR) { return true; }
  if (kt == K_GAS) { return matDensity(mt) > matDensity(mb); }
  return false;
}
fn openCell(w: u32) -> bool {
  if (visParticle(w)) { return false; }
  let k = matKind(vmat(w));
  return k == K_AIR || k == K_GAS || k == K_PLANT;
}
fn crushPlant(w: u32) -> u32 {
  if (matKind(vmat(w)) == K_PLANT) { return 0u; }
  return w;
}

fn heatOf(w: u32) -> f32 {
  let m = vmat(w);
  if (m == MAT_FIRE) { return 1.0; }
  if (m == MAT_BURNING_WOOD) { return 1.4; }
  if (m == MAT_BURNING_LEAVES) { return 1.0; }
  if (m == MAT_LAVA) { return 3.5; }
  if (m == MAT_EMBER) { return select(0.0, 0.5, vdata(w) > 90u); }
  if (m == MAT_CHARCOAL) { return select(0.0, 0.12, vdata(w) > 160u); }
  return 0.0;
}

fn igniteWord(w: u32, s: ptr<function, u32>) -> u32 {
  let m = vmat(w);
  let into = matBurnInto(m);
  if (into == MAT_FIRE) { return mkvox(MAT_FIRE, 170u + u32(rnd(s) * 85.0), vtint(w)); }
  if (into == MAT_BURNING_WOOD) { return (w & 0x7F000000u) | mkvox(MAT_BURNING_WOOD, 190u + u32(rnd(s) * 65.0), vtint(w)); }
  if (into == MAT_BURNING_LEAVES) { return (w & 0x7F000000u) | mkvox(MAT_BURNING_LEAVES, 140u + u32(rnd(s) * 100.0), vtint(w)); }
  if (into == MAT_DIRT) { return mkvox(MAT_DIRT, 0u, 10u + u32(rnd(s) * 40.0)); }
  if (into == MAT_EMBER) { return mkvox(MAT_EMBER, 255u, vtint(w)); }
  return w;
}

fn steamWord(s: ptr<function, u32>) -> u32 { return mkvox(MAT_STEAM, 150u + u32(rnd(s) * 100.0), u32(rnd(s) * 255.0)); }
fn waterWord(s: ptr<function, u32>) -> u32 { return mkvox(MAT_WATER, 255u, u32(rnd(s) * 255.0)); }

@compute @workgroup_size(64)
fn step(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let listIdx = wg.x + wg.y * 256u;
  if (listIdx >= activeList[0]) { return; }
  let b = activeList[1u + listIdx];
  let bc = brickCoord(b);
  let lb = vec3i(i32(li & 3u), i32((li >> 2u) & 3u), i32(li >> 4u));
  let o = bc * 8 + P.offset + lb * 2;
  var s = pcg(b * 64u + li + P.seed * 977u);

  var w: array<u32, 8>;
  var orig: array<u32, 8>;
  var valid: array<bool, 8>;
  var moved: array<bool, 8>;
  var anyLive = false;
  for (var i = 0u; i < 8u; i++) {
    let c = o + vec3i(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
    valid[i] = inWorld(c);
    moved[i] = false;
    if (valid[i]) { w[i] = atomicLoad(&voxA[vidx(c)]); } else { w[i] = mkvox(MAT_BEDROCK, 0u, 0u) | PARTICLE_BIT; }
    orig[i] = w[i];
    let k = matKind(vmat(w[i]));
    if (!visParticle(w[i]) && k != K_AIR && k != K_STATIC) { anyLive = true; }
  }
  if (!anyLive) { return; }

  // ---------------- reactions ----------------
  for (var i = 0u; i < 8u; i++) {
    let wi = w[i];
    if (visParticle(wi)) { continue; }
    let m = vmat(wi);
    let k = matKind(m);
    if (m == MAT_AIR || k == K_STATIC) { continue; }
    let heat = heatOf(wi);
    if (heat > 0.0) {
      for (var j = 0u; j < 8u; j++) {
        if (j == i || visParticle(w[j])) { continue; }
        let mj = vmat(w[j]);
        if (mj == MAT_AIR) { continue; }
        let f = matFlam(mj);
        // upward bias: fire climbs
        let up = select(1.0, 2.2, ((j >> 1u) & 1u) > ((i >> 1u) & 1u));
        if (f > 0.0 && rnd(&s) < f * heat * up * P.fireSpread) {
          w[j] = igniteWord(w[j], &s);
          // grass fires lick upward
          if (mj == MAT_GRASS && ((j >> 1u) & 1u) == 0u && vmat(w[j + 2u]) == MAT_AIR && rnd(&s) < 0.5) {
            w[j + 2u] = mkvox(MAT_FIRE, 120u + u32(rnd(&s) * 60.0), 0u);
          }
          continue;
        }
        if (mj == MAT_WATER) {
          if (m == MAT_LAVA) {
            w[i] = mkvox(select(MAT_OBSIDIAN, MAT_BASALT, rnd(&s) < 0.4), 0u, u32(rnd(&s) * 255.0));
            w[j] = steamWord(&s);
            break;
          }
          if (m == MAT_FIRE) { w[i] = select(0u, steamWord(&s), rnd(&s) < 0.5); break; }
          if (m == MAT_BURNING_WOOD || m == MAT_BURNING_LEAVES) {
            w[i] = (wi & 0x7F000000u) | mkvox(MAT_CHARCOAL, 30u, vtint(wi));
            if (rnd(&s) < 0.3) { w[j] = steamWord(&s); }
            break;
          }
          if (m == MAT_EMBER) { w[i] = mkvox(MAT_ASH, 0u, vtint(wi)); if (rnd(&s) < 0.3) { w[j] = steamWord(&s); } break; }
        }
        if ((mj == MAT_ICE || mj == MAT_SNOW) && rnd(&s) < 0.04 * heat) { w[j] = waterWord(&s); }
        if (m == MAT_LAVA && mj == MAT_SAND && rnd(&s) < 0.003) { w[j] = mkvox(MAT_GLASS, 0u, vtint(w[j])); }
        if (m == MAT_LAVA && (mj == MAT_STEAM || mj == MAT_SMOKE)) { continue; }
      }
      if (w[i] != wi) { continue; }
    }
    let d = vdata(wi);
    switch (m) {
      case MAT_FIRE: {
        let dec = 5u + u32(rnd(&s) * 9.0);
        if (d <= dec) {
          w[i] = select(0u, mkvox(MAT_SMOKE, 110u + u32(rnd(&s) * 120.0), 0u), rnd(&s) < 0.3);
        } else { w[i] = withData(wi, d - dec); }
      }
      case MAT_SMOKE: {
        let dec = 1u + u32(rnd(&s) * 2.5);
        if (d <= dec) { w[i] = 0u; } else { w[i] = withData(wi, d - dec); }
      }
      case MAT_STEAM: {
        let dec = 1u + u32(rnd(&s) * 2.5);
        if (d <= dec) { w[i] = select(0u, waterWord(&s), rnd(&s) < 0.1); } else { w[i] = withData(wi, d - dec); }
      }
      case MAT_BURNING_WOOD: {
        // flames
        for (var j = 0u; j < 8u; j++) {
          if (j != i && vmat(w[j]) == MAT_AIR && !visParticle(w[j]) && rnd(&s) < 0.07) {
            w[j] = mkvox(MAT_FIRE, 140u + u32(rnd(&s) * 100.0), 0u);
          }
        }
        // a trunk smoulders for half a minute before it chars through
        if (rnd(&s) < 0.035) {
          if (d <= 1u) {
            if (rnd(&s) < 0.72) { w[i] = (wi & 0x7F000000u) | mkvox(MAT_CHARCOAL, 255u, vtint(wi)); }
            else { w[i] = mkvox(MAT_EMBER, 255u, vtint(wi)); }
          } else { w[i] = withData(wi, d - 1u); }
        }
      }
      case MAT_BURNING_LEAVES: {
        for (var j = 0u; j < 8u; j++) {
          if (j != i && vmat(w[j]) == MAT_AIR && !visParticle(w[j]) && rnd(&s) < 0.05) {
            w[j] = mkvox(MAT_FIRE, 110u + u32(rnd(&s) * 90.0), 0u);
          }
        }
        // a few seconds of glowing in place, then most of the leaf goes up in flame; some ash drifts down
        if (rnd(&s) < 0.14) {
          if (d <= 1u) {
            let r = rnd(&s);
            if (r < 0.1) { w[i] = (wi & 0x7F000000u) | mkvox(MAT_CHARCOAL, 200u, vtint(wi)); }
            else if (r < 0.22) { w[i] = mkvox(MAT_ASH, 0u, vtint(wi)); }
            else { w[i] = mkvox(MAT_FIRE, 120u + u32(rnd(&s) * 80.0), 0u); }
          } else { w[i] = withData(wi, d - 1u); }
        }
      }
      case MAT_CHARCOAL: {
        if (d > 0u && rnd(&s) < 0.06) { w[i] = withData(wi, d - 1u); }
      }
      case MAT_EMBER: {
        if (rnd(&s) < 0.12) {
          if (d <= 2u) { w[i] = mkvox(MAT_ASH, 0u, vtint(wi)); } else { w[i] = withData(wi, d - 2u); }
        }
        if (d > 150u) {
          for (var j = 0u; j < 8u; j++) {
            if (j != i && vmat(w[j]) == MAT_AIR && !visParticle(w[j]) && rnd(&s) < 0.02) {
              w[j] = mkvox(MAT_FIRE, 90u + u32(rnd(&s) * 80.0), 0u);
            }
          }
        }
      }
      default: {}
    }
    // plants pop off when unsupported
    if (k == K_PLANT && ((i >> 1u) & 1u) == 1u) {
      let bk = matKind(vmat(w[i - 2u]));
      if (!visParticle(w[i - 2u]) && (bk == K_AIR || bk == K_GAS || bk == K_LIQUID)) { w[i] = 0u; }
    }
  }

  // ---------------- vertical movement ----------------
  for (var col = 0u; col < 4u; col++) {
    let bi = (col & 1u) + ((col >> 1u) << 2u);
    let ti = bi + 2u;
    let wt = w[ti];
    let wb = w[bi];
    if (visParticle(wt) || visParticle(wb)) { continue; }
    if (canSink(wt, wb)) {
      if (rnd(&s) < mats[vmat(wt)].p0.w) {
        var nt = crushPlant(wb);
        var nb = wt;
        if (isLiquid(vmat(nb))) { nb = withData(nb, 255u); }
        w[ti] = nt; w[bi] = nb;
        moved[ti] = true; moved[bi] = true;
      }
    } else if (canRise(wb, wt)) {
      if (rnd(&s) < mats[vmat(wb)].p0.w) {
        w[ti] = wb; w[bi] = wt;
        moved[ti] = true; moved[bi] = true;
      }
    }
  }

  // ---------------- diagonal slides ----------------
  for (var col = 0u; col < 4u; col++) {
    let ti = (col & 1u) + ((col >> 1u) << 2u) + 2u;
    if (moved[ti]) { continue; }
    let wt = w[ti];
    if (visParticle(wt)) { continue; }
    let kt = matKind(vmat(wt));
    if (kt != K_GRANULAR && kt != K_LIQUID) { continue; }
    let start = rndU(&s) % 3u;
    for (var q = 0u; q < 3u; q++) {
      let oc = (col + 1u + (start + q) % 3u) % 4u;
      let tb = (oc & 1u) + ((oc >> 1u) << 2u);
      if (moved[tb] || moved[tb + 2u]) { continue; }
      if (visParticle(w[tb])) { continue; }
      if (!openCell(w[tb + 2u]) && !isLiquid(vmat(w[tb + 2u]))) { continue; }
      if (canSink(wt, w[tb])) {
        if (rnd(&s) < mats[vmat(wt)].p0.w * 0.9) {
          var nb = wt;
          if (kt == K_LIQUID) { nb = withData(nb, 255u); }
          w[ti] = crushPlant(w[tb]);
          w[tb] = nb;
          moved[ti] = true; moved[tb] = true;
        }
        break;
      }
    }
  }

  // ---------------- horizontal flow (liquids) & gas drift ----------------
  for (var i = 0u; i < 8u; i++) {
    if (moved[i]) { continue; }
    let wi = w[i];
    if (visParticle(wi)) { continue; }
    let m = vmat(wi);
    let k = matKind(m);
    let layer = (i >> 1u) & 1u;
    if (k == K_LIQUID) {
      // supported?
      var below: u32;
      if (layer == 1u) { below = w[i - 2u]; }
      else { below = voxAtA(o + vec3i(i32(i & 1u), -1, i32((i >> 2u) & 1u))); }
      if (!visParticle(below) && canSink(wi, below)) { continue; }
      let start = rndU(&s) % 3u;
      for (var q = 0u; q < 3u; q++) {
        let sel = (start + q) % 3u;
        var j = i ^ 1u;
        if (sel == 1u) { j = i ^ 4u; }
        if (sel == 2u) { j = i ^ 5u; }
        if (moved[j] || !openCell(w[j])) { continue; }
        // drop-seeking move?
        var tbelow: u32;
        if (layer == 1u) { tbelow = w[j - 2u]; }
        else { tbelow = voxAtA(o + vec3i(i32(j & 1u), -1, i32((j >> 2u) & 1u))); }
        let drop = !visParticle(tbelow) && canSink(wi, tbelow);
        let energy = vdata(wi);
        let mp = mats[m].p0.w * P.waterFlow;
        if (drop) {
          if (rnd(&s) < mp) {
            let tw = crushPlant(w[j]);
            w[j] = withData(wi, 255u);
            w[i] = tw;
            moved[i] = true; moved[j] = true;
          }
          break;
        }
        if (energy > 0u && rnd(&s) < mp) {
          // viscous lava loses its momentum four times faster than water
          let dec = select(3u, 12u, m == MAT_LAVA);
          let ne = select(energy - dec, 0u, energy < dec);
          let tw = crushPlant(w[j]);
          w[j] = withData(wi, ne);
          w[i] = tw;
          moved[i] = true; moved[j] = true;
          break;
        }
      }
    } else if (k == K_GAS) {
      if (rnd(&s) < 0.35) {
        let sel = rndU(&s) % 3u;
        var j = i ^ 1u;
        if (sel == 1u) { j = i ^ 4u; }
        if (sel == 2u) { j = i ^ 5u; }
        if (!moved[j] && vmat(w[j]) == MAT_AIR && !visParticle(w[j])) {
          w[j] = wi; w[i] = 0u;
          moved[i] = true; moved[j] = true;
        }
      }
    }
  }

  // ---------------- the open sea is a reservoir ----------------
  // A one-voxel film of water lying on the sea surface sinks into it, and holes in the sea's top layer refill.
  // Poured water merges into the ocean instead of spreading over it, and the sea never drains.
  for (var i = 0u; i < 8u; i++) {
    let c = o + vec3i(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
    if (c.y != SEA_LEVEL + 1 && c.y != SEA_LEVEL) { continue; }
    let wi = w[i];
    if (visParticle(wi) || moved[i]) { continue; }
    let m = vmat(wi);
    if (m != MAT_WATER && m != MAT_AIR) { continue; }
    let layer = (i >> 1u) & 1u;
    var below: u32;
    var above: u32;
    if (layer == 1u) { below = w[i - 2u]; above = voxAtA(c + vec3i(0, 1, 0)); }
    else { below = voxAtA(c - vec3i(0, 1, 0)); above = w[i + 2u]; }
    if (visParticle(below) || vmat(below) != MAT_WATER) { continue; }
    if (c.y == SEA_LEVEL + 1 && m == MAT_WATER) {
      if (vmat(above) != MAT_WATER && rnd(&s) < 0.1) { w[i] = 0u; }
    } else if (c.y == SEA_LEVEL && m == MAT_AIR) {
      let na = w[i ^ 1u];
      let nb = w[i ^ 4u];
      if (vmat(na) == MAT_WATER && vmat(nb) == MAT_WATER && !visParticle(na) && !visParticle(nb) && rnd(&s) < 0.05) {
        w[i] = withData(waterWord(&s), 0u);
      }
    }
  }

  // energy diffusion: moving water wakes resting water
  var emax = 0u;
  for (var i = 0u; i < 8u; i++) {
    if (!visParticle(w[i]) && matKind(vmat(w[i])) == K_LIQUID) { emax = max(emax, vdata(w[i])); }
  }
  if (emax > 30u) {
    for (var i = 0u; i < 8u; i++) {
      if (!visParticle(w[i]) && matKind(vmat(w[i])) == K_LIQUID && vdata(w[i]) + 30u < emax) { w[i] = withData(w[i], emax - 30u); }
    }
  }

  // ---------------- write back ----------------
  for (var i = 0u; i < 8u; i++) {
    if (!valid[i] || w[i] == orig[i]) { continue; }
    let c = o + vec3i(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
    atomicStore(&voxA[vidx(c)], w[i]);
    markActive(c);
  }
}

// ===================== Structural support (trees) =====================
//#entry support
// Cells whose support distance keeps rising have probably lost their anchor. The CPU flood-fills the
// structure around one such cell per frame (picked at random) and turns it into a rigid body if it is loose.
// Hitting the limit is the fallback for whatever that misses (tiny fragments): the cell crumbles as debris.
const SUPPORT_LIMIT: u32 = 124u;
const DETACH_MIN: u32 = 8u;
var<workgroup> tile: array<u32, 1000>;

fn isStructW(w: u32) -> bool { return !visParticle(w) && matKind(vmat(w)) == K_STRUCT; }
fn isAnchorW(w: u32) -> bool {
  if (visParticle(w)) { return false; }
  let m = vmat(w);
  let k = matKind(m);
  return (k == K_STATIC || k == K_SEMI || k == K_GRANULAR) && !isTreeDebris(m);
}
fn tileIdx(l: vec3i) -> u32 { return u32(l.x + 1 + (l.y + 1) * 10 + (l.z + 1) * 100); }

var<workgroup> wgN: u32;
@compute @workgroup_size(256)
fn support(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let listIdx = wg.x + wg.y * 256u;
  if (li == 0u) { wgN = activeList[0]; }
  let n = workgroupUniformLoad(&wgN);
  if (listIdx >= n) { return; }
  let b = activeList[1u + listIdx];
  let origin = brickCoord(b) * 8;
  for (var i = li; i < 1000u; i += 256u) {
    let l = vec3i(i32(i % 10u), i32((i / 10u) % 10u), i32(i / 100u)) - vec3i(1);
    tile[i] = voxAtA(origin + l);
  }
  workgroupBarrier();
  var origW: array<u32, 2>;
  var cells: array<vec3i, 2>;
  for (var k = 0u; k < 2u; k++) {
    let vi = li + k * 256u;
    cells[k] = vec3i(i32(vi & 7u), i32((vi >> 3u) & 7u), i32(vi >> 6u));
    origW[k] = tile[tileIdx(cells[k])];
  }
  for (var it = 0; it < 4; it++) {
    var nw: array<u32, 2>;
    for (var k = 0u; k < 2u; k++) {
      let ti = tileIdx(cells[k]);
      let cw = tile[ti];
      nw[k] = cw;
      if (!isStructW(cw)) { continue; }
      var best = 127u;
      var nbr = array<u32, 6>(ti + 1u, ti - 1u, ti + 10u, ti - 10u, ti + 100u, ti - 100u);
      for (var q = 0; q < 6; q++) {
        let ww = tile[nbr[q]];
        if (isAnchorW(ww)) { best = 0u; break; }
        if (isStructW(ww)) { best = min(best, vsupport(ww)); }
      }
      // At fine voxel scales only every other cell along a path counts (a 6-connected step always flips
      // parity), so the 7-bit distance covers trees twice as many voxels long.
      let wc = origin + cells[k];
      let inc = select(1u, u32((wc.x + wc.y + wc.z) & 1), VS > 1.0);
      let ns = min(best + inc, 127u);
      nw[k] = withSupport(cw, ns);
    }
    workgroupBarrier();
    for (var k = 0u; k < 2u; k++) { tile[tileIdx(cells[k])] = nw[k]; }
    workgroupBarrier();
  }
  for (var k = 0u; k < 2u; k++) {
    let cw = tile[tileIdx(cells[k])];
    let c = origin + cells[k];
    if (isStructW(cw) && vsupport(cw) >= SUPPORT_LIMIT) {
      // broke loose: becomes a falling debris particle
      var s = pcg(vidx(c) ^ P.seed);
      let v = vec3f((rnd(&s) - 0.5) * 3.0, rnd(&s) * 1.5, (rnd(&s) - 0.5) * 3.0) * VS;
      spawnParticle(c, withSupport(cw, 0u), v, PMODE_BALLISTIC);
      continue;
    }
    if (isStructW(cw) && vsupport(cw) > vsupport(origW[k]) && vsupport(cw) >= DETACH_MIN) {
      // random winner among this frame's rising cells: 11 hash bits above the brick index + 1
      let key = (pcg(vidx(c) ^ P.seed) & 0xFFE00000u) | ((b + 1u) & 0x1FFFFFu);
      atomicMax(&misc[M_DETACH], key);
    }
    if (cw != origW[k]) {
      let i = vidx(c);
      casStore(i, origW[k], cw);
      markActive(c);
    }
  }
}

// ===================== Brick summaries (count, mask, uniformity, chunk counts) =====================
// Shared by the per-frame recount (active bricks) and the one-off pass after world generation.
//#entry summary
var<workgroup> sCnt: atomic<u32>;
var<workgroup> sFire: atomic<u32>;
var<workgroup> sFluid: atomic<u32>;
var<workgroup> sKeyMin: atomic<u32>;
var<workgroup> sKeyMax: atomic<u32>;
var<workgroup> sMask: array<atomic<u32>, 16>;

// 64 threads x 8 voxels (one x-row each) summarise brick b. Returns nothing; results land in workgroup vars.
fn summarizeBrick(b: u32, li: u32) {
  if (li == 0u) {
    atomicStore(&sCnt, 0u); atomicStore(&sFire, 0u); atomicStore(&sFluid, 0u);
    atomicStore(&sKeyMin, 0xFFFFFFFFu); atomicStore(&sKeyMax, 0u);
  }
  if (li < 16u) { atomicStore(&sMask[li], 0u); }
  workgroupBarrier();
  var c = 0u;
  var f = 0u;
  var fl = 0u;
  var bits = 0u;
  var kmin = 0xFFFFFFFFu;
  var kmax = 0u;
  for (var k = 0u; k < 8u; k++) {
    let w = atomicLoad(&voxA[(b << 9u) + li * 8u + k]);
    let m = vmat(w);
    let key = w & 0x800000FFu;
    kmin = min(kmin, key);
    kmax = max(kmax, key);
    if (m != 0u) { c += 1u; bits |= 1u << k; }
    if (m == MAT_FIRE || m == MAT_BURNING_WOOD || m == MAT_BURNING_LEAVES) { f += 1u; }
    if (m == MAT_LAVA) { fl |= 2u; }
    if (m == MAT_WATER) { fl |= 1u; }
    if (matKind(m) == K_STRUCT) { fl |= 4u; }
  }
  atomicAdd(&sCnt, c);
  atomicAdd(&sFire, f);
  atomicOr(&sFluid, fl);
  atomicMin(&sKeyMin, kmin);
  atomicMax(&sKeyMax, kmax);
  if (bits != 0u) { atomicOr(&sMask[li >> 2u], bits << ((li & 3u) * 8u)); }
  workgroupBarrier();
}

fn isWaterInfo(info: u32) -> bool { return (info & BI_UNIFORM) != 0u && ((info >> 16u) & 0xFFu) == MAT_WATER; }

// Thread 0..15 write the mask; thread 0 writes the info word and keeps the chunk counters exact.
fn storeSummary(b: u32, li: u32, fresh: bool) -> u32 {
  if (li < 16u) { atomicStore(&bricks[MASK_OFF + b * 16u + li], atomicLoad(&sMask[li])); }
  var info = 0u;
  if (li == 0u) {
    let n = atomicLoad(&sCnt);
    let kmin = atomicLoad(&sKeyMin);
    info = n;
    if (kmin == atomicLoad(&sKeyMax) && (kmin & PARTICLE_BIT) == 0u) { info |= BI_UNIFORM | ((kmin & 0xFFu) << 16u); }
    var old = 0u;
    if (!fresh) { old = atomicLoad(&bricks[b]); }
    atomicStore(&bricks[b], info);
    let ci = CHUNK_OFF + chunkIndex(brickCoord(b) >> vec3u(2u));
    let wasNE = (old & BI_COUNT) != 0u;
    let isNE = (info & BI_COUNT) != 0u;
    if (isNE && !wasNE) { atomicAdd(&bricks[ci], 1u); }
    if (wasNE && !isNE) { atomicSub(&bricks[ci], 1u); }
    let wasW = isWaterInfo(old);
    let isW = isWaterInfo(info);
    if (isW && !wasW) { atomicAdd(&bricks[ci], 0x10000u); }
    if (wasW && !isW) { atomicSub(&bricks[ci], 0x10000u); }
  }
  return info;
}

//#entry recount
var<workgroup> wgN2: u32;
@compute @workgroup_size(64)
fn recount(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let listIdx = wg.x + wg.y * 256u;
  if (li == 0u) { wgN2 = activeList[0]; }
  let n = workgroupUniformLoad(&wgN2);
  if (listIdx >= n) { return; }
  let b = activeList[1u + listIdx];
  summarizeBrick(b, li);
  storeSummary(b, li, false);
  if (li == 0u) {
    let fc = atomicLoad(&sFire);
    if (fc > 0u) {
      let bp = vec3f(brickCoord(b) * 8) + 4.0;
      let d = length(bp - P.playerPos) / VS;
      if (d < 64.0) { atomicAdd(&misc[M_FIRE], u32(f32(fc) / (VS * VS) * clamp(1.0 - d / 64.0, 0.0, 1.0))); }
    }
  }
}

//#entry brickInit
@compute @workgroup_size(64)
fn brickInit(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wg.x + wg.y * 1024u;
  if (b >= NUM_BRICKS) { return; }
  summarizeBrick(b, li);
  let info = storeSummary(b, li, true);
  if (li == 0u) {
    let n = info & BI_COUNT;
    let f = atomicLoad(&sFluid);
    // let freshly generated lava and open water surfaces settle for a couple of seconds
    var stamp = 0u;
    if ((f & 2u) != 0u || ((f & 1u) != 0u && n < 512u)) { stamp = P.frame + 150u; }
    // trees are generated without support distances: let the support pass work them out before play
    if ((f & 4u) != 0u) { stamp = max(stamp, P.frame + 90u); }
    atomicStore(&brickActive[b], stamp);
  }
}

// ===================== Occupancy readback for player physics =====================
//#entry occupancy
@group(0) @binding(8) var<storage, read_write> occ: array<u32>;
// 64^3 region, 4 bits per voxel: 0 air, 1 solid, 2 water, 3 lava, 4 fire, 5 soft (plants, particles), 6 gas
fn occCode(w: u32) -> u32 {
  if (visParticle(w)) { return 5u; }
  let m = vmat(w);
  if (m == MAT_AIR) { return 0u; }
  if (m == MAT_WATER) { return 2u; }
  if (m == MAT_LAVA) { return 3u; }
  if (m == MAT_FIRE) { return 4u; }
  let k = matKind(m);
  if (k == K_PLANT) { return 5u; }
  if (k == K_GAS) { return 6u; }
  return 1u;
}
@compute @workgroup_size(64)
fn occupancy(@builtin(global_invocation_id) gid: vec3u) {
  let wi = gid.x;
  if (wi >= 32768u) { return; }
  // word layout: 8 voxels along x per word; index = ((z * 64 + y) * 8 + xw)
  let xw = wi & 7u;
  let y = (wi >> 3u) & 63u;
  let z = wi >> 9u;
  var v = 0u;
  for (var i = 0u; i < 8u; i++) {
    let c = P.region.xyz + vec3i(i32(xw * 8u + i), i32(y), i32(z));
    var code = 1u;
    if (inWorld(c)) { code = occCode(atomicLoad(&voxA[vidx(c)])); }
    else if (c.y >= WY) { code = 0u; }
    v |= code << (i * 4u);
  }
  occ[wi] = v;
}
