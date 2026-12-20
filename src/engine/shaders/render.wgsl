// ---------------------------------------------------------------------------
// Megakernel: primary rays, sun shadows, 1-spp GI feeding a world-space
// per-voxel-face radiance cache (infinite bounces), water/glass/gloss,
// volumetric fire/smoke/steam, analytic spell lights, fog.
// Diffuse indirect light is written out separately (demodulated, per pixel) for the
// denoiser; outColor holds everything else.
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> mats: array<Mat, 64>;
@group(0) @binding(2) var<storage, read> vox: array<u32>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read_write> cacheKeys: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> cacheAccum: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> cacheData: array<vec4u>;
@group(0) @binding(7) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var outDepth: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var skyTex: texture_2d<f32>;
@group(0) @binding(10) var samp: sampler;
@group(0) @binding(11) var noiseTex: texture_2d<f32>;
@group(0) @binding(12) var<storage, read> lights: LightBuf;
@group(0) @binding(13) var<storage, read_write> probe: array<u32>;
// per-pixel diffuse indirect: rgb = this frame's GI sample (or the cached value), a = 1 sample / 0 cache / -1 none
@group(0) @binding(14) var outInd: texture_storage_2d<rgba16float, write>;
// what the indirect light is multiplied by (albedo, AO, fog...), a = face id or -1
@group(0) @binding(15) var outMod: texture_storage_2d<rgba16float, write>;

fn loadVox(i: u32) -> u32 { return vox[i]; }
fn loadBrick(i: u32) -> u32 { return bricks[i]; }
fn loadAux(i: u32) -> u32 { return bricks[i]; }

fn voxAt(c: vec3i) -> u32 {
  if (!inWorld(c)) { return 0u; }
  return vox[vidx(c)];
}

// ---------------------------------------------------------------- volumes
fn volLight() -> vec3f { return F.skyAmbient * 1.1 + F.sunColor * 0.22 * F.sunVis; }
// extinction / scattering per 25 cm unit (path lengths below are converted from voxels)
const WATER_SIG = vec3f(0.30, 0.07, 0.042);
const WATER_SCAT = vec3f(0.010, 0.050, 0.062) * 0.12;
// radiance of an infinitely deep water column (matches volumeSegment's limit)
fn waterDeep() -> vec3f { return WATER_SCAT / WATER_SIG * volLight(); }

fn fireColor(life: f32) -> vec3f {
  let t = clamp(life, 0.0, 1.0);
  return mix(vec3f(1.0, 0.16, 0.02), vec3f(1.0, 0.62, 0.22), t) * (1.5 + 7.0 * t * t);
}

fn volumeSegment(m: u32, w: u32, dtVox: f32, r: ptr<function, TraceResult>) {
  if (dtVox <= 0.0) { return; }
  let dt = dtVox / VS;
  if (m == MAT_WATER) {
    let T = exp(-WATER_SIG * dt);
    (*r).inscat += (*r).trans * WATER_SCAT * volLight() * (1.0 - T) / WATER_SIG;
    (*r).trans *= T;
    return;
  }
  if (m == MAT_ICE) { (*r).trans *= exp(-vec3f(0.10, 0.045, 0.03) * dt); return; }
  if (m == MAT_GLASS) { (*r).trans *= exp(-vec3f(0.05, 0.02, 0.035) * dt); return; }
  let life = f32(vdata(w)) / 255.0;
  if (m == MAT_FIRE) {
    let sigma = 0.32;
    let T = exp(-sigma * dt);
    (*r).inscat += (*r).trans * fireColor(life) * (1.0 - T) / sigma;
    (*r).trans *= T;
    return;
  }
  let sigma = mats[m].p0.z * (0.25 + 0.75 * life);
  let T = exp(-sigma * dt);
  (*r).inscat += (*r).trans * mats[m].color.rgb * volLight() * (1.0 - T);
  (*r).trans *= T;
}

// ---------------------------------------------------------------- sky
fn skyRadiance(d: vec3f) -> vec3f {
  return textureSampleLevel(skyTex, samp, dirToSkyUV(d), 0.0).rgb;
}

fn cloudDensityAt(xz: vec2f) -> f32 {
  let p = xz * (0.0009 / VS) + F.wind * F.time * 0.00002;
  let n0 = textureSampleLevel(noiseTex, samp, p, 0.0).r;
  let n1 = textureSampleLevel(noiseTex, samp, p * 2.7 + vec2f(0.3, 0.7), 0.0).g;
  let n2 = textureSampleLevel(noiseTex, samp, p * 7.1 + vec2f(0.1, 0.2), 0.0).b;
  let n = n0 * 0.6 + n1 * 0.3 + n2 * 0.1;
  return smoothstep(1.0 - F.cloudCover, 1.0 - F.cloudCover + 0.25, n);
}

const CLOUD_H: f32 = 900.0 * VS;

fn cloudShadow(pos: vec3f) -> f32 {
  if (F.cloudCover <= 0.01 || F.sunDir.y <= 0.02) { return 1.0; }
  let t = (CLOUD_H - pos.y) / F.sunDir.y;
  let p = pos.xz + F.sunDir.xz * t;
  return 1.0 - 0.7 * cloudDensityAt(p);
}

fn starField(d: vec3f) -> vec3f {
  let q = d * 280.0;
  let c = vec3i(floor(q));
  let h = hash3i(c);
  if ((h & 1023u) > 6u) { return vec3f(0.0); }
  let f = fract(q) - 0.5;
  let s = exp(-dot(f, f) * 30.0);
  let tw = 0.6 + 0.4 * sin(F.time * (1.0 + u2f(h) * 4.0) + f32(h));
  let tint = mix(vec3f(0.7, 0.8, 1.0), vec3f(1.0, 0.85, 0.7), u2f(pcg(h)));
  return tint * s * tw * 2.5;
}

fn skyFull(ro: vec3f, rd: vec3f) -> vec3f {
  var c = skyRadiance(rd);
  let sd = F.skySun;
  // sun disk
  let cs = dot(rd, sd);
  if (cs > 0.99996) {
    let tr = exp(-vec3f(0.12, 0.25, 0.55) * 2.0 / max(sd.y + 0.12, 0.05));
    c += vec3f(60.0) * tr;
  }
  // moon + stars
  let md = -sd;
  if (F.starVis > 0.0) {
    if (rd.y > 0.0) { c += starField(rd) * F.starVis * smoothstep(0.0, 0.15, rd.y); }
    let cm = dot(rd, md);
    if (cm > 0.99985) {
      let mq = rd - md * cm;
      let crater = 0.75 + 0.25 * textureSampleLevel(noiseTex, samp, mq.xz * 30.0, 0.0).r;
      c += vec3f(0.9, 0.92, 1.0) * 3.0 * crater * F.starVis;
    }
    c += vec3f(0.5, 0.6, 1.0) * 0.06 * pow(max(cm, 0.0), 300.0) * F.starVis;
  }
  // clouds
  if (rd.y > 0.0 && F.cloudCover > 0.01) {
    let t = (CLOUD_H - ro.y) / rd.y;
    if (t > 0.0 && t < 60000.0 * VS) {
      let p = ro.xz + rd.xz * t;
      let dens = cloudDensityAt(p);
      if (dens > 0.0) {
        let dens2 = cloudDensityAt(p + F.sunDir.xz * 40.0 * VS);
        let lightAmt = clamp(1.15 - dens2, 0.25, 1.0);
        let phase = 0.6 + 1.2 * pow(max(dot(rd, F.sunDir), 0.0), 6.0);
        let cc = F.sunColor * lightAmt * phase * 0.45 + F.skyAmbient * 1.3;
        let fade = smoothstep(0.0, 0.12, rd.y);
        c = mix(c, cc, dens * fade * 0.95);
      }
    }
  }
  return c;
}

// ---------------------------------------------------------------- materials
fn flowerColor(t: u32) -> vec3f {
  switch (t % 6u) {
    case 0u: { return vec3f(0.85, 0.08, 0.10); }
    case 1u: { return vec3f(0.95, 0.75, 0.08); }
    case 2u: { return vec3f(0.20, 0.35, 0.95); }
    case 3u: { return vec3f(0.92, 0.92, 0.95); }
    case 4u: { return vec3f(0.65, 0.20, 0.85); }
    default: { return vec3f(0.95, 0.40, 0.65); }
  }
}

fn albedoOf(w: u32, cell: vec3i, face: u32) -> vec3f {
  let m = vmat(w);
  let md = mats[m];
  var c = md.color.rgb;
  let tv = f32(vtint(w)) / 255.0;
  c *= 1.0 + (tv - 0.5) * 2.0 * md.color.a;
  if (m == MAT_GRASS || m == MAT_MAGIC_GRASS) {
    if (face != 2u) { c *= 0.82; }
  } else if (m == MAT_FLOWER) {
    c = flowerColor(vtint(w));
  } else if (m == MAT_STONE || m == MAT_BASALT) {
    c *= 0.93 + 0.07 * sin(f32(cell.y) * (0.9 / VS) + f32(cell.x + cell.z) * (0.07 / VS));
  } else if (m == MAT_BRICK) {
    // masonry: courses 2 units tall, blocks 4 units long, 1-voxel mortar lines
    let ui = i32(round(VS));
    let row = cell.y / (2 * ui);
    let off = (row & 1) * 2 * ui;
    let mortar = (cell.y % (2 * ui) == 0) || (((cell.x + cell.z + off) % (4 * ui)) == 0);
    if (mortar) { c *= 0.72; }
  } else if (m == MAT_BIRCH) {
    let ui = max(i32(round(VS)), 1);
    if ((hash3i(cell / vec3i(ui, 2 * ui, ui)) & 7u) == 0u) { c *= 0.25; }
  } else if (m == MAT_WOOD || m == MAT_SPIRIT_WOOD) {
    if (face == 2u || face == 3u) { c *= 1.25; }
  } else if (m == MAT_GOLD) {
    if ((hash3i(cell) & 3u) == 0u) { c = vec3f(0.35, 0.33, 0.32); }
  }
  return max(c, vec3f(0.0));
}

fn emissionOf(w: u32, cell: vec3i, pos: vec3f) -> vec3f {
  let m = vmat(w);
  let e = mats[m].emit.rgb;
  if (e.x + e.y + e.z <= 0.0) { return vec3f(0.0); }
  let d = f32(vdata(w)) / 255.0;
  let h = u2f(hash3i(cell));
  if (m == MAT_LAVA) {
    let p = pos.xz * (0.035 / VS) + vec2f(F.time * 0.01, F.time * 0.006);
    let n = textureSampleLevel(noiseTex, samp, p, 0.0).r * 0.65 + textureSampleLevel(noiseTex, samp, p * 3.1, 0.0).g * 0.35;
    let crust = smoothstep(0.42, 0.62, n);
    return e * mix(1.25, 0.12, crust) * (0.9 + 0.1 * sin(F.time * 2.0 + h * 6.28));
  }
  if (m == MAT_CHARCOAL) { return e * d * d * (0.7 + 0.3 * sin(F.time * 3.0 + h * 20.0)); }
  if (m == MAT_EMBER) { return e * d * (0.6 + 0.4 * sin(F.time * 5.0 + h * 30.0)); }
  if (m == MAT_BURNING_WOOD) { return e * (0.55 + 0.45 * sin(F.time * 7.0 + h * 40.0)) * (0.4 + 0.6 * d); }
  if (m == MAT_BURNING_LEAVES) { return e * (0.5 + 0.5 * sin(F.time * 9.0 + h * 50.0)) * (0.25 + 0.75 * d); }
  if (m == MAT_CRYSTAL || m == MAT_RUNE || m == MAT_CRYSTAL_SHARD) { return e * (0.8 + 0.2 * sin(F.time * 1.3 + h * 6.28)); }
  if (m == MAT_MUSHROOM || m == MAT_MAGIC_LEAVES) { return e * (0.75 + 0.25 * sin(F.time * 0.9 + h * 6.28)); }
  return e;
}

// ---------------------------------------------------------------- GI cache
// Entries cover one face direction of a 2^GI_SHIFT voxel group, so finer voxels keep the same
// GI resolution (and sample count per entry) as 25 cm voxels; shadows and AO stay per voxel.
fn giCell(cell: vec3i) -> vec3i { return cell >> vec3u(GI_SHIFT); }
fn cacheKey(cell: vec3i, face: u32) -> u32 {
  let g = giCell(cell);
  return 0x80000000u | (face << 28u) | (u32(g.y) << 20u) | (u32(g.z) << 10u) | u32(g.x);
}

fn cacheFind(key: u32) -> i32 {
  var i = pcg(key) & CACHE_MASK;
  for (var k = 0; k < 12; k++) {
    let kk = atomicLoad(&cacheKeys[i]);
    if (kk == key) { return i32(i); }
    if (kk == 0u) { return -1; }
    i = (i + 1u) & CACHE_MASK;
  }
  return -1;
}

fn cacheInsert(key: u32) -> i32 {
  var i = pcg(key) & CACHE_MASK;
  for (var k = 0; k < 12; k++) {
    let r = atomicCompareExchangeWeak(&cacheKeys[i], 0u, key);
    if (r.exchanged || r.old_value == key) { return i32(i); }
    i = (i + 1u) & CACHE_MASK;
  }
  return -1;
}

fn cacheGet(cell: vec3i, face: u32) -> vec4f {
  return cacheGetKey(cacheKey(cell, face));
}
fn cacheGetKey(key: u32) -> vec4f {
  let s = cacheFind(key);
  if (s < 0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let d = cacheData[s];
  if (d.z == 0u) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let rg = unpack2x16float(d.x);
  let bd = unpack2x16float(d.y);
  return vec4f(rg.x, rg.y, bd.x, bd.y);
}

fn cacheAccumulate(key: u32, L: vec3f, direct: f32) {
  let s = cacheInsert(key);
  if (s < 0) { return; }
  let b = u32(s) * 5u;
  let q = vec3u(clamp(L, vec3f(0.0), vec3f(48.0)) * 256.0);
  atomicAdd(&cacheAccum[b], q.x);
  atomicAdd(&cacheAccum[b + 1u], q.y);
  atomicAdd(&cacheAccum[b + 2u], q.z);
  atomicAdd(&cacheAccum[b + 3u], u32(clamp(direct, 0.0, 1.0) * 4096.0));
  atomicAdd(&cacheAccum[b + 4u], 1u);
}

fn isSurface(w: u32) -> bool {
  let rc = matRClass(vmat(w));
  return rc == RC_OPAQUE || rc == RC_GLASS || rc == RC_WATER;
}

fn smoothIrr(cell: vec3i, face: u32, pos: vec3f) -> vec4f {
  // bilinear filtering between neighbouring GI groups on the face plane
  let a = face / 2u;
  let ua = (a + 1u) % 3u;
  let va = (a + 2u) % 3u;
  let n = faceNormalI(face);
  let G = 1 << GI_SHIFT;
  let gs = f32(G);
  let g = giCell(cell);
  let lu = clamp(pos[ua] / gs - f32(g[ua]), 0.0, 1.0) - 0.5;
  let lv = clamp(pos[va] / gs - f32(g[va]), 0.0, 1.0) - 0.5;
  var du = vec3i(0);
  du[ua] = select(-1, 1, lu > 0.0);
  var dv = vec3i(0);
  dv[va] = select(-1, 1, lv > 0.0);
  let wu = abs(lu);
  let wv = abs(lv);
  var acc = vec4f(0.0);
  var ws = 0.0;
  let c0 = cacheGet(cell, face);
  let w0 = (1.0 - wu) * (1.0 - wv);
  if (c0.w >= 0.0) { acc += c0 * w0; ws += w0; }
  for (var k = 0; k < 3; k++) {
    var off = du;
    var wk = wu * (1.0 - wv);
    if (k == 1) { off = dv; wk = (1.0 - wu) * wv; }
    if (k == 2) { off = du + dv; wk = wu * wv; }
    if (wk < 0.004) { continue; }
    // the matching voxel of the neighbouring group must be an exposed face too (no light leaks)
    let nc = cell + off * G;
    if (!isSurface(voxAt(nc))) { continue; }
    if (isSurface(voxAt(nc + n))) { continue; }
    let gg = cacheGet(nc, face);
    if (gg.w >= 0.0) { acc += gg * wk; ws += wk; }
  }
  if (ws <= 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  return acc / ws;
}

// Per-vertex voxel ambient occlusion, interpolated across the face.
fn aoSolid(c: vec3i) -> f32 {
  let w = voxAt(c);
  let rc = matRClass(vmat(w));
  return select(0.0, 1.0, rc == RC_OPAQUE && !visParticle(w));
}
fn cornerAO(s1: f32, s2: f32, c: f32) -> f32 {
  if (s1 + s2 > 1.5) { return 0.0; }
  return (3.0 - s1 - s2 - c) / 3.0;
}
fn voxelAO(cell: vec3i, face: u32, pos: vec3f) -> f32 {
  let a = face / 2u;
  let ua = (a + 1u) % 3u;
  let va = (a + 2u) % 3u;
  let base = cell + faceNormalI(face);
  var eu = vec3i(0);
  eu[ua] = 1;
  var ev = vec3i(0);
  ev[va] = 1;
  let um = aoSolid(base - eu);
  let up = aoSolid(base + eu);
  let vm = aoSolid(base - ev);
  let vp = aoSolid(base + ev);
  let a00 = cornerAO(um, vm, aoSolid(base - eu - ev));
  let a10 = cornerAO(up, vm, aoSolid(base + eu - ev));
  let a01 = cornerAO(um, vp, aoSolid(base - eu + ev));
  let a11 = cornerAO(up, vp, aoSolid(base + eu + ev));
  let fu = clamp(pos[ua] - f32(cell[ua]), 0.0, 1.0);
  let fv = clamp(pos[va] - f32(cell[va]), 0.0, 1.0);
  let ao = mix(mix(a00, a10, fu), mix(a01, a11, fu), fv);
  return ao * ao * (3.0 - 2.0 * ao);
}

// ---------------------------------------------------------------- sampling
fn cosineDir(n: vec3f, s: ptr<function, u32>) -> vec3f {
  let u1 = rnd(s);
  let u2 = rnd(s);
  let r = sqrt(u1);
  let phi = 6.2831853 * u2;
  let t = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
  let tx = normalize(cross(t, n));
  let ty = cross(n, tx);
  return normalize(tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

fn jitterDir(d: vec3f, ang: f32, s: ptr<function, u32>) -> vec3f {
  let u1 = rnd(s);
  let u2 = rnd(s);
  let t = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(d.y) > 0.9);
  let tx = normalize(cross(t, d));
  let ty = cross(d, tx);
  let r = ang * sqrt(u1);
  let phi = 6.2831853 * u2;
  return normalize(d + tx * (r * cos(phi)) + ty * (r * sin(phi)));
}

fn shadowVis(pos: vec3f, n: vec3f, ld: vec3f) -> f32 {
  let s = traceRay(pos + n * 0.003, ld, 420.0 * VS, TM_SHADOW);
  return dot(s.trans, vec3f(0.3333));
}

// ---------------------------------------------------------------- lights
fn pointLights(pos: vec3f, n: vec3f) -> vec3f {
  var acc = vec3f(0.0);
  let cnt = min(lights.count, 32u);
  for (var i = 0u; i < cnt; i++) {
    let L = lights.items[i];
    var lp = L.pos;
    if (L.kind == 1u) {
      let ab = L.pos2 - L.pos;
      let tt = clamp(dot(pos - L.pos, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
      lp = L.pos + ab * tt;
    }
    let dv = lp - pos;
    let d2 = dot(dv, dv);
    let ndl = max(dot(n, dv * inverseSqrt(max(d2, 1e-4))), 0.0);
    acc += L.color * ndl / (1.0 + d2 * (0.02 / (VS * VS)));
  }
  return acc;
}

fn lightGlows(ro: vec3f, rd: vec3f, tMax: f32) -> vec3f {
  var acc = vec3f(0.0);
  let cnt = min(lights.count, 32u);
  for (var i = 0u; i < cnt; i++) {
    let L = lights.items[i];
    if (L.kind == 1u) {
      // beam: closest approach between ray and segment
      let ab = L.pos2 - L.pos;
      let w0 = ro - L.pos;
      let a = dot(rd, rd);
      let b = dot(rd, ab);
      let c = dot(ab, ab);
      let d = dot(rd, w0);
      let e = dot(ab, w0);
      let den = a * c - b * b;
      var sc = 0.0;
      var tc = 0.0;
      if (den > 1e-6) {
        sc = (b * e - c * d) / den;
        tc = clamp((a * e - b * d) / den, 0.0, 1.0);
      }
      sc = dot(L.pos + ab * tc - ro, rd);
      if (sc > 0.0 && sc < tMax) {
        let q = ro + rd * sc - (L.pos + ab * tc);
        let d2 = dot(q, q);
        acc += L.color * (exp(-d2 / (L.width * L.width)) * 0.6 + 0.04 * L.width * L.width / (d2 + 0.05 * VS * VS));
      }
    } else {
      let oc = L.pos - ro;
      let tc = dot(oc, rd);
      if (tc > 0.0 && tc < tMax + L.radius) {
        let q = oc - rd * tc;
        let d2 = dot(q, q);
        let r2 = L.radius * L.radius;
        let core = select(0.0, 1.0, d2 < r2 && tc < tMax);
        acc += L.color * (core * 0.35 + exp(-d2 / (r2 * 1.5)) * 0.25 + 0.03 * r2 / (d2 + 0.3 * r2));
      }
    }
  }
  return acc;
}

// ---------------------------------------------------------------- shading
fn fallbackAmbient(n: vec3f) -> vec3f {
  return F.skyAmbient * (0.35 + 0.25 * n.y);
}

fn caustic(p: vec3f) -> f32 {
  let uv = p.xz * (0.05 / VS);
  let a = textureSampleLevel(noiseTex, samp, uv + vec2f(F.time * 0.013, F.time * 0.007), 0.0).r;
  let b = textureSampleLevel(noiseTex, samp, uv * 1.37 - vec2f(F.time * 0.009, F.time * 0.012), 0.0).g;
  let v = 1.0 - abs(a - b) * 4.0;
  return 0.45 + 2.2 * pow(clamp(v, 0.0, 1.0), 6.0);
}

// missInd: indirect light to assume where the cache has nothing yet (x < 0: sky-based guess)
fn shadeSecondary(h: TraceResult, ro: vec3f, rd: vec3f, underwater: bool, missInd: vec3f) -> vec3f {
  let m = vmat(h.voxel);
  let pos = ro + rd * h.t;
  let n = faceNormal(h.face);
  if (matRClass(m) == RC_WATER) {
    return vec3f(0.02, 0.07, 0.10) * (F.skyAmbient + F.sunColor * 0.1) + skyRadiance(reflect(rd, n)) * 0.06;
  }
  let alb = albedoOf(h.voxel, h.cell, h.face);
  let em = emissionOf(h.voxel, h.cell, pos);
  let c = cacheGet(h.cell, h.face);
  var direct: f32;
  var ind: vec3f;
  if (c.w >= 0.0) {
    direct = c.w;
    ind = c.rgb;
  } else {
    let ndl = max(dot(n, F.sunDir), 0.0);
    direct = 0.0;
    if (ndl > 0.0) { direct = ndl * shadowVis(pos, n, F.sunDir); }
    ind = select(missInd, fallbackAmbient(n), missInd.x < 0.0);
  }
  if (underwater) { direct *= caustic(pos); }
  return alb * (F.sunColor * direct + ind) + em;
}

fn waveNormal(p: vec2f) -> vec3f {
  let t = F.time;
  let uv = p * (0.03 / VS);
  let a = textureSampleLevel(noiseTex, samp, uv + vec2f(t * 0.011, t * 0.006), 0.0).rg;
  let b = textureSampleLevel(noiseTex, samp, uv * 2.3 + vec2f(-t * 0.008, t * 0.013), 0.0).ba;
  let g = (a - 0.5) * 0.18 + (b - 0.5) * 0.09;
  return normalize(vec3f(g.x, 1.0, g.y));
}

fn shadeWaterSurface(pos: vec3f, nIn: vec3f, faceN: vec3f, rd: vec3f, deepFallback: vec3f) -> vec3f {
  var n = nIn;
  let cosi = max(dot(-rd, n), 0.0);
  let fres = 0.02 + 0.98 * pow(1.0 - cosi, 5.0);
  var rr = reflect(rd, n);
  if (faceN.y > 0.5) { rr.y = max(rr.y, 0.005); }
  rr = normalize(rr);
  // Each ray is only traced where its Fresnel weight is worth it: looking straight down the
  // reflection is ~2-4 % (sky is plenty), at grazing angles the refraction is mostly hidden.
  var Lr: vec3f;
  if (fres > 0.045) {
    let gr = traceRay(pos + faceN * 0.003, rr, 320.0 * VS, TM_PRIMARY);
    if (gr.hit) { Lr = shadeSecondary(gr, pos, rr, false, vec3f(-1.0)); } else { Lr = skyFull(pos, rr); }
    Lr = Lr * gr.trans + gr.inscat;
  } else {
    Lr = skyRadiance(rr);
  }
  var Lt = deepFallback;
  if (fres < 0.7) {
    let rt = refract(rd, n, 1.0 / 1.33);
    let o = pos - faceN * 0.003;
    let gt = traceRay(o, rt, 160.0 * VS, TM_MEDIUM);
    if (gt.hit) { Lt = shadeSecondary(gt, o, rt, true, vec3f(-1.0)); }
    Lt = Lt * gt.trans + gt.inscat;
  }
  var spec = vec3f(0.0);
  let sh = pow(max(dot(rr, F.sunDir), 0.0), 700.0);
  if (sh > 0.001 && F.sunVis > 0.0) {
    spec = F.sunColor * sh * 60.0 * shadowVis(pos, faceN, F.sunDir);
  }
  return mix(Lt, Lr, fres) + spec;
}

struct Shade {
  rest: vec3f,  // everything but the diffuse indirect term
  mul: vec3f,   // diffuse indirect weight (albedo x AO x gloss/glass share)
  ind: vec3f,   // indirect irradiance: this frame's GI sample or the cached value
  flag: f32,    // 1 = fresh sample, 0 = cached value, -1 = no diffuse indirect here
};

fn shadePrimary(h: TraceResult, ro: vec3f, rd: vec3f, doGI: bool, s: ptr<function, u32>) -> Shade {
  let m = vmat(h.voxel);
  let rc = matRClass(m);
  let n = faceNormal(h.face);
  let pos = ro + rd * h.t;

  if (rc == RC_WATER) {
    var wn = n;
    if (h.face == 2u) { wn = waveNormal(pos.xz); }
    return Shade(shadeWaterSurface(pos, wn, n, rd, waterDeep()), vec3f(0.0), vec3f(0.0), -1.0);
  }

  let alb = albedoOf(h.voxel, h.cell, h.face);
  let em = emissionOf(h.voxel, h.cell, pos);

  var irr: vec4f;
  if ((F.flags & 1u) != 0u) { irr = smoothIrr(h.cell, h.face, pos); } else { irr = cacheGet(h.cell, h.face); }

  // direct light (sun or moon), soft shadows via cone jitter + TAA.
  // Far away a GI group covers only a few pixels, so the sun visibility the radiance cache already
  // averages is as good as a fresh shadow ray: blend over to it stochastically between ~10 m and ~25 m.
  // Pixels that feed the cache (doGI) always trace, which keeps the cached value current.
  let ndl = dot(n, F.sunDir);
  var direct = 0.0;
  if (ndl > 0.0 && F.sunVis > 0.0) {
    let far = clamp((h.t / VS - 40.0) / 60.0, 0.0, 1.0);
    if (!doGI && irr.w >= 0.0 && rnd(s) < far) {
      direct = irr.w;
    } else {
      let ld = jitterDir(F.sunDir, 0.018, s);
      direct = ndl * shadowVis(pos, n, ld) * cloudShadow(pos);
    }
  }

  // GI sample feeding the radiance cache
  var giSample = vec3f(-1.0);
  if (doGI) {
    let dir = cosineDir(n, s);
    let o = pos + n * 0.003;
    let g = traceRay(o, dir, F.giDistance, TM_MEDIUM);
    var Lg = g.inscat;
    // a surface the cache has not seen yet (e.g. a cave wall behind the camera) is assumed to be
    // lit like this one, not by open sky: enclosed spaces stay dark
    if (g.hit) { Lg += g.trans * shadeSecondary(g, o, dir, false, select(vec3f(-1.0), irr.rgb, irr.w >= 0.0)); }
    else { Lg += g.trans * skyRadiance(dir); }
    cacheAccumulate(cacheKey(h.cell, h.face), Lg, direct);
    // the per-pixel copy is clamped so the odd ray into lava or a sunlit wall doesn't sparkle
    giSample = Lg * min(1.0, 16.0 / max(luminance(Lg), 1e-4));
  }

  var ind: vec3f;
  var flag = 0.0;
  if (giSample.x >= 0.0) { ind = giSample; flag = 1.0; }
  else if (irr.w >= 0.0) { ind = irr.rgb; }
  else { ind = fallbackAmbient(n); }

  // the per-pixel GI rays already see nearby occluders; voxel AO only sharpens the contact
  // shadow the denoiser softens
  let ao = mix(0.62, 1.0, voxelAO(h.cell, h.face, pos));
  var mul = alb * ao;
  var col = alb * (F.sunColor * direct + pointLights(pos, n) * mix(1.0, ao, 0.5)) + em;

  // foliage translucency
  let kind = matKind(m);
  if ((kind == K_STRUCT || kind == K_PLANT) && m != MAT_WOOD && m != MAT_BIRCH && m != MAT_SPIRIT_WOOD && m != MAT_CHARCOAL && m != MAT_BURNING_WOOD && m != MAT_BURNING_LEAVES) {
    if (irr.w >= 0.0) { col += alb * F.sunColor * irr.w * 0.12; }
  }

  // glossy / glass
  let rough = mats[m].emit.a;
  if (rc == RC_GLASS || rough < 0.3) {
    let cosi = max(dot(-rd, n), 0.0);
    let f0 = select(0.04, 0.05, rc == RC_GLASS);
    let fres = f0 + (1.0 - f0) * pow(1.0 - cosi, 5.0);
    let rr = normalize(reflect(rd, n) + (vec3f(rnd(s), rnd(s), rnd(s)) - 0.5) * rough * 0.6);
    let g = traceRay(pos + n * 0.003, rr, 220.0 * VS, TM_PRIMARY);
    var Lr: vec3f;
    if (g.hit) { Lr = shadeSecondary(g, pos, rr, false, vec3f(-1.0)); } else { Lr = skyFull(pos, rr); }
    Lr = Lr * g.trans + g.inscat;
    if (rc == RC_GLASS) {
      let o = pos - n * 0.003;
      let gt = traceRay(o, rd, 200.0 * VS, TM_MEDIUM);
      var Lt = vec3f(0.0);
      if (gt.hit) { Lt = shadeSecondary(gt, o, rd, false, vec3f(-1.0)); } else { Lt = skyFull(o, rd); }
      Lt = Lt * gt.trans + gt.inscat;
      col = mix(mix(Lt * alb, col, 0.25), Lr, fres);
      mul *= 0.25 * (1.0 - fres);
    } else {
      let f = fres * (1.0 - rough * 2.5);
      col = mix(col, Lr, f);
      mul *= 1.0 - f;
    }
  }
  let dbg = (F.flags >> 8u) & 15u;
  if (dbg != 0u) {
    var dc = vec3f(0.0);
    if (dbg == 1u) { dc = vec3f(direct); }
    if (dbg == 2u) { return Shade(vec3f(0.0), vec3f(1.0), ind, flag); }
    if (dbg == 3u) { dc = alb; }
    if (dbg == 4u) { dc = vec3f(max(irr.w, 0.0)); }
    if (dbg == 5u) { dc = vec3f(select(0.0, 1.0, irr.w >= 0.0), select(0.0, 1.0, giSample.x >= 0.0), 0.0); }
    return Shade(dc, vec3f(0.0), vec3f(0.0), -1.0);
  }
  return Shade(col, mul, ind, flag);
}

struct Fog { mul: vec3f, add: vec3f };

// fogged = col * mul + add
fn fogOf(ro: vec3f, rd: vec3f, t: f32) -> Fog {
  if (F.underwater > 0.5) {
    let T = exp(-WATER_SIG * min(t / VS, 400.0) * 0.6);
    let fogc = vec3f(0.01, 0.06, 0.075) * (F.skyAmbient * 2.0 + F.sunColor * 0.3);
    return Fog(T, fogc * (1.0 - T));
  }
  // fog is evaluated in units (25 cm) so it looks the same at every voxel size
  let d = min(t, 6000.0 * VS) / VS;
  let k = 0.022;
  let dens = F.fogDensity * 0.0016; // extinction per unit at sea level
  let h0 = max(ro.y - f32(SEA_LEVEL), 0.0) / VS;
  var od: f32;
  if (abs(rd.y) > 1e-4) {
    od = dens * exp(-h0 * k) * (1.0 - exp(-d * rd.y * k)) / (rd.y * k);
  } else {
    od = dens * exp(-h0 * k) * d;
  }
  od = max(od, 0.0) + d * dens * 0.06;
  let ft = 1.0 - exp(-od);
  let hd = normalize(vec3f(rd.x, max(rd.y, 0.02), rd.z));
  let sunGlow = F.sunColor * pow(max(dot(rd, F.sunDir), 0.0), 10.0) * 0.35 * F.sunVis;
  let fogc = skyRadiance(hd) * 0.9 + sunGlow;
  return Fog(vec3f(1.0 - ft), fogc * ft);
}

fn background(ro: vec3f, rd: vec3f, depth: ptr<function, f32>, s: ptr<function, u32>) -> vec3f {
  let sea = f32(SEA_LEVEL + 1);
  if (rd.y < -0.0001 && ro.y > sea) {
    let t = (sea - ro.y) / rd.y;
    let p = ro + rd * t;
    *depth = t;
    let wn = waveNormal(p.xz);
    let cosi = max(dot(-rd, wn), 0.0);
    let fres = 0.02 + 0.98 * pow(1.0 - cosi, 5.0);
    var rr = reflect(rd, wn);
    rr.y = max(rr.y, 0.005);
    let Lr = skyFull(p, normalize(rr));
    let deep = waterDeep();
    let sh = pow(max(dot(normalize(rr), F.sunDir), 0.0), 700.0) * 60.0 * F.sunColor * F.sunVis;
    return mix(deep, Lr, fres) + sh * fres;
  }
  return skyFull(ro, rd);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(F.res);
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let px = gid.xy;
  var seed = pcg(px.x * 1973u + px.y * 9277u + F.frame * 26699u) ^ (F.frame * 0x9E3779B9u);
  let uv = (vec2f(px) + vec2f(0.5) + F.jitter) / F.res;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rd = normalize(F.camFwd + F.camRight * (ndc.x * F.tanHalfFov * F.aspect) + F.camUp * (ndc.y * F.tanHalfFov));
  let ro = F.camPos;

  let underwater = F.underwater > 0.5;
  let h = traceRay(ro, rd, 3000.0 * VS, select(TM_PRIMARY, TM_MEDIUM, underwater));

  var giOn = false;
  let gs = max(F.giStride, 1u);
  if (gs == 1u) { giOn = true; }
  else if (gs == 2u) { giOn = ((px.x + px.y + F.frame) & 1u) == 0u; }
  else { giOn = (((px.x & 1u) + ((px.y & 1u) << 1u) + F.frame) & 3u) == 0u; }

  var sh = Shade(vec3f(0.0), vec3f(0.0), vec3f(0.0), -1.0);
  var depth = 1e5;
  if (h.hit) {
    depth = h.t;
    sh = shadePrimary(h, ro, rd, giOn, &seed);
  } else if (max(max(h.trans.x, h.trans.y), h.trans.z) > 0.0) {
    sh.rest = background(ro, rd, &depth, &seed);
  } else {
    depth = h.t;
  }
  let fog = fogOf(ro, rd, depth);
  var col = (sh.rest * h.trans + h.inscat) * fog.mul + fog.add;
  col += lightGlows(ro, rd, depth);
  col = clamp(col, vec3f(0.0), vec3f(6.0e4));
  let mul = sh.mul * h.trans * fog.mul;
  var face = -1.0;
  if (sh.flag >= 0.0) { face = f32(h.face); }

  textureStore(outColor, px, vec4f(col, 1.0));
  textureStore(outDepth, px, vec4f(depth, 0.0, 0.0, 0.0));
  textureStore(outInd, px, vec4f(min(sh.ind, vec3f(6.0e4)), sh.flag));
  textureStore(outMod, px, vec4f(mul, face));

  if (px.x == res.x / 2u && px.y == res.y / 2u) {
    probe[0] = select(0u, 1u, h.hit);
    probe[1] = u32(h.cell.x);
    probe[2] = u32(h.cell.y);
    probe[3] = u32(h.cell.z);
    probe[4] = h.face;
    probe[5] = h.voxel;
    probe[6] = bitcast<u32>(h.t);
    probe[7] = F.frame;
  }
}
