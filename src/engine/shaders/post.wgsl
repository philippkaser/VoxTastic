// ===================== TAA =====================
//#entry taa
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var curTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_2d<f32>;
@group(0) @binding(3) var histTex: texture_2d<f32>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var samp: sampler;

fn toYCoCg(c: vec3f) -> vec3f {
  return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
fn fromYCoCg(c: vec3f) -> vec3f {
  return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}
fn tmap(c: vec3f) -> vec3f { return c / (1.0 + luminance(c)); }
fn itmap(c: vec3f) -> vec3f { return c / max(1.0 - luminance(c), 1e-4); }

@compute @workgroup_size(8, 8)
fn taa(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(F.res);
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let px = vec2i(gid.xy);
  let cur = textureLoad(curTex, px, 0).rgb;
  let t = textureLoad(depthTex, px, 0).r;
  let uvj = (vec2f(gid.xy) + vec2f(0.5) + F.jitter) / F.res;
  let ndc = vec2f(uvj.x * 2.0 - 1.0, 1.0 - uvj.y * 2.0);
  let rd = normalize(F.camFwd + F.camRight * (ndc.x * F.tanHalfFov * F.aspect) + F.camUp * (ndc.y * F.tanHalfFov));
  let P = F.camPos + rd * min(t, 1e5);
  let d = P - F.prevCamPos;
  let z = dot(d, F.prevFwd);
  var valid = z > 0.01 && F.frame > 1u;
  let x = dot(d, F.prevRight) / (z * F.tanHalfFov * F.aspect);
  let y = dot(d, F.prevUp) / (z * F.tanHalfFov);
  let prevUV = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5) - F.jitter / F.res;
  if (any(prevUV < vec2f(0.0)) || any(prevUV > vec2f(1.0))) { valid = false; }

  // neighbourhood statistics (tonemapped YCoCg)
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var mn = vec3f(1e9);
  var mx = vec3f(-1e9);
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let q = clamp(px + vec2i(i, j), vec2i(0), vec2i(res) - vec2i(1));
      let c = toYCoCg(tmap(textureLoad(curTex, q, 0).rgb));
      m1 += c;
      m2 += c * c;
      mn = min(mn, c);
      mx = max(mx, c);
    }
  }
  m1 /= 9.0;
  m2 /= 9.0;
  let sigma = sqrt(max(m2 - m1 * m1, vec3f(0.0)));
  let bmin = max(mn, m1 - sigma * 1.25);
  let bmax = min(mx, m1 + sigma * 1.25);

  let curY = toYCoCg(tmap(cur));
  var outc = curY;
  if (valid) {
    var hist = toYCoCg(tmap(textureSampleLevel(histTex, samp, prevUV, 0.0).rgb));
    hist = clamp(hist, bmin, bmax);
    let motion = length((prevUV - (vec2f(gid.xy) + 0.5) / F.res) * F.res);
    let alpha = clamp(0.08 + motion * 0.02, 0.08, 0.3);
    outc = mix(hist, curY, alpha);
  }
  let o = itmap(max(fromYCoCg(outc), vec3f(0.0)));
  textureStore(outTex, px, vec4f(o, 1.0));
}

// ===================== Bloom downsample =====================
//#entry bloomDown
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> P: vec4f; // x: first level flag, y: threshold

fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + luminance(c)); }

@compute @workgroup_size(8, 8)
fn bloomDown(@builtin(global_invocation_id) gid: vec3u) {
  let ds = textureDimensions(dstTex);
  if (gid.x >= ds.x || gid.y >= ds.y) { return; }
  let ts = 1.0 / vec2f(textureDimensions(srcTex));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(ds);
  let a = textureSampleLevel(srcTex, samp, uv + ts * vec2f(-2.0, -2.0), 0.0).rgb;
  let b = textureSampleLevel(srcTex, samp, uv + ts * vec2f(0.0, -2.0), 0.0).rgb;
  let c = textureSampleLevel(srcTex, samp, uv + ts * vec2f(2.0, -2.0), 0.0).rgb;
  let d = textureSampleLevel(srcTex, samp, uv + ts * vec2f(-2.0, 0.0), 0.0).rgb;
  let e = textureSampleLevel(srcTex, samp, uv, 0.0).rgb;
  let f = textureSampleLevel(srcTex, samp, uv + ts * vec2f(2.0, 0.0), 0.0).rgb;
  let g = textureSampleLevel(srcTex, samp, uv + ts * vec2f(-2.0, 2.0), 0.0).rgb;
  let h = textureSampleLevel(srcTex, samp, uv + ts * vec2f(0.0, 2.0), 0.0).rgb;
  let i = textureSampleLevel(srcTex, samp, uv + ts * vec2f(2.0, 2.0), 0.0).rgb;
  let j = textureSampleLevel(srcTex, samp, uv + ts * vec2f(-1.0, -1.0), 0.0).rgb;
  let k = textureSampleLevel(srcTex, samp, uv + ts * vec2f(1.0, -1.0), 0.0).rgb;
  let l = textureSampleLevel(srcTex, samp, uv + ts * vec2f(-1.0, 1.0), 0.0).rgb;
  let m = textureSampleLevel(srcTex, samp, uv + ts * vec2f(1.0, 1.0), 0.0).rgb;
  var o: vec3f;
  if (P.x > 0.5) {
    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;
    let w0 = karis(g0); let w1 = karis(g1); let w2 = karis(g2); let w3 = karis(g3); let w4 = karis(g4);
    o = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5) /
        (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
  } else {
    o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(max(o, vec3f(0.0)), 1.0));
}

// ===================== Bloom upsample =====================
//#entry bloomUp
@group(0) @binding(0) var lowTex: texture_2d<f32>;
@group(0) @binding(1) var baseTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var samp: sampler;

@compute @workgroup_size(8, 8)
fn bloomUp(@builtin(global_invocation_id) gid: vec3u) {
  let ds = textureDimensions(dstTex);
  if (gid.x >= ds.x || gid.y >= ds.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(ds);
  let ts = 1.0 / vec2f(textureDimensions(lowTex));
  var s = textureSampleLevel(lowTex, samp, uv, 0.0).rgb * 4.0;
  s += (textureSampleLevel(lowTex, samp, uv + vec2f(-ts.x, 0.0), 0.0).rgb + textureSampleLevel(lowTex, samp, uv + vec2f(ts.x, 0.0), 0.0).rgb +
        textureSampleLevel(lowTex, samp, uv + vec2f(0.0, -ts.y), 0.0).rgb + textureSampleLevel(lowTex, samp, uv + vec2f(0.0, ts.y), 0.0).rgb) * 2.0;
  s += textureSampleLevel(lowTex, samp, uv + vec2f(-ts.x, -ts.y), 0.0).rgb + textureSampleLevel(lowTex, samp, uv + vec2f(ts.x, -ts.y), 0.0).rgb +
       textureSampleLevel(lowTex, samp, uv + vec2f(-ts.x, ts.y), 0.0).rgb + textureSampleLevel(lowTex, samp, uv + vec2f(ts.x, ts.y), 0.0).rgb;
  let base = textureLoad(baseTex, vec2i(gid.xy), 0).rgb;
  textureStore(dstTex, vec2i(gid.xy), vec4f(base + s / 16.0, 1.0));
}

// ===================== Auto exposure =====================
//#entry exposure
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> expo: array<f32>;
@group(0) @binding(2) var<uniform> P: vec4f; // x: dt, y: bias, z: min, w: max

var<workgroup> partS: array<f32, 256>;
var<workgroup> partW: array<f32, 256>;

@compute @workgroup_size(256)
fn exposure(@builtin(local_invocation_index) li: u32) {
  let ds = textureDimensions(srcTex);
  let n = ds.x * ds.y;
  var s = 0.0;
  var cnt = 0.0;
  for (var i = li; i < n; i += 256u) {
    let p = vec2i(i32(i % ds.x), i32(i / ds.x));
    let uv = (vec2f(p) + 0.5) / vec2f(ds) - 0.5;
    let w = exp(-dot(uv, uv) * 4.0);
    let l = luminance(textureLoad(srcTex, p, 0).rgb);
    s += log2(max(l, 1e-4)) * w;
    cnt += w;
  }
  partS[li] = s;
  partW[li] = cnt;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (li < st) {
      partS[li] += partS[li + st];
      partW[li] += partW[li + st];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let avgLog = partS[0] / max(partW[0], 1e-4);
    let tgt = clamp(0.16 / exp2(avgLog), P.z, P.w) * P.y;
    let cur = expo[0];
    var nv = tgt;
    if (cur > 0.0) {
      let speed = select(1.2, 2.5, tgt < cur);
      nv = exp(mix(log(cur), log(tgt), 1.0 - exp(-P.x * speed)));
    }
    expo[0] = nv;
  }
}

// ===================== Composite =====================
//#entry composite
@group(0) @binding(0) var hdrTex: texture_2d<f32>;
@group(0) @binding(1) var bloomTex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> expo: array<f32>;
@group(0) @binding(4) var<uniform> PP: PostParams;

struct PostParams {
  bloom: f32, sharpen: f32, vignette: f32, saturation: f32,
  damage: f32, underwater: f32, time: f32, contrast: f32,
  tint: vec4f,
};

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var o: VOut;
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

fn agx(c0: vec3f) -> vec3f {
  // AgX-like filmic curve (approximation)
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  var c = m * max(c0, vec3f(1e-10));
  let minEv = -12.47393;
  let maxEv = 4.026069;
  c = clamp(log2(c), vec3f(minEv), vec3f(maxEv));
  c = (c - minEv) / (maxEv - minEv);
  let c2 = c * c;
  let c4 = c2 * c2;
  c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - 0.00232;
  let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                   -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                   -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  c = mi * c;
  return clamp(c, vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let dims = vec2f(textureDimensions(hdrTex));
  let ts = 1.0 / dims;
  var c = textureSampleLevel(hdrTex, samp, in.uv, 0.0).rgb;
  if (PP.sharpen > 0.0) {
    let n = textureSampleLevel(hdrTex, samp, in.uv + vec2f(0.0, -ts.y), 0.0).rgb;
    let s = textureSampleLevel(hdrTex, samp, in.uv + vec2f(0.0, ts.y), 0.0).rgb;
    let e = textureSampleLevel(hdrTex, samp, in.uv + vec2f(ts.x, 0.0), 0.0).rgb;
    let w = textureSampleLevel(hdrTex, samp, in.uv + vec2f(-ts.x, 0.0), 0.0).rgb;
    let mn = min(min(min(n, s), min(e, w)), c);
    let mx = max(max(max(n, s), max(e, w)), c);
    let amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3f(1e-4)), vec3f(0.0), vec3f(1.0)));
    let wgt = -amp * mix(0.125, 0.2, PP.sharpen);
    c = max((c + (n + s + e + w) * wgt) / (1.0 + 4.0 * wgt), vec3f(0.0));
  }
  let b = textureSampleLevel(bloomTex, samp, in.uv, 0.0).rgb;
  c = mix(c, b * (1.0 / 6.0), PP.bloom); // the up-chain sums all six levels
  c *= expo[0];
  c = mix(c, c * PP.tint.rgb, PP.tint.a);
  var o = agx(c);
  let l = luminance(o);
  o = mix(vec3f(l), o, PP.saturation);
  o = clamp((o - 0.5) * PP.contrast + 0.5, vec3f(0.0), vec3f(1.0));
  let q = in.uv - 0.5;
  o *= 1.0 - dot(q, q) * PP.vignette;
  if (PP.damage > 0.0) {
    o = mix(o, vec3f(0.7, 0.05, 0.02), PP.damage * smoothstep(0.15, 0.75, length(q) * 1.4));
  }
  // dither
  let h = fract(sin(dot(in.pos.xy + PP.time, vec2f(12.9898, 78.233))) * 43758.5453);
  o += (h - 0.5) / 255.0;
  return vec4f(o, 1.0);
}

// ===================== Sky LUT =====================
//#entry skygen
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var skyOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn skygen(@builtin(global_invocation_id) gid: vec3u) {
  let ds = textureDimensions(skyOut);
  if (gid.x >= ds.x || gid.y >= ds.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(ds);
  let d = skyUVToDir(uv);
  var c = atmosphere(d, F.skySun) * SKY_SCALE;
  let md = -F.skySun;
  if (md.y > -0.1) {
    c += atmosphere(d, md) * SKY_SCALE * 0.0025;
  }
  c += vec3f(0.0006, 0.0010, 0.0022);
  if (d.y < 0.0) {
    // below the horizon: ground-bounce haze
    let hz = atmosphere(normalize(vec3f(d.x, 0.02, d.z)), F.skySun) * SKY_SCALE;
    c = mix(hz * 0.6, hz * 0.25 + vec3f(0.001), clamp(-d.y * 3.0, 0.0, 1.0));
  }
  // Single scattering leaves a yellow-brown band at the horizon by day; real skies are milky there
  // (multiple scattering). Neutralise it while the sun is up, but keep warm horizons near sunset
  // and the glow around the sun.
  let lum = luminance(c);
  let hw = (1.0 - smoothstep(0.0, 0.2, abs(d.y))) * smoothstep(0.08, 0.35, F.skySun.y) * (1.0 - pow(max(dot(d, F.skySun), 0.0), 6.0));
  c = mix(c, vec3f(lum) * vec3f(0.9, 0.98, 1.12), hw * 0.6);
  textureStore(skyOut, vec2i(gid.xy), vec4f(c, 1.0));
}
