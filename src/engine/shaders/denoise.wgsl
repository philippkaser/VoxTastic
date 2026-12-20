// ===================== Per-pixel GI denoiser =====================
// The render kernel writes one cosine GI sample per pixel (where the GI stride lets it), already
// shaded with the radiance cache at its hit point, plus the factor it is multiplied by. Here those
// samples are accumulated over time along reprojected surfaces, blurred along each voxel plane with
// an edge-aware a-trous filter, and multiplied back into the frame before TAA.
// Unlike the cache alone (one value per face of a voxel group) this keeps per-pixel detail:
// contact shadows, light creeping under overhangs, sky visibility inside crevices.

//#entry giCommon
const GI_MAXC: f32 = 24.0;

fn camDir(fwd: vec3f, right: vec3f, up: vec3f, px: vec2f, jit: vec2f) -> vec3f {
  let uv = (px + vec2f(0.5) + jit) / F.res;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return normalize(fwd + right * (ndc.x * F.tanHalfFov * F.aspect) + up * (ndc.y * F.tanHalfFov));
}

fn worldPos(px: vec2i, t: f32) -> vec3f {
  return F.camPos + camDir(F.camFwd, F.camRight, F.camUp, vec2f(px), F.jitter) * t;
}

//#entry giTemporal
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var indTex: texture_2d<f32>;
@group(0) @binding(2) var modTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_2d<f32>;
@group(0) @binding(4) var prevDepth: texture_2d<f32>;
@group(0) @binding(5) var prevMod: texture_2d<f32>;
@group(0) @binding(6) var prevHist: texture_2d<f32>;
@group(0) @binding(7) var outHist: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn giTemporal(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(F.res);
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let px = vec2i(gid.xy);
  let md = textureLoad(modTex, px, 0);
  if (md.a < 0.0) {
    textureStore(outHist, px, vec4f(0.0));
    return;
  }
  let cur = textureLoad(indTex, px, 0);
  let n = faceNormal(u32(md.a + 0.5));
  let P = worldPos(px, textureLoad(depthTex, px, 0).r);

  // reproject into the previous frame and gather the history texels that lie on the same voxel plane
  var acc = vec4f(0.0);
  var wsum = 0.0;
  let d = P - F.prevCamPos;
  let z = dot(d, F.prevFwd);
  if (z > 0.01 && (F.flags & 2u) != 0u) {
    let x = dot(d, F.prevRight) / (z * F.tanHalfFov * F.aspect);
    let y = dot(d, F.prevUp) / (z * F.tanHalfFov);
    let pp = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5) * F.res - vec2f(0.5) - F.prevJitter;
    let p0 = floor(pp);
    let f = pp - p0;
    for (var k = 0; k < 4; k++) {
      let o = vec2i(k & 1, k >> 1);
      let q = vec2i(p0) + o;
      if (any(q < vec2i(0)) || any(q >= vec2i(res))) { continue; }
      let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
      if (w < 1e-3) { continue; }
      if (abs(textureLoad(prevMod, q, 0).a - md.a) > 0.1) { continue; }
      let Pq = F.prevCamPos + camDir(F.prevFwd, F.prevRight, F.prevUp, vec2f(q), F.prevJitter) * textureLoad(prevDepth, q, 0).r;
      if (abs(dot(Pq - P, n)) > 0.3) { continue; }
      acc += textureLoad(prevHist, q, 0) * w;
      wsum += w;
    }
  }
  var outv = vec4f(cur.rgb, 0.0);
  if (wsum > 0.05) {
    let h = acc / wsum;
    var cnt = h.a;
    var v = h.rgb;
    if (cur.a > 0.5) {
      cnt = min(cnt + 1.0, GI_MAXC);
      v = mix(v, cur.rgb, 1.0 / (cnt + 1.0));
    }
    outv = vec4f(v, cnt);
  }
  textureStore(outHist, px, outv);
}

//#entry giAtrous
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> A: vec4u; // x: tap spacing, y: 1 = last pass (multiply back into the frame)
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var modTex: texture_2d<f32>;
@group(0) @binding(4) var depthTex: texture_2d<f32>;
@group(0) @binding(5) var colorTex: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn giAtrous(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(F.res);
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let px = vec2i(gid.xy);
  let c = textureLoad(srcTex, px, 0);
  let md = textureLoad(modTex, px, 0);
  var o = c;
  if (md.a >= 0.0) {
    let n = faceNormal(u32(md.a + 0.5));
    let P = worldPos(px, textureLoad(depthTex, px, 0).r);
    let lc = luminance(c.rgb);
    // few accumulated samples: lean on the neighbours; converged: keep the pixel's own detail
    let sigL = 0.3 + 4.0 / (1.0 + c.a);
    let step = i32(A.x);
    var kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    var acc = c.rgb * 0.140625;
    var ws = 0.140625;
    for (var j = -2; j <= 2; j++) {
      for (var i = -2; i <= 2; i++) {
        if (i == 0 && j == 0) { continue; }
        let q = px + vec2i(i, j) * step;
        if (any(q < vec2i(0)) || any(q >= vec2i(res))) { continue; }
        if (abs(textureLoad(modTex, q, 0).a - md.a) > 0.1) { continue; }
        let dz = abs(dot(worldPos(q, textureLoad(depthTex, q, 0).r) - P, n));
        if (dz > 0.5) { continue; }
        let s = textureLoad(srcTex, q, 0);
        let lq = luminance(s.rgb);
        let wl = exp(-abs(lq - lc) / (sigL * 0.5 * (lq + lc) + 1e-3));
        let w = kern[i + 2] * kern[j + 2] * wl;
        acc += s.rgb * w;
        ws += w;
      }
    }
    o = vec4f(acc / ws, c.a);
  }
  if (A.y == 1u) {
    var col = textureLoad(colorTex, px, 0).rgb;
    if (md.a >= 0.0) { col += md.rgb * o.rgb; }
    textureStore(outTex, px, vec4f(min(col, vec3f(6.0e4)), 1.0));
  } else {
    textureStore(outTex, px, o);
  }
}
