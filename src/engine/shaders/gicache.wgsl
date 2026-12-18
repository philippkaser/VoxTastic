// ===================== Radiance cache resolve =====================
// Blends this frame's accumulated samples into each voxel-face entry
// (adaptive exponential moving average) and evicts stale entries.
//#entry resolve
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read_write> cacheKeys: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> cacheAccum: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cacheData: array<vec4u>;

const EVICT_FRAMES: u32 = 1200u;

@compute @workgroup_size(256)
fn resolve(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= CACHE_SIZE) { return; }
  let key = atomicLoad(&cacheKeys[i]);
  if (key == 0u) { return; }
  let b = i * 5u;
  let cnt = atomicLoad(&cacheAccum[b + 4u]);
  var d = cacheData[i];
  if (cnt > 0u) {
    let inv = 1.0 / f32(cnt);
    let L = vec3f(f32(atomicLoad(&cacheAccum[b])), f32(atomicLoad(&cacheAccum[b + 1u])), f32(atomicLoad(&cacheAccum[b + 2u]))) * (inv / 256.0);
    let dir = f32(atomicLoad(&cacheAccum[b + 3u])) * (inv / 4096.0);
    atomicStore(&cacheAccum[b], 0u);
    atomicStore(&cacheAccum[b + 1u], 0u);
    atomicStore(&cacheAccum[b + 2u], 0u);
    atomicStore(&cacheAccum[b + 3u], 0u);
    atomicStore(&cacheAccum[b + 4u], 0u);
    let N = d.z;
    var outL = L;
    var outD = dir;
    if (N > 0u) {
      let rg = unpack2x16float(d.x);
      let bd = unpack2x16float(d.y);
      let oldL = vec3f(rg.x, rg.y, bd.x);
      let a0 = 1.0 - pow(1.0 - 0.035, f32(cnt));
      let a = clamp(max(a0, f32(cnt) / f32(N + cnt)), 0.0, 1.0);
      outL = mix(oldL, L, a);
      // direct light reacts faster (moving shadows / day cycle)
      outD = mix(bd.y, dir, clamp(a * 2.5, 0.0, 1.0));
    }
    let nN = min(N + cnt, 64u);
    cacheData[i] = vec4u(pack2x16float(outL.xy), pack2x16float(vec2f(outL.z, outD)), nN, F.frame);
  } else {
    if (F.frame - d.w > EVICT_FRAMES || d.z == 0u) {
      atomicStore(&cacheKeys[i], 0u);
      cacheData[i] = vec4u(0u);
    }
  }
}

//#entry clearCache
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read_write> cacheKeys: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> cacheAccum: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cacheData: array<vec4u>;
@compute @workgroup_size(256)
fn clearCache(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= CACHE_SIZE) { return; }
  atomicStore(&cacheKeys[i], 0u);
  cacheData[i] = vec4u(0u);
  for (var k = 0u; k < 5u; k++) { atomicStore(&cacheAccum[i * 5u + k], 0u); }
}
