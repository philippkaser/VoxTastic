// Gradient noise + fbm helpers (seeded via SEED constant).

fn grad2(ix: i32, iy: i32) -> vec2f {
  let h = hash2i(ix, iy);
  let a = u2f(h) * 6.2831853;
  return vec2f(cos(a), sin(a));
}

fn gnoise2(p: vec2f) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(grad2(i.x, i.y), f);
  let b = dot(grad2(i.x + 1, i.y), f - vec2f(1.0, 0.0));
  let c = dot(grad2(i.x, i.y + 1), f - vec2f(0.0, 1.0));
  let d = dot(grad2(i.x + 1, i.y + 1), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.414;
}

fn grad3(p: vec3i) -> vec3f {
  // one of 12 cube-edge gradients, chosen without branches
  let k = hash3i(p) % 12u;
  let a = select(1.0, -1.0, (k & 1u) != 0u);
  let b = select(1.0, -1.0, (k & 2u) != 0u);
  let g = k >> 2u;
  return select(select(vec3f(a, b, 0.0), vec3f(a, 0.0, b), g == 1u), vec3f(0.0, a, b), g == 2u);
}

fn gnoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let n000 = dot(grad3(i), f);
  let n100 = dot(grad3(i + vec3i(1, 0, 0)), f - vec3f(1.0, 0.0, 0.0));
  let n010 = dot(grad3(i + vec3i(0, 1, 0)), f - vec3f(0.0, 1.0, 0.0));
  let n110 = dot(grad3(i + vec3i(1, 1, 0)), f - vec3f(1.0, 1.0, 0.0));
  let n001 = dot(grad3(i + vec3i(0, 0, 1)), f - vec3f(0.0, 0.0, 1.0));
  let n101 = dot(grad3(i + vec3i(1, 0, 1)), f - vec3f(1.0, 0.0, 1.0));
  let n011 = dot(grad3(i + vec3i(0, 1, 1)), f - vec3f(0.0, 1.0, 1.0));
  let n111 = dot(grad3(i + vec3i(1, 1, 1)), f - vec3f(1.0, 1.0, 1.0));
  let x00 = mix(n000, n100, u.x);
  let x10 = mix(n010, n110, u.x);
  let x01 = mix(n001, n101, u.x);
  let x11 = mix(n011, n111, u.x);
  return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm2(p: vec2f, oct: i32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  var norm = 0.0;
  for (var i = 0; i < oct; i++) {
    s += a * gnoise2(q);
    norm += a;
    q = mat2x2f(1.6, 1.2, -1.2, 1.6) * q + vec2f(17.3, 9.1);
    a *= 0.5;
  }
  return s / norm; // ~[-1,1]
}

fn ridge2(p: vec2f, oct: i32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  var w = 1.0;
  var norm = 0.0;
  for (var i = 0; i < oct; i++) {
    var n = 1.0 - abs(gnoise2(q));
    n = n * n;
    s += a * n * w;
    w = clamp(n * 1.5, 0.0, 1.0);
    norm += a;
    q = mat2x2f(1.6, 1.2, -1.2, 1.6) * q + vec2f(-5.1, 31.7);
    a *= 0.5;
  }
  return s / norm; // ~[0,1]
}

fn fbm3(p: vec3f, oct: i32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  var norm = 0.0;
  for (var i = 0; i < oct; i++) {
    s += a * gnoise3(q);
    norm += a;
    q = q * 2.03 + vec3f(11.7, 3.3, 7.9);
    a *= 0.5;
  }
  return s / norm;
}
