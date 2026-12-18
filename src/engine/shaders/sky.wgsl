// Physically based single-scattering atmosphere (Nishita style).

const ATM_RE: f32 = 6360e3;
const ATM_RA: f32 = 6420e3;
const ATM_BR: vec3f = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
const ATM_BM: f32 = 21e-6;
const ATM_HR: f32 = 7994.0;
const ATM_HM: f32 = 1200.0;

fn raySphere(ro: vec3f, rd: vec3f, rad: f32) -> vec2f {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - rad * rad;
  let d = b * b - c;
  if (d < 0.0) { return vec2f(-1.0, -1.0); }
  let s = sqrt(d);
  return vec2f(-b - s, -b + s);
}

fn atmosphere(rdIn: vec3f, sd: vec3f) -> vec3f {
  var rd = rdIn;
  rd.y = max(rd.y, -0.02);
  rd = normalize(rd);
  let ro = vec3f(0.0, ATM_RE + 200.0, 0.0);
  let ta = raySphere(ro, rd, ATM_RA);
  var tMax = ta.y;
  let tg = raySphere(ro, rd, ATM_RE);
  if (tg.x > 0.0) { tMax = tg.x; }
  let n = 14;
  let seg = tMax / f32(n);
  var odR = 0.0;
  var odM = 0.0;
  var sumR = vec3f(0.0);
  var sumM = vec3f(0.0);
  let mu = dot(rd, sd);
  let phaseR = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
  let g = 0.76;
  let phaseM = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5));
  for (var i = 0; i < n; i++) {
    let pos = ro + rd * (seg * (f32(i) + 0.5));
    let h = length(pos) - ATM_RE;
    let hr = exp(-h / ATM_HR) * seg;
    let hm = exp(-h / ATM_HM) * seg;
    odR += hr;
    odM += hm;
    let tl = raySphere(pos, sd, ATM_RA).y;
    let segL = tl / 6.0;
    var odRL = 0.0;
    var odML = 0.0;
    var lit = true;
    for (var j = 0; j < 6; j++) {
      let pl = pos + sd * (segL * (f32(j) + 0.5));
      let hl = length(pl) - ATM_RE;
      if (hl < 0.0) { lit = false; break; }
      odRL += exp(-hl / ATM_HR) * segL;
      odML += exp(-hl / ATM_HM) * segL;
    }
    if (lit) {
      let tau = ATM_BR * (odR + odRL) + ATM_BM * 1.1 * (odM + odML);
      let att = exp(-tau);
      sumR += att * hr;
      sumM += att * hm;
    }
  }
  return (sumR * ATM_BR * phaseR + sumM * ATM_BM * phaseM);
}

fn dirToSkyUV(d: vec3f) -> vec2f {
  let u = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
  let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
  return vec2f(u, v);
}
fn skyUVToDir(uv: vec2f) -> vec3f {
  let phi = (uv.x - 0.5) * 2.0 * PI;
  let th = uv.y * PI;
  return vec3f(sin(th) * cos(phi), cos(th), sin(th) * sin(phi));
}
