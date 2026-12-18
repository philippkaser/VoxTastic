// CPU mirror of the atmosphere model: sun/moon direction, light colour and sky ambient.
type V3 = [number, number, number];

const RE = 6360e3;
const RA = 6420e3;
const BR: V3 = [5.8e-6, 13.5e-6, 33.1e-6];
const BM = 21e-6;
const HR = 7994;
const HM = 1200;
export const SKY_SCALE = 12.0;
const SUN_SCALE = 1.8;

function raySphere(ro: V3, rd: V3, rad: number): [number, number] {
  const b = ro[0] * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
  const c = ro[0] * ro[0] + ro[1] * ro[1] + ro[2] * ro[2] - rad * rad;
  const d = b * b - c;
  if (d < 0) return [-1, -1];
  const s = Math.sqrt(d);
  return [-b - s, -b + s];
}

const norm = (v: V3): V3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

/** Single scattering, identical to sky.wgsl (fewer samples). */
export function atmosphere(rdIn: V3, sd: V3): V3 {
  const rd = norm([rdIn[0], Math.max(rdIn[1], -0.02), rdIn[2]]);
  const ro: V3 = [0, RE + 200, 0];
  const ta = raySphere(ro, rd, RA);
  let tMax = ta[1];
  const tg = raySphere(ro, rd, RE);
  if (tg[0] > 0) tMax = tg[0];
  const n = 10;
  const seg = tMax / n;
  let odR = 0;
  let odM = 0;
  const sumR = [0, 0, 0];
  const sumM = [0, 0, 0];
  const mu = rd[0] * sd[0] + rd[1] * sd[1] + rd[2] * sd[2];
  const phaseR = (3 / (16 * Math.PI)) * (1 + mu * mu);
  const g = 0.76;
  const phaseM =
    ((3 / (8 * Math.PI)) * ((1 - g * g) * (1 + mu * mu))) / ((2 + g * g) * Math.pow(Math.max(1 + g * g - 2 * g * mu, 1e-4), 1.5));
  for (let i = 0; i < n; i++) {
    const t = seg * (i + 0.5);
    const pos: V3 = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
    const h = Math.hypot(pos[0], pos[1], pos[2]) - RE;
    const hr = Math.exp(-h / HR) * seg;
    const hm = Math.exp(-h / HM) * seg;
    odR += hr;
    odM += hm;
    const tl = raySphere(pos, sd, RA)[1];
    const segL = tl / 5;
    let odRL = 0;
    let odML = 0;
    let lit = true;
    for (let j = 0; j < 5; j++) {
      const s = segL * (j + 0.5);
      const pl: V3 = [pos[0] + sd[0] * s, pos[1] + sd[1] * s, pos[2] + sd[2] * s];
      const hl = Math.hypot(pl[0], pl[1], pl[2]) - RE;
      if (hl < 0) {
        lit = false;
        break;
      }
      odRL += Math.exp(-hl / HR) * segL;
      odML += Math.exp(-hl / HM) * segL;
    }
    if (lit) {
      for (let c = 0; c < 3; c++) {
        const tau = BR[c] * (odR + odRL) + BM * 1.1 * (odM + odML);
        const att = Math.exp(-tau);
        sumR[c] += att * hr;
        sumM[c] += att * hm;
      }
    }
  }
  return [0, 1, 2].map((c) => (sumR[c] * BR[c] * phaseR + sumM[c] * BM * phaseM) * SKY_SCALE) as V3;
}

/** Transmittance from the ground towards a direction. */
export function transmittance(d: V3): V3 {
  const ro: V3 = [0, RE + 200, 0];
  const tg = raySphere(ro, d, RE);
  if (tg[0] > 0) return [0, 0, 0];
  const t = raySphere(ro, d, RA)[1];
  const n = 12;
  const seg = t / n;
  let odR = 0;
  let odM = 0;
  for (let i = 0; i < n; i++) {
    const s = seg * (i + 0.5);
    const p: V3 = [ro[0] + d[0] * s, ro[1] + d[1] * s, ro[2] + d[2] * s];
    const h = Math.hypot(p[0], p[1], p[2]) - RE;
    odR += Math.exp(-h / HR) * seg;
    odM += Math.exp(-h / HM) * seg;
  }
  return [0, 1, 2].map((c) => Math.exp(-(BR[c] * odR + BM * 1.1 * odM))) as V3;
}

export interface SkyState {
  sunDir: V3; // main light (sun by day, moon by night)
  skySun: V3; // true sun direction for the atmosphere
  sunColor: V3;
  sunVis: number;
  skyAmbient: V3;
  starVis: number;
  night: number;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export function sunDirection(hours: number): V3 {
  const phi = ((hours - 6) / 24) * Math.PI * 2;
  return norm([Math.cos(phi), Math.sin(phi) * 0.93, 0.36 + Math.sin(phi) * 0.1]);
}

let cacheKey = '';
let cacheVal: SkyState | null = null;

export function computeSky(hours: number, cloudCover: number): SkyState {
  const key = `${hours.toFixed(3)}|${cloudCover.toFixed(2)}`;
  if (key === cacheKey && cacheVal) return cacheVal;
  const sun = sunDirection(hours);
  const moon: V3 = norm([-sun[0], -sun[1], -sun[2] + 0.15]);
  const elev = sun[1];
  const day = smooth(-0.035, 0.05, elev);
  const nightW = smooth(0.0, -0.12, elev);
  const tr = transmittance([sun[0], Math.max(sun[1], 0.004), sun[2]]);
  const cloudDim = 1 - cloudCover * 0.45;
  let sunDir: V3;
  let sunColor: V3;
  let sunVis: number;
  if (elev > -0.04) {
    sunDir = [sun[0], Math.max(sun[1], 0.015), sun[2]];
    sunDir = norm(sunDir);
    sunColor = tr.map((t) => t * SUN_SCALE * day * cloudDim) as V3;
    sunVis = day;
  } else {
    sunDir = moon[1] > 0.05 ? moon : norm([moon[0], 0.05, moon[2]]);
    const mv = nightW * smooth(0.0, 0.25, moon[1]);
    sunColor = [0.06 * mv, 0.085 * mv, 0.14 * mv];
    sunVis = mv;
  }
  // sky ambient: cosine-ish average of a few hemisphere directions
  const dirs: V3[] = [
    [0, 1, 0],
    [0.7, 0.5, 0],
    [-0.7, 0.5, 0],
    [0, 0.5, 0.7],
    [0, 0.5, -0.7],
    [0.5, 0.15, 0.5],
    [-0.5, 0.15, -0.5],
  ];
  const amb: V3 = [0, 0, 0];
  for (const d of dirs) {
    const a = atmosphere(norm(d), sun);
    for (let c = 0; c < 3; c++) amb[c] += a[c] / dirs.length;
  }
  // night floor + cloud greying
  const nightAmb: V3 = [0.0035, 0.0055, 0.011];
  for (let c = 0; c < 3; c++) {
    const grey = (amb[0] + amb[1] + amb[2]) / 3;
    amb[c] = amb[c] * (1 - cloudCover * 0.35) + grey * cloudCover * 0.35 + nightAmb[c] * nightW + 0.0006;
  }
  const state: SkyState = {
    sunDir,
    skySun: sun,
    sunColor,
    sunVis,
    skyAmbient: amb,
    starVis: nightW,
    night: 1 - day,
  };
  cacheKey = key;
  cacheVal = state;
  return state;
}
