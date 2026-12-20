// Rigid bodies: a felled tree, a branch shot off or a burnt-through trunk falls, tumbles and settles as one piece.
//
// Detection: the GPU support pass reports one structural cell per frame whose support distance is still rising
// (it has probably lost its path to the ground). We read back a 2-bit mask of the area around it and flood-fill
// the structure on the CPU. If nothing in it touches the ground it becomes a body: its voxels are lifted out of
// the world into a pool buffer (bodyClaim) and from then on stamped into the world at the body's pose every frame
// (bodyUnstamp + bodyStamp, see shaders/bodies.wgsl), flagged so the cellular automaton ignores them.
//
// Physics runs here: a few hundred surface voxels of the body collide against a 2-bit solidity grid of the world
// around it, read back from the GPU (regionMask) and refreshed as the body moves. Contacts are solved with
// sequential impulses (friction, a little restitution), water adds buoyancy and drag. A body that comes to rest on
// the ground is frozen back into ordinary voxels; one floating in water stays a sleeping body.
import type { GPUContext } from './gpu';
import type { World } from './World';
import type { ShaderSet } from './shaders/lib';
import { VS } from './scale';

type V3 = [number, number, number];
type M3 = number[]; // row-major 3x3
type Quat = [number, number, number, number]; // w, x, y, z

const MAX_BODIES = 16;
const POOL_WORDS = 1 << 23; // 32 MB of body voxels
const REGION_WORDS = 1 << 21; // 8 MB region readback scratch per frame
const OP_SLOTS = 128;
const OP_BYTES = 256;
const MAX_SAMPLES = 900;
const SUBSTEPS = 4;
const GRID_CELLS = 2_500_000; // collision grid budget per body (2 bits each)
const HEAVY = 0.65; // wood, relative to water
const LIGHT = 0.1; // a leafy crown is mostly air

interface Grid {
  origin: V3;
  n: V3;
  g: number;
  nxw: number;
  data: Uint32Array;
}

interface RegionJob {
  origin: V3;
  n: V3;
  g: number;
  mode: 0 | 1;
  words: number;
  off: number;
  staging: GPUBuffer | null;
  done: (grid: Grid | null) => void;
}

interface Contact {
  r: V3;
  n: V3;
  depth: number;
  kN: number;
  acc: number;
  vn0: number;
  accP: number;
}

type BodyState = 'claim' | 'wait' | 'awake' | 'asleep' | 'freeze' | 'delete';

interface Body {
  slot: number;
  state: BodyState;
  dims: V3;
  origin: V3;
  poolOff: number;
  poolWords: number;
  mask: Uint32Array | null;
  com: V3;
  x: V3;
  q: Quat;
  v: V3;
  w: V3;
  mass: number;
  volume: number;
  Iinv0: M3;
  samples: Float32Array;
  nSamples: number;
  grid: Grid | null;
  gridPending: boolean;
  gridTimer: number;
  stampBox: { min: V3; size: V3 } | null;
  stampedX: V3;
  stampedQ: Quat;
  still: number;
  age: number;
  anchored: boolean;
  floating: boolean;
  restContacts: number;
  impactCooldown: number;
  radius: number;
  /** Tall cut-off pieces (trees, pillars) keep toppling about this horizontal axis until well past upright. */
  lean: V3 | null;
}

interface Cooldown {
  min: V3;
  max: V3;
  until: number;
}

export interface BodyEvents {
  detach?: (pos: V3, size: number) => void;
  impact?: (pos: V3, strength: number, size: number) => void;
}

// ------------------------------------------------------------------ small vector helpers
const vadd = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vsub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vscale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const vdot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vcross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vlen = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const mulMV = (m: M3, v: V3): V3 => [
  m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
  m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
  m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
];
function quatToMat(q: Quat): M3 {
  const [w, x, y, z] = q;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}
/** R * A * R^T */
function rotateTensor(R: M3, A: M3): M3 {
  const RA = new Array<number>(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) RA[i * 3 + j] = R[i * 3] * A[j] + R[i * 3 + 1] * A[3 + j] + R[i * 3 + 2] * A[6 + j];
  const out = new Array<number>(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) out[i * 3 + j] = RA[i * 3] * R[j * 3] + RA[i * 3 + 1] * R[j * 3 + 1] + RA[i * 3 + 2] * R[j * 3 + 2];
  return out;
}
function invert3(m: M3): M3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  const id = Math.abs(det) > 1e-12 ? 1 / det : 0;
  return [
    A * id, -(b * i - c * h) * id, (b * f - c * e) * id,
    B * id, (a * i - c * g) * id, -(a * f - c * d) * id,
    C * id, -(a * h - b * g) * id, (a * e - b * d) * id,
  ];
}

function gridCode(gr: Grid, x: number, y: number, z: number): number {
  const cx = Math.floor((x - gr.origin[0]) / gr.g);
  const cy = Math.floor((y - gr.origin[1]) / gr.g);
  const cz = Math.floor((z - gr.origin[2]) / gr.g);
  if (cx < 0 || cy < 0 || cz < 0 || cx >= gr.n[0] || cy >= gr.n[1] || cz >= gr.n[2]) return y < 0 ? 1 : 0;
  const w = gr.data[(cz * gr.n[1] + cy) * gr.nxw + (cx >> 4)];
  return (w >>> ((cx & 15) * 2)) & 3;
}
const solidCode = (c: number) => c === 1 || c === 2;

export class Bodies {
  private gpu: GPUContext;
  private world: World;
  pool!: GPUBuffer;
  private scratch!: GPUBuffer;
  private ops!: GPUBuffer;
  private opData = new ArrayBuffer(OP_SLOTS * OP_BYTES);
  private pipes: Record<string, GPUComputePipeline> = {};
  private group!: GPUBindGroup;
  bodies: Body[] = [];
  private freeSlots: number[] = [];
  private allocs: { off: number; words: number }[] = [];
  private queue: RegionJob[] = [];
  private encoded: RegionJob[] = [];
  private mapping = 0;
  private detachBusy = false;
  private cooldowns: Cooldown[] = [];
  private freezes: { min: V3; max: V3; until: number; count: number }[] = [];
  private time = 0;
  private frames = 0;
  private lastCheck = -1;
  private playerPos: V3 = [0, 0, 0];
  events: BodyEvents = {};
  /** Detach tests run so far (for the stats overlay and tests). */
  checks = 0;
  /** Recent detach-test outcomes, newest last (debugging aid: `__engine.bodies.log`). */
  log: string[] = [];
  private note(msg: string) {
    this.log.push(`${this.time.toFixed(2)} ${msg}`);
    if (this.log.length > 40) this.log.shift();
  }

  constructor(gpu: GPUContext, world: World) {
    this.gpu = gpu;
    this.world = world;
    for (let i = MAX_BODIES - 1; i >= 0; i--) this.freeSlots.push(i);
  }

  get count() {
    return this.bodies.length;
  }

  async init(sh: ShaderSet) {
    const g = this.gpu;
    const w = this.world;
    const S = GPUBufferUsage.STORAGE;
    this.pool = g.buffer(POOL_WORDS * 4, S | GPUBufferUsage.COPY_DST, 'bodyPool');
    this.scratch = g.buffer(REGION_WORDS * 4, S | GPUBufferUsage.COPY_SRC, 'bodyRegion');
    this.ops = g.buffer(OP_SLOTS * OP_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'bodyOps');
    const layout = g.layout(
      ['uniformDyn', 'uniform', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'uniformDyn', 'storage'],
      'simcore+bodies',
    );
    const names = ['bodyClaim', 'bodyUnstamp', 'bodyStamp', 'bodyFreeze', 'regionMask'] as const;
    const res = await Promise.all(names.map((n) => g.compute(sh[n], n, layout, n)));
    names.forEach((n, i) => (this.pipes[n] = res[i]));
    this.group = g.bind(
      layout,
      [w.simParams, w.mats, w.voxels, w.bricks, w.brickActive, w.activeList, w.particles, w.misc, this.pool, this.ops, this.scratch],
      'bodies',
      { 0: 256, 9: OP_BYTES },
    );
  }

  // ------------------------------------------------------------------ pool allocation (first fit)
  private alloc(words: number): number {
    words = Math.ceil(words / 64) * 64;
    let off = 0;
    for (let i = 0; i <= this.allocs.length; i++) {
      const next = i < this.allocs.length ? this.allocs[i].off : POOL_WORDS;
      if (next - off >= words) {
        this.allocs.splice(i, 0, { off, words });
        return off;
      }
      if (i < this.allocs.length) off = this.allocs[i].off + this.allocs[i].words;
    }
    return -1;
  }
  private free(off: number) {
    const i = this.allocs.findIndex((a) => a.off === off);
    if (i >= 0) this.allocs.splice(i, 1);
  }

  // ------------------------------------------------------------------ region readback
  private requestRegion(origin: V3, n: V3, g: number, mode: 0 | 1, done: (grid: Grid | null) => void) {
    const nxw = Math.ceil(n[0] / 16);
    const words = nxw * n[1] * n[2];
    if (words > REGION_WORDS || words <= 0) {
      done(null);
      return;
    }
    this.queue.push({ origin, n, g, mode, words, off: 0, staging: null, done });
  }

  private boxInWorld(min: V3, max: V3): { min: V3; size: V3 } {
    const d = this.world.d;
    const lo: V3 = [Math.max(0, Math.floor(min[0])), Math.max(0, Math.floor(min[1])), Math.max(0, Math.floor(min[2]))];
    const hi: V3 = [Math.min(d.wx, Math.ceil(max[0])), Math.min(d.wy, Math.ceil(max[1])), Math.min(d.wz, Math.ceil(max[2]))];
    return { min: lo, size: [Math.max(0, hi[0] - lo[0]), Math.max(0, hi[1] - lo[1]), Math.max(0, hi[2] - lo[2])] };
  }

  // ------------------------------------------------------------------ detach test
  /** misc[M_DETACH] from the GPU: hash bits | (brick index + 1), or 0. */
  candidate(key: number, playerPos: V3) {
    this.playerPos = playerPos;
    const brick = (key & 0x1fffff) - 1;
    if (brick < 0 || this.detachBusy || this.freeSlots.length === 0) return;
    // the first frames settle the support distances of the generated forest
    if (this.frames < 100) return;
    if (this.time - this.lastCheck < 0.05) return;
    const d = this.world.d;
    const bx = d.wx / 8;
    const by = d.wy / 8;
    const c: V3 = [(brick % bx) * 8 + 4, (Math.floor(brick / bx) % by) * 8 + 4, Math.floor(brick / (bx * by)) * 8 + 4];
    if (this.inCooldown(c)) return;
    this.detachBusy = true;
    this.lastCheck = this.time;
    this.checks++;
    const h: V3 = [12 * VS, 16 * VS, 12 * VS];
    this.detachTest(c, vsub(c, h), vadd(c, h), 0);
  }

  private inCooldown(p: V3): boolean {
    for (const cd of this.cooldowns) {
      if (cd.until > this.time && p[0] >= cd.min[0] && p[0] < cd.max[0] && p[1] >= cd.min[1] && p[1] < cd.max[1] && p[2] >= cd.min[2] && p[2] < cd.max[2])
        return true;
    }
    return false;
  }
  private addCooldown(min: V3, max: V3, secs: number) {
    this.cooldowns = this.cooldowns.filter((c) => c.until > this.time);
    if (this.cooldowns.length > 64) this.cooldowns.shift();
    this.cooldowns.push({ min, max, until: this.time + secs });
  }

  private detachTest(seed: V3, min: V3, max: V3, attempt: number) {
    const box = this.boxInWorld(min, max);
    if (box.size[0] * box.size[1] * box.size[2] === 0) {
      this.detachBusy = false;
      return;
    }
    this.requestRegion(box.min, box.size, 1, 0, (grid) => {
      try {
        if (grid) this.flood(grid, seed, attempt);
      } finally {
        this.detachBusy = this.detachBusy && this.pendingRetry;
        this.pendingRetry = false;
      }
    });
  }
  private pendingRetry = false;

  private flood(gr: Grid, seed: V3, attempt: number) {
    const [nx, ny, nz] = gr.n;
    const N = nx * ny * nz;
    const code = (i: number) => (gr.data[Math.floor(i / nx) * gr.nxw + ((i % nx) >> 4)] >>> (((i % nx) & 15) * 2)) & 3;
    const visited = new Uint8Array(N);
    const d = this.world.d;
    // faces of the box that are inside the world (a structure reaching them may continue outside)
    const openLo = [gr.origin[0] > 0, gr.origin[1] > 0, gr.origin[2] > 0];
    const openHi = [gr.origin[0] + nx < d.wx, gr.origin[1] + ny < d.wy, gr.origin[2] + nz < d.wz];
    const s0: V3 = [Math.floor(seed[0] - 4 - gr.origin[0]), Math.floor(seed[1] - 4 - gr.origin[1]), Math.floor(seed[2] - 4 - gr.origin[2])];
    let anyAnchored = false;
    let queue = new Int32Array(4096);
    for (let sz = 0; sz < 8; sz++)
      for (let sy = 0; sy < 8; sy++)
        for (let sx = 0; sx < 8; sx++) {
          const x0 = s0[0] + sx;
          const y0 = s0[1] + sy;
          const z0 = s0[2] + sz;
          if (x0 < 0 || y0 < 0 || z0 < 0 || x0 >= nx || y0 >= ny || z0 >= nz) continue;
          const i0 = x0 + nx * (y0 + ny * z0);
          if (visited[i0] || code(i0) < 2) continue;
          // breadth-first over this structure
          let head = 0;
          let tail = 0;
          const cells: number[] = [];
          queue[tail++] = i0;
          visited[i0] = 1;
          let anchored = false;
          let touch = false;
          const lo: V3 = [x0, y0, z0];
          const hi: V3 = [x0, y0, z0];
          while (head < tail && !anchored) {
            const i = queue[head++];
            cells.push(i);
            const x = i % nx;
            const y = Math.floor(i / nx) % ny;
            const z = Math.floor(i / (nx * ny));
            if (x < lo[0]) lo[0] = x;
            if (y < lo[1]) lo[1] = y;
            if (z < lo[2]) lo[2] = z;
            if (x > hi[0]) hi[0] = x;
            if (y > hi[1]) hi[1] = y;
            if (z > hi[2]) hi[2] = z;
            for (let k = 0; k < 6; k++) {
              const ax = k >> 1;
              const dir = k & 1 ? -1 : 1;
              const cx = x + (ax === 0 ? dir : 0);
              const cy = y + (ax === 1 ? dir : 0);
              const cz = z + (ax === 2 ? dir : 0);
              const cc = ax === 0 ? cx : ax === 1 ? cy : cz;
              const lim = ax === 0 ? nx : ax === 1 ? ny : nz;
              if (cc < 0 || cc >= lim) {
                if (dir < 0 ? openLo[ax] : openHi[ax]) touch = true;
                else if (ax === 1 && dir < 0) anchored = true; // world floor
                continue;
              }
              const j = cx + nx * (cy + ny * cz);
              const cj = code(j);
              if (cj === 1) {
                anchored = true;
                break;
              }
              if (cj >= 2 && !visited[j]) {
                visited[j] = 1;
                if (tail >= queue.length) {
                  const q2 = new Int32Array(queue.length * 2);
                  q2.set(queue);
                  queue = q2;
                }
                queue[tail++] = j;
              }
            }
          }
          if (anchored) {
            anyAnchored = true;
            this.note(`anchored @${seed.map(Math.round)} after ${cells.length}`);
            continue;
          }
          const wmin: V3 = [gr.origin[0] + lo[0], gr.origin[1] + lo[1], gr.origin[2] + lo[2]];
          const wmax: V3 = [gr.origin[0] + hi[0] + 1, gr.origin[1] + hi[1] + 1, gr.origin[2] + hi[2] + 1];
          if (touch) {
            // the structure continues outside the box: look again at a box around what we found
            this.note(`touches box @${seed.map(Math.round)} n=${cells.length} attempt ${attempt}`);
            if (attempt < 2) {
              const m = 16 * VS;
              this.pendingRetry = true;
              this.detachTest(seed, vsub(wmin, [m, m * 0.5, m]), vadd(wmax, [m, m * 1.5, m]), attempt + 1);
              return;
            }
            continue;
          }
          let heavy = 0;
          for (const c of cells) if (code(c) === 2) heavy++;
          // crumbs, and loose clumps of leaves (they scatter as litter rather than tumble as one piece)
          if (cells.length < Math.max(24, 8 * VS * VS * VS) || heavy < Math.max(8, 2 * VS * VS * VS)) {
            this.note(`crumbs @${seed.map(Math.round)} n=${cells.length} wood=${heavy}`);
            continue; // left to crumble as debris
          }
          this.note(`body @${seed.map(Math.round)} n=${cells.length}`);
          this.createBody(gr, cells, lo, hi, code);
          if (this.freeSlots.length === 0) return;
        }
    if (anyAnchored) {
      // a tree whose support merely got longer: don't look here again for a moment
      const r = 16 * VS;
      this.addCooldown(vsub(seed, [r, r, r]), vadd(seed, [r, r, r]), 1.2);
    }
  }

  private createBody(gr: Grid, cells: number[], lo: V3, hi: V3, code: (i: number) => number) {
    const [nx, ny] = gr.n;
    const dims: V3 = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
    const vol = dims[0] * dims[1] * dims[2];
    const origin: V3 = [gr.origin[0] + lo[0], gr.origin[1] + lo[1], gr.origin[2] + lo[2]];
    // repeated freezing in the same place means the body cannot settle anywhere stable: leave it be
    const fr = this.freezes.find((f) => f.until > this.time && origin[0] < f.max[0] && origin[0] + dims[0] > f.min[0] && origin[1] < f.max[1] && origin[1] + dims[1] > f.min[1] && origin[2] < f.max[2] && origin[2] + dims[2] > f.min[2]);
    if (fr && fr.count >= 3) return;
    const off = this.alloc(vol);
    if (off < 0) return;
    const slot = this.freeSlots.pop()!;
    const mask = new Uint32Array(vol);
    const occ = new Uint8Array(vol);
    let m = 0;
    let vcount = 0;
    const s: V3 = [0, 0, 0];
    const lidx: number[] = new Array(cells.length);
    const dens = new Float32Array(cells.length);
    for (let k = 0; k < cells.length; k++) {
      const i = cells[k];
      const x = (i % nx) - lo[0];
      const y = (Math.floor(i / nx) % ny) - lo[1];
      const z = Math.floor(i / (nx * ny)) - lo[2];
      const li = x + dims[0] * (y + dims[1] * z);
      lidx[k] = li;
      mask[li] = 1;
      occ[li] = 1;
      const rho = code(i) === 2 ? HEAVY : LIGHT;
      dens[k] = rho;
      m += rho;
      vcount++;
      s[0] += rho * (x + 0.5);
      s[1] += rho * (y + 0.5);
      s[2] += rho * (z + 0.5);
    }
    const com: V3 = [s[0] / m, s[1] / m, s[2] / m];
    const I = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    const surface: number[] = [];
    const heavyBottom: number[] = [];
    const base: number[] = [];
    for (let k = 0; k < cells.length; k++) {
      const li = lidx[k];
      const x = li % dims[0];
      const y = Math.floor(li / dims[0]) % dims[1];
      const z = Math.floor(li / (dims[0] * dims[1]));
      const rx = x + 0.5 - com[0];
      const ry = y + 0.5 - com[1];
      const rz = z + 0.5 - com[2];
      const rho = dens[k];
      if (y < 2 * VS) base.push(x + 0.5, z + 0.5);
      I[0] += rho * (ry * ry + rz * rz + 1 / 6);
      I[4] += rho * (rx * rx + rz * rz + 1 / 6);
      I[8] += rho * (rx * rx + ry * ry + 1 / 6);
      I[1] -= rho * rx * ry;
      I[2] -= rho * rx * rz;
      I[5] -= rho * ry * rz;
      const open =
        x === 0 || y === 0 || z === 0 || x === dims[0] - 1 || y === dims[1] - 1 || z === dims[2] - 1 ||
        !occ[li - 1] || !occ[li + 1] || !occ[li - dims[0]] || !occ[li + dims[0]] || !occ[li - dims[0] * dims[1]] || !occ[li + dims[0] * dims[1]];
      if (open) {
        surface.push(li);
        if (rho === HEAVY && (y === 0 || !occ[li - dims[0]])) heavyBottom.push(li);
      }
    }
    I[3] = I[1];
    I[6] = I[2];
    I[7] = I[5];
    // top-heavy on a narrow foot (a trunk, a pillar)? Then it will not stay standing on its stump.
    let bx = 0;
    let bz = 0;
    for (let k = 0; k < base.length; k += 2) {
      bx += base[k];
      bz += base[k + 1];
    }
    const nb = Math.max(1, base.length / 2);
    bx /= nb;
    bz /= nb;
    let footR = 0;
    for (let k = 0; k < base.length; k += 2) footR = Math.max(footR, Math.hypot(base[k] - bx, base[k + 1] - bz));
    const topHeavy = com[1] > 4 * VS && com[1] > 1.5 * (footR + 0.5);
    // collision samples: an even spread over the surface, plus the underside of the wood (where it will land)
    const picks: number[] = [];
    const strideS = Math.max(1, Math.ceil(surface.length / (MAX_SAMPLES * 0.75)));
    for (let k = Math.floor(Math.random() * strideS); k < surface.length; k += strideS) picks.push(surface[k]);
    const strideB = Math.max(1, Math.ceil(heavyBottom.length / (MAX_SAMPLES * 0.25)));
    for (let k = 0; k < heavyBottom.length; k += strideB) picks.push(heavyBottom[k]);
    const samples = new Float32Array(picks.length * 3);
    let radius = 0;
    picks.forEach((li, k) => {
      const x = li % dims[0];
      const y = Math.floor(li / dims[0]) % dims[1];
      const z = Math.floor(li / (dims[0] * dims[1]));
      samples[k * 3] = x + 0.5 - com[0];
      samples[k * 3 + 1] = y + 0.5 - com[1];
      samples[k * 3 + 2] = z + 0.5 - com[2];
      radius = Math.max(radius, Math.hypot(samples[k * 3], samples[k * 3 + 1], samples[k * 3 + 2]));
    });
    const x: V3 = vadd(origin, com);
    // topple away from whoever cut it (or a random way): a small push about a horizontal axis
    let away: V3 = vsub(x, this.playerPos);
    away[1] = 0;
    let al = vlen(away);
    if (al < 1e-3 || al > 60 * VS) {
      const a = Math.random() * Math.PI * 2;
      away = [Math.cos(a), 0, Math.sin(a)];
      al = 1;
    }
    away = vscale(away, 1 / al);
    const axis = vcross([0, 1, 0], away);
    const spin = topHeavy ? 0.35 : 0.15;
    const w: V3 = vadd(vscale(axis, spin), [(Math.random() - 0.5) * 0.05, (Math.random() - 0.5) * 0.08, (Math.random() - 0.5) * 0.05]);
    const b: Body = {
      slot,
      state: 'claim',
      dims,
      origin,
      poolOff: off,
      poolWords: vol,
      mask,
      com,
      x,
      q: [1, 0, 0, 0],
      v: [0, 0, 0],
      w,
      mass: m,
      volume: vcount,
      Iinv0: invert3(I),
      samples,
      nSamples: picks.length,
      grid: null,
      gridPending: false,
      gridTimer: 0,
      stampBox: null,
      stampedX: [...x] as V3,
      stampedQ: [1, 0, 0, 0],
      still: 0,
      age: 0,
      anchored: false,
      floating: false,
      restContacts: 0,
      impactCooldown: 0.3,
      radius,
      lean: topHeavy ? axis : null,
    };
    this.gpu.device.queue.writeBuffer(this.pool, off * 4, mask);
    this.bodies.push(b);
    this.events.detach?.(x, vcount / (VS * VS * VS));
  }

  // ------------------------------------------------------------------ physics
  /** Advances every awake body. Call once per frame before encoding the simulation. */
  update(dt: number) {
    this.time += dt;
    this.frames++;
    dt = Math.min(dt, 1 / 30);
    for (const b of this.bodies) {
      b.impactCooldown -= dt;
      if (b.state === 'awake') this.stepBody(b, dt);
      if (b.state === 'wait' && !b.gridPending && !b.grid) this.refreshGrid(b);
      if (b.state === 'awake' || b.state === 'asleep') {
        b.gridTimer -= dt;
        const stale = b.grid ? !this.gridCovers(b) : true;
        if (!b.gridPending && (stale || b.gridTimer <= 0)) this.refreshGrid(b);
      }
    }
  }

  private worldBox(b: Body, x: V3 = b.x, q: Quat = b.q): { min: V3; max: V3 } {
    const R = quatToMat(q);
    const min: V3 = [Infinity, Infinity, Infinity];
    const max: V3 = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < 8; k++) {
      const l: V3 = [(k & 1 ? b.dims[0] : 0) - b.com[0], (k & 2 ? b.dims[1] : 0) - b.com[1], (k & 4 ? b.dims[2] : 0) - b.com[2]];
      const p = vadd(mulMV(R, l), x);
      for (let i = 0; i < 3; i++) {
        min[i] = Math.min(min[i], p[i]);
        max[i] = Math.max(max[i], p[i]);
      }
    }
    return { min, max };
  }

  private gridCovers(b: Body): boolean {
    const g = b.grid!;
    const { min, max } = this.worldBox(b);
    const pad = 2 * g.g;
    for (let i = 0; i < 3; i++) {
      const lo = g.origin[i];
      const hi = g.origin[i] + g.n[i] * g.g;
      const wlo = i === 1 ? -Infinity : 0;
      const whi = [this.world.d.wx, this.world.d.wy, this.world.d.wz][i];
      if (min[i] - pad < lo && lo > wlo) return false;
      if (max[i] + pad > hi && hi < whi) return false;
    }
    return true;
  }

  private refreshGrid(b: Body) {
    const { min, max } = this.worldBox(b);
    const ext = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    const speed = vlen(b.v) + vlen(b.w) * b.radius;
    const m = Math.min(28 * VS, Math.max(6 * VS, ext * 0.3) + speed * 0.2);
    const lo: V3 = [min[0] - m, min[1] - m * 1.5, min[2] - m];
    const hi: V3 = [max[0] + m, max[1] + m * 0.5, max[2] + m];
    const box = this.boxInWorld(lo, hi);
    let g = 1;
    while ((box.size[0] / g) * (box.size[1] / g) * (box.size[2] / g) > GRID_CELLS) g++;
    const n: V3 = [Math.max(1, Math.ceil(box.size[0] / g)), Math.max(1, Math.ceil(box.size[1] / g)), Math.max(1, Math.ceil(box.size[2] / g))];
    b.gridPending = true;
    this.requestRegion(box.min, n, g, 1, (grid) => {
      b.gridPending = false;
      b.gridTimer = b.state === 'asleep' ? 2.0 : 0.6;
      if (!grid || !this.bodies.includes(b)) return;
      b.grid = grid;
      if (b.state === 'wait') b.state = 'awake';
      else if (b.state === 'asleep' && !b.floating) {
        // woken if the ground under it is gone
        const c = this.countContacts(b);
        if (c.solid < Math.max(1, b.restContacts * 0.4)) {
          b.state = 'awake';
          b.still = 0;
        }
      }
    });
  }

  private countContacts(b: Body): { solid: number; anchor: number; liquid: number } {
    const R = quatToMat(b.q);
    let solid = 0;
    let anchor = 0;
    let liquid = 0;
    const gr = b.grid!;
    for (let i = 0; i < b.nSamples; i++) {
      const r = mulMV(R, [b.samples[i * 3], b.samples[i * 3 + 1], b.samples[i * 3 + 2]]);
      // probe just below each sample so a body resting on the ground counts as touching it
      const c = gridCode(gr, b.x[0] + r[0], b.x[1] + r[1] - 0.6, b.x[2] + r[2]);
      if (c === 1) anchor++;
      if (solidCode(c)) solid++;
      if (c === 3) liquid++;
    }
    return { solid, anchor, liquid };
  }

  private normalAt(gr: Grid, p: V3): V3 {
    const g = gr.g;
    const s = (dx: number, dy: number, dz: number) => (solidCode(gridCode(gr, p[0] + dx, p[1] + dy, p[2] + dz)) ? 1 : 0);
    let n: V3 = [s(-g, 0, 0) - s(g, 0, 0), s(0, -g, 0) - s(0, g, 0), s(0, 0, -g) - s(0, 0, g)];
    if (vlen(n) < 0.5) {
      n = [0, 0, 0];
      for (let dz = -1; dz <= 1; dz++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy && !dz) continue;
            if (!s(dx * g, dy * g, dz * g)) {
              n[0] += dx;
              n[1] += dy;
              n[2] += dz;
            }
          }
    }
    const l = vlen(n);
    return l < 1e-3 ? [0, 1, 0] : vscale(n, 1 / l);
  }

  private stepBody(b: Body, dt: number) {
    const gr = b.grid;
    if (!gr) return;
    const G = 50 * VS;
    const h = dt / SUBSTEPS;
    const mInv = 1 / b.mass;
    const rhoBody = b.mass / b.volume;
    let anchorTouch = 0;
    let contactsTotal = 0;
    let liquidTotal = 0;
    let impactJ = 0;
    for (let sub = 0; sub < SUBSTEPS; sub++) {
      const R = quatToMat(b.q);
      const Iinv = rotateTensor(R, b.Iinv0);
      const applyImpulse = (J: V3, r: V3) => {
        b.v = vadd(b.v, vscale(J, mInv));
        b.w = vadd(b.w, mulMV(Iinv, vcross(r, J)));
      };
      b.v[1] -= G * h;
      const contacts: Contact[] = [];
      let nl = 0;
      const lc: V3 = [0, 0, 0];
      for (let i = 0; i < b.nSamples; i++) {
        const r = mulMV(R, [b.samples[i * 3], b.samples[i * 3 + 1], b.samples[i * 3 + 2]]);
        const p = vadd(b.x, r);
        const c = gridCode(gr, p[0], p[1], p[2]);
        if (c === 3) {
          nl++;
          lc[0] += r[0];
          lc[1] += r[1];
          lc[2] += r[2];
          continue;
        }
        if (!solidCode(c)) continue;
        if (c === 1) anchorTouch++;
        const n = this.normalAt(gr, p);
        let depth = 0.25 * gr.g;
        for (let t = 0.25 * gr.g; t <= 3 * gr.g; t += 0.25 * gr.g) {
          depth = t;
          if (!solidCode(gridCode(gr, p[0] + n[0] * t, p[1] + n[1] * t, p[2] + n[2] * t))) break;
        }
        const rn = vcross(r, n);
        const kN = mInv + vdot(n, vcross(mulMV(Iinv, rn), r));
        const vr = vadd(b.v, vcross(b.w, r));
        contacts.push({ r, n, depth, kN, acc: 0, vn0: vdot(vr, n), accP: 0 });
      }
      contactsTotal += contacts.length;
      liquidTotal += nl;
      // water: buoyancy at the centre of the submerged samples, plus drag
      if (nl > 0) {
        const frac = nl / b.nSamples;
        const lift = Math.min(3, frac / rhoBody) * G * b.mass * h;
        applyImpulse([0, lift, 0], vscale(lc, 1 / nl));
        b.v = vscale(b.v, Math.exp(-6 * frac * h));
        b.w = vscale(b.w, Math.exp(-8 * frac * h));
      }
      // contacts: sequential impulses with friction; penetration is fixed separately (below) so the push-out
      // never turns into real velocity and resting bodies can fall asleep
      const slop = 0.3 * gr.g;
      for (let it = 0; it < 8 && contacts.length; it++) {
        for (const c of contacts) {
          let vr = vadd(b.v, vcross(b.w, c.r));
          const vn = vdot(vr, c.n);
          const bounce = c.vn0 < -4 * VS ? -0.1 * c.vn0 : 0;
          let lam = (bounce - vn) / c.kN;
          const na = Math.max(0, c.acc + lam);
          lam = na - c.acc;
          c.acc = na;
          if (lam !== 0) applyImpulse(vscale(c.n, lam), c.r);
          // friction
          vr = vadd(b.v, vcross(b.w, c.r));
          const vt = vsub(vr, vscale(c.n, vdot(vr, c.n)));
          const vtl = vlen(vt);
          if (vtl > 1e-4) {
            const t = vscale(vt, 1 / vtl);
            const rt = vcross(c.r, t);
            const kT = mInv + vdot(t, vcross(mulMV(Iinv, rt), c.r));
            const lt = Math.min(vtl / kT, 0.7 * c.acc);
            applyImpulse(vscale(t, -lt), c.r);
          }
        }
      }
      let jSum = 0;
      for (const c of contacts) jSum += c.acc;
      impactJ = Math.max(impactJ, jSum);
      // split-impulse position correction: pseudo velocities that only move the body out of the ground
      let vp: V3 = [0, 0, 0];
      let wp: V3 = [0, 0, 0];
      for (let it = 0; it < 4 && contacts.length; it++) {
        for (const c of contacts) {
          if (c.depth <= slop) continue;
          const vpn = vdot(vadd(vp, vcross(wp, c.r)), c.n);
          const target = Math.min(10 * VS, (0.3 * (c.depth - slop)) / h);
          let lam = (target - vpn) / c.kN;
          const na = Math.max(0, c.accP + lam);
          lam = na - c.accP;
          c.accP = na;
          if (lam !== 0) {
            const J = vscale(c.n, lam);
            vp = vadd(vp, vscale(J, mInv));
            wp = vadd(wp, mulMV(Iinv, vcross(c.r, J)));
          }
        }
      }
      // a cut tree never sits back down on its stump: the uneven cut and its lean carry it over
      let leaning = false;
      if (b.lean) {
        const up = mulMV(R, [0, 1, 0]);
        const tilt = Math.acos(Math.min(1, Math.max(-1, up[1])));
        if (tilt > 0.6 || b.age > 6) b.lean = null;
        else if (contacts.length > 0) {
          const hl = Math.hypot(up[0], up[2]);
          if (tilt > 0.08 && hl > 1e-4) b.lean = vcross([0, 1, 0], [up[0] / hl, 0, up[2] / hl]);
          b.w = vadd(b.w, vscale(b.lean, 1.6 * h));
          leaning = true;
        }
      }
      if (contacts.length > 0 && !leaning) {
        // rolling resistance: lumpy wood and leaves don't roll like balls; also bleeds off resting jitter
        b.w = vscale(b.w, Math.exp(-(contacts.length > 3 ? 4.0 : 1.5) * h));
        if (contacts.length > 3) b.v = vscale(b.v, Math.exp(-1.0 * h));
      }
      // a little air drag keeps spins from lasting forever
      b.w = vscale(b.w, Math.exp(-0.15 * h));
      const vmax = 140 * VS;
      const vl = vlen(b.v);
      if (vl > vmax) b.v = vscale(b.v, vmax / vl);
      const wl = vlen(b.w);
      if (wl > 8) b.w = vscale(b.w, 8 / wl);
      // integrate
      b.x = vadd(b.x, vscale(vadd(b.v, vp), h));
      const [qw, qx, qy, qz] = b.q;
      const [wx, wy, wz] = vadd(b.w, wp);
      const nq: Quat = [
        qw + 0.5 * h * (-wx * qx - wy * qy - wz * qz),
        qx + 0.5 * h * (wx * qw + wy * qz - wz * qy),
        qy + 0.5 * h * (wy * qw + wz * qx - wx * qz),
        qz + 0.5 * h * (wz * qw + wx * qy - wy * qx),
      ];
      const ql = Math.hypot(...nq);
      b.q = [nq[0] / ql, nq[1] / ql, nq[2] / ql, nq[3] / ql];
    }
    b.age += dt;
    const dvImpact = impactJ * mInv;
    if (dvImpact > 5 * VS && b.impactCooldown <= 0) {
      b.impactCooldown = 0.35;
      this.events.impact?.(b.x, dvImpact / VS, b.volume / (VS * VS * VS));
    }
    // fell out of the world
    if (b.x[1] < -16 * VS) {
      b.state = 'delete';
      return;
    }
    b.floating = liquidTotal > 0 && contactsTotal === 0;
    const slow = vlen(b.v) < 0.8 * VS && vlen(b.w) < 0.08;
    if (slow && (contactsTotal > 0 || b.floating) && !b.lean) b.still += dt;
    else b.still = 0;
    const restTime = b.floating ? 1.5 : 0.5;
    if (b.still > restTime || b.age > 25) {
      const c = this.countContacts(b);
      b.restContacts = c.solid;
      b.anchored = c.anchor > 0 || anchorTouch > 0;
      this.note(`${b.anchored && !b.floating ? 'freeze' : 'sleep'} #${b.slot} @${b.x.map(Math.round)} contacts=${c.solid}/${c.anchor} age=${b.age.toFixed(1)}`);
      if (b.anchored && !b.floating) b.state = 'freeze';
      else {
        b.state = 'asleep';
        b.v = [0, 0, 0];
        b.w = [0, 0, 0];
        b.gridTimer = 2;
      }
    }
  }

  // ------------------------------------------------------------------ GPU work
  private opCount = 0;
  private writeOp(b: Body | null, kind: 'claim' | 'box' | 'region', box: { min: V3; size: V3 }, extra?: { x: V3; q: Quat }, region?: RegionJob): number {
    const k = this.opCount++;
    const f = new Float32Array(this.opData, k * OP_BYTES, 16);
    const i = new Int32Array(this.opData, k * OP_BYTES, 32);
    const u = new Uint32Array(this.opData, k * OP_BYTES, 32);
    f.fill(0, 0, 12);
    if (b && extra) {
      // world -> local: local = R^T (p - x) + com
      const R = quatToMat(extra.q);
      for (let r = 0; r < 3; r++) {
        const row: V3 = [R[r], R[3 + r], R[6 + r]]; // column r of R = row r of R^T
        f[r * 4] = row[0];
        f[r * 4 + 1] = row[1];
        f[r * 4 + 2] = row[2];
        f[r * 4 + 3] = b.com[r] - vdot(row, extra.x);
      }
    }
    i[12] = box.min[0];
    i[13] = box.min[1];
    i[14] = box.min[2];
    u[15] = b ? b.slot : 0;
    i[16] = box.size[0];
    i[17] = box.size[1];
    i[18] = box.size[2];
    u[19] = region ? region.off : b ? b.poolOff : 0;
    i[20] = b ? b.dims[0] : 0;
    i[21] = b ? b.dims[1] : 0;
    i[22] = b ? b.dims[2] : 0;
    u[23] = region ? region.g | (region.mode << 8) : 0;
    i[24] = b ? b.origin[0] : 0;
    i[25] = b ? b.origin[1] : 0;
    i[26] = b ? b.origin[2] : 0;
    u[27] = kind === 'claim' ? 1 : 0;
    return k;
  }

  private dispatchBox(pass: GPUComputePassEncoder, pipe: GPUComputePipeline, slot: number, size: V3) {
    if (size[0] <= 0 || size[1] <= 0 || size[2] <= 0) return;
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.group, [0, slot * OP_BYTES]);
    pass.dispatchWorkgroups(Math.ceil(size[0] / 4), Math.ceil(size[1] / 4), Math.ceil(size[2] / 4));
  }

  private poseBox(b: Body, x: V3, q: Quat): { min: V3; size: V3 } {
    const { min, max } = this.worldBox(b, x, q);
    return this.boxInWorld(vsub(min, [1, 1, 1]), vadd(max, [1, 1, 1]));
  }

  /** Records this frame's body and readback work into the simulation pass (before the active-brick list is built). */
  encode(pass: GPUComputePassEncoder) {
    this.opCount = 0;
    const P = this.pipes;
    const keep: Body[] = [];
    for (const b of this.bodies) {
      if (this.opCount > OP_SLOTS - 4) {
        keep.push(b);
        continue;
      }
      switch (b.state) {
        case 'claim': {
          const box = { min: b.origin, size: b.dims };
          const k = this.writeOp(b, 'claim', box);
          this.dispatchBox(pass, P.bodyClaim, k, b.dims);
          b.stampBox = box;
          b.mask = null;
          b.state = 'wait';
          keep.push(b);
          break;
        }
        case 'awake': {
          const moved = vlen(vsub(b.x, b.stampedX)) > 0.05 || Math.abs(vdot4(b.q, b.stampedQ)) < 0.999999;
          if (moved) {
            if (b.stampBox) {
              const k = this.writeOp(b, 'box', b.stampBox);
              this.dispatchBox(pass, P.bodyUnstamp, k, b.stampBox.size);
            }
            const box = this.poseBox(b, b.x, b.q);
            const k = this.writeOp(b, 'box', box, { x: b.x, q: b.q });
            this.dispatchBox(pass, P.bodyStamp, k, box.size);
            b.stampBox = box;
            b.stampedX = [...b.x] as V3;
            b.stampedQ = [...b.q] as Quat;
          }
          keep.push(b);
          break;
        }
        case 'freeze':
        case 'delete': {
          if (b.stampBox) {
            const k = this.writeOp(b, 'box', b.stampBox);
            this.dispatchBox(pass, P.bodyUnstamp, k, b.stampBox.size);
          }
          if (b.state === 'freeze') {
            const box = this.poseBox(b, b.x, b.q);
            const k = this.writeOp(b, 'box', box, { x: b.x, q: b.q });
            this.dispatchBox(pass, P.bodyFreeze, k, box.size);
            // its support distances start from zero and rise: not a new detachment
            const pad = 4 * VS;
            const bmax = vadd(box.min, box.size);
            this.addCooldown(vsub(box.min, [pad, pad, pad]), vadd(bmax, [pad, pad, pad]), 3);
            const prev = this.freezes.find((f) => f.until > this.time && box.min[0] < f.max[0] && bmax[0] > f.min[0] && box.min[2] < f.max[2] && bmax[2] > f.min[2] && box.min[1] < f.max[1] && bmax[1] > f.min[1]);
            if (prev) {
              prev.count++;
              prev.until = this.time + 12;
            } else {
              this.freezes = this.freezes.filter((f) => f.until > this.time);
              this.freezes.push({ min: box.min, max: bmax, until: this.time + 12, count: 1 });
            }
          }
          this.free(b.poolOff);
          this.freeSlots.push(b.slot);
          break;
        }
        default:
          keep.push(b);
      }
    }
    this.bodies = keep;
    // region readbacks queued since last frame
    let used = 0;
    const rest: RegionJob[] = [];
    for (const job of this.queue) {
      if (used + job.words > REGION_WORDS || this.mapping + this.encoded.length >= 4 || this.opCount >= OP_SLOTS) {
        rest.push(job);
        continue;
      }
      job.off = used;
      used += Math.ceil(job.words / 64) * 64;
      const k = this.writeOp(null, 'region', { min: job.origin, size: job.n }, undefined, job);
      pass.setPipeline(P.regionMask);
      pass.setBindGroup(0, this.group, [0, k * OP_BYTES]);
      const wgs = Math.ceil(job.words / 64);
      pass.dispatchWorkgroups(Math.min(256, wgs), Math.ceil(wgs / 256));
      this.encoded.push(job);
    }
    this.queue = rest;
    if (this.opCount) this.gpu.device.queue.writeBuffer(this.ops, 0, this.opData, 0, this.opCount * OP_BYTES);
  }

  /** Copies this frame's region results out for readback (after the simulation pass). */
  encodeCopies(enc: GPUCommandEncoder) {
    for (const job of this.encoded) {
      job.staging = this.gpu.device.createBuffer({ size: job.words * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'bodyRegionRead' });
      enc.copyBufferToBuffer(this.scratch, job.off * 4, job.staging, 0, job.words * 4);
    }
  }

  /** Starts mapping the readbacks recorded this frame (after queue.submit). */
  afterSubmit() {
    const jobs = this.encoded;
    this.encoded = [];
    for (const job of jobs) {
      const buf = job.staging;
      if (!buf) {
        job.done(null);
        continue;
      }
      this.mapping++;
      buf.mapAsync(GPUMapMode.READ).then(
        () => {
          this.mapping--;
          const data = new Uint32Array(buf.getMappedRange().slice(0));
          buf.unmap();
          buf.destroy();
          job.done({ origin: job.origin, n: job.n, g: job.g, nxw: Math.ceil(job.n[0] / 16), data });
        },
        () => {
          this.mapping--;
          buf.destroy();
          job.done(null);
        },
      );
    }
  }

  /** Bounding boxes of moving bodies, for the HUD / debugging. */
  debug() {
    return this.bodies.map((b) => ({ state: b.state, x: b.x.map((v) => +v.toFixed(1)), v: +vlen(b.v).toFixed(2), w: +vlen(b.w).toFixed(3), vox: b.volume, age: +b.age.toFixed(2), tilt: +(Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (b.q[1] * b.q[1] + b.q[3] * b.q[3])))) * 57.3).toFixed(0), lean: !!b.lean }));
  }
}

function vdot4(a: Quat, b: Quat) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
