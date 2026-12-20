// GPU-resident voxel world: storage, generation and the physics simulation passes.
import { GPUContext } from './gpu';
import { buildMaterialBuffer } from './materials';
import type { ShaderSet } from './shaders/lib';
import { VS } from './scale';
import type { Bodies } from './Bodies';

export interface WorldDims {
  wx: number;
  wy: number;
  wz: number;
  seed: number;
  seaLevel: number;
  cacheSize: number;
  particleCount: number;
  vs: number;
}

export const SIM_SLOT = 256;
export const SIM_SLOTS = 16;
export const MISC_WORDS = 528;
export const OCC_WORDS = 32768;
export const OCC_DIM = 64;

export interface EditCmd {
  type: number;
  flags?: number;
  mat?: number;
  center: [number, number, number];
  radius: number;
  dir?: [number, number, number];
  power?: number;
}

export interface ProjSpawn {
  kind: number;
  pos: [number, number, number];
  vel: [number, number, number];
  life: number;
}

export interface StreamCmd {
  origin: [number, number, number];
  dir: [number, number, number];
  speed: number;
  count: number;
  mat: number;
  spread: number;
  radius?: number;
}

export interface SimFrameInput {
  frame: number;
  dt: number;
  time: number;
  playerPos: [number, number, number];
  steps: number;
  fireSpread: number;
  attractor: [number, number, number, number];
  release: [number, number, number, number];
  edits: EditCmd[];
  spawns: ProjSpawn[];
  stream: StreamCmd | null;
  beam: { origin: [number, number, number]; dir: [number, number, number]; range: number } | null;
  bolt: { target: [number, number, number]; seed: number; intensity: number; strike: boolean } | null;
  hand: { pos: [number, number, number]; color: [number, number, number]; intensity: number } | null;
  occupancy: boolean;
  region: [number, number, number];
}

const OFFSETS: [number, number, number][] = [
  [0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0], [1, 0, 1],
];

function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

type PipeSet = Record<string, GPUComputePipeline>;

export class World {
  gpu: GPUContext;
  d: WorldDims;
  numBricks: number;
  numChunks: number;
  voxels!: GPUBuffer;
  bricks!: GPUBuffer;
  brickActive!: GPUBuffer;
  activeList!: GPUBuffer;
  args!: GPUBuffer;
  colInfo!: GPUBuffer;
  particles!: GPUBuffer;
  misc!: GPUBuffer;
  proj!: GPUBuffer;
  lights!: GPUBuffer;
  occ!: GPUBuffer;
  mats!: GPUBuffer;
  simParams!: GPUBuffer;
  editList!: GPUBuffer;
  streamParams!: GPUBuffer;
  projParams!: GPUBuffer;
  genParams!: GPUBuffer;
  heights: GPUBuffer | null = null;
  /** Rigid bodies (falling trees): their stamping runs inside the simulation pass. */
  bodies: Bodies | null = null;
  pipes: PipeSet = {};
  groups: Record<string, GPUBindGroup> = {};
  genGroup!: GPUBindGroup;
  genPipes: PipeSet = {};
  spawnBase = 0;
  colHeights: Uint32Array | null = null;
  private simData = new ArrayBuffer(SIM_SLOT * SIM_SLOTS);
  private editData = new ArrayBuffer(16 + 64 * 16);
  private projData = new ArrayBuffer(240);
  private streamData = new ArrayBuffer(64);

  constructor(gpu: GPUContext, d: WorldDims) {
    this.gpu = gpu;
    this.d = d;
    this.numBricks = (d.wx / 8) * (d.wy / 8) * (d.wz / 8);
    this.numChunks = (d.wx / 32) * (d.wy / 32) * (d.wz / 32);
  }

  /** Edits are split across this many workgroups each (big craters at fine voxel sizes). */
  get editSlices() {
    return Math.max(2, Math.ceil(2 * this.d.vs * this.d.vs));
  }

  get voxelBytes() {
    return this.d.wx * this.d.wy * this.d.wz * 4;
  }

  createResources() {
    const g = this.gpu;
    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;
    const U = GPUBufferUsage.UNIFORM;
    this.voxels = g.buffer(this.voxelBytes, S | CD | CS, 'voxels');
    // brick info | 512-bit occupancy mask per brick | per-chunk counters (see shaders/lib.ts)
    this.bricks = g.buffer((this.numBricks * 17 + this.numChunks) * 4, S | CD, 'bricks');
    this.brickActive = g.buffer(this.numBricks * 4, S | CD, 'brickActive');
    this.activeList = g.buffer((this.numBricks + 4) * 4, S | CD | CS, 'activeList');
    this.args = g.buffer(16, S | GPUBufferUsage.INDIRECT | CD, 'args');
    this.colInfo = g.buffer(this.d.wx * this.d.wz * 4, S | CS, 'colInfo');
    this.particles = g.buffer(this.d.particleCount * 32, S | CD, 'particles');
    this.misc = g.buffer(MISC_WORDS * 4, S | CS | CD, 'misc');
    this.proj = g.buffer(64 * 32, S | CD, 'proj');
    this.lights = g.buffer(16 + 32 * 48, S | CD, 'lights');
    this.occ = g.buffer(OCC_WORDS * 4, S | CS, 'occ');
    this.mats = g.buffer(64 * 64, U | CD, 'mats');
    this.simParams = g.buffer(SIM_SLOT * SIM_SLOTS, U | CD, 'simParams');
    this.editList = g.buffer(16 + 64 * 16, U | CD, 'editList');
    this.streamParams = g.buffer(64, U | CD, 'streamParams');
    this.projParams = g.buffer(240, U | CD, 'projParams');
    this.genParams = g.buffer(160, U | CD, 'genParams');
    this.heights = g.buffer(this.d.wx * this.d.wz * 16, S, 'genHeights');
    g.device.queue.writeBuffer(this.mats, 0, buildMaterialBuffer());
    // clear particle pool and projectile slots
    g.device.queue.writeBuffer(this.particles, 0, new Uint8Array(this.d.particleCount * 32));
    g.device.queue.writeBuffer(this.proj, 0, new Uint8Array(64 * 32));
  }

  async createPipelines(sh: ShaderSet) {
    const g = this.gpu;
    const core: ('uniformDyn' | 'uniform' | 'storage')[] = ['uniformDyn', 'uniform', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage'];
    const L = {
      core: g.layout(core, 'simcore'),
      args: g.layout([...core, 'storage'], 'simcore+args'),
      occ: g.layout([...core, 'storage'], 'simcore+occ'),
      stream: g.layout([...core, 'uniform'], 'simcore+stream'),
      edits: g.layout([...core, 'uniform'], 'simcore+edits'),
      proj: g.layout([...core, 'storage', 'storage', 'uniform'], 'simcore+proj'),
      gen: g.layout(['uniform', 'uniform', 'storage', 'storage', 'storage'], 'gen'),
    };
    const specs: [string, string, GPUBindGroupLayout][] = [
      ['compactClear', sh.compactClear, L.core],
      ['compact', sh.compact, L.core],
      ['compactFinal', sh.compactFinal, L.args],
      ['step', sh.step, L.core],
      ['support', sh.support, L.core],
      ['recount', sh.recount, L.core],
      ['brickInit', sh.brickInit, L.core],
      ['occupancy', sh.occupancy, L.occ],
      ['particleUpdate', sh.particleUpdate, L.core],
      ['stream', sh.stream, L.stream],
      ['applyEdits', sh.applyEdits, L.edits],
      ['projectiles', sh.projectiles, L.proj],
    ];
    const results = await Promise.all(specs.map(([name, code, lay]) => g.compute(code, name, lay, name)));
    specs.forEach(([name], i) => (this.pipes[name] = results[i]));
    const [heights, cols, trees] = await Promise.all([
      g.compute(sh.worldgen, 'genHeights', L.gen, 'genHeights'),
      g.compute(sh.worldgen, 'genColumns', L.gen, 'genColumns'),
      g.compute(sh.worldgen, 'genTrees', L.gen, 'genTrees'),
    ]);
    this.genPipes.genHeights = heights;
    this.genPipes.genColumns = cols;
    this.genPipes.genTrees = trees;

    const coreRes = [this.simParams, this.mats, this.voxels, this.bricks, this.brickActive, this.activeList, this.particles, this.misc];
    const sizes = { 0: SIM_SLOT };
    this.groups.core = g.bind(L.core, coreRes, 'core', sizes);
    this.groups.args = g.bind(L.args, [...coreRes, this.args], 'args', sizes);
    this.groups.occ = g.bind(L.occ, [...coreRes, this.occ], 'occ', sizes);
    this.groups.stream = g.bind(L.stream, [...coreRes, this.streamParams], 'stream', sizes);
    this.groups.edits = g.bind(L.edits, [...coreRes, this.editList], 'edits', sizes);
    this.groups.proj = g.bind(L.proj, [...coreRes, this.proj, this.lights, this.projParams], 'proj', sizes);
    this.genGroup = g.bind(L.gen, [this.genParams, this.mats, this.voxels, this.colInfo, this.heights!], 'gen');
  }

  /** Chooses landmark placement for the seed (in 25 cm units, like the terrain shader). */
  genParamsData(): ArrayBuffer {
    const { seed } = this.d;
    const wx = this.d.wx / VS;
    const wy = this.d.wy / VS;
    const wz = this.d.wz / VS;
    const r = rng(seed * 2654435761 + 12345);
    const buf = new ArrayBuffer(160);
    const f = new Float32Array(buf);
    const W = Math.min(wx, wz);
    const cx = wx / 2;
    const cz = wz / 2;
    const a0 = r() * Math.PI * 2;
    const at = (ang: number, dist: number) => [cx + Math.cos(ang) * dist * W, cz + Math.sin(ang) * dist * W];
    const v = at(a0, 0.26);
    f.set([v[0], v[1], W * 0.15, wy * 0.79], 0);
    const l = at(a0 + 2.3, 0.2);
    f.set([l[0], l[1], W * 0.07, 0], 4);
    const gr = at(a0 + 4.1, 0.24);
    f.set([gr[0], gr[1], W * 0.11, 0], 8);
    const nIsl = 3;
    for (let i = 0; i < 4; i++) {
      if (i < nIsl) {
        const p = at(a0 + 1.0 + i * 1.9 + r() * 0.6, 0.12 + r() * 0.16);
        f.set([p[0], p[1], W * (0.035 + r() * 0.02), wy * (0.83 + r() * 0.07)], 12 + i * 4);
      } else f.set([0, 0, 0, 0], 12 + i * 4);
    }
    const g0 = at(a0 + 3.2, 0.1 + r() * 0.05);
    const g1 = at(a0 + 5.3, 0.16);
    // giant trees outgrow the 7-bit support distance at voxels finer than 12.5 cm
    f.set([g0[0], g0[1], wx >= 384 && VS <= 2 ? 1 : 0, 0], 28);
    f.set([g1[0], g1[1], wx >= 512 && VS <= 2 ? 1 : 0, 0], 32);
    f.set([1.0, 1.0, 0, 0], 36);
    return buf;
  }

  async generate(onProgress: (p: number, msg: string) => void) {
    const g = this.gpu;
    const dev = g.device;
    dev.queue.writeBuffer(this.genParams, 0, this.genParamsData());
    dev.queue.writeBuffer(this.misc, 0, new Uint32Array(MISC_WORDS));
    onProgress(0.15, 'Raising the island');
    {
      const enc = dev.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setBindGroup(0, this.genGroup);
      p.setPipeline(this.genPipes.genHeights);
      p.dispatchWorkgroups(this.d.wx / 8, this.d.wz / 8);
      p.end();
      // separate pass so all heights are visible before columns read their neighbours
      const p2 = enc.beginComputePass();
      p2.setBindGroup(0, this.genGroup);
      p2.setPipeline(this.genPipes.genColumns);
      p2.dispatchWorkgroups(this.d.wx / 8, this.d.wz / 8);
      p2.end();
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }
    onProgress(0.55, 'Growing forests');
    {
      const enc = dev.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(this.genPipes.genTrees);
      p.setBindGroup(0, this.genGroup);
      const cell = Math.round(9 * VS); // TREE_CELL in worldgen.wgsl
      p.dispatchWorkgroups(Math.ceil(this.d.wx / cell), Math.ceil(this.d.wz / cell));
      p.end();
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }
    onProgress(0.8, 'Indexing voxels');
    {
      this.writeSimParams({
        frame: 1, dt: 0.016, time: 0, playerPos: [0, 0, 0], steps: 0, fireSpread: 0, attractor: [0, 0, 0, 0], release: [0, 0, 0, 0],
        edits: [], spawns: [], stream: null, beam: null, bolt: null, hand: null, occupancy: false, region: [0, 0, 0],
      });
      const enc = dev.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(this.pipes.brickInit);
      p.setBindGroup(0, this.groups.core, [0]);
      p.dispatchWorkgroups(1024, Math.ceil(this.numBricks / 1024));
      p.end();
      const read = dev.createBuffer({ size: this.d.wx * this.d.wz * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(this.colInfo, 0, read, 0, this.d.wx * this.d.wz * 4);
      dev.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      this.colHeights = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      read.destroy();
      this.heights?.destroy();
      this.heights = null;
    }
    onProgress(1, 'Ready');
  }

  groundAt(x: number, z: number): number {
    if (!this.colHeights) return this.d.seaLevel + 2;
    const xi = Math.max(0, Math.min(this.d.wx - 1, Math.floor(x)));
    const zi = Math.max(0, Math.min(this.d.wz - 1, Math.floor(z)));
    return this.colHeights[xi + zi * this.d.wx] & 0x3ff;
  }

  findSpawn(): [number, number, number] {
    const { wx, wz, seaLevel } = this.d;
    const cx = wx / 2;
    const cz = wz / 2;
    if (!this.colHeights) return [cx, 100 * VS, cz];
    let best: [number, number, number] | null = null;
    for (let r = 0; r < Math.min(wx, wz) / 2; r += 2) {
      for (let k = 0; k < 24; k++) {
        const a = (k / 24) * Math.PI * 2;
        const x = Math.floor(cx + Math.cos(a) * r);
        const z = Math.floor(cz + Math.sin(a) * r);
        const ci = this.colHeights[x + z * wx];
        const h = ci & 0x3ff;
        const biome = (ci >> 10) & 0xf;
        const water = (ci >> 14) & 1;
        const cliff = (ci >> 15) & 1;
        if (!water && !cliff && h > seaLevel + 3 * VS && h < seaLevel + 30 * VS && biome !== 7 && biome !== 6) {
          best = [x + 0.5, h + 1, z + 0.5];
          break;
        }
      }
      if (best) break;
    }
    return best ?? [cx, 110 * VS, cz];
  }

  writeSimParams(inp: SimFrameInput) {
    const u = new Uint32Array(this.simData);
    const i32 = new Int32Array(this.simData);
    const f = new Float32Array(this.simData);
    const slots = Math.min(SIM_SLOTS, 1 + inp.steps);
    for (let s = 0; s < slots; s++) {
      const o = (s * SIM_SLOT) / 4;
      u[o + 0] = inp.frame;
      u[o + 1] = s;
      u[o + 2] = (Math.imul(inp.frame, 2654435761) ^ Math.imul(s + 1, 40503)) >>> 0;
      u[o + 3] = 0;
      const off = OFFSETS[(inp.frame * 3 + s) % 8];
      i32[o + 4] = off[0];
      i32[o + 5] = off[1];
      i32[o + 6] = off[2];
      u[o + 7] = inp.steps;
      f.set(inp.playerPos, o + 8);
      f[o + 11] = inp.dt;
      f.set(inp.attractor, o + 12);
      f.set(inp.release, o + 16);
      i32[o + 20] = inp.region[0];
      i32[o + 21] = inp.region[1];
      i32[o + 22] = inp.region[2];
      i32[o + 23] = 0;
      f[o + 24] = 62 * VS; // gravity (voxels/s^2)
      // smaller voxels need more spread chances per step to burn at the same speed (sub-linear: fine trees
      // also have more fuel per metre, which keeps them burning longer)
      f[o + 25] = inp.fireSpread * Math.sqrt(VS);
      f[o + 26] = inp.time;
      f[o + 27] = 1.0;
    }
    this.gpu.device.queue.writeBuffer(this.simParams, 0, this.simData, 0, slots * SIM_SLOT);
  }

  private writeFrameInputs(inp: SimFrameInput) {
    const q = this.gpu.device.queue;
    this.writeSimParams(inp);
    // edits
    const eu = new Uint32Array(this.editData);
    const ef = new Float32Array(this.editData);
    const n = Math.min(16, inp.edits.length);
    eu[0] = n;
    for (let i = 0; i < n; i++) {
      const e = inp.edits[i];
      const o = 4 + i * 16;
      eu[o] = e.type;
      eu[o + 1] = e.flags ?? 0;
      eu[o + 2] = e.mat ?? 0;
      eu[o + 3] = (Math.random() * 4294967295) >>> 0;
      ef.set(e.center, o + 4);
      ef[o + 7] = e.radius;
      ef.set(e.dir ?? [0, 1, 0], o + 8);
      ef[o + 11] = e.power ?? 0;
    }
    q.writeBuffer(this.editList, 0, this.editData, 0, 16 + 64 * Math.max(1, n));
    // projectiles / beam / bolt
    const pu = new Uint32Array(this.projData);
    const pf = new Float32Array(this.projData);
    pf.fill(0);
    const ns = Math.min(4, inp.spawns.length);
    pu[0] = ns;
    pu[1] = this.spawnBase;
    this.spawnBase = (this.spawnBase + ns) % 64;
    pu[2] = inp.beam ? 1 : 0;
    pu[3] = inp.bolt ? 1 : 0;
    for (let i = 0; i < ns; i++) {
      const s = inp.spawns[i];
      pf.set([...s.pos, s.kind], 4 + i * 8);
      pf.set([...s.vel, s.life], 8 + i * 8);
    }
    if (inp.beam) {
      pf.set([...inp.beam.origin, 0], 36);
      pf.set([...inp.beam.dir, inp.beam.range], 40);
    }
    if (inp.bolt) {
      pf.set([...inp.bolt.target, inp.bolt.seed], 44);
      pf.set([0, inp.bolt.intensity, inp.bolt.strike ? 1 : 0, 0], 48);
    }
    if (inp.hand) {
      pf.set([...inp.hand.pos, inp.hand.intensity], 52);
      pf.set([...inp.hand.color, 0], 56);
    }
    q.writeBuffer(this.projParams, 0, this.projData);
    if (inp.stream) {
      const sf = new Float32Array(this.streamData);
      const su = new Uint32Array(this.streamData);
      const s = inp.stream;
      sf.set([...s.origin, s.count], 0);
      sf.set([...s.dir, s.speed], 4);
      su[8] = s.mat;
      su[9] = 2;
      su[10] = (Math.random() * 4294967295) >>> 0;
      su[11] = 0;
      sf.set([s.spread, s.speed * inp.dt + 0.8 * VS, s.radius ?? 1.1 * VS, 0], 12);
      q.writeBuffer(this.streamParams, 0, this.streamData);
    }
  }

  /** Records every simulation pass for one frame. */
  encodeSim(enc: GPUCommandEncoder, inp: SimFrameInput, timestampWrites?: GPUComputePassTimestampWrites) {
    this.writeFrameInputs(inp);
    const P = this.pipes;
    const pass = enc.beginComputePass({ label: 'sim', timestampWrites });
    pass.setPipeline(P.projectiles);
    pass.setBindGroup(0, this.groups.proj, [0]);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(P.applyEdits);
    pass.setBindGroup(0, this.groups.edits, [0]);
    pass.dispatchWorkgroups(Math.min(16, inp.edits.length) + 16, this.editSlices);

    if (inp.stream) {
      pass.setPipeline(P.stream);
      pass.setBindGroup(0, this.groups.stream, [0]);
      pass.dispatchWorkgroups(Math.ceil(inp.stream.count / 64));
    }

    pass.setPipeline(P.particleUpdate);
    pass.setBindGroup(0, this.groups.core, [0]);
    pass.dispatchWorkgroups(Math.ceil(this.d.particleCount / 256));

    // rigid bodies move before the active-brick list is built, so the bricks they touch get recounted
    if (this.bodies) {
      this.bodies.encode(pass);
      pass.setBindGroup(0, this.groups.core, [0]);
    }

    pass.setPipeline(P.compactClear);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(P.compact);
    pass.dispatchWorkgroups(Math.ceil(this.numBricks / 256));
    pass.setPipeline(P.compactFinal);
    pass.setBindGroup(0, this.groups.args, [0]);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(P.step);
    for (let s = 0; s < inp.steps; s++) {
      pass.setBindGroup(0, this.groups.core, [(1 + s) * SIM_SLOT]);
      pass.dispatchWorkgroupsIndirect(this.args, 0);
    }
    pass.setPipeline(P.support);
    pass.setBindGroup(0, this.groups.core, [0]);
    pass.dispatchWorkgroupsIndirect(this.args, 0);
    pass.setPipeline(P.recount);
    pass.dispatchWorkgroupsIndirect(this.args, 0);

    if (inp.occupancy) {
      pass.setPipeline(P.occupancy);
      pass.setBindGroup(0, this.groups.occ, [0]);
      pass.dispatchWorkgroups(OCC_WORDS / 64);
    }
    pass.end();
    this.bodies?.encodeCopies(enc);
  }
}
