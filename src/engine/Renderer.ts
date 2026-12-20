// Ray traced renderer: megakernel + radiance cache + per-pixel GI denoiser + TAA + bloom + filmic composite.
import { GPUContext, texture2D } from './gpu';
import type { ShaderSet } from './shaders/lib';
import type { World } from './World';
import type { GpuTimer } from './GpuTimer';

export interface FrameData {
  camPos: number[];
  camFwd: number[];
  camRight: number[];
  camUp: number[];
  tanHalfFov: number;
  time: number;
  frame: number;
  dt: number;
  sunDir: number[];
  sunVis: number;
  sunColor: number[];
  skyAmbient: number[];
  skySun: number[];
  starVis: number;
  night: number;
  cloudCover: number;
  underwater: boolean;
  fog: number;
  giStride: number;
  giDistance: number;
  smoothGI: boolean;
  wind: number[];
}

export interface PostData {
  bloom: number;
  damage: number;
  tint: number[];
  time: number;
  exposureBias: number;
  sharpen: number;
}

const BLOOM_LEVELS = 6;
const DEBUG_VIEW = typeof location !== 'undefined' ? Number(new URLSearchParams(location.search).get('dbg') ?? 0) & 15 : 0;

function halton(i: number, b: number) {
  let f = 1;
  let r = 0;
  while (i > 0) {
    f /= b;
    r += f * (i % b);
    i = Math.floor(i / b);
  }
  return r;
}

function makeNoise(size: number): Uint8Array {
  // tileable multi-octave value noise, 4 independent channels
  const out = new Uint8Array(size * size * 4);
  const lattice = (per: number, seed: number) => {
    const g = new Float32Array(per * per);
    let s = seed;
    for (let i = 0; i < g.length; i++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      g[i] = s / 4294967296;
    }
    return g;
  };
  const smooth = (t: number) => t * t * (3 - 2 * t);
  for (let c = 0; c < 4; c++) {
    const acc = new Float32Array(size * size);
    let amp = 0.5;
    let norm = 0;
    for (let o = 0; o < 5; o++) {
      const per = 4 << (o + (c === 3 ? 1 : 0));
      const g = lattice(per, 1234 + c * 97 + o * 31);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const fx = (x / size) * per;
          const fy = (y / size) * per;
          const ix = Math.floor(fx);
          const iy = Math.floor(fy);
          const tx = smooth(fx - ix);
          const ty = smooth(fy - iy);
          const x0 = ix % per;
          const x1 = (ix + 1) % per;
          const y0 = iy % per;
          const y1 = (iy + 1) % per;
          const a = g[x0 + y0 * per];
          const b = g[x1 + y0 * per];
          const cc = g[x0 + y1 * per];
          const d = g[x1 + y1 * per];
          acc[x + y * size] += amp * (a + (b - a) * tx + (cc - a + (a - b - cc + d) * tx) * ty);
        }
      }
      norm += amp;
      amp *= 0.5;
    }
    for (let i = 0; i < size * size; i++) out[i * 4 + c] = Math.max(0, Math.min(255, Math.round((acc[i] / norm) * 255)));
  }
  return out;
}

export class Renderer {
  gpu: GPUContext;
  world: World;
  width = 0;
  height = 0;
  frameBuf!: GPUBuffer;
  postBuf!: GPUBuffer;
  probe!: GPUBuffer;
  expo!: GPUBuffer;
  cacheKeys!: GPUBuffer;
  cacheAccum!: GPUBuffer;
  cacheData!: GPUBuffer;
  bloomParams: GPUBuffer[] = [];
  expoParams!: GPUBuffer;
  skyTex!: GPUTexture;
  noiseTex!: GPUTexture;
  color!: GPUTexture;
  /** Depth (ray distance), ping-ponged so the GI denoiser can validate last frame's history. */
  depths: GPUTexture[] = [];
  /** This frame's per-pixel GI samples. */
  ind!: GPUTexture;
  /** Indirect multiplier + face id, ping-ponged like depth. */
  mods: GPUTexture[] = [];
  giHist: GPUTexture[] = [];
  giTmp: GPUTexture[] = [];
  atrousParams: GPUBuffer[] = [];
  hist: GPUTexture[] = [];
  bloomDown: GPUTexture[] = [];
  bloomUp: GPUTexture[] = [];
  linRepeat!: GPUSampler;
  linClamp!: GPUSampler;
  pipes: Record<string, GPUComputePipeline> = {};
  composite!: GPURenderPipeline;
  layouts: Record<string, GPUBindGroupLayout> = {};
  groups: Record<string, GPUBindGroup> = {};
  renderGroups: GPUBindGroup[] = [];
  temporalGroups: GPUBindGroup[] = [];
  atrousGroups: GPUBindGroup[][] = [];
  histGroups: GPUBindGroup[] = [];
  compositeGroups: GPUBindGroup[] = [];
  bloomDownGroups: GPUBindGroup[] = [];
  bloomUpGroups: GPUBindGroup[] = [];
  frameIndex = 0;
  prev = { pos: [0, 0, 0], fwd: [0, 0, 1], right: [1, 0, 0], up: [0, 1, 0], jitter: [0, 0] };
  private fdata = new ArrayBuffer(256);
  private pdata = new ArrayBuffer(48);

  constructor(gpu: GPUContext, world: World) {
    this.gpu = gpu;
    this.world = world;
  }

  async init(sh: ShaderSet) {
    const g = this.gpu;
    const dev = g.device;
    const S = GPUBufferUsage.STORAGE;
    const U = GPUBufferUsage.UNIFORM;
    const CD = GPUBufferUsage.COPY_DST;
    const N = this.world.d.cacheSize;
    this.frameBuf = g.buffer(256, U | CD, 'frame');
    this.postBuf = g.buffer(48, U | CD, 'post');
    this.probe = g.buffer(32, S | GPUBufferUsage.COPY_SRC, 'probe');
    this.expo = g.buffer(16, S | CD, 'exposure');
    dev.queue.writeBuffer(this.expo, 0, new Float32Array([0, 0, 0, 0]));
    this.cacheKeys = g.buffer(N * 4, S, 'cacheKeys');
    this.cacheAccum = g.buffer(N * 20, S, 'cacheAccum');
    this.cacheData = g.buffer(N * 16, S, 'cacheData');
    for (let i = 0; i < 2; i++) {
      const b = g.buffer(16, U | CD, 'bloomP' + i);
      dev.queue.writeBuffer(b, 0, new Float32Array([i === 0 ? 1 : 0, 0, 0, 0]));
      this.bloomParams.push(b);
    }
    this.expoParams = g.buffer(16, U | CD, 'expoP');
    // a-trous passes: tap spacing 1, 2, 4; the last one multiplies the result back into the frame
    [1, 2, 4].forEach((step, i) => {
      const b = g.buffer(16, U | CD, 'atrousP' + i);
      dev.queue.writeBuffer(b, 0, new Uint32Array([step, i === 2 ? 1 : 0, 0, 0]));
      this.atrousParams.push(b);
    });
    this.skyTex = texture2D(dev, 128, 64, 'rgba16float', 'sky');
    this.noiseTex = texture2D(dev, 256, 256, 'rgba8unorm', 'noise', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
    dev.queue.writeTexture({ texture: this.noiseTex }, makeNoise(256) as Uint8Array<ArrayBuffer>, { bytesPerRow: 256 * 4 }, [256, 256]);
    this.linRepeat = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
    this.linClamp = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

    const L = this.layouts;
    L.render = g.layout(
      ['uniform', 'uniform', 'storageRO', 'storageRO', 'storage', 'storage', 'storageRO', 'stTex16', 'stTex32', 'tex', 'sampler', 'tex', 'storageRO', 'storage', 'stTex16', 'stTex16'],
      'render',
    );
    L.giTemporal = g.layout(['uniform', 'tex', 'tex', 'texU', 'texU', 'tex', 'tex', 'stTex16'], 'giTemporal');
    L.giAtrous = g.layout(['uniform', 'uniform', 'tex', 'tex', 'texU', 'tex', 'stTex16'], 'giAtrous');
    L.taa = g.layout(['uniform', 'tex', 'texU', 'tex', 'stTex16', 'sampler'], 'taa');
    L.bloomDown = g.layout(['tex', 'stTex16', 'sampler', 'uniform'], 'bloomDown');
    L.bloomUp = g.layout(['tex', 'tex', 'stTex16', 'sampler'], 'bloomUp');
    L.exposure = g.layout(['tex', 'storage', 'uniform'], 'exposure');
    L.skygen = g.layout(['uniform', 'stTex16'], 'skygen');
    L.cache = g.layout(['uniform', 'storage', 'storage', 'storage'], 'cache');
    L.composite = g.layout(['tex', 'tex', 'sampler', 'storageRO', 'uniform'], 'composite', GPUShaderStage.FRAGMENT);

    const jobs: [string, string, string, GPUBindGroupLayout][] = [
      ['render', sh.render, 'main', L.render],
      ['taa', sh.taa, 'taa', L.taa],
      ['bloomDown', sh.bloomDown, 'bloomDown', L.bloomDown],
      ['bloomUp', sh.bloomUp, 'bloomUp', L.bloomUp],
      ['exposure', sh.exposure, 'exposure', L.exposure],
      ['skygen', sh.skygen, 'skygen', L.skygen],
      ['resolve', sh.resolve, 'resolve', L.cache],
      ['giTemporal', sh.giTemporal, 'giTemporal', L.giTemporal],
      ['giAtrous', sh.giAtrous, 'giAtrous', L.giAtrous],
      ['clearCache', sh.clearCache, 'clearCache', L.cache],
    ];
    const res = await Promise.all(jobs.map(([n, code, entry, lay]) => g.compute(code, entry, lay, n)));
    jobs.forEach(([n], i) => (this.pipes[n] = res[i]));

    const cm = await g.module(sh.composite, 'composite');
    this.composite = await dev.createRenderPipelineAsync({
      label: 'composite',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [L.composite] }),
      vertex: { module: cm, entryPoint: 'vs' },
      fragment: { module: cm, entryPoint: 'fs', targets: [{ format: g.format }] },
      primitive: { topology: 'triangle-list' },
    });

    this.groups.skygen = g.bind(L.skygen, [this.frameBuf, this.skyTex.createView()], 'skygen');
    this.groups.cache = g.bind(L.cache, [this.frameBuf, this.cacheKeys, this.cacheAccum, this.cacheData], 'cache');
    this.clearCache();
  }

  clearCache() {
    const dev = this.gpu.device;
    const enc = dev.createCommandEncoder();
    const p = enc.beginComputePass();
    p.setPipeline(this.pipes.clearCache);
    p.setBindGroup(0, this.groups.cache);
    p.dispatchWorkgroups(Math.ceil(this.world.d.cacheSize / 256));
    p.end();
    dev.queue.submit([enc.finish()]);
  }

  resize(w: number, h: number) {
    w = Math.max(16, Math.floor(w));
    h = Math.max(16, Math.floor(h));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    const dev = this.gpu.device;
    const g = this.gpu;
    [this.color, this.ind, ...this.depths, ...this.mods, ...this.giHist, ...this.giTmp, ...this.hist, ...this.bloomDown, ...this.bloomUp].forEach((t) => t?.destroy());
    this.color = texture2D(dev, w, h, 'rgba16float', 'color');
    this.ind = texture2D(dev, w, h, 'rgba16float', 'giSample');
    this.depths = [0, 1].map((i) => texture2D(dev, w, h, 'r32float', 'depth' + i));
    this.mods = [0, 1].map((i) => texture2D(dev, w, h, 'rgba16float', 'giMod' + i));
    this.giHist = [0, 1].map((i) => texture2D(dev, w, h, 'rgba16float', 'giHist' + i));
    this.giTmp = [0, 1].map((i) => texture2D(dev, w, h, 'rgba16float', 'giTmp' + i));
    this.hist = [texture2D(dev, w, h, 'rgba16float', 'histA'), texture2D(dev, w, h, 'rgba16float', 'histB')];
    this.bloomDown = [];
    this.bloomUp = [];
    let bw = w;
    let bh = h;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      bw = Math.max(1, Math.ceil(bw / 2));
      bh = Math.max(1, Math.ceil(bh / 2));
      this.bloomDown.push(texture2D(dev, bw, bh, 'rgba16float', 'bloomD' + i));
      if (i < BLOOM_LEVELS - 1) this.bloomUp.push(texture2D(dev, bw, bh, 'rgba16float', 'bloomU' + i));
    }
    const W = this.world;
    const L = this.layouts;
    // everything that differs between even and odd frames is bound twice, indexed by parity
    const lit = this.giTmp[0];
    this.renderGroups = [0, 1].map((p) =>
      g.bind(
        L.render,
        [
          this.frameBuf, W.mats, W.voxels, W.bricks, this.cacheKeys, this.cacheAccum, this.cacheData,
          this.color.createView(), this.depths[p].createView(), this.skyTex.createView(), this.linRepeat, this.noiseTex.createView(),
          W.lights, this.probe, this.ind.createView(), this.mods[p].createView(),
        ],
        'render' + p,
      ),
    );
    this.temporalGroups = [0, 1].map((p) =>
      g.bind(
        L.giTemporal,
        [
          this.frameBuf, this.ind.createView(), this.mods[p].createView(), this.depths[p].createView(), this.depths[1 - p].createView(),
          this.mods[1 - p].createView(), this.giHist[1 - p].createView(), this.giHist[p].createView(),
        ],
        'giTemporal' + p,
      ),
    );
    this.atrousGroups = [0, 1].map((p) => {
      const chain = [this.giHist[p], this.giTmp[0], this.giTmp[1], this.giTmp[0]];
      return [0, 1, 2].map((k) =>
        g.bind(
          L.giAtrous,
          [this.frameBuf, this.atrousParams[k], chain[k].createView(), this.mods[p].createView(), this.depths[p].createView(), this.color.createView(), chain[k + 1].createView()],
          `giAtrous${p}.${k}`,
        ),
      );
    });
    this.histGroups = [0, 1].map((i) =>
      g.bind(L.taa, [this.frameBuf, lit.createView(), this.depths[i].createView(), this.hist[i].createView(), this.hist[1 - i].createView(), this.linClamp], 'taa' + i),
    );
    this.bloomDownGroups = [];
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      // level 0 source is set per-frame (history output) -> two variants
      if (i === 0) continue;
      this.bloomDownGroups[i] = g.bind(L.bloomDown, [this.bloomDown[i - 1].createView(), this.bloomDown[i].createView(), this.linClamp, this.bloomParams[1]], 'bd' + i);
    }
    this.bloomUpGroups = [];
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
      const low = i === BLOOM_LEVELS - 2 ? this.bloomDown[BLOOM_LEVELS - 1] : this.bloomUp[i + 1];
      this.bloomUpGroups[i] = g.bind(L.bloomUp, [low.createView(), this.bloomDown[i].createView(), this.bloomUp[i].createView(), this.linClamp], 'bu' + i);
    }
    // per-parity groups for the first bloom level and composite (source = history written this frame)
    this.groups.bd0_0 = g.bind(L.bloomDown, [this.hist[1].createView(), this.bloomDown[0].createView(), this.linClamp, this.bloomParams[0]], 'bd0a');
    this.groups.bd0_1 = g.bind(L.bloomDown, [this.hist[0].createView(), this.bloomDown[0].createView(), this.linClamp, this.bloomParams[0]], 'bd0b');
    const rawView = typeof location !== 'undefined' && new URLSearchParams(location.search).has('rawview');
    this.compositeGroups = [0, 1].map((i) =>
      g.bind(L.composite, [(rawView ? this.color : this.hist[1 - i]).createView(), this.bloomUp[0].createView(), this.linClamp, this.expo, this.postBuf], 'comp' + i),
    );
    this.groups.exposure = g.bind(L.exposure, [this.bloomDown[BLOOM_LEVELS - 1].createView(), this.expo, this.expoParams], 'expo');
    this.frameIndex = 0;
  }

  writeFrame(fd: FrameData) {
    const f = new Float32Array(this.fdata);
    const u = new Uint32Array(this.fdata);
    const j = this.frameIndex === 0 ? [0, 0] : [halton((fd.frame % 16) + 1, 2) - 0.5, halton((fd.frame % 16) + 1, 3) - 0.5];
    const aspect = this.width / this.height;
    f.set(fd.camPos, 0);
    f[3] = fd.time;
    f.set(fd.camFwd, 4);
    u[7] = fd.frame;
    f.set(fd.camRight, 8);
    f[11] = fd.tanHalfFov;
    f.set(fd.camUp, 12);
    f[15] = aspect;
    const P = this.frameIndex === 0 ? { pos: fd.camPos, fwd: fd.camFwd, right: fd.camRight, up: fd.camUp, jitter: [0, 0] } : this.prev;
    f.set(P.pos, 16);
    f[19] = fd.dt;
    f.set(P.fwd, 20);
    u[23] = fd.giStride;
    f.set(P.right, 24);
    // bit 1: last frame's buffers belong to this resolution (GI history may be reprojected)
    u[27] = (fd.smoothGI ? 1 : 0) | (this.frameIndex > 0 ? 2 : 0) | (DEBUG_VIEW << 8);
    f.set(P.up, 28);
    u[31] = 0;
    f.set(fd.sunDir, 32);
    f[35] = fd.sunVis;
    f.set(fd.sunColor, 36);
    f[39] = fd.cloudCover;
    f.set(fd.skyAmbient, 40);
    f[43] = fd.night;
    f.set(fd.skySun, 44);
    f[47] = fd.starVis;
    f[48] = this.width;
    f[49] = this.height;
    f[50] = j[0];
    f[51] = j[1];
    f[52] = P.jitter[0];
    f[53] = P.jitter[1];
    f[54] = 1;
    f[55] = fd.underwater ? 1 : 0;
    f.set(fd.wind, 56);
    f[58] = fd.fog;
    f[59] = fd.giDistance;
    this.gpu.device.queue.writeBuffer(this.frameBuf, 0, this.fdata, 0, 240);
    this.prev = { pos: [...fd.camPos], fwd: [...fd.camFwd], right: [...fd.camRight], up: [...fd.camUp], jitter: j };
  }

  writePost(pd: PostData, dt: number) {
    const f = new Float32Array(this.pdata);
    f.set([pd.bloom, pd.sharpen, 0.55, 1.08, pd.damage, 0, pd.time, 1.04, ...pd.tint]);
    this.gpu.device.queue.writeBuffer(this.postBuf, 0, this.pdata);
    this.gpu.device.queue.writeBuffer(this.expoParams, 0, new Float32Array([dt, pd.exposureBias, 0.05, 12]));
  }

  encode(enc: GPUCommandEncoder, target: GPUTextureView, timer?: GpuTimer) {
    const parity = this.frameIndex & 1;
    const w = this.width;
    const h = this.height;
    const pass = enc.beginComputePass({ label: 'render', timestampWrites: timer?.writes('trace') });
    pass.setPipeline(this.pipes.skygen);
    pass.setBindGroup(0, this.groups.skygen);
    pass.dispatchWorkgroups(16, 8);
    pass.setPipeline(this.pipes.render);
    pass.setBindGroup(0, this.renderGroups[parity]);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.setPipeline(this.pipes.resolve);
    pass.setBindGroup(0, this.groups.cache);
    pass.dispatchWorkgroups(Math.ceil(this.world.d.cacheSize / 256));
    pass.end();
    // per-pixel GI: temporal accumulation, then three edge-aware a-trous passes (the last one
    // multiplies the indirect light back into the frame)
    const dn = enc.beginComputePass({ label: 'gi-denoise', timestampWrites: timer?.writes('denoise') });
    dn.setPipeline(this.pipes.giTemporal);
    dn.setBindGroup(0, this.temporalGroups[parity]);
    dn.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    dn.setPipeline(this.pipes.giAtrous);
    for (const grp of this.atrousGroups[parity]) {
      dn.setBindGroup(0, grp);
      dn.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    }
    dn.end();
    // TAA, bloom, exposure and the final composite are timed together as "post"
    const post = timer?.writes('post');
    const pass2 = enc.beginComputePass({ label: 'post', timestampWrites: post && { querySet: post.querySet, beginningOfPassWriteIndex: post.beginningOfPassWriteIndex } });
    this.encodePost(pass2, parity, w, h);
    pass2.end();

    const rp = enc.beginRenderPass({
      label: 'composite',
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      timestampWrites: post && { querySet: post.querySet, endOfPassWriteIndex: post.endOfPassWriteIndex },
    });
    rp.setPipeline(this.composite);
    rp.setBindGroup(0, this.compositeGroups[parity]);
    rp.draw(3);
    rp.end();
    this.frameIndex++;
  }

  private encodePost(pass: GPUComputePassEncoder, parity: number, w: number, h: number) {
    pass.setPipeline(this.pipes.taa);
    pass.setBindGroup(0, this.histGroups[parity]);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    // bloom chain (source: history texture written this frame)
    pass.setPipeline(this.pipes.bloomDown);
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      pass.setBindGroup(0, i === 0 ? (parity === 0 ? this.groups.bd0_0 : this.groups.bd0_1) : this.bloomDownGroups[i]);
      const t = this.bloomDown[i];
      pass.dispatchWorkgroups(Math.ceil(t.width / 8), Math.ceil(t.height / 8));
    }
    pass.setPipeline(this.pipes.bloomUp);
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
      pass.setBindGroup(0, this.bloomUpGroups[i]);
      const t = this.bloomUp[i];
      pass.dispatchWorkgroups(Math.ceil(t.width / 8), Math.ceil(t.height / 8));
    }
    pass.setPipeline(this.pipes.exposure);
    pass.setBindGroup(0, this.groups.exposure);
    pass.dispatchWorkgroups(1);
  }
}
