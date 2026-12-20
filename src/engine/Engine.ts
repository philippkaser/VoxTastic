// Owns the GPU, world, renderer, player and spells; runs the frame loop.
import { GPUContext } from './gpu';
import { World, OCC_WORDS, OCC_DIM, MISC_WORDS, type EditCmd, type ProjSpawn, type StreamCmd, type SimFrameInput } from './World';
import { Renderer } from './Renderer';
import { buildShaders } from './shaders/lib';
import { Player, Occupancy, OCC_WATER } from './Player';
import { Input } from './Input';
import { Audio } from './Audio';
import { SPELLS, SpellSystem, type SpellCtx, type ProbeHit, type V3 } from './Spells';
import { computeSky } from './sky';
import { QUALITY, worldShape, voxelBytes, giShift, type Settings, type WorldParams } from './config';
import { setVoxelScale, VS } from './scale';
import { materialName } from './materials';
import { GpuTimer } from './GpuTimer';
import { Bodies } from './Bodies';

export interface HudState {
  fps: number;
  frameMs: number;
  health: number;
  mana: number;
  maxMana: number;
  selected: number;
  cooldowns: number[];
  channeling: boolean;
  target: string;
  targetDist: number;
  flying: boolean;
  creative: boolean;
  timeOfDay: number;
  particles: number;
  activeBricks: number;
  pos: V3;
  renderScale: number;
  resolution: [number, number];
  underwater: boolean;
  hazard: string;
  dead: boolean;
  gpuName: string;
  /** Smoothed GPU milliseconds per pass group (only with timestamp-query support). */
  gpuMs: { sim: number; trace: number; post: number } | null;
  /** Rigid bodies in motion or asleep (felled trees, loose branches). */
  bodies: number;
}

export interface EngineCallbacks {
  onHud(h: HudState): void;
  onToast(msg: string): void;
  onLockChange(locked: boolean): void;
  onError(msg: string): void;
  onDeath(): void;
}

const READ_RING = 4;
const DEBUG = new URLSearchParams(typeof location !== 'undefined' ? location.search : '');
const OCC_BYTES = OCC_WORDS * 4;
const PROBE_OFF = OCC_BYTES;
const MISC_OFF = OCC_BYTES + 256;
const STAGE_BYTES = MISC_OFF + MISC_WORDS * 4;

interface Stage {
  buf: GPUBuffer;
  busy: boolean;
  origin: V3;
  frame: number;
  hasOcc: boolean;
}

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);

export class Engine {
  canvas: HTMLCanvasElement;
  gpu: GPUContext;
  world!: World;
  renderer!: Renderer;
  bodies!: Bodies;
  /** Edits queued from the console or automated tests (applied next frame). */
  debugEdits: EditCmd[] = [];
  player!: Player;
  occ!: Occupancy;
  input: Input;
  audio = new Audio();
  spells = new SpellSystem();
  settings: Settings;
  params: WorldParams;
  cb: EngineCallbacks;
  running = false;
  paused = true;
  frame = 0;
  time = 0;
  private raf = 0;
  private last = 0;
  private stages: Stage[] = [];
  private target: ProbeHit | null = null;
  private fpsAcc = { t: 0, n: 0, fps: 0, ms: 0 };
  private hudTimer = 0;
  private timer: GpuTimer | null = null;
  private stats = { particles: 0, active: 0, fire: 0 };
  private shake = 0;
  private boltState: { target: V3; seed: number; age: number } | null = null;
  private streamKind: 'water' | 'sand' | 'lava' | null = null;
  private castFlash = 0;
  private renderScale = 1;
  private scaleCooldown = 0;
  private slowTime = 0;
  private fastTime = 0;
  private ro: ResizeObserver | null = null;
  private damageFlash = 0;
  private underwater = false;
  private waterNear = 0;
  private gpuName = '';
  private disposed = false;

  constructor(canvas: HTMLCanvasElement, params: WorldParams, settings: Settings, cb: EngineCallbacks) {
    this.canvas = canvas;
    this.params = params;
    this.settings = { ...settings };
    this.cb = cb;
    this.gpu = new GPUContext(canvas);
    this.input = new Input(canvas);
    this.input.onLockChange = (l) => {
      this.paused = !l;
      if (!l) this.spells.cancelChannel(this.makeCtx({ edits: [], spawns: [] }));
      cb.onLockChange(l);
    };
    this.renderScale = settings.renderScale;
  }

  async init(onProgress: (p: number, msg: string) => void) {
    onProgress(0.02, 'Waking the GPU');
    await this.gpu.init();
    this.gpu.onError = (m) => this.cb.onError(m);
    const info = (this.gpu.adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    this.gpuName = info ? [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') : '';
    const ws = worldShape(this.params.size, this.params.detail ?? 2);
    setVoxelScale(ws.vs);
    const bytes = voxelBytes(ws);
    const limit = Math.min(this.gpu.maxStorageBinding, this.gpu.device.limits.maxBufferSize);
    if (bytes > limit) {
      throw new Error(
        `This world needs ${(bytes / 2 ** 20).toFixed(0)} MB in one buffer, but your GPU allows ${(limit / 2 ** 20).toFixed(0)} MB. Pick a smaller world or a coarser voxel size.`,
      );
    }
    const giGroups = ws.wx >> giShift(ws.vs);
    const dims = {
      wx: ws.wx,
      wy: ws.wy,
      wz: ws.wz,
      vs: ws.vs,
      seed: this.params.seed >>> 0,
      seaLevel: Math.round(ws.wy * 0.28),
      cacheSize: giGroups >= 768 ? 1 << 21 : 1 << 20,
      particleCount: ws.vs > 1 ? 1 << 19 : 1 << 18,
    };
    onProgress(0.05, 'Weaving shaders');
    const sh = buildShaders(dims);
    this.world = new World(this.gpu, dims);
    this.world.createResources();
    this.renderer = new Renderer(this.gpu, this.world);
    this.bodies = new Bodies(this.gpu, this.world);
    await Promise.all([this.world.createPipelines(sh), this.renderer.init(sh), this.bodies.init(sh)]);
    this.world.bodies = this.bodies;
    this.bodies.events = {
      detach: (pos, size) => {
        if (size > 4) this.audio.creak(len(sub(pos, this.player.eyePos())) / VS);
      },
      impact: (pos, strength, size) => {
        const d = len(sub(pos, this.player.eyePos())) / VS;
        const s = Math.min(3, Math.log10(1 + size) * Math.min(1, strength / 20));
        this.audio.thud(d, s);
        this.shake = Math.min(3, this.shake + (s * 6) / Math.max(12, d));
      },
    };
    onProgress(0.12, 'Shaping the land');
    await this.world.generate((p, m) => onProgress(0.12 + p * 0.8, m));

    this.occ = new Occupancy([dims.wx, dims.wy, dims.wz]);
    this.player = new Player(this.occ);
    const sp = this.world.findSpawn();
    this.player.setSpawn(sp);
    this.player.yaw = Math.atan2(sp[0] - dims.wx / 2, sp[2] - dims.wz / 2);
    this.player.onDamage = (a) => {
      this.damageFlash = Math.min(1, this.damageFlash + a / 25);
      if (a > 2) this.audio.hurt();
    };
    this.player.onDeath = () => {
      this.cb.onDeath();
      this.cb.onToast('You perished. Respawning...');
      setTimeout(() => {
        this.player.respawn();
        this.player.health = 100;
      }, 1800);
    };
    for (let i = 0; i < READ_RING; i++) {
      this.stages.push({
        buf: this.gpu.device.createBuffer({ size: STAGE_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'stage' + i }),
        busy: false,
        origin: [0, 0, 0],
        frame: 0,
        hasOcc: false,
      });
    }
    this.spells.creative = this.settings.creative;
    const cam = DEBUG.get('cam');
    if (cam) {
      // test hook: ?cam=x,y,z,yawDeg,pitchDeg places a levitating camera
      const [x, y, z, yaw, pitch] = cam.split(',').map(Number);
      this.player.spawn = [x, y, z];
      this.player.pos = [x, y, z];
      this.player.yaw = ((yaw || 0) * Math.PI) / 180;
      this.player.pitch = ((pitch || 0) * Math.PI) / 180;
      this.player.flying = true;
    }
    this.time = this.settings.timeOfDay;
    this.ro = new ResizeObserver(() => this.applySize());
    this.ro.observe(this.canvas);
    this.applySize();
    onProgress(1, 'Ready');
  }

  private applySize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const ch = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    // render resolution: scale relative to CSS pixels * dpr, capped for sanity
    const s = this.renderScale;
    let w = Math.floor(cw * s);
    let h = Math.floor(ch * s);
    const maxPix = 2560 * 1440;
    if (w * h > maxPix) {
      const k = Math.sqrt(maxPix / (w * h));
      w = Math.floor(w * k);
      h = Math.floor(h * k);
    }
    this.renderer.resize(w, h);
  }

  setSettings(s: Partial<Settings>) {
    const prev = this.settings;
    this.settings = { ...prev, ...s };
    if (s.quality && s.quality !== prev.quality) {
      const q = QUALITY[s.quality];
      Object.assign(this.settings, { giStride: q.giStride, giDistance: q.giDistance, smoothGI: q.smoothGI, renderScale: q.renderScale });
    }
    if (this.settings.renderScale !== prev.renderScale || this.settings.quality !== prev.quality) {
      this.renderScale = this.settings.renderScale;
      if (this.renderer) this.applySize();
    }
    if (s.timeOfDay !== undefined) this.time = s.timeOfDay;
    if (s.creative !== undefined) this.spells.creative = s.creative;
    if (s.volume !== undefined) this.audio.setVolume(s.volume);
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    const loop = (t: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      try {
        this.tick(t);
      } catch (e) {
        console.error(e);
        this.cb.onError(String((e as Error).message ?? e));
        this.running = false;
      }
    };
    this.raf = requestAnimationFrame(loop);
  }

  lock() {
    this.audio.start();
    this.audio.setVolume(this.settings.volume);
    this.input.lock();
  }

  /** Resume without pointer lock (used by automated tests). */
  unpause() {
    this.paused = false;
  }

  dispose() {
    if (DEBUG.has('trace')) console.log('dispose', new Error().stack);
    this.disposed = true;
    this.running = false;
    cancelAnimationFrame(this.raf);
    this.input.dispose();
    this.ro?.disconnect();
    this.audio.ctx?.close();
    try {
      this.gpu.device?.destroy();
    } catch {
      /* ignore */
    }
  }

  private makeCtx(out: {
    edits: EditCmd[];
    spawns: ProjSpawn[];
    stream?: StreamCmd | null;
    beam?: SimFrameInput['beam'];
    attractor?: [number, number, number, number];
    release?: [number, number, number, number];
  }): SpellCtx {
    const eye = this.player ? this.player.eyePos() : ([0, 0, 0] as V3);
    const b = this.player ? this.player.basis() : { fwd: [0, 0, 1] as V3, right: [1, 0, 0] as V3, up: [0, 1, 0] as V3 };
    const hand: V3 = [
      eye[0] + (b.fwd[0] * 1.2 + b.right[0] * 0.7 - b.up[0] * 0.6) * VS,
      eye[1] + (b.fwd[1] * 1.2 + b.right[1] * 0.7 - b.up[1] * 0.6) * VS,
      eye[2] + (b.fwd[2] * 1.2 + b.right[2] * 0.7 - b.up[2] * 0.6) * VS,
    ];
    return {
      eye,
      fwd: b.fwd,
      right: b.right,
      up: b.up,
      hand,
      target: this.target,
      playerFeet: this.player ? ([...this.player.pos] as V3) : [0, 0, 0],
      edit: (e) => out.edits.push(e),
      spawn: (p) => {
        out.spawns.push(p);
        this.castFlash = 1;
      },
      stream: (s) => (out.stream = s),
      beam: (origin, dir, range) => (out.beam = { origin, dir, range }),
      attract: (pos, st) => (out.attractor = [pos[0], pos[1], pos[2], st]),
      release: (vel) => (out.release = [vel[0], vel[1], vel[2], 1]),
      bolt: (t) => {
        this.boltState = { target: t, seed: (Math.random() * 1e6) | 0, age: 0 };
        this.castFlash = 1;
      },
      blink: (to) => {
        const p = this.player;
        p.pos = [to[0], to[1], to[2]];
        p.vel = [0, 0, 0];
        // nudge out of geometry
        for (let i = 0; i < 12 && p.collides(p.pos[0], p.pos[1], p.pos[2]); i++) p.pos[1] += 0.5 * VS;
      },
      audio: this.audio,
      toast: (m) => this.cb.onToast(m),
    };
  }

  private handleInput(dt: number) {
    const I = this.input;
    const s = this.settings;
    if (!this.paused) {
      this.player.look(I.mouseDX, I.mouseDY, s.sensitivity, s.invertY);
      for (let i = 0; i < 10; i++) {
        const code = i === 9 ? 'Digit0' : `Digit${i + 1}`;
        if (I.hit(code)) this.selectSpell(i);
      }
      if (I.wheel !== 0) this.selectSpell((this.spells.selected + (I.wheel > 0 ? 1 : -1) + SPELLS.length) % SPELLS.length);
      if (I.hit('KeyF')) {
        this.player.flying = !this.player.flying;
        this.cb.onToast(this.player.flying ? 'Levitation on' : 'Levitation off');
      }
      if (I.hit('KeyC')) {
        this.spells.creative = !this.spells.creative;
        this.settings.creative = this.spells.creative;
        this.cb.onToast(this.spells.creative ? 'Archmage mode: infinite mana' : 'Archmage mode off');
      }
      if (I.hit('KeyR')) {
        this.player.respawn();
        this.cb.onToast('Returned to spawn');
      }
      if (I.hit('BracketRight')) this.time = (this.time + 1) % 24;
      if (I.hit('BracketLeft')) this.time = (this.time + 23) % 24;
    }
    const f = (I.down('KeyW') ? 1 : 0) - (I.down('KeyS') ? 1 : 0);
    const st = (I.down('KeyD') ? 1 : 0) - (I.down('KeyA') ? 1 : 0);
    this.player.update(dt, {
      f: this.paused ? 0 : f,
      s: this.paused ? 0 : st,
      up: !this.paused && I.down('Space'),
      down: !this.paused && (I.down('ControlLeft') || I.down('KeyZ')),
      sprint: I.down('ShiftLeft') || I.down('ShiftRight'),
      jump: !this.paused && I.down('Space'),
    });
  }

  selectSpell(i: number) {
    if (i === this.spells.selected) return;
    this.spells.cancelChannel(this.makeCtx({ edits: [], spawns: [] }));
    this.spells.select(i);
  }

  private inflight = 0;

  private tick(now: number) {
    if (this.disposed) return;
    // back-pressure: never queue more than two frames of GPU work
    if (this.inflight >= 2) return;
    let dt = (now - this.last) / 1000;
    this.last = now;
    dt = Math.min(Math.max(dt, 0.0005), 0.1);
    this.frame++;
    const fa = this.fpsAcc;
    fa.t += dt;
    fa.n++;
    if (fa.t >= 0.5) {
      fa.fps = fa.n / fa.t;
      fa.ms = (fa.t / fa.n) * 1000;
      fa.t = 0;
      fa.n = 0;
      this.autoScale(fa.fps, 0.5);
    }
    const s = this.settings;
    this.time = (this.time + (s.timeSpeed * dt) / 60) % 24;

    this.handleInput(dt);

    const out: Parameters<Engine['makeCtx']>[0] = { edits: [], spawns: [], stream: null, beam: null };
    const ctx = this.makeCtx(out);
    if (this.debugEdits.length) out.edits.push(...this.debugEdits.splice(0, 8));
    const I = this.input;
    if (!this.paused && this.player.ready && this.player.health > 0) {
      this.spells.update(ctx, dt, {
        primaryDown: (I.buttons & 1) !== 0,
        primaryPressed: (I.clicked & 1) !== 0,
        primaryReleased: (I.released & 1) !== 0,
        altPressed: (I.clicked & 4) !== 0,
        blink: I.hit('KeyQ'),
      });
    }
    // continuous audio
    this.audio.beam(!!out.beam);
    const sk = out.stream ? (out.stream.mat === 8 ? 'lava' : out.stream.mat === 5 ? 'sand' : 'water') : null;
    if (sk !== this.streamKind) {
      this.audio.stream(!!sk, sk ?? 'water');
      this.streamKind = sk;
    }

    // bolt animation
    let bolt: SimFrameInput['bolt'] = null;
    if (this.boltState) {
      const b = this.boltState;
      const flick = b.age < 0.06 ? 1 : Math.max(0, 1 - b.age / 0.4) * (0.4 + 0.6 * Math.random());
      bolt = { target: b.target, seed: b.seed, intensity: flick, strike: b.age === 0 };
      b.age += dt;
      if (b.age > 0.4) this.boltState = null;
    }

    const sel = SPELLS[this.spells.selected];
    this.castFlash = Math.max(0, this.castFlash - dt * 4);
    const handI = 1.5 + (this.spells.channeling ? 4 : 0) + this.castFlash * 10;

    const p = this.player;
    const region: V3 = [Math.floor(p.pos[0]) - OCC_DIM / 2, Math.floor(p.pos[1]) - 24, Math.floor(p.pos[2]) - OCC_DIM / 2];
    const stage = DEBUG.has('nocopy') ? null : (this.stages.find((x) => !x.busy) ?? null);
    const inp: SimFrameInput = {
      frame: this.frame,
      dt: Math.min(dt, 1 / 30),
      time: now / 1000,
      playerPos: [...p.pos] as V3,
      steps: Math.max(0, Math.min(8, Math.round(s.simSteps))),
      fireSpread: s.fireSpread,
      attractor: out.attractor ?? [0, 0, 0, 0],
      release: out.release ?? [0, 0, 0, 0],
      edits: out.edits,
      spawns: out.spawns,
      stream: out.stream ?? null,
      beam: out.beam ?? null,
      bolt,
      hand: { pos: ctx.hand, color: sel.glow, intensity: handI },
      occupancy: !!stage,
      region,
    };

    // camera
    const eye = p.eyePos();
    const b = p.basis();
    let fwd = b.fwd;
    if (this.shake > 0.001) {
      const k = this.shake * 0.02;
      fwd = [fwd[0] + (Math.random() - 0.5) * k, fwd[1] + (Math.random() - 0.5) * k, fwd[2] + (Math.random() - 0.5) * k];
      const l = len(fwd);
      fwd = [fwd[0] / l, fwd[1] / l, fwd[2] / l];
      this.shake *= Math.exp(-dt * 6);
    }
    const rr: V3 = b.right;
    const up: V3 = [rr[1] * fwd[2] - rr[2] * fwd[1], rr[2] * fwd[0] - rr[0] * fwd[2], rr[0] * fwd[1] - rr[1] * fwd[0]];
    this.underwater = this.occ.code(eye[0], eye[1], eye[2]) === OCC_WATER;

    const sky = computeSky(this.time, s.cloudCover);
    const q = QUALITY[s.quality];
    this.renderer.writeFrame({
      camPos: eye,
      camFwd: fwd,
      camRight: rr,
      camUp: up,
      tanHalfFov: Math.tan(((s.fov * Math.PI) / 180) * 0.5),
      time: now / 1000,
      frame: this.frame,
      dt,
      sunDir: sky.sunDir,
      sunVis: sky.sunVis,
      sunColor: sky.sunColor,
      skyAmbient: sky.skyAmbient,
      skySun: sky.skySun,
      starVis: sky.starVis,
      night: sky.night,
      cloudCover: s.cloudCover,
      underwater: this.underwater,
      fog: s.fog,
      giStride: s.giStride || q.giStride,
      giDistance: (s.giDistance || q.giDistance) * VS,
      smoothGI: s.smoothGI,
      wind: [14, 6],
    });
    this.damageFlash = Math.max(0, this.damageFlash - dt * 1.5);
    const hz = p.inLava ? [1, 0.35, 0.1, 0.35] : p.inFire ? [1, 0.5, 0.15, 0.18] : [0, 0, 0, 0];
    this.renderer.writePost(
      {
        bloom: s.bloom,
        damage: this.damageFlash,
        tint: hz,
        time: now / 1000,
        exposureBias: 1 - 0.42 * sky.night, // let nights read as night instead of grey day
        sharpen: 0.25,
      },
      dt,
    );

    const dev = this.gpu.device;
    const enc = dev.createCommandEncoder({ label: 'frame' });
    if (!this.timer && this.gpu.timestamps) this.timer = new GpuTimer(dev);
    const timer = this.timer;
    this.bodies.update(dt);
    if (!DEBUG.has('nosim')) this.world.encodeSim(enc, inp, timer?.writes('sim'));
    if (!DEBUG.has('norender')) this.renderer.encode(enc, this.targetView(), timer ?? undefined);
    const timed = timer?.resolve(enc) ?? false;
    if (stage) {
      enc.copyBufferToBuffer(this.world.occ, 0, stage.buf, 0, OCC_BYTES);
      enc.copyBufferToBuffer(this.renderer.probe, 0, stage.buf, PROBE_OFF, 32);
      enc.copyBufferToBuffer(this.world.misc, 0, stage.buf, MISC_OFF, MISC_WORDS * 4);
      stage.origin = region;
      stage.frame = this.frame;
      stage.hasOcc = true;
      stage.busy = true;
    }
    dev.queue.submit([enc.finish()]);
    this.bodies.afterSubmit();
    if (timed) timer!.read();
    this.inflight++;
    dev.queue.onSubmittedWorkDone().then(
      () => this.inflight--,
      () => this.inflight--,
    );
    if (stage) {
      stage.buf.mapAsync(GPUMapMode.READ).then(
        () => this.consume(stage),
        () => (stage.busy = false),
      );
    }

    this.input.endFrame();
    this.hudTimer -= dt;
    if (this.hudTimer <= 0) {
      this.hudTimer = 0.1;
      this.publishHud();
    }
    this.audio.ambience(this.stats.fire, Math.max(0, (p.pos[1] / VS - 60) / 60) + 0.3, this.waterNear);
  }

  private latestFrame = 0;
  private offTex: GPUTexture | null = null;

  /** Canvas texture, or an offscreen target in `?offscreen` test mode (headless browsers cannot present). */
  private targetView(): GPUTextureView {
    if (!DEBUG.has('offscreen')) return this.gpu.context.getCurrentTexture().createView();
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (!this.offTex || this.offTex.width !== w || this.offTex.height !== h) {
      this.offTex?.destroy();
      this.offTex = this.gpu.device.createTexture({
        size: [w, h],
        format: this.gpu.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
    }
    return this.offTex.createView();
  }

  /** Test helper: returns the last offscreen frame as a PNG data URL. */
  async captureFrame(): Promise<string> {
    const t = this.offTex;
    if (!t) return '';
    const dev = this.gpu.device;
    const bpr = Math.ceil((t.width * 4) / 256) * 256;
    const buf = dev.createBuffer({ size: bpr * t.height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: bpr }, [t.width, t.height]);
    dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const img = new ImageData(t.width, t.height);
    const bgra = this.gpu.format.startsWith('bgra');
    for (let y = 0; y < t.height; y++) {
      for (let x = 0; x < t.width; x++) {
        const i = y * bpr + x * 4;
        const o = (y * t.width + x) * 4;
        img.data[o] = src[i + (bgra ? 2 : 0)];
        img.data[o + 1] = src[i + 1];
        img.data[o + 2] = src[i + (bgra ? 0 : 2)];
        img.data[o + 3] = 255;
      }
    }
    buf.unmap();
    buf.destroy();
    const c = document.createElement('canvas');
    c.width = t.width;
    c.height = t.height;
    c.getContext('2d')!.putImageData(img, 0, 0);
    return c.toDataURL('image/png');
  }

  private consume(st: Stage) {
    if (this.disposed) return;
    const data = st.buf.getMappedRange();
    const newer = st.frame > this.latestFrame;
    if (newer) {
      this.latestFrame = st.frame;
      const occ = new Uint32Array(data, 0, OCC_WORDS);
      if (!this.occ.data) this.occ.data = new Uint32Array(OCC_WORDS);
      this.occ.data.set(occ);
      this.occ.origin = [...st.origin] as V3;
      if (!this.player.ready) {
        this.player.ready = true;
      }
      const pr = new Uint32Array(data, PROBE_OFF, 8);
      const pf = new Float32Array(data, PROBE_OFF, 8);
      if (pr[0]) {
        const face = pr[4];
        const axis = face >> 1;
        const normal: V3 = [0, 0, 0];
        normal[axis] = face & 1 ? -1 : 1;
        const cell: V3 = [pr[1], pr[2], pr[3]];
        const point: V3 = [cell[0] + 0.5 + normal[0] * 0.5, cell[1] + 0.5 + normal[1] * 0.5, cell[2] + 0.5 + normal[2] * 0.5];
        this.target = { hit: true, cell, normal, point, mat: pr[5] & 255, dist: pf[6] };
      } else this.target = null;
      // misc stats + events
      const misc = new Uint32Array(data, MISC_OFF, MISC_WORDS);
      this.stats.particles = misc[5];
      this.stats.active = misc[2];
      this.stats.fire = misc[1];
      if (misc[8]) this.bodies.candidate(misc[8], [...this.player.pos] as V3);
      const ne = Math.min(misc[4], 32);
      const eye = this.player.eyePos();
      const mf = new Float32Array(data, MISC_OFF, MISC_WORDS);
      for (let i = 0; i < ne; i++) {
        const o = 272 + i * 8;
        const kind = misc[o];
        const pos: V3 = [mf[o + 1], mf[o + 2], mf[o + 3]];
        const a = mf[o + 4];
        const bb = mf[o + 5];
        const d = len(sub(pos, eye)) / VS; // audio and shake work in units
        switch (kind) {
          case 1:
            this.audio.explosion(d, a);
            this.shake = Math.min(3, this.shake + (a * 4) / Math.max(10, d));
            break;
          case 2:
            this.audio.splash(d, bb > 0.5 || a > 4);
            break;
          case 3:
            this.audio.thunder(d);
            this.shake = Math.min(3, this.shake + 30 / Math.max(15, d));
            break;
          case 4:
            this.audio.freeze(d);
            break;
          case 5:
            this.audio.chime();
            break;
        }
      }
    }
    st.buf.unmap();
    st.busy = false;
  }

  private autoScale(fps: number, period: number) {
    if (!this.settings.autoScale || this.paused || DEBUG.has('noauto')) return;
    const maxScale = this.settings.renderScale;
    this.scaleCooldown = Math.max(0, this.scaleCooldown - period);
    if (fps < 48) {
      this.slowTime += period;
      this.fastTime = 0;
    } else if (fps > 57) {
      this.fastTime += period;
      this.slowTime = 0;
    } else {
      this.slowTime = 0;
      this.fastTime = 0;
    }
    if (this.slowTime >= 1 && this.renderScale > 0.35) {
      this.renderScale = Math.max(0.35, this.renderScale * (fps < 30 ? 0.8 : 0.9));
      this.slowTime = 0;
      this.scaleCooldown = 6;
      this.applySize();
    } else if (this.fastTime >= 3 && this.scaleCooldown <= 0 && this.renderScale < maxScale) {
      this.renderScale = Math.min(maxScale, this.renderScale * 1.08);
      this.fastTime = 0;
      this.applySize();
    }
  }

  private publishHud() {
    const p = this.player;
    const t = this.target;
    let hazard = '';
    if (p.inLava) hazard = 'Burning in lava!';
    else if (p.inFire) hazard = 'On fire!';
    else if (p.headInWater) hazard = 'Underwater';
    this.waterNear = p.inWater ? 1 : 0;
    this.cb.onHud({
      fps: this.fpsAcc.fps,
      frameMs: this.fpsAcc.ms,
      health: p.health,
      mana: this.spells.mana,
      maxMana: this.spells.maxMana,
      selected: this.spells.selected,
      cooldowns: this.spells.cooldowns.map((c, i) => (SPELLS[i].cooldown > 0 ? c / SPELLS[i].cooldown : 0)),
      channeling: this.spells.channeling,
      target: t && t.hit && t.dist < 400 * VS ? materialName(t.mat) : '',
      targetDist: t ? t.dist / VS : 0,
      flying: p.flying,
      creative: this.spells.creative,
      timeOfDay: this.time,
      particles: this.stats.particles,
      activeBricks: this.stats.active,
      pos: [...p.pos] as V3,
      renderScale: this.renderScale,
      resolution: [this.renderer.width, this.renderer.height],
      underwater: this.underwater,
      hazard,
      dead: p.health <= 0,
      gpuName: this.gpuName,
      gpuMs: this.timer ? { ...this.timer.ms } : null,
      bodies: this.bodies.count,
    });
  }
}
