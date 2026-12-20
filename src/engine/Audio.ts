// Procedural WebAudio sound design: no assets, everything synthesized.

export class Audio {
  ctx: AudioContext | null = null;
  master!: GainNode;
  noise!: AudioBuffer;
  private fireGain!: GainNode;
  private windGain!: GainNode;
  private beamOsc: OscillatorNode | null = null;
  private beamGain!: GainNode;
  private streamGain!: GainNode;
  private streamFilter!: BiquadFilterNode;
  private waterGain!: GainNode;
  volume = 0.7;

  start() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') this.ctx.resume();
      return;
    }
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;
    const ctx = new AC();
    this.ctx = ctx;
    this.master = ctx.createGain();
    this.master.gain.value = this.volume;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -14;
    comp.ratio.value = 4;
    this.master.connect(comp).connect(ctx.destination);
    const len = ctx.sampleRate * 2;
    this.noise = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;

    // ambient loops
    this.windGain = this.loopNoise(300, 0.6, 0.04, 'lowpass');
    this.fireGain = this.loopNoise(2400, 0.9, 0, 'bandpass', true);
    this.waterGain = this.loopNoise(900, 0.7, 0, 'bandpass');
    const sg = this.loopNoiseFiltered(1200, 0.8);
    this.streamGain = sg.gain;
    this.streamFilter = sg.filter;
    this.beamGain = ctx.createGain();
    this.beamGain.gain.value = 0;
    this.beamGain.connect(this.master);
  }

  setVolume(v: number) {
    this.volume = v;
    if (this.master) this.master.gain.value = v;
  }

  private loopNoise(freq: number, q: number, gain: number, type: BiquadFilterType, crackle = false): GainNode {
    const ctx = this.ctx!;
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.loop = true;
    const f = ctx.createBiquadFilter();
    f.type = type;
    f.frequency.value = freq;
    f.Q.value = q;
    const g = ctx.createGain();
    g.gain.value = gain;
    if (crackle) {
      // amplitude modulation for crackling fire
      const mod = ctx.createGain();
      mod.gain.value = 0.5;
      const lfo = ctx.createBufferSource();
      lfo.buffer = this.noise;
      lfo.loop = true;
      lfo.playbackRate.value = 0.004;
      const lg = ctx.createGain();
      lg.gain.value = 1.5;
      lfo.connect(lg).connect(mod.gain);
      src.connect(f).connect(mod).connect(g);
      lfo.start();
    } else src.connect(f).connect(g);
    g.connect(this.master);
    src.start();
    return g;
  }

  private loopNoiseFiltered(freq: number, q: number) {
    const ctx = this.ctx!;
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.loop = true;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = freq;
    filter.Q.value = q;
    const gain = ctx.createGain();
    gain.gain.value = 0;
    src.connect(filter).connect(gain).connect(this.master);
    src.start();
    return { gain, filter };
  }

  ambience(fire: number, wind: number, water: number) {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.fireGain.gain.setTargetAtTime(Math.min(0.5, fire * 0.0025), t, 0.3);
    this.windGain.gain.setTargetAtTime(0.02 + wind * 0.05, t, 0.8);
    this.waterGain.gain.setTargetAtTime(water * 0.08, t, 0.5);
  }

  stream(on: boolean, kind: 'water' | 'sand' | 'lava') {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.streamGain.gain.setTargetAtTime(on ? 0.12 : 0, t, 0.05);
    this.streamFilter.frequency.setTargetAtTime(kind === 'water' ? 1400 : kind === 'sand' ? 3500 : 500, t, 0.05);
  }

  beam(on: boolean) {
    if (!this.ctx) return;
    const ctx = this.ctx;
    if (on && !this.beamOsc) {
      const o = ctx.createOscillator();
      o.type = 'sawtooth';
      o.frequency.value = 92;
      const o2 = ctx.createOscillator();
      o2.type = 'square';
      o2.frequency.value = 184.7;
      const f = ctx.createBiquadFilter();
      f.type = 'lowpass';
      f.frequency.value = 900;
      o.connect(f);
      o2.connect(f);
      f.connect(this.beamGain);
      o.start();
      o2.start();
      this.beamOsc = o;
      (o as unknown as { partner: OscillatorNode }).partner = o2;
    }
    this.beamGain.gain.setTargetAtTime(on ? 0.06 : 0, ctx.currentTime, 0.04);
    if (!on && this.beamOsc) {
      const o = this.beamOsc;
      this.beamOsc = null;
      setTimeout(() => {
        o.stop();
        (o as unknown as { partner: OscillatorNode }).partner.stop();
      }, 300);
    }
  }

  private burst(opts: { dur: number; freq: number; q?: number; gain: number; type?: BiquadFilterType; sweepTo?: number; delay?: number; rate?: number }) {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + (opts.delay ?? 0);
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.playbackRate.value = opts.rate ?? 1;
    const f = ctx.createBiquadFilter();
    f.type = opts.type ?? 'lowpass';
    f.frequency.setValueAtTime(opts.freq, t);
    if (opts.sweepTo) f.frequency.exponentialRampToValueAtTime(opts.sweepTo, t + opts.dur);
    f.Q.value = opts.q ?? 0.7;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(opts.gain, t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t + opts.dur);
    src.connect(f).connect(g).connect(this.master);
    src.start(t, Math.random() * 1.5);
    src.stop(t + opts.dur + 0.05);
  }

  private tone(freq: number, dur: number, gain: number, type: OscillatorType = 'sine', delay = 0, slideTo?: number) {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const t = ctx.currentTime + delay;
    const o = ctx.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, t + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(gain, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(this.master);
    o.start(t);
    o.stop(t + dur + 0.05);
  }

  private atten(dist: number, ref = 30) {
    return Math.min(1, ref / Math.max(ref, dist));
  }

  explosion(dist: number, size: number) {
    const a = this.atten(dist, 40 + size * 4);
    const delay = Math.min(0.6, dist / 1300);
    this.burst({ dur: 0.6 + size * 0.12, freq: 1200, sweepTo: 80, gain: 0.9 * a, delay });
    this.burst({ dur: 1.4 + size * 0.15, freq: 160, gain: 0.8 * a, delay, rate: 0.5 });
    this.tone(70, 0.8 + size * 0.05, 0.5 * a, 'sine', delay, 30);
  }
  thunder(dist: number) {
    const a = this.atten(dist, 80);
    this.burst({ dur: 0.25, freq: 6000, type: 'highpass', gain: 0.7 * a });
    this.burst({ dur: 2.8, freq: 260, sweepTo: 60, gain: 0.9 * a, delay: 0.05 + dist / 2000, rate: 0.35 });
    this.burst({ dur: 2.0, freq: 120, gain: 0.6 * a, delay: 0.3 + dist / 2000, rate: 0.3 });
  }
  whoosh(pitch = 1) {
    this.burst({ dur: 0.35, freq: 400 * pitch, sweepTo: 2200 * pitch, type: 'bandpass', q: 1.5, gain: 0.25 });
  }
  splash(dist: number, big = false) {
    const a = this.atten(dist, 30);
    this.burst({ dur: big ? 1.0 : 0.5, freq: 2200, sweepTo: 400, type: 'bandpass', q: 0.8, gain: 0.5 * a });
  }
  freeze(dist: number) {
    const a = this.atten(dist, 40);
    for (let i = 0; i < 6; i++) this.tone(1800 + i * 370, 0.6, 0.06 * a, 'triangle', i * 0.04);
    this.burst({ dur: 0.8, freq: 5000, type: 'highpass', gain: 0.2 * a });
  }
  chime() {
    [523, 659, 784, 1046].forEach((f, i) => this.tone(f, 0.9, 0.08, 'sine', i * 0.08));
  }
  zap() {
    this.tone(880, 0.15, 0.08, 'square', 0, 220);
  }
  fizzle() {
    this.tone(220, 0.2, 0.06, 'triangle', 0, 110);
  }
  hurt() {
    this.tone(160, 0.18, 0.15, 'sawtooth', 0, 90);
  }
  /** Wood giving way: a dry crack and a low groan. */
  creak(dist: number) {
    const a = this.atten(dist, 30);
    this.burst({ dur: 0.12, freq: 2600, type: 'bandpass', q: 2, gain: 0.5 * a });
    this.burst({ dur: 0.09, freq: 1800, type: 'bandpass', q: 2, gain: 0.35 * a, delay: 0.1 });
    this.tone(95, 0.9, 0.12 * a, 'sawtooth', 0.05, 60);
  }
  /** Something heavy hitting the ground. */
  thud(dist: number, size: number) {
    const a = this.atten(dist, 30) * Math.min(1, 0.25 + size * 0.25);
    this.burst({ dur: 0.35 + size * 0.1, freq: 260, sweepTo: 60, gain: 0.7 * a, rate: 0.6 });
    this.tone(48, 0.4 + size * 0.1, 0.45 * a, 'sine', 0, 30);
  }
  rumble() {
    this.burst({ dur: 0.9, freq: 220, sweepTo: 70, gain: 0.45, rate: 0.4 });
    this.tone(55, 0.7, 0.25, 'sine', 0, 40);
  }
}
