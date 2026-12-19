// Spellbook: each spell turns input into GPU edits, projectiles, streams or beams.
import { MAT } from './materials';
import type { EditCmd, ProjSpawn, StreamCmd } from './World';
import type { Audio } from './Audio';
import { u, VS } from './scale';

export type V3 = [number, number, number];

export interface ProbeHit {
  hit: boolean;
  cell: V3;
  normal: V3;
  point: V3;
  mat: number;
  dist: number;
}

export interface SpellCtx {
  eye: V3;
  fwd: V3;
  right: V3;
  up: V3;
  hand: V3;
  target: ProbeHit | null;
  playerFeet: V3;
  edit(e: EditCmd): void;
  spawn(p: ProjSpawn): void;
  stream(s: StreamCmd): void;
  beam(origin: V3, dir: V3, range: number): void;
  attract(pos: V3, strength: number): void;
  release(vel: V3): void;
  bolt(target: V3): void;
  blink(to: V3): void;
  audio: Audio;
  toast(msg: string): void;
}

export interface SpellDef {
  id: string;
  name: string;
  key: string;
  color: string;
  glow: V3;
  cost: number; // per cast, or per second for channeled
  channel?: boolean;
  cooldown: number;
  primary: string;
  secondary?: string;
  secondaryCost?: number;
  cast?(c: SpellCtx): boolean;
  hold?(c: SpellCtx, dt: number, t: number): void;
  end?(c: SpellCtx): void;
  alt?(c: SpellCtx): boolean;
}

const add = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];

/** Particles per frame for a conjured stream: more, smaller voxels at fine sizes (but not the full VS^3). */
const streamCount = (n: number) => Math.round(n * Math.min(VS * VS, 6));

const PK = { FIREBALL: 1, METEOR: 2, WATER: 3, LAVA: 4, FROST: 5, SEED: 6, ARCANE: 7 };
export const E = { EXPLODE: 1, FILL: 2, FREEZE: 3, RIP: 4, SPRAY: 5, LIGHTNING: 6, TREE: 7, GROW: 8 };

// All distances / speeds below are written in 25 cm units; u() converts to voxels.
function needTarget(c: SpellCtx, max = 500): ProbeHit | null {
  if (!c.target || !c.target.hit || c.target.dist > u(max)) {
    c.audio.fizzle();
    c.toast('No target in sight');
    return null;
  }
  return c.target;
}

export const SPELLS: SpellDef[] = [
  {
    id: 'fireball', name: 'Fireball', key: '1', color: '#ff7a2a', glow: [1, 0.45, 0.12], cost: 10, cooldown: 0.28,
    primary: 'Hurl an exploding fireball', secondary: 'Arcane bolt (no fire)', secondaryCost: 8,
    cast(c) {
      c.spawn({ kind: PK.FIREBALL, pos: add(c.hand, c.fwd, u(1.5)), vel: add(scale(c.fwd, u(78)), c.up, u(2)), life: 5 });
      c.audio.whoosh(1);
      return true;
    },
    alt(c) {
      c.spawn({ kind: PK.ARCANE, pos: add(c.hand, c.fwd, u(1.5)), vel: scale(c.fwd, u(110)), life: 3 });
      c.audio.zap();
      return true;
    },
  },
  {
    id: 'lightning', name: 'Thunderstrike', key: '2', color: '#9fc2ff', glow: [0.6, 0.75, 1], cost: 25, cooldown: 0.9,
    primary: 'Call lightning down on the target (melts sand to glass)',
    cast(c) {
      const t = needTarget(c);
      if (!t) return false;
      c.bolt(t.point);
      return true;
    },
  },
  {
    id: 'meteor', name: 'Meteor', key: '3', color: '#ff4b1f', glow: [1, 0.3, 0.08], cost: 55, cooldown: 3,
    primary: 'Summon a meteor from the heavens',
    cast(c) {
      const t = needTarget(c, 700);
      if (!t) return false;
      const dx = c.fwd[0];
      const dz = c.fwd[2];
      const l = Math.hypot(dx, dz) || 1;
      const start: V3 = [t.point[0] - (dx / l) * u(70), u(210), t.point[2] - (dz / l) * u(70)];
      const dir: V3 = [t.point[0] - start[0], t.point[1] - start[1], t.point[2] - start[2]];
      const dl = Math.hypot(...dir);
      c.spawn({ kind: PK.METEOR, pos: start, vel: scale(dir, u(95) / dl), life: 8 });
      c.audio.whoosh(0.4);
      c.toast('A meteor approaches...');
      return true;
    },
  },
  {
    id: 'disintegrate', name: 'Disintegrate', key: '4', color: '#c77dff', glow: [0.75, 0.4, 1], cost: 18, channel: true, cooldown: 0,
    primary: 'Hold: arcane beam that shreds matter into debris',
    hold(c) {
      c.beam(c.hand, c.fwd, u(180));
    },
  },
  {
    id: 'telekinesis', name: 'Telekinesis', key: '5', color: '#8f7bff', glow: [0.55, 0.45, 1], cost: 9, channel: true, cooldown: 0,
    primary: 'Hold: rip matter from the target into a vortex — release to hurl it',
    secondary: 'Drop the vortex gently',
    hold(c) {
      const center = add(c.eye, c.fwd, u(15));
      c.attract(center, 1);
      if (c.target && c.target.hit && c.target.dist < u(70)) {
        // a bigger bite at fine voxel sizes keeps the pull rate (in volume) roughly constant
        c.edit({ type: E.RIP, center: add(c.target.point, c.target.normal, -u(0.6)), radius: u(2.6), power: 0.06 / Math.sqrt(VS) });
      }
    },
    end(c) {
      c.release(scale(c.fwd, u(90)));
      c.audio.whoosh(0.7);
    },
    alt(c) {
      c.release([0, -u(2), 0]);
      return true;
    },
  },
  {
    id: 'water', name: 'Tidecall', key: '6', color: '#3fa0ff', glow: [0.25, 0.55, 1], cost: 7, channel: true, cooldown: 0,
    primary: 'Hold: conjure a torrent of water', secondary: 'Water orb', secondaryCost: 14,
    hold(c) {
      c.stream({ origin: add(c.hand, c.fwd, u(1.6)), dir: c.fwd, speed: u(48), count: streamCount(64), mat: MAT.WATER, spread: 0.05, radius: u(1.3) });
    },
    alt(c) {
      c.spawn({ kind: PK.WATER, pos: add(c.hand, c.fwd, u(1.5)), vel: add(scale(c.fwd, u(60)), c.up, u(4)), life: 5 });
      c.audio.whoosh(1.3);
      return true;
    },
  },
  {
    id: 'sand', name: 'Earthshaper', key: '7', color: '#e2c17a', glow: [0.9, 0.75, 0.4], cost: 6, channel: true, cooldown: 0,
    primary: 'Hold: pour a stream of sand', secondary: 'Raise a stone pillar', secondaryCost: 16,
    hold(c) {
      c.stream({ origin: add(c.hand, c.fwd, u(1.6)), dir: c.fwd, speed: u(42), count: streamCount(48), mat: MAT.SAND, spread: 0.04, radius: u(1.1) });
    },
    alt(c) {
      const t = needTarget(c, 120);
      if (!t) return false;
      c.edit({ type: E.FILL, mat: MAT.STONE, center: add(t.point, [0, -u(2), 0]), radius: u(2.6), dir: [0, u(16), 0] });
      c.audio.rumble();
      return true;
    },
  },
  {
    id: 'lava', name: 'Magma Surge', key: '8', color: '#ff5512', glow: [1, 0.35, 0.05], cost: 9, channel: true, cooldown: 0,
    primary: 'Hold: spew molten lava', secondary: 'Lava bomb', secondaryCost: 18,
    hold(c) {
      c.stream({ origin: add(c.hand, c.fwd, u(1.8)), dir: c.fwd, speed: u(38), count: streamCount(32), mat: MAT.LAVA, spread: 0.06, radius: u(1.0) });
    },
    alt(c) {
      c.spawn({ kind: PK.LAVA, pos: add(c.hand, c.fwd, u(1.5)), vel: add(scale(c.fwd, u(55)), c.up, u(6)), life: 5 });
      c.audio.whoosh(0.8);
      return true;
    },
  },
  {
    id: 'frost', name: 'Frost Nova', key: '9', color: '#a9e6ff', glow: [0.55, 0.85, 1], cost: 16, cooldown: 0.4,
    primary: 'Frost orb: freezes water, quenches fire & lava', secondary: 'Nova around yourself', secondaryCost: 24,
    cast(c) {
      c.spawn({ kind: PK.FROST, pos: add(c.hand, c.fwd, u(1.5)), vel: add(scale(c.fwd, u(65)), c.up, u(3)), life: 5 });
      c.audio.whoosh(1.6);
      return true;
    },
    alt(c) {
      c.edit({ type: E.FREEZE, center: add(c.playerFeet, [0, u(2), 0]), radius: u(14) });
      c.audio.freeze(0);
      return true;
    },
  },
  {
    id: 'growth', name: 'Verdant Growth', key: '0', color: '#6dff7a', glow: [0.4, 1, 0.4], cost: 22, cooldown: 0.8,
    primary: 'Plant a seed of life: a tree springs up and the land heals', secondary: 'Heal the land around you', secondaryCost: 12,
    cast(c) {
      c.spawn({ kind: PK.SEED, pos: add(c.hand, c.fwd, u(1.5)), vel: add(scale(c.fwd, u(45)), c.up, u(6)), life: 5 });
      c.audio.whoosh(1.8);
      return true;
    },
    alt(c) {
      c.edit({ type: E.GROW, center: c.playerFeet, radius: u(16) });
      c.audio.chime();
      return true;
    },
  },
];

export interface SpellState {
  selected: number;
  mana: number;
  maxMana: number;
  cooldowns: number[];
  channeling: boolean;
}

export class SpellSystem {
  selected = 0;
  mana = 100;
  maxMana = 100;
  regen = 14;
  creative = false;
  cooldowns = SPELLS.map(() => 0);
  channeling = false;
  holdTime = 0;
  blinkCooldown = 0;

  select(i: number) {
    if (i < 0 || i >= SPELLS.length || i === this.selected) return;
    this.selected = i;
  }

  private pay(cost: number): boolean {
    if (this.creative) return true;
    if (this.mana < cost) return false;
    this.mana -= cost;
    return true;
  }

  update(c: SpellCtx, dt: number, input: { primaryDown: boolean; primaryPressed: boolean; primaryReleased: boolean; altPressed: boolean; blink: boolean }) {
    for (let i = 0; i < this.cooldowns.length; i++) this.cooldowns[i] = Math.max(0, this.cooldowns[i] - dt);
    this.blinkCooldown = Math.max(0, this.blinkCooldown - dt);
    const s = SPELLS[this.selected];
    let spending = false;

    if (s.channel) {
      if (input.primaryDown && (this.creative || this.mana > 1)) {
        this.holdTime += dt;
        this.channeling = true;
        spending = true;
        this.pay(s.cost * dt);
        s.hold?.(c, dt, this.holdTime);
      } else if (this.channeling) {
        this.channeling = false;
        this.holdTime = 0;
        s.end?.(c);
      }
    } else if (input.primaryPressed || (input.primaryDown && s.cooldown < 0.35)) {
      if (this.cooldowns[this.selected] <= 0) {
        if (this.creative || this.mana >= s.cost) {
          if (s.cast?.(c)) {
            this.pay(s.cost);
            this.cooldowns[this.selected] = s.cooldown;
          }
        } else if (input.primaryPressed) {
          c.audio.fizzle();
          c.toast('Not enough mana');
        }
      }
    }
    if (input.altPressed && s.alt) {
      const cost = s.secondaryCost ?? 0;
      if (this.creative || this.mana >= cost) {
        if (s.alt(c)) this.pay(cost);
      } else {
        c.audio.fizzle();
        c.toast('Not enough mana');
      }
    }
    if (input.blink && this.blinkCooldown <= 0) {
      const t = c.target;
      if (t && t.hit && t.dist < u(90)) {
        if (this.creative || this.mana >= 15) {
          this.pay(15);
          this.blinkCooldown = 0.5;
          c.blink(add(t.point, t.normal, u(0.6)));
          c.audio.zap();
        }
      } else {
        c.toast('Blink: no surface in range');
      }
    }
    if (!spending) this.mana = Math.min(this.maxMana, this.mana + this.regen * dt);
  }

  cancelChannel(c: SpellCtx) {
    if (this.channeling) {
      this.channeling = false;
      SPELLS[this.selected].end?.(c);
    }
  }
}
