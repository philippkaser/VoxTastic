// First-person controller. Collides against a 64^3 occupancy window read back from the GPU.
import { OCC_DIM } from './World';
import { VS } from './scale';

export const OCC_AIR = 0;
export const OCC_SOLID = 1;
export const OCC_WATER = 2;
export const OCC_LAVA = 3;
export const OCC_FIRE = 4;
export const OCC_SOFT = 5;
export const OCC_GAS = 6;

export class Occupancy {
  data: Uint32Array | null = null;
  origin: [number, number, number] = [0, 0, 0];
  worldSize: [number, number, number];
  constructor(ws: [number, number, number]) {
    this.worldSize = ws;
  }
  /** True when the readback window holds the whole box around p (otherwise physics would see thin air). */
  covers(p: [number, number, number], h: number, r: number): boolean {
    if (!this.data) return false;
    const o = this.origin;
    const lo = [p[0] - r - 2 - o[0], p[1] - 3 - o[1], p[2] - r - 2 - o[2]];
    const hi = [p[0] + r + 2 - o[0], p[1] + h + 3 - o[1], p[2] + r + 2 - o[2]];
    // outside the world on any side counts as covered (code() answers those without data)
    const below = p[1] - 3 < 0;
    return (
      lo[0] >= 0 && lo[2] >= 0 && hi[0] < OCC_DIM && hi[2] < OCC_DIM && (below || lo[1] >= 0) && (hi[1] < OCC_DIM || p[1] + h + 3 >= this.worldSize[1])
    );
  }

  code(x: number, y: number, z: number): number {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const zi = Math.floor(z);
    if (yi < 0) return OCC_SOLID;
    if (xi < 0 || zi < 0 || xi >= this.worldSize[0] || zi >= this.worldSize[2]) return OCC_SOLID;
    if (yi >= this.worldSize[1]) return OCC_AIR;
    if (!this.data) return OCC_AIR;
    const lx = xi - this.origin[0];
    const ly = yi - this.origin[1];
    const lz = zi - this.origin[2];
    if (lx < 0 || ly < 0 || lz < 0 || lx >= OCC_DIM || ly >= OCC_DIM || lz >= OCC_DIM) return OCC_AIR;
    const w = this.data[(lz * OCC_DIM + ly) * 8 + (lx >> 3)];
    return (w >>> ((lx & 7) * 4)) & 15;
  }
}

export class Player {
  pos: [number, number, number] = [0, 0, 0];
  vel: [number, number, number] = [0, 0, 0];
  yaw = 0;
  pitch = 0;
  // sizes and speeds are in 25 cm units x VS (voxels per unit)
  height = 7.0 * VS;
  radius = 1.05 * VS;
  eye = 6.2 * VS;
  onGround = false;
  inWater = false;
  headInWater = false;
  inLava = false;
  inFire = false;
  flying = false;
  health = 100;
  camOffset = 0; // smooth step-up
  bob = 0;
  spawn: [number, number, number] = [0, 0, 0];
  fallSpeed = 0;
  ready = false;
  onDamage?: (amount: number, reason: string) => void;
  onDeath?: () => void;

  constructor(private occ: Occupancy) {}

  setSpawn(p: [number, number, number]) {
    this.spawn = [...p];
    this.pos = [...p];
    this.vel = [0, 0, 0];
  }

  respawn() {
    this.pos = [...this.spawn];
    this.vel = [0, 0, 0];
    this.health = 100;
  }

  collides(px: number, py: number, pz: number): boolean {
    const r = this.radius;
    const x0 = Math.floor(px - r);
    const x1 = Math.floor(px + r - 1e-4);
    const y0 = Math.floor(py);
    const y1 = Math.floor(py + this.height - 1e-4);
    const z0 = Math.floor(pz - r);
    const z1 = Math.floor(pz + r - 1e-4);
    for (let y = y0; y <= y1; y++)
      for (let z = z0; z <= z1; z++)
        for (let x = x0; x <= x1; x++) if (this.occ.code(x, y, z) === OCC_SOLID) return true;
    return false;
  }

  private sample(px: number, py: number, pz: number, h0: number, h1: number, code: number): boolean {
    const r = this.radius * 0.9;
    for (let y = Math.floor(py + h0); y <= Math.floor(py + h1); y++)
      for (const [dx, dz] of [[0, 0], [-r, -r], [r, -r], [-r, r], [r, r]])
        if (this.occ.code(px + dx, y, pz + dz) === code) return true;
    return false;
  }

  look(dx: number, dy: number, sens: number, invert: boolean) {
    const k = 0.0022 * sens;
    this.yaw -= dx * k;
    this.pitch -= dy * k * (invert ? -1 : 1);
    this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch));
  }

  basis() {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const fwd: [number, number, number] = [-sy * cp, sp, -cy * cp];
    const right: [number, number, number] = [cy, 0, -sy];
    const up: [number, number, number] = [
      right[1] * fwd[2] - right[2] * fwd[1],
      right[2] * fwd[0] - right[0] * fwd[2],
      right[0] * fwd[1] - right[1] * fwd[0],
    ];
    return { fwd, right, up };
  }

  eyePos(): [number, number, number] {
    const bob = this.onGround ? Math.sin(this.bob) * 0.12 * VS : 0;
    return [this.pos[0], this.pos[1] + this.eye + this.camOffset + bob, this.pos[2]];
  }

  update(dt: number, move: { f: number; s: number; up: boolean; down: boolean; sprint: boolean; jump: boolean }) {
    if (!this.ready) return;
    dt = Math.min(dt, 0.05);
    const p = this.pos;
    const v = this.vel;
    // wait for the collision window to catch up (after a blink or a fast fall) instead of falling through
    if (!this.occ.covers(p, this.height, this.radius)) return;
    this.inWater = this.sample(p[0], p[1], p[2], VS, 3 * VS, OCC_WATER);
    this.headInWater = this.occ.code(p[0], p[1] + this.eye, p[2]) === OCC_WATER;
    this.inLava = this.sample(p[0], p[1], p[2], 0, 3 * VS, OCC_LAVA);
    this.inFire = this.sample(p[0], p[1], p[2], 0, this.height - 1, OCC_FIRE);

    // unstuck (debris or sand fell into us)
    if (this.collides(p[0], p[1], p[2])) {
      for (let s = 0.5 * VS; s <= 4 * VS; s += 0.5 * VS) {
        if (!this.collides(p[0], p[1] + s, p[2])) {
          p[1] += s;
          this.camOffset -= s;
          break;
        }
      }
    }

    const { fwd, right } = this.basis();
    const fl = Math.hypot(fwd[0], fwd[2]) || 1;
    const fx = fwd[0] / fl;
    const fz = fwd[2] / fl;
    let wx = fx * move.f + right[0] * move.s;
    let wz = fz * move.f + right[2] * move.s;
    const wl = Math.hypot(wx, wz);
    if (wl > 1) {
      wx /= wl;
      wz /= wl;
    }

    if (this.flying) {
      const sp = (move.sprint ? 95 : 42) * VS;
      const tv = [wx * sp, (move.up ? 1 : 0) * sp - (move.down ? 1 : 0) * sp, wz * sp];
      if (Math.abs(move.f) > 0 && Math.abs(fwd[1]) > 0.3) tv[1] += fwd[1] * sp * move.f;
      const a = 1 - Math.exp(-dt * 8);
      for (let i = 0; i < 3; i++) v[i] += (tv[i] - v[i]) * a;
    } else if (this.inWater) {
      const sp = (move.sprint ? 16 : 10) * VS;
      const a = 1 - Math.exp(-dt * 3);
      v[0] += (wx * sp - v[0]) * a;
      v[2] += (wz * sp - v[2]) * a;
      v[1] -= 14 * VS * dt;
      if (move.jump || move.up) v[1] += 40 * VS * dt;
      if (move.down) v[1] -= 30 * VS * dt;
      if (Math.abs(move.f) > 0 && this.headInWater) v[1] += fwd[1] * 30 * VS * dt * move.f;
      v[1] *= Math.exp(-dt * 2.2);
      v[1] = Math.max(-18 * VS, Math.min(14 * VS, v[1]));
    } else {
      const sp = (move.sprint ? 29 : 17) * VS * (this.inLava ? 0.4 : 1);
      const accel = this.onGround ? 14 : 2.5;
      const a = 1 - Math.exp(-dt * accel);
      v[0] += (wx * sp - v[0]) * a;
      v[2] += (wz * sp - v[2]) * a;
      v[1] -= 62 * VS * dt;
      if (this.onGround && move.jump) {
        v[1] = 24 * VS;
        this.onGround = false;
      }
      v[1] = Math.max(v[1], -110 * VS);
    }

    const wasGround = this.onGround;
    const preVy = v[1];
    this.onGround = false;
    const steps = Math.ceil(Math.max(Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2])) * dt / 0.4) || 1;
    const h = dt / steps;
    for (let k = 0; k < steps; k++) {
      // horizontal axes with step-up
      for (const ax of [0, 2]) {
        const d = v[ax] * h;
        if (d === 0) continue;
        const np: [number, number, number] = [p[0], p[1], p[2]];
        np[ax] += d;
        if (!this.collides(np[0], np[1], np[2])) {
          p[ax] = np[ax];
          continue;
        }
        let stepped = false;
        if ((wasGround || this.inWater) && !this.flying) {
          for (const s of [VS, 2 * VS, 2.6 * VS]) {
            if (!this.collides(np[0], np[1] + s, np[2]) && !this.collides(p[0], p[1] + s, p[2])) {
              p[ax] = np[ax];
              p[1] += s;
              this.camOffset -= s;
              stepped = true;
              break;
            }
          }
        }
        if (!stepped) v[ax] = 0;
      }
      // vertical
      const dy = v[1] * h;
      if (dy !== 0) {
        if (!this.collides(p[0], p[1] + dy, p[2])) p[1] += dy;
        else {
          // binary search contact
          let lo = 0;
          let hi = dy;
          for (let i = 0; i < 6; i++) {
            const mid = (lo + hi) / 2;
            if (this.collides(p[0], p[1] + mid, p[2])) hi = mid;
            else lo = mid;
          }
          p[1] += lo;
          if (dy < 0) this.onGround = true;
          v[1] = 0;
        }
      }
    }
    // stick to ground when walking down slopes
    if (wasGround && !this.onGround && v[1] <= 0 && !this.flying && !this.inWater) {
      for (const s of [0.5, 1, 1.5, 2, 2.6].map((x) => x * VS)) {
        if (this.collides(p[0], p[1] - s, p[2])) {
          const drop = s - 0.5 * VS;
          if (drop > 0) {
            let lo = 0;
            let hi = s;
            for (let i = 0; i < 6; i++) {
              const mid = (lo + hi) / 2;
              if (this.collides(p[0], p[1] - mid, p[2])) hi = mid;
              else lo = mid;
            }
            p[1] -= lo;
            this.camOffset += lo;
          }
          this.onGround = true;
          v[1] = 0;
          break;
        }
      }
    }
    if (!this.onGround && this.collides(p[0], p[1] - 0.05, p[2])) this.onGround = true;

    // fall damage
    if (this.onGround && !wasGround && preVy < -48 * VS && !this.inWater) {
      this.hurt(((-preVy - 48 * VS) / VS) * 1.6, 'fell');
    }
    // hazards
    if (this.inLava) this.hurt(45 * dt, 'lava');
    if (this.inFire) this.hurt(14 * dt, 'fire');
    if (!this.inLava && !this.inFire && this.health < 100) this.health = Math.min(100, this.health + 6 * dt);

    // world bounds
    const ws = this.occ.worldSize;
    p[0] = Math.max(this.radius, Math.min(ws[0] - this.radius, p[0]));
    p[2] = Math.max(this.radius, Math.min(ws[2] - this.radius, p[2]));
    if (p[1] < -20 * VS) this.respawn();
    p[1] = Math.min(p[1], ws[1] + 60 * VS);

    this.camOffset *= Math.exp(-dt * 14);
    if (Math.abs(this.camOffset) < 0.001) this.camOffset = 0;
    const hs = Math.hypot(v[0], v[2]);
    if (this.onGround) this.bob += (hs / VS) * dt * 0.55;
  }

  hurt(amount: number, reason: string) {
    if (amount <= 0 || this.health <= 0) return;
    this.health -= amount;
    this.onDamage?.(amount, reason);
    if (this.health <= 0) {
      this.health = 0;
      this.onDeath?.();
    }
  }
}
