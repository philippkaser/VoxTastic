// Optional GPU pass timing via timestamp queries (when the adapter offers 'timestamp-query').
// Each named pass gets a begin/end pair; results are read back without stalling (skipped while a
// readback is in flight) and smoothed for display.

export const TIMED_PASSES = ['sim', 'trace', 'denoise', 'post'] as const;
export type TimedPass = (typeof TIMED_PASSES)[number];

export class GpuTimer {
  private set: GPUQuerySet;
  private resolveBuf: GPUBuffer;
  private readBuf: GPUBuffer;
  private busy = false;
  private used = new Set<TimedPass>();
  /** Smoothed milliseconds per pass. */
  readonly ms: Record<TimedPass, number> = { sim: 0, trace: 0, denoise: 0, post: 0 };

  constructor(device: GPUDevice) {
    const n = TIMED_PASSES.length * 2;
    this.set = device.createQuerySet({ type: 'timestamp', count: n, label: 'gpu-timer' });
    this.resolveBuf = device.createBuffer({ size: n * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'gpu-timer resolve' });
    this.readBuf = device.createBuffer({ size: n * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'gpu-timer read' });
  }

  /** Timestamp writes for a pass descriptor, or undefined while the previous readback is pending. */
  writes(pass: TimedPass): GPUComputePassTimestampWrites | undefined {
    if (this.busy) return undefined;
    const i = TIMED_PASSES.indexOf(pass);
    this.used.add(pass);
    return { querySet: this.set, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 };
  }

  /** Call after all passes of the frame were encoded. */
  resolve(enc: GPUCommandEncoder) {
    if (this.busy || this.used.size === 0) return false;
    enc.resolveQuerySet(this.set, 0, TIMED_PASSES.length * 2, this.resolveBuf, 0);
    enc.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, TIMED_PASSES.length * 16);
    return true;
  }

  /** Call after submit when resolve() returned true. */
  read() {
    this.busy = true;
    const used = new Set(this.used);
    this.used.clear();
    this.readBuf.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigInt64Array(this.readBuf.getMappedRange().slice(0));
        this.readBuf.unmap();
        TIMED_PASSES.forEach((p, i) => {
          if (!used.has(p)) return;
          const ms = Number(t[i * 2 + 1] - t[i * 2]) / 1e6;
          if (ms >= 0 && ms < 1000) this.ms[p] += (ms - this.ms[p]) * 0.1;
        });
        this.busy = false;
      },
      () => (this.busy = false),
    );
  }

  destroy() {
    this.set.destroy();
    this.resolveBuf.destroy();
    this.readBuf.destroy();
  }
}
