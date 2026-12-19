// Thin WebGPU helpers: device creation, explicit bind group layouts, pipelines.

export type BindKind =
  | 'uniform'
  | 'uniformDyn'
  | 'storage'
  | 'storageRO'
  | 'tex'
  | 'texU'
  | 'stTex16'
  | 'stTex32'
  | 'sampler';

export class GPUContext {
  device!: GPUDevice;
  adapter!: GPUAdapter;
  canvas: HTMLCanvasElement;
  context!: GPUCanvasContext;
  format!: GPUTextureFormat;
  errors: string[] = [];
  lost = '';
  /** True when the device was created with 'timestamp-query' (GPU pass timings in the stats overlay). */
  timestamps = false;
  onError?: (msg: string) => void;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  static supported(): boolean {
    return typeof navigator !== 'undefined' && !!navigator.gpu;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No suitable GPU adapter found.');
    this.adapter = adapter;
    const L = adapter.limits;
    const want: Record<string, number> = {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxStorageBuffersPerShaderStage: Math.min(L.maxStorageBuffersPerShaderStage, 10),
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: Math.min(L.maxComputeInvocationsPerWorkgroup, 256),
      maxComputeWorkgroupSizeX: Math.min(L.maxComputeWorkgroupSizeX, 256),
    };
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');
    this.device = await adapter.requestDevice({ requiredLimits: want, requiredFeatures, label: 'VoxTastic' });
    this.timestamps = this.device.features.has('timestamp-query');
    this.device.addEventListener('uncapturederror', (e) => {
      const msg = (e as GPUUncapturedErrorEvent).error.message;
      if (this.errors.length < 30) {
        this.errors.push(msg);
        console.error('[WebGPU]', msg);
      }
      this.onError?.(msg);
    });
    this.device.lost.then((info) => {
      this.lost = `${info.reason}: ${info.message} @${performance.now().toFixed(0)}`;
      console.error('Device lost', info.message);
      this.onError?.('GPU device lost: ' + info.message);
    });
    this.context = this.canvas.getContext('webgpu') as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
  }

  get maxStorageBinding(): number {
    return this.device.limits.maxStorageBufferBindingSize;
  }

  buffer(size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer {
    return this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage, label });
  }

  layout(kinds: (BindKind | null)[], label: string, vis: GPUShaderStageFlags = GPUShaderStage.COMPUTE): GPUBindGroupLayout {
    const entries: GPUBindGroupLayoutEntry[] = [];
    kinds.forEach((k, binding) => {
      if (!k) return;
      const e: GPUBindGroupLayoutEntry = { binding, visibility: vis };
      switch (k) {
        case 'uniform':
          e.buffer = { type: 'uniform' };
          break;
        case 'uniformDyn':
          e.buffer = { type: 'uniform', hasDynamicOffset: true };
          break;
        case 'storage':
          e.buffer = { type: 'storage' };
          break;
        case 'storageRO':
          e.buffer = { type: 'read-only-storage' };
          break;
        case 'tex':
          e.texture = { sampleType: 'float' };
          break;
        case 'texU':
          e.texture = { sampleType: 'unfilterable-float' };
          break;
        case 'stTex16':
          e.storageTexture = { access: 'write-only', format: 'rgba16float' };
          break;
        case 'stTex32':
          e.storageTexture = { access: 'write-only', format: 'r32float' };
          break;
        case 'sampler':
          e.sampler = { type: 'filtering' };
          break;
      }
      entries.push(e);
    });
    return this.device.createBindGroupLayout({ entries, label });
  }

  bind(layout: GPUBindGroupLayout, res: (GPUBindingResource | GPUBuffer | null)[], label: string, sizes?: Record<number, number>): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [];
    res.forEach((r, binding) => {
      if (!r) return;
      if (r instanceof GPUBuffer) {
        const size = sizes?.[binding];
        entries.push({ binding, resource: size ? { buffer: r, size } : { buffer: r } });
      } else entries.push({ binding, resource: r });
    });
    return this.device.createBindGroup({ layout, entries, label });
  }

  async module(code: string, label: string): Promise<GPUShaderModule> {
    const m = this.device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter((x) => x.type === 'error');
    if (errs.length) {
      const lines = code.split('\n');
      const msg = errs
        .map((e) => `${label}:${e.lineNum}:${e.linePos} ${e.message}\n    ${lines[e.lineNum - 1]?.trim() ?? ''}`)
        .join('\n');
      throw new Error('Shader compile error\n' + msg);
    }
    return m;
  }

  async compute(code: string, entry: string, layout: GPUBindGroupLayout, label: string): Promise<GPUComputePipeline> {
    const module = await this.module(code, label);
    this.device.pushErrorScope('validation');
    const p = await this.device.createComputePipelineAsync({
      label,
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module, entryPoint: entry },
    });
    const err = await this.device.popErrorScope();
    if (err) throw new Error(`Pipeline ${label}: ${err.message}`);
    return p;
  }
}

export function texture2D(
  dev: GPUDevice,
  w: number,
  h: number,
  format: GPUTextureFormat,
  label: string,
  usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
): GPUTexture {
  return dev.createTexture({ size: [Math.max(1, w), Math.max(1, h)], format, usage, label });
}
