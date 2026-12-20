# VoxTastic

A fantasy voxel sandbox where every voxel is simulated, rendered with ray tracing and global illumination. It runs entirely on the GPU via **WebGPU** and is built with **Vite + React + TypeScript + Bun**.

Burn down a forest and watch the fire climb the trunks and leave charcoal and ash behind. Pour water and see it find its level. Drop sand into a pile that slides. Meet lava with water and get obsidian and a cloud of steam. Cut through a trunk and the tree topples as one piece, crashes down and comes to rest where it lands.

## Features

### Rendering
- **Hierarchical voxel ray tracing:** one DDA walks three levels: 32³ chunks, 8³ bricks and single voxels. Every brick keeps a 512-bit occupancy mask, so empty voxels are skipped without touching voxel memory. Bricks and chunks made entirely of water are crossed in one step, with their absorption integrated analytically. Every pixel is a real ray, not a rasterised mesh.
- **Fine voxels:** the default *Ultra* detail uses voxels of about 8 cm (27× the voxels of *Classic* 25 cm), and *Extreme* goes to about 6 cm on the smaller worlds. *Fine* (12.5 cm) suits weaker GPUs. The world keeps its physical size, so the same island simply gets more detail.
- **Global illumination with a world-space radiance cache:** each visible voxel face gathers cosine-weighted GI rays into a hashed per-face cache. Secondary hits read the cache, so light bounces build up over frames (infinite-bounce GI). Fire, lava, crystals and spells light the world. There is no light on the player: what you see is lit by the sun, the sky, bounced light and emissive voxels.
- **Per-pixel denoised GI:** each pixel's own GI ray (shaded with the cache where it lands) gives indirect light at pixel resolution: contact shadows, dim crevices, light creeping under overhangs. The samples are accumulated over time along reprojected voxel planes and blurred with an edge-aware à-trous filter that never crosses a face or a depth step. Surfaces the cache hasn't seen yet borrow the pixel's own lighting instead of sky light, so caves and rooms stay dark.
- **Physically based sky:** Nishita single-scattering atmosphere, a sun disk, volumetric-looking clouds with cloud shadows, and a moon and stars at night. Time of day changes the light.
- **Water:** animated normals, Fresnel reflection, refraction, absorption and caustics. Glass and ice refract light, and polished materials give glossy reflections.
- **Volumetrics:** fire, smoke and steam are ray-marched participating media. Spells and projectiles cast coloured point and beam lights.
- **Post-processing:** temporal anti-aliasing with YCoCg variance clipping, physically based bloom (6 levels), auto exposure, AgX tonemapping, a sharpen pass and a vignette.
- **Dynamic resolution:** the render scale adapts to hold your frame rate.
- **Cost-aware shading:** distant pixels reuse the sun visibility already averaged in the GI cache instead of tracing their own shadow ray. Water traces its reflection and refraction rays only where their Fresnel weight is visible. GI lighting is stored at about 17–25 cm resolution whatever the voxel size, while shadows and AO stay per voxel.
- **GPU timings:** on browsers with `timestamp-query`, the F3 overlay shows milliseconds for simulation, tracing, GI denoising and post-processing.

### Simulation (all on the GPU)
- **Cellular automaton:** a Margolus 2×2×2 block automaton runs over *active bricks only*, so a quiet world costs almost nothing.
- **Worlds start at rest:** caves are sealed under a stone roof below the soil, steep sand and ash beds are generated as rock, and the volcano's lava lake sits below its crater rim. Seas and lakes don't drain and slopes don't avalanche, so after the first few seconds of settling the simulation only works where something actually happens.
- **Granular materials:** sand, gravel, dirt, ash and snow fall and slide into piles.
- **Liquids:** water and lava flow, spread and settle, with energy damping so lakes go still. The open sea is a reservoir: water poured onto it merges in instead of spreading over it as a film, and holes in its surface refill.
- **Gases:** smoke and steam rise, drift and dissipate, and steam condenses back into water.
- **Fire:** fire spreads to flammable material, mostly upwards. Leaves smoulder in place for a few seconds before they flare up, trunks burn for about half a minute and char through, leaving charcoal and embers. Grass catches and flowers wilt.
- **Reactions:** lava + water → obsidian/basalt + steam, lava melts sand into glass, frost freezes water to ice, and fire melts snow and ice.
- **Structural integrity:** trees keep a support distance to the ground, so the GPU notices when part of a tree loses its connection to the ground.
- **Rigid bodies:** a loose structure (a felled tree, a branch blasted off, a trunk that burned through) becomes a rigid body. The CPU flood-fills it from a 2-bit readback, lifts its voxels out of the world, and simulates it as one piece: gravity, friction, a little bounce, buoyancy and drag in water. Top-heavy pieces on a narrow foot, like a cut trunk, topple instead of settling back onto their stump. Every frame the GPU stamps it into the voxel grid at its new pose, so it is ray traced and lit like the rest of the world. When it comes to rest on the ground it freezes back into ordinary voxels. Floating logs stay afloat.
- **Debris particles:** up to 262k particles fly ballistically. They live *inside* the voxel grid, so they are ray traced and lit like everything else. They bounce and come to rest as rubble.

### Gameplay
Ten spells (keys `1`–`0`, LMB to cast, RMB for the alternate cast):

| Key | Spell | LMB | RMB |
| --- | ----- | --- | --- |
| 1 | Fireball | exploding fireball that sets things alight | arcane bolt |
| 2 | Thunderstrike | lightning on the target (fuses sand into glass) | – |
| 3 | Meteor | a meteor from the sky | – |
| 4 | Disintegrate | hold: beam that shreds matter into debris | – |
| 5 | Telekinesis | hold: rip matter into a vortex, release to hurl it | drop gently |
| 6 | Tidecall | hold: water torrent | water orb |
| 7 | Earthshaper | hold: sand stream | stone pillar |
| 8 | Magma Surge | hold: lava stream | lava bomb |
| 9 | Frost Nova | frost orb (freezes water, quenches fire) | nova around you |
| 0 | Verdant Growth | seed that grows a tree | regrow the land around you |

Other controls: `WASD` move, `Space` jump/swim/rise, `Shift` sprint, `F` levitate, `Ctrl`/`Z` descend, `Q` blink, `C` Archmage mode (infinite mana), `[`/`]` change the time of day, `R` return to spawn, `F3` stats, `Esc` grimoire (settings, spell list).

All sound is synthesized live with WebAudio. The game ships no audio files.

## Running

```bash
bun install
bun run dev      # http://localhost:5173
bun run build    # type-check + production build into dist/
bun run preview
```

You need a browser with WebGPU: a current Chrome or Edge, Safari on macOS 26 or later, or Firefox with WebGPU enabled. A discrete GPU is recommended for the larger worlds and the *High*/*Ultra* presets.

Testing aids (URL parameters):

- `?autostart&size=small&quality=low` skips the menu; `&seed=N` picks the world and `&detail=1|2|3|4` the voxel size (Classic, Fine, Ultra, Extreme).
- `&nolock` runs without pointer lock.
- `&time=18.5`, `&scale=0.5` and `&s_<setting>=<value>` (e.g. `s_timeSpeed=0`) override settings.
- `&cam=x,y,z,yaw,pitch` places a levitating camera.
- `&dbg=1..5` shows a lighting debug view: direct, indirect, albedo, sun visibility, GI cache.
- `&offscreen` renders to a texture rather than the canvas (for headless capture via `__engine.captureFrame()`); `&noauto` freezes dynamic resolution.
- F3 toggles the stats overlay.

## World sizes and detail

Worlds have a physical size. The *Voxels* option in the menu picks the voxel size, and the menu shows the resulting grid and memory, disabling combinations your GPU can't hold.

| Preset | Size | Classic (25 cm) | Fine (12.5 cm) | Ultra (~8 cm, default) | Extreme (~6 cm) |
| ------ | ---- | --------------- | -------------- | ---------------------- | --------------- |
| Glade | 48 m | 192 × 128 × 192 · 18 MB | 384 × 256 × 384 · 144 MB | 576 × 384 × 576 · 486 MB | 768 × 512 × 768 · 1.1 GB |
| Islet | 64 m | 256 × 128 × 256 · 32 MB | 512 × 256 × 512 · 256 MB | 768 × 384 × 768 · 864 MB | 1024 × 512 × 1024 · 2 GB |
| Isle | 96 m | 384 × 128 × 384 · 72 MB | 768 × 256 × 768 · 576 MB | 1152 × 384 × 1152 · 1.9 GB | – |
| Archipelago | 128 m | 512 × 128 × 512 · 128 MB | 1024 × 256 × 1024 · 1 GB | – | – |
| Realm | 192 m | 768 × 128 × 768 · 288 MB | 1536 × 256 × 1536 · 2.3 GB | – | – |

The larger worlds at fine voxel sizes need a GPU that allows very large storage buffers. The menu reads your GPU's limit and steps down to the finest voxels that fit. The simulation, the GI cache and the particle pool all scale with the voxel size. Giant trees grow only at Classic and Fine detail, because their support paths outgrow the 7-bit support distance at finer voxel sizes.

## Architecture

```
src/
  engine/
    Engine.ts      frame loop, readbacks, spell → GPU plumbing, dynamic resolution
    GpuTimer.ts    optional timestamp-query pass timings
    scale.ts       voxel scale (voxels per 25 cm unit) shared by gameplay code
    World.ts       voxel/brick/particle buffers, worldgen + simulation passes
    Bodies.ts      rigid bodies: detach test, CPU physics, GPU stamping and readbacks
    Renderer.ts    ray tracing, GI cache, GI denoiser, TAA, bloom, exposure, composite
    Player.ts      first-person physics against a 64³ occupancy readback
    Spells.ts      spell book
    Audio.ts       procedural sound
    sky.ts         CPU sun/moon/ambient model matching the shader atmosphere
    materials.ts   material table (physics + optics), uploaded as a uniform
    shaders/
      common.wgsl  voxel layout, frame uniforms, hashes
      trace.wgsl   chunk → brick (bitmask) → voxel DDA with volumetric media
      render.wgsl  primary shading, reflections/refraction, GI cache
      denoise.wgsl per-pixel GI: temporal accumulation + edge-aware à-trous
      post.wgsl    TAA, bloom, exposure, composite, sky LUT
      worldgen.wgsl / trees.wgsl   island generator
      sim.wgsl     active-brick scheduling, Margolus CA, structural support, detach candidates
      bodies.wgsl  rigid-body claim/stamp/unstamp/freeze and 2-bit region readbacks
      particles.wgsl  debris particles and conjured streams
      edits.wgsl   explosions, fills, freezing, ripping, lightning, growth
      projectiles.wgsl  spell projectiles, beams, lights, impact events
  ui/              React HUD and menus in a blocky pixel style: cube-built logo and island
                   diorama, pixelated spell icons, segmented bars
```

Voxels are 32-bit words: 8 bits of material, 8 bits of per-material state (fire life, liquid energy, burn timer), 8 bits of colour variation, 7 bits of structural support and 1 bit that marks a cell owned by a flying particle or a rigid body. A rigid body's stamped voxels reuse the support bits as a tag (which body, and whether the cell held water before). Storage is brick-major, so a brick's 512 voxels are contiguous in memory. That keeps ray traversal and simulation cache-friendly.
