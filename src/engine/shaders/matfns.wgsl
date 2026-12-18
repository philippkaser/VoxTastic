// Material property accessors (require `mats` uniform binding)
fn matKind(m: u32) -> u32 { return mats[m].p1.x; }
fn matRClass(m: u32) -> u32 { return mats[m].p1.y; }
fn matDensity(m: u32) -> f32 { return mats[m].p0.x; }
fn matFlam(m: u32) -> f32 { return mats[m].p0.y; }
fn matBurnInto(m: u32) -> u32 { return mats[m].p1.z; }
fn matDebris(m: u32) -> u32 { return mats[m].p1.w & 0xFFu; }
fn matPlayerSolid(m: u32) -> bool { return ((mats[m].p1.w >> 8u) & 1u) != 0u; }
fn matHardness(m: u32) -> f32 { return f32((mats[m].p1.w >> 16u) & 0xFFu) / 255.0; }

