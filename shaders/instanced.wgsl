// Instanced solid rendering: one draw call for many rigid objects that share
// one mesh. Per-instance data arrives as instance-step vertex attributes, so
// no per-object bind group or uniform buffer is needed. Same look as solid.wgsl
// (procedural surface kit, sun shadow, hemisphere ambient, linear HDR output).
struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
  light_dir: vec4<f32>,
  light_col: vec4<f32>,
  fog: vec4<f32>,
  viewport: vec4<f32>,
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>, // x texel size, y depth bias, z radius, w strength
  lamp_pos: vec4<f32>, // xyz position, w radius (0 = off)
  lamp_col: vec4<f32>, // rgb colour, w intensity
  fan_pos: vec4<f32>, // xyz position, w power (0 = off)
  fan_dir: vec4<f32>, // xyz direction, w range
  light_mode: vec4<f32>, // x 1 = old shader lighting, 0 = rasterizer light volumes only
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>, // x, y, w, h of the 3D viewport in target pixels
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct IIn {
  @location(3) m0: vec4<f32>,
  @location(4) m1: vec4<f32>,
  @location(5) m2: vec4<f32>,
  @location(6) m3: vec4<f32>,
  @location(7) color: vec4<f32>,
  @location(8) color2: vec4<f32>,
  @location(9) p0: vec4<f32>, // roughness, metallic, selected, pattern id
  @location(10) size: vec4<f32>,
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) local: vec3<f32>,
  @location(3) color: vec4<f32>,
  @location(4) color2: vec4<f32>,
  @location(5) p0: vec4<f32>,
  @location(6) size: vec4<f32>,
  @location(7) uv: vec2<f32>,
};

@vertex
fn vs_inst(in: VIn, i: IIn) -> VOut {
  let model = mat4x4<f32>(i.m0, i.m1, i.m2, i.m3);
  var out: VOut;
  let wp = model * vec4<f32>(in.pos, 1.0);
  out.world = wp.xyz;
  out.normal = normalize((model * vec4<f32>(in.normal, 0.0)).xyz);
  out.local = in.pos;
  out.color = i.color;
  out.color2 = i.color2;
  out.p0 = i.p0;
  out.size = i.size;
  out.uv = in.uv;
  out.clip = g.view_proj * wp;
  return out;
}

// Depth-only shadow caster: same instance layout, no colour output.
@vertex
fn vs_shadow_inst(in: VIn, i: IIn) -> @builtin(position) vec4<f32> {
  let model = mat4x4<f32>(i.m0, i.m1, i.m2, i.m3);
  return g.light_vp * model * vec4<f32>(in.pos, 1.0);
}

// 3x3 PCF sun shadow. Returns 1.0 when lit, lower in shadow.
fn sun_shadow(world: vec3<f32>, n: vec3<f32>) -> f32 {
  if (g.shadow.w < 0.01) {
    return 1.0;
  }
  let wp = world + n * 0.045;
  let sp = g.light_vp * vec4<f32>(wp, 1.0);
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = select(0.0, 1.0, uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z <= 1.0);
  let uv_c = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
  let z = ndc.z - g.shadow.y;
  let r = g.shadow.x * g.shadow.z;
  var sum = 0.0;
  for (var y = -1; y <= 1; y += 1) {
    for (var x = -1; x <= 1; x += 1) {
      sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(f32(x), f32(y)) * r, z);
    }
  }
  let lit = mix(1.0, sum / 9.0, inside);
  return mix(1.0, lit, g.shadow.w);
}

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(127.1, 311.7));
  q += dot(q, q + 34.5);
  return fract(q.x * q.y);
}

fn plaster(base: vec3<f32>, wp: vec3<f32>) -> vec3<f32> {
  let m = 0.985 + 0.015 * sin(wp.x * 4.0 + sin(wp.y * 5.0) * 1.5) * cos(wp.z * 3.5 + wp.y * 2.0);
  let trowel = 0.995 + 0.005 * sin(wp.x * 7.0 + wp.z * 5.0 + sin(wp.y * 4.0) * 1.5);
  let fine = 0.99 + 0.01 * hash21(floor(wp.xz * 30.0 + wp.y * 20.0));
  // Soft, smooth cloudiness: no blocky patches on big walls.
  let cloud = 0.93 + 0.07 * sin(wp.x * 0.85 + sin(wp.y * 1.1 + wp.z * 0.4) * 1.7) * cos(wp.z * 0.95 + wp.y * 0.6 + sin(wp.x * 0.5) * 1.2);
  return base * m * trowel * fine * cloud;
}

fn plaster_h(wp: vec3<f32>) -> f32 {
  return 0.5 + 0.5 * sin(wp.x * 9.0 + wp.z * 6.0 + sin(wp.y * 5.0) * 2.0);
}

fn wood(base: vec3<f32>, wp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  var u = wp.x;
  var v = wp.z;
  if (abs(n.y) < 0.5) {
    if (abs(n.z) > abs(n.x)) {
      u = wp.x;
    } else {
      u = wp.z;
    }
    v = wp.y;
  }
  let pu = u * 6.5;
  let row = floor(pu);
  let off = hash21(vec2<f32>(row, 3.7));
  let pv = v * 0.7 + off * 9.0;
  let col = floor(pv);
  let fu = fract(pu);
  let fv = fract(pv);
  let seam = smoothstep(0.0, 0.05, fu) * smoothstep(0.0, 0.05, 1.0 - fu)
           * smoothstep(0.0, 0.015, fv) * smoothstep(0.0, 0.015, 1.0 - fv);
  let tint = 0.82 + 0.28 * hash21(vec2<f32>(row, col));
  let grain = 0.93 + 0.07 * sin(v * 46.0 + fu * 8.0 + tint * 37.0 + sin(v * 6.0 + row * 1.7) * 1.6);
  let knot = 1.0 - 0.22 * smoothstep(0.72, 1.0, sin(pu * 3.1 + pv * 1.7 + row * 2.3) * 0.5 + 0.5)
                 * smoothstep(0.55, 0.9, hash21(vec2<f32>(row * 3.0, col)));
  return base * tint * grain * knot * mix(0.42, 1.0, seam);
}

fn wood_h(wp: vec3<f32>, n: vec3<f32>) -> f32 {
  var u = wp.x;
  var v = wp.z;
  if (abs(n.y) < 0.5) {
    if (abs(n.z) > abs(n.x)) {
      u = wp.x;
    } else {
      u = wp.z;
    }
    v = wp.y;
  }
  let pu = u * 6.5;
  let row = floor(pu);
  let off = hash21(vec2<f32>(row, 3.7));
  let pv = v * 0.7 + off * 9.0;
  let fu = fract(pu);
  let fv = fract(pv);
  let seam = smoothstep(0.0, 0.05, fu) * smoothstep(0.0, 0.05, 1.0 - fu)
           * smoothstep(0.0, 0.015, fv) * smoothstep(0.0, 0.015, 1.0 - fv);
  let grain = 0.5 + 0.5 * sin(v * 46.0 + fu * 8.0 + row * 3.0);
  return seam * 0.75 + grain * 0.25;
}

fn rug(base: vec3<f32>, accent: vec3<f32>, local: vec3<f32>, size: vec3<f32>) -> vec3<f32> {
  let p = local.xz / max(size.xz * 2.0, vec2<f32>(0.001));
  let b = max(abs(p.x), abs(p.y));
  var c = base;
  let field = 1.0 - smoothstep(0.325, 0.34, b);
  let d = abs(fract((p.x + p.y) * 5.0) - 0.5) + abs(fract((p.x - p.y) * 5.0) - 0.5);
  let dia = (1.0 - smoothstep(0.17, 0.23, d)) * field;
  c = mix(c, accent, dia * 0.6);
  let band = smoothstep(0.405, 0.415, b) * (1.0 - smoothstep(0.462, 0.472, b));
  c = mix(c, accent, band * 0.85);
  let rim = smoothstep(0.482, 0.492, b);
  c = mix(c, accent * 0.6, rim);
  let weave = 0.94 + 0.06 * sin(local.x * 310.0) * sin(local.z * 310.0);
  return c * weave;
}

fn brushed(base: vec3<f32>, wp: vec3<f32>) -> vec3<f32> {
  let s = 0.90 + 0.10 * sin(wp.y * 85.0 + wp.x * 40.0) * sin(wp.z * 60.0 + wp.y * 25.0);
  return base * s;
}

fn brushed_h(wp: vec3<f32>) -> f32 {
  return 0.5 + 0.5 * sin(wp.y * 85.0 + wp.x * 40.0) * sin(wp.z * 60.0 + wp.y * 25.0);
}

// Tree bark: deep vertical ridges with a furrow pattern and moss near the base.
fn bark(base: vec3<f32>, uv: vec2<f32>, wp: vec3<f32>) -> vec3<f32> {
  let u = uv.x * 6.2831853;
  let ridge = 0.5 + 0.5 * sin(u * 8.0 + sin(uv.y * 3.0 + u) * 0.8 + sin(u * 2.0 + uv.y * 2.0) * 1.2);
  let furrow = smoothstep(0.22, 0.78, ridge);
  let fine = 0.93 + 0.07 * sin(u * 23.0 + uv.y * 40.0);
  let moss = smoothstep(0.55, 0.0, wp.y) * (0.5 + 0.5 * sin(u * 4.0 + wp.x * 3.0));
  var c = base * mix(0.64, 1.06, furrow) * fine;
  c = mix(c, vec3<f32>(0.10, 0.20, 0.06), moss * 0.35);
  return c;
}

fn bark_h(uv: vec2<f32>) -> f32 {
  let u = uv.x * 6.2831853;
  return 0.5 + 0.5 * sin(u * 8.0 + sin(uv.y * 3.0 + u) * 0.8 + sin(u * 2.0 + uv.y * 2.0) * 1.2);
}

// Painted metal: soft sheen, fine scratches, grime patches and worn edges.
fn painted_metal(base: vec3<f32>, wp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let s = 0.92 + 0.08 * sin(wp.y * 70.0 + wp.x * 35.0) * sin(wp.z * 55.0 + wp.y * 20.0);
  let scratch = 1.0 - 0.10 * smoothstep(0.90, 1.0, sin(wp.x * 70.0 + wp.y * 25.0 + wp.z * 50.0) * 0.5 + 0.5);
  let grime = 0.90 + 0.10 * hash21(floor(wp.xz * 10.0 + wp.y * 7.0));
  let wear = smoothstep(0.55, 0.95, hash21(floor(wp.xz * 3.0 + wp.y * 2.0)) + 0.2 * sin(wp.y * 4.0 + wp.x * 3.0));
  var c = base * s * scratch * grime;
  c = mix(c, vec3<f32>(0.22, 0.22, 0.24), wear * 0.25 * (1.0 - abs(n.y)));
  return c;
}

fn painted_metal_h(wp: vec3<f32>) -> f32 {
  return 0.5 + 0.35 * sin(wp.y * 40.0 + wp.x * 20.0) * sin(wp.z * 32.0 + wp.y * 12.0)
       + 0.15 * sin(wp.x * 70.0 + wp.y * 25.0 + wp.z * 50.0);
}

// Mossy rock: layered stone noise with green moss on upward faces.
fn rock(base: vec3<f32>, wp: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let n1 = sin(wp.x * 9.0 + sin(wp.y * 7.0) * 2.0) * cos(wp.z * 8.0 + wp.y * 5.0);
  let n2 = sin(wp.x * 27.0 + wp.z * 23.0 + wp.y * 19.0);
  let speck = hash21(floor(wp.xz * 60.0 + wp.y * 40.0));
  var c = base * (0.82 + 0.14 * n1 + 0.06 * n2) * (0.90 + 0.10 * speck);
  let moss = smoothstep(0.30, 0.85, n.y) * (0.5 + 0.5 * sin(wp.x * 6.0 + wp.z * 5.0));
  c = mix(c, vec3<f32>(0.10, 0.22, 0.07), moss * 0.55);
  return c;
}

fn rock_h(wp: vec3<f32>) -> f32 {
  return 0.5 + 0.3 * sin(wp.x * 9.0 + sin(wp.y * 7.0) * 2.0) * cos(wp.z * 8.0 + wp.y * 5.0)
       + 0.2 * sin(wp.x * 27.0 + wp.z * 23.0 + wp.y * 19.0);
}

// Grass ground: soft patches, clumps, blade streaks, fine grain and soil spots.
fn grass(base: vec3<f32>, wp: vec3<f32>) -> vec3<f32> {
  let p = wp.xz;
  let patches = 0.84 + 0.20 * sin(p.x * 0.7 + sin(p.y * 0.6) * 2.0) * cos(p.y * 0.65 + p.x * 0.25);
  let clumps = 0.86 + 0.14 * sin(p.x * 3.1 + p.y * 1.7) * sin(p.y * 2.9 - p.x * 1.3);
  let blades = 0.95 + 0.05 * sin(p.x * 26.0 + sin(p.y * 6.0) * 3.0) * sin(p.y * 30.0 + p.x * 5.0);
  let fine = 0.97 + 0.03 * hash21(floor(p * 35.0));
  let soil = smoothstep(0.70, 0.94, sin(p.x * 1.3 + p.y * 0.9) * 0.5 + 0.5) * 0.25;
  var c = base * patches * clumps * blades * fine;
  c = mix(c, vec3<f32>(0.10, 0.075, 0.04), soil * 0.35);
  return c;
}

fn grass_h(wp: vec3<f32>) -> f32 {
  let p = wp.xz;
  return 0.5 + 0.5 * sin(p.x * 38.0 + sin(p.y * 8.0) * 3.0) * sin(p.y * 44.0 + p.x * 6.0);
}

// Leaf: midrib along u = 0.5, side veins angled toward the tip, darker rim,
// darker stem and a slightly warmer tip.
fn leaf_shade(base: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
  let ax = abs(uv.x - 0.5) * 2.0;
  let rib = 1.0 - smoothstep(0.0, 0.09, ax);
  let vv = uv.y * 8.0 + ax * 3.5;
  let vein = 1.0 - smoothstep(0.0, 0.14, abs(fract(vv + 0.5) - 0.5));
  let stem_dark = 0.62 + 0.38 * smoothstep(0.0, 0.6, uv.y);
  let tip_warm = smoothstep(0.55, 1.0, uv.y);
  var c = base * stem_dark;
  c = mix(c, c * vec3<f32>(1.35, 1.28, 0.80), clamp(rib * 0.6 + vein * 0.28, 0.0, 1.0));
  c = mix(c, c * vec3<f32>(1.18, 1.12, 0.72), tip_warm * 0.35);
  c *= mix(1.0, 0.62, smoothstep(0.84, 1.0, ax));
  return c;
}

fn leaf_h(uv: vec2<f32>) -> f32 {
  let ax = abs(uv.x - 0.5) * 2.0;
  let rib = 1.0 - smoothstep(0.0, 0.09, ax);
  let vv = uv.y * 8.0 + ax * 3.5;
  let vein = 1.0 - smoothstep(0.0, 0.14, abs(fract(vv + 0.5) - 0.5));
  return 0.5 + 0.35 * rib + 0.15 * vein;
}

// Bump mapping on unparametrised surfaces: perturb the normal from the
// screen-space derivatives of a procedural height value.
fn bump_normal(world: vec3<f32>, n: vec3<f32>, h: f32, strength: f32) -> vec3<f32> {
  let dpx = dpdx(world);
  let dpy = dpdy(world);
  let dhx = dpdx(h);
  let dhy = dpdy(h);
  let r1 = cross(dpy, n);
  let r2 = cross(n, dpx);
  let det = dot(dpx, r1);
  let grad = sign(det) * (dhx * r1 + dhy * r2);
  return normalize(abs(det) * n - strength * grad);
}

@fragment
fn fs_inst(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  var n = normalize(in.normal);
  if (!front) {
    n = -n;
  }
  let v = normalize(g.cam_pos.xyz - in.world);
  let l = normalize(g.light_dir.xyz);
  let base = pow(max(in.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  let accent = pow(max(in.color2.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  let pat = in.p0.w;

  if (pat > 4.5 && pat < 5.5) {
    return vec4<f32>(base * 5.0, 1.0);
  }

  var albedo = base;
  var bump_h = 0.0;
  var bump_k = 0.0;
  if (pat > 10.5 && pat < 11.5) {
    albedo = rock(albedo, in.world, n);
    bump_h = rock_h(in.world);
    bump_k = 0.06;
  } else if (pat > 9.5 && pat < 10.5) {
    albedo = painted_metal(albedo, in.world, n);
    bump_h = painted_metal_h(in.world);
    bump_k = 0.015;
  } else if (pat > 8.5 && pat < 9.5) {
    albedo = bark(albedo, in.uv, in.world);
    bump_h = bark_h(in.uv);
    bump_k = 0.04;
  } else if (pat > 6.5 && pat < 7.5) {
    albedo = grass(albedo, in.world);
    bump_h = grass_h(in.world);
    bump_k = 0.0;
  } else if (pat > 5.5 && pat < 6.5) {
    albedo = leaf_shade(albedo, in.uv);
    bump_h = leaf_h(in.uv);
    bump_k = 0.025;
  } else if (pat > 3.5 && pat < 4.5) {
    albedo = brushed(albedo, in.world);
    bump_h = brushed_h(in.world);
    bump_k = 0.015;
  } else if (pat > 2.5 && pat < 3.5) {
    albedo = rug(albedo, accent, in.local, in.size.xyz);
  } else if (pat > 1.5 && pat < 2.5) {
    albedo = wood(albedo, in.world, n);
    bump_h = wood_h(in.world, n);
    bump_k = 0.03;
  } else if (pat > 0.5 && pat < 1.5) {
    albedo = plaster(albedo, in.world);
    bump_h = plaster_h(in.world);
    bump_k = 0.0;
  }
  if (bump_k > 0.0) {
    n = bump_normal(in.world, n, bump_h, bump_k);
  }

  // Rasterizer lighting mode: bare material colour only. All light comes from
  // the additive rasterizer light volumes; the old lighting below is skipped.
  if (g.light_mode.x < 0.5) {
    return vec4<f32>(max(albedo + vec3<f32>(0.30, 0.20, 0.05) * in.p0.z * 0.25, vec3<f32>(0.0)), 1.0);
  }

  let rough = clamp(in.p0.x, 0.05, 1.0);
  let metal = clamp(in.p0.y, 0.0, 1.0);
  let sh = sun_shadow(in.world, n);

  let nl = max(dot(n, l), 0.0);
  let diff = nl * sh;

  let sky = vec3<f32>(0.74, 0.86, 1.10);
  let ground = vec3<f32>(1.00, 0.74, 0.52);
  let hemi = mix(ground, sky, n.y * 0.5 + 0.5);
  let amb = hemi * g.light_col.a * 0.9;

  let h = normalize(l + v);
  let shin = mix(180.0, 12.0, rough);
  let spec = pow(max(dot(n, h), 0.0), shin) * mix(24.0, 10.0, rough) * sh;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  let f0 = mix(vec3<f32>(0.04), albedo, metal);

  var col = albedo * (1.0 - metal) * (amb + diff * g.light_dir.w);
  col += f0 * (spec * 0.06 * g.light_dir.w + rim * 0.45);

  // Warm point light from the lamp post / pendant lamp.
  let lv = g.lamp_pos.xyz - in.world;
  let ld = length(lv);
  let lr = max(g.lamp_pos.w, 0.01);
  let latt = clamp(1.0 - ld / lr, 0.0, 1.0);
  // Soft wrap on the terminator plus a small warm bounce from the lamp itself:
  // all light still comes from the lamp, but sides turned away stay dim, not black.
  let lamp_ndl = clamp((dot(n, lv / max(ld, 0.001)) + 0.25) / 1.25, 0.0, 1.0);
  let lvis = lamp_vis(in.world, n);
  col += albedo * (1.0 - metal) * g.lamp_col.rgb * (lamp_ndl * lvis + 0.16 * (0.30 + 0.70 * lvis)) * (latt * latt) * g.lamp_col.w;
  // Leaves are thin: a little light passes through them.
  if (pat > 5.5 && pat < 6.5) {
    col += albedo * vec3<f32>(0.16, 0.20, 0.05) * (0.6 + 0.4 * g.lamp_col.w * 0.4);
  }

  let sel = in.p0.z;
  col += sel * (vec3<f32>(0.30, 0.20, 0.05) * rim + vec3<f32>(0.04, 0.03, 0.01));

  let dist = length(g.cam_pos.xyz - in.world);
  let fogf = 1.0 - exp(-dist * g.fog.w);
  col = mix(col, g.fog.rgb, clamp(fogf, 0.0, 1.0));

  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// Lamp shadow lookup for small lamp rooms (the shadow map is rendered from the
// visible lamp there). Returns 1.0 in sun-shadow scenes (no lamp shadows yet).
fn lamp_vis(world: vec3<f32>, n: vec3<f32>) -> f32 {
  if (g.light_mode.y < 0.5 || g.shadow.w < 0.01) {
    return 1.0;
  }
  let wp = world + n * 0.035;
  let sp = g.light_vp * vec4<f32>(wp, 1.0);
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = select(0.0, 1.0, uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z <= 1.0 && sp.w > 0.0);
  let uv_c = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
  let z = ndc.z - g.shadow.y - 0.0015;
  let r = g.shadow.x * g.shadow.z;
  var sum = 0.0;
  for (var y = -1; y <= 1; y += 1) {
    for (var x = -1; x <= 1; x += 1) {
      sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(f32(x), f32(y)) * r, z);
    }
  }
  let lit = mix(1.0, sum / 9.0, inside);
  return mix(1.0, lit, g.shadow.w);
}
