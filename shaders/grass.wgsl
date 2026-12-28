// Procedural grass field: millions of individual blades from one indexed draw
// call and no per-blade data in memory. The vertex shader derives each blade
// (position, height, width, yaw, lean, colour) from its instance index with
// the same hash as `src/grass.rs`, bends it in the room breeze and the fan
// cone, and parts it around moving bodies (thrown balls, jello, loose leaves)
// sent in the Disturbers uniform. A yanked blade is marked in the `removed`
// bitset and clipped away; it becomes a real physics object in the scene.
struct Disturbers {
  grid: vec4<f32>, // origin_x, origin_z, cell size, blades per cell
  dims: vec4<f32>, // cells_x, cells_z, blade count, 0
  count: vec4<u32>, // x = active items
  items: array<vec4<f32>, 32>, // xyz centre, w radius
};

struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>, // xyz eye, w time
  light_dir: vec4<f32>, // xyz direction to sun, w intensity
  light_col: vec4<f32>, // rgb ambient, w ambient strength
  fog: vec4<f32>,
  viewport: vec4<f32>,
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>,
  lamp_pos: vec4<f32>,
  lamp_col: vec4<f32>,
  fan_pos: vec4<f32>, // xyz position, w power (0 = off)
  fan_dir: vec4<f32>, // xyz direction, w range
  light_mode: vec4<f32>, // x 1 = old shader lighting, 0 = rasterizer light volumes only
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>, // x, y, w, h of the 3D viewport in target pixels
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var<uniform> dist: Disturbers;
@group(1) @binding(0) var<storage, read> removed: array<u32>;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) s: f32,
};

fn hash_u32(x: u32) -> u32 {
  var v = x;
  v ^= v >> 16u;
  v = v * 0x7feb352du;
  v ^= v >> 15u;
  v = v * 0x846ca68bu;
  v ^= v >> 16u;
  return v;
}

fn h01(x: u32) -> f32 {
  return f32(hash_u32(x) >> 8u) / 16777216.0;
}

const TAU = 6.2831853;

// Cheap sine/cosine for wind motion (parabolic approximation, smooth and
// periodic, no trig instructions). Max error about 5%, invisible in sway.
fn fsin(x: f32) -> f32 {
  let y = x - TAU * round(x / TAU);
  return 1.2732395 * y * (1.0 - 0.31830989 * abs(y));
}
fn fcos(x: f32) -> f32 {
  return fsin(x + 1.5707963);
}

// Palette shared with GRASS_COLORS in src/grass.rs.
fn grass_color(t: f32) -> vec3<f32> {
  let i = min(u32(t * 5.999), 5u);
  var c = vec3<f32>(0.11, 0.29, 0.07);
  if (i == 1u) {
    c = vec3<f32>(0.14, 0.35, 0.08);
  } else if (i == 2u) {
    c = vec3<f32>(0.18, 0.41, 0.10);
  } else if (i == 3u) {
    c = vec3<f32>(0.22, 0.47, 0.12);
  } else if (i == 4u) {
    c = vec3<f32>(0.27, 0.52, 0.14);
  } else if (i == 5u) {
    c = vec3<f32>(0.15, 0.36, 0.09);
  }
  return c;
}

// Same wind field as the physics step and the foliage shader. The three
// time-only sines/cosines come precomputed from the CPU in `dist.grid`.
fn wind_at(p: vec3<f32>, t: f32) -> vec3<f32> {
  var w = vec3<f32>(
    0.34 + 0.20 * dist.grid.x,
    0.05 * dist.grid.y * fcos(p.x * 0.2),
    0.14 + 0.14 * dist.grid.z,
  );
  let gust = 0.72 + 0.34 * fsin(p.x * 0.35 + t * 0.7) * fcos(p.z * 0.30 - t * 0.55);
  w *= clamp(gust, 0.3, 1.2);
  let power = g.fan_pos.w;
  if (power > 0.0) {
    let fdir = normalize(g.fan_dir.xyz);
    let range = max(g.fan_dir.w, 0.01);
    let v = p - g.fan_pos.xyz;
    let along = dot(v, fdir);
    if (along > -0.4 && along < range) {
      let perp = v - fdir * along;
      let r = 0.70 + max(along, 0.0) * 0.60;
      let pl = length(perp);
      var cone = clamp(1.0 - pl / r, 0.0, 1.0);
      cone = cone * cone * (3.0 - 2.0 * cone);
      let fall = 1.0 - clamp(along / range, 0.0, 1.0);
      let swirl = 0.24 * fsin(along * 1.6 + t * 4.5 + perp.x * 2.0 + perp.z * 2.0);
      let side = cross(fdir, vec3<f32>(0.0, 1.0, 0.0));
      let turb = side * (0.20 * fsin(t * 3.1 + along * 2.3 + perp.x))
        + vec3<f32>(0.0, 0.06 * fsin(t * 3.7 + along * 1.9 + perp.z), 0.0);
      w += (fdir + turb) * (power * cone * fall * (1.0 + swirl * 0.18));
    }
  }
  return w;
}

// Per-blade static data, built once on the CPU when the grass field changes:
// base position (x, z), then packed height / width / yaw / lean and tone.
// Every blade is still drawn; the shader no longer repeats seven hashes for
// each of the blade's vertices.
struct GInst {
  @location(3) base_xz: vec2<f32>,
  @location(4) pack1: u32,
  @location(5) pack2: u32,
};

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, gi: GInst, @builtin(instance_index) inst: u32) -> VOut {
  let sv = f32(vi);
  let lx = 0.0;
  let lz = 0.10 * sv * sv;
  let p1 = gi.pack1;
  let base = vec3<f32>(gi.base_xz.x, 0.0, gi.base_xz.y);
  let height = 0.07 + 0.26 * f32(p1 & 255u) / 255.0;
  let width = 0.008 + 0.012 * f32((p1 >> 8u) & 255u) / 255.0;
  let yaw = f32((p1 >> 16u) & 255u) / 255.0 * TAU;
  let lean = f32((p1 >> 24u) & 255u) / 255.0 * 2.0 - 1.0;
  let tone = f32(gi.pack2 & 255u) / 255.0;

  var out: VOut;
  out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  out.world = base;
  out.normal = vec3<f32>(0.0, 1.0, 0.0);
  out.color = vec3<f32>(0.0);
  out.s = 0.0;
  let removed_bit = (removed[inst >> 5u] >> (inst & 31u)) & 1u;
  if (removed_bit != 1u) {
    // View cull: a blade is tiny, so test its centre once and skip all the
    // wind work for blades well outside the view rectangle.
    // Margin = largest blade radius projected to clip space (0.45 m).
    let cc = g.view_proj * vec4<f32>(base + vec3<f32>(0.0, 0.16, 0.0), 1.0);
    let cm = 0.45 * g.view_proj[1][1];
    if (cc.w > 0.05 && abs(cc.x) < cc.w + cm && abs(cc.y) < cc.w + cm) {
  let side = vec3<f32>(cos(yaw), 0.0, sin(yaw));
  let face = vec3<f32>(-sin(yaw), 0.0, cos(yaw));

  let t = g.cam_pos.w;
  let w = wind_at(base + vec3<f32>(0.0, height * 0.5, 0.0), t);
  let wlen = length(w.xz);
  let sway = fsin(t * 2.1 + base.x * 1.3 + base.z * 1.1 + yaw * 2.0);
  let wind_push = w * 0.10;
  let flutter = side * (sway * 0.022 * (0.35 + 0.25 * min(wlen, 4.0)));

  // Moving bodies part the grass and flatten it.
  var push = vec3<f32>(0.0);
  var flat = 1.0;
  let n = dist.count.x;
  for (var i = 0u; i < n; i += 1u) {
    let it = dist.items[i];
    let v = vec3<f32>(base.x - it.x, 0.0, base.z - it.z);
    let r = it.w + 0.10;
    let d2 = dot(v.xz, v.xz);
    if (d2 < r * r) {
      let d = sqrt(d2);
      let k = 1.0 - d / r;
      let dir = select(v / max(d, 0.001), vec3<f32>(0.4, 0.0, 0.4), d < 0.003);
      push += dir * (k * k * 0.46);
      flat = min(flat, 1.0 - 0.72 * k);
    }
  }

  let bend = (wind_push + flutter + push) * (sv * sv);
  let pos = base
    + side * (lx * width * (1.0 - 0.55 * sv))
    + vec3<f32>(0.0, sv * height * flat, 0.0)
    + face * ((lz + 0.10 * sv * sv + lean * 0.22 * sv * sv) * height)
    + bend;
  let nrm = normalize(face + (push + wind_push * sv) * 1.5);
  out.clip = g.view_proj * vec4<f32>(pos, 1.0);
  out.world = pos;
  out.normal = nrm;
  out.color = grass_color(tone);
  out.s = sv;
    }
  }
  return out;
}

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
  // 4-tap rotated grid (soft shadow, half the taps of a 3x3 loop).
  let r = g.shadow.x * g.shadow.z * 0.75;
  var sum = 0.0;
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(0.5, 0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(-0.5, 0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(0.5, -0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(-0.5, -0.5) * r, z);
  let lit = mix(1.0, sum * 0.25, inside);
  return mix(1.0, lit, g.shadow.w);
}


// Endless-meadow grass: the same blade data as vs_grass, but every blade is a
// thin tapered triangle (3 vertices) that is a few centimetres
// wide instead of a 1-pixel line, so close grass looks thick and full while
// far grass keeps the same look.
@vertex
fn vs_grass_quad(@builtin(vertex_index) vi: u32, gi: GInst, @builtin(instance_index) inst: u32) -> VOut {
  // One tapered triangle per blade: base-left, base-right, pointed tip.
  let svs = array<f32, 3>(0.0, 0.0, 1.0);
  let sxs = array<f32, 3>(-1.0, 1.0, 0.0);
  let sv = svs[vi];
  let sx = sxs[vi];
  var out: VOut;
  out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  out.world = vec3<f32>(gi.base_xz.x, 0.0, gi.base_xz.y);
  out.normal = vec3<f32>(0.0, 1.0, 0.0);
  out.color = vec3<f32>(0.0);
  out.s = 0.0;
  let removed_bit = (removed[inst >> 5u] >> (inst & 31u)) & 1u;
  if (removed_bit != 1u) {
    let p1 = gi.pack1;
    let base = vec3<f32>(gi.base_xz.x, 0.0, gi.base_xz.y);
    let cc = g.view_proj * vec4<f32>(base + vec3<f32>(0.0, 0.18, 0.0), 1.0);
    let cm = 0.55 * g.view_proj[1][1];
    if (cc.w > 0.05 && abs(cc.x) < cc.w + cm && abs(cc.y) < cc.w + cm) {
      let height = 0.09 + 0.28 * f32(p1 & 255u) / 255.0;
      let bw = 0.022 + 0.030 * f32((p1 >> 8u) & 255u) / 255.0;
      let yaw = f32((p1 >> 16u) & 255u) / 255.0 * TAU;
      let lean = f32((p1 >> 24u) & 255u) / 255.0 * 2.0 - 1.0;
      let tone = f32(gi.pack2 & 255u) / 255.0;
      let side = vec3<f32>(cos(yaw), 0.0, sin(yaw));
      let face = vec3<f32>(-sin(yaw), 0.0, cos(yaw));
      let t = g.cam_pos.w;
      let w = wind_at(base + vec3<f32>(0.0, height * 0.5, 0.0), t);
      let wlen = length(w.xz);
      let sway = fsin(t * 2.1 + base.x * 1.3 + base.z * 1.1 + yaw * 2.0);
      let wind_push = w * 0.10;
      let flutter = side * (sway * 0.022 * (0.35 + 0.25 * min(wlen, 4.0)));
      var push = vec3<f32>(0.0);
      var flat = 1.0;
      let n = dist.count.x;
      for (var i = 0u; i < n; i += 1u) {
        let it = dist.items[i];
        let v = vec3<f32>(base.x - it.x, 0.0, base.z - it.z);
        let r = it.w + 0.10;
        let d2 = dot(v.xz, v.xz);
        if (d2 < r * r) {
          let d = sqrt(d2);
          let k = 1.0 - d / r;
          let dir = select(v / max(d, 0.001), vec3<f32>(0.4, 0.0, 0.4), d < 0.003);
          push += dir * (k * k * 0.46);
          flat = min(flat, 1.0 - 0.72 * k);
        }
      }
      let bend = (wind_push + flutter + push) * (sv * sv);
      let half_w = sx * bw * 0.5 * (1.0 - 0.82 * sv);
      let pos = base
        + side * half_w
        + vec3<f32>(0.0, sv * height * flat, 0.0)
        + face * ((0.12 * sv * sv + lean * 0.22 * sv * sv) * height)
        + bend;
      let nrm = normalize(face + (push + wind_push * sv) * 1.5);
      out.clip = g.view_proj * vec4<f32>(pos, 1.0);
      out.world = pos;
      out.normal = nrm;
      out.color = grass_color(tone);
      out.s = sv;
    }
  }
  return out;
}

fn sun_shadow1(world: vec3<f32>, n: vec3<f32>) -> f32 {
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
  let s = textureSampleCompare(shadow_map, shadow_samp, uv_c, z);
  let lit = mix(1.0, s, inside);
  return mix(1.0, lit, g.shadow.w);
}

@fragment
fn fs_grass(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  var n = normalize(in.normal);
  if (!front) {
    n = -n;
  }
  let v = normalize(g.cam_pos.xyz - in.world);
  let l = normalize(g.light_dir.xyz);
  let base = pow(max(in.color, vec3<f32>(0.0)), vec3<f32>(2.2));
  // Dark roots, bright tips.
  let albedo = base * mix(vec3<f32>(0.42, 0.50, 0.36), vec3<f32>(1.10, 1.14, 0.98), in.s);
  let dist_cam = length(g.cam_pos.xyz - in.world);
  let fogf = 1.0 - exp(-dist_cam * g.fog.w);
  if (g.light_mode.z > 0.5) {
    // Endless meadow fast path: no lamp math, one shadow tap, cheap light.
    let l = normalize(g.light_dir.xyz);
    let sh = sun_shadow1(in.world, n);
    let nl = max(dot(n, l), 0.0) + 0.35 * max(dot(-n, l), 0.0);
    let hemi = mix(vec3<f32>(1.0, 0.74, 0.52), vec3<f32>(0.74, 0.86, 1.10), n.y * 0.5 + 0.5);
    let colf = albedo * (hemi * g.light_col.a * 0.9 + nl * sh * g.light_dir.w);
    let c = mix(colf, g.fog.rgb, clamp(fogf, 0.0, 1.0));
    return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
  }
  if (g.light_mode.x < 0.5) {
    // Raster-only lighting: keep fog so far grass still blends into the haze.
    let c = mix(albedo, g.fog.rgb, clamp(fogf, 0.0, 1.0));
    return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
  }

  var sh = 1.0;
  if (g.light_mode.z > 0.5) {
    sh = sun_shadow1(in.world, n);
  } else {
    sh = sun_shadow(in.world, n);
  }
  let nl = max(dot(n, l), 0.0);
  let sky = vec3<f32>(0.74, 0.86, 1.10);
  let ground = vec3<f32>(1.00, 0.74, 0.52);
  let hemi = mix(ground, sky, n.y * 0.5 + 0.5);
  let amb = hemi * g.light_col.a * 0.9;
  var col = albedo * (amb + nl * sh * g.light_dir.w);

  // Thin blades glow when the sun is behind them.
  let back = max(dot(-n, l), 0.0) * sh;
  col += albedo * vec3<f32>(0.30, 0.42, 0.08) * (0.25 + 1.1 * back);

  // Warm point light from the lamp post.
  let lv = g.lamp_pos.xyz - in.world;
  let ld = length(lv);
  let lr = max(g.lamp_pos.w, 0.01);
  let latt = clamp(1.0 - ld / lr, 0.0, 1.0);
  let lamp_d = max(dot(n, lv / max(ld, 0.001)), 0.0) * latt * latt * g.lamp_col.w;
  col += albedo * g.lamp_col.rgb * lamp_d;

  col = mix(col, g.fog.rgb, clamp(fogf, 0.0, 1.0));

  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
