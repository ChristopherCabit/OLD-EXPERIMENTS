// Deformable look for rubber balls (mode 0) and jello blocks (mode 1).
// Physics is rigid (Rapier); the soft deformation is a vertex shader driven by
// spring values from impact events and pokes.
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

struct Obj {
  model: mat4x4<f32>,
  color: vec4<f32>,
  color2: vec4<f32>,
  p0: vec4<f32>, // mode (0 ball, 1 jelly), radius, stiffness, hold squeeze
  p1: vec4<f32>, // selected, ...
  size: vec4<f32>, // half extents xyz + radius
  jig: vec4<f32>,  // offset xyz + squash
  axis: vec4<f32>, // squash axis xyz + poke amp
  poke: vec4<f32>, // local poke point xyz + sigma
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(0) var<uniform> o: Obj;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) local: vec3<f32>,
};

fn sun_shadow(world: vec3<f32>, n: vec3<f32>) -> f32 {
  if (g.shadow.w < 0.01) {
    return 1.0;
  }
  let wp = world + n * 0.05;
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

@vertex
fn vs_jelly(in: VIn) -> VOut {
  var out: VOut;
  let radius = max(o.size.w, 0.001);
  let half = o.size.xyz;
  let mode = o.p0.x;
  let squash_total = o.jig.w + o.p0.w;
  let offset = o.jig.xyz;
  let axis = normalize(o.axis.xyz + vec3<f32>(1e-5, 1e-5, 1e-5));
  var p = in.pos;

  if (mode < 0.5) {
    // ---- Rubber ball ----
    // axis = local direction of the impact surface normal (pushes into the ball)
    let along = dot(p, axis) / radius;
    let side = clamp(along, 0.0, 1.0);
    let flat = smoothstep(0.05, 1.0, side) * squash_total * radius;
    p -= axis * flat;
    // keep volume: bulge sideways while flattening
    let perp = p - axis * dot(p, axis);
    p += perp * (squash_total * 0.48);
    // wobble lag (top of the hit side lags more)
    p += offset * radius * (0.35 + 0.65 * side);
  } else {
    // ---- Jello block, anchored at the bottom ----
    let h = max(half.y, 0.001);
    let yn = clamp((p.y + h) / (2.0 * h), 0.0, 1.0);
    let widen = 1.0 + 0.38 * squash_total * yn;
    p.x = p.x * widen;
    p.z = p.z * widen;
    p.y = -h + (p.y + h) * (1.0 - 0.55 * squash_total * yn);
    p += offset * radius * (0.25 + 0.75 * yn) * vec3<f32>(1.0, 0.45, 1.0);
    // idle breathing wobble while active
    let wob = sin(g.cam_pos.w * 5.0 + p.y * 6.0) * 0.006 * (abs(squash_total) + offset.x * 0.0 + 0.0);
    p.x += wob * yn;
  }

  // poke / impact dent towards the inside of the object
  let pa = o.axis.w;
  if (abs(pa) > 0.0005) {
    let d = distance(in.pos, o.poke.xyz);
    let sig = max(o.poke.w, 0.02);
    let dent = exp(-(d * d) / (sig * sig));
    let nrm = normalize(in.normal + vec3<f32>(1e-4, 1e-4, 1e-4));
    p -= nrm * dent * pa * radius;
  }

  let wp = o.model * vec4<f32>(p, 1.0);
  out.world = wp.xyz;
  out.normal = normalize((o.model * vec4<f32>(in.normal, 0.0)).xyz);
  out.uv = in.uv;
  out.local = p;
  out.clip = g.view_proj * wp;
  return out;
}

@fragment
fn fs_jelly(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  var n = normalize(in.normal);
  if (!front) {
    n = -n;
  }
  let v = normalize(g.cam_pos.xyz - in.world);
  let l = normalize(g.light_dir.xyz);
  let albedo = pow(max(o.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  let deep = pow(max(o.color2.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  if (g.light_mode.x < 0.5) {
    return vec4<f32>(max(albedo * 0.85 + deep * 0.15, vec3<f32>(0.0)), 1.0);
  }

  let sh = sun_shadow(in.world, n);
  let diff = max(dot(n, l), 0.0) * sh;
  let hemi = mix(0.30, 0.55, n.y * 0.5 + 0.5);
  let h = normalize(l + v);
  let spec = pow(max(dot(n, h), 0.0), 90.0) * 1.3 * sh;
  let spec2 = pow(max(dot(n, h), 0.0), 18.0) * 0.25 * sh;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  let fres = pow(1.0 - max(dot(n, v), 0.0), 5.0);

  // Warm point light from the lamp post / pendant lamp.
  let lv = g.lamp_pos.xyz - in.world;
  let ld = length(lv);
  let lr = max(g.lamp_pos.w, 0.01);
  let latt = clamp(1.0 - ld / lr, 0.0, 1.0);
  let lamp_att = latt * latt;
  let lvis = lamp_vis(in.world, n);
  // In lamp-only rooms (ambient off) the soft jello terms follow the lamp too.
  let fill = clamp(g.light_col.a / 0.36 + lamp_att * g.lamp_col.w * 0.35 * lvis, 0.0, 1.0);

  var col = albedo * (hemi * g.light_col.a + diff * g.light_dir.w);
  col += deep * 0.35 * (1.0 - diff) * fill;
  col += vec3<f32>(spec + spec2) * g.light_dir.w;
  col += mix(albedo, vec3<f32>(1.0), 0.4) * fres * 0.32 * fill;
  col += albedo * rim * 0.22 * fill;
  // fake translucency: light shining through from behind
  let back = pow(clamp(dot(-l, v), 0.0, 1.0), 2.0);
  col += albedo * back * 0.22 * fill;
  // Soft wrap on the terminator plus a small warm bounce from the lamp itself.
  let lamp_ndl = clamp((dot(n, lv / max(ld, 0.001)) + 0.25) / 1.25, 0.0, 1.0);
  col += albedo * g.lamp_col.rgb * (lamp_ndl * lvis + 0.16 * (0.30 + 0.70 * lvis)) * lamp_att * g.lamp_col.w;

  let sel = o.p1.x;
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
