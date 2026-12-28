// Dense GPU foliage: one draw call for a whole forest canopy (100k+ leaves).
// Every leaf is an instance of a small leaf mesh. The vertex shader computes
// the wind at the leaf (room breeze + fan cone), then sways and rustles the
// leaf on its stem, with extra bend toward the tip. The fragment shader uses
// the same procedural leaf surface as the solid pipeline (midrib, side veins,
// backlit translucency, sun shadow, hemisphere ambient, lamp light).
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

// Moving bodies (thrown balls, the jello cube, loose leaves and blades). The
// renderer fills up to 32 spheres every frame; leaves near one are shoved
// aside, so throwing balls through a canopy shakes the leaves.
struct Disturbers {
  grid: vec4<f32>,
  dims: vec4<f32>,
  count: vec4<u32>,
  items: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var<uniform> dist: Disturbers;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct FIn {
  @location(3) anchor: vec4<f32>, // xyz anchor, w scale
  @location(4) rot: vec4<f32>, // base orientation (quat)
  @location(5) color: vec4<f32>,
  @location(6) misc: vec4<f32>, // x phase
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) wind: f32,
};

fn qconj(q: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-q.xyz, q.w);
}

fn qmul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
    a.w * b.w - dot(a.xyz, b.xyz),
  );
}

fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let u = q.xyz;
  let t = 2.0 * cross(u, v);
  return v + q.w * t + cross(u, t);
}

fn qaxis(axis: vec3<f32>, a: f32) -> vec4<f32> {
  let s = sin(a * 0.5);
  return vec4<f32>(axis * s, cos(a * 0.5));
}

// Same wind field as the physics step (breeze + fan cone), so loose physics
// leaves and canopy leaves move in the same air.
fn wind_at(p: vec3<f32>, t: f32) -> vec3<f32> {
  var w = vec3<f32>(
    0.34 + 0.20 * sin(t * 0.45),
    0.05 * sin(t * 0.9 + p.x * 0.2),
    0.14 + 0.14 * cos(t * 0.37),
  );
  let gust = 0.72 + 0.34 * sin(p.x * 0.35 + t * 0.7) * cos(p.z * 0.30 - t * 0.55);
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
      let swirl = 0.24 * sin(along * 1.6 + t * 4.5 + perp.x * 2.0 + perp.z * 2.0);
      let side = cross(fdir, vec3<f32>(0.0, 1.0, 0.0));
      let turb = side * (0.20 * sin(t * 3.1 + along * 2.3 + perp.x))
        + vec3<f32>(0.0, 0.06 * sin(t * 3.7 + along * 1.9 + perp.z), 0.0);
      w += (fdir + turb) * (power * cone * fall * (1.0 + swirl * 0.18));
    }
  }
  return w;
}

// Push from moving bodies: zero outside, grows toward the body centre.
fn body_push(p: vec3<f32>) -> vec3<f32> {
  var push = vec3<f32>(0.0);
  let n = dist.count.x;
  for (var i = 0u; i < n; i += 1u) {
    let it = dist.items[i];
    let v = p - it.xyz;
    let r = it.w;
    let d = length(v);
    if (d < r) {
      let k = 1.0 - d / r;
      let dir = select(v / max(d, 0.001), vec3<f32>(0.0, 1.0, 0.0), d < 0.01);
      push += dir * (k * k);
    }
  }
  return push;
}

// Wind-swayed leaf transform shared by the colour pass and the shadow pass.
struct LeafXform {
  world: vec3<f32>,
  normal: vec3<f32>,
  speed: f32,
};

fn leaf_xform(in: VIn, i: FIn, push: vec3<f32>) -> LeafXform {
  let t = g.cam_pos.w;
  let anchor = i.anchor.xyz;
  let scale = i.anchor.w;
  let q = i.rot;
  let phase = i.misc.x;
  let w = wind_at(anchor, t);
  let speed = length(w);
  // Wind in the leaf's local frame: local Y is the leaf normal, local Z the tip.
  let wl = qrot(qconj(q), w);
  // Gentle stem sway plus fast flutter; stronger wind gives bigger travel.
  let amp = min(0.05 + 0.06 * speed, 0.50);
  let f1 = 2.2 + speed * 0.9;
  let f2 = 1.8 + speed * 0.75;
  let r_amp = 0.34 * amp;
  var rx = amp * (wl.z * 0.5 + 0.75 * sin(t * f1 + phase))
    + r_amp * sin(t * (11.0 + speed * 2.2) + phase * 3.1);
  var rz = amp * (wl.x * 0.5 + 0.75 * cos(t * f2 + phase * 1.7))
    + r_amp * cos(t * (9.0 + speed * 2.0) + phase * 2.3);
  var ry = r_amp * 0.6 * sin(t * (7.5 + speed * 1.6) + phase * 1.3);
  // A passing body swings the leaf away from it.
  let pl = qrot(qconj(q), push);
  rx += pl.z * 1.35 + pl.x * 0.45;
  rz += -pl.x * 1.35 + pl.z * 0.45;
  ry += pl.y * 0.8;
  let anim = qmul(q, qmul(qaxis(vec3<f32>(0.0, 1.0, 0.0), ry), qmul(qaxis(vec3<f32>(1.0, 0.0, 0.0), rx), qaxis(vec3<f32>(0.0, 0.0, 1.0), rz))));
  // Tip bend: the outer half of the leaf flutters more than the stem.
  let bend = amp * 0.55 * sin(t * (9.0 + speed * 1.5) + phase + in.uv.y * 2.4) * in.uv.y;
  let cb = cos(bend);
  let sb = sin(bend);
  let lp = in.pos * scale;
  let bent = vec3<f32>(lp.x, lp.y * cb - lp.z * sb, lp.y * sb + lp.z * cb);
  let ln = vec3<f32>(in.normal.x, in.normal.y * cb - in.normal.z * sb, in.normal.y * sb + in.normal.z * cb);
  var out: LeafXform;
  out.world = anchor + qrot(anim, bent) + push * 0.30;
  out.normal = normalize(qrot(anim, ln));
  out.speed = speed;
  return out;
}

@vertex
fn vs_foliage(in: VIn, i: FIn) -> VOut {
  var out: VOut;
  out.world = i.anchor.xyz;
  out.normal = vec3<f32>(0.0, 1.0, 0.0);
  out.color = i.color;
  out.uv = vec2<f32>(0.0);
  out.wind = 0.0;
  out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
  // View cull: skip the whole leaf animation for leaves clearly outside the view.
  let cp = g.view_proj * vec4<f32>(i.anchor.xyz, 1.0);
  let clip_r = (i.anchor.w * 0.85 + 0.25) * g.view_proj[1][1];
  if (cp.w <= 0.05 || abs(cp.x) > cp.w + clip_r || abs(cp.y) > cp.w + clip_r) {
    return out;
  }
  let x = leaf_xform(in, i, body_push(i.anchor.xyz));
  out.world = x.world;
  out.normal = x.normal;
  out.color = i.color;
  out.uv = in.uv;
  out.wind = x.speed;
  out.clip = g.view_proj * vec4<f32>(x.world, 1.0);
  return out;
}

@vertex
fn vs_shadow_leaf(in: VIn, i: FIn) -> @builtin(position) vec4<f32> {
  let x = leaf_xform(in, i, vec3<f32>(0.0));
  return g.light_vp * vec4<f32>(x.world, 1.0);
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
  if (g.light_mode.z > 0.5) {
    // Endless meadow: one tap keeps leaf fill rate low on phones.
    let s1 = textureSampleCompare(shadow_map, shadow_samp, uv_c, z);
    let lit1 = mix(1.0, s1, inside);
    return mix(1.0, lit1, g.shadow.w);
  }
  let r = g.shadow.x * g.shadow.z * 0.75;
  // 4-tap rotated grid: soft leaf shadow at less than half the cost.
  var sum = 0.0;
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(0.5, 0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(-0.5, 0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(0.5, -0.5) * r, z);
  sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(-0.5, -0.5) * r, z);
  let lit = mix(1.0, sum * 0.25, inside);
  return mix(1.0, lit, g.shadow.w);
}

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
fn fs_foliage(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  var n = normalize(in.normal);
  if (!front) {
    n = -n;
  }
  let v = normalize(g.cam_pos.xyz - in.world);
  let l = normalize(g.light_dir.xyz);
  let base = pow(max(in.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  // Endless meadow fast path: no bump, vein pattern, spec or rim work. The
  // canopy has heavy leaf overdraw on phones, so every fragment counts.
  if (g.light_mode.z > 0.5) {
    let albedo_fast = base * (0.70 + 0.42 * in.uv.y) * mix(1.0, 0.78, abs(in.uv.x - 0.5) * 2.0);
    let sh = sun_shadow(in.world, n);
    let nl = max(dot(n, l), 0.0) + 0.35 * max(dot(-n, l), 0.0);
    let amb = mix(vec3<f32>(0.52, 0.38, 0.26), vec3<f32>(0.38, 0.45, 0.58), n.y * 0.5 + 0.5)
      * g.light_col.a * 0.9;
    var colf = albedo_fast * (amb + nl * sh * g.light_dir.w);
    let distf = length(g.cam_pos.xyz - in.world);
    let fogf = 1.0 - exp(-distf * g.fog.w);
    colf = mix(colf, g.fog.rgb, clamp(fogf, 0.0, 1.0));
    return vec4<f32>(max(colf, vec3<f32>(0.0)), 1.0);
  }
  let albedo = leaf_shade(base, in.uv);
  n = bump_normal(in.world, n, leaf_h(in.uv), 0.025);
  if (g.light_mode.x < 0.5) {
    return vec4<f32>(max(albedo, vec3<f32>(0.0)), 1.0);
  }

  let sh = sun_shadow(in.world, n);
  let nl = max(dot(n, l), 0.0);

  let sky = vec3<f32>(0.74, 0.86, 1.10);
  let ground = vec3<f32>(1.00, 0.74, 0.52);
  let hemi = mix(ground, sky, n.y * 0.5 + 0.5);
  let amb = hemi * g.light_col.a * 0.9;

  let h = normalize(l + v);
  let rough = 0.55;
  let shin = mix(180.0, 12.0, rough);
  let spec = pow(max(dot(n, h), 0.0), shin) * mix(24.0, 10.0, rough) * sh;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);

  var col = albedo * (amb + nl * sh * g.light_dir.w);
  col += vec3<f32>(0.04) * (spec * 0.06 * g.light_dir.w + rim * 0.45);

  // Thin leaf: sunlight glows through when it comes from behind.
  let back = max(dot(-n, l), 0.0) * sh;
  let through = vec3<f32>(0.40, 0.48, 0.10);
  col += albedo * through * (0.28 + 1.35 * back);
  // Soft sky light through the leaf canopy, a little stronger in strong wind.
  col += albedo * vec3<f32>(0.16, 0.20, 0.05) * (0.35 + 0.015 * in.wind);

  // Warm point light from the lamp post.
  let lv = g.lamp_pos.xyz - in.world;
  let ld = length(lv);
  let lr = max(g.lamp_pos.w, 0.01);
  let latt = clamp(1.0 - ld / lr, 0.0, 1.0);
  let lamp_d = max(dot(n, lv / max(ld, 0.001)), 0.0) * latt * latt * g.lamp_col.w;
  col += albedo * g.lamp_col.rgb * lamp_d;

  let dist = length(g.cam_pos.xyz - in.world);
  let fogf = 1.0 - exp(-dist * g.fog.w);
  col = mix(col, g.fog.rgb, clamp(fogf, 0.0, 1.0));

  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
