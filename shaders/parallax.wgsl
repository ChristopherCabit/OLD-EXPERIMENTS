// Parallax rendering in one shader:
//   mode 0: Parallax Occlusion Mapping (raymarched height field, tangent frame
//           built from geometry derivatives -> per-eye correct and head-roll safe)
//   mode 1: Interior Mapping (fake 3D rooms behind flat window panes)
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
  color: vec4<f32>,  // colour A
  color2: vec4<f32>, // colour B
  p0: vec4<f32>,     // mode, pattern, depth, tile
  p1: vec4<f32>,     // steps, rooms, distance, selected
  size: vec4<f32>,
  jig: vec4<f32>,
  axis: vec4<f32>,
  poke: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(0) var<uniform> o: Obj;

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

@vertex
fn vs_parallax(in: VIn) -> VOut {
  var out: VOut;
  let wp = o.model * vec4<f32>(in.pos, 1.0);
  out.world = wp.xyz;
  out.normal = normalize((o.model * vec4<f32>(in.normal, 0.0)).xyz);
  out.uv = in.uv;
  out.local = in.pos;
  out.clip = g.view_proj * wp;
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn parity(x: f32) -> f32 {
  return x - 2.0 * floor(x * 0.5);
}

// Carved frame moulding: beaded reels between raised rails.
fn frame_height(uv: vec2<f32>) -> f32 {
  let f = fract(uv);
  let bead = sqrt(max(0.0, 1.0 - pow((f.x - 0.5) * 2.0, 2.0)));
  let rail = smoothstep(0.12, 0.24, f.y) * smoothstep(0.12, 0.24, 1.0 - f.y);
  let groove = 0.55 + 0.45 * cos((f.y - 0.5) * 6.28318);
  return clamp(0.16 + 0.42 * rail + 0.42 * bead * groove, 0.0, 1.0);
}

fn pattern_height(uv: vec2<f32>, kind: u32) -> f32 {
  switch kind {
    case 0u: { // running bond bricks, 2 x 4 per tile
      var b = uv * vec2<f32>(2.0, 4.0);
      b.x += 0.5 * parity(floor(b.y));
      let f = fract(b);
      // Mortar joints: narrow and steep, so the brick sides are close to
      // vertical and the bricks keep their shape from a grazing angle.
      let edge = smoothstep(0.0, 0.035, f.x) * smoothstep(0.0, 0.035, 1.0 - f.x)
               * smoothstep(0.0, 0.045, f.y) * smoothstep(0.0, 0.045, 1.0 - f.y);
      // Slightly round the brick faces near the joints (worn brick edge).
      let bevel = smoothstep(0.0, 0.10, f.x) * smoothstep(0.0, 0.10, 1.0 - f.x)
                * smoothstep(0.0, 0.12, f.y) * smoothstep(0.0, 0.12, 1.0 - f.y);
      let top = 0.84 + 0.16 * hash21(floor(b));
      return mix(0.08, top * mix(0.86, 1.0, bevel), edge);
    }
    case 1u: { // cobbles
      let b = uv * 4.0;
      let f = fract(b) - 0.5;
      let d = length(f);
      let stone = 1.0 - smoothstep(0.28, 0.47, d);
      return mix(0.10, 0.72 + 0.28 * hash21(floor(b)), stone);
    }
    case 2u: { // liquid ripples
      let h = 0.5 + 0.36 * sin(uv.x * 11.0 + sin(uv.y * 5.0) * 1.6) * cos(uv.y * 9.0);
      return clamp(h, 0.0, 1.0);
    }
    case 3u: { // stone tiles with bevelled edges
      let b = uv * 3.0;
      let f = fract(b);
      let edge = smoothstep(0.0, 0.05, f.x) * smoothstep(0.0, 0.05, 1.0 - f.x)
               * smoothstep(0.0, 0.05, f.y) * smoothstep(0.0, 0.05, 1.0 - f.y);
      let d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
      return mix(0.14, 0.70 + 0.30 * smoothstep(0.0, 0.16, d), edge);
    }
    case 4u: { // hexagon plates
      var b = uv * vec2<f32>(3.0, 3.464);
      b.x += 0.5 * parity(floor(b.y));
      let f = fract(b) - vec2<f32>(0.5, 0.5);
      let d = max(abs(f.x), abs(f.y) * 0.9 + abs(f.x) * 0.55);
      let cell = 1.0 - smoothstep(0.34, 0.46, d);
      return mix(0.14, 0.80 + 0.20 * hash21(floor(b)), cell);
    }
    default: { // wooden planks
      let b = uv * vec2<f32>(4.0, 1.5);
      let f = fract(b);
      let plank = smoothstep(0.0, 0.06, f.x) * smoothstep(0.0, 0.06, 1.0 - f.x);
      let grain = 0.5 + 0.5 * sin(uv.y * 15.0 + hash21(vec2<f32>(floor(b.x), 0.0)) * 6.0);
      return mix(0.15, 0.62 + 0.30 * grain, plank);
    }
  }
  return 0.5;
}

fn pattern_color(uv: vec2<f32>, kind: u32, ca: vec3<f32>, cb: vec3<f32>) -> vec3<f32> {
  let h = clamp(pattern_height(uv, kind), 0.0, 1.0);
  var c = mix(cb, ca, h);
  switch kind {
    case 0u: {
      var b = uv * vec2<f32>(2.0, 4.0);
      b.x += 0.5 * parity(floor(b.y));
      let id = floor(b);
      let t = hash21(id);
      c = mix(c, c * vec3<f32>(0.82 + 0.42 * t, 0.78 + 0.30 * t, 0.76 + 0.26 * t), 0.40);
      let f = fract(b);
      // 1 on the brick face, 0 in the mortar joint (matches pattern_height).
      let face = smoothstep(0.0, 0.035, f.x) * smoothstep(0.0, 0.035, 1.0 - f.x)
               * smoothstep(0.0, 0.045, f.y) * smoothstep(0.0, 0.045, 1.0 - f.y);
      // Worn, slightly lighter edge on each brick face.
      let bevel = smoothstep(0.0, 0.10, f.x) * smoothstep(0.0, 0.10, 1.0 - f.x)
                * smoothstep(0.0, 0.12, f.y) * smoothstep(0.0, 0.12, 1.0 - f.y);
      c *= mix(0.80, 1.05, bevel);
      // Brick face colour (red clay) against a pale mortar joint.
      let mortar_col = vec3<f32>(0.030, 0.028, 0.025);
      c = mix(mortar_col, c, face);
    }
    case 1u: {
      let t = hash21(floor(uv * 4.0));
      c = mix(c, c * (0.78 + 0.5 * t), 0.45);
    }
    case 2u: {
      c = mix(cb, ca, smoothstep(0.12, 0.88, h));
    }
    case 3u: {
      let f = fract(uv * 3.0);
      let grout = smoothstep(0.0, 0.05, f.x) * smoothstep(0.0, 0.05, 1.0 - f.x)
                * smoothstep(0.0, 0.05, f.y) * smoothstep(0.0, 0.05, 1.0 - f.y);
      c = mix(cb * 0.55, c * (0.86 + 0.28 * hash21(floor(uv * 3.0))), grout);
    }
    case 4u: {
      var b = uv * vec2<f32>(3.0, 3.464);
      b.x += 0.5 * parity(floor(b.y));
      c = mix(c, c * (0.76 + 0.52 * hash21(floor(b))), 0.5);
    }
    default: {
      c = mix(cb, c, 0.5 + 0.5 * h);
    }
  }
  return c;
}

@fragment
fn fs_parallax(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  var N = normalize(in.normal);
  if (!front) {
    N = -N;
  }
  // Tangent frame straight from geometry derivatives. Because the eye ray is
  // projected onto world-space tangents, head roll needs no special handling.
  let dp1 = dpdx(in.world);
  let dp2 = dpdy(in.world);
  let duv1 = dpdx(in.uv);
  let duv2 = dpdy(in.uv);
  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let Traw = dp2perp * duv1.x + dp1perp * duv2.x;
  let Braw = dp2perp * duv1.y + dp1perp * duv2.y;
  let lu = max(length(Traw), 1e-5);
  let lv = max(length(Braw), 1e-5);
  let Tn = Traw / lu;
  let Bn = Braw / lv;

  let eye = g.cam_pos.xyz - in.world;
  let vdir = normalize(eye);
  let l = normalize(g.light_dir.xyz);

  let mode = u32(o.p0.x + 0.5);
  let pattern = u32(o.p0.y + 0.5);
  let depth = o.p0.z;
  let tile = max(o.p0.w, 0.01);
  let ca = pow(max(o.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  let cb = pow(max(o.color2.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));

  var albedo = vec3<f32>(0.5);
  var Np = N;
  var ao = 1.0;

  if (mode == 0u) {
    // ================= Surface parallax (POM) =================
    // The ray shift is not clamped hard: at grazing (side) angles the view ray
    // slides across several texels, so the march must be allowed to travel.
    // Step count grows with the shift and a binary search sharpens the hit.
    let uv0 = in.uv * tile;
    let nz = max(dot(eye, N), 0.04);
    var ray_shift = vec2<f32>(dot(eye, Tn), dot(eye, Bn)) / nz * depth;
    let sl = length(ray_shift);
    if (sl > 2.0) {
      ray_shift *= 2.0 / sl;
    }
    let sl_c = min(sl, 2.0);
    let steps = i32(clamp(o.p1.x + sl_c * 22.0, 4.0, 72.0));
    var prev_d = 0.0;
    var prev_pen = -(1.0 - pattern_height(uv0, pattern));
    var hit = false;
    var hit_d = 0.0;
    for (var i = 1; i <= steps; i += 1) {
      let di = f32(i) / f32(steps);
      let uvs = uv0 - ray_shift * di;
      let h = pattern_height(uvs, pattern);
      let pen = di - (1.0 - h);
      if (pen > 0.0) {
        let frac = clamp(-prev_pen / max(pen - prev_pen, 1e-4), 0.0, 1.0);
        // Refine the crossing between the last two samples (4 bisections).
        var lo = prev_d;
        var hi = di;
        var rd = mix(prev_d, di, frac);
        for (var k = 0; k < 4; k += 1) {
          let mid = 0.5 * (lo + hi);
          let hm = pattern_height(uv0 - ray_shift * mid, pattern);
          if (mid - (1.0 - hm) > 0.0) {
            hi = mid;
          } else {
            lo = mid;
          }
          rd = mid;
        }
        hit_d = rd;
        hit = true;
        break;
      }
      prev_d = di;
      prev_pen = pen;
    }
    if (!hit) {
      hit_d = 0.0;
    }
    let fuv = uv0 - ray_shift * hit_d;
    let h0 = pattern_height(fuv, pattern);
    albedo = pattern_color(fuv, pattern, ca, cb);
    let e = 0.02;
    let hx = pattern_height(fuv + vec2<f32>(e, 0.0), pattern) - h0;
    let hy = pattern_height(fuv + vec2<f32>(0.0, e), pattern) - h0;
    let bump = 2.4;
    Np = normalize(N - Tn * hx * bump - Bn * hy * bump);
    ao = mix(0.50, 1.0, clamp(h0, 0.0, 1.0)) * mix(1.0, 0.72, hit_d);
  } else if (mode == 1u) {
    // ================= Interior mapping (rooms behind windows) =================
    let rooms = max(o.p1.y, 0.25);
    let uvs = in.uv * rooms;
    let cell = floor(uvs);
    let f = fract(uvs);
    let wcell = max(0.5 * (lu + lv) / rooms, 1e-4); // world units per window cell
    let ex = dot(eye, Tn) / wcell;
    let ey = dot(eye, Bn) / wcell;
    let ez = max(dot(eye, N) / wcell, 0.04);
    let D = max(depth, 0.05) * 1.4; // room depth in cells

    var sx = 1e6;
    if (ex > 0.0) {
      sx = (1.0 - f.x) * ez / ex;
    } else if (ex < 0.0) {
      sx = f.x * ez / (-ex);
    }
    var sy = 1e6;
    if (ey > 0.0) {
      sy = (1.0 - f.y) * ez / ey;
    } else if (ey < 0.0) {
      sy = f.y * ez / (-ey);
    }
    let sBack = D;
    let sSide = min(sx, sy);
    let onBack = sBack <= sSide;
    let sHit = min(sBack, sSide);
    let hx = clamp(f.x - ex * sHit / ez, 0.0, 1.0);
    let hy = clamp(f.y - ey * sHit / ez, 0.0, 1.0);
    let hcell = hash21(cell + vec2<f32>(13.0, 7.0));

    var room = vec3<f32>(0.0);
    if (onBack) {
      // Back wall: wainscot, sofa, picture, warm lamp.
      var wallc = mix(vec3<f32>(0.30, 0.25, 0.20), vec3<f32>(0.62, 0.55, 0.45), smoothstep(0.0, 1.0, hy));
      wallc *= 0.55 + 0.45 * hcell;
      room = wallc;
      if (hy < 0.34) {
        room = mix(vec3<f32>(0.16, 0.11, 0.08), room, 0.18);
      }
      // sofa / bed block
      if (hx > 0.12 && hx < 0.60 && hy > 0.05 && hy < 0.40) {
        room = vec3<f32>(0.22 + 0.40 * hcell, 0.30 + 0.22 * (1.0 - hcell), 0.42 + 0.28 * hcell) * 0.80;
        room *= 0.82 + 0.18 * step(0.5, fract(hx * 6.0));
      }
      // picture
      if (hx > 0.68 && hx < 0.86 && hy > 0.52 && hy < 0.76) {
        room = mix(room, vec3<f32>(0.72, 0.64, 0.46) * (0.7 + 0.3 * sin(hx * 42.0 + hcell * 9.0)), 0.85);
      }
      // lamp glow, top right
      let ld = distance(vec2<f32>(hx, hy), vec2<f32>(0.87, 0.84));
      room += vec3<f32>(1.0, 0.80, 0.48) * exp(-ld * 24.0) * 1.5;
      room += vec3<f32>(1.0, 0.72, 0.42) * 0.16 * (1.0 - hy);
    } else if (sx < sy) {
      // Side walls
      room = mix(vec3<f32>(0.28, 0.25, 0.22), vec3<f32>(0.46, 0.42, 0.36), 0.35 + 0.4 * hy) * (0.68 + 0.32 * hcell);
      if (hx < 0.5) {
        room *= 0.72;
      }
      room += vec3<f32>(1.0, 0.78, 0.48) * 0.12 * smoothstep(0.5, 1.0, hy);
    } else {
      // Floor or ceiling
      if (hy < 0.5) {
        let planks = 0.82 + 0.18 * step(0.5, fract(hx * 7.0));
        room = vec3<f32>(0.28, 0.18, 0.10) * planks * (0.65 + 0.35 * (1.0 - sHit / D)) * (0.7 + 0.3 * hcell);
        room += vec3<f32>(0.9, 0.68, 0.42) * 0.12;
      } else {
        room = vec3<f32>(0.62, 0.60, 0.56) * (0.55 + 0.25 * hcell);
      }
    }
    // depth darkening
    room *= mix(0.50, 1.0, clamp(1.0 - sHit / D * 0.85, 0.0, 1.0));

    // Window frame + one cross mullion.
    let edge_x = smoothstep(0.0, 0.035, f.x) * smoothstep(0.0, 0.035, 1.0 - f.x);
    let edge_y = smoothstep(0.0, 0.035, f.y) * smoothstep(0.0, 0.035, 1.0 - f.y);
    let frame = 1.0 - edge_x * edge_y;
    let bar = (1.0 - smoothstep(0.0, 0.04, abs(f.x - 0.5))) + (1.0 - smoothstep(0.0, 0.035, abs(f.y - 0.62)));
    let fr = clamp(frame + bar, 0.0, 1.0);
    let frame_col = vec3<f32>(0.06, 0.065, 0.08) * (0.55 + 0.45 * f.y);
    albedo = mix(room, frame_col, fr);

    // Fake glass sheen.
    let refl = pow(1.0 - max(dot(vdir, N), 0.0), 4.0);
    albedo += vec3<f32>(0.20, 0.30, 0.40) * refl * 0.35 * (1.0 - fr);
    Np = N;
    ao = 1.0;
  } else {
    // ================= Carved frame moulding (POM) =================
    // Uses the object's own colours (ca = light wood/brass, cb = deep groove).
    let uv0 = in.uv * tile * 22.0;
    let nz = max(dot(eye, N), 0.04);
    // Same tangent frame as the panel POM. The shift is expressed in moulding
    // units so the beads show real depth from the side too.
    var ray_shift = vec2<f32>(dot(eye, Tn), dot(eye, Bn)) / nz * depth * 22.0 * 0.22;
    let sl = length(ray_shift);
    if (sl > 1.2) {
      ray_shift *= 1.2 / sl;
    }
    let sl_c = min(sl, 1.2);
    let steps = i32(clamp(o.p1.x + sl_c * 26.0, 4.0, 72.0));
    var prev_d = 0.0;
    var prev_pen = -(1.0 - frame_height(uv0));
    var hit_d = 0.0;
    for (var i = 1; i <= steps; i += 1) {
      let di = f32(i) / f32(steps);
      let uvs = uv0 - ray_shift * di;
      let h = frame_height(uvs);
      let pen = di - (1.0 - h);
      if (pen > 0.0) {
        let frac = clamp(-prev_pen / max(pen - prev_pen, 1e-4), 0.0, 1.0);
        var lo = prev_d;
        var hi = di;
        var rd = mix(prev_d, di, frac);
        for (var k = 0; k < 3; k += 1) {
          let mid = 0.5 * (lo + hi);
          let hm = frame_height(uv0 - ray_shift * mid);
          if (mid - (1.0 - hm) > 0.0) {
            hi = mid;
          } else {
            lo = mid;
          }
          rd = mid;
        }
        hit_d = rd;
        break;
      }
      prev_d = di;
      prev_pen = pen;
    }
    let fuv = uv0 - ray_shift * hit_d;
    let h0 = frame_height(fuv);
    albedo = mix(cb, ca, smoothstep(0.18, 0.86, h0)) * (0.82 + 0.22 * h0);
    let e = 0.02;
    let hx = frame_height(fuv + vec2<f32>(e, 0.0)) - h0;
    let hy = frame_height(fuv + vec2<f32>(0.0, e)) - h0;
    Np = normalize(N - Tn * hx * 2.6 - Bn * hy * 2.6);
    ao = mix(0.52, 1.0, h0) * mix(1.0, 0.80, hit_d);
  }

  // Lighting. Panel albedo is authored as final display colour, so it is used
  // directly (no extra gamma) and lit into linear HDR for the post pass.
  let lin_albedo = max(albedo, vec3<f32>(0.0));
  if (g.light_mode.x < 0.5) {
    return vec4<f32>(lin_albedo, 1.0);
  }
  let sh = sun_shadow(in.world, Np);
  let diff = max(dot(Np, l), 0.0) * sh;
  let hemi = mix(0.85, 1.15, Np.y * 0.5 + 0.5);
  var col = lin_albedo * (hemi * g.light_col.a * 1.85 + diff * g.light_dir.w * 0.85) * ao;
  let spec = pow(max(dot(Np, normalize(l + vdir)), 0.0), 40.0) * 0.15 * ao * sh;
  col += vec3<f32>(spec) * g.light_dir.w;
  // Warm point light from the lamp post / pendant lamp.
  let lamp_v = g.lamp_pos.xyz - in.world;
  let lamp_dist = length(lamp_v);
  let lamp_r = max(g.lamp_pos.w, 0.01);
  let lamp_att = clamp(1.0 - lamp_dist / lamp_r, 0.0, 1.0);
  let lamp_ndl = clamp((dot(Np, lamp_v / max(lamp_dist, 0.001)) + 0.25) / 1.25, 0.0, 1.0);
  let lvis = lamp_vis(in.world, Np);
  col += lin_albedo * g.lamp_col.rgb * (lamp_ndl * lvis + 0.16 * (0.30 + 0.70 * lvis)) * lamp_att * lamp_att * g.lamp_col.w * ao;

  // Selection highlight (back faces do not glow)
  let sel = o.p1.w;
  if (front) {
    col += sel * vec3<f32>(0.26, 0.17, 0.03) * (0.35 + 0.65 * pow(1.0 - max(dot(N, vdir), 0.0), 2.0));
  }

  // Fog
  let dist = length(eye);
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
