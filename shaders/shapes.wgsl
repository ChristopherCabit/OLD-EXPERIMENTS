// Shape-path prototype (triangle-free renderer, second slice: tiled). Shader
// cores rasterize analytic shapes (spheres, oriented boxes, room quads)
// straight into the HDR target; the triangle rasterizer does no scene drawing.
// The CPU projects each shape to a screen bound and bins it into 24x24 pixel
// tiles, so a pixel tests only the few shapes that overlap its tile (plus the
// room quads). Light comes from the visible lamp only, with the lamp shadow
// map lookup. Escape hatch for now: Bounce Room only.
struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
  light_dir: vec4<f32>,
  light_col: vec4<f32>,
  fog: vec4<f32>,
  viewport: vec4<f32>,
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>,
  lamp_pos: vec4<f32>,
  lamp_col: vec4<f32>,
  fan_pos: vec4<f32>,
  fan_dir: vec4<f32>,
  light_mode: vec4<f32>,
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

const TILE: f32 = 24.0;

struct Shape {
  pos: vec4<f32>,  // xyz position, w type (0 sphere, 1 box, 2 quad)
  ext: vec4<f32>,  // radius | box half extents | quad half sizes (u, v)
  ax0: vec4<f32>,  // box axis / quad u / unused
  ax1: vec4<f32>,  // box axis / quad v / unused
  ax2: vec4<f32>,  // box axis / quad unit normal / unused
  col: vec4<f32>,  // linear rgb, w emissive flag
};

struct Params {
  info: vec4<f32>, // x tiles_x, y tiles_y, z target width, w target height
};

// Room shell as one inward box: faces +X, -X, +Y, -Y, +Z, -Z.
struct RoomBox {
  c: vec4<f32>, // xyz inner box centre
  h: vec4<f32>, // xyz half extents
  cols: array<vec4<f32>, 6>,
};

@group(1) @binding(0) var<storage, read> shapes: array<Shape>;
@group(1) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var<uniform> params: Params;
@group(1) @binding(3) var<storage, read> tile_off: array<u32>;
@group(1) @binding(4) var<storage, read> tile_items: array<u32>;
@group(1) @binding(5) var<storage, read> room: RoomBox;

fn shadow_vis(world: vec3<f32>, n: vec3<f32>) -> f32 {
  // Works for both shadow maps: the lamp map in small lamp rooms and the sun
  // map in big rooms / the endless meadow.
  if (g.shadow.w < 0.01) {
    return 1.0;
  }
  let wp = world + n * 0.035;
  let sp = g.light_vp * vec4<f32>(wp, 1.0);
  if (sp.w <= 0.0) {
    return 1.0;
  }
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = select(0.0, 1.0, uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z <= 1.0);
  let uv_c = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
  let z = ndc.z - g.shadow.y - 0.0015;
  // One tap per pixel: shadows stay crisp and the compute pass is much
  // lighter on phone GPUs.
  let s1 = textureSampleCompareLevel(shadow_map, shadow_samp, uv_c, z);
  let lit = mix(1.0, s1, inside);
  return mix(1.0, lit, g.shadow.w);
}

// Cheap integer hash (no sin) for the compute shader: much faster on phones.
fn uh(x: u32) -> f32 {
  var v = x;
  v ^= v >> 16u;
  v = v * 0x7feb352du;
  v ^= v >> 15u;
  v = v * 0x846ca68bu;
  v ^= v >> 16u;
  return f32(v & 0xffffu) / 65536.0;
}

fn h11(x: f32) -> f32 {
  return uh(bitcast<u32>(x));
}

fn hcell(x: f32, y: f32) -> f32 {
  let ix = i32(floor(x));
  let iy = i32(floor(y));
  let ux = bitcast<u32>(ix);
  let uy = bitcast<u32>(iy);
  return uh(ux * 0x9e3779b1u ^ uy * 0x85ebca77u);
}

// Smooth 2D value noise for the procedural grass ground.
fn vnoise(x: f32, y: f32) -> f32 {
  let ix = floor(x);
  let iy = floor(y);
  let fx = x - ix;
  let fy = y - iy;
  let ux = fx * fx * (3.0 - 2.0 * fx);
  let uy = fy * fy * (3.0 - 2.0 * fy);
  let a = hcell(ix, iy);
  let b = hcell(ix + 1.0, iy);
  let c = hcell(ix, iy + 1.0);
  let d = hcell(ix + 1.0, iy + 1.0);
  return mix(mix(a, b, ux), mix(c, d, ux), uy);
}

// Grass tuft cutout on a camera-facing quad. `uu` is -1..1 across, `v` 0..1 up.
// Returns (mask, shade).
fn tuft_cut(uu: f32, v: f32, seed: f32) -> vec2<f32> {
  var mask = 0.0;
  var shade = 1.0;
  for (var k = 0; k < 5; k += 1) {
    let kf = f32(k);
    let sk = seed * 91.7 + kf * 7.13;
    let cx = (h11(sk + 0.3) * 2.0 - 1.0) * 0.82;
    let bh = 0.55 + 0.45 * h11(sk + 1.7);
    let bend = (h11(sk + 2.9) * 2.0 - 1.0) * 0.42;
    if (v <= bh) {
      let ts = v / bh;
      let xb = cx + bend * ts * ts;
      let half_w = (0.085 + 0.060 * h11(sk + 4.1)) * (1.0 - 0.85 * ts);
      if (abs(uu - xb) < half_w) {
        mask = 1.0;
        shade = mix(0.50, 1.18, ts);
        break;
      }
    }
  }
  return vec2<f32>(mask, shade);
}

// Leaf cluster cutout: 2 x 2 small leaves with pointed tips.
// `u`, `v` are 0..1 across the quad. Returns (mask, shade).
fn leaf_cut(u: f32, v: f32, seed: f32) -> vec2<f32> {
  let cx = floor(u * 2.0);
  let cy = floor(v * 2.0);
  let dx = (fract(u * 2.0) - 0.5) * 2.0;
  let dy = (fract(v * 2.0) - 0.5) * 2.0;
  let rnd = h11(seed * 53.3 + cx * 5.3 + cy * 9.1);
  let rnd2 = h11(seed * 31.1 + cx * 8.7 + cy * 3.3);
  let ang = (rnd * 2.0 - 1.0) * 1.1;
  let ca = cos(ang);
  let sa = sin(ang);
  let rx = dx * ca - dy * sa;
  let ry = dx * sa + dy * ca;
  let wl = 0.40 + 0.30 * rnd2;
  let ay = abs(ry);
  let val = rx * rx / (wl * wl) + ay * sqrt(ay) * 0.98 + ay * ay * 0.02;
  var mask = 0.0;
  var shade = 1.0;
  if (val < 1.0) {
    mask = 1.0;
    // Lighter along the mid rib, darker at the edge, warm tip.
    let center = 1.0 - smoothstep(0.0, 0.5, abs(rx) / wl);
    shade = mix(0.70, 1.20, center) + 0.15 * rnd2;
  }
  return vec2<f32>(mask, shade);
}

@compute @workgroup_size(8, 8)
fn cs_shapes(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u32(params.info.z) || gid.y >= u32(params.info.w)) {
    return;
  }
  let px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
  let sun_scene = g.light_mode.y < 0.5;
  let bg = select(vec3<f32>(0.010, 0.013, 0.024), g.fog.rgb, sun_scene);
  let vr = g.view_rect;
  // Draw only inside the 3D view rectangle; panel areas keep the clear colour.
  if (px.x < vr.x || px.y < vr.y || px.x >= vr.x + vr.z || px.y >= vr.y + vr.w) {
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(bg, 1.0));
    return;
  }
  let rel = px - vr.xy;
  let tx = min(u32(rel.x / TILE), u32(params.info.x) - 1u);
  let ty = min(u32(rel.y / TILE), u32(params.info.y) - 1u);
  let ti = ty * u32(params.info.x) + tx;
  let start = tile_off[ti];
  let end = tile_off[ti + 1u];

  let vuv = rel / vr.zw;
  let nx = vuv.x * 2.0 - 1.0;
  let ny = 1.0 - vuv.y * 2.0;
  let pn = g.inv_view_proj * vec4<f32>(nx, ny, 0.0, 1.0);
  let pf = g.inv_view_proj * vec4<f32>(nx, ny, 1.0, 1.0);
  let ro = g.cam_pos.xyz;
  let rd = normalize(pf.xyz / pf.w - pn.xyz / pn.w);

  var best = 1e9;
  var hit = false;
  var hp = vec3<f32>(0.0);
  var hn = vec3<f32>(0.0);
  var hcol = vec3<f32>(0.0);
  var hemis = 0.0;
  var hquad = 0.0;

  // Room shell: one analytic box. From inside the ray leaves through the exit
  // face; from outside it enters through the entry face. One slab test per
  // pixel replaces a test against six quads.
  let rhalf = room.h.xyz;
  let ro_r = ro - room.c.xyz;
  var tmin = -1e9;
  var tmax = 1e9;
  var entry_axis = -1;
  var entry_sign = 0.0;
  var exit_axis = -1;
  var exit_sign = 0.0;
  for (var ra = 0; ra < 3; ra += 1) {
    let d = rd[ra];
    if (abs(d) < 1e-6) {
      if (abs(ro_r[ra]) > rhalf[ra]) {
        tmax = -1e9;
      }
    } else {
      let inv = 1.0 / d;
      var t1 = (-rhalf[ra] - ro_r[ra]) * inv;
      var t2 = (rhalf[ra] - ro_r[ra]) * inv;
      var sgn = -1.0;
      if (t1 > t2) {
        let tmp = t1;
        t1 = t2;
        t2 = tmp;
        sgn = 1.0;
      }
      if (t1 > tmin) {
        tmin = t1;
        entry_axis = ra;
        entry_sign = sgn;
      }
      if (t2 < tmax) {
        tmax = t2;
        exit_axis = ra;
        exit_sign = sgn;
      }
    }
  }
  let inside_room = abs(ro_r.x) <= rhalf.x && abs(ro_r.y) <= rhalf.y && abs(ro_r.z) <= rhalf.z;
  var rt = -1.0;
  var r_axis = -1;
  var r_sign = 0.0;
  if (inside_room) {
    if (tmax > 0.02) {
      rt = tmax;
      r_axis = exit_axis;
      r_sign = exit_sign;
    }
  } else if (tmax >= tmin && tmin > 0.02 && entry_axis >= 0) {
    rt = tmin;
    r_axis = entry_axis;
    // Entering face normal points against the ray direction.
    r_sign = -entry_sign;
  }
  if (r_axis >= 0 && rt > 0.02) {
    best = rt;
    hit = true;
    hp = ro + rd * rt;
    hn = vec3<f32>(0.0);
    hn[r_axis] = r_sign;
    let ci = r_axis * 2 + select(1, 0, r_sign > 0.0);
    hcol = room.cols[ci].rgb;
    hemis = 0.0;
  }

  for (var k = start; k < end; k += 1u) {
    let s = shapes[tile_items[k]];
    let kind = s.pos.w;
    if (kind < 0.5) {
      // Sphere
      let r = s.ext.x;
      let oc = ro - s.pos.xyz;
      let b = dot(oc, rd);
      let c = dot(oc, oc) - r * r;
      let h = b * b - c;
      if (h > 0.0) {
        let t = -b - sqrt(h);
        if (t > 0.02 && t < best) {
          best = t;
          hit = true;
          hp = ro + rd * t;
          hn = (hp - s.pos.xyz) / r;
          hcol = s.col.rgb;
          hemis = s.col.w;
        }
      }
    } else if (kind < 1.5) {
      // Oriented box (slab test in box space)
      let a0 = s.ax0.xyz;
      let a1 = s.ax1.xyz;
      let a2 = s.ax2.xyz;
      let rel_b = ro - s.pos.xyz;
      let lo = vec3<f32>(dot(rel_b, a0), dot(rel_b, a1), dot(rel_b, a2));
      let ld = vec3<f32>(dot(rd, a0), dot(rd, a1), dot(rd, a2));
      let he = s.ext.xyz;
      var tmin = 0.02;
      var tmax = 1e9;
      var axis = -1;
      var sgn = 0.0;
      var miss = false;
      for (var ax_i = 0; ax_i < 3; ax_i += 1) {
        let ok = lo[ax_i];
        let dk = ld[ax_i];
        if (abs(dk) < 1e-6) {
          if (abs(ok) > he[ax_i]) {
            miss = true;
          }
        } else {
          var t1 = (-he[ax_i] - ok) / dk;
          var t2 = (he[ax_i] - ok) / dk;
          var sg = -1.0;
          if (t1 > t2) {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
            sg = 1.0;
          }
          if (t1 > tmin) {
            tmin = t1;
            axis = ax_i;
            sgn = sg;
          }
          tmax = min(tmax, t2);
          if (tmin > tmax) {
            miss = true;
          }
        }
      }
      if (!miss && axis >= 0 && tmin < best && tmin > 0.02) {
        best = tmin;
        hit = true;
        hp = ro + rd * tmin;
        var an = a0;
        if (axis == 1) {
          an = a1;
        }
        if (axis == 2) {
          an = a2;
        }
        hn = an * sgn;
        hcol = s.col.rgb;
        hemis = s.col.w;
        hquad = 0.0;
      }
    } else if (kind < 2.5) {
      // Analytic quad (kind 2): leaf clusters (col.w = 3) and grass tufts
      // (col.w = 4) with procedural cutout masks; the cutout decides if the
      // ray hits, so the silhouette is leafy / grassy with no triangles.
      let nq = s.ax2.xyz;
      let denom = dot(rd, nq);
      if (abs(denom) > 1e-5) {
        let tq = dot(s.pos.xyz - ro, nq) / denom;
        if (tq > 0.02 && tq < best) {
          let relq = ro + rd * tq - s.pos.xyz;
          let uu = dot(relq, s.ax0.xyz) / max(s.ext.x, 1e-4);
          let vv = dot(relq, s.ax1.xyz) / max(s.ext.y, 1e-4);
          if (abs(uu) <= 1.0 && abs(vv) <= 1.0) {
            let mode = s.col.w;
            var cut = vec2<f32>(0.0, 1.0);
            if (mode > 3.5) {
              cut = tuft_cut(uu, vv * 0.5 + 0.5, s.ext.z);
            } else if (mode > 2.5) {
              cut = leaf_cut(uu * 0.5 + 0.5, vv * 0.5 + 0.5, s.ext.z);
            } else {
              cut = vec2<f32>(1.0, 1.0);
            }
            if (cut.x > 0.5) {
              best = tq;
              hit = true;
              hp = ro + rd * tq;
              // Face the viewer so quads shade cleanly from every side.
              hn = select(nq, -nq, denom > 0.0);
              hcol = s.col.rgb * cut.y;
              hemis = 0.0;
              hquad = mode;
            }
          }
        }
      }
    }
  }

  var col = bg;
  if (hit) {
    if (hemis > 0.5 && hemis < 1.5) {
      col = hcol * 4.0;
    } else if (sun_scene) {
      // Sun scenes (Forest Room, endless meadow): sun key with the sun shadow
      // map, hemisphere ambient, and distance fog.
      var base_col = hcol;
      if (hemis > 1.5) {
        // Procedural grass ground (far grass beyond the tuft quads): soft
        // clump noise in three octaves plus fine blade speckle, no grid.
        let n1 = vnoise(hp.x * 1.3, hp.z * 1.3);
        let n2 = vnoise(hp.x * 5.7 + 3.1, hp.z * 5.7 - 1.7);
        let n3 = hcell(hp.x * 23.0, hp.z * 23.0);
        let g1 = vec3<f32>(0.016, 0.058, 0.010);
        let g2 = vec3<f32>(0.045, 0.130, 0.024);
        let g3 = vec3<f32>(0.088, 0.220, 0.040);
        var gc = mix(g1, g2, clamp(n1 * 0.5 + n2 * 0.35 + n3 * 0.15, 0.0, 1.0));
        gc = mix(gc, g3, smoothstep(0.55, 0.92, n2 * 0.55 + n3 * 0.45) * 0.55);
        gc *= 0.78 + 0.42 * n3;
        base_col = gc;
      }
      let l = normalize(g.light_dir.xyz);
      let sh = shadow_vis(hp, hn);
      var nl = max(dot(hn, l), 0.0);
      if (hquad > 0.5) {
        // Thin leaves / blades also glow when the sun is behind them.
        nl += 0.38 * max(dot(-hn, l), 0.0);
      }
      let sky = vec3<f32>(0.74, 0.86, 1.10);
      let grd = vec3<f32>(1.00, 0.74, 0.52);
      let hemi = mix(grd, sky, hn.y * 0.5 + 0.5);
      let amb = hemi * g.light_col.a * 0.9;
      col = base_col * (amb + nl * sh * g.light_dir.w);
      let dc = length(g.cam_pos.xyz - hp);
      let fogf = 1.0 - exp(-dc * g.fog.w);
      col = mix(col, g.fog.rgb, clamp(fogf, 0.0, 1.0));
    } else {
      // Warm light from the visible lamp only, with its shadow and a small bounce.
      let lv = g.lamp_pos.xyz - hp;
      let ld = max(length(lv), 0.001);
      let lr = max(g.lamp_pos.w, 0.01);
      let att = clamp(1.0 - ld / lr, 0.0, 1.0);
      let ldir = lv / ld;
      let nl = max(dot(hn, ldir), 0.0);
      let wrap = clamp((dot(hn, ldir) + 0.30) / 1.30, 0.0, 1.0);
      let lvis = shadow_vis(hp, hn);
      let diff = ((nl * 0.45 + wrap * 0.55) * lvis + 0.18 * (0.30 + 0.70 * lvis)) * att * att * g.lamp_col.w;
      col = hcol * g.lamp_col.rgb * diff;
    }
  }
  textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(max(col, vec3<f32>(0.0)), 1.0));
}
