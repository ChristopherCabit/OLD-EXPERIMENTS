// Post-processing pass 2: bloom composite, ACES tone mapping and a small
// spatial (edge-directed) anti-alias filter. No TAA and no frame history:
// the result for a pixel depends only on this frame.
struct PostParams {
  exposure: f32,
  bloom_strength: f32,
  threshold: f32,
  vignette: f32,
  bloom_texel: vec2<f32>,
  hdr_texel: vec2<f32>,
  pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: PostParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;

struct PostOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> PostOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let xy = p[i];
  var out: PostOut;
  out.clip = vec4<f32>(xy, 0.0, 1.0);
  out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
  return out;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tone(uv: vec2<f32>) -> vec3<f32> {
  let scene = textureSampleLevel(hdr_tex, lin_samp, uv, 0.0).rgb;
  let glow = textureSampleLevel(bloom_tex, lin_samp, uv, 0.0).rgb;
  var c = (scene + glow * u.bloom_strength) * u.exposure;
  c = aces(c);
  // Gentle saturation lift after tone mapping.
  let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  c = mix(vec3<f32>(l), c, 1.10);
  return max(c, vec3<f32>(0.0));
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_composite(in: PostOut) -> @location(0) vec4<f32> {
  let t = u.hdr_texel;
  var center = tone(in.uv);

  // Spatial anti-aliasing: find the strongest of the 4 neighbour luma edges
  // and blend across the edge direction. Deterministic, zero history.
  let cN = tone(in.uv + vec2<f32>(0.0, -t.y));
  let cS = tone(in.uv + vec2<f32>(0.0, t.y));
  let cE = tone(in.uv + vec2<f32>(t.x, 0.0));
  let cW = tone(in.uv + vec2<f32>(-t.x, 0.0));
  let lC = luma(center);
  let lN = luma(cN);
  let lS = luma(cS);
  let lE = luma(cE);
  let lW = luma(cW);
  let lMin = min(lC, min(min(lN, lS), min(lE, lW)));
  let lMax = max(lC, max(max(lN, lS), max(lE, lW)));
  let contrast = lMax - lMin;
  let threshold = max(0.030, lMax * 0.085);
  if (contrast > threshold) {
    // Edge running horizontally -> blend vertically, and the other way round.
    let hEdge = abs(lN + lS - 2.0 * lC);
    let vEdge = abs(lE + lW - 2.0 * lC);
    if (hEdge > vEdge) {
      center = mix(center, (cN + cS) * 0.5, 0.5);
    } else {
      center = mix(center, (cE + cW) * 0.5, 0.5);
    }
  }

  // Soft vignette.
  let q = in.uv - vec2<f32>(0.5, 0.5);
  let vig = 1.0 - u.vignette * dot(q, q) * 1.15;
  center *= clamp(vig, 0.0, 1.0);

  // The render target is sRGB, so the hardware encodes the linear result.
  return vec4<f32>(clamp(center, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
