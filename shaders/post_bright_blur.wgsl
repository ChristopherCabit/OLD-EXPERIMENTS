// Post-processing pass 1: bright extract and separable Gaussian blur (bloom).
// No temporal accumulation: each frame is complete on its own.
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
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;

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

// HDR scene -> quarter-res bright spots (soft threshold, fireflies clamped).
@fragment
fn fs_bright(in: PostOut) -> @location(0) vec4<f32> {
  let t = u.hdr_texel;
  var c = vec3<f32>(0.0);
  c += textureSample(src_tex, src_samp, in.uv + vec2<f32>(-t.x, -t.y)).rgb;
  c += textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, -t.y)).rgb;
  c += textureSample(src_tex, src_samp, in.uv + vec2<f32>(-t.x, t.y)).rgb;
  c += textureSample(src_tex, src_samp, in.uv + vec2<f32>(t.x, t.y)).rgb;
  c *= 0.25;
  let br = max(c.r, max(c.g, c.b));
  let knee = 0.5;
  let soft = clamp(br - u.threshold + knee, 0.0, 2.0 * knee);
  let contrib = max(soft, 0.0);
  let f = contrib * contrib / (4.0 * knee + 1e-4);
  let w = max(f, br - u.threshold) / max(br, 1e-4);
  c = min(c * max(w, 0.0), vec3<f32>(10.0));
  return vec4<f32>(c, 1.0);
}

fn blur_sample(uv: vec2<f32>, dir: vec2<f32>) -> vec4<f32> {
  // 9-tap Gaussian folded into 5 bilinear fetches.
  let t = u.bloom_texel * dir;
  var c = textureSample(src_tex, src_samp, uv).rgb * 0.227027;
  c += textureSample(src_tex, src_samp, uv + t * 1.3846153846).rgb * 0.3162162162;
  c += textureSample(src_tex, src_samp, uv - t * 1.3846153846).rgb * 0.3162162162;
  c += textureSample(src_tex, src_samp, uv + t * 3.2307692308).rgb * 0.0702702703;
  c += textureSample(src_tex, src_samp, uv - t * 3.2307692308).rgb * 0.0702702703;
  return vec4<f32>(c, 1.0);
}

@fragment
fn fs_blur_h(in: PostOut) -> @location(0) vec4<f32> {
  return blur_sample(in.uv, vec2<f32>(1.0, 0.0));
}

@fragment
fn fs_blur_v(in: PostOut) -> @location(0) vec4<f32> {
  return blur_sample(in.uv, vec2<f32>(0.0, 1.0));
}
