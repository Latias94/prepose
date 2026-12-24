// pclip v0.1. Input clips have passed ClipView::parse. All wire offsets are
// relative to a clip header, including those inside segment descriptors.
struct Transform {
    translation: vec3f,
    _pad0: f32,
    rotation: vec4f,
    scale: vec3f,
    _pad1: f32,
}

struct GpuDecodeInstance {
    clip_word_offset: u32,
    rest_pose_offset: u32,
    out_pose_offset: u32,
    frame: u32,
    fraction_u16: u32,
    joint_count: u32,
}

@group(0) @binding(0) var<storage, read> clip_words: array<u32>;
@group(0) @binding(1) var<storage, read> instances: array<GpuDecodeInstance>;
@group(0) @binding(2) var<storage, read> rest_poses: array<Transform>;
@group(0) @binding(3) var<storage, read_write> out_poses: array<Transform>;

const R = 0u;
const T = 1u;
const S = 2u;
const WIDTH_SEG_CONST = 0u;
const WIDTH_QUAT_F32 = 30u;
const WIDTH_RAW = 31u;
const IDENTITY = vec4f(0.0, 0.0, 0.0, 1.0);

fn byte_at(base: u32, index: u32) -> u32 {
    return (clip_words[base + index / 4u] >> (8u * (index & 3u))) & 255u;
}

fn float_at(word: u32) -> f32 {
    return bitcast<f32>(clip_words[word]);
}

// Width 1..32. Never load a guard word or shift a u32 by 32.
fn read_lsb_bits(base: u32, bit: u32, width: u32) -> u32 {
    let index = base + bit / 32u;
    let shift = bit & 31u;
    var value = clip_words[index] >> shift;
    if shift + width > 32u {
        value |= clip_words[index + 1u] << (32u - shift);
    }
    return value & (0xffffffffu >> (32u - width));
}

struct Endpoint {
    desc: u32,
    rank: u32,
}

struct Interval {
    left: Endpoint,
    right: Endpoint,
    alpha: f32,
}

fn resolve(p: GpuDecodeInstance) -> Interval {
    let base = p.clip_word_offset;
    let wrap = (clip_words[base + 3u] & 1u) != 0u;
    let n = clip_words[base + 6u];
    let frame = select(min(p.frame, n - 1u), p.frame % n, wrap);
    let shift = clip_words[base + 10u] & 255u;
    let seg = frame >> shift;
    let local = frame & ((1u << shift) - 1u);
    let directory = base + clip_words[base + 22u];
    let desc = directory + 8u * seg;
    let mask = clip_words[desc + 1u];
    let left = mask & (0xffffffffu >> (31u - local));
    let right = mask ^ left;
    let f0 = firstLeadingBit(left);
    let a = Endpoint(desc, countOneBits(left) - 1u);
    var b: Endpoint;
    var span = 1u;
    if right != 0u {
        b = Endpoint(desc, a.rank + 1u);
        span = firstTrailingBit(right) - f0;
    } else if n == 1u || (!wrap && frame == n - 1u) {
        return Interval(a, a, 0.0);
    } else {
        let next = (seg + 1u) % clip_words[base + 9u];
        b = Endpoint(directory + 8u * next, 0u);
    }
    let ticks = (local - f0) * 65536u + p.fraction_u16;
    return Interval(a, b, f32(ticks) / f32(span * 65536u));
}

struct Track {
    kind: u32,
    constants: u32,
    animated: u32,
    hold: bool,
}

// Two disjoint class bit planes (01 constant, 10 animated). At most two
// class words contribute to either rank after the 32-joint checkpoint.
fn classify(p: GpuDecodeInstance, channel: u32, joint: u32) -> Track {
    let base = p.clip_word_offset + clip_words[p.clip_word_offset + 16u];
    let words = (p.joint_count + 15u) / 16u;
    let groups = (p.joint_count + 31u) / 32u;
    let classes = base + channel * words + joint / 16u;
    let steps = base + 3u * words + channel * groups + joint / 32u;
    let checkpoint = clip_words[steps + 3u * groups];
    let shift = 2u * (joint & 15u);
    let codes = clip_words[classes];
    let prior = codes & ((1u << shift) - 1u);
    var prev = 0u;
    if (joint & 16u) != 0u { prev = clip_words[classes - 1u]; }
    let c = (checkpoint & 65535u) + countOneBits(prior & 0x55555555u) + countOneBits(prev & 0x55555555u);
    let a = (checkpoint >> 16u) + countOneBits(prior & 0xaaaaaaaau) + countOneBits(prev & 0xaaaaaaaau);
    return Track((codes >> shift) & 3u, c, a, (clip_words[steps] & (1u << (joint & 31u))) != 0u);
}

fn quat_dot(a: vec4f, b: vec4f) -> f32 {
    let v = a * b;
    return (v.x + v.y) + (v.z + v.w);
}

fn safe_norm(q: vec4f, fallback: vec4f) -> vec4f {
    let v = abs(q);
    let m = max(max(v.x, v.y), max(v.z, v.w));
    if m == 0.0 { return fallback; }
    // Rescale before squaring extreme raw XYZW values.
    var h = q;
    if m > 9e18 || m <= 1e-6 { h = q / m; }
    return h / sqrt(quat_dot(h, h));
}

const INV_MAX_BITS: array<u32, 24> = array<u32, 24>(
    0x00000000u,
    0x3f800000u,
    0x3eaaaaabu,
    0x3e124925u,
    0x3d888889u,
    0x3d042108u,
    0x3c820821u,
    0x3c010204u,
    0x3b808081u,
    0x3b004020u,
    0x3a802008u,
    0x3a001002u,
    0x39800801u,
    0x39000400u,
    0x38800200u,
    0x38000100u,
    0x37800080u,
    0x37000040u,
    0x36800020u,
    0x36000010u,
    0x35800008u,
    0x35000004u,
    0x34800002u,
    0x34000001u,
);

fn reconstruct(v: vec3f, tag: u32) -> vec4f {
    let av = abs(v);
    let m = max(max(av.x, av.y), av.z);
    var r = -1.0;
    if m < 1.0 {
        r = ((1.0 - v.x * v.x) - v.y * v.y) - v.z * v.z;
    }
    let d = select(0.0, sqrt(r), r > 0.0);
    var q = vec4f(v, d);
    switch tag {
        case 1u: { q = vec4f(d, v); }
        case 2u: { q = vec4f(v.x, d, v.yz); }
        case 3u: { q = vec4f(v.xy, d, v.z); }
        default: {}
    }
    // Match CPU quat_reconstruct_dropped: skip extra normalization when r > 0.0
    // so near-90deg dot products never flip shortest-arc sign relative to CPU.
    if r > 0.0 {
        return q;
    }
    return safe_norm(q, IDENTITY);
}

fn constant_value(p: GpuDecodeInstance, channel: u32, rank: u32, k: u32) -> vec4f {
    let base = p.clip_word_offset;
    let tags = base + clip_words[base + 18u];
    let cr = clip_words[base + 14u] >> 16u;
    var pos = tags + (cr + 15u) / 16u + rank * k;
    if channel != R { pos += 3u * cr; }
    if channel == S {
        // The header omits the constant translation count.
        let last = classify(p, T, p.joint_count - 1u);
        pos += 3u * (last.constants + u32(last.kind == 1u));
    }
    let x = float_at(pos);
    if k == 1u { return vec4f(vec3f(x), 0.0); }
    let v = vec3f(x, float_at(pos + 1u), float_at(pos + 2u));
    if channel == R {
        let tag = (clip_words[tags + rank / 16u] >> (2u * (rank & 15u))) & 3u;
        return reconstruct(v, tag);
    }
    return vec4f(v, 0.0);
}

// Track coordinates shared across segment seams. Clip ranges use physical
// XYZW axes. Format bytes and segment slots use kept-component order.
struct Field {
    rotation: bool,
    k: u32,
    rank: u32,
    first: u32,
    prefix: u32,
    range_base: u32,
}

fn field_for(base: u32, channel: u32, rank: u32, k: u32) -> Field {
    let counts = clip_words[base + 13u];
    let r = counts & 65535u;
    let t = counts >> 16u;
    var ranges = base + clip_words[base + 20u];
    var first = 0u;
    var prefix = rank / 8u;
    if channel != R {
        first = r;
        prefix += (r + 7u) / 8u;
        ranges += 8u * r;
    }
    if channel == S {
        first += t;
        prefix += (t + 7u) / 8u;
        ranges += 6u * t;
    }
    ranges += rank * 2u * (k + u32(channel == R));
    return Field(channel == R, k, rank, first, prefix, ranges);
}

fn endpoint_value(base: u32, e: Endpoint, f: Field) -> vec4f {
    let formats = base + clip_words[e.desc + 3u];
    let ranges = clip_words[e.desc + 4u];
    let slot = 6u * f.first + 2u * f.k * f.rank;
    let fmt = byte_at(formats, f.first + f.rank);
    let width = fmt & 31u;
    let tag = fmt >> 5u;
    let dropped = (tag + 3u) & 3u;
    var bit = e.rank * clip_words[e.desc + 2u];
    bit += clip_words[base + clip_words[e.desc + 5u] + f.prefix];
    for (var j = f.rank & ~7u; j < f.rank; j++) {
        let w = byte_at(formats, f.first + j) & 31u;
        bit += select(f.k * select(w, 32u, w == WIDTH_RAW), 128u, w == WIDTH_QUAT_F32);
    }
    let stream = base + clip_words[e.desc + 6u];
    var v = vec4f(0.0);
    let count = select(f.k, 4u, width == WIDTH_QUAT_F32);
    for (var i = 0u; i < count; i++) {
        if width >= WIDTH_QUAT_F32 {
            v[i] = bitcast<f32>(read_lsb_bits(stream, bit + 32u*i, 32u));
            continue;
        }
        var value: f32;
        if width == WIDTH_SEG_CONST {
            let code = read_lsb_bits(base + ranges, 8u * slot + 16u * i, 16u);
            value = f32(code) * (1.0 / 65535.0);
        } else {
            let code = read_lsb_bits(stream, bit + width*i, width);
            let max_code = (1u << width) - 1u;
            if code == 0u {
                value = 0.0;
            } else if code == max_code {
                value = 1.0;
            } else {
                value = f32(code) * bitcast<f32>(INV_MAX_BITS[width]);
            }
            if ranges != 0u {
                let lo = f32(byte_at(base + ranges, slot + i)) * (1.0 / 255.0);
                let extent = f32(byte_at(base + ranges, slot + f.k + i)) * (1.0 / 255.0);
                value = clamp(value * extent + lo, 0.0, 1.0);
            }
        }
        let axis = i + u32(f.rotation && i >= dropped);
        let lo = f.range_base + axis;
        v[i] = value * float_at(lo + f.k + u32(f.rotation)) + float_at(lo);
    }
    if width == WIDTH_QUAT_F32 { return safe_norm(v, IDENTITY); }
    if f.rotation { return reconstruct(v.xyz, tag); }
    if f.k == 1u { return vec4f(vec3f(v.x), 0.0); }
    return v;
}

fn sample_channel(p: GpuDecodeInstance, joint: u32, channel: u32, time: Interval, rest: vec4f) -> vec4f {
    let track = classify(p, channel, joint);
    if track.kind == 0u { return rest; }
    let base = p.clip_word_offset;
    let uniform_scale = (clip_words[base + 3u] & 4u) != 0u;
    let k = select(3u, 1u, channel == S && uniform_scale);
    if track.kind == 1u { return constant_value(p, channel, track.constants, k); }
    let field = field_for(base, channel, track.animated, k);
    let a = endpoint_value(base, time.left, field);
    if track.hold || time.alpha == 0.0 { return a; }
    var b = endpoint_value(base, time.right, field);
    if field.rotation && quat_dot(a, b) < 0.0 { b = -b; }
    let h = (1.0 - time.alpha) * a + time.alpha * b;
    if field.rotation { return safe_norm(h, a); }
    return select(h, a, a == b);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let p = instances[id.y];
    if id.x >= p.joint_count || clip_words[p.clip_word_offset + 6u] == 0u { return; }
    var rest = Transform(vec3f(0.0), 0.0, IDENTITY, vec3f(1.0), 0.0);
    if byte_at(p.clip_word_offset + 10u, 1u) == 1u {
        rest = rest_poses[p.rest_pose_offset + id.x];
    }
    let time = resolve(p);
    let q = sample_channel(p, id.x, R, time, rest.rotation);
    let t = sample_channel(p, id.x, T, time, vec4f(rest.translation, 0.0));
    let s = sample_channel(p, id.x, S, time, vec4f(rest.scale, 0.0));
    out_poses[p.out_pose_offset + id.x] = Transform(t.xyz, 0.0, q, s.xyz, 0.0);
}
