// pclip v0.1. Dispatch one depth at a time, one pose per row.
struct Transform {
    translation: vec3f,
    _pad0: f32,
    rotation: vec4f,
    scale: vec3f,
    _pad1: f32,
}

struct GpuFkLevelParams {
    bfsl_word_offset: u32,
    level: u32,
    pose_offset: u32,
    ignore_parent_scale: u32,
}

@group(0) @binding(0) var<storage, read> clip_words: array<u32>;
@group(0) @binding(1) var<storage, read> locals: array<Transform>;
@group(0) @binding(2) var<storage, read> parents: array<u32>;
@group(0) @binding(3) var<storage, read> inverse_bind: array<mat4x4f>;
@group(0) @binding(4) var<storage, read_write> model_matrices: array<mat4x4f>;
@group(0) @binding(5) var<storage, read_write> skin_matrices: array<mat4x4f>;
@group(0) @binding(6) var<storage, read_write> rotations: array<vec4f>;
@group(0) @binding(7) var<uniform> params: GpuFkLevelParams;

fn trs(t: vec3f, q: vec4f, s: vec3f) -> mat4x4f {
    let twice = q.xyz + q.xyz;
    let x = q.x * twice;
    let y = q.y * twice;
    let zz = q.z * twice.z;
    let w = q.w * twice;
    return mat4x4f(
        vec4f(vec3f(1.0 - (y.y + zz), x.y + w.z, x.z - w.y) * s.x, 0.0),
        vec4f(vec3f(x.y - w.z, 1.0 - (x.x + zz), y.z + w.x) * s.y, 0.0),
        vec4f(vec3f(x.z + w.y, y.z - w.x, 1.0 - (x.x + y.y)) * s.z, 0.0),
        vec4f(t, 1.0));
}

fn compose_rotation(a: vec4f, b: vec4f) -> vec4f {
    let q = vec4f(
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z);
    let sq = q * q;
    let norm = (sq.x + sq.y) + (sq.z + sq.w);
    if norm <= 1e-12 { return a; }
    return q / sqrt(norm);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let base = params.bfsl_word_offset;
    let depth = clip_words[base];
    if params.level > depth { return; }
    let offsets = base + 2u + params.level;
    let start = clip_words[offsets];
    if id.x >= clip_words[offsets + 1u] - start { return; }

    // Two little-endian u16 IDs per word after max_depth + 2 offsets.
    let index = start + id.x;
    let pair = clip_words[base + 4u + depth + index / 2u];
    let joint = (pair >> (16u * (index & 1u))) & 65535u;
    let row = params.pose_offset + id.y * clip_words[base + 1u];
    let dst = row + joint;
    let parent = parents[joint];
    let local = locals[dst];
    var t = local.translation;
    var q = local.rotation;
    var model: mat4x4f;
    if params.ignore_parent_scale != 0u {
        // Parent scale affects only the child offset. Keep the rotation separately
        // so even a zero or negative scale axis cannot erase or flip it.
        if parent != 65535u {
            let p = row + parent;
            let a = rotations[p];
            let v = locals[p].scale * t;
            let u = 2.0 * cross(a.xyz, v);
            t = model_matrices[p][3].xyz + ((v + a.w * u) + cross(a.xyz, u));
            q = compose_rotation(a, q);
        }
        rotations[dst] = q;
        model = trs(t, q, local.scale);
    } else {
        model = trs(t, q, local.scale);
        if parent != 65535u {
            model = model_matrices[row + parent] * model;
        }
    }
    model_matrices[dst] = model;
    skin_matrices[dst] = model * inverse_bind[joint];
}
