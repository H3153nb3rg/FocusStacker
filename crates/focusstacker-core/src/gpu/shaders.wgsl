// All images are plain arrays of f32, colors interleaved. The meaning of a, b, c depends on the
// entry point.
struct Params {
    size: vec2u,
    // Size of the smaller or of the source image.
    other: vec2u,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    // Outer, inner and centre weight of the 5-tap kernel.
    kernel: vec4f,
    m0: vec4f,
    m1: vec4f,
    m2: vec4f,
    v: vec4f,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> aux: array<f32>;
@group(0) @binding(4) var<storage, read_write> best: array<f32>;
@group(0) @binding(5) var<storage, read_write> owner: array<u32>;

const MAX_VALUE: f32 = 65535.0;

fn mirror(i: i32, n: u32) -> u32 {
    if n == 1u {
        return 0u;
    }
    let period = 2 * (i32(n) - 1);
    let r = ((i % period) + period) % period;
    return u32(min(r, period - r));
}

fn src3(i: u32) -> vec3f {
    return vec3f(src[3u * i], src[3u * i + 1u], src[3u * i + 2u]);
}

fn put3(i: u32, v: vec3f) {
    dst[3u * i] = v.x;
    dst[3u * i + 1u] = v.y;
    dst[3u * i + 2u] = v.z;
}

fn gray(v: vec3f) -> f32 {
    return 0.299 * v.x + 0.587 * v.y + 0.114 * v.z;
}

fn weight5(i: i32) -> f32 {
    return p.kernel[2 - abs(i)];
}

// ---- Warp ----

// Distance from a target pixel to its source position. Small numbers keep the full precision
// of f32, absolute positions would not.
fn offset_at(pos: vec2f) -> vec2f {
    let tilt = p.m2.x * pos.x + p.m2.y * pos.y;
    let moved = vec2f(dot(p.m0.xyz, vec3f(pos, 1.0)), dot(p.m1.xyz, vec3f(pos, 1.0)));
    return (moved - pos * tilt) / (1.0 + tilt);
}

// sin(pi x). The built-in sine may be off by 1/2048, which is visible in 16 bits.
fn sin_pi(x: f32) -> f32 {
    let n = round(x);
    let y = 3.14159265358979 * (x - n);
    let q = y * y;
    let s = y * (1.0 + q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0
        + q * (1.0 / 362880.0 - q / 39916800.0)))));
    return select(s, -s, (i32(n) & 1) != 0);
}

fn sinc(x: f32) -> f32 {
    if abs(x) < 1e-5 {
        return 1.0;
    }
    return sin_pi(x) / (3.14159265358979 * x);
}

// a: number of taps, b: 1 for a constant border of value v.
fn taps(t: f32) -> array<f32, 8> {
    var w = array<f32, 8>();
    if p.a == 2u {
        w[0] = 1.0 - t;
        w[1] = t;
    } else if p.a == 4u {
        let t2 = t * t;
        let t3 = t2 * t;
        w[0] = -0.5 * t3 + t2 - 0.5 * t;
        w[1] = 1.5 * t3 - 2.5 * t2 + 1.0;
        w[2] = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
        w[3] = 0.5 * t3 - 0.5 * t2;
    } else {
        var sum = 0.0;
        for (var i = 0; i < 8; i++) {
            let x = t + 3.0 - f32(i);
            if abs(x) < 4.0 {
                w[i] = sinc(x) * sinc(x / 4.0);
            }
            sum += w[i];
        }
        for (var i = 0; i < 8; i++) {
            w[i] /= sum;
        }
    }
    return w;
}

@compute @workgroup_size(8, 8)
fn warp(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let pos = vec2f(id.xy);
    let limit = vec2f(p.size) + 16.0;
    let offset = clamp(offset_at(pos), -16.0 - pos, limit - pos);
    let whole = floor(offset);
    let t = offset - whole;
    let start = vec2i(id.xy) + vec2i(whole) - i32(p.a / 2u) + 1;
    let wx = taps(t.x);
    let wy = taps(t.y);
    let last = vec2i(p.size) - 1;
    var sum = vec3f();
    for (var j = 0; j < i32(p.a); j++) {
        var line = vec3f();
        for (var i = 0; i < i32(p.a); i++) {
            let q = start + vec2i(i, j);
            let c = clamp(q, vec2i(0), last);
            if p.b == 1u && any(c != q) {
                line += wx[i] * p.v.xyz;
            } else {
                line += wx[i] * src3(u32(c.y) * p.size.x + u32(c.x));
            }
        }
        sum += wy[j] * line;
    }
    put3(id.y * p.size.x + id.x, sum);
}

// Copies the image and blurs the pixels that have no counterpart in the source.
// aux: kernel with 21 weights.
@compute @workgroup_size(8, 8)
fn blur_outside(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let i = id.y * p.size.x + id.x;
    let offset = offset_at(vec2f(id.xy));
    let low = -0.5 - vec2f(id.xy);
    if all(offset >= low) && all(offset <= low + vec2f(p.size)) {
        put3(i, src3(i));
        return;
    }
    var sum = vec3f();
    for (var y = 0; y < 21; y++) {
        let row = mirror(i32(id.y) + y - 10, p.size.y) * p.size.x;
        for (var x = 0; x < 21; x++) {
            sum += aux[y] * aux[x] * src3(row + mirror(i32(id.x) + x - 10, p.size.x));
        }
    }
    put3(i, sum);
}

// ---- Brightness ----

// Means of a x a blocks, or single pixels if b is 1. size: small image, other: source.
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let block = select(min(vec2u(p.a), p.other), vec2u(1u), p.b == 1u);
    var sum = vec3f();
    for (var y = 0u; y < block.y; y++) {
        for (var x = 0u; x < block.x; x++) {
            sum += src3((id.y * p.a + y) * p.other.x + id.x * p.a + x);
        }
    }
    put3(id.y * p.size.x + id.x, sum / f32(block.x * block.y));
}

// a: 1 factor v, 2 exponent v, 3 one table for each channel in aux.
@compute @workgroup_size(8, 8)
fn curves(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let start = 3u * (id.y * p.size.x + id.x);
    for (var c = 0u; c < 3u; c++) {
        let value = dst[start + c];
        if p.a == 1u {
            dst[start + c] = value * p.v[c];
        } else if p.a == 2u {
            dst[start + c] = pow(max(value, 0.0) / MAX_VALUE, p.v[c]) * MAX_VALUE;
        } else {
            let limited = clamp(value, 0.0, MAX_VALUE);
            let i = min(u32(limited), 65534u);
            let low = aux[c * 65536u + i];
            let high = aux[c * 65536u + i + 1u];
            dst[start + c] = low + (limited - f32(i)) * (high - low);
        }
    }
}

// ---- Pyramid ----

// size: result, other: source.
@compute @workgroup_size(8, 8)
fn reduce_color(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    var sum = vec3f();
    for (var j = -2; j <= 2; j++) {
        let row = mirror(2 * i32(id.y) + j, p.other.y) * p.other.x;
        var line = vec3f();
        for (var i = -2; i <= 2; i++) {
            line += weight5(i) * src3(row + mirror(2 * i32(id.x) + i, p.other.x));
        }
        sum += weight5(j) * line;
    }
    put3(id.y * p.size.x + id.x, sum);
}

@compute @workgroup_size(8, 8)
fn reduce_gray(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    var sum = 0.0;
    for (var j = -2; j <= 2; j++) {
        let row = mirror(2 * i32(id.y) + j, p.other.y) * p.other.x;
        for (var i = -2; i <= 2; i++) {
            sum += weight5(j) * weight5(i) * src[row + mirror(2 * i32(id.x) + i, p.other.x)];
        }
    }
    dst[id.y * p.size.x + id.x] = sum;
}

// Adds v.x times the enlarged source. size: result, other: source.
@compute @workgroup_size(8, 8)
fn add_expanded(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let half = vec2i(id.xy / 2u);
    let odd = id.xy % 2u == vec2u(1u);
    var sum = vec3f();
    for (var j = -1; j <= 1; j++) {
        var wy = select(p.kernel.x, p.kernel.z, j == 0);
        if odd.y {
            wy = select(p.kernel.y, 0.0, j < 0);
        }
        if wy == 0.0 {
            continue;
        }
        let row = neighbour(half.y + j, p.other.y) * p.other.x;
        var line = vec3f();
        for (var i = -1; i <= 1; i++) {
            var wx = select(p.kernel.x, p.kernel.z, i == 0);
            if odd.x {
                wx = select(p.kernel.y, 0.0, i < 0);
            }
            line += 2.0 * wx * src3(row + neighbour(half.x + i, p.other.x));
        }
        sum += 2.0 * wy * line;
    }
    let i = 3u * (id.y * p.size.x + id.x);
    dst[i] += p.v.x * sum.x;
    dst[i + 1u] += p.v.x * sum.y;
    dst[i + 2u] += p.v.x * sum.z;
}

// Mirrored at twice the size, which is asymmetric in the small image.
fn neighbour(i: i32, n: u32) -> u32 {
    if i < 0 {
        return min(1u, n - 1u);
    }
    return min(u32(i), n - 1u);
}

// Horizontal half of the convolution of the squared luminance.
@compute @workgroup_size(8, 8)
fn energy_rows(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let row = id.y * p.size.x;
    var sum = 0.0;
    for (var i = -2; i <= 2; i++) {
        let value = gray(src3(row + mirror(i32(id.x) + i, p.size.x)));
        sum += weight5(i) * value * value;
    }
    dst[row + id.x] = sum;
}

// Convolution with the 2a + 1 weights in aux.
@compute @workgroup_size(8, 8)
fn rows(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let row = id.y * p.size.x;
    let radius = i32(p.a);
    var sum = 0.0;
    for (var i = -radius; i <= radius; i++) {
        sum += aux[i + radius] * src[row + mirror(i32(id.x) + i, p.size.x)];
    }
    dst[row + id.x] = sum;
}

// As rows, with the square root of the result if b is 1.
@compute @workgroup_size(8, 8)
fn columns(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let radius = i32(p.a);
    var sum = 0.0;
    for (var i = -radius; i <= radius; i++) {
        sum += aux[i + radius] * src[mirror(i32(id.y) + i, p.size.y) * p.size.x + id.x];
    }
    if p.b == 1u {
        sum = sqrt(max(sum, 0.0));
    }
    dst[id.y * p.size.x + id.x] = sum;
}

// Keeps the value with the highest score. src: score, aux: value, a: number of the frame.
// owner is one higher than the number, so that 0 means none.
@compute @workgroup_size(8, 8)
fn keep_best(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= p.size) {
        return;
    }
    let i = id.y * p.size.x + id.x;
    let score = src[i];
    let holder = owner[i];
    let frame = p.a + 1u;
    if holder == 0u || score > best[i] || (score == best[i] && frame < holder) {
        best[i] = score;
        owner[i] = frame;
        put3(i, vec3f(aux[3u * i], aux[3u * i + 1u], aux[3u * i + 2u]));
    }
}
