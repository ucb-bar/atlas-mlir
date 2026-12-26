// C ABI over penguin-perfmodel's rtl-math crate (the Atlas RTL's arithmetic on raw BF16 and E4M3 bits), so Python
// checkers can use the reference model's numerics without npu_model. Every function loops over caller-owned arrays.
use rtl_math::Unary;

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] { unsafe { std::slice::from_raw_parts(p, n) } }
unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] { unsafe { std::slice::from_raw_parts_mut(p, n) } }

fn op(code: u32) -> Option<Unary> {
    Some(match code {
        0 => Unary::Rcp, 1 => Unary::Exp, 2 => Unary::Exp2, 3 => Unary::Relu, 4 => Unary::Sin, 5 => Unary::Cos,
        6 => Unary::Tanh, 7 => Unary::Log2, 8 => Unary::Sqrt, 9 => Unary::Square, 10 => Unary::Cube, _ => return None,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_binary(code: u32, a: *const u16, b: *const u16, out: *mut u16, n: usize) -> i32 {
    let f: fn(u16, u16) -> u16 = match code {
        0 => rtl_math::add, 1 => rtl_math::sub, 2 => rtl_math::mul, 3 => rtl_math::min, 4 => rtl_math::max,
        _ => return -1,
    };
    let (a, b, out) = unsafe { (slice(a, n), slice(b, n), slice_mut(out, n)) };
    for i in 0..n { out[i] = f(a[i], b[i]); }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_unary(code: u32, x: *const u16, out: *mut u16, n: usize) -> i32 {
    let Some(op) = op(code) else { return -1 };
    let (x, out) = unsafe { (slice(x, n), slice_mut(out, n)) };
    for i in 0..n { out[i] = rtl_math::unary(op, x[i]); }
    0
}

// rows x width, row-major; out has one value per row
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_row_sum(x: *const u16, rows: usize, width: usize, out: *mut u16) {
    let (x, out) = unsafe { (slice(x, rows * width), slice_mut(out, rows)) };
    for r in 0..rows { out[r] = rtl_math::row_sum(&x[r * width..(r + 1) * width]); }
}

// rows x width, row-major; out has one value per column
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_column_sum(x: *const u16, rows: usize, width: usize, out: *mut u16) {
    let (x, out) = unsafe { (slice(x, rows * width), slice_mut(out, width)) };
    let mut column = vec![0u16; rows];
    for c in 0..width {
        for r in 0..rows { column[r] = x[r * width + c]; }
        out[c] = rtl_math::column_sum(&column);
    }
}

// mode 0: to_fp8, 1: acc_to_fp8 (BF16 -> E4M3)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_pack(mode: u32, x: *const u16, scale: u8, out: *mut u8, n: usize) -> i32 {
    let f: fn(u16, u8) -> u8 = match mode { 0 => rtl_math::to_fp8, 1 => rtl_math::acc_to_fp8, _ => return -1 };
    let (x, out) = unsafe { (slice(x, n), slice_mut(out, n)) };
    for i in 0..n { out[i] = f(x[i], scale); }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_unpack(x: *const u8, scale: u8, out: *mut u16, n: usize) {
    let (x, out) = unsafe { (slice(x, n), slice_mut(out, n)) };
    for i in 0..n { out[i] = rtl_math::from_fp8(x[i], scale); }
}

// unit 0: MXU0 systolic, 1: MXU1 inner product. a is m x k (E4M3), w is k x n (E4M3, row-major),
// partial and out are m x n (BF16).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prm_matmul(unit: u32, a: *const u8, w: *const u8, partial: *const u16, out: *mut u16,
                                    m: usize, k: usize, n: usize) -> i32 {
    let f: fn(&[u8], &[u8], u16) -> u16 = match unit {
        0 => rtl_math::systolic_dot, 1 => rtl_math::inner_product_dot, _ => return -1,
    };
    let (a, w, partial, out) = unsafe { (slice(a, m * k), slice(w, k * n), slice(partial, m * n), slice_mut(out, m * n)) };
    let mut column = vec![0u8; k];
    for j in 0..n {
        for t in 0..k { column[t] = w[t * n + j]; }
        for i in 0..m { out[i * n + j] = f(&a[i * k..(i + 1) * k], &column, partial[i * n + j]); }
    }
    0
}
