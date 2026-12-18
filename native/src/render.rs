use numpy::ndarray::{ArrayView2, ArrayViewMut2, Axis};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub fn render_warp(
    py: Python<'_>,
    source: PyReadonlyArray2<'_, f32>,
    dest: PyReadwriteArray2<'_, f32>,
    clock: (usize, usize, usize),
    knots: PyReadonlyArray1<'_, f64>,
    coefficients: PyReadonlyArray2<'_, f64>,
) -> PyResult<()> {
    let x = knots.as_slice()?;
    if x.len() < 2
        || coefficients.shape() != [4, x.len() - 1]
        || !coefficients.is_c_contiguous()
        || !x.windows(2).all(|p| p[0].is_finite() && p[0] < p[1])
        || !x[x.len() - 1].is_finite()
    {
        return Err(PyValueError::new_err("Invalid inverse spline"));
    }
    let c = coefficients.as_slice()?;
    let n = x.len() - 1;
    let mut i = 0;
    render(py, source, dest, clock, move |time| {
        if time >= x[i + 1] {
            if i + 2 < n && time >= x[i + 2] {
                i = x
                    .partition_point(|&knot| knot <= time)
                    .saturating_sub(1)
                    .min(n - 1);
            } else {
                i = (i + 1).min(n - 1);
            }
        }
        let t = time - x[i];
        let t2 = t * t;
        c[3 * n + i] + c[2 * n + i] * t + c[n + i] * t2 + c[i] * (t2 * t)
    })
}

#[pyfunction]
pub fn render_linear(
    py: Python<'_>,
    source: PyReadonlyArray2<'_, f32>,
    dest: PyReadwriteArray2<'_, f32>,
    clock: (usize, usize, usize),
    segment: (f64, f64, f64),
) -> PyResult<()> {
    let (src, dst, stretch) = segment;
    if !src.is_finite() || !dst.is_finite() || !stretch.is_finite() || stretch <= 0. {
        return Err(PyValueError::new_err("Invalid linear time map"));
    }
    render(py, source, dest, clock, move |time| {
        src + (time - dst) / stretch
    })
}

fn render(
    py: Python<'_>,
    source: PyReadonlyArray2<'_, f32>,
    mut dest: PyReadwriteArray2<'_, f32>,
    (start, rate, threads): (usize, usize, usize),
    position: impl FnMut(f64) -> f64 + Copy + Send,
) -> PyResult<()> {
    let len = dest.shape()[1];
    if source.shape()[0] != dest.shape()[0]
        || source.shape()[1] == 0
        || rate == 0
        || threads == 0
        || start.checked_add(len).is_none()
        || !source.is_aligned()
        || !dest.is_aligned()
    {
        return Err(PyValueError::new_err("Invalid audio dimensions or clock"));
    }
    if len == 0 {
        return Ok(());
    }
    let item = size_of::<f32>() as isize;
    if dest.strides()[1] != item || (dest.shape()[0] > 1 && dest.strides()[0] < len as isize * item)
    {
        return Err(PyValueError::new_err(
            "Expected separate contiguous output channels",
        ));
    }
    let src = source.as_array();
    let mut dst = dest.as_array_mut();
    let workers = threads.min(8).min(len.div_ceil(131072));
    py.detach(move || {
        let chunk = len.div_ceil(workers);
        if workers == 1 {
            render_chunk(src, dst, start, rate as f64, position);
        } else {
            std::thread::scope(|scope| {
                for (i, out) in dst.axis_chunks_iter_mut(Axis(1), chunk).enumerate() {
                    scope.spawn(move || {
                        render_chunk(src, out, start + i * chunk, rate as f64, position)
                    });
                }
            });
        }
    });
    Ok(())
}

fn render_chunk(
    source: ArrayView2<'_, f32>,
    mut dest: ArrayViewMut2<'_, f32>,
    start: usize,
    sr: f64,
    mut position: impl FnMut(f64) -> f64,
) {
    let last = source.ncols() - 1;
    if last == 0 {
        for (src, mut row) in source.rows().into_iter().zip(dest.rows_mut()) {
            row.fill(src[0]);
        }
        return;
    }
    // Each channel uses the same source clock. Reuse a short block of indices and fractions.
    const BLOCK: usize = 2048;
    let mut points = [(0usize, 0f32); BLOCK];
    for (b, mut chunk) in dest.axis_chunks_iter_mut(Axis(1), BLOCK).enumerate() {
        let points = &mut points[..chunk.ncols()];
        for (j, point) in points.iter_mut().enumerate() {
            let time = (start + b * BLOCK + j) as f64 / sr;
            let x = (position(time) * sr).clamp(0., last as f64);
            let i = (x as usize).min(last - 1);
            *point = (i, (x - i as f64) as f32);
        }
        for (src, mut row) in source.rows().into_iter().zip(chunk.rows_mut()) {
            for (out, &(i, u)) in row.iter_mut().zip(points.iter()) {
                let p0 = src[i.saturating_sub(1)];
                let p1 = src[i];
                let p2 = src[i + 1];
                let p3 = src[(i + 2).min(last)];
                let u2 = u * u;
                let u3 = u2 * u;
                *out = 0.5
                    * (2.0 * p1
                        + (p2 - p0) * u
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                        + (3.0 * (p1 - p2) + (p3 - p0)) * u3);
            }
        }
    }
}
