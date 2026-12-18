use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod render;

#[pyfunction]
fn spectral_peaks<'py>(
    py: Python<'py>,
    db: PyReadonlyArray2<'py, f32>,
    start: usize,
    end: usize,
    freq: usize,
    time: usize,
    minimum: f32,
) -> PyResult<Bound<'py, PyArray1<isize>>> {
    let frames = db.shape()[0];
    let bins = db.shape()[1];
    if start > end || end > frames || bins == 0 || !db.is_c_contiguous() {
        return Err(PyValueError::new_err("Invalid peak search bounds"));
    }
    let freq = freq.min(bins);
    let time = time.min(frames);
    let data = db.as_slice()?;
    let peaks = py.detach(|| {
        let mut peaks = Vec::new();
        for t in start..end {
            let row = &data[t * bins..(t + 1) * bins];
            // Every pair of bins in one tile are neighbours. Only its maxima can survive.
            for (tile, samples) in row.chunks(freq + 1).enumerate() {
                let max = samples.iter().copied().fold(minimum, f32::max);
                if max <= minimum {
                    continue;
                }
                for (i, &v) in samples.iter().enumerate() {
                    if v < max {
                        continue;
                    }
                    let f = tile * (freq + 1) + i;
                    let lo = f.saturating_sub(freq);
                    let hi = bins.min(f + freq + 1);
                    let mut window = t.saturating_sub(time)..frames.min(t + time + 1);
                    if !window.any(|frame| {
                        data[frame * bins + lo..frame * bins + hi]
                            .iter()
                            .any(|&value| value > v)
                    }) {
                        peaks.push((t * bins + f) as isize);
                    }
                }
            }
        }
        peaks
    });
    Ok(peaks.into_pyarray(py))
}

#[pyfunction]
fn normalize(
    py: Python<'_>,
    region: PyReadonlyArray1<'_, f64>,
    mut dots: PyReadwriteArray1<'_, f64>,
    template_len: usize,
    template_energy: f64,
) -> PyResult<()> {
    let region = region.as_slice()?;
    let dots = dots.as_slice_mut()?;
    if template_len == 0
        || template_len > region.len()
        || dots.len() != region.len() - template_len + 1
        || !template_energy.is_finite()
        || template_energy <= 0.
    {
        return Err(PyValueError::new_err("Invalid correlation shape or energy"));
    }
    py.detach(|| {
        // Walk two cumulative sums in the reference order without storing a prefix array.
        let total: f64 = region.iter().map(|x| x * x).sum();
        let floor = (4. * f64::EPSILON * region.len() as f64 * total).max(1e-20);
        let (initial, tail) = region.split_at(template_len - 1);
        let mut lo = 0.;
        let mut hi: f64 = initial.iter().map(|x| x * x).sum();
        for ((dot, a), b) in dots.iter_mut().zip(region).zip(tail) {
            hi += b * b;
            let energy = if template_len == 1 { b * b } else { hi - lo };
            lo += a * a;
            *dot = if energy > floor {
                (*dot / (template_energy * energy.sqrt())).clamp(-1., 1.)
            } else {
                0.
            };
        }
    });
    Ok(())
}

#[pymodule]
fn adsync_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(spectral_peaks, module)?)?;
    module.add_function(wrap_pyfunction!(normalize, module)?)?;
    module.add_function(wrap_pyfunction!(render::render_warp, module)?)?;
    module.add_function(wrap_pyfunction!(render::render_linear, module)?)?;
    module.add("API_VERSION", 1)
}
