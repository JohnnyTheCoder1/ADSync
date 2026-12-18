fn main() {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // Both implementations run only after this CPU feature check.
        unsafe { x86::run() }
        return;
    }
    println!("This experiment needs x86-64 with AVX2.");
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{
        arch::{asm, x86_64::*},
        hint::black_box,
        time::Instant,
    };

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn llvm(src: &[f32], u: &[f32], dest: &mut [f32]) {
        assert!(src.len() >= dest.len() + 3 && u.len() >= dest.len());
        for i in 0..dest.len() {
            let (p0, p1, p2, p3) = (src[i], src[i + 1], src[i + 2], src[i + 3]);
            let x = u[i];
            let xx = x * x;
            dest[i] = 0.5
                * (2. * p1
                    + (p2 - p0) * x
                    + (2. * p0 - 5. * p1 + 4. * p2 - p3) * xx
                    + (3. * (p1 - p2) + (p3 - p0)) * (xx * x));
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn assembly(src: &[f32], u: &[f32], dest: &mut [f32]) {
        assert!(
            src.len() >= dest.len() + 3
                && u.len() >= dest.len()
                && dest.len() & 7 == 0
                && !dest.is_empty()
        );
        // The last vector reads three samples past the output length. The slices above cover it.
        asm!(
            "xor {i:e}, {i:e}",
            "2:",
            "vmovups ymm0, [{src} + {i}]",
            "vmovups ymm1, [{src} + {i} + 4]",
            "vmovups ymm2, [{src} + {i} + 8]",
            "vmovups ymm3, [{src} + {i} + 12]",
            "vmovups ymm4, [{u} + {i}]",
            "vmulps ymm5, ymm4, ymm4",
            "vsubps ymm7, ymm2, ymm0",
            "vmulps ymm8, ymm1, ymm12",
            "vaddps ymm9, ymm0, ymm0",
            "vmulps ymm10, ymm2, ymm13",
            "vsubps ymm11, ymm1, ymm2",
            "vmulps ymm6, ymm5, ymm4",
            "vmulps ymm7, ymm7, ymm4",
            "vsubps ymm9, ymm9, ymm8",
            "vmulps ymm11, ymm11, ymm14",
            "vsubps ymm0, ymm3, ymm0",
            "vaddps ymm1, ymm1, ymm1",
            "vaddps ymm9, ymm9, ymm10",
            "vaddps ymm11, ymm11, ymm0",
            "vaddps ymm7, ymm7, ymm1",
            "vsubps ymm9, ymm9, ymm3",
            "vmulps ymm11, ymm11, ymm6",
            "vmulps ymm9, ymm9, ymm5",
            "vaddps ymm7, ymm7, ymm9",
            "vaddps ymm7, ymm7, ymm11",
            "vmulps ymm7, ymm7, ymm15",
            "vmovups [{out} + {i}], ymm7",
            "add {i}, 32",
            "cmp {i}, {bytes}",
            "jb 2b",
            src=in(reg)src.as_ptr(),u=in(reg)u.as_ptr(),out=in(reg)dest.as_mut_ptr(),
            bytes=in(reg)std::mem::size_of_val(dest), i=out(reg)_,
            in("ymm12")_mm256_set1_ps(5.),in("ymm13")_mm256_set1_ps(4.),
            in("ymm14")_mm256_set1_ps(3.),in("ymm15")_mm256_set1_ps(0.5),
            out("ymm0")_,out("ymm1")_,out("ymm2")_,out("ymm3")_,out("ymm4")_,out("ymm5")_,
            out("ymm6")_,out("ymm7")_,out("ymm8")_,out("ymm9")_,out("ymm10")_,out("ymm11")_,
            options(nostack)
        )
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn run() {
        for n in [256, 2048, 16384, 131072, 1440000] {
            let mut seed = 153u32;
            let mut rand = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as f32 / u32::MAX as f32
            };
            let src: Vec<f32> = (0..n + 3).map(|_| rand() * 2. - 1.).collect();
            let frac: Vec<f32> = (0..n).map(|_| rand()).collect();
            let mut dest = vec![0f32; n];
            llvm(&src, &frac, &mut dest);
            let reference = dest.clone();
            assembly(&src, &frac, &mut dest);
            assert!(reference
                .iter()
                .zip(&dest)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            let loops = 12_000_000 / n;
            let mut samples = [Vec::new(), Vec::new()];
            for rep in 0..13 {
                for which in [rep % 2, (rep + 1) % 2] {
                    let start = Instant::now();
                    for _ in 0..loops {
                        if which == 0 {
                            llvm(black_box(&src), black_box(&frac), black_box(&mut dest))
                        } else {
                            assembly(black_box(&src), black_box(&frac), black_box(&mut dest))
                        }
                        black_box(&dest);
                    }
                    samples[which].push(start.elapsed().as_secs_f64() * 1e9 / (n * loops) as f64);
                }
            }
            let wins = samples[0]
                .iter()
                .zip(&samples[1])
                .filter(|(a, b)| a > b)
                .count();
            for v in &mut samples {
                v.sort_by(f64::total_cmp);
            }
            println!(
            "{} frames, ns/sample LLVM {:.3}, AVX2 {:.3}, speedup {:.3}x, wins {}/13, bit exact",
            n,
            samples[0][6],
            samples[1][6],
            samples[0][6] / samples[1][6],
            wins
        );
        }
    }
}
