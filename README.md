# dseg

A standalone C++23 CPU library for webcam portrait segmentation, background blur
and background replacement. It runs PaddleSeg PP-HumanSegV2-Lite without an ML
runtime. The static CMake target is `dseg::dseg`.

## Use in a project

```cmake
add_subdirectory(dseg)
target_link_libraries(camera PRIVATE dseg::dseg)
```

Create one segmenter and compositor per stream. The segmenter decodes the model
once and owns the resulting weights. The caller can release the file bytes
after creation.

```cpp
#include <dseg/segmenter.hpp>
#include <dseg/compositor.hpp>

std::expected<std::span<const uint8_t>, std::string>
blur_frame(dseg::Segmenter& segmenter, dseg::Compositor& compositor, dseg::RgbaView frame) {
    auto mask = segmenter.process(frame.pixels, frame.width, frame.height, frame.stride);
    if (!mask)
        return std::unexpected(mask.error());
    return compositor.blur(frame, *mask);
}
```

- Pass the model as a `std::span<const std::byte>` to `dseg::Segmenter::create`.
  Check the returned `std::expected` before using its `std::unique_ptr`.
- Supply RGBA bytes with a positive byte stride. Convert BGRA by swapping red
  and blue before inference. The model consumes normalized RGB planes at
  256 x 144. Its output is a row-major float foreground probability mask of
  36,864 elements. The compositor emits tightly packed opaque RGBA.
- Use `replace(frame, mask, background)` for a center-cropped replacement.
  Both effects apply guided filtering and motion-aware temporal smoothing.
  Call `reset()` on stream changes. For external compositing, use
  `refine_mask` and `blur_background_rgba` with a preview up to 320 x 320.
- Returned spans borrow internal storage. Consume or copy them before the
  next call on that instance. Separate instances can run concurrently.

## Model

The binary is ignored by Git. Supply `DSEG_MODEL_FILE` or set `DSEG_MODEL_URL`
to a raw `.dseg` file for a build-directory download. The local path takes
priority. CMake verifies either source against `DSEG_MODEL_SHA256`, which
defaults to the SHA-256 in [model_version](model_version). This check applies
to the development tools. Applications loading bytes at runtime should
verify their own model provenance.

The pinned `portrait_pp_humansegv2_lite.dseg` is 1,852,336 bytes. Its v1 graph
has 114 operators and nine activation slots. It stores binary16 convolution
weights and binary32 biases. Parsing checks exact file length, shapes,
operator inputs, slot lifetimes, weight ranges and finite values before
inference. Limits include 4,096 tensors, 4,096 operations, 256 slots,
4 million elements per tensor and 8 million elements in the activation arena.

To reproduce the model offline, obtain the
[PaddleSeg portrait inference archive](https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/portrait_pp_humansegv2_lite_256x144_smaller/portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip).
The converter verifies the input archive and both Paddle files. In a Python
environment with NumPy, ONNX, ONNX Runtime and paddle2onnx 1.3.1, run

```sh
python3 scripts/convert_selfie_model.py /path/to/portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip
sha256sum portrait_pp_humansegv2_lite.dseg
cat model_version
```

The code uses the MIT license. The converted [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg)
model is separately licensed under Apache-2.0. See [LICENSE](LICENSE).

## Build and validate

Use CMake 3.21 or newer and a C++23 standard library with `std::expected`.

```sh
model=/absolute/path/to/portrait_pp_humansegv2_lite.dseg
for toolchain in gcc clang; do
    compiler=g++
    if [ "$toolchain" = clang ]; then compiler=clang++; fi
    dir=build-$toolchain
    cmake -S . -B "$dir" -G Ninja -DCMAKE_CXX_COMPILER="$compiler" \
        -DCMAKE_BUILD_TYPE=Release -DDSEG_REQUIRE_Z3=ON -DDSEG_MODEL_FILE="$model"
    cmake --build "$dir" -j 12
    ctest --test-dir "$dir" --output-on-failure --verbose
    "./$dir/bench_dseg" --assert-speedup
done
for sanitizer in SANITIZERS TSAN; do
    dir=build-$sanitizer
    cmake -S . -B "$dir" -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDSEG_ENABLE_${sanitizer}=ON \
        -DDSEG_BUILD_BENCH=OFF -DDSEG_MODEL_FILE="$model"
    cmake --build "$dir" -j 12
    ctest --test-dir "$dir" --output-on-failure --verbose
done
```

`DSEG_BUILD_TESTS` and `DSEG_BUILD_BENCH` default on for top-level builds.
Either enables `DSEG_ENABLE_TEST_HOOKS` for the process-wide override API in
`dseg/test_hooks.hpp`. All other switches default off. Without a model, tests
use a synthetic one-layer graph and the benchmark skips inference.
`DSEG_ENABLE_SANITIZERS` enables ASan and UBSan together. Use a separate
build tree for `DSEG_ENABLE_TSAN`.

x86-64 uses an SSE2 baseline. CPUID and XCR0 select separately compiled
AVX2+FMA or AVX-512F+VL implementations when the CPU and OS support them.
ARM64 uses NEON, Emscripten uses SIMD128 and other targets use scalar kernels.

### Benchmarks (1080p, single-thread CPU time)

Measured on AMD Ryzen 9 7900X (Zen 4, AVX-512F+VL, Clang 21 Release,
`portrait_pp_humansegv2_lite.dseg`, median of 3 interleaved rounds):

| Workload | Baseline (SSE2) | AVX2+FMA | AVX-512F+VL | AVX-512 vs Base |
| :--- | ---: | ---: | ---: | ---: |
| 1x1 conv 32 to 64 | 393.6 us | 136.2 us | 86.4 us | 4.55x |
| 3x3 depthwise | 254.5 us | 36.3 us | 35.0 us | 7.28x |
| Replace (1080p) | 9,069.0 us | 3,042.6 us | 3,001.9 us | 3.02x |
| Blur (1080p) | 9,765.5 us | 6,793.7 us | 6,725.5 us | 1.45x |
| Inference (256x144) | 25,505.8 us | 6,369.6 us | 5,063.9 us | 5.04x |
| Inference + replace | 34,651.4 us | 9,894.2 us | 8,629.3 us | 4.02x |
| Inference + blur | 35,041.2 us | 13,602.4 us | 12,611.2 us | 2.78x |

### Five validation layers

1. Unix guard pages test both buffer ends, odd strides, vector tails,
   read-only inputs, canaries and NaN-prefilled float outputs. Parser checks
   include truncation, bit mutations, overflow and stale tensor references.
2. Differential tests compare every supported backend against baseline,
   exercise guided filtering, temporal sequences, blur and replacement, and
   check four independent streams for exact reproducibility. The tolerance
   is 0.0005 for masks and one byte level for images.
3. On supported Unix hosts Python and objdump inspect uninstrumented archive
   members. The x86 check decodes VEX and EVEX prefixes, checks dispatch
   symbols and ISA boundaries, and reports normalized assembly SHA-256
   signatures. The ARM64 check looks for NEON instructions.
4. RTCD tests synchronize four cold starts and check Linux x86-64 CPU flags.
   The 1080p benchmark uses process CPU time and three interleaved rounds.
   The explicit speed gate requires 1.35x for pointwise convolution and
   inference, 1.10x for depthwise convolution and 1.05x for each complete
   pipeline relative to baseline. Standalone resize, blur and replacement
   timings are reported separately.
5. Python `z3-solver` enables proofs automatically. `DSEG_REQUIRE_Z3=ON`
   fails configuration if the bindings are missing. Proofs cover packed
   pixels, conversion, exponent checks, `fp16_to_fp32` IEEE-754 decoding,
   stride-2 lane selection and 16-float load bounds, `horizontal_blur_impl`
   bounds, `validate(RgbaView)` 64-bit overflow safety, `coordinate()`
   IEEE-754 bounds, `Segmenter` slot liveness/non-aliasing and tensor
   overflow guards, and the exact Q8 subset of blending and rounding. Each
   proof requires a counterexample for a deliberately incorrect
   implementation. General floating-point pipeline accuracy is tested
   numerically.
