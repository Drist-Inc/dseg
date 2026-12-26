#include "kernels.hpp"
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

using namespace test;

namespace {
    bool right;
    size_t gap;
    const size_t page = sysconf(_SC_PAGESIZE);

    template<class T>
    class Guard : public std::span<T> {
        size_t bytes;
        uint8_t* mem;

    public:
        explicit Guard(size_t count) {
            const size_t size = count * sizeof(T), offset = gap * sizeof(T);
            bytes = ((size + offset + page - 1) / page) * page;
            auto* map =
                static_cast<uint8_t*>(mmap(nullptr, bytes + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            CHECK(map != MAP_FAILED);
            mem = map + page;
            CHECK(mprotect(mem, bytes, PROT_READ | PROT_WRITE) == 0);
            std::memset(mem, 0xa5, bytes);
            auto* start = mem + (right ? bytes - size - offset : offset);
            static_cast<std::span<T>&>(*this) = {reinterpret_cast<T*>(start), count};
            if constexpr (std::is_same_v<T, float>)
                std::fill(this->begin(), this->end(), nan_value);
        }
        Guard(const Guard&) = delete;
        void read_only() { CHECK(mprotect(mem, bytes, PROT_READ) == 0); }
        ~Guard() {
            auto* start = reinterpret_cast<uint8_t*>(this->data());
            auto canary = [](auto b) { return b == 0xa5; };
            CHECK(std::all_of(mem, start, canary));
            CHECK(std::all_of(start + this->size_bytes(), mem + bytes, canary));
            CHECK(munmap(mem - page, bytes + 2 * page) == 0);
        }
    };

    void parser() {
        auto valid = tiny_model();
        CHECK(Segmenter::create(valid));
        CHECK(!Segmenter::create({}));
        right = true;
        gap = 0;
        for (size_t n = 1; n < valid.size(); ++n) {
            Guard<std::byte> partial(n);
            std::copy_n(valid.begin(), n, partial.begin());
            partial.read_only();
            CHECK(!Segmenter::create(partial));
        }
        auto trailing = valid;
        trailing.push_back(std::byte{});
        CHECK(!Segmenter::create(trailing));
        auto reject = [&](int pos, uint32_t v, int bytes = 4) {
            auto bad = valid;
            put(bad, pos, v, bytes);
            CHECK(!Segmenter::create(bad));
        };
        for (int p : {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 84, 96, 100, 104, 108, 112})
            reject(p, UINT32_MAX);
        for (int p : {16, 20, 24, 36, 44, 48, 52, 56, 60, 64, 68, 88, 92, 96, 104}) reject(p, 0);
        for (int p : {72, 74, 75, 76, 77, 82}) reject(p, 0, 1);
        for (int p : {72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82}) reject(p, 255, 1);
        for (int p : {116, 120, 130})
            for (auto v : {0x7f800000u, 0xff800000u, 0x7fc00000u}) reject(p, v);
        for (int p : {124, 126, 128})
            for (auto v : {0x7c00, 0xfc00, 0x7e00}) reject(p, v, 2);
        auto extra = valid;
        extra.reserve(extra.size() + 32);
        extra.insert(extra.begin() + 72, 32, std::byte{});
        put(extra, 16, 4);
        put(extra, 20, 4);
        for (int pos : {72, 88}) {
            put(extra, pos, pos == 72 ? 2 : 3);
            put(extra, pos + 4, 1);
            put(extra, pos + 8, 2000);
            put(extra, pos + 12, 2000);
        }
        CHECK(!Segmenter::create(extra)); // arena cap
        put(extra, 76, 111620);
        put(extra, 80, 384773);
        put(extra, 84, 429509837); // 2^64 + 4
        CHECK(!Segmenter::create(extra));

        // Two ReLU results reuse slot 2. A later read must name the current occupant.
        extra = valid;
        extra.reserve(extra.size() + 32 + 104);
        extra.insert(extra.begin() + 72, 32, std::byte{});
        put(extra, 16, 4);
        put(extra, 20, 3);
        put(extra, 24, 3);
        for (int p : {72, 88}) {
            put(extra, p, 2);
            put(extra, p + 4, 3);
            put(extra, p + 8, 144);
            put(extra, p + 12, 256);
        }
        extra.insert(extra.begin() + 104, 104, std::byte{});
        for (int p : {104, 156}) {
            put(extra, p, 2);
            put(extra, p + 16, UINT32_MAX);
            put(extra, p + 20, UINT32_MAX);
            put(extra, p + 24, p == 104 ? 2 : 3);
        }
        put(extra, 220, 3);
        CHECK(Segmenter::create(extra));
        auto invalid_graph = [&](size_t offset, uint32_t value) {
            auto bad = extra;
            put(bad, offset, value);
            CHECK(!Segmenter::create(bad));
        };
        invalid_graph(220, 2);  // overwritten input
        invalid_graph(116, 3);  // forward reference
        invalid_graph(168, 2);  // same slot as output
        invalid_graph(180, 2);  // duplicate output
        invalid_graph(120, 0);  // unexpected second input
        invalid_graph(108, 1);  // unexpected stride
        invalid_graph(110, 1);  // unexpected padding
        invalid_graph(104, 6);  // missing Add operand
        invalid_graph(104, 9);  // pooling with zero kernel and stride
        invalid_graph(104, 11); // incompatible channel count
        invalid_graph(104, 8);  // wrong global pooling shape
        invalid_graph(104, 10); // missing Concat operand

        // Exercise every single-bit mutation, including valid altered weights.
        for (size_t bit = 0; bit < 8 * valid.size(); ++bit) {
            auto data = valid;
            data[bit / 8] ^= std::byte(1u << (bit % 8));
            if (auto seg = Segmenter::create(data)) {
                const std::array<uint8_t, 4> sample{200, 10, 120, 255};
                auto mask = (*seg)->process(sample, 1, 1, 4);
                CHECK(mask);
                check_mask(*mask);
            }
        }
        std::puts("Parser passed truncations, malformed graphs, overflow cases and 1072 bit mutations");
    }

    void pipeline(std::span<const std::byte> model, int w, int h) {
        Guard<std::byte> blob(model.size());
        std::ranges::copy(model, blob.begin());
        blob.read_only();
        auto seg = Segmenter::create(blob);
        CHECK(seg);
        auto seg_q8 = Segmenter::create(blob, {.quantize_int8 = true});
        CHECK(seg_q8);
        const int stride = 4 * w + 5;
        Guard<uint8_t> bgra((h - 1) * stride + w * 4);
        pattern(bgra, 42);
        bgra.read_only();
        RgbaView frame{bgra, w, h, stride};
        Guard<float> chw(3 * pixels), mask(pixels);
        CHECK(Segmenter::resize_input(bgra, w, h, stride, chw));
        for (float v : chw) CHECK(v >= -1.00001F && v <= 1.00001F);
        auto prediction = (*seg)->process(bgra, w, h, stride);
        CHECK(prediction);
        check_mask(*prediction);
        auto prediction_q8 = (*seg_q8)->process(bgra, w, h, stride);
        CHECK(prediction_q8);
        check_mask(*prediction_q8);
        std::ranges::copy(*prediction, mask.begin());
        mask.read_only();
        Compositor comp;
        auto refined = comp.refine_mask(frame, mask);
        CHECK(refined);
        check_mask(*refined);
        for (int mode = 0; mode < 3; ++mode) {
            auto out = mode == 0   ? comp.blur(frame, mask)
                       : mode == 1 ? comp.replace(frame, mask, frame)
                                   : comp.blur_background_rgba(frame, mask);
            CHECK(out);
            check_image(*out, w * h);
        }
        {
            const int dst_stride = 4 * w + 7;
            Guard<uint8_t> dst((h - 1) * dst_stride + w * 4);
            RgbaMutView dst_view{dst, w, h, dst_stride};
            CHECK(comp.blur_into(frame, mask, dst_view));
            CHECK(comp.replace_into(frame, mask, frame, dst_view));
            auto coeffs = comp.compute_guided_coeffs(frame, mask, false);
            CHECK(coeffs);
            Guard<uint16_t> rg16f(Compositor::kGuidedCoeffsRg16fElements);
            CHECK(Compositor::pack_guided_coeffs_rg16f(*coeffs, rg16f));
            Guard<uint16_t> r16f_a(Compositor::kGuidedCoeffPlaneElements);
            Guard<uint16_t> r16f_b(Compositor::kGuidedCoeffPlaneElements);
            CHECK(Compositor::pack_guided_coeffs_r16f_planes(*coeffs, r16f_a, r16f_b));
            auto gpu_bg = comp.blur_background_for_gpu(frame, mask);
            CHECK(gpu_bg);
            check_image(gpu_bg->pixels, gpu_bg->width * gpu_bg->height);
        }
        CHECK(!(*seg)->process(bgra, w, h, stride - 6));
        CHECK(!(*seg)->process(bgra, INT32_MAX, INT32_MAX, INT32_MAX));
        CHECK(!Segmenter::resize_input(bgra, w, h, stride, chw.subspan(1)));
        CHECK(!comp.blur(frame, mask.subspan(1)));
        CHECK(!comp.replace(frame, mask, {bgra, 1, INT32_MAX, INT32_MAX}));
        CHECK(!comp.refine_mask({bgra.subspan(1), w, h, stride}, mask));
    }
} // namespace

int main() {
    parser();
    auto real = model();
    for (auto backend : backends()) {
        set_simd_backend_override(backend);
        for (bool end : {false, true})
            for (size_t offset : {0, 1, 2, 3, 4, 7}) {
                right = end;
                gap = offset;
                for (int w : {1, 3, 7, 8, 9, 15, 16, 17, 33, 48, 65})
                    kernels<Guard>(get_effects_ops(), w, w == 1 ? 1 : 7, 1, [](auto, auto) {});
                pipeline(offset == 0 ? real : tiny_model(), offset == 1 ? 1 : 37, offset == 1 ? 1 : 13);
            }
    }
    std::puts("Guard pages passed for all kernels and pipeline, both edges and six offsets");
}
