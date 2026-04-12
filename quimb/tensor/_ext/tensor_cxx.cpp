#include <chrono>
#include <algorithm>
#include <complex>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using SteadyClock = std::chrono::steady_clock;

// ---- BLAS/LAPACK backend selection ----
// When USE_MKL is defined, we call standard LAPACKE_*/cblas_* symbols
// provided by libmkl_rt.so. Otherwise we call scipy_* symbols provided
// by scipy's bundled OpenBLAS. Both backends share the same C ABI
// (int params, std::complex<double> pointers), so we use a single set
// of extern declarations with a name prefix controlled by macro.

#ifdef USE_MKL
  #define BLAS_PREFIX(x) x          // MKL: LAPACKE_zgesdd, cblas_zgemm
#else
  #define BLAS_PREFIX(x) scipy_##x  // OpenBLAS: scipy_LAPACKE_zgesdd, scipy_cblas_zgemm
#endif

extern "C" int BLAS_PREFIX(LAPACKE_zgesdd)(
    int matrix_layout, char jobz, int m, int n,
    std::complex<double>* a, int lda,
    double* s,
    std::complex<double>* u, int ldu,
    std::complex<double>* vt, int ldvt
);
extern "C" int BLAS_PREFIX(LAPACKE_zgeqrf)(
    int matrix_layout, int m, int n,
    std::complex<double>* a, int lda,
    std::complex<double>* tau
);
extern "C" int BLAS_PREFIX(LAPACKE_zungqr)(
    int matrix_layout, int m, int n, int k,
    std::complex<double>* a, int lda,
    const std::complex<double>* tau
);
extern "C" int BLAS_PREFIX(LAPACKE_zgelqf)(
    int matrix_layout, int m, int n,
    std::complex<double>* a, int lda,
    std::complex<double>* tau
);
extern "C" int BLAS_PREFIX(LAPACKE_zunglq)(
    int matrix_layout, int m, int n, int k,
    std::complex<double>* a, int lda,
    const std::complex<double>* tau
);
extern "C" void BLAS_PREFIX(cblas_zgemm)(
    int order, int transa, int transb,
    int m, int n, int k,
    const void* alpha, const void* a, int lda,
    const void* b, int ldb,
    const void* beta, void* c, int ldc
);

// Clean up the macro – callers use the prefixed names directly.
#undef BLAS_PREFIX
// Redefine as an alias so all call sites (scipy_LAPACKE_zgesdd etc.)
// continue to compile unchanged regardless of backend.
#ifdef USE_MKL
  #define scipy_LAPACKE_zgesdd  LAPACKE_zgesdd
  #define scipy_LAPACKE_zgeqrf  LAPACKE_zgeqrf
  #define scipy_LAPACKE_zungqr  LAPACKE_zungqr
  #define scipy_LAPACKE_zgelqf  LAPACKE_zgelqf
  #define scipy_LAPACKE_zunglq  LAPACKE_zunglq
  #define scipy_cblas_zgemm     cblas_zgemm
#endif

constexpr int LAPACK_ROW_MAJOR = 101;
constexpr int CBLAS_ROW_MAJOR = 101;
constexpr int CBLAS_NO_TRANS = 111;

py::tuple axis_map(const py::tuple& source, const py::tuple& target) {
    py::dict locs;
    const auto n = py::len(source);
    for (py::ssize_t i = 0; i < n; ++i) {
        locs[source[i]] = py::int_(i);
    }

    py::tuple result(py::len(target));
    const auto m = py::len(target);
    for (py::ssize_t i = 0; i < m; ++i) {
        result[i] = locs[target[i]];
    }
    return result;
}

static std::size_t product(const std::vector<py::ssize_t>& dims, std::size_t begin, std::size_t end) {
    std::size_t out = 1;
    for (std::size_t i = begin; i < end; ++i) {
        out *= static_cast<std::size_t>(dims[i]);
    }
    return out;
}

static std::vector<py::ssize_t> tuple_to_vector(const py::tuple& t) {
    std::vector<py::ssize_t> out;
    out.reserve(py::len(t));
    for (auto item : t) {
        out.push_back(py::cast<py::ssize_t>(item));
    }
    return out;
}

struct LongRangeProfile {
    bool enabled = false;
    double forward_contract_s = 0.0;
    double forward_reshape_s = 0.0;
    double forward_svd_s = 0.0;
    double gate_contract_s = 0.0;
    double gate_pair_reorder_s = 0.0;
    double gate_gemm_s = 0.0;
    double gate_output_reorder_s = 0.0;
    double gate_svd_s = 0.0;
    std::size_t forward_svd_calls = 0;
    std::size_t forward_svd_full_keep = 0;
    std::size_t gate_svd_calls = 0;
    std::size_t gate_svd_full_keep = 0;
};

static bool profile_long_range_forward_enabled() {
    const char* value = std::getenv("QUIMB_TENSOR_CXX_PROFILE_LONG_RANGE_FORWARD");
    return (value != nullptr) && (std::string(value) == "1");
}

static const char* profile_long_range_forward_path() {
    const char* path = std::getenv("QUIMB_TENSOR_CXX_PROFILE_LONG_RANGE_FORWARD_FILE");
    if (path == nullptr || path[0] == '\0') {
        return "/tmp/quimb_long_range_forward_profile.log";
    }
    return path;
}

static std::vector<std::size_t> row_major_strides(const std::vector<py::ssize_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    if (shape.empty()) {
        return strides;
    }
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * static_cast<std::size_t>(shape[i + 1]);
    }
    return strides;
}

static double tensor_cxx_full_keep_precheck_min_aspect() {
    static const double value = []() {
        const char* raw = std::getenv("QUIMB_TENSOR_CXX_FULL_KEEP_PRECHECK_MIN_ASPECT");
        if (raw == nullptr || raw[0] == '\0') {
            return 2.0;
        }
        char* end = nullptr;
        auto parsed = std::strtod(raw, &end);
        if (end == raw) {
            return 2.0;
        }
        return std::max(1.0, parsed);
    }();
    return value;
}

template <typename T>
static std::vector<T> permute_copy_to_contiguous(
    const T* src,
    const std::vector<py::ssize_t>& src_shape,
    const std::vector<py::ssize_t>& src_strides_elem,
    const std::vector<py::ssize_t>& order
) {
    std::vector<py::ssize_t> out_shape(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        out_shape[i] = src_shape[order[i]];
    }
    const std::size_t total = product(out_shape, 0, out_shape.size());
    std::vector<T> out(total);
    std::vector<py::ssize_t> multi(order.size(), 0);
    for (std::size_t linear = 0; linear < total; ++linear) {
        std::size_t src_offset = 0;
        for (std::size_t ax = 0; ax < order.size(); ++ax) {
            src_offset += static_cast<std::size_t>(multi[ax]) *
                static_cast<std::size_t>(src_strides_elem[order[ax]]);
        }
        out[linear] = src[src_offset];
        for (std::ptrdiff_t ax = static_cast<std::ptrdiff_t>(order.size()) - 1; ax >= 0; --ax) {
            if (++multi[ax] < out_shape[ax]) {
                break;
            }
            multi[ax] = 0;
        }
    }
    return out;
}

static bool is_identity_order(const std::vector<py::ssize_t>& order) {
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i] != static_cast<py::ssize_t>(i)) {
            return false;
        }
    }
    return true;
}

template <typename T>
static bool is_row_major_contiguous(
    const std::vector<py::ssize_t>& shape,
    const std::vector<py::ssize_t>& strides_elem
) {
    if (shape.empty()) {
        return true;
    }
    std::size_t expected = 1;
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(shape.size()) - 1; i >= 0; --i) {
        if (strides_elem[i] != static_cast<py::ssize_t>(expected)) {
            return false;
        }
        expected *= static_cast<std::size_t>(shape[i]);
    }
    return true;
}

template <typename T>
static py::array_t<T> permute_copy_from_contiguous(
    const std::vector<T>& src,
    const std::vector<py::ssize_t>& src_shape,
    const std::vector<py::ssize_t>& order
) {
    std::vector<py::ssize_t> out_shape(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        out_shape[i] = src_shape[order[i]];
    }
    py::array_t<T> out(out_shape);
    auto out_info = out.request();
    auto* out_ptr = static_cast<T*>(out_info.ptr);
    const auto src_strides = row_major_strides(src_shape);
    const std::size_t total = product(out_shape, 0, out_shape.size());
    std::vector<py::ssize_t> out_multi(order.size(), 0);
    std::vector<py::ssize_t> src_multi(src_shape.size(), 0);
    for (std::size_t linear = 0; linear < total; ++linear) {
        std::fill(src_multi.begin(), src_multi.end(), 0);
        for (std::size_t ax = 0; ax < order.size(); ++ax) {
            src_multi[order[ax]] = out_multi[ax];
        }
        std::size_t src_offset = 0;
        for (std::size_t ax = 0; ax < src_shape.size(); ++ax) {
            src_offset += static_cast<std::size_t>(src_multi[ax]) * src_strides[ax];
        }
        out_ptr[linear] = src[src_offset];
        for (std::ptrdiff_t ax = static_cast<std::ptrdiff_t>(out_shape.size()) - 1; ax >= 0; --ax) {
            if (++out_multi[ax] < out_shape[ax]) {
                break;
            }
            out_multi[ax] = 0;
        }
    }
    return out;
}

static std::size_t choose_keep(
    const std::vector<double>& s,
    double cutoff,
    int cutoff_mode,
    int max_bond
) {
    std::size_t keep = s.size();
    if ((max_bond > 0) && (static_cast<std::size_t>(max_bond) < keep)) {
        keep = static_cast<std::size_t>(max_bond);
    }
    if (!(cutoff >= 0.0) || s.empty()) {
        return std::max<std::size_t>(1, keep);
    }

    auto apply_limit = [&](std::size_t candidate) {
        keep = std::min(keep, candidate);
    };

    if (cutoff_mode == 1) {  // abs
        std::size_t candidate = 0;
        while ((candidate < s.size()) && (s[candidate] > cutoff)) {
            ++candidate;
        }
        apply_limit(candidate);
    } else if (cutoff_mode == 2) {  // rel
        const double threshold = cutoff * s.front();
        std::size_t candidate = 0;
        while ((candidate < s.size()) && (s[candidate] > threshold)) {
            ++candidate;
        }
        apply_limit(candidate);
    } else {
        std::vector<double> vals(s.size());
        if ((cutoff_mode == 3) || (cutoff_mode == 4)) {
            for (std::size_t i = 0; i < s.size(); ++i) vals[i] = s[i] * s[i];
        } else {
            vals = s;
        }
        double threshold = cutoff;
        if ((cutoff_mode == 4) || (cutoff_mode == 6)) {
            threshold *= std::accumulate(vals.begin(), vals.end(), 0.0);
        }
        double discarded = 0.0;
        std::size_t candidate = vals.size();
        while (candidate > 1 && discarded + vals[candidate - 1] <= threshold) {
            discarded += vals[candidate - 1];
            --candidate;
        }
        apply_limit(candidate);
    }

    return std::max<std::size_t>(1, keep);
}

struct SplitPairResult {
    std::vector<py::ssize_t> left_shape;
    std::vector<py::ssize_t> right_shape;
    std::vector<std::complex<double>> left_data;
    std::vector<std::complex<double>> right_data;
};

static SplitPairResult split_matrix_to_pair_result(
    std::vector<std::complex<double>>& a,
    int m,
    int n,
    const std::vector<py::ssize_t>& left_shape,
    const std::vector<py::ssize_t>& right_shape,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm,
    LongRangeProfile* profile = nullptr,
    bool gate_stage = false
) {
    const int minmn = std::min(m, n);
    const double aspect =
        static_cast<double>(std::max(m, n)) / static_cast<double>(std::min(m, n));
    if ((absorb != 0) && (aspect >= tensor_cxx_full_keep_precheck_min_aspect())) {
        std::vector<std::complex<double>> a_vals = a;
        std::vector<double> s_only(minmn);
        std::vector<std::complex<double>> dummy_u(1);
        std::vector<std::complex<double>> dummy_vh(1);
        const int values_info = scipy_LAPACKE_zgesdd(
            LAPACK_ROW_MAJOR,
            'N',
            m,
            n,
            a_vals.data(),
            n,
            s_only.data(),
            dummy_u.data(),
            1,
            dummy_vh.data(),
            1
        );
        if (values_info != 0) {
            throw std::runtime_error("lapacke_zgesdd(jobz=N) failed with info=" + std::to_string(values_info));
        }
        const std::size_t keep_only = choose_keep(s_only, cutoff, cutoff_mode, max_bond);
        if (profile != nullptr && profile->enabled) {
            if (gate_stage) {
                profile->gate_svd_calls += 1;
                if (keep_only == static_cast<std::size_t>(minmn)) {
                    profile->gate_svd_full_keep += 1;
                }
            } else {
                profile->forward_svd_calls += 1;
                if (keep_only == static_cast<std::size_t>(minmn)) {
                    profile->forward_svd_full_keep += 1;
                }
            }
        }
        if (keep_only == static_cast<std::size_t>(minmn)) {
            SplitPairResult out;
            out.left_shape = left_shape;
            out.left_shape.push_back(static_cast<py::ssize_t>(minmn));
            out.right_shape = {static_cast<py::ssize_t>(minmn)};
            out.right_shape.insert(out.right_shape.end(), right_shape.begin(), right_shape.end());

            if (absorb == -1) {
                std::vector<std::complex<double>> tau(minmn);
                std::vector<std::complex<double>> fact = a;
                const int info_lq = scipy_LAPACKE_zgelqf(
                    LAPACK_ROW_MAJOR, m, n, fact.data(), n, tau.data()
                );
                if (info_lq != 0) {
                    throw std::runtime_error("lapacke_zgelqf failed with info=" + std::to_string(info_lq));
                }
                out.left_data.assign(static_cast<std::size_t>(m) * minmn, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < m; ++i) {
                    const int jmax = std::min(i, minmn - 1);
                    for (int j = 0; j <= jmax; ++j) {
                        out.left_data[static_cast<std::size_t>(i) * minmn + static_cast<std::size_t>(j)] =
                            fact[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)];
                    }
                }
                out.right_data.assign(static_cast<std::size_t>(minmn) * n, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < minmn; ++i) {
                    std::copy_n(
                        fact.data() + static_cast<std::size_t>(i) * n,
                        static_cast<std::size_t>(n),
                        out.right_data.data() + static_cast<std::size_t>(i) * n
                    );
                }
                const int info_q = scipy_LAPACKE_zunglq(
                    LAPACK_ROW_MAJOR, minmn, n, minmn, out.right_data.data(), n, tau.data()
                );
                if (info_q != 0) {
                    throw std::runtime_error("lapacke_zunglq failed with info=" + std::to_string(info_q));
                }
                return out;
            }

            if (absorb == 1) {
                std::vector<std::complex<double>> tau(minmn);
                std::vector<std::complex<double>> fact = a;
                const int info_qr = scipy_LAPACKE_zgeqrf(
                    LAPACK_ROW_MAJOR, m, n, fact.data(), n, tau.data()
                );
                if (info_qr != 0) {
                    throw std::runtime_error("lapacke_zgeqrf failed with info=" + std::to_string(info_qr));
                }
                out.right_data.assign(static_cast<std::size_t>(minmn) * n, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < minmn; ++i) {
                    for (int j = i; j < n; ++j) {
                        out.right_data[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] =
                            fact[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)];
                    }
                }
                out.left_data.assign(static_cast<std::size_t>(m) * minmn, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < minmn; ++j) {
                        out.left_data[static_cast<std::size_t>(i) * minmn + static_cast<std::size_t>(j)] =
                            fact[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)];
                    }
                }
                const int info_q = scipy_LAPACKE_zungqr(
                    LAPACK_ROW_MAJOR, m, minmn, minmn, out.left_data.data(), minmn, tau.data()
                );
                if (info_q != 0) {
                    throw std::runtime_error("lapacke_zungqr failed with info=" + std::to_string(info_q));
                }
                return out;
            }
        }
    }

    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(static_cast<std::size_t>(m) * minmn);
    std::vector<std::complex<double>> vh(static_cast<std::size_t>(minmn) * n);

    const int info = scipy_LAPACKE_zgesdd(
        LAPACK_ROW_MAJOR,
        'S',
        m,
        n,
        a.data(),
        n,
        s.data(),
        u.data(),
        minmn,
        vh.data(),
        n
    );
    if (info != 0) {
        throw std::runtime_error("lapacke_zgesdd failed with info=" + std::to_string(info));
    }

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);
    if (profile != nullptr && profile->enabled && absorb == 0) {
        if (gate_stage) {
            profile->gate_svd_calls += 1;
            if (keep == static_cast<std::size_t>(minmn)) {
                profile->gate_svd_full_keep += 1;
            }
        } else {
            profile->forward_svd_calls += 1;
            if (keep == static_cast<std::size_t>(minmn)) {
                profile->forward_svd_full_keep += 1;
            }
        }
    }

    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    SplitPairResult out;
    out.left_shape = left_shape;
    out.left_shape.push_back(static_cast<py::ssize_t>(keep));
    out.right_shape = {static_cast<py::ssize_t>(keep)};
    out.right_shape.insert(out.right_shape.end(), right_shape.begin(), right_shape.end());
    out.left_data.resize(static_cast<std::size_t>(m) * keep);
    out.right_data.resize(keep * static_cast<std::size_t>(n));

    for (std::size_t k = 0; k < keep; ++k) {
        const double sval = s[k] * scale;
        const double factor_left =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == -1) ? sval : 1.0;
        const double factor_right =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == 1) ? sval : 1.0;
        for (int r = 0; r < m; ++r) {
            out.left_data[static_cast<std::size_t>(r) * keep + k] =
                u[static_cast<std::size_t>(r) * minmn + k] * factor_left;
        }
        for (int c = 0; c < n; ++c) {
            out.right_data[k * static_cast<std::size_t>(n) + static_cast<std::size_t>(c)] =
                vh[k * static_cast<std::size_t>(n) + static_cast<std::size_t>(c)] * factor_right;
        }
    }

    return out;
}

static void apply_gate_to_pair_matrix_into(
    const std::vector<std::complex<double>>& temp,
    const std::vector<std::complex<double>>& gate_data,
    py::ssize_t left_env,
    py::ssize_t di,
    py::ssize_t dj,
    py::ssize_t right_env,
    py::ssize_t do_l,
    py::ssize_t do_r,
    std::vector<std::complex<double>>& pair_mat,
    std::vector<std::complex<double>>& gate_out,
    std::vector<std::complex<double>>& a,
    LongRangeProfile* profile = nullptr
) {
    const std::size_t in_size = static_cast<std::size_t>(di) * static_cast<std::size_t>(dj);
    const std::size_t out_size = static_cast<std::size_t>(do_l) * static_cast<std::size_t>(do_r);
    const std::size_t pair_cols = static_cast<std::size_t>(left_env) * static_cast<std::size_t>(right_env);

    auto stage_start = SteadyClock::now();
    pair_mat.resize(in_size * pair_cols);
    for (std::size_t l = 0; l < static_cast<std::size_t>(left_env); ++l) {
        for (std::size_t il = 0; il < static_cast<std::size_t>(di); ++il) {
            for (std::size_t ir = 0; ir < static_cast<std::size_t>(dj); ++ir) {
                const std::size_t row = il * static_cast<std::size_t>(dj) + ir;
                const std::size_t temp_offset =
                    ((l * static_cast<std::size_t>(di) + il) * static_cast<std::size_t>(dj) + ir) *
                    static_cast<std::size_t>(right_env);
                const std::size_t pair_offset =
                    row * pair_cols + l * static_cast<std::size_t>(right_env);
                std::copy_n(
                    temp.data() + temp_offset,
                    static_cast<std::size_t>(right_env),
                    pair_mat.data() + pair_offset
                );
            }
        }
    }
    if (profile != nullptr && profile->enabled) {
        profile->gate_pair_reorder_s += std::chrono::duration<double>(
            SteadyClock::now() - stage_start
        ).count();
    }

    gate_out.resize(out_size * pair_cols);
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    stage_start = SteadyClock::now();
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        static_cast<int>(out_size),
        static_cast<int>(pair_cols),
        static_cast<int>(in_size),
        &alpha,
        gate_data.data(),
        static_cast<int>(in_size),
        pair_mat.data(),
        static_cast<int>(pair_cols),
        &beta,
        gate_out.data(),
        static_cast<int>(pair_cols)
    );
    if (profile != nullptr && profile->enabled) {
        profile->gate_gemm_s += std::chrono::duration<double>(
            SteadyClock::now() - stage_start
        ).count();
    }

    const std::size_t rows = static_cast<std::size_t>(left_env) * static_cast<std::size_t>(do_l);
    const std::size_t cols = static_cast<std::size_t>(do_r) * static_cast<std::size_t>(right_env);
    stage_start = SteadyClock::now();
    a.resize(rows * cols);
    for (std::size_t l = 0; l < static_cast<std::size_t>(left_env); ++l) {
        for (std::size_t ol = 0; ol < static_cast<std::size_t>(do_l); ++ol) {
            const std::size_t row = l * static_cast<std::size_t>(do_l) + ol;
            for (std::size_t oor = 0; oor < static_cast<std::size_t>(do_r); ++oor) {
                const std::size_t gate_row = ol * static_cast<std::size_t>(do_r) + oor;
                const std::size_t gate_offset =
                    gate_row * pair_cols + l * static_cast<std::size_t>(right_env);
                const std::size_t out_offset =
                    row * cols + oor * static_cast<std::size_t>(right_env);
                std::copy_n(
                    gate_out.data() + gate_offset,
                    static_cast<std::size_t>(right_env),
                    a.data() + out_offset
                );
            }
        }
    }
    if (profile != nullptr && profile->enabled) {
        profile->gate_output_reorder_s += std::chrono::duration<double>(
            SteadyClock::now() - stage_start
        ).count();
    }
}

static std::vector<std::complex<double>> apply_gate_to_pair_matrix(
    const std::vector<std::complex<double>>& temp,
    const std::vector<std::complex<double>>& gate_data,
    py::ssize_t left_env,
    py::ssize_t di,
    py::ssize_t dj,
    py::ssize_t right_env,
    py::ssize_t do_l,
    py::ssize_t do_r
) {
    std::vector<std::complex<double>> pair_mat;
    std::vector<std::complex<double>> gate_out;
    std::vector<std::complex<double>> a;
    apply_gate_to_pair_matrix_into(
        temp,
        gate_data,
        left_env,
        di,
        dj,
        right_env,
        do_l,
        do_r,
        pair_mat,
        gate_out,
        a
    );
    return a;
}

static void reshape_swap_temp_to_matrix(
    const std::vector<std::complex<double>>& temp,
    std::vector<std::complex<double>>& matrix,
    std::size_t dl,
    std::size_t dpi,
    std::size_t dpj,
    std::size_t dr
) {
    const std::size_t cols = dpi * dr;
    constexpr std::size_t TILE_PI = 8;
    constexpr std::size_t TILE_PJ = 8;
    for (std::size_t l = 0; l < dl; ++l) {
        for (std::size_t pj0 = 0; pj0 < dpj; pj0 += TILE_PJ) {
            const std::size_t pj1 = std::min(dpj, pj0 + TILE_PJ);
            for (std::size_t pi0 = 0; pi0 < dpi; pi0 += TILE_PI) {
                const std::size_t pi1 = std::min(dpi, pi0 + TILE_PI);
                for (std::size_t pj = pj0; pj < pj1; ++pj) {
                    const std::size_t row = l * dpj + pj;
                    for (std::size_t pi = pi0; pi < pi1; ++pi) {
                        const std::size_t temp_row = l * dpi + pi;
                        const std::size_t temp_base = temp_row * (dpj * dr) + pj * dr;
                        const std::size_t out_base = row * cols + pi * dr;
                        std::copy_n(
                            temp.data() + temp_base,
                            dr,
                            matrix.data() + out_base
                        );
                    }
                }
            }
        }
    }
}

static py::tuple split_matrix_to_pair(
    std::vector<std::complex<double>> a,
    int m,
    int n,
    const std::vector<py::ssize_t>& left_shape,
    const std::vector<py::ssize_t>& right_shape,
    const std::vector<py::ssize_t>& left_target_axes,
    const std::vector<py::ssize_t>& right_target_axes,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    auto result = split_matrix_to_pair_result(
        a,
        m,
        n,
        left_shape,
        right_shape,
        absorb,
        cutoff,
        cutoff_mode,
        max_bond,
        renorm
    );

    auto left_p = permute_copy_from_contiguous(
        result.left_data, result.left_shape, left_target_axes
    );
    auto right_p = permute_copy_from_contiguous(
        result.right_data, result.right_shape, right_target_axes
    );
    return py::make_tuple(left_p, right_p);
}

static py::tuple adjacent_swap_split_standard(
    const std::vector<std::complex<double>>& ti_data,
    const std::vector<std::complex<double>>& tj_data,
    py::ssize_t left_env,
    py::ssize_t di,
    py::ssize_t bond,
    py::ssize_t dj,
    py::ssize_t right_env,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    const std::size_t rows = static_cast<std::size_t>(left_env) * static_cast<std::size_t>(dj);
    const std::size_t cols = static_cast<std::size_t>(di) * static_cast<std::size_t>(right_env);

    std::vector<std::complex<double>> temp(
        static_cast<std::size_t>(left_env) * static_cast<std::size_t>(di) *
        static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)
    );
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        static_cast<int>(static_cast<std::size_t>(left_env) * static_cast<std::size_t>(di)),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)),
        static_cast<int>(bond),
        &alpha,
        ti_data.data(),
        static_cast<int>(bond),
        tj_data.data(),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)),
        &beta,
        temp.data(),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env))
    );

    std::vector<std::complex<double>> a(rows * cols);
    for (std::size_t l = 0; l < static_cast<std::size_t>(left_env); ++l) {
        for (std::size_t pj = 0; pj < static_cast<std::size_t>(dj); ++pj) {
            const std::size_t row = l * static_cast<std::size_t>(dj) + pj;
            for (std::size_t pi = 0; pi < static_cast<std::size_t>(di); ++pi) {
                const std::size_t temp_row = l * static_cast<std::size_t>(di) + pi;
                const std::size_t temp_base =
                    temp_row * (static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)) +
                    pj * static_cast<std::size_t>(right_env);
                const std::size_t out_base = pi * static_cast<std::size_t>(right_env);
                for (std::size_t r = 0; r < static_cast<std::size_t>(right_env); ++r) {
                    a[row * cols + out_base + r] = temp[temp_base + r];
                }
            }
        }
    }

    auto result = split_matrix_to_pair_result(
        a,
        static_cast<int>(rows),
        static_cast<int>(cols),
        {left_env, dj},
        {di, right_env},
        absorb,
        cutoff,
        cutoff_mode,
        max_bond,
        renorm
    );
    py::array_t<std::complex<double>> left_arr(result.left_shape);
    py::array_t<std::complex<double>> right_arr(result.right_shape);
    std::copy(result.left_data.begin(), result.left_data.end(),
              static_cast<std::complex<double>*>(left_arr.request().ptr));
    std::copy(result.right_data.begin(), result.right_data.end(),
              static_cast<std::complex<double>*>(right_arr.request().ptr));
    return py::make_tuple(left_arr, right_arr);
}

static py::tuple adjacent_gate_split_standard(
    const std::vector<std::complex<double>>& ti_data,
    const std::vector<std::complex<double>>& tj_data,
    const std::vector<std::complex<double>>& gate_data,
    py::ssize_t left_env,
    py::ssize_t di,
    py::ssize_t bond,
    py::ssize_t dj,
    py::ssize_t right_env,
    py::ssize_t do_l,
    py::ssize_t do_r,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    std::vector<std::complex<double>> temp(
        static_cast<std::size_t>(left_env) * static_cast<std::size_t>(di) *
        static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)
    );
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        static_cast<int>(static_cast<std::size_t>(left_env) * static_cast<std::size_t>(di)),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)),
        static_cast<int>(bond),
        &alpha,
        ti_data.data(),
        static_cast<int>(bond),
        tj_data.data(),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env)),
        &beta,
        temp.data(),
        static_cast<int>(static_cast<std::size_t>(dj) * static_cast<std::size_t>(right_env))
    );

    std::vector<std::complex<double>> a = apply_gate_to_pair_matrix(
        temp,
        gate_data,
        left_env,
        di,
        dj,
        right_env,
        do_l,
        do_r
    );

    auto result = split_matrix_to_pair_result(
        a,
        static_cast<int>(static_cast<std::size_t>(left_env) * static_cast<std::size_t>(do_l)),
        static_cast<int>(static_cast<std::size_t>(do_r) * static_cast<std::size_t>(right_env)),
        {left_env, do_l},
        {do_r, right_env},
        absorb,
        cutoff,
        cutoff_mode,
        max_bond,
        renorm
    );
    py::array_t<std::complex<double>> left_arr(result.left_shape);
    py::array_t<std::complex<double>> right_arr(result.right_shape);
    std::copy(result.left_data.begin(), result.left_data.end(),
              static_cast<std::complex<double>*>(left_arr.request().ptr));
    std::copy(result.right_data.begin(), result.right_data.end(),
              static_cast<std::complex<double>*>(right_arr.request().ptr));
    return py::make_tuple(left_arr, right_arr);
}

py::tuple matrix_svd_split(
    py::array array_obj,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    auto info = array_obj.request();
    if (info.ndim != 2) {
        throw std::runtime_error("matrix_svd_split expects a rank-2 array.");
    }
    const int m = static_cast<int>(info.shape[0]);
    const int n = static_cast<int>(info.shape[1]);
    const int minmn = std::min(m, n);

    std::vector<py::ssize_t> src_shape = info.shape;
    std::vector<py::ssize_t> src_strides_elem;
    src_strides_elem.reserve(info.strides.size());
    for (auto stride : info.strides) {
        src_strides_elem.push_back(stride / static_cast<py::ssize_t>(sizeof(std::complex<double>)));
    }
    const auto* src_ptr = static_cast<std::complex<double>*>(info.ptr);
    std::vector<std::complex<double>> a;
    if (is_row_major_contiguous<std::complex<double>>(src_shape, src_strides_elem)) {
        a.assign(src_ptr, src_ptr + static_cast<std::size_t>(m) * n);
    } else {
        a = permute_copy_to_contiguous(
            src_ptr, src_shape, src_strides_elem, {0, 1}
        );
    }

    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(static_cast<std::size_t>(m) * minmn);
    std::vector<std::complex<double>> vh(static_cast<std::size_t>(minmn) * n);

    const int info_lapack = scipy_LAPACKE_zgesdd(
        LAPACK_ROW_MAJOR,
        'S',
        m,
        n,
        a.data(),
        n,
        s.data(),
        u.data(),
        minmn,
        vh.data(),
        n
    );
    if (info_lapack != 0) {
        throw std::runtime_error("lapacke_zgesdd failed with info=" + std::to_string(info_lapack));
    }

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);

    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    py::array_t<std::complex<double>> left({m, static_cast<int>(keep)});
    py::array_t<std::complex<double>> right({static_cast<int>(keep), n});
    auto left_view = left.mutable_unchecked<2>();
    auto right_view = right.mutable_unchecked<2>();

    for (std::size_t k = 0; k < keep; ++k) {
        const double sval = s[k] * scale;
        const double factor_left =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == -1) ? sval : 1.0;
        const double factor_right =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == 1) ? sval : 1.0;
        for (int r = 0; r < m; ++r) {
            left_view(r, static_cast<py::ssize_t>(k)) = u[static_cast<std::size_t>(r) * minmn + k] * factor_left;
        }
        for (int c = 0; c < n; ++c) {
            right_view(static_cast<py::ssize_t>(k), c) = vh[k * static_cast<std::size_t>(n) + c] * factor_right;
        }
    }

    return py::make_tuple(left, right);
}

py::tuple adjacent_swap_split(
    py::array ti_obj,
    py::array tj_obj,
    py::tuple ti_input_axes,
    py::tuple tj_input_axes,
    py::tuple ti_target_axes,
    py::tuple tj_target_axes,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    auto ti_info = ti_obj.request();
    auto tj_info = tj_obj.request();
    const auto* ti_ptr = static_cast<std::complex<double>*>(ti_info.ptr);
    const auto* tj_ptr = static_cast<std::complex<double>*>(tj_info.ptr);

    std::vector<py::ssize_t> ti_src_shape = ti_info.shape;
    std::vector<py::ssize_t> tj_src_shape = tj_info.shape;
    std::vector<py::ssize_t> ti_src_strides_elem;
    std::vector<py::ssize_t> tj_src_strides_elem;
    ti_src_strides_elem.reserve(ti_info.strides.size());
    tj_src_strides_elem.reserve(tj_info.strides.size());
    for (auto stride : ti_info.strides) {
        ti_src_strides_elem.push_back(stride / static_cast<py::ssize_t>(sizeof(std::complex<double>)));
    }
    for (auto stride : tj_info.strides) {
        tj_src_strides_elem.push_back(stride / static_cast<py::ssize_t>(sizeof(std::complex<double>)));
    }

    std::vector<py::ssize_t> ti_perm = tuple_to_vector(ti_input_axes);
    std::vector<py::ssize_t> tj_perm = tuple_to_vector(tj_input_axes);
    std::vector<std::complex<double>> ti_data;
    std::vector<std::complex<double>> tj_data;
    if (is_identity_order(ti_perm) &&
        is_row_major_contiguous<std::complex<double>>(ti_src_shape, ti_src_strides_elem)) {
        ti_data.assign(
            ti_ptr,
            ti_ptr + product(ti_src_shape, 0, ti_src_shape.size())
        );
    } else {
        ti_data = permute_copy_to_contiguous(
            ti_ptr, ti_src_shape, ti_src_strides_elem, ti_perm
        );
    }
    if (is_identity_order(tj_perm) &&
        is_row_major_contiguous<std::complex<double>>(tj_src_shape, tj_src_strides_elem)) {
        tj_data.assign(
            tj_ptr,
            tj_ptr + product(tj_src_shape, 0, tj_src_shape.size())
        );
    } else {
        tj_data = permute_copy_to_contiguous(
            tj_ptr, tj_src_shape, tj_src_strides_elem, tj_perm
        );
    }

    std::vector<py::ssize_t> ti_shape(ti_perm.size());
    std::vector<py::ssize_t> tj_shape(tj_perm.size());
    for (std::size_t i = 0; i < ti_perm.size(); ++i) {
        ti_shape[i] = ti_src_shape[ti_perm[i]];
    }
    for (std::size_t i = 0; i < tj_perm.size(); ++i) {
        tj_shape[i] = tj_src_shape[tj_perm[i]];
    }
    if (ti_shape.size() < 2 || tj_shape.size() < 2) {
        throw std::runtime_error("Expected rank >= 2 for adjacent_swap_split.");
    }

    const std::size_t left_rank = ti_shape.size() - 2;
    const std::size_t right_rank = tj_shape.size() - 2;
    const std::size_t left_env = product(ti_shape, 0, left_rank);
    const std::size_t di = static_cast<std::size_t>(ti_shape[left_rank]);
    const std::size_t bond = static_cast<std::size_t>(ti_shape[left_rank + 1]);
    const std::size_t dj = static_cast<std::size_t>(tj_shape[1]);
    const std::size_t right_env = product(tj_shape, 2, tj_shape.size());
    const std::size_t rows = left_env * dj;
    const std::size_t cols = di * right_env;

    if (static_cast<std::size_t>(tj_shape[0]) != bond) {
        throw std::runtime_error("Bond dimension mismatch in adjacent_swap_split.");
    }

    std::vector<std::complex<double>> temp(left_env * di * dj * right_env);
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        static_cast<int>(left_env * di),
        static_cast<int>(dj * right_env),
        static_cast<int>(bond),
        &alpha,
        ti_data.data(),
        static_cast<int>(bond),
        tj_data.data(),
        static_cast<int>(dj * right_env),
        &beta,
        temp.data(),
        static_cast<int>(dj * right_env)
    );

    std::vector<std::complex<double>> a(rows * cols);
    for (std::size_t l = 0; l < left_env; ++l) {
        for (std::size_t pj = 0; pj < dj; ++pj) {
            const std::size_t row = l * dj + pj;
            for (std::size_t pi = 0; pi < di; ++pi) {
                const std::size_t temp_row = l * di + pi;
                const std::size_t temp_base = temp_row * (dj * right_env) + pj * right_env;
                const std::size_t out_base = pi * right_env;
                for (std::size_t r = 0; r < right_env; ++r) {
                    a[row * cols + out_base + r] = temp[temp_base + r];
                }
            }
        }
    }

    const int m = static_cast<int>(rows);
    const int n = static_cast<int>(cols);
    const int minmn = std::min(m, n);
    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(rows * minmn);
    std::vector<std::complex<double>> vh(minmn * cols);

    const int info = scipy_LAPACKE_zgesdd(
        LAPACK_ROW_MAJOR,
        'S',
        m,
        n,
        a.data(),
        n,
        s.data(),
        u.data(),
        minmn,
        vh.data(),
        n
    );
    if (info != 0) {
        throw std::runtime_error("lapacke_zgesdd failed with info=" + std::to_string(info));
    }

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);

    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    std::vector<std::complex<double>> left_data(rows * keep);
    std::vector<std::complex<double>> right_data(keep * cols);

    for (std::size_t k = 0; k < keep; ++k) {
        const double sval = s[k] * scale;
        const double factor_left =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == -1) ? sval : 1.0;
        const double factor_right =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == 1) ? sval : 1.0;

        for (std::size_t r = 0; r < rows; ++r) {
            left_data[r * keep + k] = u[r * minmn + k] * factor_left;
        }
        for (std::size_t c = 0; c < cols; ++c) {
            right_data[k * cols + c] = vh[k * cols + c] * factor_right;
        }
    }

    std::vector<py::ssize_t> left_shape(ti_shape.begin(), ti_shape.begin() + left_rank);
    left_shape.push_back(static_cast<py::ssize_t>(dj));
    left_shape.push_back(static_cast<py::ssize_t>(keep));
    std::vector<py::ssize_t> right_shape = {static_cast<py::ssize_t>(keep), static_cast<py::ssize_t>(di)};
    right_shape.insert(right_shape.end(), tj_shape.begin() + 2, tj_shape.end());

    auto left_p = permute_copy_from_contiguous(
        left_data, left_shape, tuple_to_vector(ti_target_axes)
    );
    auto right_p = permute_copy_from_contiguous(
        right_data, right_shape, tuple_to_vector(tj_target_axes)
    );
    return py::make_tuple(left_p, right_p);
}

py::tuple adjacent_gate_split(
    py::array ti_obj,
    py::array tj_obj,
    py::array gate_obj,
    py::tuple ti_input_axes,
    py::tuple tj_input_axes,
    py::tuple gate_input_axes,
    py::tuple ti_target_axes,
    py::tuple tj_target_axes,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    auto ti_info = ti_obj.request();
    auto tj_info = tj_obj.request();
    auto gate_info = gate_obj.request();
    const auto* ti_ptr = static_cast<std::complex<double>*>(ti_info.ptr);
    const auto* tj_ptr = static_cast<std::complex<double>*>(tj_info.ptr);
    const auto* gate_ptr = static_cast<std::complex<double>*>(gate_info.ptr);

    std::vector<py::ssize_t> ti_src_shape = ti_info.shape;
    std::vector<py::ssize_t> tj_src_shape = tj_info.shape;
    std::vector<py::ssize_t> gate_src_shape = gate_info.shape;
    std::vector<py::ssize_t> ti_src_strides_elem;
    std::vector<py::ssize_t> tj_src_strides_elem;
    std::vector<py::ssize_t> gate_src_strides_elem;
    ti_src_strides_elem.reserve(ti_info.strides.size());
    tj_src_strides_elem.reserve(tj_info.strides.size());
    gate_src_strides_elem.reserve(gate_info.strides.size());
    for (auto stride : ti_info.strides) {
        ti_src_strides_elem.push_back(
            stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
        );
    }
    for (auto stride : tj_info.strides) {
        tj_src_strides_elem.push_back(
            stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
        );
    }
    for (auto stride : gate_info.strides) {
        gate_src_strides_elem.push_back(
            stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
        );
    }

    std::vector<py::ssize_t> ti_perm = tuple_to_vector(ti_input_axes);
    std::vector<py::ssize_t> tj_perm = tuple_to_vector(tj_input_axes);
    std::vector<py::ssize_t> gate_perm = tuple_to_vector(gate_input_axes);

    std::vector<std::complex<double>> ti_data;
    std::vector<std::complex<double>> tj_data;
    std::vector<std::complex<double>> gate_data;
    if (is_identity_order(ti_perm) &&
        is_row_major_contiguous<std::complex<double>>(ti_src_shape, ti_src_strides_elem)) {
        ti_data.assign(
            ti_ptr,
            ti_ptr + product(ti_src_shape, 0, ti_src_shape.size())
        );
    } else {
        ti_data = permute_copy_to_contiguous(
            ti_ptr, ti_src_shape, ti_src_strides_elem, ti_perm
        );
    }
    if (is_identity_order(tj_perm) &&
        is_row_major_contiguous<std::complex<double>>(tj_src_shape, tj_src_strides_elem)) {
        tj_data.assign(
            tj_ptr,
            tj_ptr + product(tj_src_shape, 0, tj_src_shape.size())
        );
    } else {
        tj_data = permute_copy_to_contiguous(
            tj_ptr, tj_src_shape, tj_src_strides_elem, tj_perm
        );
    }
    if (is_identity_order(gate_perm) &&
        is_row_major_contiguous<std::complex<double>>(gate_src_shape, gate_src_strides_elem)) {
        gate_data.assign(
            gate_ptr,
            gate_ptr + product(gate_src_shape, 0, gate_src_shape.size())
        );
    } else {
        gate_data = permute_copy_to_contiguous(
            gate_ptr, gate_src_shape, gate_src_strides_elem, gate_perm
        );
    }

    std::vector<py::ssize_t> ti_shape(ti_perm.size());
    std::vector<py::ssize_t> tj_shape(tj_perm.size());
    std::vector<py::ssize_t> gate_shape(gate_perm.size());
    for (std::size_t i = 0; i < ti_perm.size(); ++i) {
        ti_shape[i] = ti_src_shape[ti_perm[i]];
    }
    for (std::size_t i = 0; i < tj_perm.size(); ++i) {
        tj_shape[i] = tj_src_shape[tj_perm[i]];
    }
    for (std::size_t i = 0; i < gate_perm.size(); ++i) {
        gate_shape[i] = gate_src_shape[gate_perm[i]];
    }

    if (ti_shape.size() < 2 || tj_shape.size() < 2 || gate_shape.size() != 4) {
        throw std::runtime_error("Unexpected rank for adjacent_gate_split.");
    }

    const std::size_t left_rank = ti_shape.size() - 2;
    const std::size_t right_rank = tj_shape.size() - 2;
    const std::size_t left_env = product(ti_shape, 0, left_rank);
    const std::size_t di = static_cast<std::size_t>(ti_shape[left_rank]);
    const std::size_t bond = static_cast<std::size_t>(ti_shape[left_rank + 1]);
    const std::size_t dj = static_cast<std::size_t>(tj_shape[1]);
    const std::size_t right_env = product(tj_shape, 2, tj_shape.size());
    const std::size_t do_l = static_cast<std::size_t>(gate_shape[0]);
    const std::size_t do_r = static_cast<std::size_t>(gate_shape[1]);

    if (static_cast<std::size_t>(tj_shape[0]) != bond) {
        throw std::runtime_error("Bond dimension mismatch in adjacent_gate_split.");
    }
    if (static_cast<std::size_t>(gate_shape[2]) != di ||
        static_cast<std::size_t>(gate_shape[3]) != dj) {
        throw std::runtime_error("Gate/input dimension mismatch in adjacent_gate_split.");
    }

    std::vector<std::complex<double>> temp(left_env * di * dj * right_env);
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        static_cast<int>(left_env * di),
        static_cast<int>(dj * right_env),
        static_cast<int>(bond),
        &alpha,
        ti_data.data(),
        static_cast<int>(bond),
        tj_data.data(),
        static_cast<int>(dj * right_env),
        &beta,
        temp.data(),
        static_cast<int>(dj * right_env)
    );

    const std::size_t rows = left_env * do_l;
    const std::size_t cols = do_r * right_env;
    std::vector<std::complex<double>> a(rows * cols, std::complex<double>(0.0, 0.0));
    for (std::size_t l = 0; l < left_env; ++l) {
        for (std::size_t r = 0; r < right_env; ++r) {
            for (std::size_t ol = 0; ol < do_l; ++ol) {
                const std::size_t row = l * do_l + ol;
                for (std::size_t oor = 0; oor < do_r; ++oor) {
                    const std::size_t col = oor * right_env + r;
                    std::complex<double> acc = 0.0;
                    for (std::size_t il = 0; il < di; ++il) {
                        for (std::size_t ir = 0; ir < dj; ++ir) {
                            const std::size_t gate_offset =
                                ((ol * do_r + oor) * di + il) * dj + ir;
                            const std::size_t temp_offset =
                                ((l * di + il) * dj + ir) * right_env + r;
                            acc += gate_data[gate_offset] * temp[temp_offset];
                        }
                    }
                    a[row * cols + col] = acc;
                }
            }
        }
    }

    const int m = static_cast<int>(rows);
    const int n = static_cast<int>(cols);
    const int minmn = std::min(m, n);
    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(rows * minmn);
    std::vector<std::complex<double>> vh(minmn * cols);
    const int info = scipy_LAPACKE_zgesdd(
        LAPACK_ROW_MAJOR,
        'S',
        m,
        n,
        a.data(),
        n,
        s.data(),
        u.data(),
        minmn,
        vh.data(),
        n
    );
    if (info != 0) {
        throw std::runtime_error("lapacke_zgesdd failed with info=" + std::to_string(info));
    }

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);

    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    std::vector<std::complex<double>> left_data(rows * keep);
    std::vector<std::complex<double>> right_data(keep * cols);
    for (std::size_t k = 0; k < keep; ++k) {
        const double sval = s[k] * scale;
        const double factor_left =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == -1) ? sval : 1.0;
        const double factor_right =
            (absorb == 0) ? std::sqrt(sval) :
            (absorb == 1) ? sval : 1.0;
        for (std::size_t r = 0; r < rows; ++r) {
            left_data[r * keep + k] = u[r * minmn + k] * factor_left;
        }
        for (std::size_t c = 0; c < cols; ++c) {
            right_data[k * cols + c] = vh[k * cols + c] * factor_right;
        }
    }

    std::vector<py::ssize_t> left_shape(ti_shape.begin(), ti_shape.begin() + left_rank);
    left_shape.push_back(static_cast<py::ssize_t>(do_l));
    left_shape.push_back(static_cast<py::ssize_t>(keep));
    std::vector<py::ssize_t> right_shape = {
        static_cast<py::ssize_t>(keep),
        static_cast<py::ssize_t>(do_r)
    };
    right_shape.insert(right_shape.end(), tj_shape.begin() + 2, tj_shape.end());

    auto left_p = permute_copy_from_contiguous(
        left_data, left_shape, tuple_to_vector(ti_target_axes)
    );
    auto right_p = permute_copy_from_contiguous(
        right_data, right_shape, tuple_to_vector(tj_target_axes)
    );
    return py::make_tuple(left_p, right_p);
}

py::list long_range_gate_split(
    py::list tensors_obj,
    py::array gate_obj,
    int absorb_forward,
    int absorb_gate,
    int absorb_backward,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    const py::ssize_t nsites = py::len(tensors_obj);
    if (nsites < 2) {
        throw std::runtime_error("long_range_gate_split expects at least two tensors.");
    }

    auto gate_info = gate_obj.request();
    if (gate_info.ndim != 4) {
        throw std::runtime_error("long_range_gate_split expects a rank-4 gate.");
    }
    std::vector<py::ssize_t> gate_shape = gate_info.shape;
    std::vector<py::ssize_t> gate_strides_elem;
    gate_strides_elem.reserve(gate_info.strides.size());
    for (auto stride : gate_info.strides) {
        gate_strides_elem.push_back(
            stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
        );
    }
    const auto* gate_ptr = static_cast<std::complex<double>*>(gate_info.ptr);
    std::vector<std::complex<double>> gate_data;
    if (is_row_major_contiguous<std::complex<double>>(gate_shape, gate_strides_elem)) {
        gate_data.assign(
            gate_ptr,
            gate_ptr + product(gate_shape, 0, gate_shape.size())
        );
    } else {
        gate_data = permute_copy_to_contiguous(
            gate_ptr, gate_shape, gate_strides_elem, {0, 1, 2, 3}
        );
    }

    struct Tensor3 {
        py::ssize_t dl;
        py::ssize_t dp;
        py::ssize_t dr;
        std::vector<std::complex<double>> data;
    };
    std::vector<Tensor3> ts;
    ts.reserve(static_cast<std::size_t>(nsites));
    for (auto item : tensors_obj) {
        auto arr = py::cast<py::array>(item);
        auto info = arr.request();
        if (info.ndim != 3) {
            throw std::runtime_error("long_range_gate_split expects rank-3 tensors.");
        }
        std::vector<py::ssize_t> shape = info.shape;
        std::vector<py::ssize_t> strides_elem;
        strides_elem.reserve(info.strides.size());
        for (auto stride : info.strides) {
            strides_elem.push_back(
                stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
            );
        }
        const auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::vector<std::complex<double>> data;
        if (is_row_major_contiguous<std::complex<double>>(shape, strides_elem)) {
            data.assign(ptr, ptr + product(shape, 0, shape.size()));
        } else {
            data = permute_copy_to_contiguous(ptr, shape, strides_elem, {0, 1, 2});
        }
        ts.push_back(Tensor3{shape[0], shape[1], shape[2], std::move(data)});
    }

    std::vector<std::complex<double>> temp_work;
    std::vector<std::complex<double>> matrix_work;
    std::vector<std::complex<double>> gate_pair_work;
    std::vector<std::complex<double>> gate_out_work;
    LongRangeProfile profile;
    profile.enabled = profile_long_range_forward_enabled();
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;

    for (std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(nsites) - 2; pos >= 1; --pos) {
        auto& tl = ts[static_cast<std::size_t>(pos)];
        auto& tr = ts[static_cast<std::size_t>(pos + 1)];
        if (tl.dr != tr.dl) {
            throw std::runtime_error("Bond mismatch in long_range_gate_split forward swap.");
        }
        auto rows = static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tr.dp);
        auto cols = static_cast<std::size_t>(tl.dp) * static_cast<std::size_t>(tr.dr);
        const std::size_t temp_size =
            static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp) *
            static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr);
        temp_work.resize(temp_size);
        auto stage_start = SteadyClock::now();
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp)),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            static_cast<int>(tl.dr),
            &alpha,
            tl.data.data(),
            static_cast<int>(tl.dr),
            tr.data.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            &beta,
            temp_work.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr))
        );
        if (profile.enabled) {
            profile.forward_contract_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        matrix_work.resize(rows * cols);
        stage_start = SteadyClock::now();
        reshape_swap_temp_to_matrix(
            temp_work,
            matrix_work,
            static_cast<std::size_t>(tl.dl),
            static_cast<std::size_t>(tl.dp),
            static_cast<std::size_t>(tr.dp),
            static_cast<std::size_t>(tr.dr)
        );
        if (profile.enabled) {
            profile.forward_reshape_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        stage_start = SteadyClock::now();
        auto lr = split_matrix_to_pair_result(
            matrix_work,
            static_cast<int>(rows),
            static_cast<int>(cols),
            {tl.dl, tr.dp},
            {tl.dp, tr.dr},
            absorb_forward,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            &profile,
            false
        );
        if (profile.enabled) {
            profile.forward_svd_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        tl.dl = lr.left_shape[0];
        tl.dp = lr.left_shape[1];
        tl.dr = lr.left_shape[2];
        tr.dl = lr.right_shape[0];
        tr.dp = lr.right_shape[1];
        tr.dr = lr.right_shape[2];
        tl.data = std::move(lr.left_data);
        tr.data = std::move(lr.right_data);
    }

    {
        auto& tl = ts[0];
        auto& tr = ts[1];
        if (tl.dr != tr.dl) {
            throw std::runtime_error("Bond mismatch in long_range_gate_split gate step.");
        }
        const std::size_t temp_size =
            static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp) *
            static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr);
        temp_work.resize(temp_size);
        auto stage_start = SteadyClock::now();
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp)),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            static_cast<int>(tl.dr),
            &alpha,
            tl.data.data(),
            static_cast<int>(tl.dr),
            tr.data.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            &beta,
            temp_work.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr))
        );
        if (profile.enabled) {
            profile.gate_contract_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        const std::size_t rows = static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(gate_shape[0]);
        const std::size_t cols = static_cast<std::size_t>(gate_shape[1]) * static_cast<std::size_t>(tr.dr);
        apply_gate_to_pair_matrix_into(
            temp_work,
            gate_data,
            tl.dl,
            tl.dp,
            tr.dp,
            tr.dr,
            gate_shape[0],
            gate_shape[1],
            gate_pair_work,
            gate_out_work,
            matrix_work,
            &profile
        );
        stage_start = SteadyClock::now();
        auto lr = split_matrix_to_pair_result(
            matrix_work,
            static_cast<int>(rows),
            static_cast<int>(cols),
            {tl.dl, gate_shape[0]},
            {gate_shape[1], tr.dr},
            absorb_gate,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            &profile,
            true
        );
        if (profile.enabled) {
            profile.gate_svd_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        tl.dl = lr.left_shape[0];
        tl.dp = lr.left_shape[1];
        tl.dr = lr.left_shape[2];
        tr.dl = lr.right_shape[0];
        tr.dp = lr.right_shape[1];
        tr.dr = lr.right_shape[2];
        tl.data = std::move(lr.left_data);
        tr.data = std::move(lr.right_data);
    }

    for (py::ssize_t pos = 1; pos < nsites - 1; ++pos) {
        auto& tl = ts[static_cast<std::size_t>(pos)];
        auto& tr = ts[static_cast<std::size_t>(pos + 1)];
        if (tl.dr != tr.dl) {
            throw std::runtime_error("Bond mismatch in long_range_gate_split backward swap.");
        }
        auto rows = static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tr.dp);
        auto cols = static_cast<std::size_t>(tl.dp) * static_cast<std::size_t>(tr.dr);
        const std::size_t temp_size =
            static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp) *
            static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr);
        temp_work.resize(temp_size);
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp)),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            static_cast<int>(tl.dr),
            &alpha,
            tl.data.data(),
            static_cast<int>(tl.dr),
            tr.data.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            &beta,
            temp_work.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr))
        );
        matrix_work.resize(rows * cols);
        reshape_swap_temp_to_matrix(
            temp_work,
            matrix_work,
            static_cast<std::size_t>(tl.dl),
            static_cast<std::size_t>(tl.dp),
            static_cast<std::size_t>(tr.dp),
            static_cast<std::size_t>(tr.dr)
        );
        auto lr = split_matrix_to_pair_result(
            matrix_work,
            static_cast<int>(rows),
            static_cast<int>(cols),
            {tl.dl, tr.dp},
            {tl.dp, tr.dr},
            absorb_backward,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            &profile,
            true
        );
        tl.dl = lr.left_shape[0];
        tl.dp = lr.left_shape[1];
        tl.dr = lr.left_shape[2];
        tr.dl = lr.right_shape[0];
        tr.dp = lr.right_shape[1];
        tr.dr = lr.right_shape[2];
        tl.data = std::move(lr.left_data);
        tr.data = std::move(lr.right_data);
    }

    py::list out;
    for (const auto& t : ts) {
        py::array_t<std::complex<double>> arr({t.dl, t.dp, t.dr});
        auto info = arr.request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::copy(t.data.begin(), t.data.end(), ptr);
        out.append(arr);
    }
    if (profile.enabled) {
        std::ofstream out(profile_long_range_forward_path(), std::ios::app);
        out
            << "forward_contract=" << profile.forward_contract_s
            << " forward_reshape=" << profile.forward_reshape_s
            << " forward_svd=" << profile.forward_svd_s
            << " gate_contract=" << profile.gate_contract_s
            << " gate_pair_reorder=" << profile.gate_pair_reorder_s
            << " gate_gemm=" << profile.gate_gemm_s
            << " gate_output_reorder=" << profile.gate_output_reorder_s
            << " gate_svd=" << profile.gate_svd_s
            << " forward_svd_calls=" << profile.forward_svd_calls
            << " forward_svd_full_keep=" << profile.forward_svd_full_keep
            << " gate_svd_calls=" << profile.gate_svd_calls
            << " gate_svd_full_keep=" << profile.gate_svd_full_keep
            << '\n';
    }
    return out;
}

py::list long_range_gate_split_forward(
    py::list tensors_obj,
    py::array gate_obj,
    int absorb_forward,
    int absorb_gate,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    const py::ssize_t nsites = py::len(tensors_obj);
    if (nsites < 2) {
        throw std::runtime_error("long_range_gate_split_forward expects at least two tensors.");
    }

    auto gate_info = gate_obj.request();
    if (gate_info.ndim != 4) {
        throw std::runtime_error("long_range_gate_split_forward expects a rank-4 gate.");
    }
    std::vector<py::ssize_t> gate_shape = gate_info.shape;
    std::vector<py::ssize_t> gate_strides_elem;
    gate_strides_elem.reserve(gate_info.strides.size());
    for (auto stride : gate_info.strides) {
        gate_strides_elem.push_back(
            stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
        );
    }
    const auto* gate_ptr = static_cast<std::complex<double>*>(gate_info.ptr);
    std::vector<std::complex<double>> gate_data;
    if (is_row_major_contiguous<std::complex<double>>(gate_shape, gate_strides_elem)) {
        gate_data.assign(
            gate_ptr,
            gate_ptr + product(gate_shape, 0, gate_shape.size())
        );
    } else {
        gate_data = permute_copy_to_contiguous(
            gate_ptr, gate_shape, gate_strides_elem, {0, 1, 2, 3}
        );
    }

    struct Tensor3 {
        py::ssize_t dl;
        py::ssize_t dp;
        py::ssize_t dr;
        std::vector<std::complex<double>> data;
    };
    std::vector<Tensor3> ts;
    ts.reserve(static_cast<std::size_t>(nsites));
    for (auto item : tensors_obj) {
        auto arr = py::cast<py::array>(item);
        auto info = arr.request();
        if (info.ndim != 3) {
            throw std::runtime_error("long_range_gate_split_forward expects rank-3 tensors.");
        }
        std::vector<py::ssize_t> shape = info.shape;
        std::vector<py::ssize_t> strides_elem;
        strides_elem.reserve(info.strides.size());
        for (auto stride : info.strides) {
            strides_elem.push_back(
                stride / static_cast<py::ssize_t>(sizeof(std::complex<double>))
            );
        }
        const auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::vector<std::complex<double>> data;
        if (is_row_major_contiguous<std::complex<double>>(shape, strides_elem)) {
            data.assign(ptr, ptr + product(shape, 0, shape.size()));
        } else {
            data = permute_copy_to_contiguous(ptr, shape, strides_elem, {0, 1, 2});
        }
        ts.push_back(Tensor3{shape[0], shape[1], shape[2], std::move(data)});
    }

    std::vector<std::complex<double>> temp_work;
    std::vector<std::complex<double>> matrix_work;
    std::vector<std::complex<double>> gate_pair_work;
    std::vector<std::complex<double>> gate_out_work;
    LongRangeProfile profile;
    profile.enabled = true;
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;

    for (std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(nsites) - 2; pos >= 1; --pos) {
        auto& tl = ts[static_cast<std::size_t>(pos)];
        auto& tr = ts[static_cast<std::size_t>(pos + 1)];
        if (tl.dr != tr.dl) {
            throw std::runtime_error("Bond mismatch in long_range_gate_split_forward forward swap.");
        }
        auto rows = static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tr.dp);
        auto cols = static_cast<std::size_t>(tl.dp) * static_cast<std::size_t>(tr.dr);
        const std::size_t temp_size =
            static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp) *
            static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr);
        temp_work.resize(temp_size);
        auto stage_start = SteadyClock::now();
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp)),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            static_cast<int>(tl.dr),
            &alpha,
            tl.data.data(),
            static_cast<int>(tl.dr),
            tr.data.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            &beta,
            temp_work.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr))
        );
        if (profile.enabled) {
            profile.forward_contract_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        matrix_work.resize(rows * cols);
        stage_start = SteadyClock::now();
        reshape_swap_temp_to_matrix(
            temp_work,
            matrix_work,
            static_cast<std::size_t>(tl.dl),
            static_cast<std::size_t>(tl.dp),
            static_cast<std::size_t>(tr.dp),
            static_cast<std::size_t>(tr.dr)
        );
        if (profile.enabled) {
            profile.forward_reshape_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        stage_start = SteadyClock::now();
        auto lr = split_matrix_to_pair_result(
            matrix_work,
            static_cast<int>(rows),
            static_cast<int>(cols),
            {tl.dl, tr.dp},
            {tl.dp, tr.dr},
            absorb_forward,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            &profile,
            false
        );
        if (profile.enabled) {
            profile.forward_svd_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        tl.dl = lr.left_shape[0];
        tl.dp = lr.left_shape[1];
        tl.dr = lr.left_shape[2];
        tr.dl = lr.right_shape[0];
        tr.dp = lr.right_shape[1];
        tr.dr = lr.right_shape[2];
        tl.data = std::move(lr.left_data);
        tr.data = std::move(lr.right_data);
    }

    {
        auto& tl = ts[0];
        auto& tr = ts[1];
        if (tl.dr != tr.dl) {
            throw std::runtime_error("Bond mismatch in long_range_gate_split_forward gate step.");
        }
        const std::size_t temp_size =
            static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp) *
            static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr);
        temp_work.resize(temp_size);
        auto stage_start = SteadyClock::now();
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(tl.dp)),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            static_cast<int>(tl.dr),
            &alpha,
            tl.data.data(),
            static_cast<int>(tl.dr),
            tr.data.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr)),
            &beta,
            temp_work.data(),
            static_cast<int>(static_cast<std::size_t>(tr.dp) * static_cast<std::size_t>(tr.dr))
        );
        if (profile.enabled) {
            profile.gate_contract_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        const std::size_t rows = static_cast<std::size_t>(tl.dl) * static_cast<std::size_t>(gate_shape[0]);
        const std::size_t cols = static_cast<std::size_t>(gate_shape[1]) * static_cast<std::size_t>(tr.dr);
        apply_gate_to_pair_matrix_into(
            temp_work,
            gate_data,
            tl.dl,
            tl.dp,
            tr.dp,
            tr.dr,
            gate_shape[0],
            gate_shape[1],
            gate_pair_work,
            gate_out_work,
            matrix_work,
            &profile
        );
        stage_start = SteadyClock::now();
        auto lr = split_matrix_to_pair_result(
            matrix_work,
            static_cast<int>(rows),
            static_cast<int>(cols),
            {tl.dl, gate_shape[0]},
            {gate_shape[1], tr.dr},
            absorb_gate,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            &profile,
            true
        );
        if (profile.enabled) {
            profile.gate_svd_s += std::chrono::duration<double>(
                SteadyClock::now() - stage_start
            ).count();
        }
        tl.dl = lr.left_shape[0];
        tl.dp = lr.left_shape[1];
        tl.dr = lr.left_shape[2];
        tr.dl = lr.right_shape[0];
        tr.dp = lr.right_shape[1];
        tr.dr = lr.right_shape[2];
        tl.data = std::move(lr.left_data);
        tr.data = std::move(lr.right_data);
    }

    py::list out;
    for (const auto& t : ts) {
        py::array_t<std::complex<double>> arr({t.dl, t.dp, t.dr});
        auto info = arr.request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::copy(t.data.begin(), t.data.end(), ptr);
        out.append(arr);
    }
    if (profile.enabled) {
        std::ofstream out_file(profile_long_range_forward_path(), std::ios::app);
        out_file
            << "forward_contract=" << profile.forward_contract_s
            << " forward_reshape=" << profile.forward_reshape_s
            << " forward_svd=" << profile.forward_svd_s
            << " gate_contract=" << profile.gate_contract_s
            << " gate_pair_reorder=" << profile.gate_pair_reorder_s
            << " gate_gemm=" << profile.gate_gemm_s
            << " gate_output_reorder=" << profile.gate_output_reorder_s
            << " gate_svd=" << profile.gate_svd_s
            << " forward_svd_calls=" << profile.forward_svd_calls
            << " forward_svd_full_keep=" << profile.forward_svd_full_keep
            << " gate_svd_calls=" << profile.gate_svd_calls
            << " gate_svd_full_keep=" << profile.gate_svd_full_keep
            << '\n';
    }
    return out;
}

// ---------------------------------------------------------------------------
// Batch adjacent gate split with OpenMP parallelism
// ---------------------------------------------------------------------------

#ifdef USE_MKL
extern "C" int MKL_Get_Max_Threads();
extern "C" void MKL_Set_Num_Threads(int);
#endif

struct BatchGateWorkItem {
    // Input data (contiguous, row-major)
    std::vector<std::complex<double>> ti_data;
    std::vector<std::complex<double>> tj_data;
    std::vector<std::complex<double>> gate_data;
    // Tensor shapes (after permutation)
    std::vector<py::ssize_t> ti_shape;
    std::vector<py::ssize_t> tj_shape;
    // Gate output dimensions
    std::size_t do_l;
    std::size_t do_r;
    // Per-gate absorb mode
    int absorb;
    // Target axis permutations
    std::vector<py::ssize_t> ti_target_axes;
    std::vector<py::ssize_t> tj_target_axes;
};

struct BatchGateResult {
    std::vector<std::complex<double>> left_data;
    std::vector<std::complex<double>> right_data;
    std::vector<py::ssize_t> left_shape;
    std::vector<py::ssize_t> right_shape;
    bool valid;
};

static BatchGateResult process_batch_gate_item(
    const BatchGateWorkItem& item,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    BatchGateResult result;
    result.valid = false;

    const std::size_t left_rank = item.ti_shape.size() - 2;
    const std::size_t right_rank = item.tj_shape.size() - 2;
    const std::size_t left_env = product(item.ti_shape, 0, left_rank);
    const std::size_t di = static_cast<std::size_t>(item.ti_shape[left_rank]);
    const std::size_t bond = static_cast<std::size_t>(item.ti_shape[left_rank + 1]);
    const std::size_t dj = static_cast<std::size_t>(item.tj_shape[1]);
    const std::size_t right_env = product(item.tj_shape, 2, item.tj_shape.size());
    const std::size_t do_l = item.do_l;
    const std::size_t do_r = item.do_r;

    // Step 1: Contract ti @ tj
    std::vector<std::complex<double>> temp(left_env * di * dj * right_env);
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
        static_cast<int>(left_env * di),
        static_cast<int>(dj * right_env),
        static_cast<int>(bond),
        &alpha, item.ti_data.data(), static_cast<int>(bond),
        item.tj_data.data(), static_cast<int>(dj * right_env),
        &beta, temp.data(), static_cast<int>(dj * right_env)
    );

    // Step 2: Apply gate
    const std::size_t rows = left_env * do_l;
    const std::size_t cols = do_r * right_env;
    std::vector<std::complex<double>> a(rows * cols, std::complex<double>(0.0, 0.0));
    for (std::size_t l = 0; l < left_env; ++l) {
        for (std::size_t r = 0; r < right_env; ++r) {
            for (std::size_t ol = 0; ol < do_l; ++ol) {
                const std::size_t row = l * do_l + ol;
                for (std::size_t oor = 0; oor < do_r; ++oor) {
                    const std::size_t col = oor * right_env + r;
                    std::complex<double> acc = 0.0;
                    for (std::size_t il = 0; il < di; ++il) {
                        for (std::size_t ir = 0; ir < dj; ++ir) {
                            const std::size_t gate_offset =
                                ((ol * do_r + oor) * di + il) * dj + ir;
                            const std::size_t temp_offset =
                                ((l * di + il) * dj + ir) * right_env + r;
                            acc += item.gate_data[gate_offset] * temp[temp_offset];
                        }
                    }
                    a[row * cols + col] = acc;
                }
            }
        }
    }

    // Step 3: SVD
    const int m = static_cast<int>(rows);
    const int n = static_cast<int>(cols);
    const int minmn = std::min(m, n);
    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(rows * minmn);
    std::vector<std::complex<double>> vh(minmn * cols);
    const int info = scipy_LAPACKE_zgesdd(
        LAPACK_ROW_MAJOR, 'S', m, n,
        a.data(), n, s.data(), u.data(), minmn, vh.data(), n
    );
    if (info != 0) {
        return result;
    }

    // Step 4: Truncate + renorm
    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);
    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    // Step 5: Scale + distribute singular values
    result.left_data.resize(rows * keep);
    result.right_data.resize(keep * cols);
    for (std::size_t k = 0; k < keep; ++k) {
        const double sval = s[k] * scale;
        const double factor_left =
            (item.absorb == 0) ? std::sqrt(sval) :
            (item.absorb == -1) ? sval : 1.0;
        const double factor_right =
            (item.absorb == 0) ? std::sqrt(sval) :
            (item.absorb == 1) ? sval : 1.0;
        for (std::size_t rr = 0; rr < rows; ++rr) {
            result.left_data[rr * keep + k] = u[rr * minmn + k] * factor_left;
        }
        for (std::size_t c = 0; c < cols; ++c) {
            result.right_data[k * cols + c] = vh[k * cols + c] * factor_right;
        }
    }

    // Step 6: Compute output shapes
    result.left_shape.assign(item.ti_shape.begin(), item.ti_shape.begin() + left_rank);
    result.left_shape.push_back(static_cast<py::ssize_t>(do_l));
    result.left_shape.push_back(static_cast<py::ssize_t>(keep));
    result.right_shape = {
        static_cast<py::ssize_t>(keep),
        static_cast<py::ssize_t>(do_r)
    };
    result.right_shape.insert(result.right_shape.end(), item.tj_shape.begin() + 2, item.tj_shape.end());

    result.valid = true;
    return result;
}


py::list batch_adjacent_gate_split(
    py::list ti_objs,
    py::list tj_objs,
    py::list gate_objs,
    py::list ti_axes_list,
    py::list tj_axes_list,
    py::list gate_perms_list,
    py::list ti_target_axes_list,
    py::list tj_target_axes_list,
    py::list absorb_list,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm,
    int num_threads
) {
    const std::size_t N = ti_objs.size();
    if (N == 0) return py::list();

    // ---- Phase 1: Pre-process (GIL held) ----
    std::vector<BatchGateWorkItem> work_items(N);
    for (std::size_t i = 0; i < N; ++i) {
        auto& item = work_items[i];

        // Get numpy arrays
        auto ti_obj = ti_objs[i].cast<py::array>();
        auto tj_obj = tj_objs[i].cast<py::array>();
        auto gate_obj = gate_objs[i].cast<py::array>();

        auto ti_info = ti_obj.request();
        auto tj_info = tj_obj.request();
        auto gate_info = gate_obj.request();

        const auto* ti_ptr = static_cast<std::complex<double>*>(ti_info.ptr);
        const auto* tj_ptr = static_cast<std::complex<double>*>(tj_info.ptr);
        const auto* gate_ptr = static_cast<std::complex<double>*>(gate_info.ptr);

        // Convert strides to element counts
        auto strides_to_elem = [](const auto& info) {
            std::vector<py::ssize_t> result;
            result.reserve(info.strides.size());
            for (auto s : info.strides)
                result.push_back(s / static_cast<py::ssize_t>(sizeof(std::complex<double>)));
            return result;
        };
        auto ti_strides = strides_to_elem(ti_info);
        auto tj_strides = strides_to_elem(tj_info);
        auto gate_strides = strides_to_elem(gate_info);

        // Permutations
        auto ti_perm = tuple_to_vector(ti_axes_list[i].cast<py::tuple>());
        auto tj_perm = tuple_to_vector(tj_axes_list[i].cast<py::tuple>());
        auto gate_perm = tuple_to_vector(gate_perms_list[i].cast<py::tuple>());

        // Copy/permute to contiguous
        if (is_identity_order(ti_perm) &&
            is_row_major_contiguous<std::complex<double>>(ti_info.shape, ti_strides)) {
            item.ti_data.assign(ti_ptr, ti_ptr + product(ti_info.shape, 0, ti_info.shape.size()));
        } else {
            item.ti_data = permute_copy_to_contiguous(ti_ptr, ti_info.shape, ti_strides, ti_perm);
        }
        if (is_identity_order(tj_perm) &&
            is_row_major_contiguous<std::complex<double>>(tj_info.shape, tj_strides)) {
            item.tj_data.assign(tj_ptr, tj_ptr + product(tj_info.shape, 0, tj_info.shape.size()));
        } else {
            item.tj_data = permute_copy_to_contiguous(tj_ptr, tj_info.shape, tj_strides, tj_perm);
        }
        if (is_identity_order(gate_perm) &&
            is_row_major_contiguous<std::complex<double>>(gate_info.shape, gate_strides)) {
            item.gate_data.assign(gate_ptr, gate_ptr + product(gate_info.shape, 0, gate_info.shape.size()));
        } else {
            item.gate_data = permute_copy_to_contiguous(gate_ptr, gate_info.shape, gate_strides, gate_perm);
        }

        // Compute permuted shapes
        item.ti_shape.resize(ti_perm.size());
        item.tj_shape.resize(tj_perm.size());
        for (std::size_t j = 0; j < ti_perm.size(); ++j)
            item.ti_shape[j] = ti_info.shape[ti_perm[j]];
        for (std::size_t j = 0; j < tj_perm.size(); ++j)
            item.tj_shape[j] = tj_info.shape[tj_perm[j]];

        // Gate output dimensions
        std::vector<py::ssize_t> gate_shape(gate_perm.size());
        for (std::size_t j = 0; j < gate_perm.size(); ++j)
            gate_shape[j] = gate_info.shape[gate_perm[j]];
        item.do_l = static_cast<std::size_t>(gate_shape[0]);
        item.do_r = static_cast<std::size_t>(gate_shape[1]);

        // Absorb + target axes
        item.absorb = absorb_list[i].cast<int>();
        item.ti_target_axes = tuple_to_vector(ti_target_axes_list[i].cast<py::tuple>());
        item.tj_target_axes = tuple_to_vector(tj_target_axes_list[i].cast<py::tuple>());
    }

    // ---- Phase 2: Set BLAS threads = 1, release GIL, parallel execute ----
    // Save and restore BLAS thread count
    int saved_blas_threads = 1;
    #ifdef USE_MKL
    saved_blas_threads = MKL_Get_Max_Threads();
    MKL_Set_Num_Threads(1);
    #endif

    std::vector<BatchGateResult> results(N);

    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 1) if(num_threads > 1) num_threads(num_threads)
        for (std::size_t i = 0; i < N; ++i) {
            results[i] = process_batch_gate_item(
                work_items[i], cutoff, cutoff_mode, max_bond, renorm
            );
        }
    }

    // Restore BLAS threads
    #ifdef USE_MKL
    MKL_Set_Num_Threads(saved_blas_threads);
    #endif

    // ---- Phase 3: Convert results back to numpy (GIL held) ----
    py::list out;
    for (std::size_t i = 0; i < N; ++i) {
        if (!results[i].valid) {
            out.append(py::none());
            continue;
        }

        auto left_p = permute_copy_from_contiguous(
            results[i].left_data, results[i].left_shape, work_items[i].ti_target_axes
        );
        auto right_p = permute_copy_from_contiguous(
            results[i].right_data, results[i].right_shape, work_items[i].tj_target_axes
        );
        out.append(py::make_tuple(left_p, right_p));
    }
    return out;
}


PYBIND11_MODULE(_tensor_cxx, m) {
    m.doc() = "Small C++ helpers for quimb tensor hot paths";
    m.def("axis_map", &axis_map, "Map target labels to source axis positions");
    m.def(
        "matrix_svd_split",
        &matrix_svd_split,
        "SVD split kernel for 2D complex arrays"
    );
    m.def(
        "adjacent_swap_split",
        &adjacent_swap_split,
        "Adjacent swap + split kernel for quimb MPS hot path"
    );
    m.def(
        "adjacent_gate_split",
        &adjacent_gate_split,
        "Adjacent gate + split kernel for quimb MPS hot path"
    );
    m.def(
        "long_range_gate_split",
        &long_range_gate_split,
        "Long-range gate with forward swaps, gate split, and backward swaps"
    );
    m.def(
        "long_range_gate_split_forward",
        &long_range_gate_split_forward,
        "Long-range gate with forward swaps and gate split only"
    );
    m.def(
        "batch_adjacent_gate_split",
        &batch_adjacent_gate_split,
        "Batch adjacent gate + split with OpenMP parallelism"
    );
}
