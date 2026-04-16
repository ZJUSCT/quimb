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
// Strategy: use AOCL-BLIS for BLAS (fast zgemm on Zen4) and OpenBLAS for
// LAPACK (FLAME's zgesdd is 4-24x slower than OpenBLAS on large matrices).
// When USE_BLAS_ONLY is defined, BLIS provides BLAS, OpenBLAS provides LAPACK.
// When USE_MKL is defined, everything goes through one library (MKL/AOCL).
// Otherwise, everything goes through scipy's OpenBLAS (scipy_ prefixed symbols).

#ifdef USE_BLAS_ONLY
  // Split backend: BLIS for BLAS (fast zgemm on Zen4),
  // OMP-OpenBLAS for LAPACK (fast zgesdd, OMP-compatible).
  // BLIS cblas_zgemm + OpenBLAS LAPACKE_z* (both standard names, no prefix).
  extern "C" void cblas_zgemm(
      int order, int transa, int transb,
      int m, int n, int k,
      const void* alpha, const void* a, int lda,
      const void* b, int ldb,
      const void* beta, void* c, int ldc
  );
  extern "C" int LAPACKE_zgesdd(
      int matrix_layout, char jobz, int m, int n,
      std::complex<double>* a, int lda,
      double* s,
      std::complex<double>* u, int ldu,
      std::complex<double>* vt, int ldvt
  );
  extern "C" int LAPACKE_zgeqrf(
      int matrix_layout, int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau
  );
  extern "C" int LAPACKE_zungqr(
      int matrix_layout, int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau
  );
  extern "C" int LAPACKE_zgelqf(
      int matrix_layout, int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau
  );
  extern "C" int LAPACKE_zunglq(
      int matrix_layout, int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau
  );
  // All callers use scipy_ prefixed names internally; alias them here.
  #define scipy_cblas_zgemm     cblas_zgemm
  #define scipy_LAPACKE_zgesdd  LAPACKE_zgesdd
  #define scipy_LAPACKE_zgeqrf  LAPACKE_zgeqrf
  #define scipy_LAPACKE_zungqr  LAPACKE_zungqr
  #define scipy_LAPACKE_zgelqf  LAPACKE_zgelqf
  #define scipy_LAPACKE_zunglq  LAPACKE_zunglq
  #define USE_MKL_THREADS 0
  #define USE_BLIS_MT 1

  // Fortran LAPACK interface (column-major native).
  // Used by the column-major path to bypass LAPACKE's ROW_MAJOR overhead.
  // libflame exports both LAPACKE and Fortran symbols.
  extern "C" void zgesdd_(
      char* jobz, int* m, int* n,
      std::complex<double>* a, int* lda,
      double* s,
      std::complex<double>* u, int* ldu,
      std::complex<double>* vt, int* ldvt,
      std::complex<double>* work, int* lwork,
      double* rwork, int* iwork, int* info);
  extern "C" void zgeqrf_(
      int* m, int* n,
      std::complex<double>* a, int* lda,
      std::complex<double>* tau,
      std::complex<double>* work, int* lwork, int* info);
  extern "C" void zungqr_(
      int* m, int* n, int* k,
      std::complex<double>* a, int* lda,
      const std::complex<double>* tau,
      std::complex<double>* work, int* lwork, int* info);
  extern "C" void zgelqf_(
      int* m, int* n,
      std::complex<double>* a, int* lda,
      std::complex<double>* tau,
      std::complex<double>* work, int* lwork, int* info);
  extern "C" void zunglq_(
      int* m, int* n, int* k,
      std::complex<double>* a, int* lda,
      const std::complex<double>* tau,
      std::complex<double>* work, int* lwork, int* info);

  // Wrappers that handle workspace query/allocation for Fortran LAPACK
  static int fortran_zgesdd(char jobz, int m, int n,
      std::complex<double>* a, int lda,
      double* s,
      std::complex<double>* u, int ldu,
      std::complex<double>* vt, int ldvt) {
      int minmn = std::min(m, n);
      std::vector<std::complex<double>> work(1);
      std::vector<double> rwork;
      std::vector<int> iwork;
      int info = 0;
      int lwork = -1;
      // Workspace query
      zgesdd_(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work.data(), &lwork, rwork.data(), iwork.data(), &info);
      if (info != 0) return info;
      lwork = static_cast<int>(std::real(work[0]));
      work.resize(static_cast<std::size_t>(lwork));
      int lrwork = (jobz == 'N') ? 7 : 5 * minmn * minmn + 5 * minmn;
      rwork.resize(static_cast<std::size_t>(lrwork));
      iwork.resize(static_cast<std::size_t>(8 * minmn));
      zgesdd_(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work.data(), &lwork, rwork.data(), iwork.data(), &info);
      return info;
  }

  static int fortran_zgeqrf(int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau) {
      std::vector<std::complex<double>> work(1);
      int info = 0;
      int lwork = -1;
      zgeqrf_(&m, &n, a, &lda, tau, work.data(), &lwork, &info);
      if (info != 0) return info;
      lwork = static_cast<int>(std::real(work[0]));
      work.resize(static_cast<std::size_t>(lwork));
      zgeqrf_(&m, &n, a, &lda, tau, work.data(), &lwork, &info);
      return info;
  }

  static int fortran_zungqr(int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau) {
      std::vector<std::complex<double>> work(1);
      int info = 0;
      int lwork = -1;
      zungqr_(&m, &n, &k, a, &lda, tau, work.data(), &lwork, &info);
      if (info != 0) return info;
      lwork = static_cast<int>(std::real(work[0]));
      work.resize(static_cast<std::size_t>(lwork));
      zungqr_(&m, &n, &k, a, &lda, tau, work.data(), &lwork, &info);
      return info;
  }

  static int fortran_zgelqf(int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau) {
      std::vector<std::complex<double>> work(1);
      int info = 0;
      int lwork = -1;
      zgelqf_(&m, &n, a, &lda, tau, work.data(), &lwork, &info);
      if (info != 0) return info;
      lwork = static_cast<int>(std::real(work[0]));
      work.resize(static_cast<std::size_t>(lwork));
      zgelqf_(&m, &n, a, &lda, tau, work.data(), &lwork, &info);
      return info;
  }

  static int fortran_zunglq(int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau) {
      std::vector<std::complex<double>> work(1);
      int info = 0;
      int lwork = -1;
      zunglq_(&m, &n, &k, a, &lda, tau, work.data(), &lwork, &info);
      if (info != 0) return info;
      lwork = static_cast<int>(std::real(work[0]));
      work.resize(static_cast<std::size_t>(lwork));
      zunglq_(&m, &n, &k, a, &lda, tau, work.data(), &lwork, &info);
      return info;
  }

#elif defined(USE_MKL)
  #define BLAS_PREFIX(x) x          // MKL/AOCL: LAPACKE_zgesdd, cblas_zgemm
  #ifndef USE_MKL_THREADS
    #define USE_MKL_THREADS 1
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
  #undef BLAS_PREFIX
  #define scipy_LAPACKE_zgesdd  LAPACKE_zgesdd
  #define scipy_LAPACKE_zgeqrf  LAPACKE_zgeqrf
  #define scipy_LAPACKE_zungqr  LAPACKE_zungqr
  #define scipy_LAPACKE_zgelqf  LAPACKE_zgelqf
  #define scipy_LAPACKE_zunglq  LAPACKE_zunglq
  #define scipy_cblas_zgemm     cblas_zgemm

#else
  // Default: everything from scipy's OpenBLAS
  #define BLAS_PREFIX(x) scipy_##x

  #ifndef USE_MKL_THREADS
    #define USE_MKL_THREADS 0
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
  #undef BLAS_PREFIX
#endif

constexpr int LAPACK_ROW_MAJOR = 101;
constexpr int LAPACK_COL_MAJOR = 102;
constexpr int CBLAS_ROW_MAJOR = 101;
constexpr int CBLAS_COL_MAJOR = 102;
constexpr int CBLAS_NO_TRANS = 111;
constexpr int CBLAS_TRANS = 112;

// ---- Column-major transpose helpers ----
// Eliminates LAPACKE_ROW_MAJOR internal transpose overhead by working
// in column-major natively with LAPACKE_COL_MAJOR.

static void transpose_rm_to_cm(
    const std::complex<double>* src, int m, int n,
    std::complex<double>* dst) {
    // src: m×n row-major, src[i*n + j]
    // dst: m×n col-major, dst[j*m + i]
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            dst[j * m + i] = src[i * n + j];
        }
    }
}

static void transpose_cm_to_rm(
    const std::complex<double>* src, int m, int n,
    std::complex<double>* dst) {
    // src: m×n col-major, src[j*m + i]
    // dst: m×n row-major, dst[i*n + j]
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            dst[i * n + j] = src[j * m + i];
        }
    }
}

// MKL thread control (forward declarations for USE_MKL_THREADS path)
#if USE_MKL_THREADS
extern "C" int MKL_Get_Max_Threads();
extern "C" void MKL_Set_Num_Threads(int);
#endif

// BLIS thread control (forward declarations for USE_BLIS_MT path)
#if USE_BLIS_MT
extern "C" int bli_thread_get_num_threads(void);
extern "C" void bli_thread_set_num_threads(int value);
#endif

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

// ---- SVD profiling (enabled by QUIMB_TENSOR_CXX_SVD_PROFILE=1) ----
struct SVDProfile {
    bool enabled = false;
    int total_calls = 0;
    int full_svd_calls = 0;
    int rsvd_calls = 0;
    int precheck_calls = 0;
    int precheck_full_keep = 0;
    // size bins: minmn in (<32, 32-64, 64-128, 128-256, 256-512, 512-1024, >1024)
    int size_bins[7] = {};
    // keep/minmn ratio bins: (<10%, 10-30%, 30-50%, 50-80%, >80%)
    int keep_ratio_bins[5] = {};
    // max_bond bins: (-1/None, <=32, <=64, <=128, <=256, <=512, >512)
    int max_bond_bins[7] = {};
    // detailed samples (m, n, keep, minmn, max_bond)
    std::vector<std::tuple<int,int,int,int,int>> samples;
    int max_samples = 10000;
};

static SVDProfile& get_svd_profile() {
    static SVDProfile prof;
    if (!prof.enabled) {
        const char* env = std::getenv("QUIMB_TENSOR_CXX_SVD_PROFILE");
        prof.enabled = (env != nullptr && env[0] == '1');
        const char* max_env = std::getenv("QUIMB_TENSOR_CXX_SVD_PROFILE_MAX_SAMPLES");
        if (max_env != nullptr) {
            prof.max_samples = std::atoi(max_env);
            if (prof.max_samples <= 0) prof.max_samples = 10000;
        }
    }
    return prof;
}

static void svd_profile_record(int m, int n, int keep, int minmn, int max_bond) {
    SVDProfile& prof = get_svd_profile();
    if (!prof.enabled) return;
    prof.total_calls++;

    // size bin
    if (minmn < 32) prof.size_bins[0]++;
    else if (minmn < 64) prof.size_bins[1]++;
    else if (minmn < 128) prof.size_bins[2]++;
    else if (minmn < 256) prof.size_bins[3]++;
    else if (minmn < 512) prof.size_bins[4]++;
    else if (minmn < 1024) prof.size_bins[5]++;
    else prof.size_bins[6]++;

    // keep ratio bin
    double ratio = (minmn > 0) ? static_cast<double>(keep) / static_cast<double>(minmn) : 1.0;
    if (ratio < 0.1) prof.keep_ratio_bins[0]++;
    else if (ratio < 0.3) prof.keep_ratio_bins[1]++;
    else if (ratio < 0.5) prof.keep_ratio_bins[2]++;
    else if (ratio < 0.8) prof.keep_ratio_bins[3]++;
    else prof.keep_ratio_bins[4]++;

    // max_bond bin
    if (max_bond <= 0) prof.max_bond_bins[0]++;
    else if (max_bond <= 32) prof.max_bond_bins[1]++;
    else if (max_bond <= 64) prof.max_bond_bins[2]++;
    else if (max_bond <= 128) prof.max_bond_bins[3]++;
    else if (max_bond <= 256) prof.max_bond_bins[4]++;
    else if (max_bond <= 512) prof.max_bond_bins[5]++;
    else prof.max_bond_bins[6]++;

    // detailed sample (up to max_samples)
    if (static_cast<int>(prof.samples.size()) < prof.max_samples) {
        prof.samples.emplace_back(m, n, keep, minmn, max_bond);
    }
}

struct SplitWorkspace {
    std::vector<double> s;
    std::vector<std::complex<double>> u;
    std::vector<std::complex<double>> vh;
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
    bool gate_stage = false,
    bool skip_precheck = false,
    bool force_qr_lq = false,
    SplitWorkspace* ws = nullptr
) {
    const int minmn = std::min(m, n);
    const double aspect =
        static_cast<double>(std::max(m, n)) / static_cast<double>(std::min(m, n));

    // --- Column-major conversion (one-time cost) ---
    // Transpose input from row-major to column-major for LAPACKE_COL_MAJOR.
    // This eliminates the internal malloc+transpose that LAPACKE_ROW_MAJOR does
    // for every LAPACK call. All LAPACK calls below use COL_MAJOR on a_col.
    const auto mn_size = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    std::vector<std::complex<double>> a_col(mn_size);
    transpose_rm_to_cm(a.data(), m, n, a_col.data());

    // force_qr_lq: skip both precheck and SVD, use QR/LQ directly.
    // This is correct when absorb != 0 and no truncation is needed.
    if (force_qr_lq && absorb != 0) {
        SplitPairResult out;
        out.left_shape = left_shape;
        out.left_shape.push_back(static_cast<py::ssize_t>(minmn));
        out.right_shape = {static_cast<py::ssize_t>(minmn)};
        out.right_shape.insert(out.right_shape.end(), right_shape.begin(), right_shape.end());

        std::vector<std::complex<double>> tau(minmn);
        std::vector<std::complex<double>> fact_col = a_col;

        if (absorb == -1) {
            // LQ decomposition: M = L * Q (column-major, Fortran LAPACK)
            int info_lq = fortran_zgelqf(m, n, fact_col.data(), m, tau.data());
            if (info_lq != 0) {
                throw std::runtime_error("zgelqf(fortran) failed with info=" + std::to_string(info_lq));
            }
            // Extract L (m × minmn, lower triangle of fact_col in col-major)
            // col-major: L[i,j] = fact_col[j*m + i], valid for j <= i
            out.left_data.assign(static_cast<std::size_t>(m) * minmn, std::complex<double>(0.0, 0.0));
            for (int i = 0; i < m; ++i) {
                const int jmax = std::min(i, minmn - 1);
                for (int j = 0; j <= jmax; ++j) {
                    out.left_data[static_cast<std::size_t>(i) * minmn + static_cast<std::size_t>(j)] =
                        fact_col[static_cast<std::size_t>(j) * m + static_cast<std::size_t>(i)];
                }
            }
            // Extract first minmn rows for zunglq (col-major rows are interleaved)
            std::vector<std::complex<double>> q_col(static_cast<std::size_t>(minmn) * n);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < minmn; ++i) {
                    q_col[static_cast<std::size_t>(j) * minmn + i] =
                        fact_col[static_cast<std::size_t>(j) * m + i];
                }
            }
            int info_q = fortran_zunglq(minmn, n, minmn, q_col.data(), minmn, tau.data());
            if (info_q != 0) {
                throw std::runtime_error("zunglq(fortran) failed with info=" + std::to_string(info_q));
            }
            // Convert Q from col-major to row-major output
            out.right_data.resize(static_cast<std::size_t>(minmn) * n);
            transpose_cm_to_rm(q_col.data(), minmn, n, out.right_data.data());
        } else {
            // QR decomposition: M = Q * R  (absorb == 1, column-major, Fortran LAPACK)
            int info_qr = fortran_zgeqrf(m, n, fact_col.data(), m, tau.data());
            if (info_qr != 0) {
                throw std::runtime_error("zgeqrf(fortran) failed with info=" + std::to_string(info_qr));
            }
            // Extract R (minmn × n, upper triangle of fact_col in col-major)
            // col-major: R[i,j] = fact_col[j*m + i], valid for j >= i
            out.right_data.assign(static_cast<std::size_t>(minmn) * n, std::complex<double>(0.0, 0.0));
            for (int i = 0; i < minmn; ++i) {
                for (int j = i; j < n; ++j) {
                    out.right_data[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] =
                        fact_col[static_cast<std::size_t>(j) * m + static_cast<std::size_t>(i)];
                }
            }
            // Extract first minmn columns for zungqr (contiguous in col-major)
            std::vector<std::complex<double>> q_col(static_cast<std::size_t>(m) * minmn);
            std::copy_n(fact_col.data(), static_cast<std::size_t>(m) * minmn, q_col.data());
            int info_q = fortran_zungqr(m, minmn, minmn, q_col.data(), m, tau.data());
            if (info_q != 0) {
                throw std::runtime_error("zungqr(fortran) failed with info=" + std::to_string(info_q));
            }
            // Convert Q from col-major to row-major output
            out.left_data.resize(static_cast<std::size_t>(m) * minmn);
            transpose_cm_to_rm(q_col.data(), m, minmn, out.left_data.data());
        }
        return out;
    }
    if (!skip_precheck && (absorb != 0) && (aspect >= tensor_cxx_full_keep_precheck_min_aspect())) {
        std::vector<std::complex<double>> a_vals_col = a_col;  // col-major copy
        std::vector<double> s_only(minmn);
        // Column-major SVD precheck via Fortran interface
        std::vector<std::complex<double>> pre_u_col(static_cast<size_t>(m) * minmn);
        std::vector<std::complex<double>> pre_vt_col(static_cast<size_t>(minmn) * n);
        int values_info = fortran_zgesdd(
            'S',
            m,
            n,
            a_vals_col.data(),
            m,        // lda = number of rows
            s_only.data(),
            pre_u_col.data(),
            m,        // ldu = m
            pre_vt_col.data(),
            minmn     // ldvt = minmn
        );
        if (values_info != 0) {
            throw std::runtime_error("zgesdd(col,precheck) failed with info=" + std::to_string(values_info));
        }
        const std::size_t keep_only = choose_keep(s_only, cutoff, cutoff_mode, max_bond);
        svd_profile_record(m, n, static_cast<int>(keep_only), minmn, max_bond);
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

            std::vector<std::complex<double>> tau(minmn);
            std::vector<std::complex<double>> fact_col = a_col;

            if (absorb == -1) {
                // LQ (col-major, Fortran LAPACK)
                int info_lq = fortran_zgelqf(m, n, fact_col.data(), m, tau.data());
                if (info_lq != 0) {
                    throw std::runtime_error("zgelqf(fortran) failed with info=" + std::to_string(info_lq));
                }
                // Extract L from col-major lower triangle
                out.left_data.assign(static_cast<std::size_t>(m) * minmn, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < m; ++i) {
                    const int jmax = std::min(i, minmn - 1);
                    for (int j = 0; j <= jmax; ++j) {
                        out.left_data[static_cast<std::size_t>(i) * minmn + static_cast<std::size_t>(j)] =
                            fact_col[static_cast<std::size_t>(j) * m + static_cast<std::size_t>(i)];
                    }
                }
                // Extract first minmn rows for zunglq
                std::vector<std::complex<double>> q_col(static_cast<std::size_t>(minmn) * n);
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < minmn; ++i) {
                        q_col[static_cast<std::size_t>(j) * minmn + i] =
                            fact_col[static_cast<std::size_t>(j) * m + i];
                    }
                }
                int info_q = fortran_zunglq(minmn, n, minmn, q_col.data(), minmn, tau.data());
                if (info_q != 0) {
                    throw std::runtime_error("zunglq(fortran) failed with info=" + std::to_string(info_q));
                }
                out.right_data.resize(static_cast<std::size_t>(minmn) * n);
                transpose_cm_to_rm(q_col.data(), minmn, n, out.right_data.data());
                return out;
            }

            if (absorb == 1) {
                // QR (col-major, Fortran LAPACK)
                int info_qr = fortran_zgeqrf(m, n, fact_col.data(), m, tau.data());
                if (info_qr != 0) {
                    throw std::runtime_error("zgeqrf(fortran) failed with info=" + std::to_string(info_qr));
                }
                // Extract R from col-major upper triangle
                out.right_data.assign(static_cast<std::size_t>(minmn) * n, std::complex<double>(0.0, 0.0));
                for (int i = 0; i < minmn; ++i) {
                    for (int j = i; j < n; ++j) {
                        out.right_data[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] =
                            fact_col[static_cast<std::size_t>(j) * m + static_cast<std::size_t>(i)];
                    }
                }
                // Extract first minmn columns for zungqr (contiguous in col-major)
                std::vector<std::complex<double>> q_col(static_cast<std::size_t>(m) * minmn);
                std::copy_n(fact_col.data(), static_cast<std::size_t>(m) * minmn, q_col.data());
                int info_q = fortran_zungqr(m, minmn, minmn, q_col.data(), m, tau.data());
                if (info_q != 0) {
                    throw std::runtime_error("zungqr(fortran) failed with info=" + std::to_string(info_q));
                }
                out.left_data.resize(static_cast<std::size_t>(m) * minmn);
                transpose_cm_to_rm(q_col.data(), m, minmn, out.left_data.data());
                return out;
            }
        }
    }

    std::vector<double> s_local;
    std::vector<std::complex<double>> u_local;
    std::vector<std::complex<double>> vh_local;
    std::vector<double>& s = (ws != nullptr) ? ws->s : s_local;
    std::vector<std::complex<double>>& u = (ws != nullptr) ? ws->u : u_local;
    std::vector<std::complex<double>>& vh_v = (ws != nullptr) ? ws->vh : vh_local;
    s.resize(minmn);
    u.resize(static_cast<std::size_t>(m) * minmn);
    vh_v.resize(static_cast<std::size_t>(minmn) * n);

    // Column-major SVD via Fortran interface — no LAPACKE overhead
    int info = fortran_zgesdd(
        'S',
        m,
        n,
        a_col.data(),
        m,        // lda = number of rows
        s.data(),
        u.data(),
        m,        // ldu = m
        vh_v.data(),
        minmn     // ldvt = minmn
    );
    if (info != 0) {
        throw std::runtime_error("zgesdd(col) failed with info=" + std::to_string(info));
    }

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);
    svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);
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

    // Use pre-allocated output buffers if workspace provided
    out.left_data.resize(static_cast<std::size_t>(m) * keep);
    out.right_data.resize(keep * static_cast<std::size_t>(n));

    // U is m×minmn col-major: U[r,k] = u[k*m + r]
    // VT is minmn×n col-major: VT[k,c] = vh_v[c*minmn + k]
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
                u[static_cast<std::size_t>(k) * m + r] * factor_left;
        }
        for (int c = 0; c < n; ++c) {
            out.right_data[k * static_cast<std::size_t>(n) + static_cast<std::size_t>(c)] =
                vh_v[static_cast<std::size_t>(c) * minmn + k] * factor_right;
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

    // swap never needs precheck: bond dimension doesn't grow, SVD once is enough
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
        renorm,
        nullptr, false, /*skip_precheck=*/true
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
    svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);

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
    std::vector<std::complex<double>> u(static_cast<std::size_t>(rows) * minmn);
    std::vector<std::complex<double>> vh(static_cast<std::size_t>(minmn) * cols);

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
    svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);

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
        for (std::size_t c = 0; c < static_cast<std::size_t>(cols); ++c) {
            right_data[k * static_cast<std::size_t>(cols) + c] = vh[k * static_cast<std::size_t>(cols) + c] * factor_right;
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

// --- Timing instrumentation for adjacent_gate_split ---
struct AdjGateTiming {
    double t_input_copy = 0;
    double t_gemm = 0;
    double t_gate_apply = 0;
    double t_svd = 0;
    double t_postprocess = 0;
    double t_output_copy = 0;
    double t_total = 0;
    long long call_count = 0;
    long long total_input_bytes = 0;
    long long total_output_bytes = 0;
    long long svd_mn_max = 0;
};
static AdjGateTiming g_adj_timing;

// --- MPS tensor structure for run_mps_gates ---
struct MPSTensor {
    std::vector<std::complex<double>> data;
    std::vector<py::ssize_t> shape;  // layout: middle=(left_bond,phys,right_bond),
                                     // left_end=(phys,right_bond), right_end=(left_bond,phys)
    std::size_t size() const { return data.size(); }
};

// --- Timing for run_mps_gates ---
struct RunMPSTiming {
    double t_phase1_copy = 0;  // numpy -> C++ vectors
    double t_gemm1 = 0;        // contract left @ right
    double t_gemm2 = 0;        // gate application
    double t_transpose = 0;    // block transpose
    double t_svd = 0;          // LAPACKE_zgesdd
    double t_truncate = 0;     // choose_keep + absorb
    double t_output = 0;       // build output tensors
    double t_phase3_copy = 0;  // C++ vectors -> numpy
    double t_omp_barrier = 0;  // OMP overhead
    long long call_count = 0;
    long long gate_count = 0;
    long long max_m = 0;
    long long max_n = 0;
    long long max_minmn = 0;
};
static RunMPSTiming g_run_mps_timing;

// Core computation: adjacent gate split on raw C++ data.
// Input tensors must be in standard layout:
//   left:  (left_env, di, bond)       — row-major
//   right: (bond, dj, right_env)      — row-major
// Output tensors are updated in-place with layout:
//   left:  (left_env, do_l, keep)     — row-major
//   right: (keep, do_r, right_env)    — row-major
static void adjacent_gate_split_core(
    MPSTensor& left,
    MPSTensor& right,
    const std::complex<double>* gate_data,  // (do_l, do_r, di, dj) row-major
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm,
    RunMPSTiming* timing = nullptr
) {
    const std::size_t left_ndim = left.shape.size();
    const std::size_t right_ndim = right.shape.size();
    const std::size_t left_env = (left_ndim == 3)
        ? static_cast<std::size_t>(left.shape[0]) : 1;
    const std::size_t di = static_cast<std::size_t>(
        left.shape[left_ndim - 2]);
    const std::size_t bond = static_cast<std::size_t>(
        left.shape[left_ndim - 1]);
    const std::size_t dj = static_cast<std::size_t>(
        right.shape[1]);
    const std::size_t right_env = (right_ndim == 3)
        ? static_cast<std::size_t>(right.shape[2]) : 1;
    const std::size_t do_l = di;  // physical dims match for standard gates
    const std::size_t do_r = dj;

    // Step 1: Contract left @ right → temp (left_env, di, dj, right_env)
    auto t_step1_start = std::chrono::high_resolution_clock::now();
    std::vector<std::complex<double>> temp(left_env * di * dj * right_env);
    {
        const std::complex<double> alpha = 1.0, beta = 0.0;
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
            static_cast<int>(left_env * di),
            static_cast<int>(dj * right_env),
            static_cast<int>(bond),
            &alpha,
            const_cast<std::complex<double>*>(left.data.data()),
            static_cast<int>(bond),
            const_cast<std::complex<double>*>(right.data.data()),
            static_cast<int>(dj * right_env),
            &beta,
            temp.data(),
            static_cast<int>(dj * right_env)
        );
    }
    auto t_step1_end = std::chrono::high_resolution_clock::now();

    // Step 2: Apply gate → SVD input matrix (rows, cols)
    // a[l, ol, oor, r] = sum_{il, ir} gate[ol, oor, il, ir] * temp[l, il, ir, r]
    const std::size_t rows = left_env * do_l;
    const std::size_t cols = do_r * right_env;

    auto t_gate_start = std::chrono::high_resolution_clock::now();
    std::vector<std::complex<double>> a(rows * cols);
    for (std::size_t l = 0; l < left_env; ++l) {
        for (std::size_t r = 0; r < right_env; ++r) {
            for (std::size_t ol = 0; ol < do_l; ++ol) {
                const std::size_t row = l * do_l + ol;
                for (std::size_t oor = 0; oor < do_r; ++oor) {
                    const std::size_t col = oor * right_env + r;
                    std::complex<double> acc = 0.0;
                    for (std::size_t il = 0; il < di; ++il) {
                        for (std::size_t ir = 0; ir < dj; ++ir) {
                            acc += gate_data[(ol * do_r + oor) * di * dj + il * dj + ir]
                                 * temp[(l * di + il) * (dj * right_env) + ir * right_env + r];
                        }
                    }
                    a[row * cols + col] = acc;
                }
            }
        }
    }
    auto t_gate_end = std::chrono::high_resolution_clock::now();

    // Step 3: SVD with precheck optimization
    // When absorb != 0 and keep == minmn (no truncation), use cheaper QR/LQ
    // decomposition instead of full SVD. This is much faster for large matrices.
    auto t_svd_start = std::chrono::high_resolution_clock::now();
    const int m = static_cast<int>(rows);
    const int n = static_cast<int>(cols);
    const int minmn = std::min(m, n);
    bool used_shortcut = false;

    std::vector<double> s(minmn);
    std::vector<std::complex<double>> u(rows * minmn);
    std::vector<std::complex<double>> vh(static_cast<std::size_t>(minmn) * cols);

    // Precheck: try values-only SVD to check if truncation is needed.
    // Note: QR/LQ shortcut disabled — produces different numerical results than SVD.
    // Keeping the values-only check for potential future use (e.g., to skip U/V computation).
    if (false) {  // Disabled: QR/LQ shortcut not numerically equivalent to SVD for MPS
        std::vector<std::complex<double>> a_copy = a;  // zgesdd overwrites input
        std::vector<double> s_precheck(minmn);
        const int precheck_info = scipy_LAPACKE_zgesdd(
            LAPACK_ROW_MAJOR, 'N', m, n,
            a_copy.data(), n, s_precheck.data(),
            nullptr, 1, nullptr, 1
        );
        if (precheck_info == 0) {
            const std::size_t keep_precheck = choose_keep(
                s_precheck, cutoff, cutoff_mode, max_bond);
            svd_profile_record(m, n, static_cast<int>(keep_precheck), minmn, max_bond);

            if (keep_precheck == static_cast<std::size_t>(minmn)) {
                // Full keep: use QR or LQ instead of full SVD
                used_shortcut = true;

                if (absorb == -1) {
                    // LQ decomposition: A = LQ, absorb into left
                    std::vector<std::complex<double>> tau(minmn);
                    const int info_lq = scipy_LAPACKE_zgelqf(
                        LAPACK_ROW_MAJOR, m, n, a.data(), n, tau.data());
                    if (info_lq != 0) {
                        throw std::runtime_error("zgelqf failed in gate_split, info="
                                                 + std::to_string(info_lq));
                    }
                    // Left = L (m x minmn lower triangular)
                    left.data.assign(rows * minmn, 0.0);
                    for (int i = 0; i < m; ++i) {
                        const int jmax = std::min(i, minmn - 1);
                        for (int j = 0; j <= jmax; ++j) {
                            left.data[static_cast<std::size_t>(i) * minmn + j] =
                                a[static_cast<std::size_t>(i) * n + j];
                        }
                    }
                    // Right = Q (minmn x n, from rows 0..minmn-1, then zunglq)
                    right.data.assign(a.begin(),
                                      a.begin() + static_cast<std::size_t>(minmn) * n);
                    const int info_q = scipy_LAPACKE_zunglq(
                        LAPACK_ROW_MAJOR, minmn, n, minmn,
                        right.data.data(), n, tau.data());
                    if (info_q != 0) {
                        throw std::runtime_error("zunglq failed in gate_split, info="
                                                 + std::to_string(info_q));
                    }
                } else {
                    // QR decomposition: A = QR, absorb into right (absorb == 1)
                    std::vector<std::complex<double>> tau(minmn);
                    const int info_qr = scipy_LAPACKE_zgeqrf(
                        LAPACK_ROW_MAJOR, m, n, a.data(), n, tau.data());
                    if (info_qr != 0) {
                        throw std::runtime_error("zgeqrf failed in gate_split, info="
                                                 + std::to_string(info_qr));
                    }
                    // Right = R (minmn x n upper triangular)
                    right.data.assign(static_cast<std::size_t>(minmn) * cols, 0.0);
                    for (int i = 0; i < minmn; ++i) {
                        for (int j = i; j < n; ++j) {
                            right.data[static_cast<std::size_t>(i) * n + j] =
                                a[static_cast<std::size_t>(i) * n + j];
                        }
                    }
                    // Left = Q (m x minmn, then zungqr)
                    left.data.assign(static_cast<std::size_t>(m) * minmn, 0.0);
                    for (int i = 0; i < m; ++i) {
                        for (int j = 0; j < minmn; ++j) {
                            left.data[static_cast<std::size_t>(i) * minmn + j] =
                                a[static_cast<std::size_t>(i) * n + j];
                        }
                    }
                    const int info_q = scipy_LAPACKE_zungqr(
                        LAPACK_ROW_MAJOR, m, minmn, minmn,
                        left.data.data(), minmn, tau.data());
                    if (info_q != 0) {
                        throw std::runtime_error("zungqr failed in gate_split, info="
                                                 + std::to_string(info_q));
                    }
                }

                // Set shapes
                const std::size_t keep = static_cast<std::size_t>(minmn);
                left.shape.clear();
                if (left_ndim == 3) left.shape = {left_env, do_l, keep};
                else left.shape = {do_l, keep};
                right.shape.clear();
                if (right_ndim == 3) right.shape = {keep, do_r, right_env};
                else right.shape = {keep, do_r};

                if (timing) {
                    timing->gate_count++;
                    timing->max_m = std::max(timing->max_m, (long long)m);
                    timing->max_n = std::max(timing->max_n, (long long)n);
                    timing->max_minmn = std::max(timing->max_minmn, (long long)minmn);
                }
            }
        }
    }

    if (!used_shortcut) {
        // Full SVD path
        const int info = scipy_LAPACKE_zgesdd(
            LAPACK_ROW_MAJOR, 'S', m, n, a.data(), n,
            s.data(), u.data(), minmn, vh.data(), n
        );
        if (info != 0) {
            throw std::runtime_error("zgesdd failed in adjacent_gate_split_core, info="
                                     + std::to_string(info));
        }
        auto t_svd_end = std::chrono::high_resolution_clock::now();

        // Step 4: Truncate
        const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);
        svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);

        double old_norm = 0.0, new_norm = 0.0;
        if (renorm != 0) {
            for (double v : s) old_norm += std::pow(v, renorm);
            for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
        }
        const double scale = (renorm != 0 && new_norm > 0.0)
            ? std::pow(old_norm / new_norm, 1.0 / renorm) : 1.0;

        // Step 5: Build output tensors with absorb factors
        // Left output: (left_env, do_l, keep) row-major
        left.data.assign(left_env * do_l * keep, 0.0);
        left.shape.clear();
        if (left_ndim == 3) left.shape = {left_env, do_l, keep};
        else left.shape = {do_l, keep};
        for (std::size_t k = 0; k < keep; ++k) {
            const double fl = (absorb == 0) ? std::sqrt(s[k] * scale) :
                              (absorb == -1) ? s[k] * scale : 1.0;
            const std::complex<double> f(fl);
            for (std::size_t r = 0; r < rows; ++r) {
                left.data[r * keep + k] = u[r * minmn + k] * f;
            }
        }

        // Right output: (keep, do_r, right_env) row-major
        right.data.assign(keep * do_r * right_env, 0.0);
        right.shape.clear();
        if (right_ndim == 3) right.shape = {keep, do_r, right_env};
        else right.shape = {keep, do_r};
        for (std::size_t k = 0; k < keep; ++k) {
            const double fr = (absorb == 0) ? std::sqrt(s[k] * scale) :
                              (absorb == 1) ? s[k] * scale : 1.0;
            const std::complex<double> f(fr);
            for (std::size_t c = 0; c < cols; ++c) {
                right.data[k * cols + c] = vh[k * cols + c] * f;
            }
        }
    } // end if (!used_shortcut)

    // Accumulate timing
    if (timing) {
        timing->gate_count++;
        timing->t_gemm1 += std::chrono::duration<double>(t_step1_end - t_step1_start).count();
        timing->t_gemm2 += std::chrono::duration<double>(t_gate_start - t_step1_end).count();
        timing->t_transpose += std::chrono::duration<double>(t_gate_end - t_gate_start).count();
        auto t_now = std::chrono::high_resolution_clock::now();
        timing->t_svd += std::chrono::duration<double>(t_now - t_svd_start).count();
        if (m > timing->max_m) timing->max_m = m;
        if (n > timing->max_n) timing->max_n = n;
        if (minmn > timing->max_minmn) timing->max_minmn = minmn;
    }
}

// --- run_mps_gates: process all adjacent gates in C++ ---
// Input:  tensor_chain = [t0, ..., tN-1] numpy arrays (standard MPS layout)
//         gate_matrices = list of gate numpy arrays (do_l, do_r, di, dj)
//         gate_sites = list of [i, j] pairs (i and j must be adjacent)
//         absorb, cutoff, cutoff_mode, max_bond, renorm = SVD params
// Output: updated tensor_chain as list of numpy arrays
// Output: updated tensor_chain as list of numpy arrays
py::list run_mps_gates(
    py::list tensor_chain,
    py::list gate_matrices,
    py::list gate_sites,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    // Phase 1: Extract all data (GIL held)
    auto t_p1_start = std::chrono::high_resolution_clock::now();
    const std::size_t n_sites = py::len(tensor_chain);
    const std::size_t n_gates = py::len(gate_matrices);
    std::vector<MPSTensor> chain(n_sites);
    for (std::size_t i = 0; i < n_sites; ++i) {
        auto info = tensor_chain[i].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        chain[i].shape.assign(info.shape.begin(), info.shape.end());
        std::size_t total = 1;
        for (auto d : info.shape) total *= d;
        chain[i].data.assign(ptr, ptr + total);
    }
    std::vector<std::vector<std::complex<double>>> gates(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto info = gate_matrices[g].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::size_t total = 1;
        for (std::size_t d = 0; d < (std::size_t)info.ndim; ++d)
            total *= info.shape[d];
        gates[g].assign(ptr, ptr + total);
    }
    std::vector<std::pair<std::size_t, std::size_t>> sites(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto t = gate_sites[g].cast<py::tuple>();
        sites[g] = {py::cast<std::size_t>(t[0]), py::cast<std::size_t>(t[1])};
    }

    // Phase 2: Process gates (release GIL for computation)
    // Check if all gates are pairwise independent (no overlapping sites)
    bool all_independent = true;
    if (n_gates > 1) {
        for (std::size_t g = 0; g < n_gates && all_independent; ++g) {
            for (std::size_t h = g + 1; h < n_gates && all_independent; ++h) {
                auto [si, sj] = sites[g];
                auto [sh, sk] = sites[h];
                if (si == sh || si == sk || sj == sh || sj == sk) {
                    all_independent = false;
                }
            }
        }
    }

    if (all_independent && n_gates > 1) {
        // Parallel execution: each gate touches disjoint sites
        // Reduce BLAS threads to 1 to avoid oversubscription with OMP
        int saved_blas_threads = 1;
        #if USE_MKL_THREADS
        saved_blas_threads = MKL_Get_Max_Threads();
        MKL_Set_Num_Threads(1);
        #endif
        #if USE_BLIS_MT
        saved_blas_threads = bli_thread_get_num_threads();
        bli_thread_set_num_threads(1);
        #endif
        // LPT scheduling: sort gates by descending estimated cost so dynamic
        // scheduler assigns the largest tasks first, improving load balance.
        std::vector<std::size_t> order(n_gates);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            auto [ai, aj] = sites[a];
            auto [bi, bj] = sites[b];
            std::size_t cost_a = chain[ai].data.size() * chain[aj].data.size();
            std::size_t cost_b = chain[bi].data.size() * chain[bj].data.size();
            return cost_a > cost_b;
        });
        {
            py::gil_scoped_release release;
            #pragma omp parallel for schedule(dynamic, 1)
            for (std::size_t g = 0; g < n_gates; ++g) {
                std::size_t idx = order[g];
                auto [si, sj] = sites[idx];
                adjacent_gate_split_core(
                    chain[si], chain[sj],
                    gates[idx].data(),
                    absorb, cutoff, cutoff_mode, max_bond, renorm,
                    &g_run_mps_timing
                );
            }
        }
        #if USE_MKL_THREADS
        MKL_Set_Num_Threads(saved_blas_threads);
        #endif
        #if USE_BLIS_MT
        bli_thread_set_num_threads(saved_blas_threads);
        #endif
    } else {
        // Sequential: gates have overlapping sites, must process in order
        py::gil_scoped_release release;
        for (std::size_t g = 0; g < n_gates; ++g) {
            auto [si, sj] = sites[g];
            adjacent_gate_split_core(
                chain[si], chain[sj],
                gates[g].data(),
                absorb, cutoff, cutoff_mode, max_bond, renorm,
                &g_run_mps_timing
            );
        }
    }

    // Phase 3: Convert back to numpy (GIL held)
    auto t_p3_start = std::chrono::high_resolution_clock::now();
    py::list result;
    for (std::size_t i = 0; i < n_sites; ++i) {
        result.append(py::array_t<std::complex<double>>(
            chain[i].shape, chain[i].data.data()));
    }
    g_run_mps_timing.t_phase3_copy += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_p3_start).count();
    g_run_mps_timing.call_count++;
    return result;
}

// ----------------------------------------------------------------
// Helper: canonicalize bond between chain[site] and chain[site+1]
// Equivalent to Python's tensor_canonize_bond(T1, T2, absorb="right")
// Makes chain[site] isometric via QR, absorbs R into chain[site+1].
// Handles 2D boundary tensors (left_end, right_end).
// ----------------------------------------------------------------
static void canonize_bond_mps(std::vector<MPSTensor>& chain, std::size_t site) {
    auto& left = chain[site];
    auto& right = chain[site + 1];

    // Determine dimensions for left tensor
    // left layout: (left_env, phys, bond) or (phys, bond) for left_end
    const std::size_t left_ndim = left.shape.size();
    const std::size_t left_env = (left_ndim == 3) ? left.shape[0] : 1;
    const std::size_t left_phys = left.shape[left_ndim - 2];
    const std::size_t bond = left.shape[left_ndim - 1];

    // right layout: (bond, phys, right_env) or (bond, phys) for right_end
    const std::size_t right_ndim = right.shape.size();
    const std::size_t right_phys = right.shape[1];
    const std::size_t right_env = (right_ndim == 3) ? right.shape[2] : 1;

    const int m = static_cast<int>(left_env * left_phys);
    const int n = static_cast<int>(bond);
    const int minmn = std::min(m, n);
    if (minmn == 0) return;

    // QR of left reshaped as (m, n)
    std::vector<std::complex<double>> tau(minmn);
    int info_qr = scipy_LAPACKE_zgeqrf(
        LAPACK_ROW_MAJOR, m, n, left.data.data(), n, tau.data()
    );
    if (info_qr != 0) return;

    // Extract R (minmn × n upper triangular)
    std::vector<std::complex<double>> R(static_cast<std::size_t>(minmn) * n, 0.0);
    for (int i = 0; i < minmn; ++i)
        for (int j = i; j < n; ++j)
            R[static_cast<std::size_t>(i) * n + j] =
                left.data[static_cast<std::size_t>(i) * n + j];

    // Form Q
    std::vector<std::complex<double>> Q_work(static_cast<std::size_t>(m) * minmn);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < minmn; ++j)
            Q_work[static_cast<std::size_t>(i) * minmn + j] =
                left.data[static_cast<std::size_t>(i) * n + j];
    scipy_LAPACKE_zungqr(LAPACK_ROW_MAJOR, m, minmn, minmn,
                          Q_work.data(), minmn, tau.data());

    // Update left tensor
    left.data = std::move(Q_work);
    if (left_ndim == 3) {
        left.shape = {static_cast<py::ssize_t>(left_env),
                      static_cast<py::ssize_t>(left_phys),
                      static_cast<py::ssize_t>(minmn)};
    } else {
        left.shape = {static_cast<py::ssize_t>(left_phys),
                      static_cast<py::ssize_t>(minmn)};
    }

    // Multiply R × right → new_right
    const int right_cols = static_cast<int>(right_phys * right_env);
    std::vector<std::complex<double>> new_right(static_cast<std::size_t>(minmn) * right_phys * right_env);
    const std::complex<double> alpha = 1.0, beta = 0.0;
    scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                      minmn, right_cols, n, &alpha,
                      R.data(), n, right.data.data(), right_cols,
                      &beta, new_right.data(), right_cols);

    right.data = std::move(new_right);
    if (right_ndim == 3) {
        right.shape = {static_cast<py::ssize_t>(minmn),
                       static_cast<py::ssize_t>(right_phys),
                       static_cast<py::ssize_t>(right_env)};
    } else {
        right.shape = {static_cast<py::ssize_t>(minmn),
                       static_cast<py::ssize_t>(right_phys)};
    }
}

// ----------------------------------------------------------------
// Helper: right canonize site i — makes site[i] right-isometric
// Equivalent to Python's right_canonize_site(i):
//   tl, tr = self[i-1], self[i]
//   tensor_canonize_bond(tr, tl)  — note: tr is T1, tl is T2
// This does QR on site[i] (reshaped as matrix), absorbs R into site[i-1].
// For site[i] layout (left_bond, phys, right_bond):
//   Reshape as (left_bond, phys*right_bond), do LQ decomposition
//   site[i] ← Q (right-isometric), site[i-1] absorbs L factor
// Actually: Python calls tensor_canonize_bond(tr, tl) which splits tr by its
// left indices and absorbs R into tl. For site[i] with shape (lb, p, rb):
//   left indices = left_bond (bond to site[i-1])
//   split: QR(site[i] reshaped as (lb, p*rb)) → Q(lb, minmn), R(minmn, p*rb)
//   site[i] ← Q reshaped to (lb, minmn) — wait, that's wrong for right canonize
//
// Actually: tensor_canonize_bond(tr, tl) splits tr using left indices (bond to tl)
// So for tr = site[i] with inds (bond_left, phys, bond_right):
//   left_ix = bond_left (the bond connecting to tl=site[i-1])
//   lix = left indices of tr = {bond_left}
//   tr.split(lix) → QR decompose the matrix formed by grouping lix
//   M = tr reshaped as (lb, p*rb) → QR → Q(lb, minmn), R(minmn, p*rb)
//   new_tr = Q reshaped (lb, minmn)... but we need to handle ndim
//   tl = site[i-1] absorbs R: new_tl = tl × R
//
// But wait — that makes site[i] have shape (lb, minmn) which changes its ndim.
// Actually Python's tensor_canonize_bond does:
//   new_T1 = Q part (left indices × minmn), new_T2 = R × T2
// For site[i] (tr): left ix = {bond_left}, so split produces (bond_left, minmn)
// That's only 2D — but Python keeps it as a tensor with bond_left and the new bond
// Then site[i-1] (tl) gets R multiplied in: site[i-1] × R → new site[i-1]
//
// For MPS tensors this is simpler: we just do QR on site[i] and absorb R into site[i-1]
// site[i]: (lb, phys, rb) → reshape (lb, phys*rb) → QR → Q(lb, k), R(k, phys*rb)
// site[i] ← Q reshaped (lb, k) — but this loses the phys and rb dims!
//
// Hmm, that can't be right. Let me re-examine.
// In Python: tensor_canonize_bond(tr, tl) — tr and tl share a bond index.
// The split is: tr.split(left_indices=left_ix_of_tr) where left_ix = bond to tl
// This reshapes tr into (left_env*phys, right_env) or similar, then QR splits it.
// For site[i] shape (lb, phys, rb): the bond to site[i-1] is axis 0 (lb)
// left_ix = {bond at axis 0}, remaining ix = {phys, rb}
// Reshape: (lb, phys*rb) → QR → Q(lb, k), R(k, phys*rb)
// new site[i] = Q reshaped to (lb, k) → but that's only 2D for a 3D tensor
//
// Actually in Python the tensor keeps its indices, just the bond dimension changes.
// Q(lb, k) would be reshaped as (lb, k) — a 2D tensor. That means site[i] goes from
// (lb, phys, rb) to (lb, k). That doesn't make sense for an MPS tensor.
//
// Let me re-read Python more carefully:
// right_canonize_site(i): tl, tr = self[i-1], self[i]; tensor_canonize_bond(tr, tl)
// tensor_canonize_bond(T1, T2): shared bond between T1 and T2
//   lix = T1's indices that are NOT the shared bond — "left" indices of T1
//   T1.split(lix) → QR → new_T1 has indices (*lix, new_bond), R has (new_bond, *remaining)
//   T2 absorbs R
//
// For right_canonize_site(i):
//   T1 = site[i], T2 = site[i-1]
//   shared bond = bond between site[i-1] and site[i], which is site[i]'s axis 0
//   lix = site[i]'s indices minus the shared bond = {phys, right_bond}
//   So: reshape site[i] as (phys*right_bond, left_bond) — group lix on the left
//   QR: M(phys*rb, lb) = Q(phys*rb, k) × R(k, lb)
//   new site[i] = Q reshaped to (phys, rb, k) — 3D, indices (phys, rb, new_bond)
//   R(k, lb) absorbed into site[i-1]: new site[i-1] = R × site[i-1]
//
// Wait, but the standard layout for site[i] is (left_bond, phys, right_bond).
// The shared bond with site[i-1] is left_bond (axis 0).
// lix = {phys (axis 1), right_bond (axis 2)}
// Reshape: (phys*rb, lb) — rows = product of lix dims, cols = bond dim
// QR: Q(phys*rb, k), R(k, lb)
// new site[i] = Q → reshape to (k, phys, rb)... no wait
//
// Let me think about this differently. In tensor_canonize_bond:
//   lix are the "left" split indices of T1
//   T1.split(lix, method='qr') groups lix as left and rest as right
//   M = T1 grouped as (product(lix_dims), product(rest_dims))
//   QR(M) → Q(product(lix_dims), k), R(k, product(rest_dims))
//   new_T1 has shape (*lix_dims, k)
//   R gets absorbed into T2
//
// For right_canonize_site(i): T1=site[i], T2=site[i-1]
//   shared_bond = left_bond of site[i] (axis 0)
//   lix = {phys (axis 1), right_bond (axis 2)}
//   rest = {left_bond (axis 0)} — the shared bond
//   M = (phys*rb, lb) — rows by lix, cols by rest
//   QR: Q(phys*rb, k), R(k, lb)
//   new site[i] = Q reshaped to (phys, rb, k) — but standard layout is (lb, phys, rb)
//
// Hmm, the index ordering matters. Actually in Python the tensor keeps its
// index structure, so new_T1 has indices (*lix, new_bond) = (phys, right_bond, new_bond)
// and T2 absorbs R along its bond to T1.
//
// For MPS in C++, we need to be careful about the layout.
// After right_canonize, site[i] should have layout compatible with standard MPS.
// But the physical and bond indices get reordered.
//
// Actually, for the MPS tensors in our C++ code, the layout is fixed:
// site[i]: (left_bond, phys, right_bond) for interior, or (phys, right_bond) for left_end
// The QR split changes bond dimensions but preserves the physical dimension.
//
// For right canonize of site[i], the key operation is:
// Split site[i] between its left bond and (phys, right_bond):
//   M = reshape site[i] as (lb, phys*rb) → transpose to (phys*rb, lb)
//   LQ: M = L × Q where L is (phys*rb, k) lower triangular, Q is (k, lb) unitary
//   Wait, that's LQ not QR.
//
// Actually, the simplest approach: just do what Python does.
// Python calls tensor_canonize_bond(tr=site[i], tl=site[i-1])
// tensor_canonize_bond(T1, T2, absorb="right"):
//   bond_ix = T1 ∩ T2 (shared bond index)
//   lix = T1 indices - bond_ix
//   T1_left = T1.fuse(lix) → matrix rows
//   T1_right = T1.fuse(others={bond_ix}) → matrix cols
//   M = (rows, cols) = (prod(lix_dims), bond_dim)
//   QR(M) → Q(rows, k), R(k, cols)
//   new_T1 = Q.unfuse(lix + new_bond)
//   T2 absorbs R along the shared bond
//
// For site[i] (lb, phys, rb), bond to site[i-1] is axis 0 (lb):
//   lix = {axis 1 (phys), axis 2 (rb)}
//   M = (phys*rb, lb)
//   QR: Q(phys*rb, k), R(k, lb)
//   new site[i] has indices (phys, rb, k) → but standard is (lb, phys, rb)!
//   This means the layout CHANGES. After right canonize, site[i] is (phys, rb, k)
//   where k is the new left bond dimension.
//   site[i-1] absorbs R(k, lb): site[i-1] was (ll, pl, lb) → R × site[i-1]
//   R(k, lb) × site[i-1]_reshaped(lb, pl*rl) → (k, pl*rl) → (k, pl, rl)
//
// Hmm this changes site[i]'s layout from (lb, phys, rb) to (phys, rb, k).
// That's problematic because subsequent operations expect (lb, phys, rb).
//
// WAIT — I think I'm overcomplicating this. In Python, the tensors have named
// indices, so the layout doesn't matter as long as indices are tracked.
// In C++, we have fixed positional layouts.
//
// Let me reconsider. For our MPS:
// canonize_bond_mps(chain, site) = left_canonize_site(site):
//   QR on chain[site] reshaped as (left_env*phys, bond) → Q, R
//   chain[site] ← Q, chain[site+1] ← R × chain[site+1]
//   Layout preserved: chain[site] stays (left_env, phys, k), chain[site+1] stays (k, phys2, right_env)
//
// For right_canonize, we want the REVERSE:
//   Make chain[site] right-isometric by absorbing into chain[site-1]
//   chain[site] shape (lb, phys, rb): split between (lb) and (phys, rb)
//   Reshape as (lb, phys*rb) → do LQ (not QR)
//   L(lb, k) × Q(k, phys*rb)
//   chain[site] ← Q reshaped as (k, phys, rb)
//   chain[site-1] ← chain[site-1] × L → (ll, pl, lb) × (lb, k) → (ll, pl, k)
//
// This preserves layout! chain[site] goes from (lb, phys, rb) to (k, phys, rb),
// chain[site-1] goes from (ll, pl, lb) to (ll, pl, k).
// The left bond dimension may shrink if lb > phys*rb, or stay if lb <= phys*rb.
// ----------------------------------------------------------------
static void right_canonize_site_mps(std::vector<MPSTensor>& chain, std::size_t site) {
    // site must be >= 1
    auto& ts = chain[site];
    auto& left = chain[site - 1];

    // ts layout: (lb, phys, rb) for interior, or (phys, rb) for right_end
    const std::size_t ts_ndim = ts.shape.size();
    std::size_t lb, phys, rb;
    if (ts_ndim == 3) {
        lb = ts.shape[0]; phys = ts.shape[1]; rb = ts.shape[2];
    } else {
        // right_end: (phys, rb) — lb=1
        lb = 1; phys = ts.shape[0]; rb = ts.shape[1];
    }

    // left layout: (ll, pl, lb) for interior, or (pl, lb) for left_end
    const std::size_t left_ndim = left.shape.size();
    const std::size_t left_last = left.shape[left_ndim - 1];  // should == lb

    // LQ decomposition of ts reshaped as (lb, phys*rb)
    const int m = static_cast<int>(lb);
    const int n = static_cast<int>(phys * rb);
    const int minmn = std::min(m, n);
    if (minmn == 0) return;

    // ts data is already row-major (lb, phys*rb)
    // LQ: A = L × Q
    // zgelqf computes LQ factorization: A = L × Q
    // Then zunglq forms the explicit Q matrix
    std::vector<std::complex<double>> tau_lq(minmn);
    int info_lq = scipy_LAPACKE_zgelqf(
        LAPACK_ROW_MAJOR, m, n, ts.data.data(), n, tau_lq.data()
    );
    if (info_lq != 0) return;

    // Extract L: (m × minmn) lower trapezoidal from ts
    // After zgelqf, L is stored in the lower triangle and Q in the upper
    // For row-major: L(i,j) for j <= i is in ts[i*n + j]
    std::vector<std::complex<double>> L(static_cast<std::size_t>(m) * minmn, 0.0);
    for (int i = 0; i < m; ++i) {
        int j_max = std::min(i + 1, minmn);
        for (int j = 0; j < j_max; ++j)
            L[static_cast<std::size_t>(i) * minmn + j] =
                ts.data[static_cast<std::size_t>(i) * n + j];
    }

    // Form explicit Q from the LQ factorization
    // Q is (minmn, n)
    std::vector<std::complex<double>> Q_work(static_cast<std::size_t>(minmn) * n);
    // Copy the relevant part for zunglq
    for (int i = 0; i < minmn; ++i)
        for (int j = 0; j < n; ++j)
            Q_work[static_cast<std::size_t>(i) * n + j] =
                ts.data[static_cast<std::size_t>(i) * n + j];
    scipy_LAPACKE_zunglq(LAPACK_ROW_MAJOR, minmn, n, minmn,
                          Q_work.data(), n, tau_lq.data());

    // Update ts: Q reshaped to (k=minmn, phys, rb) or (phys, rb) for right_end case
    // Actually ts was (lb, phys, rb) → now (minmn, phys, rb)
    // But Q is (minmn, phys*rb), so reshape:
    ts.data = std::move(Q_work);
    if (ts_ndim == 3) {
        ts.shape = {static_cast<py::ssize_t>(minmn),
                    static_cast<py::ssize_t>(phys),
                    static_cast<py::ssize_t>(rb)};
    } else {
        // right_end was (phys, rb) with lb=1, now could be (1, phys, rb) or (minmn, phys, rb)
        // For right_end with lb=1, minmn = min(1, phys*rb) = 1
        // Keep as (phys, rb) — the minmn=1 factor gets absorbed
        // Actually Q is (1, phys*rb), which should be (phys, rb) reshaped
        // No — Q is (minmn, n) = (1, phys*rb). For right_end, we want (phys, rb).
        // Since minmn=1, we can just keep (1, phys*rb) as phys, rb... no
        // The layout for right_end is (phys, rb). After LQ with m=1:
        // L is (1,1), Q is (1, phys*rb). site should be Q reshaped as (phys, rb)?
        // No — Q is (1, phys*rb) but the new left bond is minmn=1.
        // So ts = (1, phys, rb) — but we started with 2D (phys, rb).
        // For consistency, keep 2D: Q data is (1, phys*rb), first dim is trivially 1
        ts.shape = {static_cast<py::ssize_t>(phys),
                    static_cast<py::ssize_t>(rb)};
        // Data is already in (1, phys*rb) layout which equals (phys*rb) = (phys, rb) flattened
    }

    // Update left: left × L → new_left
    // left is (..., left_last) where left_last = lb
    // L is (lb, minmn) — wait, L is (m, minmn) = (lb, minmn)
    // new_left = left_reshaped × L: (ll*pl, lb) × (lb, minmn) → (ll*pl, minmn)
    const std::size_t left_rows = left.data.size() / left_last;
    const int left_cols_new = minmn;
    std::vector<std::complex<double>> new_left(left_rows * minmn);
    const std::complex<double> alpha = 1.0, beta = 0.0;
    scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                      static_cast<int>(left_rows), left_cols_new,
                      static_cast<int>(left_last), &alpha,
                      left.data.data(), static_cast<int>(left_last),
                      L.data(), minmn,
                      &beta, new_left.data(), left_cols_new);

    left.data = std::move(new_left);
    left.shape[left_ndim - 1] = static_cast<py::ssize_t>(minmn);
}

// ----------------------------------------------------------------
// Shift orthogonality center from (cur_min..cur_max) to cover (target_min..target_max)
// Equivalent to Python's canonicalize(where, cur_orthog, info)
// When target is already within current center, skip unnecessary moves.
// ----------------------------------------------------------------
static void canonicalize_to_sites(
    std::vector<MPSTensor>& chain, int n_sites,
    int target_min, int target_max,
    int& cur_min, int& cur_max
) {
    // Clamp target to valid range
    target_min = std::max(0, std::min(target_min, n_sites - 1));
    target_max = std::max(target_min, std::min(target_max, n_sites - 1));

    // Shrink from left if needed: cur_min → target_min
    if (target_min > cur_min) {
        for (int s = cur_min; s < target_min; ++s) {
            canonize_bond_mps(chain, static_cast<std::size_t>(s));
        }
        cur_min = target_min;
    }

    // Shrink from right if needed: cur_max → target_max
    if (target_max < cur_max) {
        for (int s = cur_max; s > target_max; --s) {
            if (s <= cur_min) break;
            right_canonize_site_mps(chain, static_cast<std::size_t>(s));
        }
        cur_max = target_max;
    }

    // Expand left if needed: cur_min → target_min
    if (target_min < cur_min) {
        for (int s = cur_min - 1; s >= target_min; --s) {
            right_canonize_site_mps(chain, static_cast<std::size_t>(s + 1));
        }
        cur_min = target_min;
    }

    // Expand right if needed: cur_max → target_max
    if (target_max > cur_max) {
        for (int s = cur_max; s < target_max; ++s) {
            canonize_bond_mps(chain, static_cast<std::size_t>(s));
        }
        cur_max = target_max;
    }
}

// ----------------------------------------------------------------
// Helper: swap adjacent sites with canonicalization
// Equivalent to Python's canonicalize_((i,j)) + adjacent_swap_split
// Swaps physical indices of chain[site] and chain[site+1]
// ----------------------------------------------------------------
static void swap_adjacent_with_canon(
    std::vector<MPSTensor>& chain, std::size_t site,
    int absorb, double cutoff, int cutoff_mode, int max_bond, int renorm,
    bool do_canon = true
) {
    // Optionally canonicalize the bond first
    if (do_canon) canonize_bond_mps(chain, site);

    auto& left = chain[site];
    auto& right = chain[site + 1];

    // Dimensions after canonization
    const std::size_t left_ndim = left.shape.size();
    const std::size_t left_env = (left_ndim == 3) ? left.shape[0] : 1;
    const std::size_t left_phys = left.shape[left_ndim - 2];
    const std::size_t bond = left.shape[left_ndim - 1];
    const std::size_t right_ndim = right.shape.size();
    const std::size_t right_phys = right.shape[1];
    const std::size_t right_env = (right_ndim == 3) ? right.shape[2] : 1;

    // Contract left × right → temp (left_env, left_phys, right_phys, right_env)
    const std::complex<double> alpha_c = 1.0, beta_c = 0.0;
    std::vector<std::complex<double>> temp(left_env * left_phys * right_phys * right_env);
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
        static_cast<int>(left_env * left_phys),
        static_cast<int>(right_phys * right_env),
        static_cast<int>(bond),
        &alpha_c, left.data.data(), static_cast<int>(bond),
        right.data.data(), static_cast<int>(right_phys * right_env),
        &beta_c, temp.data(), static_cast<int>(right_phys * right_env)
    );

    // Reshape as swap matrix: (left_env*right_phys, left_phys*right_env)
    // Swap physical indices: temp[l, il, ir, r] → matrix[l*right_phys+ir, il*right_env+r]
    const std::size_t rows = left_env * right_phys;
    const std::size_t cols = left_phys * right_env;
    std::vector<std::complex<double>> mat(rows * cols);
    for (std::size_t l = 0; l < left_env; ++l)
        for (std::size_t il = 0; il < left_phys; ++il)
            for (std::size_t ir = 0; ir < right_phys; ++ir)
                for (std::size_t r = 0; r < right_env; ++r)
                    mat[(l * right_phys + ir) * cols + il * right_env + r] =
                        temp[(l * left_phys + il) * (right_phys * right_env) + ir * right_env + r];

    // Split matrix
    auto lr = split_matrix_to_pair_result(
        mat, static_cast<int>(rows), static_cast<int>(cols),
        {static_cast<py::ssize_t>(left_env), static_cast<py::ssize_t>(right_phys)},
        {static_cast<py::ssize_t>(left_phys), static_cast<py::ssize_t>(right_env)},
        absorb, cutoff, cutoff_mode, max_bond, renorm,
        nullptr, false, false, false
    );

    // Update left tensor (swapped: now has right_phys)
    left.data = std::move(lr.left_data);
    if (left_ndim == 3) {
        left.shape = lr.left_shape;  // {left_env, right_phys, keep}
    } else {
        left.shape = {lr.left_shape[1], lr.left_shape[2]};  // {right_phys, keep}
    }

    // Update right tensor (swapped: now has left_phys)
    right.data = std::move(lr.right_data);
    if (right_ndim == 3) {
        right.shape = lr.right_shape;  // {keep, left_phys, right_env}
    } else {
        right.shape = {lr.right_shape[0], lr.right_shape[1]};  // {keep, left_phys}
    }
}

// ----------------------------------------------------------------
// Helper: apply a 2-qubit gate on non-adjacent sites (i < j)
// Performs: forward swaps (j→i+1), gate, backward swaps
// Matches long_range_gate_split approach: no per-swap QR, just SVD truncation.
// Only canonicalizes once before the gate step (canonize_bond_left).
// ----------------------------------------------------------------
static void apply_long_range_gate_on_chain(
    std::vector<MPSTensor>& chain, int n_sites,
    const std::vector<std::complex<double>>& gate_data,
    int i, int j,
    int absorb_gate,
    double cutoff, int cutoff_mode, int max_bond, int renorm
) {
    // Forward swaps: absorb=-1 ("left") — matches Python's _prepare_swap_chain for moving left
    // Backward swaps: absorb=1 ("right") — matches Python's _prepare_swap_chain for moving right
    const int absorb_forward = -1;   // left
    const int absorb_backward = 1;   // right
    const std::complex<double> alpha = 1.0, beta_c = 0.0;
    const int nsub = j - i + 1;  // number of tensors in sub-chain

    // --- Forward swap loop: swap from (j-1,j) down to (i,i+1) ---
    for (int pos = j - 1; pos >= i + 1; --pos) {
        // Canonicalize bond before swap (like Python's canonicalize_((pos, pos+1)))
        canonize_bond_mps(chain, static_cast<std::size_t>(pos));

        auto& left = chain[pos];
        auto& right = chain[pos + 1];

        const std::size_t dl = (left.shape.size() == 3) ? left.shape[0] : 1;
        const std::size_t pl = left.shape[left.shape.size() - 2];
        const std::size_t bond = left.shape[left.shape.size() - 1];
        const std::size_t pr = right.shape[1];
        const std::size_t dr = (right.shape.size() == 3) ? right.shape[2] : 1;

        // Contract left × right → temp
        std::vector<std::complex<double>> temp(dl * pl * pr * dr);
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
            static_cast<int>(dl * pl), static_cast<int>(pr * dr),
            static_cast<int>(bond),
            &alpha, left.data.data(), static_cast<int>(bond),
            right.data.data(), static_cast<int>(pr * dr),
            &beta_c, temp.data(), static_cast<int>(pr * dr)
        );

        // Swap physical indices: reshape as (dl*pr, pl*dr)
        const std::size_t rows = dl * pr;
        const std::size_t cols = pl * dr;
        std::vector<std::complex<double>> mat(rows * cols);
        for (std::size_t l = 0; l < dl; ++l)
            for (std::size_t il = 0; il < pl; ++il)
                for (std::size_t ir = 0; ir < pr; ++ir)
                    for (std::size_t r = 0; r < dr; ++r)
                        mat[(l * pr + ir) * cols + il * dr + r] =
                            temp[(l * pl + il) * (pr * dr) + ir * dr + r];

        // SVD split
        auto lr = split_matrix_to_pair_result(
            mat, static_cast<int>(rows), static_cast<int>(cols),
            {static_cast<py::ssize_t>(dl), static_cast<py::ssize_t>(pr)},
            {static_cast<py::ssize_t>(pl), static_cast<py::ssize_t>(dr)},
            absorb_forward, cutoff, cutoff_mode, max_bond, renorm,
            nullptr, false, false, false
        );

        // Write back
        const std::size_t left_ndim = left.shape.size();
        left.data = std::move(lr.left_data);
        if (left_ndim == 3) left.shape = lr.left_shape;
        else left.shape = {lr.left_shape[1], lr.left_shape[2]};

        const std::size_t right_ndim = right.shape.size();
        right.data = std::move(lr.right_data);
        if (right_ndim == 3) right.shape = lr.right_shape;
        else right.shape = {lr.right_shape[0], lr.right_shape[1]};
    }

    // --- Canonicalize gate pair before gate step ---
    {
        auto& left = chain[i];
        auto& right = chain[i + 1];
        // QR of left, absorb R into right (canonize_bond_left for MPSTensor)
        const std::size_t left_ndim = left.shape.size();
        const std::size_t left_env = (left_ndim == 3) ? left.shape[0] : 1;
        const std::size_t left_phys = left.shape[left_ndim - 2];
        const std::size_t bond = left.shape[left_ndim - 1];
        const std::size_t right_ndim = right.shape.size();
        const std::size_t right_phys = right.shape[1];
        const std::size_t right_env = (right_ndim == 3) ? right.shape[2] : 1;
        const int m = static_cast<int>(left_env * left_phys);
        const int n = static_cast<int>(bond);
        const int minmn = std::min(m, n);
        if (minmn > 0) {
            std::vector<std::complex<double>> tau(minmn);
            scipy_LAPACKE_zgeqrf(LAPACK_ROW_MAJOR, m, n, left.data.data(), n, tau.data());
            std::vector<std::complex<double>> R(static_cast<std::size_t>(minmn) * n, 0.0);
            for (int ii = 0; ii < minmn; ++ii)
                for (int jj = ii; jj < n; ++jj)
                    R[static_cast<std::size_t>(ii) * n + jj] = left.data[static_cast<std::size_t>(ii) * n + jj];
            std::vector<std::complex<double>> Q_work(static_cast<std::size_t>(m) * minmn);
            for (int ii = 0; ii < m; ++ii)
                for (int jj = 0; jj < minmn; ++jj)
                    Q_work[static_cast<std::size_t>(ii) * minmn + jj] = left.data[static_cast<std::size_t>(ii) * n + jj];
            scipy_LAPACKE_zungqr(LAPACK_ROW_MAJOR, m, minmn, minmn, Q_work.data(), minmn, tau.data());
            left.data = std::move(Q_work);
            if (left_ndim == 3) left.shape = {static_cast<py::ssize_t>(left_env), static_cast<py::ssize_t>(left_phys), static_cast<py::ssize_t>(minmn)};
            else left.shape = {static_cast<py::ssize_t>(left_phys), static_cast<py::ssize_t>(minmn)};
            const int right_cols = static_cast<int>(right_phys * right_env);
            std::vector<std::complex<double>> new_right(static_cast<std::size_t>(minmn) * right_phys * right_env);
            scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                              minmn, right_cols, n, &alpha,
                              R.data(), n, right.data.data(), right_cols,
                              &beta_c, new_right.data(), right_cols);
            right.data = std::move(new_right);
            if (right_ndim == 3) right.shape = {static_cast<py::ssize_t>(minmn), static_cast<py::ssize_t>(right_phys), static_cast<py::ssize_t>(right_env)};
            else right.shape = {static_cast<py::ssize_t>(minmn), static_cast<py::ssize_t>(right_phys)};
        }
    }

    // --- Gate step ---
    adjacent_gate_split_core(
        chain[i], chain[i + 1],
        gate_data.data(),
        absorb_gate, cutoff, cutoff_mode, max_bond, renorm,
        nullptr
    );

    // --- Backward swap loop: swap from (i+1,i+2) up to (j-1,j) ---
    for (int pos = i + 1; pos < j; ++pos) {
        // Canonicalize bond before swap
        canonize_bond_mps(chain, static_cast<std::size_t>(pos));

        auto& left = chain[pos];
        auto& right = chain[pos + 1];

        const std::size_t dl = (left.shape.size() == 3) ? left.shape[0] : 1;
        const std::size_t pl = left.shape[left.shape.size() - 2];
        const std::size_t bond = left.shape[left.shape.size() - 1];
        const std::size_t pr = right.shape[1];
        const std::size_t dr = (right.shape.size() == 3) ? right.shape[2] : 1;

        std::vector<std::complex<double>> temp(dl * pl * pr * dr);
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
            static_cast<int>(dl * pl), static_cast<int>(pr * dr),
            static_cast<int>(bond),
            &alpha, left.data.data(), static_cast<int>(bond),
            right.data.data(), static_cast<int>(pr * dr),
            &beta_c, temp.data(), static_cast<int>(pr * dr)
        );

        const std::size_t rows = dl * pr;
        const std::size_t cols = pl * dr;
        std::vector<std::complex<double>> mat(rows * cols);
        for (std::size_t l = 0; l < dl; ++l)
            for (std::size_t il = 0; il < pl; ++il)
                for (std::size_t ir = 0; ir < pr; ++ir)
                    for (std::size_t r = 0; r < dr; ++r)
                        mat[(l * pr + ir) * cols + il * dr + r] =
                            temp[(l * pl + il) * (pr * dr) + ir * dr + r];

        auto lr = split_matrix_to_pair_result(
            mat, static_cast<int>(rows), static_cast<int>(cols),
            {static_cast<py::ssize_t>(dl), static_cast<py::ssize_t>(pr)},
            {static_cast<py::ssize_t>(pl), static_cast<py::ssize_t>(dr)},
            absorb_backward, cutoff, cutoff_mode, max_bond, renorm,
            nullptr, false, false, false
        );

        const std::size_t left_ndim = left.shape.size();
        left.data = std::move(lr.left_data);
        if (left_ndim == 3) left.shape = lr.left_shape;
        else left.shape = {lr.left_shape[1], lr.left_shape[2]};

        const std::size_t right_ndim = right.shape.size();
        right.data = std::move(lr.right_data);
        if (right_ndim == 3) right.shape = lr.right_shape;
        else right.shape = {lr.right_shape[0], lr.right_shape[1]};
    }
}

// ----------------------------------------------------------------
// run_single_long_range_gate: process one non-adjacent gate via C++
// Uses per-swap QR canonicalization (matches Python's approach).
// ----------------------------------------------------------------
py::list run_single_long_range_gate(
    py::list tensor_chain,
    py::array gate_matrix,
    int i, int j,
    int absorb_gate,
    double cutoff, int cutoff_mode, int max_bond, int renorm
) {
    const std::size_t n_sites = py::len(tensor_chain);

    // Extract tensor chain
    std::vector<MPSTensor> chain(n_sites);
    for (std::size_t s = 0; s < n_sites; ++s) {
        auto info = tensor_chain[s].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        chain[s].shape.assign(info.shape.begin(), info.shape.end());
        std::size_t total = 1;
        for (auto d : info.shape) total *= d;
        chain[s].data.assign(ptr, ptr + total);
    }

    // Extract gate matrix
    auto g_info = gate_matrix.request();
    auto* g_ptr = static_cast<std::complex<double>*>(g_info.ptr);
    std::size_t g_total = 1;
    for (std::size_t d = 0; d < (std::size_t)g_info.ndim; ++d)
        g_total *= g_info.shape[d];
    std::vector<std::complex<double>> gate(g_ptr, g_ptr + g_total);

    {
        py::gil_scoped_release release;
        apply_long_range_gate_on_chain(
            chain, static_cast<int>(n_sites),
            gate, i, j,
            absorb_gate,
            cutoff, cutoff_mode, max_bond, renorm
        );
    }

    // Write back
    py::list result;
    for (std::size_t s = 0; s < n_sites; ++s) {
        result.append(py::array_t<std::complex<double>>(
            chain[s].shape, chain[s].data.data()));
    }
    return result;
}

// ----------------------------------------------------------------
// run_mps_all_gates: process ALL gates (adjacent + non-adjacent) in C++
// Single conversion in/out, all computation in C++.
//
// Gate types:
//   type=0 ('single'): gate_matrices[g] is (dp, dp), gate_sites[g] = (site, -1)
//   type=1 ('adj'):    gate_matrices[g] is (2,2,2,2), gate_sites[g] = (i, i+1)
//   type=2 ('long_range'): gate_matrices[g] is (2,2,2,2), gate_sites[g] = (i, j) where j > i+1
// gate_types[g] = type integer
// ----------------------------------------------------------------
py::list run_mps_all_gates(
    py::list tensor_chain,
    py::list gate_matrices,
    py::list gate_sites,
    py::list gate_types,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm
) {
    const std::size_t n_sites = py::len(tensor_chain);
    const std::size_t n_gates = py::len(gate_matrices);

    // Phase 1: Extract all data
    std::vector<MPSTensor> chain(n_sites);
    for (std::size_t s = 0; s < n_sites; ++s) {
        auto info = tensor_chain[s].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        chain[s].shape.assign(info.shape.begin(), info.shape.end());
        std::size_t total = 1;
        for (auto d : info.shape) total *= d;
        chain[s].data.assign(ptr, ptr + total);
    }

    std::vector<std::vector<std::complex<double>>> gates(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto info = gate_matrices[g].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::size_t total = 1;
        for (std::size_t d = 0; d < (std::size_t)info.ndim; ++d)
            total *= info.shape[d];
        gates[g].assign(ptr, ptr + total);
    }

    struct GateInfo {
        int i, j;
        int type;  // 0=single, 1=adj, 2=long_range
    };
    std::vector<GateInfo> gate_infos(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto t = gate_sites[g].cast<py::tuple>();
        gate_infos[g].i = py::cast<int>(t[0]);
        gate_infos[g].j = py::cast<int>(t[1]);
        gate_infos[g].type = gate_types[g].cast<int>();
    }

    // Phase 2: Process gates sequentially
    {
        py::gil_scoped_release release;
        for (std::size_t g = 0; g < n_gates; ++g) {
            const auto& gi = gate_infos[g];
            if (gi.type == 0) {
                // Single-qubit gate: contract gate with tensor in-place
                auto& T = chain[gi.i];
                const auto& G = gates[g];
                const std::size_t ndim = T.shape.size();
                std::size_t left_dim = 1, phys_dim, right_dim = 1;
                if (ndim == 3) {
                    left_dim = T.shape[0]; phys_dim = T.shape[1]; right_dim = T.shape[2];
                } else if (ndim == 2) {
                    if (gi.i == 0) { phys_dim = T.shape[0]; right_dim = T.shape[1]; }
                    else { left_dim = T.shape[0]; phys_dim = T.shape[1]; }
                } else {
                    phys_dim = T.shape[0];
                }
                if (phys_dim == 2 && G.size() == 4) {
                    std::vector<std::complex<double>> new_data(T.data.size());
                    for (std::size_t l = 0; l < left_dim; ++l)
                        for (std::size_t r = 0; r < right_dim; ++r) {
                            auto t0 = T.data[l * phys_dim * right_dim + 0 * right_dim + r];
                            auto t1 = T.data[l * phys_dim * right_dim + 1 * right_dim + r];
                            new_data[l * phys_dim * right_dim + 0 * right_dim + r] =
                                G[0] * t0 + G[1] * t1;
                            new_data[l * phys_dim * right_dim + 1 * right_dim + r] =
                                G[2] * t0 + G[3] * t1;
                        }
                    T.data = std::move(new_data);
                } else {
                    std::vector<std::complex<double>> new_data(left_dim * phys_dim * right_dim);
                    const std::complex<double> al = 1.0, be = 0.0;
                    for (std::size_t l = 0; l < left_dim; ++l) {
                        scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                            static_cast<int>(phys_dim), static_cast<int>(right_dim),
                            static_cast<int>(phys_dim), &al,
                            G.data(), static_cast<int>(phys_dim),
                            T.data.data() + l * phys_dim * right_dim,
                            static_cast<int>(right_dim),
                            &be, new_data.data() + l * phys_dim * right_dim,
                            static_cast<int>(right_dim));
                    }
                    T.data = std::move(new_data);
                }
            } else if (gi.type == 1) {
                // Adjacent 2-qubit gate
                adjacent_gate_split_core(
                    chain[gi.i], chain[gi.j],
                    gates[g].data(),
                    absorb, cutoff, cutoff_mode, max_bond, renorm,
                    nullptr
                );
            } else {
                // Long-range 2-qubit gate: forward swaps + gate + backward swaps
                apply_long_range_gate_on_chain(
                    chain, static_cast<int>(n_sites), gates[g], gi.i, gi.j,
                    absorb, cutoff, cutoff_mode, max_bond, renorm
                );
            }
        }
    }

    // Phase 3: Write back
    py::list result;
    for (std::size_t s = 0; s < n_sites; ++s) {
        result.append(py::array_t<std::complex<double>>(
            chain[s].shape, chain[s].data.data()));
    }
    return result;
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
    auto t_total_start = std::chrono::high_resolution_clock::now();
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

    auto t0 = std::chrono::high_resolution_clock::now();
    // Use pointers directly when data is contiguous + identity-ordered (avoids copy).
    // Storage vectors are only allocated when permutation is needed.
    std::vector<std::complex<double>> ti_data_storage;
    std::vector<std::complex<double>> tj_data_storage;
    std::vector<std::complex<double>> gate_data_storage;
    const std::complex<double>* ti_data;
    const std::complex<double>* tj_data;
    const std::complex<double>* gate_data;
    std::size_t ti_data_size, tj_data_size, gate_data_size;

    if (is_identity_order(ti_perm) &&
        is_row_major_contiguous<std::complex<double>>(ti_src_shape, ti_src_strides_elem)) {
        ti_data = ti_ptr;
        ti_data_size = product(ti_src_shape, 0, ti_src_shape.size());
    } else {
        ti_data_storage = permute_copy_to_contiguous(
            ti_ptr, ti_src_shape, ti_src_strides_elem, ti_perm
        );
        ti_data = ti_data_storage.data();
        ti_data_size = ti_data_storage.size();
    }
    if (is_identity_order(tj_perm) &&
        is_row_major_contiguous<std::complex<double>>(tj_src_shape, tj_src_strides_elem)) {
        tj_data = tj_ptr;
        tj_data_size = product(tj_src_shape, 0, tj_src_shape.size());
    } else {
        tj_data_storage = permute_copy_to_contiguous(
            tj_ptr, tj_src_shape, tj_src_strides_elem, tj_perm
        );
        tj_data = tj_data_storage.data();
        tj_data_size = tj_data_storage.size();
    }
    if (is_identity_order(gate_perm) &&
        is_row_major_contiguous<std::complex<double>>(gate_src_shape, gate_src_strides_elem)) {
        gate_data = gate_ptr;
        gate_data_size = product(gate_src_shape, 0, gate_src_shape.size());
    } else {
        gate_data_storage = permute_copy_to_contiguous(
            gate_ptr, gate_src_shape, gate_src_strides_elem, gate_perm
        );
        gate_data = gate_data_storage.data();
        gate_data_size = gate_data_storage.size();
    }
    auto t1 = std::chrono::high_resolution_clock::now();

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
        const_cast<std::complex<double>*>(ti_data),
        static_cast<int>(bond),
        const_cast<std::complex<double>*>(tj_data),
        static_cast<int>(dj * right_env),
        &beta,
        temp.data(),
        static_cast<int>(dj * right_env)
    );
    auto t2 = std::chrono::high_resolution_clock::now();

    const std::size_t rows = left_env * do_l;
    const std::size_t cols = do_r * right_env;
    std::vector<std::complex<double>> a(rows * cols);  // gate loop fills all elements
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
    auto t3 = std::chrono::high_resolution_clock::now();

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
    auto t4 = std::chrono::high_resolution_clock::now();

    const std::size_t keep = choose_keep(s, cutoff, cutoff_mode, max_bond);
    svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);

    double old_norm = 0.0;
    double new_norm = 0.0;
    if (renorm != 0) {
        for (double v : s) old_norm += std::pow(v, renorm);
        for (std::size_t i = 0; i < keep; ++i) new_norm += std::pow(s[i], renorm);
    }
    const double scale = (renorm != 0 && new_norm > 0.0)
        ? std::pow(old_norm / new_norm, 1.0 / renorm)
        : 1.0;

    // --- Fused: extract keep columns + absorb + fast output permutation ---
    // Common target_axes patterns: 3D→(0,2,1), 2D→(1,0), identity.
    // Instead of allocate→fill→permute, write directly from SVD u/vh
    // into the final numpy array with absorb factors applied in one pass.
    std::vector<py::ssize_t> left_shape(ti_shape.begin(), ti_shape.begin() + left_rank);
    left_shape.push_back(static_cast<py::ssize_t>(do_l));
    left_shape.push_back(static_cast<py::ssize_t>(keep));
    std::vector<py::ssize_t> right_shape = {
        static_cast<py::ssize_t>(keep),
        static_cast<py::ssize_t>(do_r)
    };
    right_shape.insert(right_shape.end(), tj_shape.begin() + 2, tj_shape.end());

    auto left_target = tuple_to_vector(ti_target_axes);
    auto right_target = tuple_to_vector(tj_target_axes);
    py::object left_p, right_p;

    // --- LEFT output ---
    {
        const std::size_t ndim = left_shape.size();
        bool fast = false;
        // (0,2,1) on rank-3: (left_env, do_l, keep) → (left_env, keep, do_l)
        if (ndim == 3 && left_target.size() == 3 &&
            left_target[0] == 0 && left_target[1] == 2 && left_target[2] == 1) {
            auto out = py::array_t<std::complex<double>>(
                std::vector<py::ssize_t>{left_shape[0], left_shape[2], left_shape[1]});
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double sval = s[k] * scale;
                const std::complex<double> f(
                    (absorb == 0) ? std::sqrt(sval) : (absorb == -1) ? sval : 1.0);
                for (std::size_t l = 0; l < left_env; ++l) {
                    for (std::size_t ol = 0; ol < do_l; ++ol) {
                        op[l * keep * do_l + k * do_l + ol] =
                            u[(l * do_l + ol) * minmn + k] * f;
                    }
                }
            }
            left_p = out;
            fast = true;
        }
        // (1,0) on rank-2: (do_l, keep) → (keep, do_l)
        else if (ndim == 2 && left_target.size() == 2 &&
                 left_target[0] == 1 && left_target[1] == 0) {
            auto out = py::array_t<std::complex<double>>(
                std::vector<py::ssize_t>{left_shape[1], left_shape[0]});
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double sval = s[k] * scale;
                const std::complex<double> f(
                    (absorb == 0) ? std::sqrt(sval) : (absorb == -1) ? sval : 1.0);
                for (std::size_t r = 0; r < rows; ++r) {
                    op[k * rows + r] = u[r * minmn + k] * f;
                }
            }
            left_p = out;
            fast = true;
        }
        // Identity: no permutation needed
        else if (is_identity_order(left_target)) {
            auto out = py::array_t<std::complex<double>>(left_shape);
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double fl = (absorb == 0) ? std::sqrt(s[k] * scale) :
                                  (absorb == -1) ? s[k] * scale : 1.0;
                for (std::size_t r = 0; r < rows; ++r) {
                    op[r * keep + k] = u[r * minmn + k] * fl;
                }
            }
            left_p = out;
            fast = true;
        }
        if (!fast) {
            std::vector<std::complex<double>> left_data(rows * keep);
            for (std::size_t k = 0; k < keep; ++k) {
                const double fl = (absorb == 0) ? std::sqrt(s[k] * scale) :
                                  (absorb == -1) ? s[k] * scale : 1.0;
                for (std::size_t r = 0; r < rows; ++r) {
                    left_data[r * keep + k] = u[r * minmn + k] * fl;
                }
            }
            left_p = permute_copy_from_contiguous(left_data, left_shape, left_target);
        }
    }

    // --- RIGHT output ---
    {
        const std::size_t ndim = right_shape.size();
        bool fast = false;
        // (0,2,1) on rank-3: (keep, do_r, right_env) → (keep, right_env, do_r)
        if (ndim == 3 && right_target.size() == 3 &&
            right_target[0] == 0 && right_target[1] == 2 && right_target[2] == 1) {
            auto out = py::array_t<std::complex<double>>(
                std::vector<py::ssize_t>{right_shape[0], right_shape[2], right_shape[1]});
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double sval = s[k] * scale;
                const std::complex<double> f(
                    (absorb == 0) ? std::sqrt(sval) : (absorb == 1) ? sval : 1.0);
                for (std::size_t r = 0; r < right_env; ++r) {
                    for (std::size_t oor = 0; oor < do_r; ++oor) {
                        op[k * right_env * do_r + r * do_r + oor] =
                            vh[k * cols + oor * right_env + r] * f;
                    }
                }
            }
            right_p = out;
            fast = true;
        }
        // (1,0) on rank-2: (keep, do_r) → (do_r, keep)
        else if (ndim == 2 && right_target.size() == 2 &&
                 right_target[0] == 1 && right_target[1] == 0) {
            auto out = py::array_t<std::complex<double>>(
                std::vector<py::ssize_t>{right_shape[1], right_shape[0]});
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double sval = s[k] * scale;
                const std::complex<double> f(
                    (absorb == 0) ? std::sqrt(sval) : (absorb == 1) ? sval : 1.0);
                for (std::size_t c = 0; c < cols; ++c) {
                    op[c * keep + k] = vh[k * cols + c] * f;
                }
            }
            right_p = out;
            fast = true;
        }
        // Identity
        else if (is_identity_order(right_target)) {
            auto out = py::array_t<std::complex<double>>(right_shape);
            auto* op = static_cast<std::complex<double>*>(out.request().ptr);
            for (std::size_t k = 0; k < keep; ++k) {
                const double fr = (absorb == 0) ? std::sqrt(s[k] * scale) :
                                  (absorb == 1) ? s[k] * scale : 1.0;
                for (std::size_t c = 0; c < cols; ++c) {
                    op[k * cols + c] = vh[k * cols + c] * fr;
                }
            }
            right_p = out;
            fast = true;
        }
        if (!fast) {
            std::vector<std::complex<double>> right_data(keep * cols);
            for (std::size_t k = 0; k < keep; ++k) {
                const double fr = (absorb == 0) ? std::sqrt(s[k] * scale) :
                                  (absorb == 1) ? s[k] * scale : 1.0;
                for (std::size_t c = 0; c < cols; ++c) {
                    right_data[k * cols + c] = vh[k * cols + c] * fr;
                }
            }
            right_p = permute_copy_from_contiguous(right_data, right_shape, right_target);
        }
    }
    auto t5 = std::chrono::high_resolution_clock::now();

    // Accumulate timing
    auto ns = [](auto a, auto b) -> double {
        return std::chrono::duration<double, std::nano>(b - a).count();
    };
    g_adj_timing.t_input_copy  += ns(t0, t1);
    g_adj_timing.t_gemm        += ns(t1, t2);
    g_adj_timing.t_gate_apply  += ns(t2, t3);
    g_adj_timing.t_svd         += ns(t3, t4);
    g_adj_timing.t_postprocess += ns(t4, t5);  // now includes output permute (fused)
    g_adj_timing.t_output_copy += 0;
    g_adj_timing.t_total       += ns(t_total_start, t5);
    g_adj_timing.call_count++;
    g_adj_timing.total_input_bytes += (long long)(ti_data_size + tj_data_size + gate_data_size) * 16;
    g_adj_timing.total_output_bytes += (long long)(rows * keep + keep * cols) * 16;
    if (minmn > g_adj_timing.svd_mn_max) g_adj_timing.svd_mn_max = minmn;

    return py::make_tuple(left_p, right_p);
}

// ----------------------------------------------------------------
// canonize_bond_left: QR-decompose left tensor, absorb R into right
// This is the C++ equivalent of Python's tensor_canonize_bond(T1, T2, absorb="right")
// Makes left tensor isometric (Q from QR), right absorbs R factor.
// ----------------------------------------------------------------
struct Tensor3 {
    py::ssize_t dl;  // left bond dimension
    py::ssize_t dp;  // physical dimension
    py::ssize_t dr;  // right bond dimension
    std::vector<std::complex<double>> data;
};

static void canonize_bond_left(Tensor3& left, Tensor3& right) {
    // left shape: (dl, dp, bond), right shape: (bond, dp2, dr2)
    // bond = left.dr = right.dl
    const auto m = static_cast<int>(left.dl) * static_cast<int>(left.dp);
    const int n = static_cast<int>(left.dr);  // = bond dimension
    const int minmn = std::min(m, n);

    if (minmn == 0) return;

    // Step 1: Transpose left.data to column-major for efficient LAPACK
    const auto mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    std::vector<std::complex<double>> left_col(mn);
    transpose_rm_to_cm(left.data.data(), m, n, left_col.data());

    // Step 2: QR decomposition (column-major, Fortran LAPACK)
    std::vector<std::complex<double>> tau(minmn);
    int info_qr = fortran_zgeqrf(m, n, left_col.data(), m, tau.data());
    if (info_qr != 0) {
        throw std::runtime_error("canonize_bond_left: zgeqrf(col) failed, info=" + std::to_string(info_qr));
    }

    // Extract R (minmn × n upper triangular) from col-major QR result
    // col-major: R[i,j] = left_col[j*m + i] for j >= i
    std::vector<std::complex<double>> R(static_cast<std::size_t>(minmn) * n, 0.0);
    for (int i = 0; i < minmn; ++i) {
        for (int j = i; j < n; ++j) {
            R[static_cast<std::size_t>(i) * n + j] =
                left_col[static_cast<std::size_t>(j) * m + i];
        }
    }

    // Step 3: Generate Q from first minmn columns of QR result (col-major)
    // First minmn columns are contiguous in col-major: left_col[0..minmn*m-1]
    std::vector<std::complex<double>> Q_col(static_cast<std::size_t>(m) * minmn);
    std::copy_n(left_col.data(), static_cast<std::size_t>(m) * minmn, Q_col.data());
    int info_q = fortran_zungqr(m, minmn, minmn, Q_col.data(), m, tau.data());
    if (info_q != 0) {
        throw std::runtime_error("canonize_bond_left: zungqr(col) failed, info=" + std::to_string(info_q));
    }

    // Convert Q from col-major to row-major
    left.data.resize(static_cast<std::size_t>(m) * minmn);
    transpose_cm_to_rm(Q_col.data(), m, minmn, left.data.data());
    left.dr = minmn;

    // Step 4: Multiply R × right → new_right (row-major zgemm)
    // R: (minmn, n), right: (n, dp2*dr2) → (minmn, dp2*dr2)
    const int dp2 = static_cast<int>(right.dp);
    const int dr2 = static_cast<int>(right.dr);
    const int right_cols = dp2 * dr2;
    std::vector<std::complex<double>> new_right(static_cast<std::size_t>(minmn) * right_cols);
    {
        const std::complex<double> alpha = 1.0, beta = 0.0;
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
            minmn, right_cols, n,
            &alpha,
            R.data(), n,
            right.data.data(), right_cols,
            &beta,
            new_right.data(), right_cols
        );
    }

    right.data = std::move(new_right);
    right.dl = minmn;

    // left shape: (dl, dp, minmn), right shape: (minmn, dp2, dr2)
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
    SplitWorkspace ws;
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;

    // --- Forward swap loop ---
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
            false,           // gate_stage
            true,            // skip_precheck: swap never needs precheck
            false,           // force_qr_lq
            &ws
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

    // --- Canonicalize gate pair before gate step ---
    canonize_bond_left(ts[0], ts[1]);

    // --- Gate step ---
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
            true,
            false,
            false,
            &ws     // reuse pre-allocated SVD buffers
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

    // --- Backward swap loop ---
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
            true,   // gate_stage=true for backward swap
            true,   // skip_precheck: swap never needs precheck
            false,  // force_qr_lq
            &ws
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
    // Pre-allocated SVD workspace (reused across all swap+gate steps)
    SplitWorkspace ws;
    LongRangeProfile profile;
    profile.enabled = true;
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;

    // --- Forward swap loop ---
    // Matches Python's _swap_chain_with_compress_impl: canonicalize bond
    // before each swap step (QR), then contract + swap + split (SVD).
    for (std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(nsites) - 2; pos >= 1; --pos) {
        // Canonicalize bond (pos, pos+1) — equivalent to Python's
        // canonicalize_((pos, pos+1)) which sweeps orth center to this bond.
        canonize_bond_left(
            ts[static_cast<std::size_t>(pos)],
            ts[static_cast<std::size_t>(pos + 1)]
        );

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
            false,           // gate_stage
            true,            // skip_precheck: swap never needs precheck
            false,           // force_qr_lq
            &ws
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

    // --- Canonicalize gate pair before gate step ---
    canonize_bond_left(ts[0], ts[1]);

    // --- Gate step ---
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
            true,
            false,
            false,
            &ws     // reuse pre-allocated SVD buffers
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
    svd_profile_record(m, n, static_cast<int>(keep), minmn, max_bond);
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
    #if USE_MKL_THREADS
    saved_blas_threads = MKL_Get_Max_Threads();
    MKL_Set_Num_Threads(1);
    #endif
    #if USE_BLIS_MT
    saved_blas_threads = bli_thread_get_num_threads();
    bli_thread_set_num_threads(1);
    #endif

    std::vector<BatchGateResult> results(N);

    // LPT scheduling: sort by descending estimated cost so dynamic
    // scheduler assigns the largest tasks first, improving load balance.
    std::vector<std::size_t> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        std::size_t cost_a = work_items[a].ti_data.size() * work_items[a].tj_data.size();
        std::size_t cost_b = work_items[b].ti_data.size() * work_items[b].tj_data.size();
        return cost_a > cost_b;
    });

    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 1) if(num_threads > 1) num_threads(num_threads)
        for (std::size_t idx = 0; idx < N; ++idx) {
            std::size_t i = order[idx];
            results[i] = process_batch_gate_item(
                work_items[i], cutoff, cutoff_mode, max_bond, renorm
            );
        }
    }

    // Restore BLAS threads
    #if USE_MKL_THREADS
    MKL_Set_Num_Threads(saved_blas_threads);
    #endif
    #if USE_BLIS_MT
    bli_thread_set_num_threads(saved_blas_threads);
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
        "run_mps_gates",
        &run_mps_gates,
        "Process all adjacent MPS gates in C++, eliminating Python overhead"
    );
    m.def(
        "run_mps_all_gates",
        &run_mps_all_gates,
        "Process all MPS gates (adjacent + non-adjacent) in C++, single conversion"
    );
    m.def(
        "run_single_long_range_gate",
        &run_single_long_range_gate,
        "Process one non-adjacent gate via C++ with orthogonality center tracking"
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

    m.def("get_adj_gate_timing", []() -> py::dict {
        py::dict d;
        d["call_count"] = g_adj_timing.call_count;
        d["t_total"] = g_adj_timing.t_total * 1e-9;
        d["t_input_copy"] = g_adj_timing.t_input_copy * 1e-9;
        d["t_gemm"] = g_adj_timing.t_gemm * 1e-9;
        d["t_gate_apply"] = g_adj_timing.t_gate_apply * 1e-9;
        d["t_svd"] = g_adj_timing.t_svd * 1e-9;
        d["t_postprocess"] = g_adj_timing.t_postprocess * 1e-9;
        d["t_output_copy"] = g_adj_timing.t_output_copy * 1e-9;
        d["total_input_mb"] = g_adj_timing.total_input_bytes / 1e6;
        d["total_output_mb"] = g_adj_timing.total_output_bytes / 1e6;
        d["svd_mn_max"] = g_adj_timing.svd_mn_max;
        return d;
    }, "Get timing breakdown for adjacent_gate_split");

    m.def("get_run_mps_timing", []() -> py::dict {
        py::dict d;
        d["call_count"] = g_run_mps_timing.call_count;
        d["gate_count"] = g_run_mps_timing.gate_count;
        d["t_gemm1"] = g_run_mps_timing.t_gemm1;
        d["t_gemm2"] = g_run_mps_timing.t_gemm2;
        d["t_transpose"] = g_run_mps_timing.t_transpose;
        d["t_svd"] = g_run_mps_timing.t_svd;
        d["t_phase3_copy"] = g_run_mps_timing.t_phase3_copy;
        d["max_m"] = g_run_mps_timing.max_m;
        d["max_n"] = g_run_mps_timing.max_n;
        d["max_minmn"] = g_run_mps_timing.max_minmn;
        return d;
    }, "Get timing breakdown for run_mps_gates");

    m.def("get_svd_profile_stats", []() -> py::dict {
        SVDProfile& prof = get_svd_profile();
        py::dict d;
        d["enabled"] = prof.enabled;
        d["total_calls"] = prof.total_calls;
        d["full_svd_calls"] = prof.full_svd_calls;
        d["rsvd_calls"] = prof.rsvd_calls;
        d["precheck_calls"] = prof.precheck_calls;
        d["precheck_full_keep"] = prof.precheck_full_keep;

        py::list size_hist;
        const char* size_labels[] = {"<32", "32-64", "64-128", "128-256", "256-512", "512-1024", ">1024"};
        for (int i = 0; i < 7; i++) {
            py::dict bin;
            bin["label"] = size_labels[i];
            bin["count"] = prof.size_bins[i];
            size_hist.append(bin);
        }
        d["size_histogram"] = size_hist;

        py::list ratio_hist;
        const char* ratio_labels[] = {"<10%", "10-30%", "30-50%", "50-80%", ">80%"};
        for (int i = 0; i < 5; i++) {
            py::dict bin;
            bin["label"] = ratio_labels[i];
            bin["count"] = prof.keep_ratio_bins[i];
            ratio_hist.append(bin);
        }
        d["keep_ratio_histogram"] = ratio_hist;

        py::list mb_hist;
        const char* mb_labels[] = {"None/-1", "<=32", "<=64", "<=128", "<=256", "<=512", ">512"};
        for (int i = 0; i < 7; i++) {
            py::dict bin;
            bin["label"] = mb_labels[i];
            bin["count"] = prof.max_bond_bins[i];
            mb_hist.append(bin);
        }
        d["max_bond_histogram"] = mb_hist;

        py::list samples;
        for (const auto& s : prof.samples) {
            py::tuple t(5);
            t[0] = std::get<0>(s);  // m
            t[1] = std::get<1>(s);  // n
            t[2] = std::get<2>(s);  // keep
            t[3] = std::get<3>(s);  // minmn
            t[4] = std::get<4>(s);  // max_bond
            samples.append(t);
        }
        d["samples"] = samples;

        return d;
    }, "Get SVD profiling statistics");
}
