#include <chrono>
#include <mpi.h>
#include <algorithm>
#include <complex>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <omp.h>

#include <unordered_map>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL _tensor_cxx_ARRAY_API
#include <numpy/arrayobject.h>
#include <numpy/ndarraytypes.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// numpy 2.x exposes PyArray_Dims in ndarraytypes.h (included via arrayobject.h)
// Layout: {npy_intp* ptr, int len}
#include <pybind11/stl.h>
#include <unordered_map>


namespace py = pybind11;
using SteadyClock = std::chrono::steady_clock;
using cdouble = std::complex<double>;

// ---- LAPACK workspace cache structs ----
// Defined here (before BLAS ifdef) so both the static fortran_z* wrappers
// (inside USE_BLAS_ONLY) and the runtime mkl_fortran_z* wrappers can reuse them.
struct ZgesddWS {
    std::vector<std::complex<double>> work{1};
    std::vector<double> rwork{1};
    std::vector<int> iwork{1};
    int cached_m = -1, cached_n = -1, cached_lwork = 0;
};
struct ZgeqrfWS {
    std::vector<std::complex<double>> work{1};
    int cached_m = -1, cached_n = -1, cached_lwork = 0;
};
struct ZungqrWS {
    std::vector<std::complex<double>> work{1};
    int cached_m = -1, cached_n = -1, cached_k = -1, cached_lwork = 0;
};
struct ZgelqfWS {
    std::vector<std::complex<double>> work{1};
    int cached_m = -1, cached_n = -1, cached_lwork = 0;
};
struct ZunglqWS {
    std::vector<std::complex<double>> work{1};
    int cached_m = -1, cached_n = -1, cached_k = -1, cached_lwork = 0;
};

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

  static int fortran_zgesdd(char jobz, int m, int n,
      std::complex<double>* a, int lda,
      double* s,
      std::complex<double>* u, int ldu,
      std::complex<double>* vt, int ldvt) {
      static thread_local ZgesddWS ws;
      int minmn = std::min(m, n);
      if (m != ws.cached_m || n != ws.cached_n) {
          int info = 0, lwork = -1;
          ws.work.resize(1);
          zgesdd_(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt,
                  ws.work.data(), &lwork, ws.rwork.data(), ws.iwork.data(), &info);
          if (info != 0) return info;
          ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
          ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
          int lrwork = (jobz == 'N') ? 7 : 5 * minmn * minmn + 5 * minmn;
          ws.rwork.resize(static_cast<std::size_t>(lrwork));
          ws.iwork.resize(static_cast<std::size_t>(8 * minmn));
          ws.cached_m = m; ws.cached_n = n;
      }
      int info = 0;
      zgesdd_(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt,
              ws.work.data(), &ws.cached_lwork, ws.rwork.data(), ws.iwork.data(), &info);
      return info;
  }

  static int fortran_zgeqrf(int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau) {
      static thread_local ZgeqrfWS ws;
      if (m != ws.cached_m || n != ws.cached_n) {
          int info = 0, lwork = -1;
          ws.work.resize(1);
          zgeqrf_(&m, &n, a, &lda, tau, ws.work.data(), &lwork, &info);
          if (info != 0) return info;
          ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
          ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
          ws.cached_m = m; ws.cached_n = n;
      }
      int info = 0;
      zgeqrf_(&m, &n, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
      return info;
  }

  static int fortran_zungqr(int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau) {
      static thread_local ZungqrWS ws;
      if (m != ws.cached_m || n != ws.cached_n || k != ws.cached_k) {
          int info = 0, lwork = -1;
          ws.work.resize(1);
          zungqr_(&m, &n, &k, a, &lda, tau, ws.work.data(), &lwork, &info);
          if (info != 0) return info;
          ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
          ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
          ws.cached_m = m; ws.cached_n = n; ws.cached_k = k;
      }
      int info = 0;
      zungqr_(&m, &n, &k, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
      return info;
  }

  static int fortran_zgelqf(int m, int n,
      std::complex<double>* a, int lda,
      std::complex<double>* tau) {
      static thread_local ZgelqfWS ws;
      if (m != ws.cached_m || n != ws.cached_n) {
          int info = 0, lwork = -1;
          ws.work.resize(1);
          zgelqf_(&m, &n, a, &lda, tau, ws.work.data(), &lwork, &info);
          if (info != 0) return info;
          ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
          ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
          ws.cached_m = m; ws.cached_n = n;
      }
      int info = 0;
      zgelqf_(&m, &n, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
      return info;
  }

  static int fortran_zunglq(int m, int n, int k,
      std::complex<double>* a, int lda,
      const std::complex<double>* tau) {
      static thread_local ZunglqWS ws;
      if (m != ws.cached_m || n != ws.cached_n || k != ws.cached_k) {
          int info = 0, lwork = -1;
          ws.work.resize(1);
          zunglq_(&m, &n, &k, a, &lda, tau, ws.work.data(), &lwork, &info);
          if (info != 0) return info;
          ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
          ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
          ws.cached_m = m; ws.cached_n = n; ws.cached_k = k;
      }
      int info = 0;
      zunglq_(&m, &n, &k, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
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

// Tiled transpose for cache-friendly row-major ↔ col-major conversion.
// Block size chosen so src_block × dst_block fits in L1 (~32KB).
// Each complex<double> is 16 bytes, so 32×32 = 1024 elements = 16KB.
static void transpose_rm_to_cm(
    const std::complex<double>* src, int m, int n,
    std::complex<double>* dst) {
    // src: m×n row-major, src[i*n + j]
    // dst: m×n col-major, dst[j*m + i]
    constexpr int BLK = 32;
    if (m <= BLK && n <= BLK) {
        // Small matrix: direct loop
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                dst[j * m + i] = src[i * n + j];
        return;
    }
    for (int i0 = 0; i0 < m; i0 += BLK) {
        int imax = std::min(i0 + BLK, m);
        for (int j0 = 0; j0 < n; j0 += BLK) {
            int jmax = std::min(j0 + BLK, n);
            for (int i = i0; i < imax; ++i)
                for (int j = j0; j < jmax; ++j)
                    dst[j * m + i] = src[i * n + j];
        }
    }
}

static void transpose_cm_to_rm(
    const std::complex<double>* src, int m, int n,
    std::complex<double>* dst) {
    // src: m×n col-major, src[j*m + i]
    // dst: m×n row-major, dst[i*n + j]
    constexpr int BLK = 32;
    if (m <= BLK && n <= BLK) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                dst[i * n + j] = src[j * m + i];
        return;
    }
    for (int i0 = 0; i0 < m; i0 += BLK) {
        int imax = std::min(i0 + BLK, m);
        for (int j0 = 0; j0 < n; j0 += BLK) {
            int jmax = std::min(j0 + BLK, n);
            for (int i = i0; i < imax; ++i)
                for (int j = j0; j < jmax; ++j)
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

// ---- MKL runtime loader (dlopen) ----
// Loads MKL at runtime for use in OMP parallel regions.
// MKL with Intel threading (libiomp5) is independent from GNU OpenMP (libgomp),
// so it can run multi-threaded inside our OMP parallel regions without oversubscription.

#include <dlfcn.h>
#include <mutex>

struct MKLRuntime {
    // Fortran LAPACK function pointers (resolved from libmkl_rt.so)
    int (*zgesdd)(char*, int*, int*, std::complex<double>*, int*, double*,
                  std::complex<double>*, int*, std::complex<double>*, int*,
                  std::complex<double>*, int*, double*, int*, int*);
    int (*zgeqrf)(int*, int*, std::complex<double>*, int*,
                  std::complex<double>*, std::complex<double>*, int*, int*);
    int (*zungqr)(int*, int*, int*, std::complex<double>*, int*,
                  const std::complex<double>*, std::complex<double>*, int*, int*);
    int (*zgelqf)(int*, int*, std::complex<double>*, int*,
                  std::complex<double>*, std::complex<double>*, int*, int*);
    int (*zunglq)(int*, int*, int*, std::complex<double>*, int*,
                  const std::complex<double>*, std::complex<double>*, int*, int*);
    void (*set_num_threads)(int);
    int  (*get_max_threads)();
    void* handle;
    bool loaded;
    bool enabled;  // controlled by QUIMB_USE_MKL_BLAS env var
    int  num_threads;  // MKL threads to use inside parallel regions

    MKLRuntime() : zgesdd(nullptr), zgeqrf(nullptr), zungqr(nullptr),
                   zgelqf(nullptr), zunglq(nullptr),
                   set_num_threads(nullptr), get_max_threads(nullptr),
                   handle(nullptr), loaded(false), enabled(false), num_threads(4) {}
};

static MKLRuntime g_mkl;
static std::once_flag g_mkl_once;

static void init_mkl() {
    const char* env = std::getenv("QUIMB_USE_MKL_BLAS");
    if (!env || env[0] != '1') return;
    g_mkl.enabled = true;

    // Optional thread count override
    const char* nt_env = std::getenv("QUIMB_MKL_BLAS_THREADS");
    if (nt_env) g_mkl.num_threads = std::atoi(nt_env);

    // Set MKL threading layer to Intel (uses libiomp5, not libgomp)
    // and enable AMD CPU optimization before loading
    setenv("MKL_THREADING_LAYER", "INTEL", 0);
    setenv("MKL_DEBUG_CPU_TYPE", "5", 0);

    // Preload libiomp5 so MKL's INTEL threading layer can find it
    const char* iomp5_paths[] = {
        "/home/ckyasb/spack/opt/spack/linux-zen4/intel-oneapi-mkl-2025.3.1-kq7kp32hdgtetvb25n7zqe3byfi5hszb/compiler/2025.3/lib/libiomp5.so",
        "libiomp5.so",
        nullptr
    };
    for (int i = 0; iomp5_paths[i]; ++i) {
        void* h = dlopen(iomp5_paths[i], RTLD_LAZY | RTLD_GLOBAL);
        if (h) break;
    }

    // Try known MKL paths
    const char* paths[] = {
        "/home/ckyasb/spack/opt/spack/linux-zen4/intel-oneapi-mkl-2025.3.1-kq7kp32hdgtetvb25n7zqe3byfi5hszb/mkl/2025.3/lib/libmkl_rt.so.2",
        "libmkl_rt.so.2",
        "libmkl_rt.so",
        nullptr
    };

    for (int i = 0; paths[i]; ++i) {
        g_mkl.handle = dlopen(paths[i], RTLD_LAZY | RTLD_GLOBAL);
        if (g_mkl.handle) break;
    }
    if (!g_mkl.handle) {
        std::fprintf(stderr, "[tensor_cxx] MKL dlopen failed: %s\n", dlerror());
        return;
    }

    // Resolve symbols
    g_mkl.zgesdd = (int(*)(char*,int*,int*,std::complex<double>*,int*,double*,
        std::complex<double>*,int*,std::complex<double>*,int*,
        std::complex<double>*,int*,double*,int*,int*))
        dlsym(g_mkl.handle, "zgesdd_");
    g_mkl.zgeqrf = (int(*)(int*,int*,std::complex<double>*,int*,
        std::complex<double>*,std::complex<double>*,int*,int*))
        dlsym(g_mkl.handle, "zgeqrf_");
    g_mkl.zungqr = (int(*)(int*,int*,int*,std::complex<double>*,int*,
        const std::complex<double>*,std::complex<double>*,int*,int*))
        dlsym(g_mkl.handle, "zungqr_");
    g_mkl.zgelqf = (int(*)(int*,int*,std::complex<double>*,int*,
        std::complex<double>*,std::complex<double>*,int*,int*))
        dlsym(g_mkl.handle, "zgelqf_");
    g_mkl.zunglq = (int(*)(int*,int*,int*,std::complex<double>*,int*,
        const std::complex<double>*,std::complex<double>*,int*,int*))
        dlsym(g_mkl.handle, "zunglq_");
    g_mkl.set_num_threads = (void(*)(int)) dlsym(g_mkl.handle, "MKL_Set_Num_Threads");
    g_mkl.get_max_threads = (int(*)()) dlsym(g_mkl.handle, "MKL_Get_Max_Threads");

    if (!g_mkl.zgesdd || !g_mkl.zgeqrf || !g_mkl.zungqr ||
        !g_mkl.set_num_threads || !g_mkl.get_max_threads) {
        std::fprintf(stderr, "[tensor_cxx] MKL symbol resolution failed\n");
        dlclose(g_mkl.handle);
        g_mkl.handle = nullptr;
        return;
    }

    g_mkl.loaded = true;
    std::fprintf(stderr, "[tensor_cxx] MKL loaded (libiomp5 threading), threads=%d\n",
                 g_mkl.num_threads);
}

static void ensure_mkl_loaded() {
    std::call_once(g_mkl_once, init_mkl);
}

// MKL Fortran LAPACK wrappers (workspace query + execution)
static int mkl_fortran_zgesdd(char jobz, int m, int n,
    std::complex<double>* a, int lda,
    double* s,
    std::complex<double>* u, int ldu,
    std::complex<double>* vt, int ldvt) {
    if (!g_mkl.zgesdd) return -1;
    int minmn = std::min(m, n);
    static thread_local ZgesddWS ws;
    if (m != ws.cached_m || n != ws.cached_n) {
        int info = 0, lwork = -1;
        ws.work.resize(1);
        g_mkl.zgesdd(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt,
                     ws.work.data(), &lwork, ws.rwork.data(), ws.iwork.data(), &info);
        if (info != 0) return info;
        ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
        ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
        int lrwork = (jobz == 'N') ? 7 : 5 * minmn * minmn + 5 * minmn;
        ws.rwork.resize(static_cast<std::size_t>(lrwork));
        ws.iwork.resize(static_cast<std::size_t>(8 * minmn));
        ws.cached_m = m; ws.cached_n = n;
    }
    int info = 0;
    g_mkl.zgesdd(&jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt,
                 ws.work.data(), &ws.cached_lwork, ws.rwork.data(), ws.iwork.data(), &info);
    return info;
}

static int mkl_fortran_zgeqrf(int m, int n,
    std::complex<double>* a, int lda,
    std::complex<double>* tau) {
    if (!g_mkl.zgeqrf) return -1;
    static thread_local ZgeqrfWS ws;
    if (m != ws.cached_m || n != ws.cached_n) {
        int info = 0, lwork = -1;
        ws.work.resize(1);
        g_mkl.zgeqrf(&m, &n, a, &lda, tau, ws.work.data(), &lwork, &info);
        if (info != 0) return info;
        ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
        ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
        ws.cached_m = m; ws.cached_n = n;
    }
    int info = 0;
    g_mkl.zgeqrf(&m, &n, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
    return info;
}

static int mkl_fortran_zungqr(int m, int n, int k,
    std::complex<double>* a, int lda,
    const std::complex<double>* tau) {
    if (!g_mkl.zungqr) return -1;
    static thread_local ZungqrWS ws;
    if (m != ws.cached_m || n != ws.cached_n || k != ws.cached_k) {
        int info = 0, lwork = -1;
        ws.work.resize(1);
        g_mkl.zungqr(&m, &n, &k, a, &lda, tau, ws.work.data(), &lwork, &info);
        if (info != 0) return info;
        ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
        ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
        ws.cached_m = m; ws.cached_n = n; ws.cached_k = k;
    }
    int info = 0;
    g_mkl.zungqr(&m, &n, &k, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
    return info;
}

static int mkl_fortran_zgelqf(int m, int n,
    std::complex<double>* a, int lda,
    std::complex<double>* tau) {
    if (!g_mkl.zgelqf) return -1;
    static thread_local ZgelqfWS ws;
    if (m != ws.cached_m || n != ws.cached_n) {
        int info = 0, lwork = -1;
        ws.work.resize(1);
        g_mkl.zgelqf(&m, &n, a, &lda, tau, ws.work.data(), &lwork, &info);
        if (info != 0) return info;
        ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
        ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
        ws.cached_m = m; ws.cached_n = n;
    }
    int info = 0;
    g_mkl.zgelqf(&m, &n, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
    return info;
}

static int mkl_fortran_zunglq(int m, int n, int k,
    std::complex<double>* a, int lda,
    const std::complex<double>* tau) {
    if (!g_mkl.zunglq) return -1;
    static thread_local ZunglqWS ws;
    if (m != ws.cached_m || n != ws.cached_n || k != ws.cached_k) {
        int info = 0, lwork = -1;
        ws.work.resize(1);
        g_mkl.zunglq(&m, &n, &k, a, &lda, tau, ws.work.data(), &lwork, &info);
        if (info != 0) return info;
        ws.cached_lwork = static_cast<int>(std::real(ws.work[0]));
        ws.work.resize(static_cast<std::size_t>(ws.cached_lwork));
        ws.cached_m = m; ws.cached_n = n; ws.cached_k = k;
    }
    int info = 0;
    g_mkl.zunglq(&m, &n, &k, a, &lda, tau, ws.work.data(), &ws.cached_lwork, &info);
    return info;
}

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

// --- Timing for run_mps_all_gates ---
struct RunMPSAllGatesTiming {
    std::atomic<long long> call_count{0};
    std::atomic<long long> total_gates{0};
    std::atomic<long long> single_gates{0};
    std::atomic<long long> adj_gates{0};
    std::atomic<long long> long_range_gates{0};
    std::atomic<long long> batch_count{0};
    std::atomic<long long> sequential_count{0};
    std::atomic<long long> t_extract_us{0};
    std::atomic<long long> t_compute_us{0};
    std::atomic<long long> t_writeback_us{0};
    std::atomic<long long> t_single_us{0};
    std::atomic<long long> t_adj_us{0};
    std::atomic<long long> t_long_range_us{0};
    std::atomic<long long> t_batch_decision_us{0};
    std::atomic<long long> max_tensor_size{0};
    // Last call snapshot (non-atomic, for debugging)
    double last_t_extract = 0.0;
    double last_t_compute = 0.0;
    double last_t_writeback = 0.0;
    double last_t_single = 0.0;
    double last_t_adj = 0.0;
    double last_t_long_range = 0.0;
    double last_t_batch_decision = 0.0;
    long long last_total_gates = 0;
    long long last_max_tensor_size = 0;
};
static RunMPSAllGatesTiming g_run_mps_all_gates_timing;

// Hybrid QR/SVD debug counters
static std::atomic<int> g_hybrid_qr_hits{0}, g_hybrid_svd_hits{0}, g_hybrid_qr_tries{0};
static std::atomic<long long> g_hybrid_last_mn{0};

// Global SVD profiling (always active, thread-safe via atomics)
struct SVDGlobalProfile {
    std::atomic<long long> svd_count{0};
    std::atomic<long long> svd_time_us{0};     // microseconds
    std::atomic<long long> gemm_time_us{0};
    std::atomic<long long> copy_time_us{0};
    std::atomic<long long> largest_m{0};
    std::atomic<long long> largest_n{0};
};
static SVDGlobalProfile g_svd_profile;

// QR timing accumulator
static std::atomic<long long> g_qr_time_us{0};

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
    RunMPSTiming* timing = nullptr,
    bool use_mkl = false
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
    static thread_local std::vector<std::complex<double>> temp_work;
    static thread_local std::vector<std::complex<double>> a_work;
    static thread_local std::vector<std::complex<double>> a_col_work;
    static thread_local std::vector<std::complex<double>> u_work;
    static thread_local std::vector<std::complex<double>> vh_work;
    static thread_local std::vector<std::complex<double>> u_col_work;
    static thread_local std::vector<std::complex<double>> vh_col_work;
    static thread_local std::vector<double> s_work;
    static thread_local std::vector<std::complex<double>> gate_gemm_work;  // (k_out, lr)

    temp_work.resize(left_env * di * dj * right_env);
    std::vector<std::complex<double>>& temp = temp_work;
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
    const std::size_t lr = left_env * right_env;   // batch dimension
    const std::size_t k_out = do_l * do_r;         // = 4 for 2-qubit gate
    const std::size_t k_in  = di * dj;             // = 4 for 2-qubit gate

    auto t_gate_start = std::chrono::high_resolution_clock::now();
    a_work.resize(rows * cols);
    std::vector<std::complex<double>>& a = a_work;

    // GEMM gate contraction: temp (le*di, dj*re) → perm (di*dj, le*re) → gate_gemm (do_l*do_r, le*re) → a (le*do_l, do_r*re)
    // For small matrices (lr <= 1024), overhead of permutations exceeds GEMM benefit, use scalar loop.
    // For large matrices (lr > 1024), GEMM+permutes is 3-4x faster.
    if (k_in <= 16 && lr > 1024) {
        // Step 2a: Permute temp (left_env*di, dj*right_env) → temp in-place as (di*dj, left_env*right_env)
        // temp[l*di+il, ir*right_env+r] → permuted[il*dj+ir, l*right_env+r]
        // We write into a_work (reused below after permute) first, then GEMM into gate_gemm_work.
        // Use gate_gemm_work as temp_perm buffer, then GEMM back into a_work.
        gate_gemm_work.resize(k_in * lr);  // temp_perm buffer: (k_in, lr) = (di*dj, le*re)
        for (std::size_t il = 0; il < di; ++il) {
            for (std::size_t ir = 0; ir < dj; ++ir) {
                const std::size_t tp_row = il * dj + ir;
                for (std::size_t l = 0; l < left_env; ++l) {
                    const std::size_t t_row = l * di + il;
                    const std::size_t tp_col_base = l * right_env;
                    const std::size_t t_col_base = ir * right_env;
                    for (std::size_t r = 0; r < right_env; ++r) {
                        gate_gemm_work[tp_row * lr + tp_col_base + r] =
                            temp[t_row * (dj * right_env) + t_col_base + r];
                    }
                }
            }
        }

        // Step 2b: GEMM — gate_2d(k_out, k_in) @ temp_perm(k_in, lr) → a_perm(k_out, lr)
        // gate_data is (do_l*do_r, di*dj) row-major = (k_out, k_in)
        const std::complex<double> alpha = 1.0, beta = 0.0;
        // Store result in a_work temporarily (will permute in-place below)
        // a_work is (rows, cols) = (le*do_l, do_r*re) = (k_out*le, k_in*re/k_in*le... no)
        // Actually we need a separate buffer for GEMM output since a has different shape.
        // Reuse gate_gemm_work: first half as temp_perm (k_in, lr), second half as out (k_out, lr)
        // But gate_gemm_work has only k_in*lr elements. Use a_work as GEMM output (it's k_out*lr elements).
        // a_work has rows*cols = le*do_l * do_r*re = le*k_out * re... = k_out * lr elements.
        scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                          static_cast<int>(k_out), static_cast<int>(lr), static_cast<int>(k_in),
                          &alpha,
                          gate_data, static_cast<int>(k_in),
                          gate_gemm_work.data(), static_cast<int>(lr),
                          &beta,
                          a.data(), static_cast<int>(lr));
        // a.data() now has out[k_out, lr] = out[ol*do_r+oor, l*re+r] row-major

        // Step 2c: Permute a (k_out, lr) in-place → a (rows, cols) = (left_env*do_l, do_r*right_env)
        // a[ol*do_r+oor, l*re+r] → a[l*do_l+ol, oor*re+r]
        // Must copy to avoid overwriting — use gate_gemm_work as scratch
        gate_gemm_work.resize(k_out * lr);  // same size as before, safe
        std::copy(a.begin(), a.end(), gate_gemm_work.begin());
        for (std::size_t ol = 0; ol < do_l; ++ol) {
            for (std::size_t oor = 0; oor < do_r; ++oor) {
                const std::size_t src_row = ol * do_r + oor;
                const std::size_t src_base = src_row * lr;
                for (std::size_t l = 0; l < left_env; ++l) {
                    const std::size_t dst_row = l * do_l + ol;
                    const std::size_t dst_col_base = oor * right_env;
                    const std::size_t src_col_base = l * right_env;
                    for (std::size_t r = 0; r < right_env; ++r) {
                        a[dst_row * cols + dst_col_base + r] =
                            gate_gemm_work[src_base + src_col_base + r];
                    }
                }
            }
        }
    } else {
        // Scalar path for small tensors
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
    }
    auto t_gate_end = std::chrono::high_resolution_clock::now();
    g_svd_profile.gemm_time_us += std::chrono::duration_cast<std::chrono::microseconds>(t_gate_end - t_gate_start).count();

    // Step 3: Hybrid QR/SVD approach
    // Compute QR first (cheaper). If no truncation would occur (keep == minmn),
    // use QR result directly. If truncation is needed, fall back to SVD of the
    // original matrix.  This avoids the expensive SVD for the common case where
    // all components are above the cutoff threshold.
    auto t_svd_start = std::chrono::high_resolution_clock::now();
    const int m = static_cast<int>(rows);
    const int n = static_cast<int>(cols);
    const int minmn = std::min(m, n);
    bool used_shortcut = false;
    g_hybrid_qr_tries++;
    g_hybrid_last_mn = m * n;

    // Only attempt QR shortcut when absorb != 0 (left or right).
    // When absorb == 0 ("both"), we need sqrt(s) from SVD.
    if (absorb != 0) {
        auto t_qr0 = std::chrono::high_resolution_clock::now();
        static thread_local std::vector<std::complex<double>> qr_tau_work;
        static thread_local std::vector<std::complex<double>> qr_col_work;

        // Compute QR of A
        qr_col_work.resize(static_cast<std::size_t>(m) * n);
        transpose_rm_to_cm(a.data(), m, n, qr_col_work.data());
        qr_tau_work.resize(minmn);
        int info = use_mkl ? mkl_fortran_zgeqrf(m, n, qr_col_work.data(), m, qr_tau_work.data())
                           : fortran_zgeqrf(m, n, qr_col_work.data(), m, qr_tau_work.data());

        if (info == 0) {
            // Extract R diagonal and sort descending to use as singular value proxy.
            // Unpivoted QR gives R[i,i] in arbitrary order; sorting makes the
            // rsum2/abs truncation checks work correctly as with actual singular values.
            std::vector<double> r_diag(minmn);
            for (int i = 0; i < minmn; ++i)
                r_diag[i] = std::abs(qr_col_work[i + i * m]);  // R[i,i] in col-major
            std::sort(r_diag.begin(), r_diag.end(), std::greater<double>());

            // Check if truncation would occur using the same logic as choose_keep
            std::size_t keep = minmn;
            if (max_bond > 0 && static_cast<std::size_t>(max_bond) < static_cast<std::size_t>(minmn))
                keep = static_cast<std::size_t>(max_bond);
            if (cutoff > 0.0) {
                double total = 0.0;
                for (int i = 0; i < minmn; ++i) total += r_diag[i] * r_diag[i];
                if (cutoff_mode == 1) {  // abs
                    for (int i = minmn - 1; i >= 0; --i) {
                        if (r_diag[i] >= cutoff) { keep = static_cast<std::size_t>(i + 1); break; }
                        keep = static_cast<std::size_t>(i);
                    }
                } else if (cutoff_mode == 4) {  // rsum2
                    double cumsum = 0.0;
                    for (int i = minmn - 1; i >= 0; --i) {
                        cumsum += r_diag[i] * r_diag[i];
                        if (cumsum / total > cutoff) {
                            keep = static_cast<std::size_t>(i + 1); break;
                        }
                    }
                } else {  // rel, sum2, etc — use same rsum2 logic
                    double cumsum = 0.0;
                    for (int i = minmn - 1; i >= 0; --i) {
                        cumsum += r_diag[i] * r_diag[i];
                        if (total > 0.0 && cumsum / total > cutoff) {
                            keep = static_cast<std::size_t>(i + 1); break;
                        }
                    }
                }
                if (max_bond > 0 && static_cast<std::size_t>(max_bond) < keep)
                    keep = static_cast<std::size_t>(max_bond);
            }

            if (keep == static_cast<std::size_t>(minmn)) {
                // No truncation needed — use QR result directly
                // Extract R (minmn × n) from upper triangle
                right.data.assign(minmn * n, 0.0);
                right.shape.clear();
                if (right_ndim == 3) right.shape = {static_cast<long>(minmn), static_cast<long>(do_r), static_cast<long>(right_env)};
                else right.shape = {static_cast<long>(minmn), static_cast<long>(do_r)};
                for (int i = 0; i < minmn; ++i)
                    for (int j = i; j < n; ++j)
                        right.data[i * n + j] = qr_col_work[i + j * m];

                // Form Q explicitly (must happen before stabilization)
                int info2 = use_mkl ? mkl_fortran_zungqr(m, minmn, minmn, qr_col_work.data(), m, qr_tau_work.data())
                                   : fortran_zungqr(m, minmn, minmn, qr_col_work.data(), m, qr_tau_work.data());
                if (info2 == 0) {
                    // Stabilize: multiply row i of R by phase(R[i,i]), column i of Q by conj(phase)
                    for (int i = 0; i < minmn; ++i) {
                        auto d = right.data[i * n + i];
                        double mag = std::abs(d);
                        if (mag < 1e-300) continue;
                        auto phase = d / mag;
                        auto inv_phase = std::conj(phase);
                        for (int j = i; j < n; ++j)
                            right.data[i * n + j] *= phase;
                        for (int r = 0; r < m; ++r)
                            qr_col_work[r + i * m] *= inv_phase;
                    }

                    // Handle absorb direction
                    if (absorb == 1) {
                        // absorb="right": left=Q, right=R
                        left.data.assign(static_cast<std::size_t>(rows) * minmn, 0.0);
                        left.shape.clear();
                        if (left_ndim == 3) left.shape = {static_cast<long>(left_env), static_cast<long>(do_l), static_cast<long>(minmn)};
                        else left.shape = {static_cast<long>(do_l), static_cast<long>(minmn)};
                        transpose_cm_to_rm(qr_col_work.data(), m, minmn, left.data.data());
                    } else {
                        // absorb="left": left=R, right=Q^T
                        // Swap: left gets R (which is already in right), right gets Q^T
                        // Actually, for absorb=-1 we need LQ: left=L (lower tri), right=Q
                        // With QR we have Q, R where A=Q@R. For absorb=-1 we want left=A@Q^H (lower tri-like), right=Q^H
                        // This is LQ, which is QR of A^T. Let's just fall through to SVD for absorb=-1 for now.
                        used_shortcut = false;
                        goto svd_fallback;
                    }
                    used_shortcut = true;
                    g_hybrid_qr_hits++;
                    auto t_qr1 = std::chrono::high_resolution_clock::now();
                    g_qr_time_us += std::chrono::duration_cast<std::chrono::microseconds>(t_qr1 - t_qr0).count();
                }
            }
            // If truncation needed, fall through to SVD
        }
    }
    svd_fallback:
    if (!used_shortcut) {
        g_hybrid_svd_hits++;
        auto t_svd0 = std::chrono::high_resolution_clock::now();
        s_work.resize(minmn);
        u_work.resize(static_cast<std::size_t>(rows) * minmn);
        vh_work.resize(static_cast<std::size_t>(minmn) * cols);
        a_col_work.resize(static_cast<std::size_t>(m) * n);
        u_col_work.resize(static_cast<std::size_t>(m) * minmn);
        vh_col_work.resize(static_cast<std::size_t>(minmn) * n);
        std::vector<double>& s = s_work;
        std::vector<std::complex<double>>& u = u_work;
        std::vector<std::complex<double>>& vh = vh_work;
        // Full SVD path using Fortran LAPACK (column-major, no LAPACKE copy overhead)
        transpose_rm_to_cm(a.data(), m, n, a_col_work.data());
        auto t_svd1 = std::chrono::high_resolution_clock::now();
        const int info = use_mkl
            ? mkl_fortran_zgesdd('S', m, n, a_col_work.data(), m, s.data(),
                                 u_col_work.data(), m, vh_col_work.data(), minmn)
            : fortran_zgesdd('S', m, n, a_col_work.data(), m, s.data(),
                             u_col_work.data(), m, vh_col_work.data(), minmn);
        auto t_svd2 = std::chrono::high_resolution_clock::now();
        if (info != 0) {
            throw std::runtime_error("zgesdd failed in adjacent_gate_split_core, info="
                                     + std::to_string(info));
        }
        // Convert U and VT back to row-major
        transpose_cm_to_rm(u_col_work.data(), m, minmn, u.data());
        transpose_cm_to_rm(vh_col_work.data(), minmn, n, vh.data());
        auto t_svd_end = std::chrono::high_resolution_clock::now();

        // Accumulate global profile (always, thread-safe)
        {
            long long svd_us = std::chrono::duration_cast<std::chrono::microseconds>(t_svd2 - t_svd1).count();
            long long total_us = std::chrono::duration_cast<std::chrono::microseconds>(t_svd_end - t_svd0).count();
            g_svd_profile.svd_count++;
            g_svd_profile.svd_time_us += svd_us;
            g_svd_profile.copy_time_us += (total_us - svd_us);
            long long cm = m, cn = n;
            long long prev_m = g_svd_profile.largest_m.load();
            while (cm > prev_m && !g_svd_profile.largest_m.compare_exchange_weak(prev_m, cm));
            long long prev_n = g_svd_profile.largest_n.load();
            while (cn > prev_n && !g_svd_profile.largest_n.compare_exchange_weak(prev_n, cn));
        }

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

// ----------------------------------------------------------------
// Helper: swap two adjacent MPS tensors in-place.
// Contracts left × right, reshapes with physical indices swapped,
// SVDs, and writes back. No gate matrix needed — SWAP is implicit.
// Used by run_mps_gates / run_mps_all_gates for SWAP gate type (type=3).
// ----------------------------------------------------------------
static void adjacent_swap_mps_core(
    MPSTensor& left,
    MPSTensor& right,
    int absorb,
    double cutoff, int cutoff_mode, int max_bond, int renorm
) {
    const std::complex<double> alpha = 1.0, beta_c = 0.0;

    const std::size_t dl = (left.shape.size() == 3) ? left.shape[0] : 1;
    const std::size_t pl = left.shape[left.shape.size() - 2];
    const std::size_t bond = left.shape[left.shape.size() - 1];
    const std::size_t pr = right.shape[1];
    const std::size_t dr = (right.shape.size() == 3) ? right.shape[2] : 1;

    // Contract left × right → temp[dl, pl, pr, dr]
    std::vector<std::complex<double>> temp(dl * pl * pr * dr);
    scipy_cblas_zgemm(
        CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
        static_cast<int>(dl * pl), static_cast<int>(pr * dr),
        static_cast<int>(bond),
        &alpha, left.data.data(), static_cast<int>(bond),
        right.data.data(), static_cast<int>(pr * dr),
        &beta_c, temp.data(), static_cast<int>(pr * dr)
    );

    // Swap physical indices: reshape temp[dl, pl, pr, dr] → mat[dl*pr, pl*dr]
    const std::size_t rows = dl * pr;
    const std::size_t cols = pl * dr;
    std::vector<std::complex<double>> mat(rows * cols);
    for (std::size_t l = 0; l < dl; ++l)
        for (std::size_t il = 0; il < pl; ++il)
            for (std::size_t ir = 0; ir < pr; ++ir)
                for (std::size_t r = 0; r < dr; ++r)
                    mat[(l * pr + ir) * cols + il * dr + r] =
                        temp[(l * pl + il) * (pr * dr) + ir * dr + r];

    // SVD split — matches apply_long_range_gate_on_chain swap loop parameters
    auto lr = split_matrix_to_pair_result(
        mat, static_cast<int>(rows), static_cast<int>(cols),
        {static_cast<py::ssize_t>(dl), static_cast<py::ssize_t>(pr)},
        {static_cast<py::ssize_t>(pl), static_cast<py::ssize_t>(dr)},
        absorb, cutoff, cutoff_mode, max_bond, renorm,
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
    int renorm,
    py::list gate_types = py::list()  // optional: type=3 means SWAP (no matrix contraction)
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
    std::vector<int> gate_types_vec;
    {
        const std::size_t gt_len = static_cast<std::size_t>(py::len(gate_types));
        if (gt_len > 0) {
            gate_types_vec.reserve(gt_len);
            for (std::size_t g = 0; g < gt_len; ++g)
                gate_types_vec.push_back(gate_types[g].cast<int>());
        }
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

    // Compute max tensor size for the parallel-vs-sequential heuristic.
    std::size_t max_tensor_size = 0;
    for (const auto& t : chain) {
        max_tensor_size = std::max(max_tensor_size, t.data.size());
    }

    ensure_mkl_loaded();
    bool can_use_mkl = g_mkl.loaded && g_mkl.enabled;
    // MKL path: only for large tensors (> 500K) where current path is sequential with 8T BLIS.
    // For small/medium tensors, sequential BLIS=8T beats OMP+BLIS=1T overhead.
    bool mkl_parallel = can_use_mkl && all_independent && n_gates > 1
                        && max_tensor_size > 500000;
    bool blis_parallel = !mkl_parallel && all_independent && n_gates > 1
                         && max_tensor_size >= 100000 && max_tensor_size <= 500000;

    if (mkl_parallel || blis_parallel) {
        // Parallel execution: each gate touches disjoint sites
        std::vector<std::size_t> order(n_gates);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            auto [ai, aj] = sites[a];
            auto [bi, bj] = sites[b];
            std::size_t cost_a = chain[ai].data.size() * chain[aj].data.size();
            std::size_t cost_b = chain[bi].data.size() * chain[bj].data.size();
            return cost_a > cost_b;
        });

        if (mkl_parallel) {
            // MKL's libiomp5 shared thread pool: concurrent MKL calls share threads.
            // Two-phase: sequential large gates (MKL=fullT), parallel small gates (BLIS).
            int mkl_t = std::min(g_mkl.num_threads, omp_get_num_procs());
            std::vector<std::size_t> large_idx, small_idx;
            for (std::size_t g = 0; g < n_gates; ++g) {
                std::size_t idx = order[g];
                auto [si, sj] = sites[idx];
                std::size_t tsz = chain[si].data.size() * chain[sj].data.size();
                if (tsz > 500000) large_idx.push_back(g);
                else small_idx.push_back(g);
            }
            {
                py::gil_scoped_release release;
                // Phase 1: large gates sequentially with MKL=fullT
                if (!large_idx.empty()) {
                    g_mkl.set_num_threads(mkl_t);
                    for (std::size_t li : large_idx) {
                        std::size_t idx = order[li];
                        auto [si, sj] = sites[idx];
                        if (!gate_types_vec.empty() && gate_types_vec[idx] == 3) {
                            adjacent_swap_mps_core(chain[si], chain[sj], absorb, cutoff, cutoff_mode, max_bond, renorm);
                        } else {
                            adjacent_gate_split_core(chain[si], chain[sj], gates[idx].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, &g_run_mps_timing, true);
                        }
                    }
                }
                // Phase 2: small gates in parallel with BLIS=1T
                if (!small_idx.empty()) {
                    #if USE_BLIS_MT
                    bli_thread_set_num_threads(1);
                    #endif
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (std::size_t si_idx = 0; si_idx < small_idx.size(); ++si_idx) {
                        std::size_t idx = order[small_idx[si_idx]];
                        auto [si, sj] = sites[idx];
                        if (!gate_types_vec.empty() && gate_types_vec[idx] == 3) {
                            adjacent_swap_mps_core(chain[si], chain[sj], absorb, cutoff, cutoff_mode, max_bond, renorm);
                        } else {
                            adjacent_gate_split_core(chain[si], chain[sj], gates[idx].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, &g_run_mps_timing, false);
                        }
                    }
                    #if USE_BLIS_MT
                    bli_thread_set_num_threads(8);
                    #endif
                }
            }
        } else {
            // BLIS path: reduce BLAS threads to 1 to avoid oversubscription with OMP
            int saved_blas_threads = 1;
            #if USE_MKL_THREADS
            saved_blas_threads = MKL_Get_Max_Threads();
            MKL_Set_Num_Threads(1);
            #endif
            #if USE_BLIS_MT
            saved_blas_threads = bli_thread_get_num_threads();
            bli_thread_set_num_threads(1);
            #endif
            {
                py::gil_scoped_release release;
                #pragma omp parallel for schedule(dynamic, 1)
                for (std::size_t g = 0; g < n_gates; ++g) {
                    std::size_t idx = order[g];
                    auto [si, sj] = sites[idx];
                    if (!gate_types_vec.empty() && gate_types_vec[idx] == 3) {
                        adjacent_swap_mps_core(chain[si], chain[sj], absorb, cutoff, cutoff_mode, max_bond, renorm);
                    } else {
                        adjacent_gate_split_core(chain[si], chain[sj], gates[idx].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, &g_run_mps_timing);
                    }
                }
            }
            #if USE_MKL_THREADS
            MKL_Set_Num_Threads(saved_blas_threads);
            #endif
            #if USE_BLIS_MT
            bli_thread_set_num_threads(saved_blas_threads);
            #endif
        }
    } else {
        // Sequential: gates have overlapping sites, must process in order
        py::gil_scoped_release release;
        for (std::size_t g = 0; g < n_gates; ++g) {
            auto [si, sj] = sites[g];
            if (!gate_types_vec.empty() && gate_types_vec[g] == 3) {
                adjacent_swap_mps_core(chain[si], chain[sj], absorb, cutoff, cutoff_mode, max_bond, renorm);
            } else {
                adjacent_gate_split_core(chain[si], chain[sj], gates[g].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, &g_run_mps_timing);
            }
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

    static thread_local std::vector<std::complex<double>> left_col_work;
    static thread_local std::vector<std::complex<double>> tau_work;
    static thread_local std::vector<std::complex<double>> R_work;
    static thread_local std::vector<std::complex<double>> Q_col_work;
    static thread_local std::vector<std::complex<double>> new_right_work;

    const auto mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    left_col_work.resize(mn);
    transpose_rm_to_cm(left.data.data(), m, n, left_col_work.data());

    // QR of left reshaped as (m, n) in column-major
    tau_work.resize(minmn);
    int info_qr = fortran_zgeqrf(m, n, left_col_work.data(), m, tau_work.data());
    if (info_qr != 0) return;

    // Extract R (minmn × n upper triangular) from col-major result
    R_work.resize(static_cast<std::size_t>(minmn) * n);
    std::fill(R_work.begin(), R_work.end(), 0.0);
    for (int i = 0; i < minmn; ++i) {
        for (int j = i; j < n; ++j) {
            R_work[static_cast<std::size_t>(i) * n + j] =
                left_col_work[static_cast<std::size_t>(j) * m + i];
        }
    }

    // Form Q from first minmn columns (contiguous in col-major)
    Q_col_work.resize(static_cast<std::size_t>(m) * minmn);
    std::copy_n(left_col_work.data(), static_cast<std::size_t>(m) * minmn, Q_col_work.data());
    fortran_zungqr(m, minmn, minmn, Q_col_work.data(), m, tau_work.data());

    // Convert Q back to row-major and update left tensor
    left.data.resize(static_cast<std::size_t>(m) * minmn);
    transpose_cm_to_rm(Q_col_work.data(), m, minmn, left.data.data());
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
    new_right_work.resize(static_cast<std::size_t>(minmn) * right_phys * right_env);
    const std::complex<double> alpha = 1.0, beta = 0.0;
    scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                      minmn, right_cols, n, &alpha,
                      R_work.data(), n, right.data.data(), right_cols,
                      &beta, new_right_work.data(), right_cols);

    right.data = std::move(new_right_work);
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

    // ts layout: (lb, phys, rb) for interior, or (lb, phys) for right_end
    const std::size_t ts_ndim = ts.shape.size();
    std::size_t lb, phys, rb;
    if (ts_ndim == 3) {
        lb = ts.shape[0]; phys = ts.shape[1]; rb = ts.shape[2];
    } else {
        // right_end: (lb, phys)
        lb = ts.shape[0]; phys = ts.shape[1]; rb = 1;
    }

    // left layout: (ll, pl, lb) for interior, or (pl, lb) for left_end
    const std::size_t left_ndim = left.shape.size();
    const std::size_t left_last = left.shape[left_ndim - 1];  // should == lb

    // LQ of A (m × n) using LAPACKE row-major interface.
    // ts.data is already row-major — no layout conversion needed.
    // LAPACKE stores reflectors in the first minmn rows, which ARE contiguous
    // in row-major, so a simple copy_n correctly seeds zunglq.
    // Result: Q (minmn × n) stays in ts; L (m × minmn) absorbs into chain[site-1].
    const int m = static_cast<int>(lb);
    const int n = static_cast<int>(phys * rb);
    const int minmn = std::min(m, n);
    if (minmn == 0) return;

    // LAPACK_ROW_MAJOR = 101 (standard, no header needed)
    static constexpr int LAPACK_ROW_MAJOR_VAL = 101;

    static thread_local std::vector<std::complex<double>> ts_col_work;  // A working copy
    static thread_local std::vector<std::complex<double>> tau_lq_work;
    static thread_local std::vector<std::complex<double>> L_work;
    static thread_local std::vector<std::complex<double>> Q_col_work;
    static thread_local std::vector<std::complex<double>> new_left_work;

    // Working copy of A (m × n) row-major
    ts_col_work.assign(ts.data.begin(), ts.data.end());

    // LQ of A (m × n) in row-major, lda = n
    tau_lq_work.resize(minmn);
    int info_lq = scipy_LAPACKE_zgelqf(
        LAPACK_ROW_MAJOR_VAL, m, n, ts_col_work.data(), n, tau_lq_work.data());
    if (info_lq != 0) return;

    // Extract L (m × minmn) lower triangular from row-major result
    // A[i,j] for i >= j stored at ts_col_work[i*n + j]
    L_work.resize(static_cast<std::size_t>(m) * minmn);
    std::fill(L_work.begin(), L_work.end(), 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= std::min(i, minmn - 1); ++j) {
            L_work[static_cast<std::size_t>(i) * minmn + j] =
                ts_col_work[static_cast<std::size_t>(i) * n + j];
        }
    }

    // Form Q (minmn × n) from first minmn rows of ts_col_work.
    // In row-major the first minmn rows are contiguous: positions 0..minmn*n-1.
    Q_col_work.resize(static_cast<std::size_t>(minmn) * n);
    std::copy_n(ts_col_work.data(), static_cast<std::size_t>(minmn) * n, Q_col_work.data());
    scipy_LAPACKE_zunglq(
        LAPACK_ROW_MAJOR_VAL, minmn, n, minmn, Q_col_work.data(), n, tau_lq_work.data());

    // ts.data = Q (minmn × n) row-major
    ts.data.resize(static_cast<std::size_t>(minmn) * n);
    std::copy_n(Q_col_work.data(), static_cast<std::size_t>(minmn) * n, ts.data.data());
    if (ts_ndim == 3) {
        ts.shape = {static_cast<py::ssize_t>(minmn),
                    static_cast<py::ssize_t>(phys),
                    static_cast<py::ssize_t>(rb)};
    } else {
        // right_end: (minmn, phys)
        ts.shape = {static_cast<py::ssize_t>(minmn),
                    static_cast<py::ssize_t>(phys)};
    }

    // Update left: left_reshaped × L → new_left
    // left is row-major (left_rows, left_last) where left_last = lb = m
    // L_work is row-major (m, minmn) — already stored that way above
    const std::size_t left_rows = left.data.size() / left_last;
    new_left_work.resize(left_rows * minmn);
    const std::complex<double> alpha = 1.0, beta = 0.0;
    scipy_cblas_zgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                      static_cast<int>(left_rows), minmn,
                      static_cast<int>(left_last), &alpha,
                      left.data.data(), static_cast<int>(left_last),
                      L_work.data(), minmn,
                      &beta, new_left_work.data(), minmn);

    left.data = std::move(new_left_work);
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
    // Use optimized canonize_bond_mps (Fortran QR + thread_local buffer reuse)
    canonize_bond_mps(chain, static_cast<std::size_t>(i));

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

    auto t_extract_start = std::chrono::high_resolution_clock::now();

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

    auto t_extract_end = std::chrono::high_resolution_clock::now();

    // Phase 2: Process gates.  Adjacent gates that are pairwise independent
    // are processed in parallel with OpenMP (same logic as run_mps_gates).
    auto t_compute_start = std::chrono::high_resolution_clock::now();
    long long local_single_gates = 0;
    long long local_adj_gates = 0;
    long long local_long_range_gates = 0;
    long long local_batch_count = 0;
    long long local_sequential_count = 0;
    double local_t_single = 0.0;
    double local_t_adj = 0.0;
    double local_t_long_range = 0.0;
    double local_t_batch_decision = 0.0;
    std::size_t local_max_tensor_size = 0;
    {
        py::gil_scoped_release release;
        std::size_t g = 0;
        while (g < n_gates) {
            // Fast path: single gate (not adjacent, last gate, or next not adjacent)
            if (gate_infos[g].type != 1 || g + 1 >= n_gates || gate_infos[g + 1].type != 1) {
                const auto& gi = gate_infos[g];
                auto t_gate_start = std::chrono::high_resolution_clock::now();
                if (gi.type == 0) {
                    ++local_single_gates;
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
                        // In-place update avoids allocation for the common single-qubit case
                        for (std::size_t l = 0; l < left_dim; ++l)
                            for (std::size_t r = 0; r < right_dim; ++r) {
                                auto t0 = T.data[l * phys_dim * right_dim + 0 * right_dim + r];
                                auto t1 = T.data[l * phys_dim * right_dim + 1 * right_dim + r];
                                T.data[l * phys_dim * right_dim + 0 * right_dim + r] =
                                    G[0] * t0 + G[1] * t1;
                                T.data[l * phys_dim * right_dim + 1 * right_dim + r] =
                                    G[2] * t0 + G[3] * t1;
                            }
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
                    ++local_adj_gates;
                    adjacent_gate_split_core(
                        chain[gi.i], chain[gi.j],
                        gates[g].data(),
                        absorb, cutoff, cutoff_mode, max_bond, renorm,
                        nullptr
                    );
                } else if (gi.type == 3) {
                    ++local_adj_gates;
                    adjacent_swap_mps_core(
                        chain[gi.i], chain[gi.j],
                        absorb, cutoff, cutoff_mode, max_bond, renorm
                    );
                } else {
                    ++local_long_range_gates;
                    apply_long_range_gate_on_chain(
                        chain, static_cast<int>(n_sites), gates[g], gi.i, gi.j,
                        absorb, cutoff, cutoff_mode, max_bond, renorm
                    );
                }
                auto t_gate_end = std::chrono::high_resolution_clock::now();
                double dt = std::chrono::duration<double>(t_gate_end - t_gate_start).count();
                if (gi.type == 0) local_t_single += dt;
                else if (gi.type == 1) local_t_adj += dt;
                else local_t_long_range += dt;
                ++g;
                continue;
            }

            // Try to gather a batch of consecutive adjacent gates.
            auto t_batch_decision_start = std::chrono::high_resolution_clock::now();
            std::size_t batch_end = g;
            while (batch_end < n_gates && gate_infos[batch_end].type == 1) {
                ++batch_end;
            }
            const std::size_t batch_size = batch_end - g;

            // Check pairwise independence within the batch.
            bool all_independent = true;
            if (batch_size > 1) {
                for (std::size_t a = g; a < batch_end && all_independent; ++a) {
                    for (std::size_t b = a + 1; b < batch_end && all_independent; ++b) {
                        const auto& ga = gate_infos[a];
                        const auto& gb = gate_infos[b];
                        if (ga.i == gb.i || ga.i == gb.j || ga.j == gb.i || ga.j == gb.j) {
                            all_independent = false;
                        }
                    }
                }
            }

            // Parallel OMP helps only when individual SVDs are large enough to
            // amortise fork/join overhead.  With MKL (libiomp5), we can parallelize
            // regardless of tensor size since MKL threads are independent from our OMP.
            // Without MKL, skip parallelism for very small (<1000) or very large (>500K) tensors.
            static const bool force_sequential = []() {
                const char* v = std::getenv("QUIMB_USE_TENSOR_CXX_RUN_MPS_ALL_SEQ");
                return v && v[0] == '1';
            }();
            static const bool force_parallel = []() {
                const char* v = std::getenv("QUIMB_USE_TENSOR_CXX_RUN_MPS_ALL_PAR");
                return v && v[0] == '1';
            }();
            ensure_mkl_loaded();
            bool can_use_mkl_here = g_mkl.loaded && g_mkl.enabled;
            for (const auto& t : chain) {
                local_max_tensor_size = std::max(local_max_tensor_size, t.data.size());
            }
            // Decision logic:
            // - Small tensors (<100K): always sequential (BLIS=8T is faster than OMP+BLIS=1T)
            // - Medium tensors (100K-500K): BLIS=1T + OMP parallel
            // - Large tensors (>500K) with MKL: MKL=4T + OMP parallel (new path)
            // - Large tensors (>500K) without MKL: sequential with 8T BLIS
            bool use_sequential;
            if (force_sequential) {
                use_sequential = true;
            } else if (force_parallel) {
                use_sequential = false;
            } else if (local_max_tensor_size > 500000) {
                // Large tensors: only parallelize if MKL is available
                use_sequential = !can_use_mkl_here;
            } else if (local_max_tensor_size < 100000) {
                // Small tensors: BLIS=8T sequential beats OMP overhead
                use_sequential = true;
            } else {
                // Medium tensors (100K-500K): use BLIS=1T + OMP parallel
                use_sequential = false;
            }
            auto t_batch_decision_end = std::chrono::high_resolution_clock::now();
            local_t_batch_decision += std::chrono::duration<double>(t_batch_decision_end - t_batch_decision_start).count();

            if (!use_sequential && all_independent && batch_size > 1) {
                // LPT scheduling
                std::vector<std::size_t> order(batch_size);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    const auto& ga = gate_infos[g + a];
                    const auto& gb = gate_infos[g + b];
                    std::size_t cost_a = chain[ga.i].data.size() * chain[ga.j].data.size();
                    std::size_t cost_b = chain[gb.i].data.size() * chain[gb.j].data.size();
                    return cost_a > cost_b;
                });

                // For medium tensors (1K-500K): use proven BLIS=1T + OMP path
                // For large tensors (>500K): use MKL=NT + reduced OMP
                bool use_mkl_for_this_batch = can_use_mkl_here && local_max_tensor_size > 500000;

                auto t_batch_exec_start = std::chrono::high_resolution_clock::now();
                if (use_mkl_for_this_batch) {
                    // MKL's libiomp5 uses a shared thread pool: concurrent MKL calls
                    // share the same pool, so parallel MKL calls get few threads each.
                    // Strategy: sequential for large gates (MKL=fullT), parallel for small.
                    int mkl_t = std::min(g_mkl.num_threads, omp_get_num_procs());
                    std::vector<std::size_t> large_idx, small_idx;
                    for (std::size_t idx = 0; idx < batch_size; ++idx) {
                        std::size_t off = g + order[idx];
                        const auto& gi = gate_infos[off];
                        std::size_t tsz = chain[gi.i].data.size() * chain[gi.j].data.size();
                        if (tsz > 500000) large_idx.push_back(idx);
                        else small_idx.push_back(idx);
                    }
                    // Phase 1: large gates sequentially with MKL=fullT
                    if (!large_idx.empty()) {
                        g_mkl.set_num_threads(mkl_t);
                        for (std::size_t li : large_idx) {
                            std::size_t off = g + order[li];
                            const auto& gi = gate_infos[off];
                            if (gi.type == 3) {
                                adjacent_swap_mps_core(chain[gi.i], chain[gi.j], absorb, cutoff, cutoff_mode, max_bond, renorm);
                            } else {
                                adjacent_gate_split_core(chain[gi.i], chain[gi.j], gates[off].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, nullptr, true);
                            }
                        }
                    }
                    // Phase 2: small gates in parallel with BLIS
                    if (!small_idx.empty()) {
                        #if USE_BLIS_MT
                        int saved_bt = bli_thread_get_num_threads();
                        bli_thread_set_num_threads(1);
                        #endif
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (std::size_t si = 0; si < small_idx.size(); ++si) {
                            std::size_t off = g + order[small_idx[si]];
                            const auto& gi = gate_infos[off];
                            if (gi.type == 3) {
                                adjacent_swap_mps_core(chain[gi.i], chain[gi.j], absorb, cutoff, cutoff_mode, max_bond, renorm);
                            } else {
                                adjacent_gate_split_core(chain[gi.i], chain[gi.j], gates[off].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, nullptr, false);
                            }
                        }
                        #if USE_BLIS_MT
                        bli_thread_set_num_threads(saved_bt);
                        #endif
                    }
                } else {
                    // BLIS path: reduce BLAS threads to 1 to avoid oversubscription
                    int saved_blas_threads = 1;
                    #if USE_MKL_THREADS
                    saved_blas_threads = MKL_Get_Max_Threads();
                    MKL_Set_Num_Threads(1);
                    #endif
                    #if USE_BLIS_MT
                    saved_blas_threads = bli_thread_get_num_threads();
                    bli_thread_set_num_threads(1);
                    #endif

                    #pragma omp parallel for schedule(dynamic, 1)
                    for (std::size_t idx = 0; idx < batch_size; ++idx) {
                        std::size_t off = g + order[idx];
                        const auto& gi = gate_infos[off];
                        if (gi.type == 3) {
                            adjacent_swap_mps_core(chain[gi.i], chain[gi.j], absorb, cutoff, cutoff_mode, max_bond, renorm);
                        } else {
                            adjacent_gate_split_core(chain[gi.i], chain[gi.j], gates[off].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, nullptr);
                        }
                    }

                    #if USE_MKL_THREADS
                    MKL_Set_Num_Threads(saved_blas_threads);
                    #endif
                    #if USE_BLIS_MT
                    bli_thread_set_num_threads(saved_blas_threads);
                    #endif
                }
                auto t_batch_exec_end = std::chrono::high_resolution_clock::now();
                local_t_adj += std::chrono::duration<double>(t_batch_exec_end - t_batch_exec_start).count();
                local_adj_gates += static_cast<long long>(batch_size);
                ++local_batch_count;
                g = batch_end;
            } else {
                // Sequential fallback for dependent, singleton, or forced sequential batch.
                auto t_seq_start = std::chrono::high_resolution_clock::now();
                for (std::size_t off = g; off < batch_end; ++off) {
                    const auto& gi = gate_infos[off];
                    if (gi.type == 3) {
                        adjacent_swap_mps_core(chain[gi.i], chain[gi.j], absorb, cutoff, cutoff_mode, max_bond, renorm);
                    } else {
                        adjacent_gate_split_core(chain[gi.i], chain[gi.j], gates[off].data(), absorb, cutoff, cutoff_mode, max_bond, renorm, nullptr);
                    }
                }
                auto t_seq_end = std::chrono::high_resolution_clock::now();
                local_t_adj += std::chrono::duration<double>(t_seq_end - t_seq_start).count();
                local_adj_gates += static_cast<long long>(batch_size);
                ++local_sequential_count;
                g = batch_end;
            }
        }
    }

    auto t_compute_end = std::chrono::high_resolution_clock::now();

    // Phase 3: Write back
    py::list result;
    for (std::size_t s = 0; s < n_sites; ++s) {
        result.append(py::array_t<std::complex<double>>(
            chain[s].shape, chain[s].data.data()));
    }
    auto t_writeback_end = std::chrono::high_resolution_clock::now();

    double extract_s = std::chrono::duration<double>(t_extract_end - t_extract_start).count();
    double compute_s = std::chrono::duration<double>(t_compute_end - t_compute_start).count();
    double writeback_s = std::chrono::duration<double>(t_writeback_end - t_compute_end).count();

    // Accumulate to global timing
    g_run_mps_all_gates_timing.call_count.fetch_add(1);
    g_run_mps_all_gates_timing.total_gates.fetch_add(
        local_single_gates + local_adj_gates + local_long_range_gates);
    g_run_mps_all_gates_timing.single_gates.fetch_add(local_single_gates);
    g_run_mps_all_gates_timing.adj_gates.fetch_add(local_adj_gates);
    g_run_mps_all_gates_timing.long_range_gates.fetch_add(local_long_range_gates);
    g_run_mps_all_gates_timing.batch_count.fetch_add(local_batch_count);
    g_run_mps_all_gates_timing.sequential_count.fetch_add(local_sequential_count);
    g_run_mps_all_gates_timing.t_extract_us.fetch_add(static_cast<long long>(extract_s * 1e6));
    g_run_mps_all_gates_timing.t_compute_us.fetch_add(static_cast<long long>(compute_s * 1e6));
    g_run_mps_all_gates_timing.t_writeback_us.fetch_add(static_cast<long long>(writeback_s * 1e6));
    g_run_mps_all_gates_timing.t_single_us.fetch_add(static_cast<long long>(local_t_single * 1e6));
    g_run_mps_all_gates_timing.t_adj_us.fetch_add(static_cast<long long>(local_t_adj * 1e6));
    g_run_mps_all_gates_timing.t_long_range_us.fetch_add(static_cast<long long>(local_t_long_range * 1e6));
    g_run_mps_all_gates_timing.t_batch_decision_us.fetch_add(static_cast<long long>(local_t_batch_decision * 1e6));
    {
        long long cur_max = g_run_mps_all_gates_timing.max_tensor_size.load();
        while (static_cast<long long>(local_max_tensor_size) > cur_max &&
               !g_run_mps_all_gates_timing.max_tensor_size.compare_exchange_weak(
                   cur_max, static_cast<long long>(local_max_tensor_size))) {}
    }

    // Store last-call snapshot
    g_run_mps_all_gates_timing.last_t_extract = extract_s;
    g_run_mps_all_gates_timing.last_t_compute = compute_s;
    g_run_mps_all_gates_timing.last_t_writeback = writeback_s;
    g_run_mps_all_gates_timing.last_t_single = local_t_single;
    g_run_mps_all_gates_timing.last_t_adj = local_t_adj;
    g_run_mps_all_gates_timing.last_t_long_range = local_t_long_range;
    g_run_mps_all_gates_timing.last_t_batch_decision = local_t_batch_decision;
    g_run_mps_all_gates_timing.last_total_gates =
        local_single_gates + local_adj_gates + local_long_range_gates;
    g_run_mps_all_gates_timing.last_max_tensor_size = static_cast<long long>(local_max_tensor_size);

    return result;
}

// ----------------------------------------------------------------
// Canonicalization sweep wrappers (exposed to Python)
// ----------------------------------------------------------------

static void extract_chain_from_py(py::list tensor_chain, std::vector<MPSTensor>& chain) {
    const std::size_t n_sites = py::len(tensor_chain);
    chain.resize(n_sites);
    for (std::size_t s = 0; s < n_sites; ++s) {
        auto info = tensor_chain[s].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        chain[s].shape.assign(info.shape.begin(), info.shape.end());
        std::size_t total = 1;
        for (auto d : info.shape) total *= d;
        chain[s].data.assign(ptr, ptr + total);
    }
}

static py::list write_chain_to_py(const std::vector<MPSTensor>& chain) {
    py::list result;
    for (const auto& t : chain) {
        py::array_t<std::complex<double>> arr(t.shape);
        std::copy(t.data.begin(), t.data.end(), arr.mutable_data());
        result.append(std::move(arr));
    }
    return result;
}

struct PersistentGateInfo {
    int i = 0;
    int j = -1;
    int type = 0;  // 0=single, 1=adjacent, 2=long_range, 3=swap
};

struct CompiledRouteOp {
    int source = -1;
    int i = 0;
    int j = -1;
    int reversed_axes = 0;
    int kind = 0;  // 0=gate, 1=swap
};

struct GateSpec {
    int type = 0;
    int q0 = 0;
    int q1 = -1;
    double param = 0.0;
};

static std::vector<std::vector<std::complex<double>>> extract_gate_matrices_py(
    py::list gate_matrices
) {
    const std::size_t n_gates = py::len(gate_matrices);
    std::vector<std::vector<std::complex<double>>> gates(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto info = gate_matrices[g].cast<py::array>().request();
        auto* ptr = static_cast<std::complex<double>*>(info.ptr);
        std::size_t total = 1;
        for (std::size_t d = 0; d < static_cast<std::size_t>(info.ndim); ++d) {
            total *= static_cast<std::size_t>(info.shape[d]);
        }
        gates[g].assign(ptr, ptr + total);
    }
    return gates;
}

static std::vector<PersistentGateInfo> extract_gate_infos_py(
    py::list gate_sites,
    py::list gate_types
) {
    const std::size_t n_gates = py::len(gate_sites);
    std::vector<PersistentGateInfo> infos(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto t = gate_sites[g].cast<py::tuple>();
        infos[g].i = py::cast<int>(t[0]);
        infos[g].j = py::cast<int>(t[1]);
        infos[g].type = gate_types[g].cast<int>();
    }
    return infos;
}

static std::vector<CompiledRouteOp> extract_compiled_route_ops_py(py::list ops) {
    const std::size_t n_ops = py::len(ops);
    std::vector<CompiledRouteOp> out(n_ops);
    for (std::size_t idx = 0; idx < n_ops; ++idx) {
        auto t = ops[idx].cast<py::tuple>();
        if (py::len(t) != 5) {
            throw std::runtime_error("Compiled route op must be a 5-tuple.");
        }
        out[idx].source = py::cast<int>(t[0]);
        out[idx].i = py::cast<int>(t[1]);
        out[idx].j = py::cast<int>(t[2]);
        out[idx].reversed_axes = py::cast<int>(t[3]);
        out[idx].kind = py::cast<int>(t[4]);
    }
    return out;
}

static std::vector<CompiledRouteOp> extract_compiled_route_ops_packed_py(py::dict compiled) {
    auto source_info = compiled["ops_source"].cast<py::array_t<int, py::array::c_style | py::array::forcecast>>().request();
    auto i_info = compiled["ops_i"].cast<py::array_t<int, py::array::c_style | py::array::forcecast>>().request();
    auto j_info = compiled["ops_j"].cast<py::array_t<int, py::array::c_style | py::array::forcecast>>().request();
    auto rev_info = compiled["ops_reversed"].cast<py::array_t<int, py::array::c_style | py::array::forcecast>>().request();
    auto kind_info = compiled["ops_kind"].cast<py::array_t<int, py::array::c_style | py::array::forcecast>>().request();
    const std::size_t n_ops = static_cast<std::size_t>(source_info.size);
    if (i_info.size != source_info.size || j_info.size != source_info.size ||
        rev_info.size != source_info.size || kind_info.size != source_info.size) {
        throw std::runtime_error("Packed compiled route arrays length mismatch.");
    }
    auto* source = static_cast<int*>(source_info.ptr);
    auto* i = static_cast<int*>(i_info.ptr);
    auto* j = static_cast<int*>(j_info.ptr);
    auto* rev = static_cast<int*>(rev_info.ptr);
    auto* kind = static_cast<int*>(kind_info.ptr);
    std::vector<CompiledRouteOp> out(n_ops);
    for (std::size_t idx = 0; idx < n_ops; ++idx) {
        out[idx].source = source[idx];
        out[idx].i = i[idx];
        out[idx].j = j[idx];
        out[idx].reversed_axes = rev[idx];
        out[idx].kind = kind[idx];
    }
    return out;
}

static std::vector<GateSpec> extract_gate_specs_py(py::list gate_specs) {
    const std::size_t n_gates = py::len(gate_specs);
    std::vector<GateSpec> specs(n_gates);
    for (std::size_t g = 0; g < n_gates; ++g) {
        auto t = gate_specs[g].cast<py::tuple>();
        if (py::len(t) < 3) {
            throw std::runtime_error("Gate spec must be (type, param, qubits).");
        }
        auto qubits = t[2].cast<py::tuple>();
        specs[g].type = py::cast<int>(t[0]);
        specs[g].param = py::cast<double>(t[1]);
        specs[g].q0 = py::cast<int>(qubits[0]);
        specs[g].q1 = py::len(qubits) > 1 ? py::cast<int>(qubits[1]) : -1;
    }
    return specs;
}

static std::vector<std::complex<double>> reverse_two_qubit_gate_axes(
    const std::vector<std::complex<double>>& gate
) {
    if (gate.size() != 16) {
        throw std::runtime_error("Reversed two-qubit gate expects 16 elements.");
    }
    std::vector<std::complex<double>> out(16);
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 2; ++c) {
                for (int d = 0; d < 2; ++d) {
                    const int dst = ((a * 2 + b) * 2 + c) * 2 + d;
                    const int src = ((b * 2 + a) * 2 + d) * 2 + c;
                    out[dst] = gate[static_cast<std::size_t>(src)];
                }
            }
        }
    }
    return out;
}

static std::vector<std::complex<double>> gate_matrix_from_spec(const GateSpec& spec) {
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    switch (spec.type) {
        case 1:  // H
            return {
                {inv_sqrt2, 0.0}, {inv_sqrt2, 0.0},
                {inv_sqrt2, 0.0}, {-inv_sqrt2, 0.0},
            };
        case 2: {  // CU1 / controlled phase
            const std::complex<double> phase =
                std::exp(std::complex<double>(0.0, spec.param));
            return {
                {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, phase,
            };
        }
        case 3:  // CX / CNOT
            return {
                {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
            };
        case 4:  // CZ
            return {
                {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0},
            };
        case 5: {  // RX
            const double c = std::cos(0.5 * spec.param);
            const double s = std::sin(0.5 * spec.param);
            return {
                {c, 0.0}, {0.0, -s},
                {0.0, -s}, {c, 0.0},
            };
        }
        case 6: {  // RZ
            const std::complex<double> lo =
                std::exp(std::complex<double>(0.0, -0.5 * spec.param));
            const std::complex<double> hi =
                std::exp(std::complex<double>(0.0, 0.5 * spec.param));
            return {
                lo, {0.0, 0.0},
                {0.0, 0.0}, hi,
            };
        }
        default:
            throw std::runtime_error("Unsupported gate spec type.");
    }
}

struct DynamicCompileResult {
    std::vector<CompiledRouteOp> ops;
    std::vector<int> physical_to_logical;
    std::vector<int> logical_to_physical;
    bool has_layout = false;
    long long routing_swaps = 0;
    long long lookahead_decisions = 0;
    long long lookahead_right_moves = 0;
};

static std::vector<GateSpec> build_qft_gate_specs(int n_sites) {
    if (n_sites < 0) {
        throw std::runtime_error("QFT gate spec count requires non-negative sites.");
    }
    std::vector<GateSpec> specs;
    specs.reserve(static_cast<std::size_t>(n_sites) * static_cast<std::size_t>(n_sites + 1) / 2);
    const double pi = std::acos(-1.0);
    for (int q = 0; q < n_sites; ++q) {
        GateSpec h;
        h.type = 1;
        h.q0 = q;
        specs.push_back(h);
        for (int r = q + 1; r < n_sites; ++r) {
            GateSpec cu1;
            cu1.type = 2;
            cu1.q0 = q;
            cu1.q1 = r;
            cu1.param = std::ldexp(pi, -(r - q + 1));
            specs.push_back(cu1);
        }
    }
    return specs;
}

static DynamicCompileResult compile_dynamic_gate_specs(
    int n_sites,
    const std::vector<GateSpec>& specs,
    const std::vector<int>& rank_by_site,
    int lookahead,
    const std::vector<int>* initial_physical_to_logical = nullptr
) {
    if (n_sites <= 0) {
        throw std::runtime_error("Dynamic route compiler requires at least one site.");
    }
    if (static_cast<int>(rank_by_site.size()) != n_sites) {
        throw std::runtime_error("Dynamic route compiler rank_by_site length mismatch.");
    }

    std::vector<std::vector<int>> gate_qubits;
    gate_qubits.reserve(specs.size());
    std::vector<std::pair<int, int>> future_twoq;
    for (const auto& spec : specs) {
        if (spec.q0 < 0 || spec.q0 >= n_sites || (spec.q1 >= n_sites)) {
            throw std::runtime_error("Dynamic route compiler gate qubit out of range.");
        }
        if (spec.q1 >= 0) {
            gate_qubits.push_back({spec.q0, spec.q1});
            future_twoq.emplace_back(spec.q0, spec.q1);
        } else {
            gate_qubits.push_back({spec.q0});
        }
    }

    std::vector<int> base_physical_to_logical(static_cast<std::size_t>(n_sites));
    if (initial_physical_to_logical == nullptr) {
        std::iota(base_physical_to_logical.begin(), base_physical_to_logical.end(), 0);
    } else {
        base_physical_to_logical = *initial_physical_to_logical;
    }
    std::vector<int> label_at_site(static_cast<std::size_t>(n_sites));
    std::vector<int> label_positions(static_cast<std::size_t>(n_sites));
    std::iota(label_at_site.begin(), label_at_site.end(), 0);
    std::iota(label_positions.begin(), label_positions.end(), 0);

    DynamicCompileResult result;
    result.ops.reserve(specs.size());
    long long routing_swaps = 0;
    long long lookahead_decisions = 0;
    long long lookahead_right_moves = 0;
    int twoq_index = 0;
    lookahead = std::max(1, lookahead);

    auto append_op = [&](int source, int i, int j, int reversed, int kind) {
        CompiledRouteOp op;
        op.source = source;
        op.i = i;
        op.j = j;
        op.reversed_axes = reversed;
        op.kind = kind;
        result.ops.push_back(op);
    };

    auto append_swap = [&](int site) {
        append_op(-1, site, site + 1, 0, 1);
        ++routing_swaps;
        const int left_label = label_at_site[static_cast<std::size_t>(site)];
        const int right_label = label_at_site[static_cast<std::size_t>(site + 1)];
        std::swap(
            label_at_site[static_cast<std::size_t>(site)],
            label_at_site[static_cast<std::size_t>(site + 1)]);
        label_positions[static_cast<std::size_t>(left_label)] = site + 1;
        label_positions[static_cast<std::size_t>(right_label)] = site;
    };

    auto score_after_swap = [&](int swap_site, int current_twoq_index) {
        const int left_label = label_at_site[static_cast<std::size_t>(swap_site)];
        const int right_label = label_at_site[static_cast<std::size_t>(swap_site + 1)];
        std::vector<int> trial = label_positions;
        trial[static_cast<std::size_t>(left_label)] = swap_site + 1;
        trial[static_cast<std::size_t>(right_label)] = swap_site;
        double score = 0.0;
        const int stop = std::min(
            static_cast<int>(future_twoq.size()),
            current_twoq_index + lookahead);
        double weight = 1.0;
        for (int future_idx = current_twoq_index; future_idx < stop; ++future_idx) {
            const auto [a, b] = future_twoq[static_cast<std::size_t>(future_idx)];
            const int pa = trial[static_cast<std::size_t>(a)];
            const int pb = trial[static_cast<std::size_t>(b)];
            const int span = std::abs(pa - pb);
            if (span > 1) {
                score += weight * static_cast<double>(span - 1);
            }
            score += weight * 2.0 *
                static_cast<double>(std::abs(
                    rank_by_site[static_cast<std::size_t>(pa)] -
                    rank_by_site[static_cast<std::size_t>(pb)]));
            weight *= 0.75;
        }
        return score;
    };

    auto choose_dynamic_swap = [&](int left_label, int right_label) {
        const int left_pos = label_positions[static_cast<std::size_t>(left_label)];
        const int right_pos = label_positions[static_cast<std::size_t>(right_label)];
        const int left_move_site = left_pos < right_pos ? left_pos : left_pos - 1;
        const int right_move_site = left_pos < right_pos ? right_pos - 1 : right_pos;
        if (lookahead <= 1 || left_move_site == right_move_site) {
            return std::make_pair(left_move_site, false);
        }
        const double left_score = score_after_swap(left_move_site, twoq_index);
        const double right_score = score_after_swap(right_move_site, twoq_index);
        ++lookahead_decisions;
        if (right_score + 1e-12 < left_score) {
            ++lookahead_right_moves;
            return std::make_pair(right_move_site, true);
        }
        return std::make_pair(left_move_site, false);
    };

    for (std::size_t gate_idx = 0; gate_idx < gate_qubits.size(); ++gate_idx) {
        const auto& qubits = gate_qubits[gate_idx];
        if (qubits.size() == 1) {
            const int q = qubits[0];
            append_op(
                static_cast<int>(gate_idx),
                label_positions[static_cast<std::size_t>(q)],
                -1,
                0,
                0);
            continue;
        }
        const int left_label = qubits[0];
        const int right_label = qubits[1];
        while (std::abs(label_positions[static_cast<std::size_t>(left_label)] -
                        label_positions[static_cast<std::size_t>(right_label)]) > 1) {
            const auto [swap_site, moved_right] =
                choose_dynamic_swap(left_label, right_label);
            (void)moved_right;
            append_swap(swap_site);
        }

        const int pa = label_positions[static_cast<std::size_t>(left_label)];
        const int pb = label_positions[static_cast<std::size_t>(right_label)];
        if (pa <= pb) {
            append_op(static_cast<int>(gate_idx), pa, pb, 0, 0);
        } else {
            append_op(static_cast<int>(gate_idx), pb, pa, 1, 0);
        }
        ++twoq_index;
    }

    result.physical_to_logical.assign(static_cast<std::size_t>(n_sites), 0);
    result.logical_to_physical.assign(static_cast<std::size_t>(n_sites), 0);
    for (int physical = 0; physical < n_sites; ++physical) {
        const int start_label = label_at_site[static_cast<std::size_t>(physical)];
        const int logical = base_physical_to_logical[static_cast<std::size_t>(start_label)];
        result.physical_to_logical[static_cast<std::size_t>(physical)] = logical;
        result.logical_to_physical[static_cast<std::size_t>(logical)] = physical;
        if (logical != physical) {
            result.has_layout = true;
        }
    }
    result.routing_swaps = routing_swaps;
    result.lookahead_decisions = lookahead_decisions;
    result.lookahead_right_moves = lookahead_right_moves;
    return result;
}

static py::array_t<std::complex<double>> tensor_to_py_array(const MPSTensor& tensor) {
    py::array_t<std::complex<double>> arr(tensor.shape);
    std::copy(tensor.data.begin(), tensor.data.end(), arr.mutable_data());
    return arr;
}

static MPSTensor tensor_from_py_array(py::array array) {
    auto info = array.request();
    auto* ptr = static_cast<std::complex<double>*>(info.ptr);
    MPSTensor tensor;
    tensor.shape.assign(info.shape.begin(), info.shape.end());
    std::size_t total = 1;
    for (auto d : info.shape) {
        total *= static_cast<std::size_t>(d);
    }
    tensor.data.assign(ptr, ptr + total);
    return tensor;
}

static std::vector<std::complex<double>> complex_vector_from_py_array(py::array array) {
    auto info = array.request();
    auto* ptr = static_cast<std::complex<double>*>(info.ptr);
    std::size_t total = 1;
    for (auto d : info.shape) {
        total *= static_cast<std::size_t>(d);
    }
    return std::vector<std::complex<double>>(ptr, ptr + total);
}

static void mps_tensor_dims3(
    const MPSTensor& T,
    int global_site,
    int n_sites,
    std::size_t& left_dim,
    std::size_t& phys_dim,
    std::size_t& right_dim
) {
    const std::size_t ndim = T.shape.size();
    if (ndim == 3) {
        left_dim = static_cast<std::size_t>(T.shape[0]);
        phys_dim = static_cast<std::size_t>(T.shape[1]);
        right_dim = static_cast<std::size_t>(T.shape[2]);
    } else if (ndim == 2) {
        if (global_site == 0) {
            left_dim = 1;
            phys_dim = static_cast<std::size_t>(T.shape[0]);
            right_dim = static_cast<std::size_t>(T.shape[1]);
        } else if (global_site == n_sites - 1) {
            left_dim = static_cast<std::size_t>(T.shape[0]);
            phys_dim = static_cast<std::size_t>(T.shape[1]);
            right_dim = 1;
        } else {
            left_dim = 1;
            phys_dim = static_cast<std::size_t>(T.shape[0]);
            right_dim = static_cast<std::size_t>(T.shape[1]);
        }
    } else if (ndim == 1) {
        left_dim = 1;
        phys_dim = static_cast<std::size_t>(T.shape[0]);
        right_dim = 1;
    } else {
        throw std::runtime_error("Unsupported tensor rank for expectation.");
    }
    if (phys_dim != 2) {
        throw std::runtime_error("MPS expectation expects physical dimension 2.");
    }
}

static inline const cdouble& mps_tensor_at3(
    const MPSTensor& T,
    int global_site,
    int n_sites,
    std::size_t l,
    std::size_t p,
    std::size_t r
) {
    const std::size_t ndim = T.shape.size();
    if (ndim == 3) {
        const std::size_t phys = static_cast<std::size_t>(T.shape[1]);
        const std::size_t right = static_cast<std::size_t>(T.shape[2]);
        return T.data[(l * phys + p) * right + r];
    }
    if (ndim == 2) {
        if (global_site == 0) {
            const std::size_t right = static_cast<std::size_t>(T.shape[1]);
            return T.data[p * right + r];
        }
        if (global_site == n_sites - 1) {
            const std::size_t phys = static_cast<std::size_t>(T.shape[1]);
            return T.data[l * phys + p];
        }
        const std::size_t right = static_cast<std::size_t>(T.shape[1]);
        return T.data[p * right + r];
    }
    return T.data[p];
}

static void apply_single_gate_core(
    MPSTensor& T,
    const std::vector<std::complex<double>>& G,
    int site
) {
    const std::size_t ndim = T.shape.size();
    std::size_t left_dim = 1;
    std::size_t phys_dim = 1;
    std::size_t right_dim = 1;
    if (ndim == 3) {
        left_dim = static_cast<std::size_t>(T.shape[0]);
        phys_dim = static_cast<std::size_t>(T.shape[1]);
        right_dim = static_cast<std::size_t>(T.shape[2]);
    } else if (ndim == 2) {
        if (site == 0) {
            phys_dim = static_cast<std::size_t>(T.shape[0]);
            right_dim = static_cast<std::size_t>(T.shape[1]);
        } else {
            left_dim = static_cast<std::size_t>(T.shape[0]);
            phys_dim = static_cast<std::size_t>(T.shape[1]);
        }
    } else if (ndim == 1) {
        phys_dim = static_cast<std::size_t>(T.shape[0]);
    } else {
        throw std::runtime_error("Unsupported tensor rank in PersistentMPSExecutor.");
    }

    if (phys_dim == 2 && G.size() == 4) {
        for (std::size_t l = 0; l < left_dim; ++l) {
            for (std::size_t r = 0; r < right_dim; ++r) {
                const auto t0 = T.data[l * phys_dim * right_dim + r];
                const auto t1 = T.data[l * phys_dim * right_dim + right_dim + r];
                T.data[l * phys_dim * right_dim + r] = G[0] * t0 + G[1] * t1;
                T.data[l * phys_dim * right_dim + right_dim + r] =
                    G[2] * t0 + G[3] * t1;
            }
        }
        return;
    }

    std::vector<std::complex<double>> new_data(left_dim * phys_dim * right_dim);
    const std::complex<double> alpha = 1.0;
    const std::complex<double> beta = 0.0;
    for (std::size_t l = 0; l < left_dim; ++l) {
        scipy_cblas_zgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            static_cast<int>(phys_dim),
            static_cast<int>(right_dim),
            static_cast<int>(phys_dim),
            &alpha,
            const_cast<std::complex<double>*>(G.data()),
            static_cast<int>(phys_dim),
            T.data.data() + l * phys_dim * right_dim,
            static_cast<int>(right_dim),
            &beta,
            new_data.data() + l * phys_dim * right_dim,
            static_cast<int>(right_dim)
        );
    }
    T.data = std::move(new_data);
}

static std::vector<int> route_qubits_from_gate(py::handle gate_obj) {
    auto gate = py::cast<py::tuple>(gate_obj);
    auto qubits = py::cast<py::tuple>(gate[2]);
    std::vector<int> out;
    out.reserve(py::len(qubits));
    for (py::handle q : qubits) {
        out.push_back(py::cast<int>(q));
    }
    return out;
}

static py::list int_vector_to_py_list(const std::vector<int>& values) {
    py::list out;
    for (int v : values) {
        out.append(v);
    }
    return out;
}

class PersistentRoutingState {
  public:
    PersistentRoutingState() = default;

    explicit PersistentRoutingState(int n_sites) {
        reset(n_sites);
    }

    void reset(int n_sites) {
        if (n_sites < 0) {
            throw std::runtime_error("PersistentRoutingState n_sites must be non-negative.");
        }
        n_sites_ = n_sites;
        physical_to_logical_.resize(static_cast<std::size_t>(n_sites_));
        logical_to_physical_.resize(static_cast<std::size_t>(n_sites_));
        std::iota(physical_to_logical_.begin(), physical_to_logical_.end(), 0);
        std::iota(logical_to_physical_.begin(), logical_to_physical_.end(), 0);
        has_layout_ = false;
    }

    void set_layout(py::list physical_to_logical) {
        const int n = static_cast<int>(py::len(physical_to_logical));
        if (n_sites_ == 0) {
            reset(n);
        } else if (n != n_sites_) {
            throw std::runtime_error("PersistentRoutingState layout length mismatch.");
        }

        physical_to_logical_.assign(static_cast<std::size_t>(n_sites_), 0);
        logical_to_physical_.assign(static_cast<std::size_t>(n_sites_), 0);
        std::vector<int> seen(static_cast<std::size_t>(n_sites_), 0);
        has_layout_ = false;
        for (int physical = 0; physical < n_sites_; ++physical) {
            const int logical = py::cast<int>(physical_to_logical[physical]);
            if (logical < 0 || logical >= n_sites_) {
                throw std::runtime_error("PersistentRoutingState invalid logical qubit.");
            }
            if (seen[static_cast<std::size_t>(logical)]++) {
                throw std::runtime_error("PersistentRoutingState layout is not a permutation.");
            }
            physical_to_logical_[static_cast<std::size_t>(physical)] = logical;
            logical_to_physical_[static_cast<std::size_t>(logical)] = physical;
            if (logical != physical) {
                has_layout_ = true;
            }
        }
    }

    py::list physical_to_logical() const {
        return int_vector_to_py_list(physical_to_logical_);
    }

    py::list logical_to_physical() const {
        return int_vector_to_py_list(logical_to_physical_);
    }

    bool has_layout() const {
        return has_layout_;
    }

    long long estimate_static_swaps(py::list gates) const {
        long long swaps = 0;
        for (py::handle gate_obj : gates) {
            const std::vector<int> qubits = route_qubits_from_gate(gate_obj);
            if (qubits.size() != 2) {
                continue;
            }
            const int span = std::abs(qubits[0] - qubits[1]);
            if (span > 1) {
                swaps += static_cast<long long>(2 * (span - 1));
            }
        }
        return swaps;
    }

    long long estimate_dynamic_swaps(py::list gates) const {
        require_sites();
        std::vector<int> label_positions(static_cast<std::size_t>(n_sites_));
        std::iota(label_positions.begin(), label_positions.end(), 0);
        long long swaps = 0;

        for (py::handle gate_obj : gates) {
            const std::vector<int> qubits = route_qubits_from_gate(gate_obj);
            if (qubits.size() != 2) {
                continue;
            }
            const int left_label = qubits[0];
            const int right_label = qubits[1];
            check_label(left_label);
            check_label(right_label);
            while (std::abs(label_positions[static_cast<std::size_t>(left_label)] -
                            label_positions[static_cast<std::size_t>(right_label)]) > 1) {
                const int left_pos = label_positions[static_cast<std::size_t>(left_label)];
                const int right_pos = label_positions[static_cast<std::size_t>(right_label)];
                const int swap_site = left_pos < right_pos ? left_pos : left_pos - 1;
                int other_label = -1;
                const int other_pos = left_pos < right_pos ? swap_site + 1 : swap_site;
                for (int label = 0; label < n_sites_; ++label) {
                    if (label_positions[static_cast<std::size_t>(label)] == other_pos) {
                        other_label = label;
                        break;
                    }
                }
                if (other_label < 0) {
                    throw std::runtime_error("PersistentRoutingState invalid dynamic state.");
                }
                label_positions[static_cast<std::size_t>(left_label)] =
                    left_pos < right_pos ? swap_site + 1 : swap_site;
                label_positions[static_cast<std::size_t>(other_label)] =
                    left_pos < right_pos ? swap_site : swap_site + 1;
                ++swaps;
            }
        }
        return swaps;
    }

    py::dict compile_dynamic(py::list gates, py::list rank_by_site_py, int lookahead) {
        require_sites();
        if (static_cast<int>(py::len(rank_by_site_py)) != n_sites_) {
            throw std::runtime_error("PersistentRoutingState rank_by_site length mismatch.");
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<int> rank_by_site(static_cast<std::size_t>(n_sites_), 0);
        for (int site = 0; site < n_sites_; ++site) {
            rank_by_site[static_cast<std::size_t>(site)] = py::cast<int>(rank_by_site_py[site]);
        }

        std::vector<std::vector<int>> gate_qubits;
        gate_qubits.reserve(py::len(gates));
        std::vector<std::pair<int, int>> future_twoq;
        for (py::handle gate_obj : gates) {
            gate_qubits.push_back(route_qubits_from_gate(gate_obj));
            const auto& qubits = gate_qubits.back();
            if (qubits.size() == 2) {
                check_label(qubits[0]);
                check_label(qubits[1]);
                future_twoq.emplace_back(qubits[0], qubits[1]);
            } else if (qubits.size() == 1) {
                check_label(qubits[0]);
            }
        }

        std::vector<int> base_physical_to_logical = physical_to_logical_;
        std::vector<int> label_at_site(static_cast<std::size_t>(n_sites_));
        std::vector<int> label_positions(static_cast<std::size_t>(n_sites_));
        std::iota(label_at_site.begin(), label_at_site.end(), 0);
        std::iota(label_positions.begin(), label_positions.end(), 0);

        py::list ops;
        long long routing_swaps = 0;
        long long lookahead_decisions = 0;
        long long lookahead_right_moves = 0;
        int twoq_index = 0;
        lookahead = std::max(1, lookahead);

        auto append_swap = [&](int site) {
            ops.append(py::make_tuple(-1, site, site + 1, 0, 1));
            ++routing_swaps;
            const int left_label = label_at_site[static_cast<std::size_t>(site)];
            const int right_label = label_at_site[static_cast<std::size_t>(site + 1)];
            std::swap(
                label_at_site[static_cast<std::size_t>(site)],
                label_at_site[static_cast<std::size_t>(site + 1)]);
            label_positions[static_cast<std::size_t>(left_label)] = site + 1;
            label_positions[static_cast<std::size_t>(right_label)] = site;
        };

        auto score_after_swap = [&](int swap_site, int current_twoq_index) {
            const int left_label = label_at_site[static_cast<std::size_t>(swap_site)];
            const int right_label = label_at_site[static_cast<std::size_t>(swap_site + 1)];
            std::vector<int> trial = label_positions;
            trial[static_cast<std::size_t>(left_label)] = swap_site + 1;
            trial[static_cast<std::size_t>(right_label)] = swap_site;
            double score = 0.0;
            const int stop = std::min(
                static_cast<int>(future_twoq.size()),
                current_twoq_index + lookahead);
            double weight = 1.0;
            for (int future_idx = current_twoq_index; future_idx < stop; ++future_idx) {
                const auto [a, b] = future_twoq[static_cast<std::size_t>(future_idx)];
                const int pa = trial[static_cast<std::size_t>(a)];
                const int pb = trial[static_cast<std::size_t>(b)];
                const int span = std::abs(pa - pb);
                if (span > 1) {
                    score += weight * static_cast<double>(span - 1);
                }
                score += weight * 2.0 *
                    static_cast<double>(std::abs(
                        rank_by_site[static_cast<std::size_t>(pa)] -
                        rank_by_site[static_cast<std::size_t>(pb)]));
                weight *= 0.75;
            }
            return score;
        };

        auto choose_dynamic_swap = [&](int left_label, int right_label) {
            const int left_pos = label_positions[static_cast<std::size_t>(left_label)];
            const int right_pos = label_positions[static_cast<std::size_t>(right_label)];
            const int left_move_site = left_pos < right_pos ? left_pos : left_pos - 1;
            const int right_move_site = left_pos < right_pos ? right_pos - 1 : right_pos;

            if (lookahead <= 1 || left_move_site == right_move_site) {
                return std::make_pair(left_move_site, false);
            }

            const double left_score = score_after_swap(left_move_site, twoq_index);
            const double right_score = score_after_swap(right_move_site, twoq_index);
            ++lookahead_decisions;
            if (right_score + 1e-12 < left_score) {
                ++lookahead_right_moves;
                return std::make_pair(right_move_site, true);
            }
            return std::make_pair(left_move_site, false);
        };

        for (std::size_t gate_idx = 0; gate_idx < gate_qubits.size(); ++gate_idx) {
            const auto& qubits = gate_qubits[gate_idx];
            if (qubits.size() == 1) {
                const int q = qubits[0];
                ops.append(py::make_tuple(
                    static_cast<int>(gate_idx),
                    label_positions[static_cast<std::size_t>(q)],
                    -1,
                    0,
                    0));
                continue;
            }
            if (qubits.size() != 2) {
                continue;
            }

            const int left_label = qubits[0];
            const int right_label = qubits[1];
            while (std::abs(label_positions[static_cast<std::size_t>(left_label)] -
                            label_positions[static_cast<std::size_t>(right_label)]) > 1) {
                const auto [swap_site, moved_right] =
                    choose_dynamic_swap(left_label, right_label);
                (void)moved_right;
                append_swap(swap_site);
            }

            const int pa = label_positions[static_cast<std::size_t>(left_label)];
            const int pb = label_positions[static_cast<std::size_t>(right_label)];
            if (pa <= pb) {
                ops.append(py::make_tuple(static_cast<int>(gate_idx), pa, pb, 0, 0));
            } else {
                ops.append(py::make_tuple(static_cast<int>(gate_idx), pb, pa, 1, 0));
            }
            ++twoq_index;
        }

        physical_to_logical_.assign(static_cast<std::size_t>(n_sites_), 0);
        logical_to_physical_.assign(static_cast<std::size_t>(n_sites_), 0);
        has_layout_ = false;
        for (int physical = 0; physical < n_sites_; ++physical) {
            const int start_label = label_at_site[static_cast<std::size_t>(physical)];
            const int logical = base_physical_to_logical[static_cast<std::size_t>(start_label)];
            physical_to_logical_[static_cast<std::size_t>(physical)] = logical;
            logical_to_physical_[static_cast<std::size_t>(logical)] = physical;
            if (logical != physical) {
                has_layout_ = true;
            }
        }

        ++programs_;
        emitted_ops_ += static_cast<long long>(py::len(ops));
        swaps_ += routing_swaps;
        lookahead_decisions_ += lookahead_decisions;
        lookahead_right_moves_ += lookahead_right_moves;
        t_compile_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();

        py::dict out;
        out["ops"] = ops;
        out["physical_to_logical"] = physical_to_logical();
        out["logical_to_physical"] = logical_to_physical();
        out["has_layout"] = has_layout_;
        out["routing_swaps"] = routing_swaps;
        out["emitted_ops"] = static_cast<long long>(py::len(ops));
        out["lookahead_decisions"] = lookahead_decisions;
        out["lookahead_right_moves"] = lookahead_right_moves;
        return out;
    }

    py::dict compile_dynamic_packed(py::list gates, py::list rank_by_site_py, int lookahead) {
        require_sites();
        if (static_cast<int>(py::len(rank_by_site_py)) != n_sites_) {
            throw std::runtime_error("PersistentRoutingState rank_by_site length mismatch.");
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<int> rank_by_site(static_cast<std::size_t>(n_sites_), 0);
        for (int site = 0; site < n_sites_; ++site) {
            rank_by_site[static_cast<std::size_t>(site)] = py::cast<int>(rank_by_site_py[site]);
        }

        std::vector<GateSpec> specs;
        specs.reserve(py::len(gates));
        for (py::handle gate_obj : gates) {
            const auto qubits = route_qubits_from_gate(gate_obj);
            GateSpec spec;
            if (qubits.size() == 2) {
                check_label(qubits[0]);
                check_label(qubits[1]);
                spec.q0 = qubits[0];
                spec.q1 = qubits[1];
            } else if (qubits.size() == 1) {
                check_label(qubits[0]);
                spec.q0 = qubits[0];
                spec.q1 = -1;
            } else {
                spec.q0 = 0;
                spec.q1 = -1;
            }
            specs.push_back(spec);
        }
        DynamicCompileResult compiled = compile_dynamic_gate_specs(
            n_sites_,
            specs,
            rank_by_site,
            lookahead,
            &physical_to_logical_);
        physical_to_logical_ = compiled.physical_to_logical;
        logical_to_physical_ = compiled.logical_to_physical;
        has_layout_ = compiled.has_layout;

        ++programs_;
        emitted_ops_ += static_cast<long long>(compiled.ops.size());
        swaps_ += compiled.routing_swaps;
        lookahead_decisions_ += compiled.lookahead_decisions;
        lookahead_right_moves_ += compiled.lookahead_right_moves;
        t_compile_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();

        std::vector<int> ops_source;
        std::vector<int> ops_i;
        std::vector<int> ops_j;
        std::vector<int> ops_reversed;
        std::vector<int> ops_kind;
        ops_source.reserve(compiled.ops.size());
        ops_i.reserve(compiled.ops.size());
        ops_j.reserve(compiled.ops.size());
        ops_reversed.reserve(compiled.ops.size());
        ops_kind.reserve(compiled.ops.size());
        for (const auto& op : compiled.ops) {
            ops_source.push_back(op.source);
            ops_i.push_back(op.i);
            ops_j.push_back(op.j);
            ops_reversed.push_back(op.reversed_axes);
            ops_kind.push_back(op.kind);
        }

        py::dict out;
        out["ops_source"] = py::array_t<int>(ops_source.size(), ops_source.data());
        out["ops_i"] = py::array_t<int>(ops_i.size(), ops_i.data());
        out["ops_j"] = py::array_t<int>(ops_j.size(), ops_j.data());
        out["ops_reversed"] = py::array_t<int>(ops_reversed.size(), ops_reversed.data());
        out["ops_kind"] = py::array_t<int>(ops_kind.size(), ops_kind.data());
        out["physical_to_logical"] = physical_to_logical();
        out["logical_to_physical"] = logical_to_physical();
        out["has_layout"] = has_layout_;
        out["routing_swaps"] = compiled.routing_swaps;
        out["emitted_ops"] = static_cast<long long>(compiled.ops.size());
        out["lookahead_decisions"] = compiled.lookahead_decisions;
        out["lookahead_right_moves"] = compiled.lookahead_right_moves;
        return out;
    }

    py::dict stats() const {
        py::dict d;
        d["programs"] = programs_;
        d["emitted_ops"] = emitted_ops_;
        d["swaps"] = swaps_;
        d["lookahead_decisions"] = lookahead_decisions_;
        d["lookahead_right_moves"] = lookahead_right_moves_;
        d["time_compile_s"] = t_compile_s_;
        d["n_sites"] = n_sites_;
        d["has_layout"] = has_layout_;
        return d;
    }

  private:
    void require_sites() const {
        if (n_sites_ <= 0) {
            throw std::runtime_error("PersistentRoutingState has no sites.");
        }
    }

    void check_label(int label) const {
        if (label < 0 || label >= n_sites_) {
            throw std::runtime_error("PersistentRoutingState label out of range.");
        }
    }

    int n_sites_ = 0;
    std::vector<int> physical_to_logical_;
    std::vector<int> logical_to_physical_;
    bool has_layout_ = false;
    long long programs_ = 0;
    long long emitted_ops_ = 0;
    long long swaps_ = 0;
    long long lookahead_decisions_ = 0;
    long long lookahead_right_moves_ = 0;
    double t_compile_s_ = 0.0;
};

MPI_Comm comm_from_fortran(int comm_f);

void check_mpi(int rc, const char *where);

void send_mps_tensor(
    MPI_Comm comm,
    int dest,
    int tag_shape,
    int tag_data,
    const MPSTensor& tensor
);

MPSTensor recv_mps_tensor(
    MPI_Comm comm,
    int source,
    int tag_shape,
    int tag_data
);

class PersistentMPSExecutor {
  public:
    PersistentMPSExecutor() = default;

    explicit PersistentMPSExecutor(py::list tensor_chain) {
        load(tensor_chain);
    }

    void load(py::list tensor_chain) {
        extract_chain_from_py(tensor_chain, chain_);
        program_gates_.clear();
        program_infos_.clear();
        stats_ = py::dict();
        applied_gates_ = 0;
        program_runs_ = 0;
        batch_runs_ = 0;
        boundary_runs_ = 0;
        boundary_left_calls_ = 0;
        boundary_right_calls_ = 0;
        t_program_s_ = 0.0;
        t_gate_s_ = 0.0;
        t_boundary_right_s_ = 0.0;
        t_extract_program_s_ = 0.0;
        t_segment_plan_s_ = 0.0;
        t_segment_localize_s_ = 0.0;
        t_gate_specs_s_ = 0.0;
        t_packed_ops_s_ = 0.0;
        t_build_program_s_ = 0.0;
        t_expectation_s_ = 0.0;
        expectation_calls_ = 0;
        expectation_terms_ = 0;
    }

    std::size_t num_sites() const {
        return chain_.size();
    }

    void load_program(py::list gate_matrices, py::list gate_sites, py::list gate_types) {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (py::len(gate_matrices) != py::len(gate_sites) ||
            py::len(gate_matrices) != py::len(gate_types)) {
            throw std::runtime_error("Gate matrices/sites/types length mismatch.");
        }
        program_gates_ = extract_gate_matrices_py(gate_matrices);
        program_infos_ = extract_gate_infos_py(gate_sites, gate_types);
        t_extract_program_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();
    }

    void load_compiled_route_program(py::list source_gate_matrices, py::list compiled_ops) {
        auto t0 = std::chrono::high_resolution_clock::now();
        const auto source_gates = extract_gate_matrices_py(source_gate_matrices);
        const auto ops = extract_compiled_route_ops_py(compiled_ops);
        load_compiled_route_program_from_ops(source_gates, ops);
        t_extract_program_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();
    }

    void load_compiled_route_gates_program(py::list gate_specs, py::dict packed_compiled) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto t_specs0 = std::chrono::high_resolution_clock::now();
        const auto specs = extract_gate_specs_py(gate_specs);
        t_gate_specs_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t_specs0).count();
        auto t_ops0 = std::chrono::high_resolution_clock::now();
        const auto ops = extract_compiled_route_ops_packed_py(packed_compiled);
        t_packed_ops_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t_ops0).count();
        auto t_build0 = std::chrono::high_resolution_clock::now();
        std::vector<std::vector<std::complex<double>>> source_gates;
        source_gates.reserve(specs.size());
        for (const auto& spec : specs) {
            source_gates.push_back(gate_matrix_from_spec(spec));
        }
        load_compiled_route_program_from_ops(source_gates, ops);
        t_build_program_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t_build0).count();
        t_extract_program_s_ +=
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();
    }

    void load_compiled_route_program_from_ops(
        const std::vector<std::vector<std::complex<double>>>& source_gates,
        const std::vector<CompiledRouteOp>& ops
    ) {

        program_gates_.clear();
        program_infos_.clear();
        program_gates_.reserve(ops.size());
        program_infos_.reserve(ops.size());

        static const std::vector<std::complex<double>> swap_gate = {
            {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
            {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
            {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
            {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
        };

        for (const auto& op : ops) {
            PersistentGateInfo info;
            info.i = op.i;
            info.j = op.j;
            if (op.kind == 1) {
                info.type = 3;
                program_gates_.push_back(swap_gate);
            } else {
                if (op.source < 0 ||
                    static_cast<std::size_t>(op.source) >= source_gates.size()) {
                    throw std::runtime_error(
                        "Compiled route op source index is out of range.");
                }
                if (op.j < 0) {
                    info.type = 0;
                    program_gates_.push_back(source_gates[static_cast<std::size_t>(op.source)]);
                } else {
                    info.type = 1;
                    const auto& gate = source_gates[static_cast<std::size_t>(op.source)];
                    if (op.reversed_axes) {
                        program_gates_.push_back(reverse_two_qubit_gate_axes(gate));
                    } else {
                        program_gates_.push_back(gate);
                    }
                }
            }
            program_infos_.push_back(info);
        }
    }

    void run_compiled_route_program(
        py::list source_gate_matrices,
        py::list compiled_ops,
        int comm_f,
        int rank,
        py::list rank_starts,
        py::list rank_ends,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm,
        int tag_seed
    ) {
        load_compiled_route_program(source_gate_matrices, compiled_ops);
        run_mpi_segmented_program(
            comm_f,
            rank,
            rank_starts,
            rank_ends,
            absorb,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            tag_seed);
    }

    void run_compiled_route_gates_program(
        py::list gate_specs,
        py::dict packed_compiled,
        int comm_f,
        int rank,
        py::list rank_starts,
        py::list rank_ends,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm,
        int tag_seed
    ) {
        load_compiled_route_gates_program(gate_specs, packed_compiled);
        run_mpi_segmented_program(
            comm_f,
            rank,
            rank_starts,
            rank_ends,
            absorb,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            tag_seed);
    }

    py::dict run_qft_dynamic_program(
        int n_sites,
        int comm_f,
        int rank,
        py::list rank_starts,
        py::list rank_ends,
        int lookahead,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm,
        int tag_seed
    ) {
        auto t0 = std::chrono::high_resolution_clock::now();
        const std::size_t nranks = py::len(rank_starts);
        if (nranks != py::len(rank_ends) || nranks == 0) {
            throw std::runtime_error("PersistentMPSExecutor invalid rank ranges.");
        }
        std::vector<int> starts(nranks), ends(nranks);
        int total_sites = 0;
        for (std::size_t r = 0; r < nranks; ++r) {
            starts[r] = py::cast<int>(rank_starts[r]);
            ends[r] = py::cast<int>(rank_ends[r]);
            total_sites = std::max(total_sites, ends[r]);
        }
        if (total_sites != n_sites) {
            throw std::runtime_error("QFT dynamic program n_sites/rank range mismatch.");
        }
        std::vector<int> rank_by_site(static_cast<std::size_t>(n_sites), 0);
        for (std::size_t r = 0; r < nranks; ++r) {
            for (int site = starts[r]; site < ends[r]; ++site) {
                rank_by_site[static_cast<std::size_t>(site)] = static_cast<int>(r);
            }
        }

        auto t_specs0 = std::chrono::high_resolution_clock::now();
        const auto specs = build_qft_gate_specs(n_sites);
        t_gate_specs_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_specs0).count();

        auto t_route0 = std::chrono::high_resolution_clock::now();
        const auto compiled = compile_dynamic_gate_specs(
            n_sites,
            specs,
            rank_by_site,
            lookahead);
        const double route_elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_route0).count();
        t_compile_dynamic_s_ += route_elapsed;

        auto t_build0 = std::chrono::high_resolution_clock::now();
        std::vector<std::vector<std::complex<double>>> source_gates;
        source_gates.reserve(specs.size());
        for (const auto& spec : specs) {
            source_gates.push_back(gate_matrix_from_spec(spec));
        }
        load_compiled_route_program_from_ops(source_gates, compiled.ops);
        t_build_program_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t_build0).count();
        t_extract_program_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();

        run_mpi_segmented_program(
            comm_f,
            rank,
            rank_starts,
            rank_ends,
            absorb,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            tag_seed);

        py::dict out;
        out["emitted_ops"] = static_cast<long long>(compiled.ops.size());
        out["source_gates"] = static_cast<long long>(specs.size());
        out["routing_swaps"] = compiled.routing_swaps;
        out["lookahead_decisions"] = compiled.lookahead_decisions;
        out["lookahead_right_moves"] = compiled.lookahead_right_moves;
        out["physical_to_logical"] = int_vector_to_py_list(compiled.physical_to_logical);
        out["logical_to_physical"] = int_vector_to_py_list(compiled.logical_to_physical);
        out["has_layout"] = compiled.has_layout;
        out["time_route_s"] = route_elapsed;
        return out;
    }

    void apply_gates(
        py::list gate_matrices,
        py::list gate_sites,
        py::list gate_types,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm
    ) {
        load_program(gate_matrices, gate_sites, gate_types);
        run_program(absorb, cutoff, cutoff_mode, max_bond, renorm);
    }

    void run_program_slice(
        std::size_t start,
        std::size_t end,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm
    ) {
        if (end < start || end > program_infos_.size()) {
            throw std::runtime_error("PersistentMPSExecutor invalid program slice.");
        }
        if (chain_.empty() && end > start) {
            throw std::runtime_error("PersistentMPSExecutor has no tensor chain.");
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        long long single_count = 0;
        long long adj_count = 0;
        long long swap_count = 0;
        long long long_count = 0;
        std::size_t local_max_tensor_size = 0;

        {
            py::gil_scoped_release release;
            ensure_mkl_loaded();

            auto validate_two_site = [&](const PersistentGateInfo& gi, const char* what) {
                if (gi.i < 0 || gi.j < 0 ||
                    static_cast<std::size_t>(gi.i) >= chain_.size() ||
                    static_cast<std::size_t>(gi.j) >= chain_.size()) {
                    throw std::runtime_error(std::string(what) + " gate site is out of range.");
                }
            };

            auto apply_one = [&](std::size_t idx) {
                const auto& gi = program_infos_[idx];
                const auto& G = program_gates_[idx];
                if (gi.type == 0) {
                    if (gi.i < 0 || static_cast<std::size_t>(gi.i) >= chain_.size()) {
                        throw std::runtime_error("Single-qubit gate site is out of range.");
                    }
                    apply_single_gate_core(chain_[static_cast<std::size_t>(gi.i)], G, gi.i);
                    ++single_count;
                } else if (gi.type == 1) {
                    validate_two_site(gi, "Adjacent");
                    adjacent_gate_split_core(
                        chain_[static_cast<std::size_t>(gi.i)],
                        chain_[static_cast<std::size_t>(gi.j)],
                        G.data(),
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm,
                        nullptr
                    );
                    ++adj_count;
                } else if (gi.type == 3) {
                    validate_two_site(gi, "SWAP");
                    adjacent_swap_mps_core(
                        chain_[static_cast<std::size_t>(gi.i)],
                        chain_[static_cast<std::size_t>(gi.j)],
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm
                    );
                    ++swap_count;
                } else {
                    validate_two_site(gi, "Long-range");
                    apply_long_range_gate_on_chain(
                        chain_,
                        static_cast<int>(chain_.size()),
                        G,
                        gi.i,
                        gi.j,
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm
                    );
                    ++long_count;
                }
            };

            for (std::size_t idx = start; idx < end; ++idx) {
                auto tg0 = std::chrono::high_resolution_clock::now();
                apply_one(idx);
                t_gate_s_ += std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - tg0).count();
            }

            for (const auto& tensor : chain_) {
                local_max_tensor_size = std::max(local_max_tensor_size, tensor.data.size());
            }
        }

        const double elapsed =
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();
        t_program_s_ += elapsed;
        ++program_runs_;
        const long long total = single_count + adj_count + swap_count + long_count;
        applied_gates_ += total;
        single_gates_ += single_count;
        adj_gates_ += adj_count;
        swap_gates_ += swap_count;
        long_range_gates_ += long_count;
        max_tensor_size_ = std::max(max_tensor_size_, local_max_tensor_size);
        last_program_gates_ = total;
        last_program_s_ = elapsed;
    }

    void run_mpi_segmented_program(
        int comm_f,
        int rank,
        py::list rank_starts_py,
        py::list rank_ends_py,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm,
        int tag_seed
    ) {
        const std::size_t nranks = py::len(rank_starts_py);
        if (nranks != py::len(rank_ends_py) || nranks == 0) {
            throw std::runtime_error("PersistentMPSExecutor invalid rank ranges.");
        }
        std::vector<int> starts(nranks), ends(nranks);
        for (std::size_t r = 0; r < nranks; ++r) {
            starts[r] = py::cast<int>(rank_starts_py[r]);
            ends[r] = py::cast<int>(rank_ends_py[r]);
        }
        if (rank < 0 || static_cast<std::size_t>(rank) >= nranks) {
            throw std::runtime_error("PersistentMPSExecutor invalid MPI rank.");
        }
        const int my_start = starts[static_cast<std::size_t>(rank)];
        MPI_Comm comm = comm_from_fortran(comm_f);

        int n_sites_total = 0;
        for (std::size_t r = 0; r < nranks; ++r) {
            n_sites_total = std::max(n_sites_total, ends[r]);
        }
        std::vector<int> site_to_rank(static_cast<std::size_t>(n_sites_total), -1);
        for (std::size_t r = 0; r < nranks; ++r) {
            for (int site = starts[r]; site < ends[r]; ++site) {
                site_to_rank[static_cast<std::size_t>(site)] = static_cast<int>(r);
            }
        }

        auto site_rank = [&](int site) {
            if (site < 0 || site >= n_sites_total) {
                throw std::runtime_error("PersistentMPSExecutor program site out of range.");
            }
            const int r = site_to_rank[static_cast<std::size_t>(site)];
            if (r < 0) {
                throw std::runtime_error("PersistentMPSExecutor program site out of range.");
            }
            return r;
        };

        auto owner_for = [&](const PersistentGateInfo& gi) {
            if (gi.j < 0) {
                return site_rank(gi.i);
            }
            const int lo_rank = site_rank(std::min(gi.i, gi.j));
            const int hi_rank = site_rank(std::max(gi.i, gi.j));
            return lo_rank == hi_rank ? lo_rank : -1;
        };

        auto localize = [&](PersistentGateInfo gi) {
            gi.i -= my_start;
            if (gi.j >= 0) {
                gi.j -= my_start;
            }
            return gi;
        };

        std::size_t idx = 0;
        while (idx < program_infos_.size()) {
            const int owner = owner_for(program_infos_[idx]);
            if (owner >= 0) {
                const std::size_t start_idx = idx;
                ++idx;
                auto t_plan0 = std::chrono::high_resolution_clock::now();
                while (idx < program_infos_.size() && owner_for(program_infos_[idx]) == owner) {
                    ++idx;
                }
                t_segment_plan_s_ += std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t_plan0).count();
                if (owner == rank) {
                    auto t_localize0 = std::chrono::high_resolution_clock::now();
                    std::vector<PersistentGateInfo> saved;
                    saved.reserve(idx - start_idx);
                    for (std::size_t pos = start_idx; pos < idx; ++pos) {
                        saved.push_back(program_infos_[pos]);
                        program_infos_[pos] = localize(program_infos_[pos]);
                    }
                    t_segment_localize_s_ += std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - t_localize0).count();
                    run_program_slice(
                        start_idx,
                        idx,
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm);
                    t_localize0 = std::chrono::high_resolution_clock::now();
                    for (std::size_t off = 0; off < saved.size(); ++off) {
                        program_infos_[start_idx + off] = saved[off];
                    }
                    t_segment_localize_s_ += std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - t_localize0).count();
                }
                continue;
            }

            const auto& gi = program_infos_[idx];
            if (gi.j < 0 || std::abs(gi.i - gi.j) != 1) {
                throw std::runtime_error(
                    "PersistentMPSExecutor MPI segmented boundary gate must be adjacent.");
            }
            const int lo = std::min(gi.i, gi.j);
            const int hi = std::max(gi.i, gi.j);
            const int left_rank = site_rank(lo);
            const int right_rank = site_rank(hi);
            const int tag_base = tag_seed + static_cast<int>((idx % 2048) * 4);
            const std::size_t boundary_start = idx;
            ++idx;
            while (idx < program_infos_.size()) {
                const auto& next = program_infos_[idx];
                if (owner_for(next) >= 0 || next.j < 0 ||
                    std::abs(next.i - next.j) != 1 ||
                    std::min(next.i, next.j) != lo ||
                    std::max(next.i, next.j) != hi) {
                    break;
                }
                ++idx;
            }
            const std::size_t boundary_end = idx;
            const long long boundary_len =
                static_cast<long long>(boundary_end - boundary_start);

            if (rank == left_rank) {
                const std::size_t local_site = static_cast<std::size_t>(lo - my_start);
                if (local_site >= chain_.size()) {
                    throw std::runtime_error("PersistentMPSExecutor left boundary site out of range.");
                }
                {
                    py::gil_scoped_release release;
                    send_mps_tensor(comm, right_rank, tag_base, tag_base + 1, chain_[local_site]);
                    chain_[local_site] = recv_mps_tensor(
                        comm,
                        right_rank,
                        tag_base + 2,
                        tag_base + 3);
                }
                ++boundary_runs_;
                boundary_left_calls_ += boundary_len;
                max_tensor_size_ = std::max(max_tensor_size_, chain_[local_site].data.size());
            } else if (rank == right_rank) {
                const std::size_t local_site = static_cast<std::size_t>(hi - my_start);
                if (local_site >= chain_.size()) {
                    throw std::runtime_error("PersistentMPSExecutor right boundary site out of range.");
                }
                auto t0 = std::chrono::high_resolution_clock::now();
                {
                    py::gil_scoped_release release;
                    MPSTensor left = recv_mps_tensor(comm, left_rank, tag_base, tag_base + 1);
                    for (std::size_t pos = boundary_start; pos < boundary_end; ++pos) {
                        adjacent_gate_split_core(
                            left,
                            chain_[local_site],
                            program_gates_[pos].data(),
                            absorb,
                            cutoff,
                            cutoff_mode,
                            max_bond,
                            renorm,
                            nullptr
                        );
                    }
                    send_mps_tensor(comm, left_rank, tag_base + 2, tag_base + 3, left);
                    max_tensor_size_ = std::max(max_tensor_size_, left.data.size());
                }
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t0).count();
                t_boundary_right_s_ += elapsed;
                ++boundary_runs_;
                boundary_right_calls_ += boundary_len;
                max_tensor_size_ = std::max(max_tensor_size_, chain_[local_site].data.size());
            }
        }
    }

    void run_program(
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm
    ) {
        if (program_gates_.size() != program_infos_.size()) {
            throw std::runtime_error("No valid persistent gate program loaded.");
        }
        if (chain_.empty() && !program_gates_.empty()) {
            throw std::runtime_error("PersistentMPSExecutor has no tensor chain.");
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        long long single_count = 0;
        long long adj_count = 0;
        long long swap_count = 0;
        long long long_count = 0;
        std::size_t local_max_tensor_size = 0;

        {
            py::gil_scoped_release release;
            ensure_mkl_loaded();
            std::size_t g = 0;

            auto validate_two_site = [&](const PersistentGateInfo& gi, const char* what) {
                if (gi.i < 0 || gi.j < 0 ||
                    static_cast<std::size_t>(gi.i) >= chain_.size() ||
                    static_cast<std::size_t>(gi.j) >= chain_.size()) {
                    throw std::runtime_error(std::string(what) + " gate site is out of range.");
                }
            };

            auto apply_one = [&](std::size_t idx) {
                const auto& gi = program_infos_[idx];
                const auto& G = program_gates_[idx];
                if (gi.type == 0) {
                    if (gi.i < 0 || static_cast<std::size_t>(gi.i) >= chain_.size()) {
                        throw std::runtime_error("Single-qubit gate site is out of range.");
                    }
                    apply_single_gate_core(chain_[static_cast<std::size_t>(gi.i)], G, gi.i);
                } else if (gi.type == 1) {
                    validate_two_site(gi, "Adjacent");
                    adjacent_gate_split_core(
                        chain_[static_cast<std::size_t>(gi.i)],
                        chain_[static_cast<std::size_t>(gi.j)],
                        G.data(),
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm,
                        nullptr
                    );
                } else if (gi.type == 3) {
                    validate_two_site(gi, "SWAP");
                    adjacent_swap_mps_core(
                        chain_[static_cast<std::size_t>(gi.i)],
                        chain_[static_cast<std::size_t>(gi.j)],
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm
                    );
                } else {
                    validate_two_site(gi, "Long-range");
                    apply_long_range_gate_on_chain(
                        chain_,
                        static_cast<int>(chain_.size()),
                        G,
                        gi.i,
                        gi.j,
                        absorb,
                        cutoff,
                        cutoff_mode,
                        max_bond,
                        renorm
                    );
                }
            };

            while (g < program_infos_.size()) {
                const auto& gi = program_infos_[g];
                if (gi.type != 1 || g + 1 >= program_infos_.size() ||
                    program_infos_[g + 1].type != 1) {
                    auto tg0 = std::chrono::high_resolution_clock::now();
                    apply_one(g);
                    if (gi.type == 0) {
                        ++single_count;
                    } else if (gi.type == 1) {
                        ++adj_count;
                    } else if (gi.type == 3) {
                        ++swap_count;
                    } else {
                        ++long_count;
                    }
                    t_gate_s_ += std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - tg0).count();
                    ++g;
                    continue;
                }

                const std::size_t batch_start = g;
                std::size_t batch_end = g;
                while (batch_end < program_infos_.size() &&
                       program_infos_[batch_end].type == 1) {
                    validate_two_site(program_infos_[batch_end], "Adjacent");
                    ++batch_end;
                }
                const std::size_t batch_size = batch_end - batch_start;

                bool all_independent = true;
                if (batch_size > 1) {
                    for (std::size_t a = batch_start; a < batch_end && all_independent; ++a) {
                        for (std::size_t b = a + 1; b < batch_end && all_independent; ++b) {
                            const auto& ga = program_infos_[a];
                            const auto& gb = program_infos_[b];
                            if (ga.i == gb.i || ga.i == gb.j || ga.j == gb.i || ga.j == gb.j) {
                                all_independent = false;
                            }
                        }
                    }
                }

                local_max_tensor_size = 0;
                for (const auto& tensor : chain_) {
                    local_max_tensor_size = std::max(local_max_tensor_size, tensor.data.size());
                }

                static const bool force_sequential = []() {
                    const char* v = std::getenv("QUIMB_USE_TENSOR_CXX_RUN_MPS_ALL_SEQ");
                    return v && v[0] == '1';
                }();
                static const bool force_parallel = []() {
                    const char* v = std::getenv("QUIMB_USE_TENSOR_CXX_RUN_MPS_ALL_PAR");
                    return v && v[0] == '1';
                }();
                const bool can_use_mkl_here = g_mkl.loaded && g_mkl.enabled;
                bool use_sequential;
                if (force_sequential) {
                    use_sequential = true;
                } else if (force_parallel) {
                    use_sequential = false;
                } else if (local_max_tensor_size > 500000) {
                    use_sequential = !can_use_mkl_here;
                } else if (local_max_tensor_size < 100000) {
                    use_sequential = true;
                } else {
                    use_sequential = false;
                }

                auto t_batch0 = std::chrono::high_resolution_clock::now();
                if (!use_sequential && all_independent && batch_size > 1) {
                    std::vector<std::size_t> order(batch_size);
                    std::iota(order.begin(), order.end(), 0);
                    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                        const auto& ga = program_infos_[batch_start + a];
                        const auto& gb = program_infos_[batch_start + b];
                        const std::size_t cost_a =
                            chain_[static_cast<std::size_t>(ga.i)].data.size() *
                            chain_[static_cast<std::size_t>(ga.j)].data.size();
                        const std::size_t cost_b =
                            chain_[static_cast<std::size_t>(gb.i)].data.size() *
                            chain_[static_cast<std::size_t>(gb.j)].data.size();
                        return cost_a > cost_b;
                    });

                    const bool use_mkl_for_this_batch =
                        can_use_mkl_here && local_max_tensor_size > 500000;
                    if (use_mkl_for_this_batch) {
                        const int mkl_t = std::min(g_mkl.num_threads, omp_get_num_procs());
                        std::vector<std::size_t> large_idx;
                        std::vector<std::size_t> small_idx;
                        for (std::size_t idx = 0; idx < batch_size; ++idx) {
                            const std::size_t off = batch_start + order[idx];
                            const auto& bgi = program_infos_[off];
                            const std::size_t tsz =
                                chain_[static_cast<std::size_t>(bgi.i)].data.size() *
                                chain_[static_cast<std::size_t>(bgi.j)].data.size();
                            if (tsz > 500000) {
                                large_idx.push_back(idx);
                            } else {
                                small_idx.push_back(idx);
                            }
                        }
                        if (!large_idx.empty()) {
                            g_mkl.set_num_threads(mkl_t);
                            for (std::size_t li : large_idx) {
                                const std::size_t off = batch_start + order[li];
                                const auto& bgi = program_infos_[off];
                                adjacent_gate_split_core(
                                    chain_[static_cast<std::size_t>(bgi.i)],
                                    chain_[static_cast<std::size_t>(bgi.j)],
                                    program_gates_[off].data(),
                                    absorb,
                                    cutoff,
                                    cutoff_mode,
                                    max_bond,
                                    renorm,
                                    nullptr,
                                    true
                                );
                            }
                        }
                        if (!small_idx.empty()) {
                            #if USE_BLIS_MT
                            int saved_bt = bli_thread_get_num_threads();
                            bli_thread_set_num_threads(1);
                            #endif
                            #pragma omp parallel for schedule(dynamic, 1)
                            for (std::size_t si = 0; si < small_idx.size(); ++si) {
                                const std::size_t off = batch_start + order[small_idx[si]];
                                const auto& bgi = program_infos_[off];
                                adjacent_gate_split_core(
                                    chain_[static_cast<std::size_t>(bgi.i)],
                                    chain_[static_cast<std::size_t>(bgi.j)],
                                    program_gates_[off].data(),
                                    absorb,
                                    cutoff,
                                    cutoff_mode,
                                    max_bond,
                                    renorm,
                                    nullptr,
                                    false
                                );
                            }
                            #if USE_BLIS_MT
                            bli_thread_set_num_threads(saved_bt);
                            #endif
                        }
                    } else {
                        int saved_blas_threads = 1;
                        #if USE_MKL_THREADS
                        saved_blas_threads = MKL_Get_Max_Threads();
                        MKL_Set_Num_Threads(1);
                        #endif
                        #if USE_BLIS_MT
                        saved_blas_threads = bli_thread_get_num_threads();
                        bli_thread_set_num_threads(1);
                        #endif
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (std::size_t idx = 0; idx < batch_size; ++idx) {
                            const std::size_t off = batch_start + order[idx];
                            const auto& bgi = program_infos_[off];
                            adjacent_gate_split_core(
                                chain_[static_cast<std::size_t>(bgi.i)],
                                chain_[static_cast<std::size_t>(bgi.j)],
                                program_gates_[off].data(),
                                absorb,
                                cutoff,
                                cutoff_mode,
                                max_bond,
                                renorm,
                                nullptr
                            );
                        }
                        #if USE_MKL_THREADS
                        MKL_Set_Num_Threads(saved_blas_threads);
                        #endif
                        #if USE_BLIS_MT
                        bli_thread_set_num_threads(saved_blas_threads);
                        #endif
                    }
                } else {
                    for (std::size_t off = batch_start; off < batch_end; ++off) {
                        const auto& bgi = program_infos_[off];
                        adjacent_gate_split_core(
                            chain_[static_cast<std::size_t>(bgi.i)],
                            chain_[static_cast<std::size_t>(bgi.j)],
                            program_gates_[off].data(),
                            absorb,
                            cutoff,
                            cutoff_mode,
                            max_bond,
                            renorm,
                            nullptr
                        );
                    }
                }
                t_gate_s_ += std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t_batch0).count();
                adj_count += static_cast<long long>(batch_size);
                ++batch_runs_;
                g = batch_end;
            }

            for (const auto& tensor : chain_) {
                local_max_tensor_size = std::max(local_max_tensor_size, tensor.data.size());
            }
        }

        const double elapsed =
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t0).count();
        t_program_s_ += elapsed;
        ++program_runs_;
        const long long total = single_count + adj_count + swap_count + long_count;
        applied_gates_ += total;
        single_gates_ += single_count;
        adj_gates_ += adj_count;
        swap_gates_ += swap_count;
        long_range_gates_ += long_count;
        max_tensor_size_ = std::max(max_tensor_size_, local_max_tensor_size);
        last_program_gates_ = total;
        last_program_s_ = elapsed;
    }

    py::array_t<std::complex<double>> apply_boundary_right(
        py::array left_tensor,
        std::size_t local_site,
        py::array gate_matrix,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm
    ) {
        if (local_site >= chain_.size()) {
            throw std::runtime_error(
                "PersistentMPSExecutor boundary local site out of range.");
        }

        MPSTensor left = tensor_from_py_array(left_tensor);
        std::vector<std::complex<double>> gate = complex_vector_from_py_array(gate_matrix);
        auto t0 = std::chrono::high_resolution_clock::now();
        {
            py::gil_scoped_release release;
            adjacent_gate_split_core(
                left,
                chain_[local_site],
                gate.data(),
                absorb,
                cutoff,
                cutoff_mode,
                max_bond,
                renorm,
                nullptr
            );
        }

        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();
        t_boundary_right_s_ += elapsed;
        ++boundary_right_calls_;
        max_tensor_size_ = std::max(max_tensor_size_, left.data.size());
        max_tensor_size_ = std::max(max_tensor_size_, chain_[local_site].data.size());
        return tensor_to_py_array(left);
    }

    void mpi_boundary_left_exchange(
        int comm_f,
        int right_rank,
        std::size_t local_site,
        int tag_base
    );

    void mpi_boundary_right_apply(
        int comm_f,
        int left_rank,
        std::size_t local_site,
        py::array gate_matrix,
        int absorb,
        double cutoff,
        int cutoff_mode,
        int max_bond,
        int renorm,
        int tag_base
    );

    py::array_t<std::complex<double>> get_tensor(std::size_t site) const {
        if (site >= chain_.size()) {
            throw std::runtime_error("PersistentMPSExecutor get_tensor site out of range.");
        }
        return tensor_to_py_array(chain_[site]);
    }

    void set_tensor(std::size_t site, py::array tensor) {
        if (site >= chain_.size()) {
            throw std::runtime_error("PersistentMPSExecutor set_tensor site out of range.");
        }
        chain_[site] = tensor_from_py_array(tensor);
    }

    py::list to_list() const {
        return write_chain_to_py(chain_);
    }

    int max_bond_dim() const {
        int max_bond = 1;
        for (const auto& tensor : chain_) {
            if (tensor.shape.size() == 3) {
                max_bond = std::max(max_bond, static_cast<int>(tensor.shape[0]));
                max_bond = std::max(max_bond, static_cast<int>(tensor.shape[2]));
            } else if (tensor.shape.size() == 2) {
                max_bond = std::max(max_bond, static_cast<int>(tensor.shape[0]));
                max_bond = std::max(max_bond, static_cast<int>(tensor.shape[1]));
            }
        }
        return max_bond;
    }

    static std::size_t square_dim_from_size(std::size_t size) {
        const auto dim = static_cast<std::size_t>(
            std::llround(std::sqrt(static_cast<double>(size))));
        if (dim * dim != size) {
            throw std::runtime_error("Expectation environment is not square.");
        }
        return dim;
    }

    std::vector<cdouble> contract_site_transfer_matrix(
        const MPSTensor& T,
        const std::vector<cdouble>& env,
        std::size_t env_dim,
        int global_site,
        int n_sites_total,
        int op
    ) const {
        if (op < 0 || op > 3) {
            throw std::runtime_error("Unsupported Pauli op type.");
        }
        std::size_t left_dim = 1, phys_dim = 2, right_dim = 1;
        mps_tensor_dims3(T, global_site, n_sites_total, left_dim, phys_dim, right_dim);
        if (env_dim != left_dim || env.size() != left_dim * left_dim) {
            throw std::runtime_error("Expectation environment does not match MPS bond dimension.");
        }

        std::vector<cdouble> next(right_dim * right_dim, {0.0, 0.0});
        for (std::size_t i = 0; i < right_dim; ++i) {
            for (std::size_t j = 0; j < right_dim; ++j) {
                cdouble acc = {0.0, 0.0};
                for (std::size_t a = 0; a < left_dim; ++a) {
                    for (std::size_t b = 0; b < left_dim; ++b) {
                        const cdouble e = env[a * left_dim + b];
                        if (e == cdouble(0.0, 0.0)) {
                            continue;
                        }
                        const cdouble a0 = mps_tensor_at3(T, global_site, n_sites_total, a, 0, i);
                        const cdouble a1 = mps_tensor_at3(T, global_site, n_sites_total, a, 1, i);
                        const cdouble b0 = mps_tensor_at3(T, global_site, n_sites_total, b, 0, j);
                        const cdouble b1 = mps_tensor_at3(T, global_site, n_sites_total, b, 1, j);
                        if (op == 0) {
                            acc += e * (std::conj(a0) * b0 + std::conj(a1) * b1);
                        } else if (op == 1) {
                            acc += e * (std::conj(a0) * b1 + std::conj(a1) * b0);
                        } else if (op == 2) {
                            acc += e * (cdouble(0.0, -1.0) * std::conj(a0) * b1
                                + cdouble(0.0, 1.0) * std::conj(a1) * b0);
                        } else {
                            acc += e * (std::conj(a0) * b0 - std::conj(a1) * b1);
                        }
                    }
                }
                next[i * right_dim + j] = acc;
            }
        }
        return next;
    }

    std::vector<cdouble> contract_site_suffix_matrix(
        const MPSTensor& T,
        const std::vector<cdouble>& right_env,
        std::size_t right_env_dim,
        int global_site,
        int n_sites_total
    ) const {
        std::size_t left_dim = 1, phys_dim = 2, right_dim = 1;
        mps_tensor_dims3(T, global_site, n_sites_total, left_dim, phys_dim, right_dim);
        if (right_env_dim != right_dim || right_env.size() != right_dim * right_dim) {
            throw std::runtime_error("Expectation suffix environment does not match MPS bond dimension.");
        }

        std::vector<cdouble> prev(left_dim * left_dim, {0.0, 0.0});
        for (std::size_t a = 0; a < left_dim; ++a) {
            for (std::size_t b = 0; b < left_dim; ++b) {
                cdouble acc = {0.0, 0.0};
                for (std::size_t i = 0; i < right_dim; ++i) {
                    for (std::size_t j = 0; j < right_dim; ++j) {
                        const cdouble r = right_env[i * right_dim + j];
                        if (r == cdouble(0.0, 0.0)) {
                            continue;
                        }
                        const cdouble a0 = mps_tensor_at3(T, global_site, n_sites_total, a, 0, i);
                        const cdouble a1 = mps_tensor_at3(T, global_site, n_sites_total, a, 1, i);
                        const cdouble b0 = mps_tensor_at3(T, global_site, n_sites_total, b, 0, j);
                        const cdouble b1 = mps_tensor_at3(T, global_site, n_sites_total, b, 1, j);
                        acc += (std::conj(a0) * b0 + std::conj(a1) * b1) * r;
                    }
                }
                prev[a * left_dim + b] = acc;
            }
        }
        return prev;
    }

    cdouble contract_site_operator_scalar(
        const MPSTensor& T,
        const std::vector<cdouble>& left_env,
        std::size_t left_env_dim,
        const std::vector<cdouble>& right_env,
        std::size_t right_env_dim,
        int global_site,
        int n_sites_total,
        int op
    ) const {
        if (op < 0 || op > 3) {
            throw std::runtime_error("Unsupported Pauli op type.");
        }
        std::size_t left_dim = 1, phys_dim = 2, right_dim = 1;
        mps_tensor_dims3(T, global_site, n_sites_total, left_dim, phys_dim, right_dim);
        if (
            left_env_dim != left_dim ||
            right_env_dim != right_dim ||
            left_env.size() != left_dim * left_dim ||
            right_env.size() != right_dim * right_dim
        ) {
            throw std::runtime_error("Expectation local environments do not match MPS bond dimensions.");
        }

        cdouble acc = {0.0, 0.0};
        for (std::size_t a = 0; a < left_dim; ++a) {
            for (std::size_t b = 0; b < left_dim; ++b) {
                const cdouble l = left_env[a * left_dim + b];
                if (l == cdouble(0.0, 0.0)) {
                    continue;
                }
                for (std::size_t i = 0; i < right_dim; ++i) {
                    for (std::size_t j = 0; j < right_dim; ++j) {
                        const cdouble r = right_env[i * right_dim + j];
                        if (r == cdouble(0.0, 0.0)) {
                            continue;
                        }
                        const cdouble a0 = mps_tensor_at3(T, global_site, n_sites_total, a, 0, i);
                        const cdouble a1 = mps_tensor_at3(T, global_site, n_sites_total, a, 1, i);
                        const cdouble b0 = mps_tensor_at3(T, global_site, n_sites_total, b, 0, j);
                        const cdouble b1 = mps_tensor_at3(T, global_site, n_sites_total, b, 1, j);
                        if (op == 0) {
                            acc += l * (std::conj(a0) * b0 + std::conj(a1) * b1) * r;
                        } else if (op == 1) {
                            acc += l * (std::conj(a0) * b1 + std::conj(a1) * b0) * r;
                        } else if (op == 2) {
                            acc += l * (
                                cdouble(0.0, -1.0) * std::conj(a0) * b1
                                + cdouble(0.0, 1.0) * std::conj(a1) * b0) * r;
                        } else {
                            acc += l * (std::conj(a0) * b0 - std::conj(a1) * b1) * r;
                        }
                    }
                }
            }
        }
        return acc;
    }

    std::vector<cdouble> contract_local_transfer_matrix(
        const std::vector<int>& op_types,
        const std::vector<int>& op_sites,
        const std::vector<cdouble>& env_in,
        std::size_t env_dim,
        int global_start,
        int n_sites_total
    ) const {
        std::vector<cdouble> env = env_in;
        for (std::size_t local_idx = 0; local_idx < chain_.size(); ++local_idx) {
            const int global_site = global_start + static_cast<int>(local_idx);
            int op = 0;
            for (std::size_t k = 0; k < op_sites.size(); ++k) {
                if (op_sites[k] == global_site) {
                    op = op_types[k];
                    break;
                }
            }
            env = contract_site_transfer_matrix(
                chain_[local_idx], env, env_dim, global_site, n_sites_total, op);
            env_dim = square_dim_from_size(env.size());
        }
        return env;
    }

    std::vector<cdouble> contract_local_suffix_matrix(
        const std::vector<cdouble>& right_env_in,
        std::size_t right_env_dim,
        int global_start,
        int n_sites_total
    ) const {
        std::vector<cdouble> env = right_env_in;
        for (std::size_t local_idx = chain_.size(); local_idx-- > 0;) {
            const int global_site = global_start + static_cast<int>(local_idx);
            env = contract_site_suffix_matrix(
                chain_[local_idx], env, right_env_dim, global_site, n_sites_total);
            right_env_dim = square_dim_from_size(env.size());
        }
        return env;
    }

    double expectation_single_site_pauli_sum(
        int comm_f,
        int rank,
        int global_start,
        int n_sites_total,
        const std::vector<int>& op_types,
        const std::vector<int>& op_sites,
        const std::vector<double>& coeffs,
        int tag_seed
    ) {
        if (op_types.size() != op_sites.size() || op_types.size() != coeffs.size()) {
            throw std::runtime_error("Expectation op arrays length mismatch.");
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        MPI_Comm comm = comm_from_fortran(comm_f);
        int comm_rank = 0;
        int size = 1;
        check_mpi(MPI_Comm_rank(comm, &comm_rank), "MPI_Comm_rank");
        check_mpi(MPI_Comm_size(comm, &size), "MPI_Comm_size");
        double local_sum = 0.0;
        double total_sum = 0.0;

        {
            py::gil_scoped_release release;
            auto bcast_env = [&](std::vector<cdouble>& env, std::size_t& dim, int root, const char *where) {
                int dim_i = static_cast<int>(dim);
                check_mpi(MPI_Bcast(&dim_i, 1, MPI_INT, root, comm), where);
                dim = static_cast<std::size_t>(dim_i);
                env.resize(dim * dim);
                if (env.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
                    throw std::runtime_error("Expectation MPI payload too large.");
                }
                check_mpi(
                    MPI_Bcast(
                        reinterpret_cast<double*>(env.data()),
                        static_cast<int>(2 * env.size()),
                        MPI_DOUBLE,
                        root,
                        comm),
                    where);
            };

            std::vector<cdouble> env = {{1.0, 0.0}};
            std::size_t env_dim = 1;
            std::vector<cdouble> rank_left_env;
            std::size_t rank_left_dim = 0;
            for (int r = 0; r < size; ++r) {
                if (r == comm_rank) {
                    rank_left_env = env;
                    rank_left_dim = env_dim;
                    env = contract_local_transfer_matrix({}, {}, env, env_dim, global_start, n_sites_total);
                    env_dim = square_dim_from_size(env.size());
                }
                bcast_env(env, env_dim, r, "MPI_Bcast(expectation_forward)");
            }
            if (env.size() != 1) {
                throw std::runtime_error("C++ expectation norm did not reduce to scalar.");
            }
            const cdouble norm = env[0];
            if (std::abs(norm) == 0.0) {
                throw std::runtime_error("cannot normalize C++ MPI MPS expectation");
            }

            env = {{1.0, 0.0}};
            env_dim = 1;
            std::vector<cdouble> rank_right_env;
            std::size_t rank_right_dim = 0;
            for (int r = size - 1; r >= 0; --r) {
                if (r == comm_rank) {
                    rank_right_env = env;
                    rank_right_dim = env_dim;
                    env = contract_local_suffix_matrix(env, env_dim, global_start, n_sites_total);
                    env_dim = square_dim_from_size(env.size());
                }
                bcast_env(env, env_dim, r, "MPI_Bcast(expectation_backward)");
            }

            std::vector<std::vector<cdouble>> prefix_envs(chain_.size());
            std::vector<std::size_t> prefix_dims(chain_.size(), 0);
            env = rank_left_env;
            env_dim = rank_left_dim;
            for (std::size_t local_idx = 0; local_idx < chain_.size(); ++local_idx) {
                const int global_site = global_start + static_cast<int>(local_idx);
                prefix_envs[local_idx] = env;
                prefix_dims[local_idx] = env_dim;
                env = contract_site_transfer_matrix(
                    chain_[local_idx], env, env_dim, global_site, n_sites_total, 0);
                env_dim = square_dim_from_size(env.size());
            }

            std::vector<std::vector<cdouble>> suffix_envs(chain_.size());
            std::vector<std::size_t> suffix_dims(chain_.size(), 0);
            env = rank_right_env;
            env_dim = rank_right_dim;
            for (std::size_t local_idx = chain_.size(); local_idx-- > 0;) {
                const int global_site = global_start + static_cast<int>(local_idx);
                suffix_envs[local_idx] = env;
                suffix_dims[local_idx] = env_dim;
                env = contract_site_suffix_matrix(
                    chain_[local_idx], env, env_dim, global_site, n_sites_total);
                env_dim = square_dim_from_size(env.size());
            }

            for (std::size_t i = 0; i < op_types.size(); ++i) {
                const int local_site = op_sites[i] - global_start;
                if (local_site < 0 || local_site >= static_cast<int>(chain_.size())) {
                    continue;
                }
                const auto idx = static_cast<std::size_t>(local_site);
                const cdouble total = contract_site_operator_scalar(
                    chain_[idx],
                    prefix_envs[idx],
                    prefix_dims[idx],
                    suffix_envs[idx],
                    suffix_dims[idx],
                    op_sites[i],
                    n_sites_total,
                    op_types[i]);
                local_sum += coeffs[i] * std::real(total / norm);
            }

            check_mpi(
                MPI_Allreduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, comm),
                "MPI_Allreduce(expectation_sum)");
        }

        t_expectation_s_ += std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - t0).count();
        ++expectation_calls_;
        expectation_terms_ += static_cast<long long>(op_types.size());
        (void)rank;
        (void)tag_seed;
        return total_sum;
    }

    py::dict stats() const {
        py::dict d;
        d["program_runs"] = program_runs_;
        d["applied_gates"] = applied_gates_;
        d["single_gates"] = single_gates_;
        d["adj_gates"] = adj_gates_;
        d["swap_gates"] = swap_gates_;
        d["long_range_gates"] = long_range_gates_;
        d["batch_runs"] = batch_runs_;
        d["boundary_runs"] = boundary_runs_;
        d["boundary_left_calls"] = boundary_left_calls_;
        d["boundary_right_calls"] = boundary_right_calls_;
        d["program_gates"] = static_cast<long long>(program_gates_.size());
        d["last_program_gates"] = last_program_gates_;
        d["time_program_s"] = t_program_s_;
        d["time_gate_s"] = t_gate_s_;
        d["time_boundary_right_s"] = t_boundary_right_s_;
        d["time_extract_program_s"] = t_extract_program_s_;
        d["time_segment_plan_s"] = t_segment_plan_s_;
        d["time_segment_localize_s"] = t_segment_localize_s_;
        d["time_gate_specs_s"] = t_gate_specs_s_;
        d["time_packed_ops_s"] = t_packed_ops_s_;
        d["time_build_program_s"] = t_build_program_s_;
        d["time_compile_dynamic_s"] = t_compile_dynamic_s_;
        d["time_expectation_s"] = t_expectation_s_;
        d["expectation_calls"] = expectation_calls_;
        d["expectation_terms"] = expectation_terms_;
        d["last_program_s"] = last_program_s_;
        d["max_tensor_size"] = static_cast<long long>(max_tensor_size_);
        d["num_sites"] = static_cast<long long>(chain_.size());
        return d;
    }

  private:
    std::vector<MPSTensor> chain_;
    std::vector<std::vector<std::complex<double>>> program_gates_;
    std::vector<PersistentGateInfo> program_infos_;
    py::dict stats_;
    long long program_runs_ = 0;
    long long applied_gates_ = 0;
    long long single_gates_ = 0;
    long long adj_gates_ = 0;
    long long swap_gates_ = 0;
    long long long_range_gates_ = 0;
    long long batch_runs_ = 0;
    long long boundary_runs_ = 0;
    long long boundary_left_calls_ = 0;
    long long boundary_right_calls_ = 0;
    long long last_program_gates_ = 0;
    std::size_t max_tensor_size_ = 0;
    double t_program_s_ = 0.0;
    double t_gate_s_ = 0.0;
    double t_boundary_right_s_ = 0.0;
    double t_extract_program_s_ = 0.0;
    double t_segment_plan_s_ = 0.0;
    double t_segment_localize_s_ = 0.0;
    double t_gate_specs_s_ = 0.0;
    double t_packed_ops_s_ = 0.0;
    double t_build_program_s_ = 0.0;
    double t_compile_dynamic_s_ = 0.0;
    double t_expectation_s_ = 0.0;
    double last_program_s_ = 0.0;
    long long expectation_calls_ = 0;
    long long expectation_terms_ = 0;
};

// ---- Merged MPIMPS MPI helpers (formerly benchmarks/_mpimps_mpi_cxx) ----
constexpr int kMaxNdim = 8;

struct TensorHeader {
    long long ndim;
    long long dims[kMaxNdim];
};

std::mutex g_mpi_init_mutex;
bool g_mpi_initialized_by_tensor_cxx = false;
bool g_mpi_finalize_registered = false;

void ensure_mpi_initialized();

void finalize_mpi_if_needed() noexcept {
    if (!g_mpi_initialized_by_tensor_cxx) {
        return;
    }
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        MPI_Finalize();
    }
}

MPI_Comm comm_from_fortran(int comm_f) {
    ensure_mpi_initialized();
    return MPI_Comm_f2c(static_cast<MPI_Fint>(comm_f));
}

void check_mpi(int rc, const char *where) {
    if (rc == MPI_SUCCESS) {
        return;
    }

    char err[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(rc, err, &len);

    std::ostringstream oss;
    oss << where << " failed";
    if (len > 0) {
        oss << ": " << std::string(err, static_cast<size_t>(len));
    }
    throw std::runtime_error(oss.str());
}

void ensure_mpi_initialized() {
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (finalized) {
        throw std::runtime_error("MPI has already been finalized.");
    }
    if (initialized) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_mpi_init_mutex);
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (finalized) {
        throw std::runtime_error("MPI has already been finalized.");
    }
    if (!initialized) {
        int provided = 0;
        check_mpi(
            MPI_Init_thread(nullptr, nullptr, MPI_THREAD_SERIALIZED, &provided),
            "MPI_Init_thread");
        g_mpi_initialized_by_tensor_cxx = true;
        if (!g_mpi_finalize_registered) {
            std::atexit(finalize_mpi_if_needed);
            g_mpi_finalize_registered = true;
        }
    }
}

size_t checked_numel(const TensorHeader &header) {
    if (header.ndim < 0 || header.ndim > kMaxNdim) {
        throw std::runtime_error("Invalid tensor ndim received over MPI.");
    }

    size_t numel = 1;
    for (long long i = 0; i < header.ndim; ++i) {
        if (header.dims[i] < 0) {
            throw std::runtime_error("Negative tensor dimension received over MPI.");
        }
        const size_t dim = static_cast<size_t>(header.dims[i]);
        if (dim != 0 && numel > std::numeric_limits<size_t>::max() / dim) {
            throw std::runtime_error("Tensor size overflow while receiving MPI payload.");
        }
        numel *= dim;
    }
    return numel;
}

void mpi_send_bytes(const void *data, size_t nbytes, int dest, int tag, MPI_Comm comm) {
    const char *ptr = static_cast<const char *>(data);
    while (nbytes > 0) {
        const int chunk = static_cast<int>(
            std::min(nbytes, static_cast<size_t>(std::numeric_limits<int>::max())));
        check_mpi(MPI_Send(ptr, chunk, MPI_BYTE, dest, tag, comm), "MPI_Send");
        ptr += chunk;
        nbytes -= static_cast<size_t>(chunk);
    }
}

void mpi_recv_bytes(void *data, size_t nbytes, int source, int tag, MPI_Comm comm) {
    char *ptr = static_cast<char *>(data);
    MPI_Status status;
    while (nbytes > 0) {
        const int chunk = static_cast<int>(
            std::min(nbytes, static_cast<size_t>(std::numeric_limits<int>::max())));
        check_mpi(MPI_Recv(ptr, chunk, MPI_BYTE, source, tag, comm, &status), "MPI_Recv");
        ptr += chunk;
        nbytes -= static_cast<size_t>(chunk);
    }
}

TensorHeader header_from_array(const py::buffer_info &buf) {
    if (buf.ndim < 0 || buf.ndim > kMaxNdim) {
        throw std::runtime_error("Tensor rank is outside supported range.");
    }
    if (buf.itemsize != static_cast<py::ssize_t>(sizeof(cdouble))) {
        throw std::runtime_error("MPIMPS C++ MPI path expects complex128 tensors.");
    }

    TensorHeader header{};
    header.ndim = static_cast<long long>(buf.ndim);
    for (py::ssize_t i = 0; i < buf.ndim; ++i) {
        header.dims[i] = static_cast<long long>(buf.shape[static_cast<size_t>(i)]);
    }
    return header;
}

std::vector<py::ssize_t> py_shape_from_header(const TensorHeader &header) {
    std::vector<py::ssize_t> shape;
    shape.reserve(static_cast<size_t>(header.ndim));
    for (long long i = 0; i < header.ndim; ++i) {
        shape.push_back(static_cast<py::ssize_t>(header.dims[i]));
    }
    return shape;
}

void send_array(
    int comm_f,
    int dest,
    int tag_shape,
    int tag_data,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> array) {

    MPI_Comm comm = comm_from_fortran(comm_f);
    py::buffer_info buf = array.request();
    TensorHeader header = header_from_array(buf);
    const size_t nbytes = static_cast<size_t>(buf.size) * sizeof(cdouble);

    py::gil_scoped_release release;
    mpi_send_bytes(&header, sizeof(header), dest, tag_shape, comm);
    if (nbytes > 0) {
        mpi_send_bytes(buf.ptr, nbytes, dest, tag_data, comm);
    }
}

py::array_t<cdouble> recv_array(
    int comm_f,
    int source,
    int tag_shape,
    int tag_data) {

    MPI_Comm comm = comm_from_fortran(comm_f);
    TensorHeader header{};

    {
        py::gil_scoped_release release;
        mpi_recv_bytes(&header, sizeof(header), source, tag_shape, comm);
    }

    const size_t numel = checked_numel(header);
    std::vector<cdouble> payload(numel);
    const size_t nbytes = numel * sizeof(cdouble);

    if (nbytes > 0) {
        py::gil_scoped_release release;
        mpi_recv_bytes(payload.data(), nbytes, source, tag_data, comm);
    }

    py::array_t<cdouble> out(py_shape_from_header(header));
    py::buffer_info out_buf = out.request();
    if (nbytes > 0) {
        std::memcpy(out_buf.ptr, payload.data(), nbytes);
    }
    return out;
}

class PendingSend {
  public:
    PendingSend(
        int comm_f,
        int dest,
        py::array_t<cdouble, py::array::c_style | py::array::forcecast> array,
        int tag_base)
        : comm_(comm_from_fortran(comm_f)), array_(std::move(array)), complete_(false) {

        py::buffer_info buf = array_.request();
        header_ = header_from_array(buf);
        const size_t nbytes = static_cast<size_t>(buf.size) * sizeof(cdouble);
        if (nbytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Non-blocking MPI tensor send is too large for one message.");
        }

        requests_.resize(nbytes > 0 ? 2 : 1);
        {
            py::gil_scoped_release release;
            check_mpi(
                MPI_Isend(
                    &header_,
                    static_cast<int>(sizeof(header_)),
                    MPI_BYTE,
                    dest,
                    tag_base,
                    comm_,
                    &requests_[0]),
                "MPI_Isend(header)");
            if (nbytes > 0) {
                check_mpi(
                    MPI_Isend(
                        buf.ptr,
                        static_cast<int>(nbytes),
                        MPI_BYTE,
                        dest,
                        tag_base + 1,
                        comm_,
                        &requests_[1]),
                    "MPI_Isend(data)");
            }
        }
    }

    PendingSend(const PendingSend &) = delete;
    PendingSend &operator=(const PendingSend &) = delete;

    ~PendingSend() {
        wait_noexcept();
    }

    void wait() {
        if (complete_) {
            return;
        }
        std::vector<MPI_Status> statuses(requests_.size());
        {
            py::gil_scoped_release release;
            check_mpi(
                MPI_Waitall(
                    static_cast<int>(requests_.size()),
                    requests_.data(),
                    statuses.data()),
                "MPI_Waitall(send)");
        }
        complete_ = true;
    }

  private:
    void wait_noexcept() noexcept {
        if (complete_ || requests_.empty()) {
            return;
        }
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (finalized) {
            return;
        }
        std::vector<MPI_Status> statuses(requests_.size());
        MPI_Waitall(
            static_cast<int>(requests_.size()),
            requests_.data(),
            statuses.data());
        complete_ = true;
    }

    MPI_Comm comm_;
    TensorHeader header_{};
    py::array_t<cdouble> array_;
    std::vector<MPI_Request> requests_;
    bool complete_;
};

class PendingRecv {
  public:
    PendingRecv(int comm_f, int source, int tag_base)
        : comm_(comm_from_fortran(comm_f)), complete_(false) {

        {
            py::gil_scoped_release release;
            mpi_recv_bytes(&header_, sizeof(header_), source, tag_base, comm_);
        }

        const size_t numel = checked_numel(header_);
        payload_.resize(numel);
        const size_t nbytes = numel * sizeof(cdouble);
        if (nbytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Non-blocking MPI tensor receive is too large for one message.");
        }

        if (nbytes == 0) {
            complete_ = true;
        } else {
            py::gil_scoped_release release;
            check_mpi(
                MPI_Irecv(
                    payload_.data(),
                    static_cast<int>(nbytes),
                    MPI_BYTE,
                    source,
                    tag_base + 1,
                    comm_,
                    &request_),
                "MPI_Irecv(data)");
        }
    }

    PendingRecv(const PendingRecv &) = delete;
    PendingRecv &operator=(const PendingRecv &) = delete;

    ~PendingRecv() {
        wait_noexcept();
    }

    py::array_t<cdouble> wait() {
        wait_impl();

        const size_t nbytes = payload_.size() * sizeof(cdouble);
        py::array_t<cdouble> out(py_shape_from_header(header_));
        py::buffer_info out_buf = out.request();
        if (nbytes > 0) {
            std::memcpy(out_buf.ptr, payload_.data(), nbytes);
        }
        return out;
    }

  private:
    void wait_impl() {
        if (complete_) {
            return;
        }
        MPI_Status status;
        {
            py::gil_scoped_release release;
            check_mpi(MPI_Wait(&request_, &status), "MPI_Wait(recv)");
        }
        complete_ = true;
    }

    void wait_noexcept() noexcept {
        if (complete_) {
            return;
        }
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (finalized) {
            return;
        }
        MPI_Status status;
        MPI_Wait(&request_, &status);
        complete_ = true;
    }

    MPI_Comm comm_;
    TensorHeader header_{};
    std::vector<cdouble> payload_;
    MPI_Request request_{};
    bool complete_;
};

py::array_t<cdouble> boundary_left_exchange(
    int comm_f,
    int right_rank,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> tensor,
    int tag_base) {

    send_array(comm_f, right_rank, tag_base, tag_base + 1, tensor);
    return recv_array(comm_f, right_rank, tag_base + 2, tag_base + 3);
}

py::array_t<cdouble> boundary_right_recv(
    int comm_f,
    int left_rank,
    int tag_base) {

    return recv_array(comm_f, left_rank, tag_base, tag_base + 1);
}

void boundary_right_send(
    int comm_f,
    int left_rank,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> tensor,
    int tag_base) {

    send_array(comm_f, left_rank, tag_base + 2, tag_base + 3, tensor);
}

py::object boundary_phase1(
    int comm_f,
    int left_rank,
    int right_rank,
    py::object left_tensor,
    int tag_base) {

    MPI_Comm comm = comm_from_fortran(comm_f);
    int rank = 0;
    check_mpi(MPI_Comm_rank(comm, &rank), "MPI_Comm_rank");

    if (rank == left_rank) {
        if (left_tensor.is_none()) {
            throw std::runtime_error("boundary_phase1 left rank requires a tensor.");
        }
        auto tensor = left_tensor.cast<
            py::array_t<cdouble, py::array::c_style | py::array::forcecast>>();
        send_array(comm_f, right_rank, tag_base, tag_base + 1, tensor);
        return py::none();
    }

    if (rank == right_rank) {
        return recv_array(comm_f, left_rank, tag_base, tag_base + 1);
    }

    return py::none();
}

py::object boundary_phase2(
    int comm_f,
    int left_rank,
    int right_rank,
    py::object updated_left_tensor,
    int tag_base) {

    MPI_Comm comm = comm_from_fortran(comm_f);
    int rank = 0;
    check_mpi(MPI_Comm_rank(comm, &rank), "MPI_Comm_rank");

    if (rank == right_rank) {
        if (updated_left_tensor.is_none()) {
            throw std::runtime_error("boundary_phase2 right rank requires a tensor.");
        }
        auto tensor = updated_left_tensor.cast<
            py::array_t<cdouble, py::array::c_style | py::array::forcecast>>();
        send_array(comm_f, left_rank, tag_base + 2, tag_base + 3, tensor);
        return py::none();
    }

    if (rank == left_rank) {
        return recv_array(comm_f, right_rank, tag_base + 2, tag_base + 3);
    }

    return py::none();
}

void send_tensor(
    int comm_f,
    int dest,
    py::array_t<cdouble, py::array::c_style | py::array::forcecast> tensor,
    int tag_base) {

    send_array(comm_f, dest, tag_base, tag_base + 1, tensor);
}

py::array_t<cdouble> recv_tensor(
    int comm_f,
    int source,
    int tag_base) {

    return recv_array(comm_f, source, tag_base, tag_base + 1);
}

int site_rank_for_ranges(
    int site,
    const std::vector<int> &rank_starts,
    const std::vector<int> &rank_ends) {

    if (rank_starts.size() != rank_ends.size() || rank_starts.empty()) {
        throw std::runtime_error("Invalid rank range vectors.");
    }
    for (size_t r = 0; r < rank_starts.size(); ++r) {
        if (rank_starts[r] <= site && site < rank_ends[r]) {
            return static_cast<int>(r);
        }
    }
    std::ostringstream oss;
    oss << "Site " << site << " is outside rank ranges.";
    throw std::runtime_error(oss.str());
}

int gate_owner_for_ranges(
    int q0,
    int q1,
    const std::vector<int> &rank_starts,
    const std::vector<int> &rank_ends) {

    if (q1 < 0) {
        return site_rank_for_ranges(q0, rank_starts, rank_ends);
    }

    const int lo = std::min(q0, q1);
    const int hi = std::max(q0, q1);
    const int lo_rank = site_rank_for_ranges(lo, rank_starts, rank_ends);
    const int hi_rank = site_rank_for_ranges(hi, rank_starts, rank_ends);
    return lo_rank == hi_rank ? lo_rank : -1;
}

py::list plan_gate_runs(
    const std::vector<int> &rank_starts,
    const std::vector<int> &rank_ends,
    const std::vector<std::pair<int, int>> &gate_sites) {

    py::list out;
    size_t idx = 0;
    while (idx < gate_sites.size()) {
        const auto [q0, q1] = gate_sites[idx];
        const int owner = gate_owner_for_ranges(q0, q1, rank_starts, rank_ends);
        if (owner < 0) {
            out.append(py::make_tuple(1, -1, static_cast<int>(idx), static_cast<int>(idx + 1)));
            ++idx;
            continue;
        }

        const size_t start = idx;
        ++idx;
        while (idx < gate_sites.size()) {
            const auto [nq0, nq1] = gate_sites[idx];
            const int next_owner = gate_owner_for_ranges(nq0, nq1, rank_starts, rank_ends);
            if (next_owner != owner) {
                break;
            }
            ++idx;
        }
        out.append(py::make_tuple(
            0,
            owner,
            static_cast<int>(start),
            static_cast<int>(idx)));
    }
    return out;
}

int allreduce_max_int(int comm_f, int value) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    int result = 0;
    {
        py::gil_scoped_release release;
        check_mpi(
            MPI_Allreduce(&value, &result, 1, MPI_INT, MPI_MAX, comm),
            "MPI_Allreduce");
    }
    return result;
}

double allreduce_sum_double(int comm_f, double value) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    double result = 0.0;
    {
        py::gil_scoped_release release;
        check_mpi(
            MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_SUM, comm),
            "MPI_Allreduce");
    }
    return result;
}

void barrier(int comm_f) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    py::gil_scoped_release release;
    check_mpi(MPI_Barrier(comm), "MPI_Barrier");
}

int world_comm_f() {
    ensure_mpi_initialized();
    return static_cast<int>(MPI_Comm_c2f(MPI_COMM_WORLD));
}

int world_rank() {
    ensure_mpi_initialized();
    int rank = 0;
    check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    return rank;
}

int world_size() {
    ensure_mpi_initialized();
    int size = 0;
    check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &size), "MPI_Comm_size");
    return size;
}

int comm_rank(int comm_f) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    int rank = 0;
    check_mpi(MPI_Comm_rank(comm, &rank), "MPI_Comm_rank");
    return rank;
}

int comm_size(int comm_f) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    int size = 0;
    check_mpi(MPI_Comm_size(comm, &size), "MPI_Comm_size");
    return size;
}

py::object gather_string(int comm_f, const std::string &value, int root) {
    MPI_Comm comm = comm_from_fortran(comm_f);
    int rank = 0;
    int size = 0;
    check_mpi(MPI_Comm_rank(comm, &rank), "MPI_Comm_rank");
    check_mpi(MPI_Comm_size(comm, &size), "MPI_Comm_size");

    const long long local_len = static_cast<long long>(value.size());
    std::vector<long long> lengths;
    if (rank == root) {
        lengths.resize(static_cast<size_t>(size));
    }

    {
        py::gil_scoped_release release;
        check_mpi(
            MPI_Gather(
                &local_len,
                1,
                MPI_LONG_LONG,
                rank == root ? lengths.data() : nullptr,
                1,
                MPI_LONG_LONG,
                root,
                comm),
            "MPI_Gather(lengths)");
    }

    std::vector<int> counts;
    std::vector<int> displs;
    std::vector<char> recvbuf;
    if (rank == root) {
        counts.resize(static_cast<size_t>(size));
        displs.resize(static_cast<size_t>(size));
        long long total = 0;
        for (int i = 0; i < size; ++i) {
            if (lengths[static_cast<size_t>(i)] > std::numeric_limits<int>::max()) {
                throw std::runtime_error("gather_string payload exceeds MPI int count.");
            }
            counts[static_cast<size_t>(i)] = static_cast<int>(lengths[static_cast<size_t>(i)]);
            if (total > std::numeric_limits<int>::max()) {
                throw std::runtime_error("gather_string total payload exceeds MPI int displacement.");
            }
            displs[static_cast<size_t>(i)] = static_cast<int>(total);
            total += lengths[static_cast<size_t>(i)];
        }
        if (total > std::numeric_limits<int>::max()) {
            throw std::runtime_error("gather_string total payload exceeds MPI int count.");
        }
        recvbuf.resize(static_cast<size_t>(total));
    }

    {
        py::gil_scoped_release release;
        check_mpi(
            MPI_Gatherv(
                value.data(),
                static_cast<int>(value.size()),
                MPI_CHAR,
                rank == root ? recvbuf.data() : nullptr,
                rank == root ? counts.data() : nullptr,
                rank == root ? displs.data() : nullptr,
                MPI_CHAR,
                root,
                comm),
            "MPI_Gatherv(strings)");
    }

    if (rank != root) {
        return py::none();
    }

    py::list out;
    for (int i = 0; i < size; ++i) {
        const int off = displs[static_cast<size_t>(i)];
        const int n = counts[static_cast<size_t>(i)];
        out.append(py::str(recvbuf.data() + off, static_cast<size_t>(n)));
    }
    return out;
}

py::dict mpi_status() {
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);

    py::dict d;
    d["initialized"] = initialized != 0;
    d["finalized"] = finalized != 0;
    d["initialized_by_tensor_cxx"] = g_mpi_initialized_by_tensor_cxx;
    if (initialized && !finalized) {
        char version[MPI_MAX_LIBRARY_VERSION_STRING];
        int len = 0;
        MPI_Get_library_version(version, &len);
        d["library_version"] = std::string(version, static_cast<size_t>(len));
    }
    return d;
}

// ---- End merged MPIMPS MPI helpers ----

TensorHeader header_from_mps_tensor(const MPSTensor& tensor) {
    if (tensor.shape.size() > static_cast<std::size_t>(kMaxNdim)) {
        throw std::runtime_error("Persistent MPI tensor rank is outside supported range.");
    }
    TensorHeader header{};
    header.ndim = static_cast<long long>(tensor.shape.size());
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
        header.dims[i] = static_cast<long long>(tensor.shape[i]);
    }
    return header;
}

void send_mps_tensor(
    MPI_Comm comm,
    int dest,
    int tag_shape,
    int tag_data,
    const MPSTensor& tensor
) {
    TensorHeader header = header_from_mps_tensor(tensor);
    const size_t nbytes = tensor.data.size() * sizeof(cdouble);
    mpi_send_bytes(&header, sizeof(header), dest, tag_shape, comm);
    if (nbytes > 0) {
        mpi_send_bytes(tensor.data.data(), nbytes, dest, tag_data, comm);
    }
}

MPSTensor recv_mps_tensor(
    MPI_Comm comm,
    int source,
    int tag_shape,
    int tag_data
) {
    TensorHeader header{};
    mpi_recv_bytes(&header, sizeof(header), source, tag_shape, comm);
    MPSTensor tensor;
    tensor.shape.reserve(static_cast<std::size_t>(header.ndim));
    for (long long i = 0; i < header.ndim; ++i) {
        tensor.shape.push_back(static_cast<py::ssize_t>(header.dims[i]));
    }
    tensor.data.resize(checked_numel(header));
    const size_t nbytes = tensor.data.size() * sizeof(cdouble);
    if (nbytes > 0) {
        mpi_recv_bytes(tensor.data.data(), nbytes, source, tag_data, comm);
    }
    return tensor;
}

void PersistentMPSExecutor::mpi_boundary_left_exchange(
    int comm_f,
    int right_rank,
    std::size_t local_site,
    int tag_base
) {
    if (local_site >= chain_.size()) {
        throw std::runtime_error(
            "PersistentMPSExecutor MPI left boundary local site out of range.");
    }
    MPI_Comm comm = comm_from_fortran(comm_f);
    {
        py::gil_scoped_release release;
        send_mps_tensor(comm, right_rank, tag_base, tag_base + 1, chain_[local_site]);
        chain_[local_site] = recv_mps_tensor(
            comm,
            right_rank,
            tag_base + 2,
            tag_base + 3);
    }
    ++boundary_left_calls_;
    max_tensor_size_ = std::max(max_tensor_size_, chain_[local_site].data.size());
}

void PersistentMPSExecutor::mpi_boundary_right_apply(
    int comm_f,
    int left_rank,
    std::size_t local_site,
    py::array gate_matrix,
    int absorb,
    double cutoff,
    int cutoff_mode,
    int max_bond,
    int renorm,
    int tag_base
) {
    if (local_site >= chain_.size()) {
        throw std::runtime_error(
            "PersistentMPSExecutor MPI right boundary local site out of range.");
    }
    std::vector<std::complex<double>> gate = complex_vector_from_py_array(gate_matrix);
    MPI_Comm comm = comm_from_fortran(comm_f);
    auto t0 = std::chrono::high_resolution_clock::now();
    {
        py::gil_scoped_release release;
        MPSTensor left = recv_mps_tensor(comm, left_rank, tag_base, tag_base + 1);
        adjacent_gate_split_core(
            left,
            chain_[local_site],
            gate.data(),
            absorb,
            cutoff,
            cutoff_mode,
            max_bond,
            renorm,
            nullptr
        );
        send_mps_tensor(comm, left_rank, tag_base + 2, tag_base + 3, left);
        max_tensor_size_ = std::max(max_tensor_size_, left.data.size());
    }
    const double elapsed = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count();
    t_boundary_right_s_ += elapsed;
    ++boundary_right_calls_;
    max_tensor_size_ = std::max(max_tensor_size_, chain_[local_site].data.size());
}

py::list run_mps_left_canonicalize(
    py::list tensor_chain,
    int start,
    int stop,
    bool normalize
) {
    std::vector<MPSTensor> chain;
    extract_chain_from_py(tensor_chain, chain);
    const int n_sites = static_cast<int>(chain.size());
    if (start < 0) start = 0;
    if (stop >= n_sites) stop = n_sites - 1;

    {
        py::gil_scoped_release release;
        for (int i = start; i < stop; ++i) {
            canonize_bond_mps(chain, static_cast<std::size_t>(i));
        }
        if (normalize && !chain.empty()) {
            auto& last = chain.back();
            double norm_sq = 0.0;
            for (const auto& v : last.data) {
                norm_sq += std::norm(v);
            }
            double factor = std::sqrt(norm_sq);
            if (factor > 0.0) {
                for (auto& v : last.data) v /= factor;
            }
        }
    }
    return write_chain_to_py(chain);
}

py::list run_mps_right_canonicalize(
    py::list tensor_chain,
    int start,
    int stop,
    bool normalize
) {
    std::vector<MPSTensor> chain;
    extract_chain_from_py(tensor_chain, chain);
    const int n_sites = static_cast<int>(chain.size());
    if (start >= n_sites) start = n_sites - 1;
    if (stop < 0) stop = 0;

    {
        py::gil_scoped_release release;
        for (int i = start; i > stop; --i) {
            right_canonize_site_mps(chain, static_cast<std::size_t>(i));
        }
        if (normalize && !chain.empty()) {
            auto& first = chain.front();
            double norm_sq = 0.0;
            for (const auto& v : first.data) {
                norm_sq += std::norm(v);
            }
            double factor = std::sqrt(norm_sq);
            if (factor > 0.0) {
                for (auto& v : first.data) v /= factor;
            }
        }
    }
    return write_chain_to_py(chain);
}

py::list run_mps_shift_orthogonality_center(
    py::list tensor_chain,
    int current,
    int new_center
) {
    std::vector<MPSTensor> chain;
    extract_chain_from_py(tensor_chain, chain);
    const int n_sites = static_cast<int>(chain.size());

    {
        py::gil_scoped_release release;
        if (new_center > current) {
            for (int i = current; i < new_center && i < n_sites - 1; ++i) {
                canonize_bond_mps(chain, static_cast<std::size_t>(i));
            }
        } else {
            for (int i = current; i > new_center && i > 0; --i) {
                right_canonize_site_mps(chain, static_cast<std::size_t>(i));
            }
        }
    }
    return write_chain_to_py(chain);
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
    // Required for numpy C API. numpy 2.x import_array() uses return NULL,
    // which conflicts with pybind11's void module init. Work around it.
    if (_import_array() < 0) {
        PyErr_Print();
        PyErr_SetString(PyExc_ImportError, "numpy.core.multiarray failed to import");
        throw py::error_already_set();
    }
    m.doc() = "Small C++ helpers for quimb tensor hot paths";
    ensure_mkl_loaded();  // Eagerly init MKL if QUIMB_USE_MKL_BLAS=1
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
        "Process all adjacent MPS gates in C++, eliminating Python overhead",
        py::arg("tensor_chain"), py::arg("gate_matrices"), py::arg("gate_sites"),
        py::arg("absorb"), py::arg("cutoff"), py::arg("cutoff_mode"),
        py::arg("max_bond"), py::arg("renorm"),
        py::arg("gate_types") = py::list()
    );
    m.def(
        "run_mps_all_gates",
        &run_mps_all_gates,
        "Process all MPS gates (adjacent + non-adjacent) in C++, single conversion"
    );
    py::class_<PersistentMPSExecutor>(
        m,
        "PersistentMPSExecutor",
        "Persistent C++ owner for one rank-local MPS tensor chain and gate program"
    )
        .def(py::init<>())
        .def(py::init<py::list>(), py::arg("tensor_chain"))
        .def("load", &PersistentMPSExecutor::load, py::arg("tensor_chain"))
        .def("num_sites", &PersistentMPSExecutor::num_sites)
        .def(
            "load_program",
            &PersistentMPSExecutor::load_program,
            py::arg("gate_matrices"),
            py::arg("gate_sites"),
            py::arg("gate_types")
        )
        .def(
            "load_compiled_route_program",
            &PersistentMPSExecutor::load_compiled_route_program,
            py::arg("source_gate_matrices"),
            py::arg("compiled_ops")
        )
        .def(
            "run_program",
            &PersistentMPSExecutor::run_program,
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm")
        )
        .def(
            "run_mpi_segmented_program",
            &PersistentMPSExecutor::run_mpi_segmented_program,
            py::arg("comm_f"),
            py::arg("rank"),
            py::arg("rank_starts"),
            py::arg("rank_ends"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm"),
            py::arg("tag_seed")
        )
        .def(
            "run_compiled_route_program",
            &PersistentMPSExecutor::run_compiled_route_program,
            py::arg("source_gate_matrices"),
            py::arg("compiled_ops"),
            py::arg("comm_f"),
            py::arg("rank"),
            py::arg("rank_starts"),
            py::arg("rank_ends"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm"),
            py::arg("tag_seed")
        )
        .def(
            "run_compiled_route_gates_program",
            &PersistentMPSExecutor::run_compiled_route_gates_program,
            py::arg("gate_specs"),
            py::arg("packed_compiled"),
            py::arg("comm_f"),
            py::arg("rank"),
            py::arg("rank_starts"),
            py::arg("rank_ends"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm"),
            py::arg("tag_seed")
        )
        .def(
            "run_qft_dynamic_program",
            &PersistentMPSExecutor::run_qft_dynamic_program,
            py::arg("n_sites"),
            py::arg("comm_f"),
            py::arg("rank"),
            py::arg("rank_starts"),
            py::arg("rank_ends"),
            py::arg("lookahead"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm"),
            py::arg("tag_seed")
        )
        .def(
            "apply_gates",
            &PersistentMPSExecutor::apply_gates,
            py::arg("gate_matrices"),
            py::arg("gate_sites"),
            py::arg("gate_types"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm")
        )
        .def(
            "apply_boundary_right",
            &PersistentMPSExecutor::apply_boundary_right,
            py::arg("left_tensor"),
            py::arg("local_site"),
            py::arg("gate_matrix"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm")
        )
        .def(
            "mpi_boundary_left_exchange",
            &PersistentMPSExecutor::mpi_boundary_left_exchange,
            py::arg("comm_f"),
            py::arg("right_rank"),
            py::arg("local_site"),
            py::arg("tag_base")
        )
        .def(
            "mpi_boundary_right_apply",
            &PersistentMPSExecutor::mpi_boundary_right_apply,
            py::arg("comm_f"),
            py::arg("left_rank"),
            py::arg("local_site"),
            py::arg("gate_matrix"),
            py::arg("absorb"),
            py::arg("cutoff"),
            py::arg("cutoff_mode"),
            py::arg("max_bond"),
            py::arg("renorm"),
            py::arg("tag_base")
        )
        .def(
            "expectation_single_site_pauli_sum",
            &PersistentMPSExecutor::expectation_single_site_pauli_sum,
            py::arg("comm_f"),
            py::arg("rank"),
            py::arg("global_start"),
            py::arg("n_sites_total"),
            py::arg("op_types"),
            py::arg("op_sites"),
            py::arg("coeffs"),
            py::arg("tag_seed")
        )
        .def("get_tensor", &PersistentMPSExecutor::get_tensor, py::arg("site"))
        .def("set_tensor", &PersistentMPSExecutor::set_tensor, py::arg("site"), py::arg("tensor"))
        .def("to_list", &PersistentMPSExecutor::to_list)
        .def("max_bond_dim", &PersistentMPSExecutor::max_bond_dim)
        .def("stats", &PersistentMPSExecutor::stats);
    py::class_<PersistentRoutingState>(
        m,
        "PersistentRoutingState",
        "Persistent C++ routing layout state and dynamic-route compiler"
    )
        .def(py::init<>())
        .def(py::init<int>(), py::arg("n_sites"))
        .def("reset", &PersistentRoutingState::reset, py::arg("n_sites"))
        .def("set_layout", &PersistentRoutingState::set_layout, py::arg("physical_to_logical"))
        .def("physical_to_logical", &PersistentRoutingState::physical_to_logical)
        .def("logical_to_physical", &PersistentRoutingState::logical_to_physical)
        .def("has_layout", &PersistentRoutingState::has_layout)
        .def("estimate_static_swaps", &PersistentRoutingState::estimate_static_swaps, py::arg("gates"))
        .def("estimate_dynamic_swaps", &PersistentRoutingState::estimate_dynamic_swaps, py::arg("gates"))
        .def(
            "compile_dynamic",
            &PersistentRoutingState::compile_dynamic,
            py::arg("gates"),
            py::arg("rank_by_site"),
            py::arg("lookahead")
        )
        .def(
            "compile_dynamic_packed",
            &PersistentRoutingState::compile_dynamic_packed,
            py::arg("gates"),
            py::arg("rank_by_site"),
            py::arg("lookahead")
        )
        .def("stats", &PersistentRoutingState::stats);

    py::class_<PendingSend>(m, "PendingSend")
        .def("wait", &PendingSend::wait);
    py::class_<PendingRecv>(m, "PendingRecv")
        .def("wait", &PendingRecv::wait);
    m.def(
        "boundary_left_exchange",
        &boundary_left_exchange,
        py::arg("comm_f"),
        py::arg("right_rank"),
        py::arg("tensor"),
        py::arg("tag_base") = 10000,
        "Send a left-boundary tensor and receive its updated value using C++ MPI.");
    m.def(
        "boundary_right_recv",
        &boundary_right_recv,
        py::arg("comm_f"),
        py::arg("left_rank"),
        py::arg("tag_base") = 10000,
        "Receive a left-boundary tensor using C++ MPI.");
    m.def(
        "boundary_right_send",
        &boundary_right_send,
        py::arg("comm_f"),
        py::arg("left_rank"),
        py::arg("tensor"),
        py::arg("tag_base") = 10000,
        "Return an updated left-boundary tensor using C++ MPI.");
    m.def(
        "boundary_phase1",
        &boundary_phase1,
        py::arg("comm_f"),
        py::arg("left_rank"),
        py::arg("right_rank"),
        py::arg("left_tensor"),
        py::arg("tag_base") = 10000,
        "C++ controlled first phase of a boundary exchange.");
    m.def(
        "boundary_phase2",
        &boundary_phase2,
        py::arg("comm_f"),
        py::arg("left_rank"),
        py::arg("right_rank"),
        py::arg("updated_left_tensor"),
        py::arg("tag_base") = 10000,
        "C++ controlled return phase of a boundary exchange.");
    m.def(
        "send_tensor",
        &send_tensor,
        py::arg("comm_f"),
        py::arg("dest"),
        py::arg("tensor"),
        py::arg("tag_base") = 22000,
        "Send one complex128 tensor using C++ MPI.");
    m.def(
        "isend_tensor",
        [](int comm_f,
           int dest,
           py::array_t<cdouble, py::array::c_style | py::array::forcecast> tensor,
           int tag_base) {
            return std::make_unique<PendingSend>(
                comm_f,
                dest,
                std::move(tensor),
                tag_base);
        },
        py::arg("comm_f"),
        py::arg("dest"),
        py::arg("tensor"),
        py::arg("tag_base") = 22000,
        "Start a non-blocking complex128 tensor send using C++ MPI.");
    m.def(
        "recv_tensor",
        &recv_tensor,
        py::arg("comm_f"),
        py::arg("source"),
        py::arg("tag_base") = 22000,
        "Receive one complex128 tensor using C++ MPI.");
    m.def(
        "irecv_tensor",
        [](int comm_f, int source, int tag_base) {
            return std::make_unique<PendingRecv>(comm_f, source, tag_base);
        },
        py::arg("comm_f"),
        py::arg("source"),
        py::arg("tag_base") = 22000,
        "Receive tensor metadata and start a non-blocking tensor data receive using C++ MPI.");
    m.def(
        "plan_gate_runs",
        &plan_gate_runs,
        py::arg("rank_starts"),
        py::arg("rank_ends"),
        py::arg("gate_sites"),
        "Plan contiguous local runs and boundary singleton segments in C++.");
    m.def(
        "allreduce_max_int",
        &allreduce_max_int,
        py::arg("comm_f"),
        py::arg("value"),
        "Compute an integer max reduction using C++ MPI.");
    m.def(
        "allreduce_sum_double",
        &allreduce_sum_double,
        py::arg("comm_f"),
        py::arg("value"),
        "Compute a double sum reduction using C++ MPI.");
    m.def(
        "barrier",
        &barrier,
        py::arg("comm_f"),
        "Synchronize all ranks using C++ MPI.");
    m.def(
        "world_comm_f",
        &world_comm_f,
        "Return MPI_COMM_WORLD as a Fortran communicator handle.");
    m.def(
        "world_rank",
        &world_rank,
        "Return rank in MPI_COMM_WORLD.");
    m.def(
        "world_size",
        &world_size,
        "Return size of MPI_COMM_WORLD.");
    m.def(
        "comm_rank",
        &comm_rank,
        py::arg("comm_f"),
        "Return rank for an MPI communicator.");
    m.def(
        "comm_size",
        &comm_size,
        py::arg("comm_f"),
        "Return size for an MPI communicator.");
    m.def(
        "gather_string",
        &gather_string,
        py::arg("comm_f"),
        py::arg("value"),
        py::arg("root") = 0,
        "Gather UTF-8/string payloads to root using C++ MPI.");
    m.def("mpi_status", &mpi_status, "Return MPI initialization/library status.");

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
    m.def(
        "run_mps_left_canonicalize",
        &run_mps_left_canonicalize,
        "Left canonicalize MPS chain in C++"
    );
    m.def(
        "run_mps_right_canonicalize",
        &run_mps_right_canonicalize,
        "Right canonicalize MPS chain in C++"
    );
    m.def(
        "run_mps_shift_orthogonality_center",
        &run_mps_shift_orthogonality_center,
        "Shift MPS orthogonality center in C++"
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

    m.def("get_run_mps_all_gates_timing", []() -> py::dict {
        py::dict d;
        d["call_count"] = g_run_mps_all_gates_timing.call_count.load();
        d["total_gates"] = g_run_mps_all_gates_timing.total_gates.load();
        d["single_gates"] = g_run_mps_all_gates_timing.single_gates.load();
        d["adj_gates"] = g_run_mps_all_gates_timing.adj_gates.load();
        d["long_range_gates"] = g_run_mps_all_gates_timing.long_range_gates.load();
        d["batch_count"] = g_run_mps_all_gates_timing.batch_count.load();
        d["sequential_count"] = g_run_mps_all_gates_timing.sequential_count.load();
        d["t_extract"] = g_run_mps_all_gates_timing.t_extract_us.load() * 1e-6;
        d["t_compute"] = g_run_mps_all_gates_timing.t_compute_us.load() * 1e-6;
        d["t_writeback"] = g_run_mps_all_gates_timing.t_writeback_us.load() * 1e-6;
        d["t_single"] = g_run_mps_all_gates_timing.t_single_us.load() * 1e-6;
        d["t_adj"] = g_run_mps_all_gates_timing.t_adj_us.load() * 1e-6;
        d["t_long_range"] = g_run_mps_all_gates_timing.t_long_range_us.load() * 1e-6;
        d["t_batch_decision"] = g_run_mps_all_gates_timing.t_batch_decision_us.load() * 1e-6;
        d["max_tensor_size"] = g_run_mps_all_gates_timing.max_tensor_size.load();
        d["last_t_extract"] = g_run_mps_all_gates_timing.last_t_extract;
        d["last_t_compute"] = g_run_mps_all_gates_timing.last_t_compute;
        d["last_t_writeback"] = g_run_mps_all_gates_timing.last_t_writeback;
        d["last_t_single"] = g_run_mps_all_gates_timing.last_t_single;
        d["last_t_adj"] = g_run_mps_all_gates_timing.last_t_adj;
        d["last_t_long_range"] = g_run_mps_all_gates_timing.last_t_long_range;
        d["last_t_batch_decision"] = g_run_mps_all_gates_timing.last_t_batch_decision;
        d["last_total_gates"] = g_run_mps_all_gates_timing.last_total_gates;
        d["last_max_tensor_size"] = g_run_mps_all_gates_timing.last_max_tensor_size;
        return d;
    }, "Get timing breakdown for run_mps_all_gates");

    m.def("get_hybrid_qr_stats", []() -> py::dict {
        py::dict d;
        d["qr_tries"] = g_hybrid_qr_tries.load();
        d["qr_hits"] = g_hybrid_qr_hits.load();
        d["svd_hits"] = g_hybrid_svd_hits.load();
        d["last_mn"] = g_hybrid_last_mn.load();
        return d;
    }, "Get hybrid QR/SVD hit statistics");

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

    m.def("get_global_svd_profile", []() -> py::dict {
        py::dict d;
        d["svd_count"] = g_svd_profile.svd_count.load();
        d["svd_time_s"] = g_svd_profile.svd_time_us.load() / 1e6;
        d["copy_time_s"] = g_svd_profile.copy_time_us.load() / 1e6;
        d["gemm_time_s"] = g_svd_profile.gemm_time_us.load() / 1e6;
        d["qr_time_s"] = g_qr_time_us.load() / 1e6;
        d["largest_m"] = g_svd_profile.largest_m.load();
        d["largest_n"] = g_svd_profile.largest_n.load();
        return d;
    }, "Get global SVD timing (always active)");


    // ---- TN SSA Contraction Executor ----
    // Executes the SSA contraction loop in C++.
    // Uses numpy C API (PyArray_Transpose, PyArray_Newshape) and direct
    // cblas_zgemm for matmul, eliminating Python attribute lookup and
    // method call overhead per step.
    //
    // Plan entry format (converted from cotengra by Python wrapper):
    //   (pi, li, ri, (axes_l_tuple, axes_r_tuple), perm_tuple_or_empty)

    m.def("execute_ssa", [](
        const std::vector<py::object>& arrays,
        const std::vector<py::object>& plan
    ) -> py::object {
        using cd = std::complex<double>;
        const cd alpha{1.0, 0.0};
        const cd beta{0.0, 0.0};

        // Pre-parse plan into C++ structs (one-time Python overhead)
        struct Step {
            int pi, li, ri;
            std::vector<int> axes_l, axes_r, perm;
            py::object step3;  // raw step[3] for einsum/single-operand steps
        };
        std::vector<Step> steps;
        int max_idx = (int)arrays.size() - 1;
        steps.reserve(plan.size());
        for (const auto& step_obj : plan) {
            py::tuple step = py::cast<py::tuple>(step_obj);
            Step s;
            s.pi = py::cast<int>(step[0]);
            s.li = py::cast<int>(step[1]);
            s.ri = py::cast<int>(step[2]);
            max_idx = std::max({max_idx, s.pi, s.li, s.ri});

            // Store raw step[3] for einsum/single-operand detection
            s.step3 = step[3];

            // Try to parse as tensordot: step[3] = ((axes_l, axes_r),)
            try {
                py::tuple axes_sub = py::cast<py::tuple>(step[3]);
                py::tuple al = py::cast<py::tuple>(axes_sub[0]);
                py::tuple ar = py::cast<py::tuple>(axes_sub[1]);
                s.axes_l.reserve(al.size());
                s.axes_r.reserve(ar.size());
                for (int i = 0; i < (int)al.size(); i++)
                    s.axes_l.push_back(py::cast<int>(al[i]));
                for (int i = 0; i < (int)ar.size(); i++)
                    s.axes_r.push_back(py::cast<int>(ar[i]));
            } catch (...) {
                // Not a tensordot step (einsum or single-operand)
                s.axes_l.clear();
                s.axes_r.clear();
            }

            // step[4] = () or (p0, p1, ...)
            py::tuple pt = py::cast<py::tuple>(step[4]);
            s.perm.reserve(pt.size());
            for (int i = 0; i < (int)pt.size(); i++)
                s.perm.push_back(py::cast<int>(pt[i]));

            steps.push_back(std::move(s));
        }

        // SSA temp storage
        std::vector<py::object> temps(max_idx + 1, py::none());
        for (int i = 0; i < (int)arrays.size(); i++)
            temps[i] = arrays[i];

        // Get numpy module for single-operand steps
        py::object np_einsum;

        // SSA contraction loop
        for (const auto& s : steps) {
            // Handle single-operand steps (ri == -1)
            if (s.ri == -1) {
                // step[3] = (einsum_eq_string,)
                py::tuple arg_tuple = py::cast<py::tuple>(s.step3);
                std::string eq = py::cast<std::string>(arg_tuple[0]);
                py::object src = temps[s.li];
                temps[s.li] = py::none();
                if (!np_einsum) np_einsum = py::module_::import("numpy").attr("einsum");
                temps[s.pi] = np_einsum(eq, src);
                continue;
            }

            // Check if this is a tensordot step or einsum step
            // tensordot: step[3] = ((axes_l, axes_r),)  (tuple of two tuples)
            // einsum: step[3] = (eq_string,)  (tuple of one string)
            py::tuple step3 = py::cast<py::tuple>(s.step3);
            bool is_einsum = false;
            if (step3.size() == 1) {
                // Could be a string (einsum) or a single tuple
                try {
                    py::cast<std::string>(step3[0]);
                    is_einsum = true;
                } catch (...) {
                    // Not a string, treat as tensordot with single axis
                }
            }

            if (is_einsum) {
                // Einsum two-operand step
                std::string eq = py::cast<std::string>(step3[0]);
                py::object l_arr = temps[s.li];
                py::object r_arr = temps[s.ri];
                temps[s.li] = py::none();
                temps[s.ri] = py::none();
                if (!np_einsum) np_einsum = py::module_::import("numpy").attr("einsum");
                temps[s.pi] = np_einsum(eq, l_arr, r_arr);
                continue;
            }
            py::object a_arr = temps[s.li];
            py::object b_arr = temps[s.ri];
            temps[s.li] = py::none();
            temps[s.ri] = py::none();

            int out_ndim = 0;
            try {
            // Get numpy array objects via C API (NPY_ARRAY_IN_ARRAY guarantees C-contiguous)
            PyArrayObject* a_pyarr = (PyArrayObject*)PyArray_FROM_OTF(a_arr.ptr(), NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
            PyArrayObject* b_pyarr = (PyArrayObject*)PyArray_FROM_OTF(b_arr.ptr(), NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
            if (!a_pyarr || !b_pyarr) throw py::error_already_set();

            int l_ndim = PyArray_NDIM(a_pyarr);
            int r_ndim = PyArray_NDIM(b_pyarr);
            npy_intp* a_sh = PyArray_DIMS(a_pyarr);
            npy_intp* b_sh = PyArray_DIMS(b_pyarr);
            int n_con = (int)s.axes_l.size();

            // Compute keep dims (not contracted)
            int l_keep_arr[32], r_keep_arr[32];
            int n_l_keep = 0, n_r_keep = 0;
            for (int i = 0; i < l_ndim; i++) {
                if (std::find(s.axes_l.begin(), s.axes_l.end(), i) == s.axes_l.end())
                    l_keep_arr[n_l_keep++] = i;
            }
            for (int i = 0; i < r_ndim; i++) {
                if (std::find(s.axes_r.begin(), s.axes_r.end(), i) == s.axes_r.end())
                    r_keep_arr[n_r_keep++] = i;
            }

            npy_intp M = 1, K = 1, N = 1;
            for (int i = 0; i < n_l_keep; i++) M *= a_sh[l_keep_arr[i]];
            for (int i = 0; i < n_con; i++) K *= a_sh[s.axes_l[i]];
            for (int i = 0; i < n_r_keep; i++) N *= b_sh[r_keep_arr[i]];
            int K_int = (int)K;
            out_ndim = n_l_keep + n_r_keep;

            // --- Zero-copy fast path: use BLAS transA/transB to avoid transpose+copy ---
            // Sort axes_l and axes_r together (maintaining correspondence).
            // If sorted contract axes form a contiguous prefix or suffix of the
            // C-contiguous array, we can use BLAS trans flags directly — no copy needed.
            auto is_sorted_block = [](const std::vector<int>& v) -> bool {
                if (v.empty()) return true;
                for (size_t i = 1; i < v.size(); i++)
                    if (v[i] != v[0] + (int)i) return false;
                return true;
            };

            std::vector<int> sort_idx(n_con);
            std::iota(sort_idx.begin(), sort_idx.end(), 0);
            std::sort(sort_idx.begin(), sort_idx.end(),
                [&](int a, int b) { return s.axes_l[a] < s.axes_l[b]; });
            std::vector<int> sorted_al(n_con), sorted_ar(n_con);
            for (int i = 0; i < n_con; i++) {
                sorted_al[i] = s.axes_l[sort_idx[i]];
                sorted_ar[i] = s.axes_r[sort_idx[i]];
            }

            // For A: suffix → (M,K) NoTrans,lda=K; prefix → (K,M) Trans,lda=M
            cd* a_data;
            int lda_a;
            int trans_a;
            PyArrayObject* a_extra = nullptr;

            bool a_suffix = !sorted_al.empty() && sorted_al.back() == l_ndim - 1 && is_sorted_block(sorted_al);
            bool a_prefix = !sorted_al.empty() && sorted_al[0] == 0 && is_sorted_block(sorted_al);

            if (a_suffix) {
                // Contract axes are last → A is naturally (M, K)
                trans_a = CBLAS_NO_TRANS; lda_a = K_int;
                a_data = (cd*)PyArray_DATA(a_pyarr);
            } else if (a_prefix) {
                // Contract axes are first → A is naturally (K, M), use trans
                trans_a = CBLAS_TRANS; lda_a = (int)M;
                a_data = (cd*)PyArray_DATA(a_pyarr);
            } else {
                // Fallback: transpose + contiguous copy
                npy_intp a_perm[32];
                for (int i = 0; i < n_l_keep; i++) a_perm[i] = l_keep_arr[i];
                for (int i = 0; i < n_con; i++) a_perm[n_l_keep + i] = s.axes_l[i];
                PyArray_Dims a_perm_dims{a_perm, l_ndim};
                PyArrayObject* a_trans = (PyArrayObject*)PyArray_Transpose(a_pyarr, &a_perm_dims);
                if (!a_trans) { Py_DECREF(a_pyarr); Py_DECREF(b_pyarr); throw py::error_already_set(); }
                a_extra = (PyArrayObject*)PyArray_ContiguousFromAny((PyObject*)a_trans, NPY_COMPLEX128, 0, 0);
                Py_DECREF(a_trans);
                if (!a_extra) { Py_DECREF(a_pyarr); Py_DECREF(b_pyarr); throw py::error_already_set(); }
                trans_a = CBLAS_NO_TRANS; lda_a = K_int;
                a_data = (cd*)PyArray_DATA(a_extra);
            }

            // For B: prefix → (K,N) NoTrans,lda=N; suffix → (N,K) Trans,lda=K
            cd* b_data;
            int ldb_b;
            int trans_b;
            PyArrayObject* b_extra = nullptr;

            bool b_prefix = !sorted_ar.empty() && sorted_ar[0] == 0 && is_sorted_block(sorted_ar);
            bool b_suffix = !sorted_ar.empty() && sorted_ar.back() == r_ndim - 1 && is_sorted_block(sorted_ar);

            if (b_prefix) {
                // Contract axes are first → B is naturally (K, N)
                trans_b = CBLAS_NO_TRANS; ldb_b = (int)N;
                b_data = (cd*)PyArray_DATA(b_pyarr);
            } else if (b_suffix) {
                // Contract axes are last → B is naturally (N, K), use trans
                trans_b = CBLAS_TRANS; ldb_b = K_int;
                b_data = (cd*)PyArray_DATA(b_pyarr);
            } else {
                // Fallback: transpose + contiguous copy
                npy_intp b_perm[32];
                for (int i = 0; i < n_con; i++) b_perm[i] = s.axes_r[i];
                for (int i = 0; i < n_r_keep; i++) b_perm[n_con + i] = r_keep_arr[i];
                PyArray_Dims b_perm_dims{b_perm, r_ndim};
                PyArrayObject* b_trans = (PyArrayObject*)PyArray_Transpose(b_pyarr, &b_perm_dims);
                if (!b_trans) { Py_DECREF(a_extra); Py_DECREF(a_pyarr); Py_DECREF(b_pyarr); throw py::error_already_set(); }
                b_extra = (PyArrayObject*)PyArray_ContiguousFromAny((PyObject*)b_trans, NPY_COMPLEX128, 0, 0);
                Py_DECREF(b_trans);
                if (!b_extra) { Py_DECREF(a_extra); Py_DECREF(a_pyarr); Py_DECREF(b_pyarr); throw py::error_already_set(); }
                trans_b = CBLAS_NO_TRANS; ldb_b = (int)N;
                b_data = (cd*)PyArray_DATA(b_extra);
            }

            // --- cblas_zgemm: C = op(A) * op(B) ---
            PyArrayObject* c_arr;
            if (M == 0 || K == 0 || N == 0) {
                npy_intp out_dims[32];
                for (int i = 0; i < n_l_keep; i++) out_dims[i] = a_sh[l_keep_arr[i]];
                for (int i = 0; i < n_r_keep; i++) out_dims[n_l_keep + i] = b_sh[r_keep_arr[i]];
                npy_intp out_size = 1;
                for (int i = 0; i < out_ndim; i++) out_size *= out_dims[i];
                c_arr = (PyArrayObject*)PyArray_SimpleNew(out_ndim, out_dims, NPY_COMPLEX128);
                std::memset(PyArray_DATA(c_arr), 0, out_size * sizeof(cd));
            } else {
                npy_intp out2d[2] = {M, N};
                c_arr = (PyArrayObject*)PyArray_SimpleNew(2, out2d, NPY_COMPLEX128);
                cd* c_data = (cd*)PyArray_DATA(c_arr);

                cd alpha_v{1.0, 0.0};
                cd beta_v{0.0, 0.0};
                cblas_zgemm(CBLAS_ROW_MAJOR, trans_a, trans_b,
                            (int)M, (int)N, K_int, &alpha_v,
                            a_data, lda_a, b_data, ldb_b,
                            &beta_v, c_data, (int)N);
            }

            // Cleanup
            if (a_extra) Py_DECREF(a_extra);
            if (b_extra) Py_DECREF(b_extra);
            Py_DECREF(a_pyarr);
            Py_DECREF(b_pyarr);

            // --- Reshape C from 2D to multi-dimensional ---
            npy_intp out_dims[32];
            for (int i = 0; i < n_l_keep; i++) out_dims[i] = a_sh[l_keep_arr[i]];
            for (int i = 0; i < n_r_keep; i++) out_dims[n_l_keep + i] = b_sh[r_keep_arr[i]];

            if (out_ndim == 0) {
                // Scalar result - c_arr is already 0-d from above or needs handling
                PyArrayObject* scalar_arr = (PyArrayObject*)PyArray_SimpleNew(0, nullptr, NPY_COMPLEX128);
                if (M > 0 && K > 0 && N > 0)
                    *((cd*)PyArray_DATA(scalar_arr)) = *((cd*)PyArray_DATA(c_arr));
                Py_DECREF(c_arr);
                temps[s.pi] = py::reinterpret_steal<py::object>((PyObject*)scalar_arr);
            } else {
                // Reshape from (M, N) 2D to (l_keep..., r_keep...) multi-D
                PyArray_Dims out_shape{out_dims, out_ndim};
                PyArrayObject* c_reshaped = (PyArrayObject*)PyArray_Newshape(c_arr, &out_shape, NPY_CORDER);
                Py_DECREF(c_arr);
                if (!c_reshaped) throw py::error_already_set();

                // Apply permutation if present
                if (!s.perm.empty()) {
                    npy_intp perm[32];
                    for (size_t i = 0; i < s.perm.size(); i++) perm[i] = s.perm[i];
                    PyArray_Dims perm_dims{perm, (int)s.perm.size()};
                    PyArrayObject* c_perm = (PyArrayObject*)PyArray_Transpose(c_reshaped, &perm_dims);
                    Py_DECREF(c_reshaped);
                    if (!c_perm) throw py::error_already_set();
                    temps[s.pi] = py::reinterpret_steal<py::object>((PyObject*)c_perm);
                } else {
                    temps[s.pi] = py::reinterpret_steal<py::object>((PyObject*)c_reshaped);
                }
            }

            } catch (...) {
                // C++ tensordot path failed (e.g. "repeated axis in transpose").
                // Fallback to np.tensordot which handles edge cases correctly.
                PyErr_Clear();
                py::object np_mod = py::module_::import("numpy");
                py::object np_tensordot = np_mod.attr("tensordot");
                py::tuple axes = py::make_tuple(
                    py::cast(s.axes_l), py::cast(s.axes_r));
                py::object result = np_tensordot(a_arr, b_arr, axes);
                if (!s.perm.empty()) {
                    py::object np_transpose = np_mod.attr("transpose");
                    result = np_transpose(result, py::cast(s.perm));
                }
                temps[s.pi] = std::move(result);
            }
        }

        return std::move(temps[steps.back().pi]);
    }, py::arg("arrays"), py::arg("plan"),
    "Execute SSA contraction plan via numpy C API transpose + cblas_zgemm");

    // ── execute_ssa_native: pure C++ intermediates (no per-step numpy calls) ──
    // All intermediate tensors stored as raw C buffers (std::vector<cd>).
    // Only numpy interaction at input (extract data*) and output (wrap result).

    m.def("execute_ssa_native", [](
        const std::vector<py::object>& arrays,
        const std::vector<py::object>& plan
    ) -> py::object {
        using cd = std::complex<double>;
        const cd alpha{1.0, 0.0};
        const cd beta{0.0, 0.0};

        // ── RawTensor: holds data in raw C buffer ──
        struct RawTensor {
            cd* data = nullptr;
            std::vector<npy_intp> shape;
            int ndim = 0;
            std::vector<cd> owned;  // if non-empty, data = owned.data()

            npy_intp total() const {
                npy_intp s = 1;
                for (int i = 0; i < ndim; i++) s *= shape[i];
                return s;
            }
        };

        // ── Simple allocator: always fresh, no pool ──
        struct NoPool {
            void release(RawTensor& t) {
                std::vector<cd>().swap(t.owned);  // guaranteed release
                t.data = nullptr;
                t.shape.clear();
                t.ndim = 0;
            }
 };

        // ── Generic transpose for raw buffers ──
        auto transpose_raw = [](const cd* src, const npy_intp* src_shape, int src_ndim,
                                const npy_intp* perm, int perm_ndim, cd* dst) {
            // Compute source strides (row-major)
            npy_intp src_strides[32];
            src_strides[src_ndim - 1] = 1;
            for (int i = src_ndim - 2; i >= 0; i--)
                src_strides[i] = src_strides[i + 1] * src_shape[i + 1];

            // Destination shape and strides
            npy_intp dst_shape[32];
            for (int i = 0; i < perm_ndim; i++) dst_shape[i] = src_shape[perm[i]];
            npy_intp dst_strides[32];
            dst_strides[perm_ndim - 1] = 1;
            for (int i = perm_ndim - 2; i >= 0; i--)
                dst_strides[i] = dst_strides[i + 1] * dst_shape[i + 1];

            npy_intp total = 1;
            for (int i = 0; i < src_ndim; i++) total *= src_shape[i];

            // Decode flat index → multi-index → permute → encode
            for (npy_intp flat = 0; flat < total; flat++) {
                npy_intp rem = flat;
                npy_intp src_idx[32];
                for (int i = 0; i < src_ndim; i++) {
                    src_idx[i] = rem / src_strides[i];
                    rem %= src_strides[i];
                }
                npy_intp dst_flat = 0;
                for (int i = 0; i < perm_ndim; i++)
                    dst_flat += src_idx[(int)perm[i]] * dst_strides[i];
                dst[dst_flat] = src[flat];
            }
        };

        // ── Phase 0: Parse plan ──
        struct Step {
            int pi, li, ri;
            std::vector<int> axes_l, axes_r, perm;
            bool is_tensordot;
            std::string einsum_eq;
            py::object step3;  // for einsum fallback
        };
        std::vector<Step> steps;
        int max_idx = (int)arrays.size() - 1;
        steps.reserve(plan.size());
        for (const auto& step_obj : plan) {
            py::tuple step = py::cast<py::tuple>(step_obj);
            Step s;
            s.pi = py::cast<int>(step[0]);
            s.li = py::cast<int>(step[1]);
            s.ri = py::cast<int>(step[2]);
            max_idx = std::max({max_idx, s.pi, s.li, s.ri});
            s.step3 = step[3];

            // Try to parse as tensordot
            try {
                py::tuple axes_sub = py::cast<py::tuple>(step[3]);
                py::tuple al = py::cast<py::tuple>(axes_sub[0]);
                py::tuple ar = py::cast<py::tuple>(axes_sub[1]);
                s.axes_l.reserve(al.size());
                s.axes_r.reserve(ar.size());
                for (int i = 0; i < (int)al.size(); i++)
                    s.axes_l.push_back(py::cast<int>(al[i]));
                for (int i = 0; i < (int)ar.size(); i++)
                    s.axes_r.push_back(py::cast<int>(ar[i]));
                s.is_tensordot = true;
            } catch (...) {
                s.is_tensordot = false;
                try {
                    py::tuple arg_tuple = py::cast<py::tuple>(step[3]);
                    s.einsum_eq = py::cast<std::string>(arg_tuple[0]);
                } catch (...) {}
            }

            py::tuple pt = py::cast<py::tuple>(step[4]);
            s.perm.reserve(pt.size());
            for (int i = 0; i < (int)pt.size(); i++)
                s.perm.push_back(py::cast<int>(pt[i]));
            steps.push_back(std::move(s));
        }

        // ── Phase 1: Extract raw data from input numpy arrays ──
        std::vector<RawTensor> temps(max_idx + 1);
        NoPool pool;

        // Store numpy array refs for input arrays (prevent GC during execution)
        std::vector<py::object> input_refs(arrays.size());
        for (int i = 0; i < (int)arrays.size(); i++) {
            PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(
                arrays[i].ptr(), NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
            if (!arr) throw py::error_already_set();
            temps[i].data = (cd*)PyArray_DATA(arr);
            temps[i].ndim = PyArray_NDIM(arr);
            npy_intp* dims = PyArray_DIMS(arr);
            temps[i].shape.assign(dims, dims + PyArray_NDIM(arr));
            input_refs[i] = py::reinterpret_borrow<py::object>((PyObject*)arr);
        }

        // ── Helper: convert RawTensor to numpy (for einsum fallback) ──
        auto raw_to_numpy = [](RawTensor& t) -> py::object {
            if (t.ndim == 0) {
                py::array_t<cd> scalar;
                *static_cast<cd*>(scalar.request().ptr) = t.data[0];
                return std::move(scalar);
            }
            npy_intp* dims = t.shape.data();
            PyArrayObject* arr = (PyArrayObject*)PyArray_SimpleNew(
                t.ndim, dims, NPY_COMPLEX128);
            if (!arr) throw py::error_already_set();
            std::memcpy(PyArray_DATA(arr), t.data, t.total() * sizeof(cd));
            return py::reinterpret_steal<py::object>((PyObject*)arr);
        };

        // ── Helper: convert numpy to RawTensor ──
        auto numpy_to_raw = [](py::object np_arr) -> RawTensor {
            PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(
                np_arr.ptr(), NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
            if (!arr) throw py::error_already_set();
            RawTensor t;
            t.ndim = PyArray_NDIM(arr);
            npy_intp* dims = PyArray_DIMS(arr);
            t.shape.assign(dims, dims + PyArray_NDIM(arr));
            npy_intp sz = t.total();
            t.owned.resize(sz);
            std::memcpy(t.owned.data(), PyArray_DATA(arr), sz * sizeof(cd));
            t.data = t.owned.data();
            Py_DECREF(arr);
            return t;
        };

        // ── Helper: check if axes form sorted contiguous block ──
        auto is_sorted_block = [](const std::vector<int>& v) -> bool {
            if (v.empty()) return true;
            for (size_t i = 1; i < v.size(); i++)
                if (v[i] != v[0] + (int)i) return false;
            return true;
        };

        // ── Phase 2: SSA contraction loop ──
        for (size_t step_i = 0; step_i < steps.size(); step_i++) {
            const auto& s = steps[step_i];
            // Single-operand step (ri == -1)
            if (s.ri == -1) {
                if (!s.einsum_eq.empty()) {
                    py::object src_np = raw_to_numpy(temps[s.li]);
                    py::object np_einsum = py::module_::import("numpy").attr("einsum");
                    py::object result = np_einsum(s.einsum_eq, src_np);
                    pool.release(temps[s.li]);
                    temps[s.pi] = numpy_to_raw(std::move(result));
                }
                continue;
            }

            // Check einsum vs tensordot
            if (!s.is_tensordot) {
                py::object a_np = raw_to_numpy(temps[s.li]);
                py::object b_np = raw_to_numpy(temps[s.ri]);
                py::object np_einsum = py::module_::import("numpy").attr("einsum");
                py::object result = np_einsum(s.einsum_eq, a_np, b_np);
                pool.release(temps[s.li]);
                pool.release(temps[s.ri]);
                temps[s.pi] = numpy_to_raw(std::move(result));
                continue;
            }

            int l_ndim = temps[s.li].ndim;
            int r_ndim = temps[s.ri].ndim;
            npy_intp* a_sh = temps[s.li].shape.data();
            npy_intp* b_sh = temps[s.ri].shape.data();
            int n_con = (int)s.axes_l.size();

            // Compute keep dims
            int l_keep_arr[32], r_keep_arr[32];
            int n_l_keep = 0, n_r_keep = 0;
            for (int i = 0; i < l_ndim; i++) {
                bool found = false;
                for (int j = 0; j < n_con; j++)
                    if (s.axes_l[j] == i) { found = true; break; }
                if (!found) l_keep_arr[n_l_keep++] = i;
            }
            for (int i = 0; i < r_ndim; i++) {
                bool found = false;
                for (int j = 0; j < n_con; j++)
                    if (s.axes_r[j] == i) { found = true; break; }
                if (!found) r_keep_arr[n_r_keep++] = i;
            }

            npy_intp M = 1, K = 1, N = 1;
            for (int i = 0; i < n_l_keep; i++) M *= a_sh[l_keep_arr[i]];
            for (int i = 0; i < n_con; i++) K *= a_sh[s.axes_l[i]];
            for (int i = 0; i < n_r_keep; i++) N *= b_sh[r_keep_arr[i]];
            int K_int = (int)K;
            int out_ndim = n_l_keep + n_r_keep;

            // Sort axes together
            std::vector<int> sort_idx(n_con);
            std::iota(sort_idx.begin(), sort_idx.end(), 0);
            std::sort(sort_idx.begin(), sort_idx.end(),
                [&](int a, int b) { return s.axes_l[a] < s.axes_l[b]; });
            std::vector<int> sorted_al(n_con), sorted_ar(n_con);
            for (int i = 0; i < n_con; i++) {
                sorted_al[i] = s.axes_l[sort_idx[i]];
                sorted_ar[i] = s.axes_r[sort_idx[i]];
            }

            // Zero-copy fast path checks
            cd* a_data_ptr;
            int lda_a;
            int trans_a;
            std::vector<cd> a_buf;
            py::object a_extra_py, b_extra_py;  // guard numpy refs for fallback path

            bool a_suffix = !sorted_al.empty() && sorted_al.back() == l_ndim - 1 && is_sorted_block(sorted_al);
            bool a_prefix = !sorted_al.empty() && sorted_al[0] == 0 && is_sorted_block(sorted_al);

            if (a_suffix) {
                trans_a = CBLAS_NO_TRANS; lda_a = K_int;
                a_data_ptr = temps[s.li].data;
            } else if (a_prefix) {
                trans_a = CBLAS_TRANS; lda_a = (int)M;
                a_data_ptr = temps[s.li].data;
            } else {
                // Fallback: wrap raw data in numpy (zero-copy), transpose, contiguous copy
                PyArrayObject* a_pyarr = (PyArrayObject*)PyArray_SimpleNewFromData(
                    temps[s.li].ndim, temps[s.li].shape.data(), NPY_COMPLEX128, temps[s.li].data);
                npy_intp a_perm[32];
                for (int i = 0; i < n_l_keep; i++) a_perm[i] = l_keep_arr[i];
                for (int i = 0; i < n_con; i++) a_perm[n_l_keep + i] = s.axes_l[i];
                PyArray_Dims a_perm_dims{a_perm, l_ndim};
                PyArrayObject* a_trans = (PyArrayObject*)PyArray_Transpose(a_pyarr, &a_perm_dims);
                PyArrayObject* a_cont = (PyArrayObject*)PyArray_FROM_OTF(
                    (PyObject*)a_trans, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
                trans_a = CBLAS_NO_TRANS; lda_a = K_int;
                a_data_ptr = (cd*)PyArray_DATA(a_cont);
                Py_DECREF(a_trans);
                Py_DECREF(a_pyarr);
                // Keep a_cont alive until after GEMM — stored in a_pyobj_guard
                a_extra_py = py::reinterpret_borrow<py::object>((PyObject*)a_cont);
            }

            cd* b_data_ptr;
            int ldb_b;
            int trans_b;
            std::vector<cd> b_buf;

            bool b_prefix = !sorted_ar.empty() && sorted_ar[0] == 0 && is_sorted_block(sorted_ar);
            bool b_suffix = !sorted_ar.empty() && sorted_ar.back() == r_ndim - 1 && is_sorted_block(sorted_ar);

            if (b_prefix) {
                trans_b = CBLAS_NO_TRANS; ldb_b = (int)N;
                b_data_ptr = temps[s.ri].data;
            } else if (b_suffix) {
                trans_b = CBLAS_TRANS; ldb_b = K_int;
                b_data_ptr = temps[s.ri].data;
            } else {
                PyArrayObject* b_pyarr = (PyArrayObject*)PyArray_SimpleNewFromData(
                    temps[s.ri].ndim, temps[s.ri].shape.data(), NPY_COMPLEX128, temps[s.ri].data);
                npy_intp b_perm[32];
                for (int i = 0; i < n_con; i++) b_perm[i] = s.axes_r[i];
                for (int i = 0; i < n_r_keep; i++) b_perm[n_con + i] = r_keep_arr[i];
                PyArray_Dims b_perm_dims{b_perm, r_ndim};
                PyArrayObject* b_trans = (PyArrayObject*)PyArray_Transpose(b_pyarr, &b_perm_dims);
                PyArrayObject* b_cont = (PyArrayObject*)PyArray_FROM_OTF(
                    (PyObject*)b_trans, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
                trans_b = CBLAS_NO_TRANS; ldb_b = (int)N;
                b_data_ptr = (cd*)PyArray_DATA(b_cont);
                Py_DECREF(b_trans);
                Py_DECREF(b_pyarr);
                b_extra_py = py::reinterpret_borrow<py::object>((PyObject*)b_cont);
            }

            // Allocate output buffer (local, NOT through pool)
            npy_intp out_size = (M > 0 && K > 0 && N > 0) ? M * N : 0;
            std::vector<cd> out_buf(std::max<npy_intp>(out_size, 1));
            cd* c_data = out_buf.data();

            // GEMM
            if (M > 0 && K > 0 && N > 0) {
                scipy_cblas_zgemm(CBLAS_ROW_MAJOR, trans_a, trans_b,
                    (int)M, (int)N, K_int, &alpha,
                    a_data_ptr, lda_a, b_data_ptr, ldb_b,
                    &beta, c_data, (int)N);
            } else {
                std::memset(c_data, 0, out_buf.size() * sizeof(cd));
            }

            // Release numpy refs from fallback path (after GEMM to keep data alive)
            a_extra_py = py::none();
            b_extra_py = py::none();

            // Compute output shape
            npy_intp out_dims[32];
            for (int i = 0; i < n_l_keep; i++) out_dims[i] = a_sh[l_keep_arr[i]];
            for (int i = 0; i < n_r_keep; i++) out_dims[n_l_keep + i] = b_sh[r_keep_arr[i]];

            // Move result into temps (local buffer → owned by temps[s.pi])
            if (!s.perm.empty()) {
                // Use numpy transpose for output permutation (C-optimized)
                npy_intp shape2d[2] = {M, N};
                PyArrayObject* c_arr = (PyArrayObject*)PyArray_SimpleNew(2, shape2d, NPY_COMPLEX128);
                std::memcpy(PyArray_DATA(c_arr), c_data, (size_t)(M * N) * sizeof(cd));
                PyArray_Dims out_shape{out_dims, out_ndim};
                PyArrayObject* c_reshaped = (PyArrayObject*)PyArray_Newshape(c_arr, &out_shape, NPY_CORDER);
                Py_DECREF(c_arr);
                std::vector<npy_intp> perm_npy(s.perm.begin(), s.perm.end());
                PyArray_Dims perm_dims{perm_npy.data(), (int)perm_npy.size()};
                PyArrayObject* c_perm = (PyArrayObject*)PyArray_Transpose(c_reshaped, &perm_dims);
                Py_DECREF(c_reshaped);
                PyArrayObject* c_cont = (PyArrayObject*)PyArray_FROM_OTF(
                    (PyObject*)c_perm, NPY_COMPLEX128, NPY_ARRAY_IN_ARRAY);
                Py_DECREF(c_perm);
                npy_intp perm_sz = out_size;
                temps[s.pi].owned.resize(perm_sz);
                std::memcpy(temps[s.pi].owned.data(), PyArray_DATA(c_cont), perm_sz * sizeof(cd));
                temps[s.pi].data = temps[s.pi].owned.data();
                temps[s.pi].ndim = PyArray_NDIM(c_cont);
                npy_intp* pdims = PyArray_DIMS(c_cont);
                temps[s.pi].shape.assign(pdims, pdims + PyArray_NDIM(c_cont));
                Py_DECREF(c_cont);
            } else {
                temps[s.pi].owned = std::move(out_buf);
                temps[s.pi].data = temps[s.pi].owned.data();
                temps[s.pi].shape.assign(out_dims, out_dims + out_ndim);
            }
            temps[s.pi].ndim = out_ndim;

            // Release consumed inputs
            pool.release(temps[s.li]);
            pool.release(temps[s.ri]);
        }

        // ── Phase 3: Convert final result to numpy ──
        RawTensor& final_t = temps[steps.back().pi];
        npy_intp final_size = final_t.total();
        py::object result;

        if (final_t.ndim == 0) {
            py::array_t<cd> scalar;
            *static_cast<cd*>(scalar.request().ptr) = final_t.data[0];
            result = std::move(scalar);
        } else {
            npy_intp* dims = final_t.shape.data();
            PyArrayObject* arr = (PyArrayObject*)PyArray_SimpleNew(
                final_t.ndim, dims, NPY_COMPLEX128);
            if (!arr) throw py::error_already_set();
            std::memcpy(PyArray_DATA(arr), final_t.data, final_size * sizeof(cd));
            result = py::reinterpret_steal<py::object>((PyObject*)arr);
        }

        return result;

    }, py::arg("arrays"), py::arg("plan"),
    "Execute SSA contraction plan with pure C++ intermediates (no per-step numpy)");
}
