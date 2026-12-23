// driver_gemm.cu -- PP26 HW4-a driver. Do not modify; the judge uses its own copy.
//
// usage: ./hw4a <case file> [--dump <file>]
//
// Reads a case, generates the input data on the GPU, calls pp_gemm_init, one
// warm-up pp_gemm on separate data, then three timed pp_gemm calls, and checks
// every output against an FP64 reference. The last line of output is
//   RESULT case=<name> status=<AC|WA|TLE|RE> err=... at=(batch,i,j) time_ms=... limit_ms=... workspace_mib=...
// --dump writes the three outputs to a file instead of checking them (used by the judge).

#include <hip/hip_runtime.h>
#include "driver_common.hiph"

using namespace ppd;

static const size_t kWorkspaceLimit = 4ull << 30;

int main(int argc, char **argv) {
    const char *case_path = nullptr, *dump_path = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
        else if (!case_path) case_path = argv[i];
        else { fprintf(stderr, "usage: %s <case file> [--dump <file>]\n", argv[0]); return 64; }
    }
    if (!case_path) { fprintf(stderr, "usage: %s <case file> [--dump <file>]\n", argv[0]); return 64; }
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);   // load all kernels up front so code memory is in the baseline

    g_case_name = case_basename(case_path);
    KV kv = read_case_file(case_path);
    GemmCase c = parse_gemm_case(kv, g_case_name);
    print_gemm_case(c, stdout);
    fflush(stdout);

    PPD_CK(hipSetDevice(0));
    PPD_CK(hipFree(0));
    hipStream_t stream;
    PPD_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    GemmBufs warm, bufs;
    gemm_alloc(c, warm);
    gemm_alloc(c, bufs);
    GemmRef ref;
    gemm_ref_alloc(c, ref);   // also holds scratch used by the value scan
    DumpWriter dump;
    size_t out_bytes = c.gC.total() * dtype_size(c.d.typeC);
    if (dump_path) dump.open(dump_path, "gemm", out_bytes, c.seed);

    gemm_inputs(c, warm, 0, 1);
    gemm_inputs(c, bufs, 1, 1);
    for (int which = 0; which < 3; which++) {
        const void *p = which == 0 ? bufs.A : which == 1 ? bufs.B : bufs.C;
        const Geo &g = which == 0 ? c.gA : which == 1 ? c.gB : c.gC;
        if (which == 2 && c.distC.kind == D_NONE) continue;
        ScanCounts sc = scan_values(p, which == 2 ? c.d.typeC : c.d.typeAB, g, ref.scratch);
        if (sc.nonfinite) fail_case("generated data contains %llu non-finite values", sc.nonfinite);
    }
    if (!dump.active()) gemm_ref_compute(c, bufs, ref);
    PPD_CK(hipDeviceSynchronize());

    WorkspaceSampler ws;
    ws.start();
    int rc = pp_gemm_init();
    PPD_CK(hipDeviceSynchronize());
    if (rc) { char b[64]; snprintf(b, sizeof b, "returned %d", rc); fail_runtime("pp_gemm_init", b); }

    pp_gemm_desc desc = c.d;
    rc = pp_gemm(&desc, warm.A, warm.B, warm.C, stream);
    PPD_CK(hipDeviceSynchronize());
    if (rc) { char b[64]; snprintf(b, sizeof b, "warm-up returned %d", rc); fail_runtime("pp_gemm", b); }

    double t[3];
    CheckResult worst{true, 0.0, "", ""};
    for (int run = 1; run <= 3; run++) {
        if (run > 1) gemm_inputs(c, bufs, 1, run);
        PPD_CK(hipDeviceSynchronize());
        desc = c.d;
        double t0 = now_ms();
        rc = pp_gemm(&desc, bufs.A, bufs.B, bufs.C, stream);
        hipError_t e = hipDeviceSynchronize();
        t[run - 1] = now_ms() - t0;
        if (e != hipSuccess) fail_runtime("pp_gemm", hipGetErrorString(e));
        if (rc) { char b[64]; snprintf(b, sizeof b, "run %d returned %d", run, rc); fail_runtime("pp_gemm", b); }
        if (dump.active()) {
            dump.write(bufs.C);
        } else {
            CheckResult r = gemm_check(c, ref, bufs.C, run);
            printf("run %d: %.3f ms, max err %.3e at %s\n", run, t[run - 1], r.err, r.where.empty() ? "-" : r.where.c_str());
            if (worst.pass && (!r.pass || r.err > worst.err)) worst = r;
        }
    }
    pp_gemm_finalize();
    size_t ws_bytes = ws.stop();
    dump.close();

    double med = median3(t[0], t[1], t[2]);
    printf("time: %.3f %.3f %.3f ms, median %.3f ms, limit %.3f ms\n", t[0], t[1], t[2], med, c.time_limit_ms);
    printf("workspace: %.1f MiB (limit %.0f MiB)\n", ws_bytes / 1048576.0, kWorkspaceLimit / 1048576.0);
    const char *status;
    std::string reason = worst.reason;
    if (dump_path) status = "DONE";
    else if (!worst.pass) status = "WA";
    else if (ws_bytes > kWorkspaceLimit) { status = "WA"; reason = "workspace exceeded"; }
    else if (med > c.time_limit_ms) status = "TLE";
    else status = "AC";
    if (dump_path && ws_bytes > kWorkspaceLimit) reason = "workspace exceeded";
    print_result(status, c.name, dump_path ? 0.0 : worst.err, worst.where, med, c.time_limit_ms, ws_bytes, reason);
    return 0;
}
