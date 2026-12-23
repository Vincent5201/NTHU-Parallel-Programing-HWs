// driver_attn.cu -- PP26 HW4-b driver. Do not modify; the judge uses its own copy.
//
// usage: ./hw4b <case file> [--dump <file>]
//
// Same procedure as driver_gemm.cu: pp_attn_init, one warm-up call on separate
// data, three timed calls, every output checked against an FP64 reference.
// The last line of output is
//   RESULT case=<name> status=<AC|WA|TLE|RE> err=... at=(b,i,c) time_ms=... limit_ms=... workspace_mib=...

#include <hip/hip_runtime.h>
#include "driver_common.hiph"
#include "pp_attn.h"

using namespace ppd;

static const size_t kWorkspaceLimit = 1ull << 30;

int main(int argc, char **argv) {
    const char *case_path = nullptr, *dump_path = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
        else if (!case_path) case_path = argv[i];
        else { fprintf(stderr, "usage: %s <case file> [--dump <file>]\n", argv[0]); return 64; }
    }
    if (!case_path) { fprintf(stderr, "usage: %s <case file> [--dump <file>]\n", argv[0]); return 64; }
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);

    g_case_name = case_basename(case_path);
    KV kv = read_case_file(case_path);
    AttnCase c = parse_attn_case(kv, g_case_name);
    print_attn_case(c, stdout);
    fflush(stdout);

    PPD_CK(hipSetDevice(0));
    PPD_CK(hipFree(0));
    hipStream_t stream;
    PPD_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    AttnBufs warm, bufs;
    attn_alloc(c, warm);
    attn_alloc(c, bufs);
    AttnRef ref;
    attn_ref_alloc(c, ref);
    DumpWriter dump;
    size_t out_bytes = c.gO.total() * dtype_size(c.d.dtype);
    if (dump_path) dump.open(dump_path, "attn", out_bytes, c.seed);

    attn_inputs(c, warm, 0, 1);
    attn_inputs(c, bufs, 1, 1);
    const void *ins[3] = {bufs.Q, bufs.K, bufs.V};
    const Geo *geos[3] = {&c.gQ, &c.gK, &c.gV};
    for (int w = 0; w < 3; w++) {
        ScanCounts sc = scan_values(ins[w], c.d.dtype, *geos[w], ref.scratch);
        if (sc.nonfinite) fail_case("generated data contains %llu non-finite values", sc.nonfinite);
    }
    if (!dump.active()) attn_ref_compute(c, bufs, ref);
    PPD_CK(hipDeviceSynchronize());

    WorkspaceSampler ws;
    ws.start();
    int rc = pp_attn_init();
    PPD_CK(hipDeviceSynchronize());
    if (rc) { char b[64]; snprintf(b, sizeof b, "returned %d", rc); fail_runtime("pp_attn_init", b); }

    pp_attn_desc desc = c.d;
    rc = pp_attention(&desc, warm.Q, warm.K, warm.V, warm.O, stream);
    PPD_CK(hipDeviceSynchronize());
    if (rc) { char b[64]; snprintf(b, sizeof b, "warm-up returned %d", rc); fail_runtime("pp_attention", b); }

    double t[3];
    CheckResult worst{true, 0.0, "", ""};
    for (int run = 1; run <= 3; run++) {
        if (run > 1) attn_inputs(c, bufs, 1, run);
        PPD_CK(hipDeviceSynchronize());
        desc = c.d;
        double t0 = now_ms();
        rc = pp_attention(&desc, bufs.Q, bufs.K, bufs.V, bufs.O, stream);
        hipError_t e = hipDeviceSynchronize();
        t[run - 1] = now_ms() - t0;
        if (e != hipSuccess) fail_runtime("pp_attention", hipGetErrorString(e));
        if (rc) { char b[64]; snprintf(b, sizeof b, "run %d returned %d", run, rc); fail_runtime("pp_attention", b); }
        if (dump.active()) {
            dump.write(bufs.O);
        } else {
            CheckResult r = attn_check(c, ref, bufs.O, run);
            printf("run %d: %.3f ms, max err %.3e at %s\n", run, t[run - 1], r.err, r.where.empty() ? "-" : r.where.c_str());
            if (worst.pass && (!r.pass || r.err > worst.err)) worst = r;
        }
    }
    pp_attn_finalize();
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
