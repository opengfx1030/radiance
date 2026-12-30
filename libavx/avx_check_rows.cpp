/* avx_check_rows.cpp -- embed_lookup_q over a file-backed table, as a model serves it.
 *
 * The geometry table checks the op against libref over a heap buffer. A table in a container is
 * read differently: through a shared row cache, direct file reads for misses and a reader thread
 * one call ahead (avx_ngram.cpp). The failures there are about which bytes arrive (a slot claimed
 * twice, a row decoded from a slot taken over, a wait on an abandoned claim), and libref has no
 * such path, so the reference is the file's own bytes.
 *
 * Two threads act as ranks 0 and 1 of 2 over the same ids, released together, so each claims rows,
 * waits on the other's claims and meets its own claim again when an id repeats. Half the ids come
 * from a small hot set; the rest from a table four times the cache's 2^19 rows, so sets fill and
 * rows are evicted while the other thread may be reading them. Each call also passes the next
 * call's ids as `ahead`, so the reader thread races both ranks.
 *
 * Each output row is compared bit for bit with the file's bytes through the call's scale; a padding
 * id must give a zero row. Rows are 40 codes, so the AVX-512 decode runs one 32-code step plus a
 * masked tail. Direct reads align to the filesystem's reported DIO alignment (ext4, XFS) or to its
 * block size where none is reported (btrfs, tmpfs since Linux 6.6); the case reports which.
 *
 * Each table is written once per process under a name of its own (mkostemp), stays mapped for the
 * rest of the process and is unlinked once the gather has opened it: the ISA levels share the file
 * reads and differ only in the decode. */
#include "avx_check.h"
#include "avx_rows.h"

#include <barrier>
#include <cerrno>
#include <cstring>
#include <map>
#include <thread>

#include <cstddef>

#include <dirent.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/io_uring.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__linux__) && !defined(STATX_DIOALIGN)
#define STATX_DIOALIGN 0x00002000U
struct rad_statx_61 {
    uint32_t stx_mask, stx_blksize; uint64_t stx_attributes;
    uint32_t stx_nlink, stx_uid, stx_gid; uint16_t stx_mode, _p0;
    uint64_t stx_ino, stx_size, stx_blocks, stx_attributes_mask;
    uint64_t _t[8];
    uint32_t stx_rdev_major, stx_rdev_minor, stx_dev_major, stx_dev_minor;
    uint64_t stx_mnt_id;
    uint32_t stx_dio_mem_align, stx_dio_offset_align;
    uint64_t _p3[12];
};
static_assert(sizeof(rad_statx_61) == sizeof(struct statx));
static inline uint32_t rad_stx_dio_offset_align(const struct statx& sx) {
    rad_statx_61 u{}; std::memcpy(&u, &sx, sizeof u); return u.stx_dio_offset_align;
}
#elif defined(__linux__)
static inline uint32_t rad_stx_dio_offset_align(const struct statx& sx) { return sx.stx_dio_offset_align; }
#endif
#if defined(__linux__) && !defined(IORING_SETUP_SINGLE_ISSUER)
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#if defined(__linux__) && !defined(IORING_SETUP_DEFER_TASKRUN)
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif

/* The errno of creating a ring as the gather does (avx_ngram.cpp: ReadRing::init), or 0. */
static int ring_probe() {
    io_uring_params p{};
    p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    const long ring = syscall(__NR_io_uring_setup, 4096, &p);
    if (ring < 0) return errno;
    ::close((int)ring);
    return 0;
}

/* Ring memory can count against the locked-memory limit, which every process of the user shares,
 * so a run beside other io_uring users can be refused one (ENOMEM) for a while. That is the
 * machine, not the gather: the cases name it and skip. */
static const char* const kRingMemory = "io_uring ring memory refused (ENOMEM); the locked-memory "
                                       "limit is shared with this user's other processes";

/* embed_lookup_q's init must accept a process that cannot create an io_uring ring and say why its
 * table reads are slower (Docker's default seccomp profile returns EPERM for io_uring_setup). A
 * child installs that refusal as a seccomp filter; init must then accept a bf16 gather (its table
 * read through synchronous pread instead of the ring), name the Docker option and the pread
 * fallback on stderr, and accept an f32 gather (read as memory). This process must then be accepted
 * whether a ring can be created or not, as in a build sandbox. */
bool ngram_init_case(const Lib& lib) {
    const char* what = "embed_lookup_q's init";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    if (!r || !r->init) {
        std::printf("  %s: the row has no init\n", what);
        return false;
    }
    RadParam bf16[2]{}, f32[2]{};
    bf16[0].key = f32[0].key = "n_embd";
    bf16[0].kind = f32[0].kind = RAD_P_INT;
    bf16[0].ival = f32[0].ival = 160;
    bf16[1].key = f32[1].key = "dtype";
    bf16[1].kind = f32[1].kind = RAD_P_STR;
    bf16[1].sval = "bf16";
    f32[1].sval = "f32";

    int out[2];
    if (::pipe(out) != 0) {
        std::printf("  %s: pipe: %s\n", what, std::strerror(errno));
        return false;
    }
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out[1], 2);
        ::close(out[0]);
        sock_filter f[] = {
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        };
        sock_fprog prog{ (unsigned short)(sizeof f / sizeof f[0]), f };
        if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
            ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0)
            ::_exit(3);
        void* inst = nullptr;
        const int a = r->init(bf16, 2, 0, 1, &inst);
        if (r->fini && inst) r->fini(inst);
        inst = nullptr;
        const int b = r->init(f32, 2, 0, 1, &inst);
        if (r->fini && inst) r->fini(inst);
        std::fflush(nullptr);
        ::_exit(a == RAD_OK && b == RAD_OK ? 0 : 1);
    }
    ::close(out[1]);
    std::string said;
    char buf[512];
    for (ssize_t k; (k = ::read(out[0], buf, sizeof buf)) > 0;) said.append(buf, (size_t)k);
    ::close(out[0]);
    int ws = 0;
    if (pid < 0 || ::waitpid(pid, &ws, 0) != pid || !WIFEXITED(ws)) {
        std::printf("  %s: the child did not run to the end\n", what);
        return false;
    }
    bool ok = true;
    if (WEXITSTATUS(ws) == 3) {
        std::printf("  %s, where io_uring is refused: SKIPPED -- no seccomp filter can be "
                    "installed here\n", what);
    } else if (WEXITSTATUS(ws) != 0 ||
               said.find("--security-opt seccomp=unconfined") == std::string::npos ||
               said.find("synchronous pread") == std::string::npos) {
        std::printf("  %s, where io_uring is refused: FAIL -- %s; it said: %s\n", what,
                    WEXITSTATUS(ws) ? "the statuses were wrong" : "the reason was not named",
                    said.c_str());
        ok = false;
    } else {
        std::printf("  %s, where io_uring is refused: accepted, naming the Docker option and "
                    "pread\n", what);
    }

    const bool here = ring_probe() == 0;
    void* inst = nullptr;
    const int st = r->init(bf16, 2, 0, 1, &inst);
    if (r->fini && inst) r->fini(inst);
    const bool right = st == RAD_OK;
    std::printf("  %s, in this process (io_uring %s): %s\n", what, here ? "available" : "refused",
                right ? "accepted" : "FAIL");
    return ok && right;
}

static uint64_t xorshift64(uint64_t& x) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}

static void build_e4m3_bf16_lut(uint16_t lut[256], float scale) {
    for (int b = 0; b < 256; ++b) lut[b] = rad_f32_to_bf16(rad_fp8e4m3_to_f32((uint8_t)b) * scale);
}

static RadTensor make_row_tensor(void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t st = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
    return t;
}

/* A table file, written and mapped once per process. */
namespace {
struct RowTable {
    enum { OK, SKIP, FAIL } state = FAIL;
    std::string path, note;       /* note: the skip or failure reason, or the read granule */
    const uint8_t* tab = nullptr;
    bool unlinked = false;
};
}  /* namespace */

static RowTable* row_table(const std::string& dir, bool bf16, int64_t V, int64_t rb) {
    static std::map<std::pair<std::string, bool>, RowTable> tables;
    const auto key = std::make_pair(dir, bf16);
    if (auto it = tables.find(key); it != tables.end()) return &it->second;
    RowTable& t = tables[key];

    /* A name of its own, so a concurrent run cannot truncate the file under this one's mapping. */
    std::string path = dir + "/rad-avx-check-rows.XXXXXX";
    uint64_t x = 0x9e3779b97f4a7c15ull;
    {
        const int fd = ::mkostemp(path.data(), O_CLOEXEC);
        if (fd < 0) { t.note = "cannot create " + path; return &t; }
        std::vector<uint64_t> chunk(1 << 16);
        bool wrote = true;
        for (int64_t done = 0; done < V * rb && wrote; done += (int64_t)(chunk.size() * 8)) {
            for (auto& w : chunk) w = xorshift64(x);
            const size_t want = (size_t)std::min<int64_t>(V * rb - done, (int64_t)chunk.size() * 8);
            wrote = ::write(fd, chunk.data(), want) == (ssize_t)want;
        }
        wrote = wrote && ::fsync(fd) == 0;
        ::close(fd);
        if (!wrote) { ::unlink(path.c_str()); t.note = "short write"; return &t; }
    }
    /* The gather refuses a filesystem without direct I/O (the O_DIRECT open fails, as on tmpfs
     * before Linux 6.6, or it reports a zero DIO alignment), so the case is skipped there. Every
     * other filesystem must work, with or without a reported alignment. */
    bool reported = false;
    {
        const int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        struct statx sx {};
        const bool dio = dfd >= 0 &&
                         ::statx(dfd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
                         !((sx.stx_mask & STATX_DIOALIGN) && rad_stx_dio_offset_align(sx) == 0);
        reported = (sx.stx_mask & STATX_DIOALIGN) != 0;
        if (dfd >= 0) ::close(dfd);
        if (!dio) {
            ::unlink(path.c_str());
            t.state = RowTable::SKIP;
            t.note = dir + " cannot do direct I/O";
            return &t;
        }
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd < 0 ? MAP_FAILED : mmap(nullptr, (size_t)(V * rb), PROT_READ, MAP_SHARED, fd, 0);
    if (fd >= 0) ::close(fd);
    if (map == MAP_FAILED) { ::unlink(path.c_str()); t.note = "mmap"; return &t; }
    /* The mapping stays for the life of the process. libavx resolves a table to its file once, by
     * the mapping's address range (avx_ngram.cpp: table_file), so no other file may be mapped at
     * these addresses while the process runs. */
    t.tab = static_cast<const uint8_t*>(map);
    t.path = path;
    t.note = reported ? "the alignment the filesystem reports"
                      : "no alignment reported, read by the block size";
    t.state = RowTable::OK;
    return &t;
}

bool row_gather_case(const Lib& lib, const std::string& dir, int64_t calls, uint64_t seed,
                     bool verbose, bool bf16) {
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    const char* what = bf16 ? "embed_lookup_q from a file, bf16 table"
        : "embed_lookup_q from a file";
    if (!r || !r->launch) {
        std::printf("  %s: no row\n", what);
        return false;
    }
    /* A bf16 table has twice the row bytes and no scale, so it exercises the cache and the reads
     * at a row size the E4M3 table never has. */
    /* Misses are io_uring reads. Where a sandbox forbids io_uring the gather refuses every call by
     * design, so the case is skipped with the reason. */
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    const int64_t n = 40, V = int64_t(1) << 21, M = 512, hot = 4096;
    const int64_t rb = bf16 ? 2 * n : n;
    const float scale = 0.375f;

    RowTable* rt = row_table(dir, bf16, V, rb);
    if (rt->state == RowTable::SKIP) {
        std::printf("  %s: SKIPPED -- %s\n", what, rt->note.c_str());
        return true;
    }
    if (rt->state != RowTable::OK) {
        std::printf("  %s: %s\n", what, rt->note.c_str());
        return false;
    }
    const char* granule = rt->note.c_str();
    const uint8_t* tab = rt->tab;
    uint64_t x = seed ? seed : 1;

    std::vector<int32_t> hotset((size_t)hot);
    for (auto& h : hotset) h = (int32_t)(xorshift64(x) % (uint64_t)V);
    std::vector<int32_t> ids((size_t)(calls * M));
    for (int64_t c = 0; c < calls; ++c)
        for (int64_t m = 0; m < M; ++m) {
            const uint64_t v = xorshift64(x);
            int32_t& id = ids[(size_t)(c * M + m)];
            if (m > 0 && v % 29 == 0)  id = ids[(size_t)(c * M + m - 1)];   /* repeated in a call */
            else if (v % 16 == 0)      id = -1;                             /* padding */
            else if (v % 16 < 8)       id = hotset[(v >> 8) % (uint64_t)hot];
            else                       id = (int32_t)((v >> 8) % (uint64_t)V);
        }
    uint16_t lut[256];
    build_e4m3_bf16_lut(lut, scale);

    std::barrier<> go(2);
    int64_t bad[2] = {0, 0}, refused[2] = {0, 0}, failed[2] = {0, 0};
    /* Each rank thread makes its own ring on its first call. */
    auto rank = [&](int rk) {
        uint16_t sc = rad_f32_to_bf16(scale);
        std::vector<uint16_t> out((size_t)(M * n));
        std::vector<RadTensor> ts = {
            make_row_tensor(nullptr, RAD_I32, {M}),
            make_row_tensor(const_cast<uint8_t*>(tab), bf16 ? RAD_BF16 : RAD_F8E4M3, {V, n}),
            make_row_tensor(bf16 ? nullptr : &sc, RAD_BF16, {1}),
            make_row_tensor(out.data(), RAD_BF16, {M, n}),
            make_row_tensor(nullptr, RAD_I32, {M}) };
        RadParam ps[3] = {};
        ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
        ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
        ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps; a.n_p = 3;
        a.rank = rk; a.world_size = 2;
        for (int64_t c = 0; c < calls; ++c) {
            ts[0].data = &ids[(size_t)(c * M)];
            /* The last call passes no `ahead` (absent operand). */
            ts[4].data = c + 1 < calls ? &ids[(size_t)((c + 1) * M)] : nullptr;
            std::fill(out.begin(), out.end(), (uint16_t)0xdead);
            go.arrive_and_wait();
            if (const int rc = r->launch(&a, nullptr); rc != RAD_OK) {
                ++refused[rk];
                if (rc != RAD_E_UNSUPPORTED) ++failed[rk];
                continue;
            }
            for (int64_t m = 0; m < M; ++m) {
                const int32_t id = ids[(size_t)(c * M + m)];
                for (int64_t i = 0; i < n; ++i) {
                    uint16_t want = 0;
                    if (id >= 0 && bf16) std::memcpy(&want, tab + ((int64_t)id * n + i) * 2, 2);
                    else if (id >= 0)    want = lut[tab[(int64_t)id * n + i]];
                    if (out[(size_t)(m * n + i)] != want) { ++bad[rk]; break; }
                }
            }
        }
    };
    auto race = [&] {
        bad[0] = bad[1] = refused[0] = refused[1] = failed[0] = failed[1] = 0;
        std::thread t0(rank, 0), t1(rank, 1);
        t0.join();
        t1.join();
    };
    /* Calls refused as unsupported with every delivered row right mean a ring the kernel would
     * not make. Under contention for ring memory the case runs again on fresh threads, which make
     * fresh rings, up to three times; it is skipped by name only if a probe saw ENOMEM meanwhile.
     * Refusals without that evidence fail. */
    bool pressure = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        race();
        const bool ring_refused = refused[0] + refused[1] && bad[0] + bad[1] == 0 &&
                                  failed[0] + failed[1] == 0;
        if (!ring_refused) break;
        if (ring_probe() == ENOMEM) pressure = true;
    }
    /* The gather holds its own descriptor from the first call on, so the name can go. */
    if (!rt->unlinked) {
        ::unlink(rt->path.c_str());
        rt->unlinked = true;
    }
    if (pressure && refused[0] + refused[1] && bad[0] + bad[1] + failed[0] + failed[1] == 0) {
        std::printf("  %s: SKIPPED -- %s\n", what, kRingMemory);
        return true;
    }

    const bool pass = bad[0] + bad[1] + refused[0] + refused[1] == 0;
    if (verbose || !pass)
        std::printf("  %s in %s (%s): %lld calls x 2 ranks, rows wrong %lld/%lld, "
                    "calls refused %lld/%lld %s\n", what, dir.c_str(), granule, (long long)calls,
                    (long long)bad[0], (long long)bad[1], (long long)refused[0],
                    (long long)refused[1], pass ? "ok" : "FAIL");
    else
        std::printf("  %s in %s (%s): %lld calls x 2 ranks, every row exact\n", what, dir.c_str(),
                    granule, (long long)calls);
    return pass;
}

/* A prefill's read-ahead, as the engine drives it: each call gathers one chunk of 65,536
 * rows (4096 tokens of 16 heads) and passes the following eight chunks as `ahead`, the window
 * moving on by one chunk a call, with both ranks passing the same lists. Each row the calls gather
 * must be read from the file about once: each window adds one chunk to what the reader was handed,
 * and what is read ahead must still be in the cache when its chunk is gathered. Handing each window
 * over whole queued every chunk eight times and read ahead the cache's whole 2^19 rows, so rows
 * were evicted before their chunk came and read again, and the reader went on reading after the
 * last call. avx_ngram_reads counts the rows read from table files once the reader is idle; the
 * table is row_gather_case's, so some rows are already cached and read less than once. */
bool row_ahead_case(const Lib& lib, const std::string& dir, bool verbose) {
    const char* what = "embed_lookup_q's read-ahead over a prefill";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    auto reads = (uint64_t (*)())dlsym(lib.h, "avx_ngram_reads");
    if (!r || !r->launch || !reads) {
        std::printf("  %s: %s\n", what, !reads ? "no avx_ngram_reads export" : "no row");
        return false;
    }
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    const int64_t n = 40, V = int64_t(1) << 21, M = 65536, chunks = 12, window = 8;
    RowTable* rt = row_table(dir, false, V, n);
    if (rt->state == RowTable::SKIP) {
        std::printf("  %s: SKIPPED -- %s\n", what, rt->note.c_str());
        return true;
    }
    if (rt->state != RowTable::OK) {
        std::printf("  %s: %s\n", what, rt->note.c_str());
        return false;
    }
    const uint8_t* tab = rt->tab;
    const float scale = 0.375f;
    uint64_t x = 0x2545f4914f6cdd1dull;
    std::vector<int32_t> ids((size_t)(chunks * M));
    for (auto& id : ids) id = (int32_t)(xorshift64(x) % (uint64_t)V);
    std::vector<int32_t> distinct(ids);
    std::sort(distinct.begin(), distinct.end());
    const int64_t U = std::unique(distinct.begin(), distinct.end()) - distinct.begin();
    uint16_t lut[256];
    build_e4m3_bf16_lut(lut, scale);
    const uint64_t before = reads();
    std::barrier<> go(2);
    int64_t bad[2] = {0, 0}, refused[2] = {0, 0};
    auto rank = [&](int rk) {
        uint16_t sc = rad_f32_to_bf16(scale);
        std::vector<uint16_t> out((size_t)(M * n));
        RadParam ps[3] = {};
        ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
        ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
        ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
        for (int64_t c = 0; c < chunks; ++c) {
            const int64_t na = std::min(window, chunks - 1 - c) * M;
            std::vector<RadTensor> ts = {
                make_row_tensor(&ids[(size_t)(c * M)], RAD_I32, {M}),
                make_row_tensor(const_cast<uint8_t*>(tab), RAD_F8E4M3, {V, n}),
                make_row_tensor(&sc, RAD_BF16, {1}),
                make_row_tensor(out.data(), RAD_BF16, {M, n}),
                make_row_tensor(na ? &ids[(size_t)((c + 1) * M)] : nullptr, RAD_I32, {na}) };
            RadArgs a{};
            a.t = ts.data(); a.n_t = (int)ts.size();
            a.p = ps; a.n_p = 3;
            a.rank = rk; a.world_size = 2;
            go.arrive_and_wait();
            if (r->launch(&a, nullptr) != RAD_OK) { ++refused[rk]; continue; }
            for (int64_t m = 0; m < M; ++m) {
                const uint8_t* row = tab + (int64_t)ids[(size_t)(c * M + m)] * n;
                for (int64_t i = 0; i < n; ++i)
                    if (out[(size_t)(m * n + i)] != lut[row[i]]) { ++bad[rk]; break; }
            }
        }
    };
    std::thread t0(rank, 0), t1(rank, 1);
    t0.join();
    t1.join();
    const uint64_t read = reads() - before;
    const bool exact = bad[0] + bad[1] + refused[0] + refused[1] == 0;
    const bool once = (int64_t)read <= U + U / 10;
    const bool pass = exact && once;
    std::printf("  %s in %s: %lld chunks of %lld rows x 2 ranks, %llu rows read for %lld distinct "
                "(%.2f each)%s%s\n", what, dir.c_str(), (long long)chunks, (long long)M,
                (unsigned long long)read, (long long)U, (double)read / (double)U,
                exact ? ", every row exact" : "", pass ? "" : " FAIL");
    if (!exact || verbose)
        std::printf("    rows wrong %lld/%lld, calls refused %lld/%lld\n", (long long)bad[0],
                    (long long)bad[1], (long long)refused[0], (long long)refused[1]);
    return pass;
}

static int count_open_fds() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent* e = ::readdir(d))
        if (e->d_name[0] != '.') ++n;
    ::closedir(d);
    return n;
}

/* Repeated init -> mmap -> gather (with read-ahead) -> fini -> munmap cycles alternating two
 * distinct files: verifies that avx_fini_ngram closes the O_DIRECT fd and unmaps the RowCache
 * (no FD leak across reloads) and that reusing the same VA never aliases the previous file. */
bool row_lifecycle_case(const Lib& lib, const std::string& dir, bool verbose) {
    const char* what = "embed_lookup_q init/fini lifecycle";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    if (!r || !r->init || !r->fini || !r->launch) {
        std::printf("  %s: row missing init/fini/launch\n", what);
        return false;
    }
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    constexpr int64_t n = 40, V = 4096, M = 64;
    const size_t bytes = (size_t)(V * n);
    const float scale = 0.5f;
    uint16_t lut[256];
    build_e4m3_bf16_lut(lut, scale);

    std::string paths[2];
    std::vector<uint8_t> data[2];
    for (int f = 0; f < 2; ++f) {
        paths[f] = dir + "/rad-avx-check-life.XXXXXX";
        const int fd = ::mkostemp(paths[f].data(), O_CLOEXEC);
        if (fd < 0) {
            for (int k = 0; k < f; ++k) ::unlink(paths[k].c_str());
            std::printf("  %s: mkostemp failed\n", what);
            return false;
        }
        data[f].resize(bytes);
        uint64_t x = f == 0 ? 0x1111222233334444ull : 0xaaaabbbbccccddddull;
        for (size_t i = 0; i < bytes; ++i) {
            /* Keep finite E4M3 codes (avoid 0x7f / 0xff NaN). */
            uint8_t v = (uint8_t)(xorshift64(x) & 0x7eu);
            data[f][i] = f == 0 ? v : (uint8_t)(v | 0x80u);
        }
        size_t off = 0;
        while (off < bytes) {
            const ssize_t w = ::write(fd, data[f].data() + off, bytes - off);
            if (w <= 0) {
                ::close(fd);
                for (int k = 0; k <= f; ++k) ::unlink(paths[k].c_str());
                std::printf("  %s: write failed\n", what);
                return false;
            }
            off += (size_t)w;
        }
        ::close(fd);
    }

    /* Probe O_DIRECT support once; skip if filesystem refuses O_DIRECT. */
    {
        const int dfd = ::open(paths[0].c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd < 0) {
            ::unlink(paths[0].c_str());
            ::unlink(paths[1].c_str());
            std::printf("  %s: SKIPPED -- %s has no O_DIRECT\n", what, dir.c_str());
            return true;
        }
        ::close(dfd);
    }

    const int fds_before = count_open_fds();
    int64_t bad = 0, failed = 0;

    RadParam init_p[2]{};
    init_p[0].key = "n_embd"; init_p[0].kind = RAD_P_INT; init_p[0].ival = n;
    init_p[1].key = "dtype";  init_p[1].kind = RAD_P_STR; init_p[1].sval = "bf16";

    for (int cyc = 0; cyc < 8; ++cyc) {
        const int f = cyc & 1;
        const int fd = ::open(paths[f].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { ++failed; break; }
        void* map = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { ++failed; break; }

        void* inst = nullptr;
        if (r->init(init_p, 2, 0, 1, &inst) != RAD_OK || !inst) {
            ::munmap(map, bytes);
            ++failed;
            break;
        }

        std::thread worker([&] {
            std::vector<int32_t> ids(M), ahead(M);
            for (int64_t m = 0; m < M; ++m) {
                ids[(size_t)m] = (int32_t)((cyc * 37 + m * 13) % V);
                ahead[(size_t)m] = (int32_t)((cyc * 37 + (m + M) * 13) % V);
            }
            uint16_t sc = rad_f32_to_bf16(scale);
            std::vector<uint16_t> out((size_t)(M * n), 0xdead);
            std::vector<RadTensor> ts = {
                make_row_tensor(ids.data(), RAD_I32, {M}),
                make_row_tensor(map, RAD_F8E4M3, {V, n}),
                make_row_tensor(&sc, RAD_BF16, {1}),
                make_row_tensor(out.data(), RAD_BF16, {M, n}),
                make_row_tensor(ahead.data(), RAD_I32, {M})
            };
            RadParam ps[3]{};
            ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
            ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
            ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
            RadArgs a{};
            a.t = ts.data(); a.n_t = (int)ts.size();
            a.p = ps; a.n_p = 3;
            a.rank = 0; a.world_size = 1;
            a.instance = inst;
            if (r->launch(&a, nullptr) != RAD_OK) { ++failed; return; }
            for (int64_t m = 0; m < M; ++m) {
                const uint8_t* row = data[f].data() + (size_t)ids[(size_t)m] * (size_t)n;
                for (int64_t i = 0; i < n; ++i)
                    if (out[(size_t)(m * n + i)] != lut[row[i]]) { ++bad; break; }
            }
        });
        worker.join();
        r->fini(inst);
        ::munmap(map, bytes);
    }

    ::unlink(paths[0].c_str());
    ::unlink(paths[1].c_str());
    const int fds_after = count_open_fds();
    const bool fd_ok = fds_before < 0 || fds_after <= fds_before;
    const bool pass = bad == 0 && failed == 0 && fd_ok;
    std::printf("  %s in %s: 8 alternating cycles, rows wrong %lld, failed %lld, fds %d -> %d %s\n",
                what, dir.c_str(), (long long)bad, (long long)failed, fds_before, fds_after,
                pass ? "ok" : "FAIL");
    if (!pass && verbose)
        std::printf("    expected fds_after <= fds_before and zero wrong/failed rows\n");
    return pass;
}

/* Eight-rank (world_size=8) concurrent embed_lookup_q stress pass over a file-backed E4M3 table:
 *   Phase A: 4 shared prefill chunks (M=16384, above DecodePool's parallel threshold) with `ahead`
 *            pointing to the next chunk on calls 0..2 and nullptr on call 3.
 *   Phase B: 8 back-to-back 100%-hit calls (M=16384, ahead=nullptr) over chunk 0, exercising the
 *            ReaderEpoch Dekker fast path and DecodePool::run_parallel under 8-rank contention.
 *   Phase C: 48 calls where ranks 0..3 read M=8192 from a 256-ID hot set and ranks 4..7 stream
 *            M=1024 from a set-colliding eviction pool (>= 1024 distinct IDs mapped onto the same
 *            64 RowCache sets, 512 total slots) so CLOCK evictions race active ReaderEpoch readers
 *            and DecodePool::run_parallel. Asserts phase_c_reads > 2 * pool_distinct. */
bool row_tp8_stress_case(const Lib& lib, const std::string& dir, bool verbose) {
    const char* what = "embed_lookup_q TP8 8-rank stress";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    auto reads = (uint64_t (*)())dlsym(lib.h, "avx_ngram_reads");
    if (!r || !r->launch || !r->init || !r->fini || !reads) {
        std::printf("  %s: %s\n", what, !reads ? "no avx_ngram_reads export" : "no row or init/fini");
        return false;
    }
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    constexpr int W = 8;
    const int64_t n = 40, V = int64_t(1) << 21;
    const size_t bytes = (size_t)(V * n);
    const float scale = 0.375f;
    /* Own temp file (not row_table()) so prior tests unlinking their path cannot break O_DIRECT
     * reopen when inst[rk] triggers the per-instance table_file lookup. */
    std::string path = dir + "/rad-avx-check-tp8.XXXXXX";
    {
        const int fd = ::mkostemp(path.data(), O_CLOEXEC);
        if (fd < 0) {
            std::printf("  %s: cannot create %s\n", what, path.c_str());
            return false;
        }
        uint64_t x = 0x7a2f1e9c3b5d8041ull;
        std::vector<uint64_t> chunk(1 << 16);
        bool wrote = true;
        for (size_t done = 0; done < bytes && wrote; done += chunk.size() * 8) {
            for (auto& w : chunk) w = xorshift64(x);
            const size_t want = std::min(bytes - done, chunk.size() * 8);
            wrote = ::write(fd, chunk.data(), want) == (ssize_t)want;
        }
        wrote = wrote && ::fsync(fd) == 0;
        ::close(fd);
        if (!wrote) {
            ::unlink(path.c_str());
            std::printf("  %s: short write\n", what);
            return false;
        }
    }
    {
        const int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        struct statx sx {};
        const bool dio = dfd >= 0 &&
                         ::statx(dfd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
                         !((sx.stx_mask & STATX_DIOALIGN) && rad_stx_dio_offset_align(sx) == 0);
        if (dfd >= 0) ::close(dfd);
        if (!dio) {
            ::unlink(path.c_str());
            std::printf("  %s: SKIPPED -- %s cannot do direct I/O\n", what, dir.c_str());
            return true;
        }
    }
    const int map_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    void* map = map_fd < 0 ? MAP_FAILED : ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, map_fd, 0);
    if (map_fd >= 0) ::close(map_fd);
    if (map == MAP_FAILED) {
        ::unlink(path.c_str());
        std::printf("  %s: mmap failed\n", what);
        return false;
    }
    const uint8_t* tab = static_cast<const uint8_t*>(map);
    uint16_t lut[256];
    build_e4m3_bf16_lut(lut, scale);
    uint16_t sc = rad_f32_to_bf16(scale);

    /* Phase A/B shared chunks: 4 x 16384 rows with periodic padding (-1). */
    constexpr int64_t kPrefillCalls = 4, kPrefillM = 16384, kHitCalls = 8;
    std::vector<int32_t> chunks((size_t)(kPrefillCalls * kPrefillM));
    for (int64_t c = 0; c < kPrefillCalls; ++c)
        for (int64_t m = 0; m < kPrefillM; ++m)
            chunks[(size_t)(c * kPrefillM + m)] =
                (m % 67 == 0) ? -1 : (int32_t)((0x100000 + c * kPrefillM + m) % V);

    /* Phase C set-colliding hot set (ranks 0..3) and eviction pool (ranks 4..7).
     * Uses avx_rows.h's shared RowCache geometry and hash. Because this dedicated mkostemp file is
     * mapped at offset 0 with voff == 0, avx_ngram.cpp's cache key `tf.off + (tab - tf.lo) +
     * (id - voff) * n` equals `(uint64_t)id * (uint64_t)n`. */
    constexpr int64_t kEvictCalls = 48, kHotM = 8192, kEvictM = 1024;
    constexpr int64_t kTargetSets = 64; /* 64 sets x avx::kRowCacheWays (8) = 512 cache slots */
    constexpr int64_t kMinPerSet  = 2 * avx::kRowCacheWays; /* >= 2x ways keys per set */
    constexpr int64_t kHotPerSet  = 4;  /* 256 hot keys sharing the same 64 sets */
    std::vector<int32_t> hotset;
    std::vector<int32_t> evict_pool;
    {
        std::vector<uint8_t> set_cnt((size_t)(avx::kRowCacheSetMask + 1), 0);
        for (int64_t id = 0; id < V; ++id) {
            const uint64_t s = avx::row_cache_mix((uint64_t)id * (uint64_t)n) & avx::kRowCacheSetMask;
            if (set_cnt[(size_t)s] < 255) ++set_cnt[(size_t)s];
        }
        std::vector<int16_t> set_slot((size_t)(avx::kRowCacheSetMask + 1), -1);
        int64_t picked = 0;
        for (uint64_t s = 0; s <= avx::kRowCacheSetMask && picked < kTargetSets; ++s) {
            if (set_cnt[(size_t)s] >= kMinPerSet)
                set_slot[(size_t)s] = (int16_t)(picked++);
        }
        if (picked < kTargetSets) {
            ::munmap(map, bytes);
            ::unlink(path.c_str());
            std::printf("  %s: only %lld/%lld sets with >=%lld colliding keys\n",
                        what, (long long)picked, (long long)kTargetSets, (long long)kMinPerSet);
            return false;
        }
        std::vector<int32_t> per_set_hot((size_t)kTargetSets, 0);
        for (int64_t id = 0; id < V; ++id) {
            const uint64_t s = avx::row_cache_mix((uint64_t)id * (uint64_t)n) & avx::kRowCacheSetMask;
            const int16_t t = set_slot[(size_t)s];
            if (t < 0) continue;
            if (per_set_hot[(size_t)t] < kHotPerSet) {
                ++per_set_hot[(size_t)t];
                hotset.push_back((int32_t)id);
            } else {
                evict_pool.push_back((int32_t)id);
            }
        }
    }
    const size_t pool_distinct = hotset.size() + evict_pool.size();
    uint64_t reads_before_c = 0, phase_c_reads = 0;

    RadParam init_p[2]{};
    init_p[0].key = "n_embd"; init_p[0].kind = RAD_P_INT; init_p[0].ival = n;
    init_p[1].key = "dtype";  init_p[1].kind = RAD_P_STR; init_p[1].sval = "bf16";

    int64_t bad[W]{}, refused[W]{}, failed[W]{};
    auto check_rows = [&](int rk, const int32_t* ids, const uint16_t* out, int64_t M) {
        for (int64_t m = 0; m < M; ++m) {
            const int32_t id = ids[(size_t)m];
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t want = id >= 0 ? lut[tab[(int64_t)id * n + i]] : (uint16_t)0;
                if (out[(size_t)(m * n + i)] != want) { ++bad[rk]; break; }
            }
        }
    };

    auto run_attempt = [&] {
        for (int rk = 0; rk < W; ++rk) bad[rk] = refused[rk] = failed[rk] = 0;
        void* inst[W]{};
        for (int rk = 0; rk < W; ++rk) {
            if (r->init(init_p, 2, rk, W, &inst[rk]) != RAD_OK || !inst[rk]) {
                ++failed[rk];
            }
        }
        std::barrier go(W);
        std::vector<std::thread> threads;
        threads.reserve(W);
        for (int rk = 0; rk < W; ++rk) {
            threads.emplace_back([&, rk] {
                const bool have_inst = inst[rk] != nullptr;
                std::vector<uint16_t> out((size_t)(kPrefillM * n), 0xdead);
                auto launch_checked = [&](const int32_t* ids, const int32_t* ahead, int64_t M) {
                    if (!have_inst) return;
                    std::vector<RadTensor> ts = {
                        make_row_tensor((void*)ids, RAD_I32, {M}),
                        make_row_tensor((void*)tab, RAD_F8E4M3, {V, n}),
                        make_row_tensor(&sc, RAD_BF16, {1}),
                        make_row_tensor(out.data(), RAD_BF16, {M, n}),
                        make_row_tensor((void*)ahead, RAD_I32, {M}),
                    };
                    if (!ahead) ts[4].data = nullptr;
                    RadParam ps[3]{};
                    ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
                    ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
                    ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
                    RadArgs a{};
                    a.t = ts.data(); a.n_t = (int)ts.size();
                    a.p = ps; a.n_p = 3;
                    a.rank = rk; a.world_size = W;
                    a.instance = inst[rk];
                    std::fill(out.begin(), out.begin() + (size_t)(M * n), (uint16_t)0xdead);
                    if (const int rc = r->launch(&a, nullptr); rc != RAD_OK) {
                        ++refused[rk];
                        if (rc != RAD_E_UNSUPPORTED) ++failed[rk];
                        return;
                    }
                    check_rows(rk, ids, out.data(), M);
                };

                /* Phase A: shared prefill chunks with read-ahead. */
                for (int64_t c = 0; c < kPrefillCalls; ++c) {
                    const int32_t* cur = chunks.data() + c * kPrefillM;
                    const int32_t* nxt = (c + 1 < kPrefillCalls)
                                             ? chunks.data() + (c + 1) * kPrefillM
                                             : nullptr;
                    go.arrive_and_wait();
                    launch_checked(cur, nxt, kPrefillM);
                }

                /* Phase B: 100%-hit burst over chunk 0 across all 8 ranks. */
                for (int64_t c = 0; c < kHitCalls; ++c) {
                    go.arrive_and_wait();
                    launch_checked(chunks.data(), nullptr, kPrefillM);
                }

                /* Phase C: concurrent eviction (ranks 4..7) vs hot-set readers (ranks 0..3)
                 * over the same 64 colliding RowCache sets. */
                go.arrive_and_wait();
                if (rk == 0) reads_before_c = reads();
                go.arrive_and_wait();
                const int64_t c_M = (rk < 4) ? kHotM : kEvictM;
                std::vector<int32_t> c_ids((size_t)c_M);
                uint64_t x = 0x9e3779b97f4a7c15ull ^ ((uint64_t)(rk + 1) * 0xbf58476d1ce4e5b9ull);
                for (int64_t c = 0; c < kEvictCalls; ++c) {
                    for (int64_t m = 0; m < c_M; ++m) {
                        const uint64_t v = xorshift64(x);
                        if (v % 32 == 0) c_ids[(size_t)m] = -1;
                        else if (rk < 4) c_ids[(size_t)m] = hotset[(v >> 8) % (uint64_t)hotset.size()];
                        else             c_ids[(size_t)m] = evict_pool[(v >> 8) % (uint64_t)evict_pool.size()];
                    }
                    go.arrive_and_wait();
                    launch_checked(c_ids.data(), nullptr, c_M);
                }
            });
        }
        for (auto& t : threads) t.join();
        phase_c_reads = reads() - reads_before_c;
        for (int rk = 0; rk < W; ++rk)
            if (inst[rk]) r->fini(inst[rk]);
    };

    bool pressure = false;
    int64_t tot_bad = 0, tot_ref = 0, tot_fail = 0;
    for (int attempt = 0; attempt < 3; ++attempt) {
        run_attempt();
        tot_bad = tot_ref = tot_fail = 0;
        for (int rk = 0; rk < W; ++rk) {
            tot_bad += bad[rk];
            tot_ref += refused[rk];
            tot_fail += failed[rk];
        }
        const bool ring_refused = tot_ref > 0 && tot_bad == 0 && tot_fail == 0;
        if (!ring_refused) break;
        if (ring_probe() == ENOMEM) pressure = true;
    }
    ::munmap(map, bytes);
    ::unlink(path.c_str());
    if (pressure && tot_ref > 0 && tot_bad == 0 && tot_fail == 0) {
        std::printf("  %s: SKIPPED -- %s\n", what, kRingMemory);
        return true;
    }
    const bool evicted = phase_c_reads > (uint64_t)pool_distinct * 2;
    const bool pass = tot_bad == 0 && tot_ref == 0 && tot_fail == 0 && evicted;
    if (verbose || !pass)
        std::printf("  %s in %s: 8 ranks (A:%lldx%lld B:%lldx%lld C:%lldx%lld/%lld, "
                    "phase_c_reads=%llu pool_distinct=%zu%s), "
                    "rows wrong %lld, refused %lld, failed %lld %s\n",
                    what, dir.c_str(),
                    (long long)kPrefillCalls, (long long)kPrefillM,
                    (long long)kHitCalls, (long long)kPrefillM,
                    (long long)kEvictCalls, (long long)kHotM, (long long)kEvictM,
                    (unsigned long long)phase_c_reads, pool_distinct,
                    evicted ? "" : ", eviction check failed: expected >2x pool_distinct",
                    (long long)tot_bad, (long long)tot_ref, (long long)tot_fail,
                    pass ? "ok" : "FAIL");
    else
        std::printf("  %s in %s: 8 ranks (A:%lldx%lld B:%lldx%lld C:%lldx%lld/%lld, "
                    "phase_c_reads=%llu pool_distinct=%zu), every row exact\n",
                    what, dir.c_str(),
                    (long long)kPrefillCalls, (long long)kPrefillM,
                    (long long)kHitCalls, (long long)kPrefillM,
                    (long long)kEvictCalls, (long long)kHotM, (long long)kEvictM,
                    (unsigned long long)phase_c_reads, pool_distinct);
    return pass;
}
