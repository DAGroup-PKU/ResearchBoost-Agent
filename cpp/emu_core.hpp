#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <set>
#include <random>
#include <functional>

namespace emu {

constexpr double SMS = 132.0;
constexpr double LATE = 0.5;

enum GridKind : int {
    GRID_DYNAMIC = 0,
    GRID_STATIC  = 1,
    GRID_FINE    = 2
};

enum EventCat : uint8_t {
    CAT_KERNEL = 0,
    CAT_COMM   = 1,
    CAT_IO     = 2,
    CAT_CPU    = 3
};

inline double race_factor(int grid) {
    switch (grid) {
        case GRID_STATIC:  return 1.7;
        case GRID_FINE:    return 2.9;
        case GRID_DYNAMIC:
        default:           return 1.1;
    }
}

double slow_factor(double sms, int grid, double us = 0.0, int ctas = 0);
void set_static_curve(const double* xs, const double* ys, int n, double streamk_short_ratio = 0.0);

struct TraceEvent {
    int name_id = 0;
    uint8_t cat = CAT_KERNEL;
    double ts = 0.0;
    double dur = 0.0;
    double wait = 0.0;
    int stream_id = 0;
    int scope_id = 0;
    std::string args_json; // optional JSON object body without outer {} or full "{...}"
};

struct ResidentColl {
    double start;
    double end;
    double sms;
    int stream_id;
};

struct QueuedKernel {
    size_t trace_idx;
    double alone;
    int parts;
    int grid;
    int ctas = 0;
};

struct LastKernel {
    double start = 0.0;
    double end = 0.0;
    double one = 0.0;
    int stream_id = 0;
    int block_parts = 0;
    double one_alone = 0.0;
    int grid = GRID_DYNAMIC;
};

struct Interval {
    double a;
    double b;
};

struct CachingAllocator {
    static constexpr int64_t MB = 1048576LL;
    struct Block {
        int64_t size = 0;
        bool small = false;
        int prev = 0;
        int next = 0;
        bool is_free = false;
        int seg = 0;
    };
    double capacity = -1.0;
    int64_t allocated = 0;
    int64_t reserved = 0;
    int64_t peak_allocated = 0;
    int64_t peak_reserved = 0;
    std::set<std::pair<int64_t, int>> free_small;
    std::set<std::pair<int64_t, int>> free_large;
    std::unordered_map<int, Block> blk;
    std::unordered_map<int, int64_t> seg;
    int next_id = 0;

    int new_block(int64_t sz, bool small, int prev, int nxt, int seg_id);
    void empty_cache();
    int malloc_block(int64_t nbytes, int64_t* out_bytes);
    void release_block(int id);
    void reset_peak();
};

struct RankState {
    int rank = 0;
    double host = 0.0;
    std::vector<double> streams;          // indexed by stream_id; 0 is "compute"
    std::vector<std::string> stream_names;
    std::vector<bool> stream_is_worker;
    int cur_stream = 0;

    std::unordered_map<std::string, double> lane;
    std::vector<ResidentColl> resident;
    double late = 0.0;

    std::unordered_map<int, std::vector<QueuedKernel>> queued;
    bool has_last_kernel = false;
    LastKernel last_kernel;

    std::unordered_map<std::string, std::vector<Interval>> link;
    struct FlowSeg { double a, b, rate; };
    struct ActiveFlow {
        int stream_id = 0;
        double t0 = 0.0;
        double nbytes = 0.0;
        double rem = 0.0;
        double lat = 0.0;
        double bw = 0.0;
        std::vector<std::string> chans;
        std::vector<double> caps;
        std::vector<double> weights;
        std::vector<FlowSeg> segs;
        double body_end = 0.0;
        double end_t = 0.0;
        size_t trace_idx = 0;
    };
    std::unordered_map<std::string, std::vector<FlowSeg>> flow;
    std::vector<ActiveFlow> active_flows;
    double mem = 0.0;
    double peak = 0.0;
    bool use_allocator = true;
    CachingAllocator allocator;
    std::vector<std::string> scope_stack;
    std::mt19937_64 rng;

    std::vector<TraceEvent> trace;

    explicit RankState(int r = 0, uint64_t seed = 0);
    int get_or_create_stream(const std::string& name, double init_t, bool is_worker = false);
    std::string current_scope() const;
};

class WorldState {
public:
    int size;
    double capacity;
    uint64_t seed;
    bool has_net_cost = false;

    std::vector<RankState> ranks;
    std::vector<std::string> names;
    std::unordered_map<std::string, int> name_to_id;
    std::vector<std::string> scopes;
    std::unordered_map<std::string, int> scope_to_id;

    // Cluster/node-level shared fluid channels (e.g. node NVMe, bi-directional NIC/NVLink)
    std::unordered_map<std::string, std::vector<RankState::FlowSeg>> shared_flow;

    // Buffer read/write hazard scoreboard (detects cross-stream WAR/RAW/WAW & use-after-free)
    struct BufAccess { double a; double b; int stream_id; bool is_write; };
    struct BufRecord {
        int rank = -1;
        double nbytes = 0.0;
        std::string name;
        bool freed = false;
        std::vector<BufAccess> accesses;
    };
    std::vector<BufRecord> buffers;
    std::string last_hazard_msg;

    WorldState(int size_, double capacity_ = -1.0, uint64_t seed_ = 0, bool has_net_cost_ = false);

    int intern_name(const std::string& s);
    int intern_scope(const std::string& s);

    double stretch(int r, double t, double alone, int parts, int grid, int stream_id, int ctas = 0) const;
    void slow_queued(int r, double start, int stream_id);

    double kernel(int r, const std::string& name, double us, double host_us = 0.0,
                  double jitter_us = 0.0, int parts = 1, int grid = GRID_DYNAMIC,
                  const std::string& args_json = "{}", int ctas = 0);

    double transfer(int r, const std::string& name, double nbytes,
                    double lat, double bw, const std::string& chan,
                    const std::string& args_json = "{}");

    // fluid channels: exact weighted max-min fair processor sharing across concurrent DMA transfers
    double transfer_flow(int r, const std::string& name, double nbytes, double lat, double bw,
                         const std::vector<std::string>& chans, const std::vector<double>& caps,
                         const std::string& args_json = "{}",
                         const std::vector<double>& weights = {});

    // Cluster/node-level shared fluid channels (contends across ALL ranks referencing the same channel names!)
    double shared_transfer(int r, const std::string& name, double nbytes, double lat, double bw,
                           const std::vector<std::string>& chans, const std::vector<double>& caps,
                           double start_t, const std::string& args_json, double* out_first = nullptr);

    // Buffer hazard scoreboard API
    int buf_create(int r, double nbytes, const std::string& name);
    int buf_free(int r, int buf_id);
    int buf_access(int r, int buf_id, bool is_write, double start_t, double end_t);

    void cpu_task(int r, const std::string& name, double us);
    void cuda_synchronize(int r);
    bool alloc(int r, double nbytes); // returns false if OOM
    void transient(int r, double nbytes);
    void free_mem(int r, double nbytes);
    int alloc_block(int r, double nbytes, double* out_alloc_bytes = nullptr);
    void free_block(int r, int blk_id, double fallback_nbytes = 0.0);
    void empty_cache(int r);
    void reset_peak_mem(int r);
    double mem_reserved(int r) const;
    double max_mem_reserved(int r) const;

    // Collective helper: computes join time `t` on rank `r` (including SM-preemption wait if extra_sms > 0)
    // Returns join time t; sets out_hold (>=0 if held).
    double coll_prepare_rank(int r, const std::string& lane_key, int stream_id,
                             double extra_host_us, double extra_sms, double* out_hold);

    void coll_finish_rank(int r, const std::string& name, const std::string& lane_key,
                          int stream_id, bool async_op, bool set_lane,
                          double t, double start_t, double end_t,
                          double host_us, double extra_sms, double hold,
                          double nbytes);

    double total_us() const;
    double kernel_overlap_us() const;
    std::string export_chrome_trace() const;
};

// Fluid all-to-all solver matching gpu.a2a_us
void a2a_us(int R, const double* S, double B_out, double B_in, double B_flow,
            double B_self, double mix_k, double lat_us, double* out);

// Cross-node fluid all-to-all solver matching gpu.a2a_xnode_us (NVLink intra-node + NIC cap cross-node)
void a2a_xnode_us(int R, int node_size, const double* S, double B_out, double B_in, double B_flow,
                  double B_self, double B_nic, double mix_k, double lat_us, int has_lat, double* out);

// Comm curve interpolation matching gpu.comm_us
double comm_us_interp(const std::vector<std::pair<double, double>>& pts, double nbytes);

// ============================================================================
// Pure C++ Single-Threaded Discrete-Event Simulation Engine (SimEngine)
// ============================================================================
enum OpType : int {
    OP_KERNEL = 0,
    OP_HOST_WORK,
    OP_CPU_TASK,
    OP_SET_STREAM,
    OP_STREAM_WAIT,
    OP_CUDA_SYNC,
    OP_ALLOC,
    OP_TRANSIENT,
    OP_FREE,
    OP_TRANSFER,
    OP_TRANSFER_FLOW,
    OP_SHARED_TRANSFER,
    OP_COLL,
    OP_ALL_TO_ALL,
    OP_ISEND,
    OP_IRECV,
    OP_WAIT_P2P,
    OP_WAIT_ASYNC_COLL,
    OP_RECORD_EVENT,
    OP_WAIT_EVENT,
    OP_SYNC_EVENT,
    OP_SCOPE_PUSH,
    OP_SCOPE_POP
};

struct SimOp {
    OpType type = OP_KERNEL;
    std::string name;
    std::string str_arg;   // stream name, channel name, lane/group, or scope
    std::string args_json = "{}";
    double val1 = 0.0;     // us, nbytes, lat_us (for OP_ALL_TO_ALL; <0 means default)
    double val2 = 0.0;     // host_us, bw, etc.
    double val3 = 0.0;     // jitter_us, lat, etc.
    int int1 = 1;          // parts, peer, event_id, handle_id
    int int2 = GRID_DYNAMIC; // grid, async_op
    std::vector<int> group;  // for collectives
    std::vector<double> send_bytes; // for OP_ALL_TO_ALL (size R)
    std::vector<std::string> flow_chans; // for OP_TRANSFER_FLOW
    std::vector<double> flow_caps;       // for OP_TRANSFER_FLOW
    int int3 = 0;          // ctas for OP_KERNEL
};

using CommCostFn = std::function<double(const std::string& op, double nbytes, const std::vector<int>& group)>;
using NetCostFn  = std::function<std::pair<double, double>(const std::string& op, double nbytes, const std::vector<int>& group)>;
using A2ACostFn  = std::function<std::vector<double>(const std::vector<double>& S_flat, int R, double lat_us)>;

class SimEngine {
public:
    int size;
    double capacity;
    uint64_t seed;
    CommCostFn comm_fn;
    NetCostFn net_cost_fn;
    A2ACostFn a2a_fn;

    explicit SimEngine(int size_, double capacity_ = -1.0, uint64_t seed_ = 0);

    // Run rank programs (`ops[r]`) in a single-threaded lock-free discrete-event loop.
    // Throws std::runtime_error on Deadlock or OutOfMemory.
    WorldState run(const std::vector<std::vector<SimOp>>& ops);
};

} // namespace emu
