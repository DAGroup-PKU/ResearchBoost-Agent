#include "emu_core.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <cstring>
#include <limits>

namespace emu {

static std::vector<double> g_static_x = {80.0, 156.0, 310.0, 640.0, 1280.0, 2700.0};
static std::vector<double> g_static_y = {1.95, 1.65, 1.5, 1.38, 1.28, 1.2};
static double g_streamk_short = 0.0;

void set_static_curve(const double* xs, const double* ys, int n, double streamk_short_ratio) {
    g_static_x.assign(xs, xs + n);
    g_static_y.assign(ys, ys + n);
    g_streamk_short = streamk_short_ratio;
}

static constexpr double COLL_SUBMIT_FRAC = 1.0;

double slow_factor(double sms, int grid, double us, int ctas) {
    if (sms <= 0.0) return 1.0;
    if (sms >= SMS) sms = SMS - 1.0;
    if (grid != GRID_STATIC) {
        return SMS / (SMS - sms);
    }
    if (SMS - sms >= 128.0) {
        return 1.0;
    }
    if (g_streamk_short > 0.0 && ctas == 132 && us < 35.0) {
        return g_streamk_short;
    }
    const auto& xs = g_static_x;
    const auto& ys = g_static_y;
    size_t n = xs.size();
    if (us <= xs[0]) return ys[0];
    if (us >= xs[n - 1]) return ys[n - 1];
    for (size_t i = 0; i + 1 < n; ++i) {
        if (us <= xs[i + 1]) {
            double alpha = (us - xs[i]) / (xs[i + 1] - xs[i]);
            return ys[i] + alpha * (ys[i + 1] - ys[i]);
        }
    }
    return ys[n - 1];
}

int CachingAllocator::new_block(int64_t sz, bool small, int prev, int nxt, int seg_id) {
    int id = ++next_id;
    blk[id] = Block{sz, small, prev, nxt, false, seg_id};
    return id;
}

void CachingAllocator::empty_cache() {
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        auto& fl = (s_idx == 0) ? free_small : free_large;
        std::vector<std::pair<int64_t, int>> snap(fl.begin(), fl.end());
        for (const auto& kv : snap) {
            int64_t sz = kv.first;
            int id = kv.second;
            auto it_b = blk.find(id);
            if (it_b == blk.end()) continue;
            int seg_id = it_b->second.seg;
            auto it_s = seg.find(seg_id);
            if (it_s != seg.end() && it_s->second == sz) {
                fl.erase(kv);
                reserved -= sz;
                seg.erase(it_s);
                blk.erase(it_b);
            }
        }
    }
}

int CachingAllocator::malloc_block(int64_t nbytes, int64_t* out_bytes) {
    if (nbytes <= 0) {
        if (out_bytes) *out_bytes = 0;
        return 0;
    }
    int64_t size = std::max<int64_t>(512LL, ((nbytes + 511LL) / 512LL) * 512LL);
    bool small = (size <= MB);
    auto& fl = small ? free_small : free_large;
    int id = 0;
    auto it = fl.lower_bound({size, 0});
    if (it != fl.end()) {
        id = it->second;
        fl.erase(it);
    } else {
        int64_t seg_sz = small ? (2LL * MB)
                               : (size <= 10LL * MB ? (20LL * MB)
                                                    : ((size + 2LL * MB - 1LL) / (2LL * MB)) * (2LL * MB));
        int64_t eff = (!small && (seg_sz - size <= MB)) ? seg_sz : size;
        if (capacity > 0.0 && static_cast<double>(reserved + seg_sz) > capacity) {
            empty_cache();
            if (static_cast<double>(allocated + eff) > capacity) {
                if (out_bytes) *out_bytes = eff;
                return -1;
            }
        }
        int seg_id = next_id + 1;
        id = new_block(seg_sz, small, 0, 0, seg_id);
        seg[id] = seg_sz;
        reserved += seg_sz;
        if (reserved > peak_reserved) peak_reserved = reserved;
    }
    Block& b = blk[id];
    int64_t rest = b.size - size;
    if (small ? (rest >= 512LL) : (rest > MB)) {
        int j = new_block(rest, small, id, b.next, b.seg);
        if (b.next != 0) blk[b.next].prev = j;
        Block& b_ref = blk[id];
        b_ref.size = size;
        b_ref.next = j;
        blk[j].is_free = true;
        fl.insert({rest, j});
    }
    Block& b_fin = blk[id];
    b_fin.is_free = false;
    allocated += b_fin.size;
    if (allocated > peak_allocated) peak_allocated = allocated;
    if (out_bytes) *out_bytes = b_fin.size;
    return id;
}

void CachingAllocator::release_block(int id) {
    if (id <= 0) return;
    auto it_b = blk.find(id);
    if (it_b == blk.end()) return;
    Block& b = it_b->second;
    allocated -= b.size;
    auto& fl = b.small ? free_small : free_large;
    if (b.prev != 0) {
        auto it_p = blk.find(b.prev);
        if (it_p != blk.end() && it_p->second.is_free) {
            int j = b.prev;
            Block c = it_p->second;
            blk.erase(it_p);
            fl.erase({c.size, j});
            b.size += c.size;
            b.prev = c.prev;
            if (c.prev != 0) blk[c.prev].next = id;
        }
    }
    if (b.next != 0) {
        auto it_n = blk.find(b.next);
        if (it_n != blk.end() && it_n->second.is_free) {
            int j = b.next;
            Block c = it_n->second;
            blk.erase(it_n);
            fl.erase({c.size, j});
            b.size += c.size;
            b.next = c.next;
            if (c.next != 0) blk[c.next].prev = id;
        }
    }
    b.is_free = true;
    fl.insert({b.size, id});
}

void CachingAllocator::reset_peak() {
    peak_allocated = allocated;
    peak_reserved = reserved;
}

RankState::RankState(int r, uint64_t seed)
    : rank(r), rng(seed ^ (static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL)) {
    streams.push_back(0.0);
    stream_names.push_back("compute");
    stream_is_worker.push_back(false);
}

int RankState::get_or_create_stream(const std::string& name, double init_t, bool is_worker) {
    for (size_t i = 0; i < stream_names.size(); ++i) {
        if (stream_names[i] == name) return static_cast<int>(i);
    }
    int id = static_cast<int>(streams.size());
    streams.push_back(init_t);
    stream_names.push_back(name);
    stream_is_worker.push_back(is_worker);
    return id;
}

std::string RankState::current_scope() const {
    if (scope_stack.empty()) return "";
    std::string out = scope_stack[0];
    for (size_t i = 1; i < scope_stack.size(); ++i) {
        out.push_back('/');
        out += scope_stack[i];
    }
    return out;
}

WorldState::WorldState(int size_, double capacity_, uint64_t seed_, bool has_net_cost_)
    : size(size_), capacity(capacity_), seed(seed_), has_net_cost(has_net_cost_) {
    ranks.reserve(size_);
    bool use_alloc = (capacity_ <= 0.0 || capacity_ >= 16.0 * static_cast<double>(CachingAllocator::MB));
    for (int r = 0; r < size_; ++r) {
        ranks.emplace_back(r, seed_);
        ranks.back().use_allocator = use_alloc;
        ranks.back().allocator.capacity = capacity_;
    }
    intern_scope("");
}

int WorldState::intern_name(const std::string& s) {
    auto it = name_to_id.find(s);
    if (it != name_to_id.end()) return it->second;
    int id = static_cast<int>(names.size());
    names.push_back(s);
    name_to_id.emplace(s, id);
    return id;
}

int WorldState::intern_scope(const std::string& s) {
    auto it = scope_to_id.find(s);
    if (it != scope_to_id.end()) return it->second;
    int id = static_cast<int>(scopes.size());
    scopes.push_back(s);
    scope_to_id.emplace(s, id);
    return id;
}

double WorldState::stretch(int r, double t, double alone, int parts, int grid, int stream_id, int ctas) const {
    const RankState& me = ranks[r];
    double part_us = alone / parts;
    for (int p = 0; p < parts; ++p) {
        double tot_sms = 0.0;
        for (const auto& c : me.resident) {
            if (c.stream_id != stream_id && c.start <= t && t < c.end) {
                tot_sms += c.sms;
            }
        }
        double m = (tot_sms > 0.0) ? slow_factor(tot_sms, grid, part_us, ctas) : 1.0;
        t += part_us * m;
    }
    return t;
}

void WorldState::slow_queued(int r, double start, int stream_id) {
    RankState& me = ranks[r];
    for (auto& kv : me.queued) {
        int s_id = kv.first;
        auto& q = kv.second;
        if (s_id == stream_id || q.empty()) continue;
        const auto& last_ev = me.trace[q.back().trace_idx];
        if (last_ev.ts + last_ev.dur <= start) continue;

        double old_b = 0.0;
        double end_t = 0.0;
        bool has_end = false;
        for (const auto& item : q) {
            TraceEvent& e = me.trace[item.trace_idx];
            double a = e.ts;
            double b = e.ts + e.dur;
            if (b > start) {
                double t = has_end ? std::max(a, end_t) : a;
                double stretched = stretch(r, t, item.alone, item.parts, item.grid, s_id, item.ctas) - t;
                e.ts = t;
                e.dur = std::max(b - a, stretched);
                end_t = t + e.dur;
                has_end = true;
            }
            old_b = b;
        }
        if (has_end) {
            if (me.streams[s_id] <= old_b + 1e-6) {
                me.streams[s_id] = end_t;
            } else {
                me.streams[s_id] = std::max(me.streams[s_id], end_t);
            }
        }
    }
}

double WorldState::kernel(int r, const std::string& name, double us, double host_us,
                          double jitter_us, int parts, int grid,
                          const std::string& args_json, int ctas) {
    RankState& me = ranks[r];
    if (jitter_us != 0.0) {
        std::normal_distribution<double> dist_norm(0.0, 1.0);
        us = std::max(0.0, us + jitter_us * dist_norm(me.rng));
    }
    double st = std::max(me.streams[me.cur_stream], me.host);
    double alone = us;
    bool joined = me.has_last_kernel &&
                  me.last_kernel.stream_id == me.cur_stream &&
                  std::abs(me.last_kernel.end - st) < 1e-6;
    if (!me.resident.empty()) {
        if (me.resident.size() > 8) {
            me.resident.erase(me.resident.begin(), me.resident.end() - 8);
        }
        us = stretch(r, st, us, parts, grid, me.cur_stream, ctas) - st;
    }
    us = std::max(us, me.host + host_us - st);
    me.host += host_us;
    me.streams[me.cur_stream] = st + us;

    int prev_parts = joined ? me.last_kernel.block_parts : 0;
    me.last_kernel = LastKernel{st, st + us, us / parts, me.cur_stream, parts + prev_parts, alone / parts, grid};
    me.has_last_kernel = true;

    TraceEvent ev;
    ev.name_id = intern_name(name);
    ev.cat = CAT_KERNEL;
    ev.ts = st;
    ev.dur = us;
    ev.wait = 0.0;
    ev.stream_id = me.cur_stream;
    ev.scope_id = intern_scope(me.current_scope());
    ev.args_json = args_json;
    size_t idx = me.trace.size();
    me.trace.push_back(std::move(ev));

    if (has_net_cost) {
        auto& q = me.queued[me.cur_stream];
        if (q.size() >= 64) {
            q.erase(q.begin(), q.end() - 63);
        }
        q.push_back(QueuedKernel{idx, alone, parts, grid, ctas});
    }
    return st + us;
}

double WorldState::transfer(int r, const std::string& name, double nbytes,
                            double lat, double bw, const std::string& chan,
                            const std::string& args_json) {
    RankState& me = ranks[r];
    double t0 = std::max(me.streams[me.cur_stream], me.host);
    double t = t0;
    double left = nbytes / bw;
    auto& busy = me.link[chan];
    std::vector<Interval> snapshot = busy;
    double first = 0.0;
    bool has_first = false;

    for (const auto& iv : snapshot) {
        if (iv.b <= t) continue;
        if (iv.a > t) {
            double use = std::min(left, iv.a - t);
            if (!has_first) { first = t; has_first = true; }
            left -= use;
            busy.push_back(Interval{t, t + use});
            t += use;
            if (left <= 1e-9) break;
        }
        t = std::max(t, iv.b);
    }
    if (left > 1e-9) {
        if (!has_first) { first = t; has_first = true; }
        busy.push_back(Interval{t, t + left});
        t += left;
    }
    std::sort(busy.begin(), busy.end(), [](const Interval& x, const Interval& y) {
        return (x.a != y.a) ? (x.a < y.a) : (x.b < y.b);
    });
    me.streams[me.cur_stream] = t + lat;

    TraceEvent ev;
    ev.name_id = intern_name(name);
    ev.cat = CAT_IO;
    ev.ts = t0;
    ev.dur = t + lat - t0;
    ev.wait = (has_first ? first : t) - t0;
    ev.stream_id = me.cur_stream;
    ev.scope_id = intern_scope(me.current_scope());
    ev.args_json = args_json;
    me.trace.push_back(std::move(ev));
    return t + lat;
}

double WorldState::transfer_flow(int r, const std::string& name, double nbytes, double lat, double bw,
                                 const std::vector<std::string>& chans, const std::vector<double>& caps,
                                 const std::string& args_json, const std::vector<double>& weights) {
    RankState& me = ranks[r];
    double t0 = std::max(me.streams[me.cur_stream], me.host);
    size_t tr_idx = me.trace.size();
    {
        TraceEvent ev;
        ev.name_id = intern_name(name);
        ev.cat = CAT_IO;
        ev.ts = t0;
        ev.dur = lat;
        ev.wait = 0.0;
        ev.stream_id = me.cur_stream;
        ev.scope_id = intern_scope(me.current_scope());
        ev.args_json = args_json;
        me.trace.push_back(std::move(ev));
    }

    std::vector<RankState::ActiveFlow> keep;
    keep.reserve(me.active_flows.size() + 1);
    for (auto& f : me.active_flows) {
        if (f.body_end <= t0 + 1e-9) continue;
        double done = 0.0;
        std::vector<RankState::FlowSeg> new_segs;
        for (const auto& s : f.segs) {
            if (s.b <= t0 + 1e-12) {
                done += s.rate * (s.b - s.a);
                new_segs.push_back(s);
            } else if (s.a < t0 - 1e-12) {
                done += s.rate * (t0 - s.a);
                new_segs.push_back({s.a, t0, s.rate});
            }
        }
        f.segs = std::move(new_segs);
        f.rem = std::max(0.0, f.nbytes - done);
        if (f.rem > 1e-6) keep.push_back(std::move(f));
    }

    RankState::ActiveFlow f_new;
    f_new.stream_id = me.cur_stream;
    f_new.t0 = t0;
    f_new.nbytes = nbytes;
    f_new.rem = nbytes;
    f_new.lat = lat;
    f_new.bw = bw;
    f_new.chans = chans;
    f_new.caps = caps;
    if (weights.size() == chans.size()) {
        f_new.weights = weights;
    } else {
        f_new.weights.assign(chans.size(), 1.0);
    }
    f_new.body_end = t0;
    f_new.end_t = t0 + lat;
    f_new.trace_idx = tr_idx;
    int new_idx = -1;
    if (f_new.rem > 1e-6) {
        new_idx = static_cast<int>(keep.size());
        keep.push_back(std::move(f_new));
    }
    me.active_flows = std::move(keep);

    double t = t0;
    while (true) {
        std::vector<size_t> act;
        for (size_t i = 0; i < me.active_flows.size(); ++i) {
            if (me.active_flows[i].rem > 1e-6) act.push_back(i);
        }
        if (act.empty()) break;

        size_t m = act.size();
        std::vector<double> rate(m, 0.0);
        std::vector<bool> frozen(m, false);
        std::unordered_map<std::string, double> ch_cap;
        for (size_t idx : act) {
            const auto& f = me.active_flows[idx];
            for (size_t c = 0; c < f.chans.size(); ++c) {
                auto it = ch_cap.find(f.chans[c]);
                if (it == ch_cap.end()) ch_cap[f.chans[c]] = f.caps[c];
                else it->second = std::min(it->second, f.caps[c]);
            }
        }
        size_t n_frozen = 0;
        while (n_frozen < m) {
            std::unordered_map<std::string, double> used, free_w;
            for (const auto& kv : ch_cap) { used[kv.first] = 0.0; free_w[kv.first] = 0.0; }
            for (size_t i = 0; i < m; ++i) {
                const auto& f = me.active_flows[act[i]];
                for (size_t c = 0; c < f.chans.size(); ++c) {
                    used[f.chans[c]] += f.weights[c] * rate[i];
                    if (!frozen[i]) free_w[f.chans[c]] += f.weights[c];
                }
            }
            double inc = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < m; ++i) {
                if (!frozen[i]) inc = std::min(inc, me.active_flows[act[i]].bw - rate[i]);
            }
            for (const auto& kv : ch_cap) {
                double fw = free_w[kv.first];
                if (fw > 1e-12) inc = std::min(inc, (kv.second - used[kv.first]) / fw);
            }
            if (inc < 0.0 || !std::isfinite(inc)) inc = 0.0;
            for (size_t i = 0; i < m; ++i) {
                if (!frozen[i]) rate[i] += inc;
            }
            for (auto& kv : used) kv.second = 0.0;
            for (size_t i = 0; i < m; ++i) {
                const auto& f = me.active_flows[act[i]];
                for (size_t c = 0; c < f.chans.size(); ++c) {
                    used[f.chans[c]] += f.weights[c] * rate[i];
                }
            }
            for (size_t i = 0; i < m; ++i) {
                if (frozen[i]) continue;
                const auto& f = me.active_flows[act[i]];
                bool sat = (rate[i] >= f.bw - 1e-9);
                if (!sat) {
                    for (size_t c = 0; c < f.chans.size(); ++c) {
                        if (used[f.chans[c]] >= ch_cap[f.chans[c]] - 1e-9) { sat = true; break; }
                    }
                }
                if (sat) { frozen[i] = true; ++n_frozen; }
            }
        }
        double dt = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < m; ++i) {
            dt = std::min(dt, me.active_flows[act[i]].rem / std::max(rate[i], 1e-12));
        }
        for (size_t i = 0; i < m; ++i) {
            auto& f = me.active_flows[act[i]];
            if (rate[i] > 1e-12) f.segs.push_back({t, t + dt, rate[i]});
            f.rem -= rate[i] * dt;
            if (f.rem <= 1e-6) {
                f.rem = 0.0;
                f.body_end = t + dt;
                f.end_t = f.body_end + f.lat;
            }
        }
        t += dt;
    }

    for (const auto& f : me.active_flows) {
        if (f.end_t > me.streams[f.stream_id]) me.streams[f.stream_id] = f.end_t;
        me.trace[f.trace_idx].dur = f.end_t - f.t0;
    }
    double ret = (new_idx >= 0) ? me.active_flows[new_idx].end_t : (t0 + lat);
    if (ret > me.streams[me.cur_stream]) me.streams[me.cur_stream] = ret;
    me.trace[tr_idx].dur = ret - t0;
    return ret;
}

double WorldState::shared_transfer(int r, const std::string& name, double nbytes, double lat, double bw,
                                   const std::vector<std::string>& chans, const std::vector<double>& caps,
                                   double start_t, const std::string& args_json, double* out_first) {
    RankState& me = ranks[r];
    double t0 = std::max(me.streams[me.cur_stream], me.host);
    if (start_t >= 0.0) t0 = std::max(t0, start_t);
    double t = t0;
    double left = nbytes;
    double first = t0;
    bool has_first = false;
    std::vector<std::vector<RankState::FlowSeg>*> flows;
    flows.reserve(chans.size());
    for (const auto& c : chans) flows.push_back(&shared_flow[c]);
    std::vector<double> cuts;
    for (auto* fl : flows) {
        for (const auto& s : *fl) {
            if (s.a > t) cuts.push_back(s.a);
            if (s.b > t) cuts.push_back(s.b);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::vector<RankState::FlowSeg> added;
    for (size_t i = 0; i <= cuts.size(); ++i) {
        bool last = (i == cuts.size());
        double y = last ? 0.0 : cuts[i];
        double rate = bw;
        for (size_t c = 0; c < flows.size(); ++c) {
            double used = 0.0;
            for (const auto& s : *flows[c])
                if (s.a <= t && t < s.b) used += s.rate;
            rate = std::min(rate, caps[c] - used);
        }
        if (rate > 1e-12) {
            double span = last ? left / rate : std::min(left / rate, y - t);
            if (!has_first) { first = t; has_first = true; }
            added.push_back({t, t + span, rate});
            left -= rate * span;
            t += span;
            if (left <= 1e-6) break;
        }
        if (!last) t = std::max(t, y);
    }
    for (auto* fl : flows) fl->insert(fl->end(), added.begin(), added.end());
    double end_t = t + lat;
    me.streams[me.cur_stream] = end_t;
    if (out_first) *out_first = has_first ? first : t0;

    TraceEvent ev;
    ev.name_id = intern_name(name);
    ev.cat = CAT_IO;
    ev.ts = t0;
    ev.dur = end_t - t0;
    ev.wait = (has_first ? first : t0) - t0;
    ev.stream_id = me.cur_stream;
    ev.scope_id = intern_scope(me.current_scope());
    ev.args_json = args_json;
    me.trace.push_back(std::move(ev));
    return end_t;
}

int WorldState::buf_create(int r, double nbytes, const std::string& name) {
    int id = static_cast<int>(buffers.size());
    buffers.push_back(BufRecord{r, nbytes, name, false, {}});
    return id;
}

int WorldState::buf_free(int r, int buf_id) {
    if (buf_id < 0 || buf_id >= static_cast<int>(buffers.size())) return 2;
    auto& b = buffers[buf_id];
    if (b.rank != r) {
        last_hazard_msg = "cross-rank free on buffer '" + b.name + "'";
        return 3;
    }
    if (b.freed) {
        last_hazard_msg = "double-free on buffer '" + b.name + "'";
        return 2;
    }
    b.freed = true;
    return 0;
}

int WorldState::buf_access(int r, int buf_id, bool is_write, double start_t, double end_t) {
    if (buf_id < 0 || buf_id >= static_cast<int>(buffers.size())) {
        last_hazard_msg = "invalid buffer handle";
        return 2;
    }
    auto& b = buffers[buf_id];
    if (b.rank != r) {
        last_hazard_msg = "cross-rank access on buffer '" + b.name + "' (owner r" + std::to_string(b.rank) + ", accessor r" + std::to_string(r) + ")";
        return 3;
    }
    if (b.freed) {
        last_hazard_msg = "use-after-free on buffer '" + b.name + "' on rank " + std::to_string(r);
        return 2;
    }
    const RankState& me = ranks[r];
    if (start_t < 0.0 || end_t < 0.0) {
        if (me.trace.empty()) return 0;
        const auto& ev = me.trace.back();
        start_t = ev.ts;
        end_t = ev.ts + ev.dur;
    }
    int cur_sid = me.cur_stream;
    for (const auto& prev : b.accesses) {
        if (prev.stream_id == cur_sid) continue;
        if ((is_write || prev.is_write) && start_t < prev.b - 1e-6 && prev.a < end_t - 1e-6) {
            std::ostringstream oss;
            const char* kind = (is_write && prev.is_write) ? "WAW" : (is_write ? "WAR" : "RAW");
            oss << kind << " buffer hazard on rank " << r << " buffer '" << b.name << "': "
                << me.stream_names[cur_sid] << " [" << start_t << ", " << end_t << "] overlaps "
                << me.stream_names[prev.stream_id] << " [" << prev.a << ", " << prev.b << "]";
            last_hazard_msg = oss.str();
            return 1;
        }
    }
    b.accesses.push_back(BufAccess{start_t, end_t, cur_sid, is_write});
    if (b.accesses.size() > 256) {
        b.accesses.erase(b.accesses.begin(), b.accesses.end() - 128);
    }
    return 0;
}

void WorldState::cpu_task(int r, const std::string& name, double us) {
    RankState& me = ranks[r];
    int cpu_sid = me.get_or_create_stream("cpu", 0.0, true);
    TraceEvent ev;
    ev.name_id = intern_name(name);
    ev.cat = CAT_CPU;
    ev.ts = me.host;
    ev.dur = us;
    ev.wait = 0.0;
    ev.stream_id = cpu_sid;
    ev.scope_id = intern_scope(me.current_scope());
    ev.args_json = "{}";
    me.trace.push_back(std::move(ev));
    me.host += us;
}

void WorldState::cuda_synchronize(int r) {
    RankState& me = ranks[r];
    double m = me.host;
    for (size_t i = 0; i < me.streams.size(); ++i) {
        if (!me.stream_is_worker[i] && me.streams[i] > m) {
            m = me.streams[i];
        }
    }
    for (const auto& c : me.resident) {
        if (c.end > m) m = c.end;
    }
    me.host = m;
}

bool WorldState::alloc(int r, double nbytes) {
    RankState& me = ranks[r];
    me.mem += nbytes;
    if (me.mem > me.peak) me.peak = me.mem;
    if (capacity > 0.0 && me.mem > capacity) {
        return false;
    }
    return true;
}

void WorldState::transient(int r, double nbytes) {
    RankState& me = ranks[r];
    me.mem += nbytes;
    if (me.mem > me.peak) me.peak = me.mem;
    me.mem -= nbytes;
}

void WorldState::free_mem(int r, double nbytes) {
    ranks[r].mem -= nbytes;
}

int WorldState::alloc_block(int r, double nbytes, double* out_alloc_bytes) {
    RankState& me = ranks[r];
    if (me.use_allocator) {
        int64_t ab = 0;
        int blk_id = me.allocator.malloc_block(static_cast<int64_t>(nbytes), &ab);
        if (out_alloc_bytes) *out_alloc_bytes = static_cast<double>(ab);
        if (blk_id < 0) return -1;
        me.mem = static_cast<double>(me.allocator.allocated);
        me.peak = static_cast<double>(me.allocator.peak_allocated);
        return blk_id;
    }
    if (out_alloc_bytes) *out_alloc_bytes = nbytes;
    return alloc(r, nbytes) ? 0 : -1;
}

void WorldState::free_block(int r, int blk_id, double fallback_nbytes) {
    RankState& me = ranks[r];
    if (me.use_allocator && blk_id > 0) {
        me.allocator.release_block(blk_id);
        me.mem = static_cast<double>(me.allocator.allocated);
        return;
    }
    if (!me.use_allocator) {
        me.mem -= fallback_nbytes;
    }
}

void WorldState::empty_cache(int r) {
    RankState& me = ranks[r];
    if (me.use_allocator) {
        me.allocator.empty_cache();
    }
}

void WorldState::reset_peak_mem(int r) {
    RankState& me = ranks[r];
    if (me.use_allocator) {
        me.allocator.reset_peak();
        me.peak = static_cast<double>(me.allocator.peak_allocated);
    } else {
        me.peak = me.mem;
    }
}

double WorldState::mem_reserved(int r) const {
    const RankState& me = ranks[r];
    return me.use_allocator ? static_cast<double>(me.allocator.reserved) : me.mem;
}

double WorldState::max_mem_reserved(int r) const {
    const RankState& me = ranks[r];
    return me.use_allocator ? static_cast<double>(me.allocator.peak_reserved) : me.peak;
}

double WorldState::coll_prepare_rank(int r, const std::string& lane_key, int stream_id,
                                     double extra_host_us, double extra_sms, double* out_hold) {
    RankState& me = ranks[r];
    double pre_h = COLL_SUBMIT_FRAC * extra_host_us;
    me.host += pre_h;
    double lane_t = 0.0;
    auto it_l = me.lane.find(lane_key);
    if (it_l != me.lane.end()) lane_t = it_l->second;

    double t = std::max({me.streams[me.cur_stream], me.host, lane_t});
    me.host += extra_host_us - pre_h;
    double hold = -1.0;

    if (extra_sms > 0.0 && me.has_last_kernel && me.last_kernel.stream_id != stream_id) {
        bool found = false;
        double t0 = 0.0, dur = 0.0;
        int q_parts = 1;
        for (const auto& kv : me.queued) {
            if (kv.first == stream_id) continue;
            for (const auto& q : kv.second) {
                const TraceEvent& ev = me.trace[q.trace_idx];
                if (ev.ts < t && t < ev.ts + ev.dur - 1e-6) {
                    t0 = ev.ts;
                    dur = ev.dur;
                    q_parts = q.parts;
                    found = true;
                    break;
                }
            }
            if (found) break;
        }
        if (found) {
            double one_k = dur / q_parts;
            double steps = std::ceil((t - t0) / one_k);
            t = hold = std::min(t0 + dur, t0 + steps * one_k);
            t += LATE * one_k;
        } else if (t == lane_t || t <= me.last_kernel.end + 1.0) {
            t += std::min(static_cast<double>(me.last_kernel.block_parts),
                          race_factor(me.last_kernel.grid)) * me.last_kernel.one_alone;
        }
        me.last_kernel.block_parts = 0;
    }
    if (out_hold) *out_hold = hold;
    return t;
}

void WorldState::coll_finish_rank(int r, const std::string& name, const std::string& lane_key,
                                  int stream_id, bool async_op, bool set_lane,
                                  double t, double start_t, double end_t,
                                  double host_us, double extra_sms, double hold,
                                  double nbytes) {
    RankState& me = ranks[r];
    me.host += host_us + me.late;
    me.late = 0.0;
    if (!async_op) {
        me.streams[me.cur_stream] = end_t;
    }
    if (set_lane) {
        me.lane[lane_key] = end_t;
    }
    if (extra_sms > 0.0) {
        double h = (hold >= 0.0) ? hold : start_t;
        me.resident.push_back(ResidentColl{h, end_t, extra_sms, stream_id});
        slow_queued(r, h, stream_id);
    }

    TraceEvent ev;
    ev.name_id = intern_name(name);
    ev.cat = CAT_COMM;
    ev.ts = t;
    ev.dur = end_t - t;
    ev.wait = start_t - t;
    ev.stream_id = stream_id;
    ev.scope_id = intern_scope(me.current_scope());
    std::ostringstream oss;
    oss << "{\"bytes\":" << nbytes << "}";
    ev.args_json = oss.str();
    me.trace.push_back(std::move(ev));
}

double WorldState::total_us() const {
    double tot = 0.0;
    for (const auto& r : ranks) {
        if (r.host > tot) tot = r.host;
        for (double s : r.streams) {
            if (s > tot) tot = s;
        }
    }
    return tot;
}

double WorldState::kernel_overlap_us() const {
    double worst = 0.0;
    std::vector<std::pair<double, double>> segs;
    for (const auto& r : ranks) {
        segs.clear();
        for (const auto& e : r.trace) {
            if (e.cat == CAT_KERNEL) {
                segs.emplace_back(e.ts, e.ts + e.dur);
            }
        }
        std::sort(segs.begin(), segs.end());
        double end_t = 0.0, tot = 0.0;
        for (const auto& se : segs) {
            double ov = std::min(se.second, end_t) - se.first;
            if (ov > 0.0) tot += ov;
            if (se.second > end_t) end_t = se.second;
        }
        if (tot > worst) worst = tot;
    }
    return worst;
}

std::string WorldState::export_chrome_trace() const {
    static const char* cat_names[4] = {"kernel", "comm", "io", "cpu"};
    std::ostringstream oss;
    oss << "{\"traceEvents\":[";
    bool first = true;
    for (int r = 0; r < size; ++r) {
        const auto& rank_obj = ranks[r];
        for (const auto& e : rank_obj.trace) {
            if (!first) oss << ',';
            first = false;
            const std::string& nm = names[e.name_id];
            const std::string& st = rank_obj.stream_names[e.stream_id];
            const std::string& sc = scopes[e.scope_id];
            oss << "{\"ph\":\"X\",\"name\":\"" << nm
                << "\",\"cat\":\"" << cat_names[e.cat]
                << "\",\"pid\":" << r
                << ",\"tid\":\"" << st
                << "\",\"ts\":" << e.ts
                << ",\"dur\":" << e.dur
                << ",\"args\":{\"scope\":\"" << sc << "\",\"wait_us\":" << e.wait;
            if (!e.args_json.empty() && e.args_json != "{}") {
                // strip outer braces if present
                if (e.args_json.front() == '{' && e.args_json.back() == '}' && e.args_json.size() > 2) {
                    oss << ',' << e.args_json.substr(1, e.args_json.size() - 2);
                }
            }
            oss << "}}";
        }
    }
    oss << "]}";
    return oss.str();
}

// ----------------------------------------------------------------------------
// Fluid all-to-all solver matching gpu.a2a_us
// ----------------------------------------------------------------------------
void a2a_us(int R, const double* S, double B_out, double B_in, double B_flow,
            double B_self, double mix_k, double lat_us, double* out) {
    struct Flow { int s, d; double left; double rate; bool frozen; };
    std::vector<Flow> flows;
    flows.reserve(R * R);
    for (int s = 0; s < R; ++s) {
        for (int d = 0; d < R; ++d) {
            if (s != d) {
                double bytes = S[s * R + d];
                if (bytes > 0.0) {
                    flows.push_back(Flow{s, d, bytes, 0.0, false});
                }
            }
        }
    }
    std::vector<double> done(R, 0.0);
    std::vector<double> uo(R, 0.0), ui(R, 0.0);
    std::vector<int> no(R, 0), ni(R, 0);
    double t = 0.0;

    while (!flows.empty()) {
        for (auto& f : flows) { f.rate = 0.0; f.frozen = false; }
        size_t frozen_cnt = 0;
        while (frozen_cnt < flows.size()) {
            std::fill(uo.begin(), uo.end(), 0.0);
            std::fill(ui.begin(), ui.end(), 0.0);
            std::fill(no.begin(), no.end(), 0);
            std::fill(ni.begin(), ni.end(), 0);
            for (const auto& f : flows) {
                uo[f.s] += f.rate;
                ui[f.d] += f.rate;
                if (!f.frozen) {
                    no[f.s] += 1;
                    ni[f.d] += 1;
                }
            }
            double inc = std::numeric_limits<double>::infinity();
            for (const auto& f : flows) {
                if (!f.frozen) inc = std::min(inc, B_flow - f.rate);
            }
            for (int r = 0; r < R; ++r) {
                if (no[r] > 0) inc = std::min(inc, (B_out - uo[r]) / no[r]);
                if (ni[r] > 0) inc = std::min(inc, (B_in  - ui[r]) / ni[r]);
            }
            for (auto& f : flows) {
                if (!f.frozen) {
                    f.rate += inc;
                    uo[f.s] += inc;
                    ui[f.d] += inc;
                }
            }
            for (auto& f : flows) {
                if (!f.frozen) {
                    if (f.rate >= B_flow - 1e-6 || uo[f.s] >= B_out - 1e-6 || ui[f.d] >= B_in - 1e-6) {
                        f.frozen = true;
                        ++frozen_cnt;
                    }
                }
            }
        }
        double dt = std::numeric_limits<double>::infinity();
        for (const auto& f : flows) {
            dt = std::min(dt, f.left / f.rate);
        }
        t += dt;
        size_t write_idx = 0;
        for (size_t i = 0; i < flows.size(); ++i) {
            flows[i].left -= flows[i].rate * dt;
            if (flows[i].left <= 1e-6) {
                done[flows[i].s] = std::max(done[flows[i].s], t);
                done[flows[i].d] = std::max(done[flows[i].d], t);
            } else {
                flows[write_idx++] = flows[i];
            }
        }
        flows.resize(write_idx);
    }

    for (int r = 0; r < R; ++r) {
        double sc = S[r * R + r] / B_self;
        double d = done[r];
        out[r] = std::max(d, sc) + mix_k * std::min(d, sc) + lat_us;
    }
}

void a2a_xnode_us(int R, int node_size, const double* S, double B_out, double B_in, double B_flow,
                  double B_self, double B_nic, double mix_k, double lat_us, int has_lat, double* out) {
    struct XFlow { int s; int d; bool cross; double left; double rate; bool frozen; };
    std::vector<XFlow> flows;
    flows.reserve(R * R);
    bool has_cross = false;
    for (int s = 0; s < R; ++s) {
        for (int d = 0; d < R; ++d) {
            if (s != d && S[s * R + d] > 0.0) {
                bool cross = (s / node_size != d / node_size);
                if (cross) has_cross = true;
                flows.push_back({s, d, cross, S[s * R + d], 0.0, false});
            }
        }
    }
    std::vector<double> done(R, 0.0);
    std::vector<double> uo(R), ui(R), xo(R), xi(R);
    std::vector<int> no(R), ni(R), nxo(R), nxi(R);
    double t = 0.0;

    while (!flows.empty()) {
        for (auto& f : flows) { f.rate = 0.0; f.frozen = false; }
        size_t frozen_cnt = 0;
        while (frozen_cnt < flows.size()) {
            std::fill(uo.begin(), uo.end(), 0.0);
            std::fill(ui.begin(), ui.end(), 0.0);
            std::fill(xo.begin(), xo.end(), 0.0);
            std::fill(xi.begin(), xi.end(), 0.0);
            std::fill(no.begin(), no.end(), 0);
            std::fill(ni.begin(), ni.end(), 0);
            std::fill(nxo.begin(), nxo.end(), 0);
            std::fill(nxi.begin(), nxi.end(), 0);
            for (const auto& f : flows) {
                uo[f.s] += f.rate;
                ui[f.d] += f.rate;
                if (f.cross) { xo[f.s] += f.rate; xi[f.d] += f.rate; }
                if (!f.frozen) {
                    no[f.s]++; ni[f.d]++;
                    if (f.cross) { nxo[f.s]++; nxi[f.d]++; }
                }
            }
            double inc = std::numeric_limits<double>::infinity();
            for (const auto& f : flows) {
                if (!f.frozen) inc = std::min(inc, B_flow - f.rate);
            }
            for (int r = 0; r < R; ++r) {
                if (no[r] > 0) inc = std::min(inc, (B_out - uo[r]) / no[r]);
                if (ni[r] > 0) inc = std::min(inc, (B_in - ui[r]) / ni[r]);
                if (nxo[r] > 0) inc = std::min(inc, (B_nic - xo[r]) / nxo[r]);
                if (nxi[r] > 0) inc = std::min(inc, (B_nic - xi[r]) / nxi[r]);
            }
            if (inc < 0.0) inc = 0.0;
            for (auto& f : flows) {
                if (!f.frozen) {
                    f.rate += inc;
                    uo[f.s] += inc;
                    ui[f.d] += inc;
                    if (f.cross) { xo[f.s] += inc; xi[f.d] += inc; }
                }
            }
            for (auto& f : flows) {
                if (!f.frozen) {
                    if (f.rate >= B_flow - 1e-6 || uo[f.s] >= B_out - 1e-6 || ui[f.d] >= B_in - 1e-6 ||
                        (f.cross && (xo[f.s] >= B_nic - 1e-6 || xi[f.d] >= B_nic - 1e-6))) {
                        f.frozen = true;
                        frozen_cnt++;
                    }
                }
            }
        }
        double dt = std::numeric_limits<double>::infinity();
        for (const auto& f : flows) {
            dt = std::min(dt, f.left / std::max(f.rate, 1e-9));
        }
        t += dt;
        size_t write_idx = 0;
        for (size_t i = 0; i < flows.size(); ++i) {
            flows[i].left -= flows[i].rate * dt;
            if (flows[i].left <= 1e-6) {
                done[flows[i].s] = std::max(done[flows[i].s], t);
                done[flows[i].d] = std::max(done[flows[i].d], t);
            } else {
                flows[write_idx++] = flows[i];
            }
        }
        flows.resize(write_idx);
    }

    double base_lat = has_lat ? (lat_us + (has_cross ? 16.0 : 0.0)) : (has_cross ? 76.0 : 60.0);
    for (int r = 0; r < R; ++r) {
        double sc = S[r * R + r] / B_self;
        double d = done[r];
        out[r] = std::max(d, sc) + mix_k * std::min(d, sc) + base_lat;
    }
}

double comm_us_interp(const std::vector<std::pair<double, double>>& pts, double nbytes) {
    if (pts.empty()) return 0.0;
    if (nbytes <= pts[0].first) return pts[0].second;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        double b0 = pts[i].first, t0 = pts[i].second;
        double b1 = pts[i + 1].first, t1 = pts[i + 1].second;
        if (nbytes <= b1) {
            return std::exp(std::log(t0) + std::log(nbytes / b0) / std::log(b1 / b0) * std::log(t1 / t0));
        }
    }
    size_t n = pts.size();
    double b0 = pts[n - 2].first, t0 = pts[n - 2].second;
    double b1 = pts[n - 1].first, t1 = pts[n - 1].second;
    return t1 + (nbytes - b1) * (t1 - t0) / (b1 - b0);
}

// ----------------------------------------------------------------------------
// Pure C++ Single-Threaded Discrete-Event Simulation Engine (SimEngine)
// ----------------------------------------------------------------------------
SimEngine::SimEngine(int size_, double capacity_, uint64_t seed_)
    : size(size_), capacity(capacity_), seed(seed_) {}

WorldState SimEngine::run(const std::vector<std::vector<SimOp>>& ops) {
    bool has_nc = static_cast<bool>(net_cost_fn);
    WorldState w(size, capacity, seed, has_nc);

    std::vector<size_t> pc(size, 0);
    std::vector<bool> blocked(size, false);
    std::vector<bool> done(size, false);
    std::vector<std::unordered_map<int, double>> events(size);
    std::vector<std::unordered_map<int, std::pair<int, double>>> alloc_handles(size);
    std::vector<std::unordered_map<std::string, int>> gseq(size);

    struct CollRecord {
        std::string name;
        std::vector<int> group;
        std::vector<double> t_arrived;
        std::vector<double> hold;
        std::vector<int> stream_id;
        std::vector<bool> arrived;
        size_t count = 0;
        bool finished = false;
        double start_t = 0.0;
        double end_t = 0.0;
        std::vector<double> end_ts; // per-rank end times for OP_ALL_TO_ALL
        std::vector<double> s_flat; // R*R matrix for OP_ALL_TO_ALL
    };
    std::unordered_map<std::string, CollRecord> colls;

    struct P2PRecord {
        bool has_send = false, has_recv = false, finished = false;
        double t_send = 0.0, t_recv = 0.0;
        double bytes = 0.0;
        double start_t = 0.0, end_t = 0.0;
    };
    std::unordered_map<std::string, P2PRecord> p2ps;
    std::vector<std::unordered_map<int, int>> nsend(size), nrecv(size);
    struct P2PWaitInfo { std::string key; bool is_send; int peer; double bytes; };
    std::vector<std::unordered_map<int, P2PWaitInfo>> p2p_handles(size);
    std::vector<double> async_coll_end(size, 0.0);

    auto make_group_key = [](const std::vector<int>& g) {
        std::string s;
        for (size_t i = 0; i < g.size(); ++i) {
            if (i) s.push_back(',');
            s += std::to_string(g[i]);
        }
        return s;
    };

    int active = size;
    while (active > 0) {
        bool progressed = false;
        for (int r = 0; r < size; ++r) {
            if (done[r]) continue;
            while (pc[r] < ops[r].size()) {
                const SimOp& op = ops[r][pc[r]];
                RankState& me = w.ranks[r];

                if (op.type == OP_KERNEL) {
                    w.kernel(r, op.name, op.val1, op.val2, op.val3, op.int1, op.int2, op.args_json, op.int3);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_HOST_WORK) {
                    me.host += op.val1;
                    pc[r]++; progressed = true;
                } else if (op.type == OP_CPU_TASK) {
                    w.cpu_task(r, op.name, op.val1);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_SET_STREAM) {
                    bool is_w = (op.int1 != 0);
                    me.cur_stream = me.get_or_create_stream(op.str_arg, me.host, is_w);
                    if (is_w) {
                        me.streams[me.cur_stream] = std::max(me.streams[me.cur_stream], me.host);
                    }
                    pc[r]++; progressed = true;
                } else if (op.type == OP_STREAM_WAIT) {
                    int other = me.get_or_create_stream(op.str_arg, me.host, false);
                    me.streams[me.cur_stream] = std::max(me.streams[me.cur_stream], me.streams[other]);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_CUDA_SYNC) {
                    w.cuda_synchronize(r);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_ALLOC) {
                    double ab = 0.0;
                    int blk_id = w.alloc_block(r, op.val1, &ab);
                    if (blk_id < 0) {
                        throw std::runtime_error("CUDA out of memory on rank " + std::to_string(r));
                    }
                    alloc_handles[r][op.int1] = {blk_id, ab};
                    pc[r]++; progressed = true;
                } else if (op.type == OP_TRANSIENT) {
                    double ab = 0.0;
                    int blk_id = w.alloc_block(r, op.val1, &ab);
                    if (blk_id < 0) {
                        throw std::runtime_error("CUDA out of memory on rank " + std::to_string(r));
                    }
                    w.free_block(r, blk_id, ab);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_FREE) {
                    auto it = alloc_handles[r].find(op.int1);
                    if (it != alloc_handles[r].end()) {
                        w.free_block(r, it->second.first, it->second.second);
                        alloc_handles[r].erase(it);
                    }
                    pc[r]++; progressed = true;
                } else if (op.type == OP_TRANSFER) {
                    w.transfer(r, op.name, op.val1, op.val3, op.val2, op.str_arg, op.args_json);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_TRANSFER_FLOW) {
                    w.transfer_flow(r, op.name, op.val1, op.val3, op.val2, op.flow_chans, op.flow_caps, op.args_json);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_SHARED_TRANSFER) {
                    w.shared_transfer(r, op.name, op.val1, op.val3, op.val2, op.flow_chans, op.flow_caps, -1.0, op.args_json);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_RECORD_EVENT) {
                    events[r][op.int1] = std::max(me.streams[me.cur_stream], me.host);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_WAIT_EVENT) {
                    me.streams[me.cur_stream] = std::max(me.streams[me.cur_stream], events[r][op.int1]);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_SYNC_EVENT) {
                    me.host = std::max(me.host, events[r][op.int1]);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_SCOPE_PUSH) {
                    me.scope_stack.push_back(op.str_arg);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_SCOPE_POP) {
                    if (!me.scope_stack.empty()) me.scope_stack.pop_back();
                    pc[r]++; progressed = true;
                } else if (op.type == OP_WAIT_ASYNC_COLL) {
                    me.streams[me.cur_stream] = std::max(me.streams[me.cur_stream], async_coll_end[r]);
                    pc[r]++; progressed = true;
                } else if (op.type == OP_COLL) {
                    std::vector<int> g = op.group;
                    if (g.empty()) {
                        g.resize(size);
                        for (int i = 0; i < size; ++i) g[i] = i;
                    }
                    std::string gkey = make_group_key(g);
                    int seq = gseq[r][gkey];
                    std::string ckey = gkey + "#" + std::to_string(seq);
                    auto& rec = colls[ckey];
                    if (rec.group.empty()) {
                        rec.name = op.name;
                        rec.group = g;
                        rec.t_arrived.assign(size, 0.0);
                        rec.hold.assign(size, -1.0);
                        rec.stream_id.assign(size, 0);
                        rec.arrived.assign(size, false);
                    }
                    if (!rec.arrived[r]) {
                        bool async_op = (op.int2 != 0);
                        int sid = async_op ? me.get_or_create_stream("nccl", 0.0, false) : me.cur_stream;
                        double extra_host = 0.0, extra_sms = 0.0;
                        if (net_cost_fn) {
                            auto nc = net_cost_fn(op.name, op.val1, g);
                            extra_host = nc.first;
                            extra_sms = nc.second;
                        }
                        double hold = -1.0;
                        double t = w.coll_prepare_rank(r, gkey, sid, extra_host, extra_sms, &hold);
                        rec.t_arrived[r] = t;
                        rec.hold[r] = hold;
                        rec.stream_id[r] = sid;
                        rec.arrived[r] = true;
                        rec.count++;
                        progressed = true;

                        if (rec.count == g.size()) {
                            double max_t = 0.0;
                            for (int gr : g) max_t = std::max(max_t, rec.t_arrived[gr]);
                            rec.start_t = max_t;
                            double d = comm_fn ? comm_fn(op.name, op.val1, g) : 0.0;
                            rec.end_t = max_t + d;
                            rec.finished = true;
                        }
                    }
                    if (rec.finished) {
                        bool async_op = (op.int2 != 0);
                        bool set_lane = (has_nc || async_op);
                        double extra_sms = net_cost_fn ? net_cost_fn(op.name, op.val1, g).second : 0.0;
                        w.coll_finish_rank(r, op.name, gkey, rec.stream_id[r], async_op, set_lane,
                                           rec.t_arrived[r], rec.start_t, rec.end_t,
                                           op.val2, extra_sms, rec.hold[r], op.val1);
                        async_coll_end[r] = rec.end_t;
                        gseq[r][gkey] = seq + 1;
                        blocked[r] = false;
                        pc[r]++; progressed = true;
                    } else {
                        blocked[r] = true;
                        break;
                    }
                } else if (op.type == OP_ALL_TO_ALL) {
                    std::vector<int> g(size);
                    for (int i = 0; i < size; ++i) g[i] = i;
                    std::string gkey = make_group_key(g);
                    int seq = gseq[r][gkey];
                    std::string ckey = gkey + "#" + std::to_string(seq);
                    auto& rec = colls[ckey];
                    if (rec.group.empty()) {
                        rec.name = op.name;
                        rec.group = g;
                        rec.t_arrived.assign(size, 0.0);
                        rec.hold.assign(size, -1.0);
                        rec.stream_id.assign(size, 0);
                        rec.arrived.assign(size, false);
                        rec.end_ts.assign(size, 0.0);
                        rec.s_flat.assign(size * size, 0.0);
                    }
                    if (!rec.arrived[r]) {
                        int sid = me.cur_stream;
                        double hold = -1.0;
                        // In emu.py, dist.all_to_all supplies custom `us`, so net_cost is NOT applied.
                        double t = w.coll_prepare_rank(r, gkey, sid, 0.0, 0.0, &hold);
                        rec.t_arrived[r] = t;
                        rec.hold[r] = hold;
                        rec.stream_id[r] = sid;
                        for (int d = 0; d < size && d < static_cast<int>(op.send_bytes.size()); ++d) {
                            rec.s_flat[r * size + d] = op.send_bytes[d];
                        }
                        rec.arrived[r] = true;
                        rec.count++;
                        progressed = true;

                        if (rec.count == g.size()) {
                            double max_t = 0.0;
                            for (int gr : g) max_t = std::max(max_t, rec.t_arrived[gr]);
                            rec.start_t = max_t;
                            std::vector<double> durs(size, 0.0);
                            if (a2a_fn) {
                                durs = a2a_fn(rec.s_flat, size, op.val1);
                            }
                            for (int gr = 0; gr < size; ++gr) {
                                rec.end_ts[gr] = max_t + (gr < static_cast<int>(durs.size()) ? durs[gr] : 0.0);
                            }
                            rec.finished = true;
                        }
                    }
                    if (rec.finished) {
                        double sum_bytes = 0.0;
                        for (double b : op.send_bytes) sum_bytes += b;
                        w.coll_finish_rank(r, op.name, gkey, rec.stream_id[r], false, has_nc,
                                           rec.t_arrived[r], rec.start_t, rec.end_ts[r],
                                           op.val2, 0.0, rec.hold[r], sum_bytes);
                        async_coll_end[r] = rec.end_ts[r];
                        gseq[r][gkey] = seq + 1;
                        blocked[r] = false;
                        pc[r]++; progressed = true;
                    } else {
                        blocked[r] = true;
                        break;
                    }
                } else if (op.type == OP_ISEND || op.type == OP_IRECV) {
                    bool is_send = (op.type == OP_ISEND);
                    int peer = op.int1;
                    int a = is_send ? r : peer;
                    int b = is_send ? peer : r;
                    int seq = is_send ? nsend[r][peer]++ : nrecv[r][peer]++;
                    std::string pkey = std::to_string(a) + "->" + std::to_string(b) + "#" + std::to_string(seq);
                    if (net_cost_fn) {
                        std::vector<int> gp = {a, b};
                        me.host += net_cost_fn("p2p", op.val1, gp).first;
                    }
                    std::string lane_k = is_send ? "isend" : "irecv";
                    double lane_t = me.lane.count(lane_k) ? me.lane[lane_k] : 0.0;
                    double t = std::max({me.streams[me.cur_stream], me.host, lane_t});
                    auto& m = p2ps[pkey];
                    if (is_send) {
                        m.has_send = true; m.t_send = t; m.bytes = op.val1;
                    } else {
                        m.has_recv = true; m.t_recv = t;
                    }
                    if (m.has_send && m.has_recv && !m.finished) {
                        m.start_t = std::max(m.t_send, m.t_recv);
                        std::vector<int> gp = {a, b};
                        double d = comm_fn ? comm_fn("p2p", m.bytes, gp) : 0.0;
                        m.end_t = m.start_t + d;
                        m.finished = true;
                    }
                    p2p_handles[r][op.int2] = P2PWaitInfo{pkey, is_send, peer, m.bytes};
                    pc[r]++; progressed = true;
                } else if (op.type == OP_WAIT_P2P) {
                    const auto& hw = p2p_handles[r][op.int1];
                    const auto& m = p2ps[hw.key];
                    if (!m.finished) {
                        blocked[r] = true;
                        break;
                    }
                    double t = std::max(me.streams[me.cur_stream], me.host);
                    double end_t = me.streams[me.cur_stream] = std::max(t, m.end_t);
                    if (net_cost_fn) {
                        std::string lk = hw.is_send ? "isend" : "irecv";
                        me.lane[lk] = std::max(me.lane[lk], m.end_t);
                        std::vector<int> gp = {r, hw.peer};
                        me.late += net_cost_fn("p2p_late", m.bytes, gp).first;
                    }
                    TraceEvent ev;
                    ev.name_id = w.intern_name(hw.is_send ? "isend" : "irecv");
                    ev.cat = CAT_COMM;
                    ev.ts = t;
                    ev.dur = end_t - t;
                    ev.wait = std::max(0.0, std::min(end_t, m.start_t) - t);
                    ev.stream_id = me.cur_stream;
                    ev.scope_id = w.intern_scope(me.current_scope());
                    std::ostringstream oss;
                    oss << "{\"peer\":" << hw.peer << ",\"bytes\":" << m.bytes << "}";
                    ev.args_json = oss.str();
                    me.trace.push_back(std::move(ev));
                    blocked[r] = false;
                    pc[r]++; progressed = true;
                }
            }
            if (pc[r] >= ops[r].size() && !done[r]) {
                done[r] = true;
                active--;
            }
        }
        if (!progressed && active > 0) {
            std::ostringstream oss;
            oss << "deadlock detected in SimEngine:";
            for (int r = 0; r < size; ++r) {
                if (!done[r] && pc[r] < ops[r].size()) {
                    oss << " r" << r << "(pc=" << pc[r] << ",type=" << ops[r][pc[r]].type << ",peer=" << ops[r][pc[r]].int1 << ")";
                }
            }
            throw std::runtime_error(oss.str());
        }
    }
    return w;
}

} // namespace emu

// ============================================================================
// C ABI for Python ctypes binding (emu_cpp.py)
// ============================================================================
extern "C" {

void* emu_world_create(int size, double capacity, uint64_t seed, int has_net_cost) {
    return new emu::WorldState(size, capacity, seed, has_net_cost != 0);
}

void emu_world_destroy(void* ptr) {
    delete static_cast<emu::WorldState*>(ptr);
}

int emu_rank_get_stream(void* ptr, int r, const char* name, double init_t, int is_worker) {
    auto* w = static_cast<emu::WorldState*>(ptr);
    return w->ranks[r].get_or_create_stream(name, init_t, is_worker != 0);
}

void emu_rank_set_cur_stream(void* ptr, int r, int sid) {
    static_cast<emu::WorldState*>(ptr)->ranks[r].cur_stream = sid;
}

int emu_rank_get_cur_stream(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].cur_stream;
}

double emu_rank_get_host(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].host;
}

void emu_rank_set_host(void* ptr, int r, double t) {
    static_cast<emu::WorldState*>(ptr)->ranks[r].host = t;
}

double emu_rank_get_stream_t(void* ptr, int r, int sid) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].streams[sid];
}

void emu_rank_set_stream_t(void* ptr, int r, int sid, double t) {
    static_cast<emu::WorldState*>(ptr)->ranks[r].streams[sid] = t;
}

void emu_rank_scope_push(void* ptr, int r, const char* name) {
    static_cast<emu::WorldState*>(ptr)->ranks[r].scope_stack.emplace_back(name);
}

void emu_rank_scope_pop(void* ptr, int r) {
    auto& st = static_cast<emu::WorldState*>(ptr)->ranks[r].scope_stack;
    if (!st.empty()) st.pop_back();
}

double emu_kernel(void* ptr, int r, const char* name, double us, double host_us,
                  double jitter_us, int parts, int grid, const char* args_json, int ctas) {
    return static_cast<emu::WorldState*>(ptr)->kernel(
        r, name, us, host_us, jitter_us, parts, grid, args_json ? args_json : "{}", ctas);
}

double emu_transfer_flow(void* ptr, int r, const char* name, double nbytes, double lat, double bw,
                         int n, const char** chans, const double* caps, const double* weights, const char* args_json) {
    std::vector<std::string> c(chans, chans + n);
    std::vector<double> k(caps, caps + n);
    std::vector<double> w;
    if (weights) w.assign(weights, weights + n);
    return static_cast<emu::WorldState*>(ptr)->transfer_flow(r, name, nbytes, lat, bw, c, k, args_json ? args_json : "{}", w);
}

double emu_shared_transfer(void* ptr, int r, const char* name, double nbytes, double lat, double bw,
                           int n, const char** chans, const double* caps, double start_t,
                           const char* args_json, double* out_first) {
    std::vector<std::string> c(chans, chans + n);
    std::vector<double> k(caps, caps + n);
    return static_cast<emu::WorldState*>(ptr)->shared_transfer(
        r, name, nbytes, lat, bw, c, k, start_t, args_json ? args_json : "{}", out_first);
}

int emu_buf_create(void* ptr, int r, double nbytes, const char* name) {
    return static_cast<emu::WorldState*>(ptr)->buf_create(r, nbytes, name ? name : "tensor");
}

int emu_buf_free(void* ptr, int r, int buf_id) {
    return static_cast<emu::WorldState*>(ptr)->buf_free(r, buf_id);
}

int emu_buf_access(void* ptr, int r, int buf_id, int is_write, double start_t, double end_t) {
    return static_cast<emu::WorldState*>(ptr)->buf_access(r, buf_id, is_write != 0, start_t, end_t);
}

const char* emu_last_hazard_msg(void* ptr) {
    return static_cast<emu::WorldState*>(ptr)->last_hazard_msg.c_str();
}

double emu_transfer(void* ptr, int r, const char* name, double nbytes,
                    double lat, double bw, const char* chan, const char* args_json) {
    return static_cast<emu::WorldState*>(ptr)->transfer(
        r, name, nbytes, lat, bw, chan, args_json ? args_json : "{}");
}

void emu_cpu_task(void* ptr, int r, const char* name, double us) {
    static_cast<emu::WorldState*>(ptr)->cpu_task(r, name, us);
}

void emu_cuda_synchronize(void* ptr, int r) {
    static_cast<emu::WorldState*>(ptr)->cuda_synchronize(r);
}

int emu_alloc(void* ptr, int r, double nbytes) {
    return static_cast<emu::WorldState*>(ptr)->alloc(r, nbytes) ? 1 : 0;
}

int emu_alloc_block(void* ptr, int r, double nbytes, double* out_alloc_bytes) {
    return static_cast<emu::WorldState*>(ptr)->alloc_block(r, nbytes, out_alloc_bytes);
}

void emu_free_block(void* ptr, int r, int blk_id, double fallback_nbytes) {
    static_cast<emu::WorldState*>(ptr)->free_block(r, blk_id, fallback_nbytes);
}

void emu_empty_cache(void* ptr, int r) {
    static_cast<emu::WorldState*>(ptr)->empty_cache(r);
}

void emu_reset_peak_mem(void* ptr, int r) {
    static_cast<emu::WorldState*>(ptr)->reset_peak_mem(r);
}

void emu_transient(void* ptr, int r, double nbytes) {
    static_cast<emu::WorldState*>(ptr)->transient(r, nbytes);
}

void emu_free(void* ptr, int r, double nbytes) {
    static_cast<emu::WorldState*>(ptr)->free_mem(r, nbytes);
}

double emu_mem_allocated(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].mem;
}

double emu_max_mem_allocated(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].peak;
}

double emu_mem_reserved(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->mem_reserved(r);
}

double emu_max_mem_reserved(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->max_mem_reserved(r);
}

double emu_coll_prepare_rank(void* ptr, int r, const char* lane_key, int sid,
                             double extra_host_us, double extra_sms, double* out_hold) {
    return static_cast<emu::WorldState*>(ptr)->coll_prepare_rank(
        r, lane_key, sid, extra_host_us, extra_sms, out_hold);
}

void emu_coll_finish_rank(void* ptr, int r, const char* name, const char* lane_key,
                          int sid, int async_op, int set_lane,
                          double t, double start_t, double end_t,
                          double host_us, double extra_sms, double hold, double nbytes) {
    static_cast<emu::WorldState*>(ptr)->coll_finish_rank(
        r, name, lane_key, sid, async_op != 0, set_lane != 0,
        t, start_t, end_t, host_us, extra_sms, hold, nbytes);
}

double emu_p2p_get_lane(void* ptr, int r, const char* kind) {
    const auto& l = static_cast<emu::WorldState*>(ptr)->ranks[r].lane;
    auto it = l.find(kind);
    return (it != l.end()) ? it->second : 0.0;
}

void emu_p2p_finish_wait(void* ptr, int r, const char* kind, int peer,
                         double start_t, double end_t, double bytes,
                         int has_net_cost, double late_host_us) {
    auto* w = static_cast<emu::WorldState*>(ptr);
    auto& me = w->ranks[r];
    double t = std::max(me.streams[me.cur_stream], me.host);
    double end_val = me.streams[me.cur_stream] = std::max(t, end_t);
    if (has_net_cost) {
        double prev = me.lane.count(kind) ? me.lane[kind] : 0.0;
        me.lane[kind] = std::max(prev, end_t);
        me.late += late_host_us;
    }
    emu::TraceEvent ev;
    ev.name_id = w->intern_name(kind);
    ev.cat = emu::CAT_COMM;
    ev.ts = t;
    ev.dur = end_val - t;
    ev.wait = std::max(0.0, std::min(end_val, start_t) - t);
    ev.stream_id = me.cur_stream;
    ev.scope_id = w->intern_scope(me.current_scope());
    std::ostringstream oss;
    oss << "{\"peer\":" << peer << ",\"bytes\":" << bytes << "}";
    ev.args_json = oss.str();
    me.trace.push_back(std::move(ev));
}

double emu_world_total_us(void* ptr) {
    return static_cast<emu::WorldState*>(ptr)->total_us();
}

double emu_world_kernel_overlap_us(void* ptr) {
    return static_cast<emu::WorldState*>(ptr)->kernel_overlap_us();
}

size_t emu_trace_count(void* ptr, int r) {
    return static_cast<emu::WorldState*>(ptr)->ranks[r].trace.size();
}

void emu_trace_get(void* ptr, int r, size_t idx,
                   const char** out_name, int* out_cat, double* out_ts,
                   double* out_dur, double* out_wait, const char** out_stream,
                   const char** out_scope, const char** out_args) {
    const auto* w = static_cast<const emu::WorldState*>(ptr);
    const auto& rk = w->ranks[r];
    const auto& ev = rk.trace[idx];
    *out_name = w->names[ev.name_id].c_str();
    *out_cat = static_cast<int>(ev.cat);
    *out_ts = ev.ts;
    *out_dur = ev.dur;
    *out_wait = ev.wait;
    *out_stream = rk.stream_names[ev.stream_id].c_str();
    *out_scope = w->scopes[ev.scope_id].c_str();
    *out_args = ev.args_json.c_str();
}

void emu_a2a_us(int R, const double* S, double B_out, double B_in, double B_flow,
                double B_self, double mix_k, double lat_us, double* out) {
    emu::a2a_us(R, S, B_out, B_in, B_flow, B_self, mix_k, lat_us, out);
}

void emu_set_static_curve(const double* xs, const double* ys, int n, double streamk_short_ratio) {
    emu::set_static_curve(xs, ys, n, streamk_short_ratio);
}

void emu_a2a_xnode_us(int R, int node_size, const double* S, double B_out, double B_in, double B_flow,
                      double B_self, double B_nic, double mix_k, double lat_us, int has_lat, double* out) {
    emu::a2a_xnode_us(R, node_size, S, B_out, B_in, B_flow, B_self, B_nic, mix_k, lat_us, has_lat, out);
}

} // extern "C"
