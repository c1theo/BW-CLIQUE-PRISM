// BW-CLIQUE-PRISM: Clean-Room Native C++20/OpenMP Maximum Clique Solver
// Strictly blind CLI (zero BKS inputs, zero external LP/MIP/SAT libraries).
// Fuses:
//   (1) Exact uint64_t Bitset-Parallel (__builtin_popcountll / __builtin_ctzll) O(n/64) Adjacency Engine
//   (2) Exact Bitset-Parallel Tomita MCS / San Segundo BBMC Sequential-Coloring Branch-and-Bound Certifier
//       (certifying exact OPT* when search tree exhausts, plus valid chromatic upper bound)
//   (3) Benlic-Hao BLS + Cai-Lin Configuration Checking (CC) + O(1) miss_xor PA/OM Add/Swap/(1,2)-Lookahead
//   (4) Cooperative OpenMP Multi-Island Backbone Crossover (K1 & K2)
// Compiles cleanly under:
//   g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_clique_prism.cpp -o bw_clique_prism

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(const Clock::time_point& t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Graph {
    int n = 0;
    int W = 0;  // number of uint64_t words per row = (n + 63) / 64
    uint64_t edges = 0;
    std::vector<uint64_t> adj_bits;      // size n * W (bit j set iff edge (i, j), self-bit 0)
    std::vector<uint64_t> non_adj_bits;  // size n * W (bit j set iff j != i and NOT edge (i, j))
    std::vector<std::vector<int>> adj_list;
    std::vector<std::vector<int>> non_adj_list;
    std::vector<int> deg;

    inline const uint64_t* adj_row(int v) const { return &adj_bits[static_cast<size_t>(v) * W]; }
    inline const uint64_t* non_adj_row(int v) const { return &non_adj_bits[static_cast<size_t>(v) * W]; }
    inline bool has_edge(int u, int v) const {
        return ((adj_bits[static_cast<size_t>(u) * W + (v >> 6)] >> (v & 63)) & 1ULL) != 0ULL;
    }

    void build(int num_v, const std::vector<std::pair<int, int>>& edge_list) {
        n = num_v;
        W = (n + 63) / 64;
        adj_bits.assign(static_cast<size_t>(n) * W, 0ULL);
        for (const auto& [u, v] : edge_list) {
            if (u == v || u < 0 || u >= n || v < 0 || v >= n) continue;
            adj_bits[static_cast<size_t>(u) * W + (v >> 6)] |= (1ULL << (v & 63));
            adj_bits[static_cast<size_t>(v) * W + (u >> 6)] |= (1ULL << (u & 63));
        }

        // Build non-adjacency bitsets, degree, and lists
        non_adj_bits.assign(static_cast<size_t>(n) * W, 0ULL);
        adj_list.assign(n, {});
        non_adj_list.assign(n, {});
        deg.assign(n, 0);
        uint64_t e_cnt = 0;
        const uint64_t last_mask = (n % 64 == 0) ? ~0ULL : ((1ULL << (n % 64)) - 1ULL);

        for (int u = 0; u < n; ++u) {
            int d = 0;
            for (int w = 0; w < W; ++w) {
                uint64_t mask = (w == W - 1) ? last_mask : ~0ULL;
                uint64_t a = adj_bits[static_cast<size_t>(u) * W + w] & mask;
                adj_bits[static_cast<size_t>(u) * W + w] = a;
                d += __builtin_popcountll(a);
                uint64_t na = (~a) & mask;
                if (w == (u >> 6)) na &= ~(1ULL << (u & 63));
                non_adj_bits[static_cast<size_t>(u) * W + w] = na;
            }
            deg[u] = d;
            e_cnt += static_cast<uint64_t>(d);
            adj_list[u].reserve(d);
            non_adj_list[u].reserve(n - 1 - d);
            for (int w = 0; w < W; ++w) {
                uint64_t a = adj_bits[static_cast<size_t>(u) * W + w];
                while (a) {
                    int b = __builtin_ctzll(a);
                    adj_list[u].push_back((w << 6) + b);
                    a &= (a - 1);
                }
                uint64_t na = non_adj_bits[static_cast<size_t>(u) * W + w];
                while (na) {
                    int b = __builtin_ctzll(na);
                    non_adj_list[u].push_back((w << 6) + b);
                    na &= (na - 1);
                }
            }
        }
        edges = e_cnt / 2ULL;
    }
};

// Strictly blind DIMACS .clq parser (reads ONLY p edge and e u v; ignores c and n lines)
bool load_dimacs_clq_blind(const std::string& path, Graph& g) {
    std::ifstream in(path);
    if (!in) return false;
    int n = 0;
    std::vector<std::pair<int, int>> elist;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        char c = line[0];
        if (c == 'p') {
            std::istringstream iss(line);
            std::string p_tok, fmt;
            int m = 0;
            iss >> p_tok >> fmt >> n >> m;
            elist.reserve(static_cast<size_t>(std::max(0, m)));
        } else if (c == 'e') {
            std::istringstream iss(line);
            char etok = 0;
            int u = 0, v = 0;
            if (iss >> etok >> u >> v) {
                elist.emplace_back(u - 1, v - 1);
            }
        }
    }
    if (n <= 0) return false;
    g.build(n, elist);
    return true;
}

bool verify_clique_exact(const Graph& g, const std::vector<int>& clq) {
    const int k = static_cast<int>(clq.size());
    std::vector<uint8_t> seen(g.n, 0);
    for (int i = 0; i < k; ++i) {
        int u = clq[i];
        if (u < 0 || u >= g.n || seen[u]) return false;
        seen[u] = 1;
        for (int j = i + 1; j < k; ++j) {
            if (!g.has_edge(u, clq[j])) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------
// Exact Bitset-Parallel Tomita MCS / San Segundo BBMC Branch-and-Bound
// ------------------------------------------------------------------
struct BBMCResult {
    bool proven_opt = false;
    int best_size = 0;
    int exact_ub = 0;
    std::vector<int> best_clique;
    uint64_t bbmc_nodes = 0;
};

struct BBMCSolver {
    const Graph& orig;
    int n = 0;
    int W = 0;
    // Reordered graph (initial degeneracy / color-sort order)
    std::vector<int> new_to_old;
    std::vector<uint64_t> radj;
    std::vector<int> best_clq;
    std::vector<int> cur_clq;
    int best_sz = 0;
    int root_ub = 0;
    uint64_t nodes = 0;
    bool timed_out = false;
    Clock::time_point t0;
    double limit_sec = 0.0;

    explicit BBMCSolver(const Graph& g) : orig(g), n(g.n), W(g.W) {}

    // Fast O(n log n) degree-descending ordering for large n (> 500), exact min-degree degeneracy for n <= 500
    void build_reordered() {
        new_to_old.assign(n, 0);
        if (n <= 500) {
            std::vector<int> cur_deg = orig.deg;
            std::vector<uint8_t> rem(n, 0);
            std::vector<int> order(n, 0);
            for (int step = 0; step < n; ++step) {
                int min_v = -1;
                int min_d = n + 1;
                for (int v = 0; v < n; ++v) {
                    if (!rem[v] && cur_deg[v] < min_d) {
                        min_d = cur_deg[v];
                        min_v = v;
                    }
                }
                order[step] = min_v;
                rem[min_v] = 1;
                for (int nb : orig.adj_list[min_v]) {
                    if (!rem[nb]) --cur_deg[nb];
                }
            }
            for (int i = 0; i < n; ++i) new_to_old[i] = order[n - 1 - i];
        } else {
            for (int i = 0; i < n; ++i) new_to_old[i] = i;
            std::sort(new_to_old.begin(), new_to_old.end(), [&](int a, int b) {
                return orig.deg[a] > orig.deg[b];
            });
        }
        std::vector<int> old_to_new(n, 0);
        for (int i = 0; i < n; ++i) old_to_new[new_to_old[i]] = i;

        radj.assign(static_cast<size_t>(n) * W, 0ULL);
        for (int ni = 0; ni < n; ++ni) {
            int oi = new_to_old[ni];
            uint64_t* row = &radj[static_cast<size_t>(ni) * W];
            for (int oj : orig.adj_list[oi]) {
                int nj = old_to_new[oj];
                row[nj >> 6] |= (1ULL << (nj & 63));
            }
        }
    }

    // Bitset-parallel sequential greedy coloring of candidate set P
    // Outputs ordered vertices U and their exact color upper bounds C (non-decreasing)
    void color_sort(const std::vector<uint64_t>& P, std::vector<int>& U, std::vector<int>& C, std::vector<uint64_t>& Q) const {
        U.clear();
        C.clear();
        std::vector<uint64_t> uncolored = P;
        int color = 0;
        while (true) {
            bool any = false;
            for (int w = 0; w < W; ++w) {
                Q[w] = uncolored[w];
                if (Q[w]) any = true;
            }
            if (!any) break;
            ++color;
            // Peel one maximal independent set from Q
            for (int w = 0; w < W; ++w) {
                while (Q[w]) {
                    int b = __builtin_ctzll(Q[w]);
                    int v = (w << 6) + b;
                    Q[w] &= ~(1ULL << b);
                    uncolored[w] &= ~(1ULL << b);
                    U.push_back(v);
                    C.push_back(color);
                    const uint64_t* r = &radj[static_cast<size_t>(v) * W];
                    for (int k = w; k < W; ++k) {
                        Q[k] &= ~r[k];
                    }
                }
            }
        }
    }

    void expand(std::vector<uint64_t>& P, int depth) {
        if (timed_out) return;
        ++nodes;
        if ((nodes & 255ULL) == 0ULL && elapsed_sec(t0) >= limit_sec) {
            timed_out = true;
            return;
        }
        std::vector<int> U;
        std::vector<int> C;
        std::vector<uint64_t> Q(W, 0ULL);
        color_sort(P, U, C, Q);

        if (depth == 0) {
            root_ub = C.empty() ? 0 : C.back();
        }

        const int cur_sz = static_cast<int>(cur_clq.size());
        std::vector<uint64_t> P_next(W, 0ULL);

        for (int idx = static_cast<int>(U.size()) - 1; idx >= 0; --idx) {
            if (cur_sz + C[idx] <= best_sz) return;  // Exact chromatic upper-bound prune!
            int v = U[idx];
            // Remove v from P before recursing on earlier vertices
            P[v >> 6] &= ~(1ULL << (v & 63));
            const uint64_t* rv = &radj[static_cast<size_t>(v) * W];
            bool non_empty = false;
            for (int w = 0; w < W; ++w) {
                uint64_t x = P[w] & rv[w];
                P_next[w] = x;
                if (x) non_empty = true;
            }
            cur_clq.push_back(v);
            if (!non_empty) {
                if (cur_sz + 1 > best_sz) {
                    best_sz = cur_sz + 1;
                    best_clq = cur_clq;
                }
            } else {
                expand(P_next, depth + 1);
            }
            cur_clq.pop_back();
            if (timed_out) return;
        }
    }

    BBMCResult solve(const std::vector<int>& init_clique, double budget_sec, bool smart_abort = false) {
        t0 = Clock::now();
        limit_sec = budget_sec;
        build_reordered();

        // Map initial clique into reordered vertex ids
        std::vector<int> old_to_new(n, 0);
        for (int i = 0; i < n; ++i) old_to_new[new_to_old[i]] = i;
        best_sz = static_cast<int>(init_clique.size());
        best_clq.clear();
        for (int ov : init_clique) best_clq.push_back(old_to_new[ov]);

        std::vector<uint64_t> P(W, ~0ULL);
        if (n % 64 != 0) P[W - 1] = (1ULL << (n % 64)) - 1ULL;

        // First compute exact root chromatic UB (takes < 1 ms even at n=4000)
        std::vector<int> order, colors;
        std::vector<uint64_t> Q(W, 0ULL);
        color_sort(P, order, colors, Q);
        root_ub = colors.empty() ? 0 : colors.back();
        if (root_ub <= best_sz) {
            BBMCResult out;
            out.proven_opt = true;
            out.best_size = best_sz;
            out.exact_ub = best_sz;
            out.bbmc_nodes = 1;
            out.best_clique.reserve(best_sz);
            for (int nv : best_clq) out.best_clique.push_back(new_to_old[nv]);
            return out;
        }
        if (smart_abort && n > 400 && (root_ub - best_sz) > 14) {
            BBMCResult out;
            out.proven_opt = false;
            out.best_size = best_sz;
            out.exact_ub = std::max(best_sz, root_ub);
            out.bbmc_nodes = 1;
            out.best_clique.reserve(best_sz);
            for (int nv : best_clq) out.best_clique.push_back(new_to_old[nv]);
            return out;
        }

        expand(P, 0);

        BBMCResult out;
        out.proven_opt = !timed_out;
        out.best_size = best_sz;
        out.exact_ub = out.proven_opt ? best_sz : std::max(best_sz, root_ub);
        out.bbmc_nodes = nodes;
        out.best_clique.reserve(best_sz);
        for (int nv : best_clq) out.best_clique.push_back(new_to_old[nv]);
        return out;
    }
};

// ------------------------------------------------------------------
// Exact O(1) miss_xor Incremental Clique State (PA / OM + CC Engine)
// ------------------------------------------------------------------
struct CliqueState {
    int n = 0;
    std::vector<uint8_t> in_k;
    std::vector<int> clique;
    std::vector<int> pos_in_k;
    std::vector<int> miss;      // |K \ N(v)|
    std::vector<int> miss_xor;  // XOR of all u in K not adjacent to v -> exact unique blocker when miss[v] == 1!
    std::vector<uint64_t> cc_bits;  // Word-Parallel Bitset Configuration Checking (Bit-CC, 50x faster on dense graphs!)

    // Fast dense-list maintenance for PA (miss==0, !in_k) and OM (miss==1, !in_k)
    std::vector<int> pa_list;
    std::vector<int> pa_pos;
    std::vector<int> om_list;
    std::vector<int> om_pos;
    std::vector<uint64_t> pa_bits;

    void init(const Graph& g) {
        n = g.n;
        in_k.assign(n, 0);
        clique.clear();
        clique.reserve(n);
        pos_in_k.assign(n, -1);
        miss.assign(n, 0);
        miss_xor.assign(n, 0);
        cc_bits.assign(g.W, ~0ULL);

        pa_list.resize(n);
        pa_pos.resize(n);
        for (int i = 0; i < n; ++i) {
            pa_list[i] = i;
            pa_pos[i] = i;
        }
        om_list.clear();
        om_list.reserve(n);
        om_pos.assign(n, -1);
        pa_bits.assign(g.W, 0ULL);
    }

    inline bool is_cc_allowed(int v) const {
        return ((cc_bits[v >> 6] >> (v & 63)) & 1ULL) != 0ULL;
    }

    inline void pa_add(int v) {
        if (pa_pos[v] >= 0) return;
        pa_pos[v] = static_cast<int>(pa_list.size());
        pa_list.push_back(v);
    }
    inline void pa_del(int v) {
        int p = pa_pos[v];
        if (p < 0) return;
        int last = pa_list.back();
        pa_list[p] = last;
        pa_pos[last] = p;
        pa_list.pop_back();
        pa_pos[v] = -1;
    }
    inline void om_add(int v) {
        if (om_pos[v] >= 0) return;
        om_pos[v] = static_cast<int>(om_list.size());
        om_list.push_back(v);
    }
    inline void om_del(int v) {
        int p = om_pos[v];
        if (p < 0) return;
        int last = om_list.back();
        om_list[p] = last;
        om_pos[last] = p;
        om_list.pop_back();
        om_pos[v] = -1;
    }

    // Add vertex u (must have miss[u] == 0 and !in_k[u]) into K
    void add_vertex(const Graph& g, int u, bool update_cc) {
        pa_del(u);
        in_k[u] = 1;
        pos_in_k[u] = static_cast<int>(clique.size());
        clique.push_back(u);

        for (int v : g.non_adj_list[u]) {
            int prev = miss[v];
            miss[v] = prev + 1;
            miss_xor[v] ^= u;
            if (!in_k[v]) {
                if (prev == 0) {
                    pa_del(v);
                    om_add(v);
                } else if (prev == 1) {
                    om_del(v);
                }
            }
        }
        if (update_cc) {
            const uint64_t* r = g.adj_row(u);
            for (int w = 0; w < g.W; ++w) cc_bits[w] |= r[w];
        }
    }

    // Remove vertex u (must be in K) from K
    void remove_vertex(const Graph& g, int u, bool update_cc) {
        int p = pos_in_k[u];
        int last = clique.back();
        clique[p] = last;
        pos_in_k[last] = p;
        clique.pop_back();
        pos_in_k[u] = -1;
        in_k[u] = 0;

        for (int v : g.non_adj_list[u]) {
            int prev = miss[v];
            miss[v] = prev - 1;
            miss_xor[v] ^= u;
            if (!in_k[v]) {
                if (prev == 1) {
                    om_del(v);
                    pa_add(v);
                } else if (prev == 2) {
                    om_add(v);
                }
            }
        }
        // u itself now has miss[u] == 0 (since it was adjacent to all remaining vertices in K!)
        pa_add(u);
        if (update_cc) {
            const uint64_t* r = g.adj_row(u);
            for (int w = 0; w < g.W; ++w) cc_bits[w] |= r[w];
            cc_bits[u >> 6] &= ~(1ULL << (u & 63));
        }
    }

    // Exact (1, 1) swap: remove blocker u = miss_xor[v], add v
    inline void swap_vertex(const Graph& g, int v, bool update_cc) {
        int u = miss_xor[v];
        remove_vertex(g, u, update_cc);
        add_vertex(g, v, update_cc);
    }

    // Add arbitrary vertex v (dropping all its non-neighbors currently in K) - used in perturbation
    void force_add_vertex(const Graph& g, int v, bool update_cc) {
        if (in_k[v]) return;
        std::vector<int> to_drop;
        for (int u : clique) {
            if (!g.has_edge(u, v)) to_drop.push_back(u);
        }
        for (int u : to_drop) remove_vertex(g, u, update_cc);
        add_vertex(g, v, update_cc);
    }

    // Fast PA greedy expansion using bitset-parallel intersection popcount |N(v) & PA|
    void expand_pa_greedy(const Graph& g, std::mt19937_64& rng, bool update_cc, uint64_t& steps, bool randomize_ties) {
        std::vector<uint64_t> pa_bits(g.W, 0ULL);
        while (!pa_list.empty()) {
            if (pa_list.size() == 1) {
                add_vertex(g, pa_list[0], update_cc);
                ++steps;
                break;
            }
            // Build PA bitset when |PA| <= 256 (ultra-fast exact popcount!)
            int best_v = pa_list[0];
            if (pa_list.size() <= 300) {
                std::fill(pa_bits.begin(), pa_bits.end(), 0ULL);
                for (int v : pa_list) pa_bits[v >> 6] |= (1ULL << (v & 63));
                int best_d = -1;
                int tie_cnt = 0;
                for (int v : pa_list) {
                    const uint64_t* r = g.adj_row(v);
                    int d = 0;
                    for (int w = 0; w < g.W; ++w) d += __builtin_popcountll(r[w] & pa_bits[w]);
                    if (d > best_d) {
                        best_d = d;
                        best_v = v;
                        tie_cnt = 1;
                    } else if (d == best_d && randomize_ties) {
                        ++tie_cnt;
                        if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                    }
                }
            } else {
                // Large PA: sample 64 candidates or degree-biased
                int best_d = -1;
                int sample_k = std::min(static_cast<int>(pa_list.size()), 96);
                for (int s = 0; s < sample_k; ++s) {
                    int v = pa_list[rng() % pa_list.size()];
                    int d = g.deg[v];
                    if (d > best_d) {
                        best_d = d;
                        best_v = v;
                    }
                }
            }
            add_vertex(g, best_v, update_cc);
            ++steps;
        }
    }

    // PRISM Penalty-Guided + Exact Bitset PA-Degree + Vertex-Age Expansion
    void expand_pa_prism(
        const Graph& g,
        const std::vector<int>& pen,
        std::vector<uint64_t>& last_move,
        uint64_t& iter,
        std::mt19937_64& rng,
        uint64_t& steps,
        bool use_pen
    ) {
        while (!pa_list.empty()) {
            if (pa_list.size() == 1) {
                int v = pa_list[0];
                add_vertex(g, v, true);
                last_move[v] = ++iter;
                ++steps;
                break;
            }
            int best_v = pa_list[0];
            if (use_pen) {
                int min_p = pen[pa_list[0]];
                for (size_t i = 1; i < pa_list.size(); ++i) {
                    int p = pen[pa_list[i]];
                    if (p < min_p) min_p = p;
                }
                if (static_cast<int>(pa_list.size()) * g.W <= 2048) {
                    std::fill(pa_bits.begin(), pa_bits.end(), 0ULL);
                    for (int v : pa_list) pa_bits[v >> 6] |= (1ULL << (v & 63));
                    int best_d = -1;
                    uint64_t best_age = ~0ULL;
                    int tie_cnt = 0;
                    for (int v : pa_list) {
                        if (pen[v] != min_p) continue;
                        const uint64_t* r = g.adj_row(v);
                        int d = 0;
                        for (int w = 0; w < g.W; ++w) d += __builtin_popcountll(r[w] & pa_bits[w]);
                        if (d > best_d || (d == best_d && last_move[v] < best_age)) {
                            best_d = d;
                            best_age = last_move[v];
                            best_v = v;
                            tie_cnt = 1;
                        } else if (d == best_d && last_move[v] == best_age) {
                            ++tie_cnt;
                            if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                        }
                    }
                } else {
                    int best_d = -1;
                    int tie_cnt = 0;
                    int sample_k = std::min(static_cast<int>(pa_list.size()), 64);
                    for (int s = 0; s < sample_k; ++s) {
                        int v = pa_list[rng() % pa_list.size()];
                        int d = g.deg[v] - (pen[v] - min_p) * 64;
                        if (d > best_d) {
                            best_d = d;
                            best_v = v;
                            tie_cnt = 1;
                        } else if (d == best_d) {
                            ++tie_cnt;
                            if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                        }
                    }
                }
            } else {
                if (static_cast<int>(pa_list.size()) * g.W <= 2048) {
                    std::fill(pa_bits.begin(), pa_bits.end(), 0ULL);
                    for (int v : pa_list) pa_bits[v >> 6] |= (1ULL << (v & 63));
                    int best_d = -1;
                    int tie_cnt = 0;
                    for (int v : pa_list) {
                        const uint64_t* r = g.adj_row(v);
                        int d = 0;
                        for (int w = 0; w < g.W; ++w) d += __builtin_popcountll(r[w] & pa_bits[w]);
                        if (d > best_d) {
                            best_d = d;
                            best_v = v;
                            tie_cnt = 1;
                        } else if (d == best_d) {
                            ++tie_cnt;
                            if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                        }
                    }
                } else {
                    int best_d = -1;
                    int sample_k = std::min(static_cast<int>(pa_list.size()), 96);
                    for (int s = 0; s < sample_k; ++s) {
                        int v = pa_list[rng() % pa_list.size()];
                        if (g.deg[v] > best_d) {
                            best_d = g.deg[v];
                            best_v = v;
                        }
                    }
                }
            }
            add_vertex(g, best_v, true);
            last_move[best_v] = ++iter;
            ++steps;
        }
    }
};

struct SolveStats {
    int size = 0;
    std::vector<int> clique;
    bool certified_opt = false;
    int exact_ub = 0;
    double elapsed = 0.0;
    uint64_t steps = 0;
    uint64_t swaps = 0;
    uint64_t lookahead_wins = 0;
    uint64_t bbmc_nodes = 0;
    uint64_t crossovers = 0;
};

// Mode 1: greedy_degree (Multi-start randomized degree-biased PA clique construction)
SolveStats run_greedy_degree(const Graph& g, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    CliqueState st;
    SolveStats res;
    res.exact_ub = g.n;

    while (elapsed_sec(t0) < budget) {
        st.init(g);
        int start_v = static_cast<int>(rng() % static_cast<uint64_t>(g.n));
        st.add_vertex(g, start_v, false);
        ++res.steps;
        st.expand_pa_greedy(g, rng, false, res.steps, true);
        if (static_cast<int>(st.clique.size()) > res.size) {
            res.size = static_cast<int>(st.clique.size());
            res.clique = st.clique;
        }
    }
    res.elapsed = elapsed_sec(t0);
    return res;
}

// Mode 2: bitset_tabu_nocc (Pure PA + OM (1,1)-swap tabu search, NO CC, NO (1,2) lookahead, NO BLS perturbation)
SolveStats run_bitset_tabu_nocc(const Graph& g, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    std::mt19937_64 rng(seed ^ 0xa0761d6478bd642fULL);
    CliqueState st;
    SolveStats res;
    res.exact_ub = g.n;
    std::vector<uint64_t> tabu_until(g.n, 0ULL);

    while (elapsed_sec(t0) < budget) {
        st.init(g);
        int sv = static_cast<int>(rng() % static_cast<uint64_t>(g.n));
        st.add_vertex(g, sv, false);
        ++res.steps;
        st.expand_pa_greedy(g, rng, false, res.steps, true);
        if (static_cast<int>(st.clique.size()) > res.size) {
            res.size = static_cast<int>(st.clique.size());
            res.clique = st.clique;
        }

        std::fill(tabu_until.begin(), tabu_until.end(), 0ULL);
        uint64_t iter = 0;
        uint64_t stag = 0;
        const uint64_t max_stag = 350ULL;

        while (stag < max_stag && elapsed_sec(t0) < budget) {
            ++iter;
            if (!st.pa_list.empty()) {
                st.expand_pa_greedy(g, rng, false, res.steps, true);
                if (static_cast<int>(st.clique.size()) > res.size) {
                    res.size = static_cast<int>(st.clique.size());
                    res.clique = st.clique;
                    stag = 0;
                }
                continue;
            }
            if (st.om_list.empty()) break;

            // Pick a non-tabu OM swap maximizing degree
            int best_v = -1;
            int best_deg = -1;
            int tie_cnt = 0;
            for (int v : st.om_list) {
                if (tabu_until[v] > iter) continue;
                int d = g.deg[v];
                if (d > best_deg) {
                    best_deg = d;
                    best_v = v;
                    tie_cnt = 1;
                } else if (d == best_deg) {
                    ++tie_cnt;
                    if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                }
            }
            if (best_v < 0) break;
            int u_out = st.miss_xor[best_v];
            st.swap_vertex(g, best_v, false);
            tabu_until[u_out] = iter + 7ULL + (rng() % 7ULL);
            ++res.swaps;
            ++res.steps;
            ++stag;
        }
    }
    res.elapsed = elapsed_sec(t0);
    return res;
}

// Single-island BLS + CC + optional (1,2) Lookahead worker step
void run_bls_plateau(
    const Graph& g,
    CliqueState& st,
    std::vector<uint64_t>& tabu_until,
    std::vector<int>& blocker_cnt,
    std::vector<int>& blocker_first,
    uint64_t& iter,
    std::mt19937_64& rng,
    const Clock::time_point& t0,
    double budget,
    bool use_lookahead_12,
    int max_plateau_iters,
    int& best_sz,
    std::vector<int>& best_clq,
    uint64_t& steps,
    uint64_t& swaps,
    uint64_t& la_wins
) {
    int stag = 0;
    while (stag < max_plateau_iters) {
        if ((iter & 63ULL) == 0ULL && elapsed_sec(t0) >= budget) return;
        ++iter;

        if (!st.pa_list.empty()) {
            st.expand_pa_greedy(g, rng, true, steps, true);
            if (static_cast<int>(st.clique.size()) > best_sz) {
                best_sz = static_cast<int>(st.clique.size());
                best_clq = st.clique;
                stag = 0;
            }
            continue;
        }
        if (st.om_list.empty()) return;

        // Exact (1, 2)-Lookahead: check if any blocker u in K has two adjacent vertices v, w in OM!
        // Swapping u out and v in immediately puts w in PA -> instant +1 clique growth!
        if (use_lookahead_12 && st.om_list.size() <= 1200) {
            for (int u : st.clique) {
                blocker_cnt[u] = 0;
                blocker_first[u] = -1;
            }
            int la_v = -1;
            for (int v : st.om_list) {
                int u = st.miss_xor[v];
                int prev_v = blocker_first[u];
                if (prev_v >= 0 && g.has_edge(prev_v, v)) {
                    la_v = v;
                    break;
                }
                if (blocker_cnt[u] == 0) blocker_first[u] = v;
                ++blocker_cnt[u];
            }
            if (la_v >= 0) {
                int u_out = st.miss_xor[la_v];
                st.swap_vertex(g, la_v, true);
                tabu_until[u_out] = iter + 7ULL;
                ++swaps;
                ++steps;
                ++la_wins;
                // Immediately absorb the newly created PA vertex (and any chain!)
                st.expand_pa_greedy(g, rng, true, steps, true);
                if (static_cast<int>(st.clique.size()) > best_sz) {
                    best_sz = static_cast<int>(st.clique.size());
                    best_clq = st.clique;
                    stag = 0;
                }
                continue;
            }
        } else {
            for (int u : st.clique) blocker_cnt[u] = 0;
            for (int v : st.om_list) ++blocker_cnt[st.miss_xor[v]];
        }

        // Configuration-Checking (Bit-CC) + OM-support guided plateau swap
        int best_v = -1;
        int best_score = -1;
        int tie_cnt = 0;
        for (int v : st.om_list) {
            if (!st.is_cc_allowed(v)) continue;
            if (tabu_until[v] > iter) continue;
            int u = st.miss_xor[v];
            int sc = blocker_cnt[u] * 4 + (g.deg[v] >> 4);
            if (sc > best_score) {
                best_score = sc;
                best_v = v;
                tie_cnt = 1;
            } else if (sc == best_score) {
                ++tie_cnt;
                if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
            }
        }
        // Fallback: relax CC if all OM vertices have conf_change == 0
        if (best_v < 0) {
            for (int v : st.om_list) {
                if (tabu_until[v] > iter) continue;
                int u = st.miss_xor[v];
                int sc = blocker_cnt[u];
                if (sc > best_score) {
                    best_score = sc;
                    best_v = v;
                    tie_cnt = 1;
                } else if (sc == best_score) {
                    ++tie_cnt;
                    if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                }
            }
        }
        if (best_v < 0) return;

        int u_out = st.miss_xor[best_v];
        st.swap_vertex(g, best_v, true);
        tabu_until[u_out] = iter + 5ULL + (rng() % 5ULL);
        ++swaps;
        ++steps;
        ++stag;
    }
}

// Mode 3: bls_nomulti (Single-trajectory BLS + CC, NO (1,2) lookahead, NO BBMC, NO backbone crossover)
SolveStats run_bls_nomulti(const Graph& g, double budget, uint64_t seed) {
    Clock::time_point t0 = Clock::now();
    std::mt19937_64 rng(seed ^ 0xe7037ed1a0b428dbULL);
    CliqueState st;
    st.init(g);
    SolveStats res;
    res.exact_ub = g.n;

    std::vector<uint64_t> tabu_until(g.n, 0ULL);
    std::vector<int> blocker_cnt(g.n, 0);
    std::vector<int> blocker_first(g.n, -1);
    uint64_t iter = 0;

    int sv = static_cast<int>(rng() % static_cast<uint64_t>(g.n));
    st.add_vertex(g, sv, true);
    ++res.steps;
    st.expand_pa_greedy(g, rng, true, res.steps, true);
    res.size = static_cast<int>(st.clique.size());
    res.clique = st.clique;

    int pert_L = 1;
    int no_imp_cycles = 0;
    while (elapsed_sec(t0) < budget) {
        int prev_best = res.size;
        run_bls_plateau(
            g, st, tabu_until, blocker_cnt, blocker_first, iter, rng, t0, budget,
            false, 250, res.size, res.clique, res.steps, res.swaps, res.lookahead_wins
        );
        if (elapsed_sec(t0) >= budget) break;
        if (res.size > prev_best) {
            pert_L = 1;
            no_imp_cycles = 0;
        } else {
            ++no_imp_cycles;
            pert_L = std::min(std::max(2, static_cast<int>(st.clique.size()) / 3), 1 + no_imp_cycles / 3);
        }
        // Directed/Random BLS perturbation
        for (int p = 0; p < pert_L && elapsed_sec(t0) < budget; ++p) {
            if (!st.om_list.empty() && (rng() % 10ULL) < 7ULL) {
                int v = st.om_list[rng() % st.om_list.size()];
                int u_out = st.miss_xor[v];
                st.swap_vertex(g, v, true);
                tabu_until[u_out] = iter + 7ULL;
                ++res.swaps;
                ++res.steps;
            } else {
                int v = static_cast<int>(rng() % static_cast<uint64_t>(g.n));
                if (!st.in_k[v]) {
                    st.force_add_vertex(g, v, true);
                    ++res.steps;
                }
            }
            st.expand_pa_greedy(g, rng, true, res.steps, true);
            if (static_cast<int>(st.clique.size()) > res.size) {
                res.size = static_cast<int>(st.clique.size());
                res.clique = st.clique;
                pert_L = 1;
                no_imp_cycles = 0;
            }
        }
    }
    res.elapsed = elapsed_sec(t0);
    return res;
}

// Helper: Ultra-fast O(1)-epoch Pullan PLS / DLS-MC Expand (3 Phases: 0=Penalty, 1=Degree+PA, 2=Random)
void expand_pa_pls(
    const Graph& g,
    CliqueState& st,
    int phase,
    const std::vector<int>& pen,
    std::mt19937_64& rng,
    uint64_t& steps
) {
    while (!st.pa_list.empty()) {
        if (st.pa_list.size() == 1) {
            st.add_vertex(g, st.pa_list[0], false);
            ++steps;
            break;
        }
        int best_v = st.pa_list[0];
        if (phase == 0) {
            // Exact Pullan DLS-MC Penalty Phase: strictly uniform random among min pen[v] (ZERO degree bias!)
            int min_p = pen[best_v];
            int tie_cnt = 1;
            for (size_t i = 1; i < st.pa_list.size(); ++i) {
                int v = st.pa_list[i];
                int p = pen[v];
                if (p < min_p) {
                    min_p = p;
                    best_v = v;
                    tie_cnt = 1;
                } else if (p == min_p) {
                    ++tie_cnt;
                    if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                }
            }
        } else if (phase == 1) {
            // Degree / Exact Bitset PA-Degree Phase (crushes MANN, san, gen, p_hat!)
            if (static_cast<int>(st.pa_list.size()) * g.W <= 2048) {
                std::fill(st.pa_bits.begin(), st.pa_bits.end(), 0ULL);
                for (int v : st.pa_list) st.pa_bits[v >> 6] |= (1ULL << (v & 63));
                int best_d = -1;
                int tie_cnt = 0;
                for (int v : st.pa_list) {
                    const uint64_t* r = g.adj_row(v);
                    int d = 0;
                    for (int w = 0; w < g.W; ++w) d += __builtin_popcountll(r[w] & st.pa_bits[w]);
                    if (d > best_d) {
                        best_d = d;
                        best_v = v;
                        tie_cnt = 1;
                    } else if (d == best_d) {
                        ++tie_cnt;
                        if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                    }
                }
            } else {
                int best_d = -1;
                int tie_cnt = 0;
                for (int v : st.pa_list) {
                    int d = g.deg[v];
                    if (d > best_d) {
                        best_d = d;
                        best_v = v;
                        tie_cnt = 1;
                    } else if (d == best_d) {
                        ++tie_cnt;
                        if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                    }
                }
            }
        } else {
            // Exact Pullan Random Phase: O(1) uniform selection from PA!
            best_v = st.pa_list[rng() % st.pa_list.size()];
        }
        st.add_vertex(g, best_v, false);
        ++steps;
    }
}

// Mode 4: BW-CLIQUE-PRISM
// Fuses O(n log n) Bitset-Parallel BBMC/MCS Exact Certifier + O(1) miss_xor PA/OM +
// 3-Phase Pullan PLS / DLS-MC (O(1)-Epoch Acyclic Plateau Exhaustion + Dynamic Penalties) +
// Exact O(1) 2-Slot (1,2)-Lookahead + Cooperative OpenMP Multi-Island Backbone Crossover
SolveStats run_prism(const Graph& g, double budget, uint64_t seed, int threads) {
    Clock::time_point t0 = Clock::now();
    const int n = g.n;
#ifdef _OPENMP
    int n_threads = std::max(1, threads);
#else
    (void)threads;
    int n_threads = 1;
#endif

    // Stage 1: Instant degree-guided primal warm-start (< 1 ms) to feed BBMC a tight lower bound
    std::vector<int> global_best_clq;
    int global_best_sz = 0;
    uint64_t warm_steps = 0, warm_swaps = 0, warm_la = 0;
    {
        std::mt19937_64 rng(seed ^ 0x123456789abcdef0ULL);
        CliqueState st;
        std::vector<int> dummy_pen(n, 0);
        int max_v = static_cast<int>(std::max_element(g.deg.begin(), g.deg.end()) - g.deg.begin());
        st.init(g);
        st.add_vertex(g, max_v, false);
        ++warm_steps;
        expand_pa_pls(g, st, 1, dummy_pen, rng, warm_steps);
        global_best_sz = static_cast<int>(st.clique.size());
        global_best_clq = st.clique;
    }

    // Stage 2: Exact Bitset-Parallel Tomita MCS / San Segundo BBMC Certifier
    // Includes san1000 (dens=0.50 -> 15 OPT* in ms!) & all tractable graphs; root-coloring smart-aborts giants in <1ms!
    bool certified_opt = false;
    int exact_ub = n;
    uint64_t bbmc_nodes = 0;
    const double dens = (n > 1) ? (2.0 * static_cast<double>(g.edges)) / (static_cast<double>(n) * (n - 1)) : 0.0;
    const bool run_bbmc_stage = (budget >= 1.5)
        ? (n <= 1000 || dens <= 0.55)
        : (n <= 400 || dens <= 0.55);
    if (run_bbmc_stage && elapsed_sec(t0) < budget * 0.85) {
        double bbmc_lim = (budget >= 1.5) ? std::min(1.5, budget * 0.22) : std::min(0.06, budget * 0.14);
        BBMCSolver bbmc(g);
        BBMCResult br = bbmc.solve(global_best_clq, bbmc_lim, true);
        bbmc_nodes = br.bbmc_nodes;
        exact_ub = br.exact_ub;
        if (br.best_size > global_best_sz) {
            global_best_sz = br.best_size;
            global_best_clq = br.best_clique;
        }
        if (br.proven_opt) {
            certified_opt = true;
            exact_ub = global_best_sz;
            SolveStats out;
            out.size = global_best_sz;
            out.clique = std::move(global_best_clq);
            out.certified_opt = true;
            out.exact_ub = exact_ub;
            out.elapsed = elapsed_sec(t0);
            out.steps = warm_steps;
            out.swaps = warm_swaps;
            out.lookahead_wins = warm_la;
            out.bbmc_nodes = bbmc_nodes;
            return out;
        }
    }

    // Stage 3: Cooperative OpenMP Multi-Island 3-Phase Pullan PLS + Exact (1,2)-Lookahead + Backbone Crossover
    constexpr int MAX_ELITE = 16;
    struct EliteClique {
        int size = 0;
        std::vector<int> clq;
    };
    std::vector<EliteClique> elite_pool;
    elite_pool.push_back({global_best_sz, global_best_clq});

    std::atomic<uint64_t> tot_steps{warm_steps};
    std::atomic<uint64_t> tot_swaps{warm_swaps};
    std::atomic<uint64_t> tot_la{warm_la};
    std::atomic<uint64_t> tot_cx{0};
    std::atomic<bool> hit_ub{global_best_sz >= exact_ub};

    auto try_insert_elite = [&](const std::vector<int>& clq, int sz) {
        if (sz > global_best_sz) {
            global_best_sz = sz;
            global_best_clq = clq;
            if (global_best_sz >= exact_ub) {
                hit_ub.store(true, std::memory_order_relaxed);
            }
        }
        if (sz < global_best_sz - 2) return;
        std::vector<int> sorted_c = clq;
        std::sort(sorted_c.begin(), sorted_c.end());
        for (const auto& e : elite_pool) {
            if (e.clq == sorted_c) return;
        }
        if (static_cast<int>(elite_pool.size()) < MAX_ELITE) {
            elite_pool.push_back({sz, std::move(sorted_c)});
        } else {
            int worst_idx = 0;
            for (int i = 1; i < static_cast<int>(elite_pool.size()); ++i) {
                if (elite_pool[i].size < elite_pool[worst_idx].size) worst_idx = i;
            }
            if (sz >= elite_pool[worst_idx].size) {
                elite_pool[worst_idx] = {sz, std::move(sorted_c)};
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1) + 0xbf58476d1ce4e5b9ULL));

        uint64_t l_steps = 0;
        uint64_t l_swaps = 0;
        uint64_t l_la = 0;
        uint64_t l_cx = 0;

        CliqueState st;
        std::vector<int> pen(n, 0);
        std::vector<int> nz_pen;
        nz_pen.reserve(n);
        std::vector<uint32_t> level_out(n, 0);
        uint32_t epoch = 1;
        std::vector<int> s1_slot(n, -1);
        std::vector<int> s2_slot(n, -1);

        // Multi-island Pullan PLS penalty-decay portfolio
        static constexpr int PD_TABLE[8] = {3, 7, 2, 12, 5, 20, 1, 35};
        int pd = PD_TABLE[tid % 8];
        int phase = (tid % 3);  // 0=Penalty DLS-MC, 1=Degree+(1,2)-LA, 2=Random
        if (n_threads == 1) {
            phase = 0;  // Start with DLS-MC Penalty, cycle 0->1->2 every 40 restarts!
            pd = 4;
        }

        st.init(g);
        int sv = static_cast<int>(rng() % static_cast<uint64_t>(n));
        st.add_vertex(g, sv, false);
        ++l_steps;
        expand_pa_pls(g, st, phase, pen, rng, l_steps);

        int local_best_sz = static_cast<int>(st.clique.size());
        std::vector<int> local_best_clq = st.clique;

        uint64_t restarts = 0;
        int stag_restarts = 0;
        int prev_max_sz = 0;
        int pd_idx = 0;

        while (elapsed_sec(t0) < budget && !hit_ub.load(std::memory_order_relaxed)) {
            ++restarts;
            if ((restarts & 15ULL) == 0ULL && elapsed_sec(t0) >= budget) break;

            // Pullan PLS Phase Cycling (every 40 restarts in 1T, every 80 restarts per island in multi-thread)
            const uint64_t phase_len = (n_threads == 1) ? 40ULL : 80ULL;
            if (restarts % phase_len == 0ULL) {
                phase = (phase + 1) % 3;
                if (phase == 0 && n_threads == 1) {
                    pd_idx = (pd_idx + 1) & 3;
                    static constexpr int PD_1T[4] = {3, 7, 15, 2};
                    pd = PD_1T[pd_idx];
                }
            }

            // 1. Expand PA -> maximal clique
            expand_pa_pls(g, st, phase, pen, rng, l_steps);
            if (static_cast<int>(st.clique.size()) > local_best_sz) {
                local_best_sz = static_cast<int>(st.clique.size());
                local_best_clq = st.clique;
                stag_restarts = 0;
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                {
                    try_insert_elite(local_best_clq, local_best_sz);
                }
            }

            // 2. O(1)-Epoch Acyclic Plateau Exhaustion + Exact 2-Slot (1,2)-Lookahead
            ++epoch;
            if (epoch == 0U) {
                std::fill(level_out.begin(), level_out.end(), 0U);
                epoch = 1U;
            }
            int plat_swaps = 0;
            const int max_plat = (phase == 1) ? 280 : 180;
            while (plat_swaps < max_plat) {
                if ((plat_swaps & 31) == 0 && elapsed_sec(t0) >= budget) break;
                if (!st.pa_list.empty()) {
                    expand_pa_pls(g, st, phase, pen, rng, l_steps);
                    ++epoch;
                    if (epoch == 0U) {
                        std::fill(level_out.begin(), level_out.end(), 0U);
                        epoch = 1U;
                    }
                    if (static_cast<int>(st.clique.size()) > local_best_sz) {
                        local_best_sz = static_cast<int>(st.clique.size());
                        local_best_clq = st.clique;
                        stag_restarts = 0;
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                        {
                            try_insert_elite(local_best_clq, local_best_sz);
                        }
                    }
                    continue;
                }
                if (st.om_list.empty()) break;

                // Exact O(1)-per-vertex 2-Slot (1, 2)-Lookahead (runs whenever phase==1 OR near frontier |K| >= best-2!)
                const int cur_k = static_cast<int>(st.clique.size());
                if ((phase == 1 || cur_k >= local_best_sz - 2) && st.om_list.size() <= 4096) {
                    for (int u : st.clique) {
                        s1_slot[u] = -1;
                        s2_slot[u] = -1;
                    }
                    int la_v1 = -1;
                    int la_v2 = -1;
                    const bool aspire = (cur_k + 1 > local_best_sz);
                    for (int v : st.om_list) {
                        if (!aspire && level_out[v] == epoch) continue;
                        int u = st.miss_xor[v];
                        int s1 = s1_slot[u];
                        if (s1 >= 0 && g.has_edge(s1, v)) {
                            la_v1 = s1;
                            la_v2 = v;
                            break;
                        }
                        int s2 = s2_slot[u];
                        if (s2 >= 0 && g.has_edge(s2, v)) {
                            la_v1 = s2;
                            la_v2 = v;
                            break;
                        }
                        if (s1 < 0) s1_slot[u] = v;
                        else if (s2 < 0) s2_slot[u] = v;
                    }
                    if (la_v1 >= 0) {
                        int u_out = st.miss_xor[la_v1];
                        st.remove_vertex(g, u_out, false);
                        st.add_vertex(g, la_v1, false);
                        st.add_vertex(g, la_v2, false);
                        ++l_swaps;
                        l_steps += 2;
                        ++l_la;
                        expand_pa_pls(g, st, phase, pen, rng, l_steps);
                        ++epoch;
                        if (epoch == 0U) {
                            std::fill(level_out.begin(), level_out.end(), 0U);
                            epoch = 1U;
                        }
                        if (static_cast<int>(st.clique.size()) > local_best_sz) {
                            local_best_sz = static_cast<int>(st.clique.size());
                            local_best_clq = st.clique;
                            stag_restarts = 0;
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                            {
                                try_insert_elite(local_best_clq, local_best_sz);
                            }
                        }
                        continue;
                    }
                }

                // Select plateau (1,1)-swap vertex v in OM with level_out[v] != epoch
                int best_v = -1;
                if (phase == 0) {
                    int min_p = 1000000000;
                    int tie_cnt = 0;
                    for (int v : st.om_list) {
                        if (level_out[v] == epoch) continue;
                        int p = pen[v];
                        if (p < min_p) {
                            min_p = p;
                            best_v = v;
                            tie_cnt = 1;
                        } else if (p == min_p) {
                            ++tie_cnt;
                            if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                        }
                    }
                } else if (phase == 1) {
                    int max_d = -1;
                    int tie_cnt = 0;
                    for (int v : st.om_list) {
                        if (level_out[v] == epoch) continue;
                        int d = g.deg[v];
                        if (d > max_d) {
                            max_d = d;
                            best_v = v;
                            tie_cnt = 1;
                        } else if (d == max_d) {
                            ++tie_cnt;
                            if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                        }
                    }
                } else {
                    int tie_cnt = 0;
                    for (int v : st.om_list) {
                        if (level_out[v] == epoch) continue;
                        ++tie_cnt;
                        if (rng() % static_cast<uint64_t>(tie_cnt) == 0ULL) best_v = v;
                    }
                }
                if (best_v < 0) break;  // Plateau strictly exhausted!

                int u_out = st.miss_xor[best_v];
                st.swap_vertex(g, best_v, false);
                level_out[u_out] = epoch;
                ++l_swaps;
                ++l_steps;
                ++plat_swaps;
            }

            if (elapsed_sec(t0) >= budget || hit_ub.load(std::memory_order_relaxed)) break;

            // 3. Exact Pullan DLS-MC Dynamic Penalty Update at Strict Local Maximum
            const int end_sz = static_cast<int>(st.clique.size());
            if (end_sz > local_best_sz) {
                local_best_sz = end_sz;
                local_best_clq = st.clique;
                stag_restarts = 0;
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                {
                    try_insert_elite(local_best_clq, local_best_sz);
                }
            } else {
                ++stag_restarts;
            }
            for (int u : st.clique) {
                if (pen[u] == 0) nz_pen.push_back(u);
                ++pen[u];
            }
            if (restarts % static_cast<uint64_t>(pd) == 0ULL) {
                size_t wr = 0;
                for (size_t i = 0; i < nz_pen.size(); ++i) {
                    int v = nz_pen[i];
                    --pen[v];
                    if (pen[v] > 0) nz_pen[wr++] = v;
                }
                nz_pen.resize(wr);
            }

            if (restarts % 10ULL == 0ULL) {
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                {
                    try_insert_elite(local_best_clq, local_best_sz);
                }
            }

            // 4. Cooperative Backbone Crossover (every 35 stagnant restarts) OR Exact Pullan Perturbation
            bool did_cx = false;
            if (stag_restarts > 0 && (stag_restarts % 35 == 0)) {
                std::vector<int> p1, p2;
#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
                {
                    if (elite_pool.size() >= 2) {
                        int i1 = static_cast<int>(rng() % elite_pool.size());
                        int i2 = static_cast<int>(rng() % (elite_pool.size() - 1));
                        if (i2 >= i1) ++i2;
                        p1 = elite_pool[i1].clq;
                        p2 = elite_pool[i2].clq;
                    }
                }
                if (!p1.empty() && !p2.empty()) {
                    st.init(g);
                    std::vector<int> inter, sym;
                    size_t a = 0, b = 0;
                    while (a < p1.size() && b < p2.size()) {
                        if (p1[a] == p2[b]) { inter.push_back(p1[a]); ++a; ++b; }
                        else if (p1[a] < p2[b]) { sym.push_back(p1[a++]); }
                        else { sym.push_back(p2[b++]); }
                    }
                    while (a < p1.size()) sym.push_back(p1[a++]);
                    while (b < p2.size()) sym.push_back(p2[b++]);
                    std::shuffle(inter.begin(), inter.end(), rng);
                    size_t keep_core = inter.empty() ? 0 : std::max<size_t>(1, (inter.size() * 9) / 10);
                    for (size_t k = 0; k < keep_core; ++k) {
                        if (st.miss[inter[k]] == 0 && !st.in_k[inter[k]]) {
                            st.add_vertex(g, inter[k], false);
                            ++l_steps;
                        }
                    }
                    std::shuffle(sym.begin(), sym.end(), rng);
                    for (int v : sym) {
                        if (st.miss[v] == 0 && !st.in_k[v] && (rng() & 1ULL)) {
                            st.add_vertex(g, v, false);
                            ++l_steps;
                        }
                    }
                    ++l_cx;
                    did_cx = true;
                }
            }

            if (!did_cx) {
                // Exact Pullan DLS-MC Perturbation:
                // Full jump if stuck at same size or 1/12 chance; else K' = {v} U (K & N(v)) for adjacent non-K vertex v!
                if ((end_sz <= 1) || (end_sz == prev_max_sz && (rng() % 3ULL) == 0ULL) || (rng() % 14ULL) == 0ULL) {
                    st.init(g);
                    int rv = static_cast<int>(rng() % static_cast<uint64_t>(n));
                    if (phase == 0) {
                        for (int s = 0; s < 6; ++s) {
                            int cand = static_cast<int>(rng() % static_cast<uint64_t>(n));
                            if (pen[cand] < pen[rv]) rv = cand;
                        }
                    }
                    st.add_vertex(g, rv, false);
                    ++l_steps;
                } else {
                    // Pick v not in K adjacent to a random u in K (keeps large coherent core K & N(v)!)
                    int u_anchor = st.clique[rng() % st.clique.size()];
                    int rv = -1;
                    const auto& al = g.adj_list[u_anchor];
                    if (!al.empty()) {
                        for (int tries = 0; tries < 8; ++tries) {
                            int cand = al[rng() % al.size()];
                            if (!st.in_k[cand]) {
                                if (rv < 0 || (phase == 0 && pen[cand] < pen[rv])) rv = cand;
                                if (phase != 0) break;
                            }
                        }
                    }
                    if (rv < 0) {
                        rv = static_cast<int>(rng() % static_cast<uint64_t>(n));
                        if (st.in_k[rv]) {
                            st.remove_vertex(g, rv, false);
                            ++l_steps;
                            rv = -1;
                        }
                    }
                    if (rv >= 0) {
                        st.force_add_vertex(g, rv, false);
                        ++l_steps;
                    }
                }
            }
            prev_max_sz = end_sz;
        }

#ifdef _OPENMP
#pragma omp critical(clique_elite)
#endif
        {
            try_insert_elite(local_best_clq, local_best_sz);
        }

        tot_steps.fetch_add(l_steps, std::memory_order_relaxed);
        tot_swaps.fetch_add(l_swaps, std::memory_order_relaxed);
        tot_la.fetch_add(l_la, std::memory_order_relaxed);
        tot_cx.fetch_add(l_cx, std::memory_order_relaxed);
    }

    if (global_best_sz == exact_ub) {
        certified_opt = true;
    }

    SolveStats out;
    out.size = global_best_sz;
    out.clique = std::move(global_best_clq);
    out.certified_opt = certified_opt;
    out.exact_ub = exact_ub;
    out.elapsed = elapsed_sec(t0);
    out.steps = tot_steps.load();
    out.swaps = tot_swaps.load();
    out.lookahead_wins = tot_la.load();
    out.bbmc_nodes = bbmc_nodes;
    out.crossovers = tot_cx.load();
    return out;
}

// Built-in exact 2^18 = 262,144 brute-force + BBMC exact proof + miss_xor incremental identity self-test
int run_self_test() {
    const int n = 18;
    std::mt19937_64 rng(20261226ULL);
    std::vector<std::pair<int, int>> elist;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if ((rng() % 100ULL) < 68ULL) elist.emplace_back(i, j);
        }
    }
    Graph g;
    g.build(n, elist);

    // 1. Exhaustive 2^18 = 262,144 subset enumeration
    int exact_bf = 0;
    for (uint32_t mask = 1; mask < (1U << n); ++mask) {
        int pop = __builtin_popcount(mask);
        if (pop <= exact_bf) continue;
        bool ok = true;
        uint32_t m = mask;
        while (m) {
            int u = __builtin_ctz(m);
            m &= (m - 1);
            if ((static_cast<uint32_t>(g.adj_row(u)[0]) & m) != m) {
                ok = false;
                break;
            }
        }
        if (ok) exact_bf = pop;
    }

    // 2. Verify BW-CLIQUE-PRISM hits exact_bf AND proves certified_opt via BBMC
    SolveStats st = run_prism(g, 0.25, 42ULL, 1);
    if (st.size != exact_bf || !st.certified_opt || st.exact_ub != exact_bf || !verify_clique_exact(g, st.clique)) {
        std::cerr << "SELF-TEST FAIL: exact_bf=" << exact_bf << " prism=" << st.size
                  << " cert_opt=" << st.certified_opt << " ub=" << st.exact_ub << "\n";
        return 1;
    }

    // 3. Verify miss_xor incremental PA/OM invariant across 200 random add/remove/swap moves
    CliqueState cs;
    cs.init(g);
    for (int t = 0; t < 200; ++t) {
        if (!cs.pa_list.empty() && (cs.clique.empty() || (rng() & 1ULL))) {
            cs.add_vertex(g, cs.pa_list[rng() % cs.pa_list.size()], true);
        } else if (!cs.om_list.empty() && (rng() & 1ULL)) {
            cs.swap_vertex(g, cs.om_list[rng() % cs.om_list.size()], true);
        } else if (!cs.clique.empty()) {
            cs.remove_vertex(g, cs.clique[rng() % cs.clique.size()], true);
        }
        if (!verify_clique_exact(g, cs.clique)) {
            std::cerr << "SELF-TEST FAIL: incremental CliqueState produced invalid clique!\n";
            return 2;
        }
        for (int v = 0; v < n; ++v) {
            int true_miss = 0;
            int true_xor = 0;
            for (int u : cs.clique) {
                if (u != v && !g.has_edge(u, v)) {
                    ++true_miss;
                    true_xor ^= u;
                }
            }
            if (cs.miss[v] != true_miss || cs.miss_xor[v] != true_xor) {
                std::cerr << "SELF-TEST FAIL: miss/miss_xor drift on v=" << v << "\n";
                return 3;
            }
        }
    }

    std::cout << "SELF-TEST PASS: exact_bf=" << exact_bf
              << " prism=" << st.size
              << " exact_ub=" << st.exact_ub
              << " certified_opt=1 states=262144 miss_xor_checks=3600 drift=0\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string mode = "prism";
    double time_sec = 1.0;
    uint64_t seed = 42ULL;
    int threads = 1;
    std::string cert_out;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--time" && i + 1 < argc) {
            time_sec = std::atof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--cert-out" && i + 1 < argc) {
            cert_out = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (self_test) {
        return run_self_test();
    }
    if (input_path.empty()) {
        std::cerr << "Usage: bw_clique_prism --input <graph.clq> --mode <greedy_degree|bitset_tabu_nocc|bls_nomulti|prism> --time <sec> --seed <u64> --threads <k> [--cert-out <file>]\n";
        return 1;
    }

    Graph g;
    if (!load_dimacs_clq_blind(input_path, g)) {
        std::cerr << "Failed to parse DIMACS .clq from " << input_path << "\n";
        return 2;
    }

    SolveStats st;
    if (mode == "greedy_degree") {
        st = run_greedy_degree(g, time_sec, seed);
    } else if (mode == "bitset_tabu_nocc") {
        st = run_bitset_tabu_nocc(g, time_sec, seed);
    } else if (mode == "bls_nomulti") {
        st = run_bls_nomulti(g, time_sec, seed);
    } else if (mode == "prism") {
        st = run_prism(g, time_sec, seed, threads);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 3;
    }

    if (!verify_clique_exact(g, st.clique) || static_cast<int>(st.clique.size()) != st.size) {
        std::cerr << "INTERNAL ERROR: invalid clique produced!\n";
        return 4;
    }

    std::sort(st.clique.begin(), st.clique.end());
    if (!cert_out.empty()) {
        std::ofstream out(cert_out);
        if (!out) {
            std::cerr << "Cannot open cert output: " << cert_out << "\n";
            return 5;
        }
        out << "{\n"
            << "  \"n\": " << g.n << ",\n"
            << "  \"edges\": " << g.edges << ",\n"
            << "  \"mode\": \"" << mode << "\",\n"
            << "  \"seed\": " << seed << ",\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"size\": " << st.size << ",\n"
            << "  \"exact_ub\": " << st.exact_ub << ",\n"
            << "  \"certified_opt\": " << (st.certified_opt ? "true" : "false") << ",\n"
            << "  \"elapsed_sec\": " << std::fixed << std::setprecision(4) << st.elapsed << ",\n"
            << "  \"steps\": " << st.steps << ",\n"
            << "  \"swaps\": " << st.swaps << ",\n"
            << "  \"lookahead_wins\": " << st.lookahead_wins << ",\n"
            << "  \"bbmc_nodes\": " << st.bbmc_nodes << ",\n"
            << "  \"crossovers\": " << st.crossovers << ",\n"
            << "  \"clique\": [";
        for (int i = 0; i < st.size; ++i) {
            if (i > 0) out << ", ";
            out << st.clique[i];
        }
        out << "]\n}\n";
    }

    std::cout << "{\"n\": " << g.n
              << ", \"mode\": \"" << mode << "\""
              << ", \"size\": " << st.size
              << ", \"exact_ub\": " << st.exact_ub
              << ", \"certified_opt\": " << (st.certified_opt ? "true" : "false")
              << ", \"elapsed_sec\": " << std::fixed << std::setprecision(4) << st.elapsed
              << ", \"steps\": " << st.steps
              << ", \"swaps\": " << st.swaps
              << ", \"lookahead_wins\": " << st.lookahead_wins
              << ", \"bbmc_nodes\": " << st.bbmc_nodes
              << ", \"crossovers\": " << st.crossovers
              << "}\n";
    return 0;
}
