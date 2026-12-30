// H1 persistence of a Vietoris-Rips filtration (Z/2, cohomology with clearing), dense distance matrix.
// int ph1(n, D[n*n], max_scale, out[2*cap], cap): writes (birth, death) pairs with death > birth; death = inf if alive at max_scale.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <vector>
using std::vector;
struct Tri { double d; int64_t id; bool operator>(const Tri&o) const { return d > o.d || (d == o.d && id > o.id); }
             bool operator==(const Tri&o) const { return id == o.id; } };
extern "C" int ph1(int n, const double* D, double maxs, double* out, int cap) {
  struct E { double d; int i, j; };
  vector<E> es;
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (D[i*(size_t)n+j] <= maxs) es.push_back({D[i*(size_t)n+j], i, j});
  std::sort(es.begin(), es.end(), [](const E&a, const E&b){ return a.d != b.d ? a.d < b.d : (a.i != b.i ? a.i < b.i : a.j < b.j); });
  vector<int> p(n); std::iota(p.begin(), p.end(), 0);
  auto find = [&](int x){ while (p[x] != x) x = p[x] = p[p[x]]; return x; };
  vector<char> tree(es.size(), 0);
  for (size_t e = 0; e < es.size(); e++) { int a = find(es[e].i), b = find(es[e].j); if (a != b) { p[a] = b; tree[e] = 1; } }
  auto tri = [&](const E& e, int k, Tri& t) {
    double d = std::max(e.d, std::max(D[e.i*(size_t)n+k], D[e.j*(size_t)n+k]));
    if (d > maxs) return false;
    int a = e.i, b = e.j, c = k; if (c < a) { std::swap(a, c); std::swap(b, c); } else if (c < b) std::swap(b, c);
    if (a > b) std::swap(a, b);
    t = {d, ((int64_t)a * n + b) * n + c}; return true; };
  typedef std::priority_queue<Tri, vector<Tri>, std::greater<Tri>> Heap;
  auto push = [&](Heap& h, const E& e) { Tri t; for (int k = 0; k < n; k++) if (k != e.i && k != e.j && tri(e, k, t)) h.push(t); };
  auto pivot = [&](Heap& h, Tri& t) { // smallest entry with odd multiplicity, left on the heap
    while (!h.empty()) { t = h.top(); h.pop(); if (!h.empty() && h.top() == t) h.pop(); else { h.push(t); return true; } }
    return false; };
  std::unordered_map<int64_t, int> owner; vector<vector<int>> cols(es.size()); int m = 0;
  for (int e = (int)es.size() - 1; e >= 0; e--) {
    if (tree[e]) continue;
    // shortcut: earliest cofacet not yet owned is the pivot, no reduction needed
    Tri best{std::numeric_limits<double>::infinity(), INT64_MAX}, t; bool any = false;
    for (int k = 0; k < n; k++) if (k != es[e].i && k != es[e].j && tri(es[e], k, t)) { any = true; if (best > t) best = t; }
    vector<int> V{e};
    if (any && owner.count(best.id)) {
      Heap h; push(h, es[e]); any = false;
      while (pivot(h, t)) {
        auto it = owner.find(t.id);
        if (it == owner.end()) { best = t; any = true; break; }
        for (int f : cols[it->second]) { push(h, es[f]); V.push_back(f); }
      }
    }
    double death = std::numeric_limits<double>::infinity();
    if (any) {
      owner[best.id] = e; death = best.d;
      std::sort(V.begin(), V.end()); vector<int> W;  // keep columns with odd multiplicity
      for (size_t a = 0; a < V.size();) { size_t b = a; while (b < V.size() && V[b] == V[a]) b++; if ((b - a) & 1) W.push_back(V[a]); a = b; }
      cols[e] = W;
    }
    if (death > es[e].d && m < cap) { out[2*m] = es[e].d; out[2*m+1] = death; m++; }
  }
  return m;
}
