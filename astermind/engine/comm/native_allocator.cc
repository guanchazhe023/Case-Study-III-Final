// FlowSim progressive-filling allocator, adapted from GUANYU-Tech/astermind
// db16261 third_party/flowsim/src/event_simulator.cc: recompute_rates_if_needed.
// Extracted resource allocation only; Python's unified Timeline owns events.
// Costs express resource bytes per application byte, as in ServiceFlowConfig.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
extern "C" int comm_allocate(int n,int m,const double* capacity,
                             const double* costs,double* rates) {
  if(n<0||m<0) return 1;
  std::vector<double> residual(capacity,capacity+m);
  std::vector<int> pending;
  for(int i=0;i<n;++i){rates[i]=0;pending.push_back(i);}
  for(double c:residual) if(!std::isfinite(c)||c<0) return 2;
  while(!pending.empty()) {
    std::vector<double> count(m,0);
    for(int i:pending) for(int j=0;j<m;++j) {
      double c=costs[i*m+j]; if(!std::isfinite(c)||c<0) return 3;
      count[j]+=c;
    }
    double step=std::numeric_limits<double>::infinity(); int limiting=-1;
    for(int j=0;j<m;++j) if(count[j]>0 && residual[j]/count[j]<step) {
      step=residual[j]/count[j];limiting=j;
    }
    if(limiting<0||!std::isfinite(step)) return 4;
    for(int i:pending) rates[i]+=step;
    for(int j=0;j<m;++j) residual[j]=std::max(0.0,residual[j]-step*count[j]);
    std::vector<int> next;
    for(int i:pending) {
      bool limited=false;
      for(int j=0;j<m;++j) if(costs[i*m+j]>0 &&
          (j==limiting||residual[j]<=std::max(1e-15,capacity[j]*1e-12))) limited=true;
      if(!limited) next.push_back(i);
    }
    if(next.size()==pending.size()) return 5;
    pending=std::move(next);
  }
  return 0;
}

// Fast's request timeline may admit thousands of flows on a handful of
// routes at once. Same progressive filling as above, over the nonzero
// entries in each path. Iteration order is *this* active set's order, even
// after a path disappears or an earlier flow is retried. No cached rates.
extern "C" int comm_allocate_paths_v1(
    int n, int m, int rows, int nz, const int* paths, const int* offsets,
    const int* columns, const double* cost, const double* capacity,
    double* rates, double* used, int* active, int* order) {
  if (n <= 0 || m <= 0 || rows <= 0 || nz <= 0) return 1;
  std::vector<double> residual(capacity,capacity+m), count(m);
  std::vector<int> pending;
  pending.reserve(n);
  std::fill(used, used + m, 0.);
  std::fill(active, active + m, 0);
  int width = 0;
  for (int i = 0; i < n; ++i) {
    const int p = paths[i];
    if (p < 0 || p >= rows || offsets[p] < 0 || offsets[p+1] > nz ||
        offsets[p] >= offsets[p+1]) return 1;
    rates[i] = 0.;
    pending.push_back(i);
    for (int k = offsets[p]; k < offsets[p+1]; ++k) {
      const int j = columns[k];
      if (j < 0 || j >= m) return 1;
      if (!std::isfinite(capacity[j]) || capacity[j] < 0) return 2;
      if (!std::isfinite(cost[k]) || cost[k] < 0) return 3;
      if (!active[j]++) order[width++] = j;
    }
  }
  while (!pending.empty()) {
    std::fill(count.begin(), count.end(), 0.);
    for (int i : pending) {
      const int p = paths[i];
      for (int k = offsets[p]; k < offsets[p+1]; ++k)
        count[columns[k]] += cost[k];
    }
    double step = std::numeric_limits<double>::infinity();
    int limiting = -1;
    for (int z = 0; z < width; ++z) {
      int j = order[z];
      if (count[j] > 0 && residual[j] / count[j] < step) {
        step = residual[j] / count[j];
        limiting = j;
      }
    }
    if (limiting < 0 || !std::isfinite(step)) return 4;
    for (int i : pending) rates[i] += step;
    for (int z = 0; z < width; ++z) {
      int j = order[z];
      residual[j] = std::max(0., residual[j] - step * count[j]);
    }
    size_t next = 0;
    for (int i : pending) {
      const int p = paths[i];
      bool limited = false;
      for (int k = offsets[p]; k < offsets[p+1]; ++k) {
        const int j = columns[k];
        if (cost[k] > 0 && (j == limiting ||
            residual[j] <= std::max(1e-15, capacity[j]*1e-12))) {
          limited = true;
          break;
        }
      }
      if (!limited) pending[next++] = i;
    }
    if (next == pending.size()) return 5;
    pending.resize(next);
  }
  // Sum in flow order, just as ISLService.publish does.
  for (int i = 0; i < n; ++i) {
    const int p = paths[i];
    for (int k = offsets[p]; k < offsets[p+1]; ++k) {
      volatile double amount = rates[i] * cost[k];
      used[columns[k]] += amount;
    }
  }
  if (width < m) order[width] = -1;
  return 0;
}
