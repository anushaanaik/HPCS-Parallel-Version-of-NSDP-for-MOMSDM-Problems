#!/usr/bin/env python3
"""
CUDA NSDP - Custom CUDA Kernels for Maximum Performance
Uses RawKernels for fully parallel GPU execution
"""

import numpy as np
from typing import List
import sys

try:
    import cupy as cp
    CUDA_AVAILABLE = True
except Exception:
    CUDA_AVAILABLE = False
    print("ERROR: CuPy not available.")
    raise

# Custom CUDA kernel for non-dominated filtering
pareto_filter_kernel = cp.RawKernel(r'''
extern "C" __global__
void pareto_filter(const float* points, int n, bool* keep) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    
    float obj0 = points[idx * 2];
    float obj1 = points[idx * 2 + 1];
    
    bool dominated = false;
    for (int i = 0; i < n; i++) {
        if (i == idx) continue;
        
        float other_obj0 = points[i * 2];
        float other_obj1 = points[i * 2 + 1];
        
        // Check if other point dominates this point
        if (other_obj0 <= obj0 && other_obj1 <= obj1 &&
            (other_obj0 < obj0 || other_obj1 < obj1)) {
            dominated = true;
            break;
        }
    }
    
    keep[idx] = !dominated;
}
''', 'pareto_filter')

class GPU_NSDP_Accelerated:
    def __init__(self, rows: int, cols: int, max_pareto_size: int = 100):
        if not CUDA_AVAILABLE:
            raise RuntimeError("CuPy not available.")
        self.rows = rows
        self.cols = cols
        self.max_pareto_size = max_pareto_size

        # Generate and transfer data
        np.random.seed(42)
        dist_cpu = np.random.uniform(10, 100, (rows, cols)).astype(np.float32)
        time_cpu = np.random.uniform(0.5, 5.0, (rows, cols)).astype(np.float32)
        
        self.dist_gpu = cp.asarray(dist_cpu)
        self.time_gpu = cp.asarray(time_cpu)
        
        self.pareto_sets = [None] * rows
        self.total_evaluations = 0
        self.valid_decisions = [self._valid_decisions(s) for s in range(rows)]

    def _valid_decisions(self, state: int) -> List[int]:
        return [ns for ns in range(self.rows) if abs(ns - state) <= 2]

    def fast_pareto_filter(self, pts: cp.ndarray) -> cp.ndarray:
        """Ultra-fast pareto filter using custom CUDA kernel"""
        n = pts.shape[0]
        if n <= 1:
            return pts
        
        if n <= 50:  # For small sets, use simple GPU operations
            # Sort by first objective
            idx = cp.argsort(pts[:, 0])
            sorted_pts = pts[idx]
            
            # Vectorized pareto check
            obj1 = sorted_pts[:, 1]
            min_obj1 = self._manual_accumulate(obj1)
            
            # Keep points where obj1 equals running minimum
            keep = cp.concatenate([cp.array([True]), obj1[1:] < min_obj1[:-1]])
            return sorted_pts[keep]
        
        # For larger sets, use custom kernel
        keep = cp.zeros(n, dtype=cp.bool_)
        threads_per_block = 256
        blocks = (n + threads_per_block - 1) // threads_per_block
        
        pareto_filter_kernel((blocks,), (threads_per_block,), 
                            (pts, n, keep))
        
        return pts[keep]
    
    def _manual_accumulate(self, arr):
        """Manual accumulate for minimum"""
        result = cp.empty_like(arr)
        result[0] = arr[0]
        for i in range(1, len(arr)):
            result[i] = cp.minimum(result[i-1], arr[i])
        return result

    def fast_truncate(self, pts: cp.ndarray, k: int) -> cp.ndarray:
        """Fast truncation using vectorized operations"""
        if pts.shape[0] <= k:
            return pts
        
        m = pts.shape[0]
        
        # Quick diversity-based selection
        # Sort by first objective and sample evenly
        idx = cp.argsort(pts[:, 0])
        sorted_pts = pts[idx]
        
        if k >= m:
            return sorted_pts
        
        # Select evenly spaced points for diversity
        step = m / k
        selected_idx = cp.array([int(i * step) for i in range(k)], dtype=cp.int32)
        
        return sorted_pts[selected_idx]

    def solve(self) -> dict:
        """Optimized GPU solver with custom kernels"""
        
        # Initialize terminal stage
        last = self.cols - 1
        for s in range(self.rows):
            self.pareto_sets[s] = cp.array([[self.dist_gpu[s, last], 
                                            self.time_gpu[s, last]]], dtype=cp.float32)
        
        cp.cuda.Stream.null.synchronize()

        # Start timing
        start_evt = cp.cuda.Event()
        end_evt = cp.cuda.Event()
        start_evt.record()

        # Backward DP
        for stage in range(self.cols - 1, -1, -1):
            stage_costs = cp.stack([self.dist_gpu[:, stage], 
                                   self.time_gpu[:, stage]], axis=1)
            
            new_pareto = [None] * self.rows

            for s in range(self.rows):
                # Batch collect candidates
                candidates = []
                for dec in self.valid_decisions[s]:
                    future = self.pareto_sets[dec]
                    if future is not None and future.shape[0] > 0:
                        # Vectorized GPU addition
                        cand = future + stage_costs[s:s+1, :]
                        candidates.append(cand)
                        self.total_evaluations += future.shape[0]
                    else:
                        candidates.append(stage_costs[s:s+1, :])
                        self.total_evaluations += 1
                
                if not candidates:
                    continue
                
                # Combine all candidates at once
                combined = cp.vstack(candidates)
                
                # Fast pareto filter
                filtered = self.fast_pareto_filter(combined)
                
                # Fast truncation
                if filtered.shape[0] > self.max_pareto_size:
                    final = self.fast_truncate(filtered, self.max_pareto_size)
                else:
                    final = filtered
                
                new_pareto[s] = final

            self.pareto_sets = new_pareto

        end_evt.record()
        end_evt.synchronize()
        gpu_time = cp.cuda.get_elapsed_time(start_evt, end_evt) / 1000.0

        # Get result
        final = cp.asnumpy(self.pareto_sets[0]) if self.pareto_sets[0] is not None else np.empty((0, 2))

        return {
            'grid_size': f"{self.rows}x{self.cols}",
            'gpu_time': round(gpu_time, 4),
            'pareto_front_size': int(final.shape[0]),
            'total_evaluations': int(self.total_evaluations),
            'states': self.rows * self.cols
        }

def run_benchmark():
    """Run accelerated GPU benchmark"""
    
    sequential_times = {
        '20x15': 0.4468,
        '50x40': 34.6642,
        '75x60': 94.3074,
        '100x90': 228.9005
    }
    
    grid_configs = [(20, 15), (50, 40), (75, 60), (100, 90)]
    results = []
    
    print("="*70)
    print("CUDA NSDP - ACCELERATED WITH CUSTOM KERNELS")
    print("="*70)
    
    for rows, cols in grid_configs:
        grid = f"{rows}x{cols}"
        seq_time = sequential_times[grid]
        
        print(f"\nGrid: {grid} (States: {rows * cols})")
        print("-" * 70)
        
        solver = GPU_NSDP_Accelerated(rows=rows, cols=cols, max_pareto_size=100)
        result = solver.solve()
        
        gpu_time = result['gpu_time']
        speedup = seq_time / gpu_time
        
        result['sequential_time'] = seq_time
        result['speedup'] = round(speedup, 2)
        results.append(result)
        
        status = "✓ GPU FASTER" if speedup > 1 else "⚠ CPU faster"
        print(f"Sequential: {seq_time:>10.4f}s")
        print(f"GPU:        {gpu_time:>10.4f}s")
        print(f"Speedup:    {speedup:>10.2f}x  {status}")
        print(f"Solutions:  {result['pareto_front_size']:>10}")
    
    # Summary
    print(f"\n{'='*70}")
    print("SPEEDUP SUMMARY")
    print("="*70)
    print(f"{'Grid':<10} {'States':<8} {'Sequential':<13} {'GPU':<13} {'Speedup'}")
    print("-" * 70)
    for r in results:
        speedup_marker = "✓" if r['speedup'] > 1 else "⚠"
        print(f"{r['grid_size']:<10} {r['states']:<8} "
              f"{r['sequential_time']:>10.4f}s  {r['gpu_time']:>10.4f}s  "
              f"{r['speedup']:>7.2f}x {speedup_marker}")
    
    avg_speedup = np.mean([r['speedup'] for r in results])
    print(f"\nAverage Speedup: {avg_speedup:.2f}x")
    print("="*70)
    
    return results

if __name__ == "__main__":
    if not CUDA_AVAILABLE:
        print("CuPy/CUDA not available!")
        sys.exit(1)
    
    results = run_benchmark()