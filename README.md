
# 🚀 Accelerating 2D Finite Element Heat Transfer with CUDA

This project demonstrates how to implement **2D Finite Element Analysis (FEM)** for heat transfer, starting with a **sequential NumPy implementation** and progressively optimizing it on the GPU using **CuPy + Numba CUDA**.  

We explore three versions:
1. **CPU (NumPy, Sequential)**
2. **GPU v1 (CuPy + Numba CUDA atomics)**
3. **GPU v2 (Shared Memory + Tiling for dot products & reductions)**

Our goal is to highlight the **performance improvements** and the role of GPU memory hierarchies in scientific computing.

---

## 📖 High-Level Overview

The finite element method (FEM) is a numerical technique to solve partial differential equations (PDEs).  
Here we solve the **2D transient heat conduction equation**:

\[
C \frac{dT}{dt} + K T = F
\]

Where:
- **C**: capacity (mass + specific heat) matrix  
- **K**: stiffness (thermal conductivity) matrix  
- **T**: temperature vector  
- **F**: heat flux vector  

We discretize a rectangular domain into triangular elements, assemble global matrices, and update the temperature field at each timestep.

---

## ⚙️ Setup

```bash
# Clone this repo
git clone https://github.com/your-username/2D-FEM.git
cd "2D-FEM"

# Install dependencies
pip install numpy cupy-cuda12x numba matplotlib
```

> ⚠️ Ensure you have a **CUDA-compatible GPU**. The benchmarks here were run on an **RTX 4070**.

---

## 🖥️ CPU (Sequential NumPy Version)

File: `2d-fem-seq.py`

- Implements FEM assembly and solving with **NumPy**.
- Solves A T_{n+1} = D at each timestep.
- Writes per-step runtimes to `generate_temp_points_timing_seq.csv`.

👉 **Average Runtime:** ~9.1s per step

```python
python "2d-fem-seq.py"
```

---

## ⚡ GPU v1: CuPy + Numba CUDA

File: `2d-fem cuda-v1.py`

- Uses **CuPy** for global arrays and **Numba CUDA kernels** for element assembly.
- Parallelizes matrix/vector accumulation with `cuda.atomic.add`.
- Computes D = F + (1/Δt) * C T using CuPy’s `cp.dot`.

👉 **Average Runtime:** ~3.4s per step  
(~2.7× faster than CPU)

```python
python "2d-fem cuda-v1.py"
```

---

## 🔥 GPU v2: Shared Memory + Tiling

File: `2d-fem cuda-v2.py`

- Improves GPU v1 by replacing the naive dot product with a **custom kernel**:
  - **One block per row of C**
  - Threads accumulate partial dot products
  - Use **shared memory + tree reduction** to combine results
- Greatly reduces **global memory traffic** and improves throughput.

👉 **Average Runtime:** ~1.85s per step  
(~5× faster than CPU, ~1.8× faster than GPU v1)

```python
python "2d-fem cuda-v2.py"
```

---

## 📊 Results

### Average Runtime per Step

| Version        | Runtime (s) | Speedup vs CPU |
|----------------|-------------|----------------|
| CPU (NumPy)    | 9.1         | 1×             |
| GPU v1 (CuPy)  | 3.4         | ~2.7×          |
| GPU v2 (Tiled) | 1.85        | ~4.9×          |

### Runtime Trends
![Runtime Trends](cpu_vs_gpu_v1_v2_runtime_trends.png)

- CPU: Red (dashed)  
- GPU v1: Blue (dashed)  
- GPU v2: Green (solid)

---

## 📝 Conclusion

- Starting from a **sequential NumPy FEM solver**, we achieved nearly a **5× speedup** by leveraging GPU parallelism.  
- **GPU v1** already improved performance using **CuPy and CUDA kernels with atomics**.  
- **GPU v2** demonstrated the real value of GPU programming — using **shared memory, tiling, and reductions** to optimize memory traffic and unlock the hardware’s potential.  

This progression shows how **understanding GPU memory hierarchies** (global vs shared) and **parallel reductions** can drastically improve performance in numerical solvers — even on consumer hardware like the **RTX 4070**.

---

## 📌 Next Steps
- Optimize **assembly step** (reduce atomic contention with coloring or partial reductions).  
- Experiment with **FP32 precision** for even higher throughput.  
- Extend to **3D FEM** or move towards **sparse representations** for larger meshes.  

---

✍️ Written for **Medium** as a practical case study on **scientific GPU computing**.
