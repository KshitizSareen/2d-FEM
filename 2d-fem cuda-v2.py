from collections import defaultdict
import math
import time
from typing import Tuple, Dict, List
from enum import Enum
import cupy as cp
import csv
import matplotlib.pyplot as plt
from typing import Dict
from numba import cuda
import numba as nb
import numpy as np
from numba import float64
import matrix_mult

BLOCK_SIZE = 1024
BLOCK_X = 512
BLOCK_Y = 1
BLOCK_SIZE_DOT = 1024

@cuda.jit(device=True, inline=True)
def compute_area_of_triangle(x1, x2, x3, y1, y2, y3):
    t = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
    if t < 0.0:
        t = -t
    return 0.5 * t  

@cuda.jit(device=True, inline=True)
def formulate_k_values(x1, x2, x3, y1, y2, y3):
    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1
    return b1, b2, b3, c1, c2, c3

@cuda.jit(device=True, inline=True)
def formulate_k_matrix(x1, x2, x3, y1, y2, y3, K_out):
    b1, b2, b3, c1, c2, c3 = formulate_k_values(x1, x2, x3, y1, y2, y3)
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    if A == 0.0:
        for r in range(3):
            for c in range(3):
                K_out[r, c] = 0.0
        return
    area_inv = 1.0 / (4.0 * A)

    K_out[0, 0] = area_inv * (b1*b1 + c1*c1)
    K_out[0, 1] = area_inv * (b1*b2 + c1*c2)
    K_out[0, 2] = area_inv * (b1*b3 + c1*c3)

    K_out[1, 0] = area_inv * (b2*b1 + c2*c1)
    K_out[1, 1] = area_inv * (b2*b2 + c2*c2)
    K_out[1, 2] = area_inv * (b2*b3 + c2*c3)

    K_out[2, 0] = area_inv * (b3*b1 + c3*c1)
    K_out[2, 1] = area_inv * (b3*b2 + c3*c2)
    K_out[2, 2] = area_inv * (b3*b3 + c3*c3)

@cuda.jit(device=True, inline=True)
def formulate_C_matrix(x1, x2, x3, y1, y2, y3, C_out):
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    for i in range(3):
        for j in range(3):
            C_out[i, j] = 2.0 * A if i == j else A

@cuda.jit(device=True, inline=True)
def formulate_F_vector(x1, x2, x3, y1, y2, y3, Q, F_out):
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    q = (Q * A) / 3.0
    F_out[0] = q
    F_out[1] = q
    F_out[2] = q

@cuda.jit(device=True, inline=True)
def accumulate_matrix(global_mat, nodes, local_mat):
    for i in range(3):
        gi = nodes[i]
        for j in range(3):
            gj = nodes[j]
            cuda.atomic.add(global_mat, (gi, gj), local_mat[i, j])

@cuda.jit(device=True, inline=True)
def accumulate_vector(global_vec, nodes, local_vec):
    for i in range(3):
        cuda.atomic.add(global_vec, nodes[i], local_vec[i])
    
@cuda.jit(device=True, inline=True)
def process_triangle(x1, y1, x2, y2, x3, y3, Q, K_loc, C_loc, F_loc):
    formulate_k_matrix(x1, x2, x3, y1, y2, y3, K_loc)
    formulate_C_matrix(x1, x2, x3, y1, y2, y3, C_loc)
    formulate_F_vector(x1, x2, x3, y1, y2, y3, Q, F_loc)

def _create_global_matrix(matrix_dict: cp.ndarray) -> cp.ndarray:
     return matrix_dict

def create_global_K_matrix(KMatrix: cp.ndarray,
                           thermal_conductivity: float) -> cp.ndarray:
    local_K = _create_global_matrix(KMatrix)
    return thermal_conductivity  * local_K

def create_global_C_matrix(CMatrix: cp.ndarray,
                           specific_heat_capacity: float,
                           density: float) -> cp.ndarray:
    local_C = _create_global_matrix(CMatrix)
    return (density * specific_heat_capacity  / 12) * local_C

def _create_global_vector(data_matrix: cp.ndarray) -> cp.ndarray:
     return data_matrix

def create_global_F_matrix(FMatrix: cp.ndarray) -> cp.ndarray:
    return _create_global_vector(FMatrix)

def create_global_T_matrix(TMatrix: cp.ndarray) -> cp.ndarray:
    return _create_global_vector(TMatrix)


def formulate_A_matrix(K,C,timestep):
    return K + ((1/timestep)*C)

@cuda.jit(fastmath=True)
def row_dot_reduce(A, B, out, m, k):
    """
    out[row] = dot(A[row, :], B)
    A: (m, k) float64
    B: (k,)   float64
    out: (m,) float64
    """
    row = cuda.blockIdx.x
    tx  = cuda.threadIdx.x
    bd  = cuda.blockDim.x

    # Guard: some extra blocks may be launched
    if row >= m:
        return

    # Each thread accumulates a strided partial sum over k
    accum = 0.0
    # Base pointer to the row (helps compiler generate better code)
    # NOTE: A is row-major in NumPy/CuPy by default; keep it contiguous.
    for j in range(tx, k, bd):
        accum += A[row, j] * B[j]

    # Shared-memory reduction across the block
    smem = cuda.shared.array(BLOCK_SIZE, dtype=float64)
    smem[tx] = accum
    cuda.syncthreads()

    # Tree reduction in shared memory
    stride = bd // 2
    while stride > 0:
        if tx < stride:
            smem[tx] += smem[tx + stride]
        cuda.syncthreads()
        stride //= 2

    # Write the block result
    if tx == 0:
        out[row] = smem[0]

def formulate_D_matrix(F, C, timestep, T):
    """
    F:        cp.ndarray, shape (m,), float64
    C:        cp.ndarray, shape (m,k), float64
    timestep: float
    T:        cp.ndarray, shape (k,), float64
    returns:  cp.ndarray, shape (m,)
    """
    assert C.flags.c_contiguous, "C must be C-contiguous"
    assert T.flags.c_contiguous, "T must be C-contiguous"
    m, k = C.shape

    # Zero-copy views from CuPy to Numba (no host round-trips!)
    A_d = cuda.as_cuda_array(C)
    B_d = cuda.as_cuda_array(T)

    # Output buffer on device
    out_d = cuda.device_array(m, dtype=np.float64)

    # Launch: one block per row
    grid = (m,)
    block = (BLOCK_SIZE,)

    # Dynamic shared mem not needed (we use static). Just launch.
    row_dot_reduce[grid, block](A_d, B_d, out_d, m, k)

    # Bring result back as CuPy for downstream arithmetic
    I = cp.asarray(out_d.copy_to_host())

    return F + (1.0 / timestep) * I

    
def _initialize_temp_dict(num_div_x: int, num_div_y: int, initialTemp: float) -> Dict[int, float]:
    return cp.full(((num_div_y+1)*(num_div_x+1)),initialTemp,dtype=cp.float64)

@cuda.jit
def process_triangle_parallel(x_interval, y_interval, base_index,
                              KMatrix, CMatrix, FVector, Q,
                              num_div_x, num_div_y):
    i = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y  
    j = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x  

    if i >= num_div_y or j >= num_div_x:
        return

    Kloc = cuda.local.array((3, 3), dtype=nb.float64)
    Cloc = cuda.local.array((3, 3), dtype=nb.float64)
    Floc = cuda.local.array(3,       dtype=nb.float64)

    nodes = cuda.local.array(3, dtype=nb.int32)

    nodes[0] = base_index * (i + 1) + j          
    nodes[1] = base_index * i       + j          
    nodes[2] = base_index * (i + 1) + (j + 1)    

    x1, y1 = j * x_interval,         (i + 1) * y_interval
    x2, y2 = j * x_interval,         i * y_interval
    x3, y3 = (j + 1) * x_interval,   (i + 1) * y_interval

    process_triangle(x1, y1, x2, y2, x3, y3, Q, Kloc, Cloc, Floc)

    accumulate_matrix(KMatrix, nodes, Kloc)
    accumulate_matrix(CMatrix, nodes, Cloc)
    accumulate_vector(FVector, nodes, Floc)

    nodes[0] = base_index * i       + (j + 1)    
    nodes[1] = base_index * i       + j          
    nodes[2] = base_index * (i + 1) + (j + 1)    

    x4, y4 = (j + 1) * x_interval,  i * y_interval
    x5, y5 = j * x_interval,        i * y_interval
    x6, y6 = (j + 1) * x_interval,  (i + 1) * y_interval

    process_triangle(x4, y4, x5, y5, x6, y6, Q, Kloc, Cloc, Floc)
    accumulate_matrix(KMatrix, nodes, Kloc)
    accumulate_matrix(CMatrix, nodes, Cloc)
    accumulate_vector(FVector, nodes, Floc)




def generate_temp_points(width: float, height: float,
                         num_div_x: int, num_div_y: int,
                         TempMatrix: cp.ndarray, Q: float,timestep: float,
                         thermal_conductivity: float,specific_heat_capacity: float,density: float) -> cp.ndarray:

    x_interval = width / num_div_x
    y_interval = height / num_div_y
    base_index = num_div_x + 1

    KMatrix = cp.full(((num_div_y+1)*(num_div_x+1),(num_div_y+1)*(num_div_x+1)),0,dtype=cp.float64)
    CMatrix = cp.full(((num_div_y+1)*(num_div_x+1),(num_div_y+1)*(num_div_x+1)),0,dtype=cp.float64)
    FMatrix = cp.full((num_div_y+1)*(num_div_x+1),0,dtype=cp.float64)

    threads_per_block = (32, 2)
    blocks_per_grid = (
        math.ceil((num_div_x+1) / threads_per_block[0]),
        math.ceil((num_div_y+1) / threads_per_block[1])
    )

    KMatrixCuda = cuda.as_cuda_array(KMatrix)
    CMatrixCuda = cuda.as_cuda_array(CMatrix)
    FMatrixCuda = cuda.as_cuda_array(FMatrix)

    process_triangle_parallel[blocks_per_grid,threads_per_block](x_interval,y_interval,base_index,KMatrixCuda,CMatrixCuda,FMatrixCuda,Q,num_div_x,num_div_y)
    K = create_global_K_matrix(KMatrix,thermal_conductivity)
    C = create_global_C_matrix(CMatrix,specific_heat_capacity,density)
    F = create_global_F_matrix(FMatrix)
    T = create_global_T_matrix(TempMatrix)

    A = formulate_A_matrix(K,C,timestep)
    D = formulate_D_matrix(F,C,timestep,T)

    return cp.linalg.solve(A,D)

def convertTempDictToT(TempDict: Dict[int, float], num_div_y: int, num_div_x: int) -> cp.ndarray:
    T = cp.zeros((num_div_y + 1, num_div_x + 1))
    base_index = num_div_x + 1
    for i in range(num_div_y + 1):
        for j in range(num_div_x + 1):
            key = base_index * i + j
            T[i][j] = TempDict[key]
    return T

@cuda.jit
def initialize_point_coords(points_coords,x_interval,y_interval,x_length,y_length,total_length):
     i = (cuda.blockIdx.y*cuda.blockDim.y)+cuda.threadIdx.y
     j = (cuda.blockIdx.x*cuda.blockDim.x)+cuda.threadIdx.x
     if i < y_length and j<x_length:
        points_coords[i][j][0] = i*y_interval 
        points_coords[i][j][1] = j*x_interval 

def compute_T(timestep: float, duration: float, initialTemp: float,
              num_div_x: int, num_div_y: int, width: float,
              height: float,  Q: float,
              thermal_conductivity: float, specific_heat_capacity: float, density: float):
    
    TempMatrix = _initialize_temp_dict(num_div_x, num_div_y, initialTemp)
    threads_per_block = (16, 16)
    blocks_per_grid = (
        math.ceil((num_div_x+1) / threads_per_block[0]),
        math.ceil((num_div_y+1) / threads_per_block[1])
    )
    print(blocks_per_grid)
    x_interval = width / num_div_x
    y_interval = height / num_div_y
    num_rows = num_div_y + 1
    num_cols = num_div_x + 1    
    base_index = num_cols
    Points_coords = cp.full((num_rows,num_cols,2),0,dtype=cp.float64)
    cuda_points_coords = cuda.to_device(Points_coords)
    initialize_point_coords[blocks_per_grid,threads_per_block](cuda_points_coords,x_interval,y_interval,num_cols,num_rows,2*num_rows*num_cols)
    point_coords = cuda_points_coords.copy_to_host()

    # CSV
    csv_filename = "temperature_output_cuda_tiled.csv"
    headers = ["Timestamp", "Q"] + [f"({x:.6g},{y:.6g})"
                                    for i in range(num_rows)
                                    for j in range(num_cols)
                                    for (x, y) in [point_coords[i, j]]]

    perf_csv_filename = "generate_temp_points_timing_cuda_tiled.csv"  # NEW: timing file

    with open(csv_filename, mode='w', newline='') as csvfile, \
        open(perf_csv_filename, mode='w', newline='') as perffile:   # NEW
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        writer.writeheader()

        perf_writer = csv.DictWriter(perffile, fieldnames=["Timestamp", "GenTempPoints_s"])  # NEW
        perf_writer.writeheader()  # NEW

        t = 0.0
        while t <= duration + 1e-12:
            # --- time the function ---
            t0 = time.perf_counter()
            T = generate_temp_points(width, height, num_div_x, num_div_y,
                                    TempMatrix, Q, timestep,
                                    thermal_conductivity, specific_heat_capacity, density)
            # if CuPy is in use, sync so timing is accurate
            try:
                cp.cuda.Stream.null.synchronize()
            except Exception:
                pass
            gen_dur = time.perf_counter() - t0
            # write to timing CSV
            perf_writer.writerow({"Timestamp": round(t, 6), "GenTempPoints_s": round(gen_dur, 6)})

            # --- write your regular data row ---
            row = {"Timestamp": round(t, 6), "Q": Q}
            for i in range(num_rows):
                for j in range(num_cols):
                    idx = i * base_index + j
                    x, y = point_coords[i, j]
                    row[f"({x:.6g},{y:.6g})"] = float(T[idx])
            writer.writerow(row)

            TempMatrix = T.astype(cp.float64, copy=False)  # CuPy
            t += timestep

compute_T(
    timestep=0.1,      
    duration=10,     
    initialTemp=30,     
    num_div_x=100,
    num_div_y=100,
    width=1,          
    height=1,              
    Q=2.192,           
    thermal_conductivity=10, 
    specific_heat_capacity=0.96, 
    density=1.68  
)