import math
import csv
import time
from typing import Tuple, List, Dict
import numpy as np
import matplotlib.pyplot as plt

# ---------- Element-level helpers (pure NumPy scalars) ----------

def compute_area_of_triangle(x1, x2, x3, y1, y2, y3):
    t = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
    return 0.5 * abs(t)

def formulate_k_values(x1, x2, x3, y1, y2, y3):
    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1
    return b1, b2, b3, c1, c2, c3

def formulate_k_matrix(x1, x2, x3, y1, y2, y3):
    b1, b2, b3, c1, c2, c3 = formulate_k_values(x1, x2, x3, y1, y2, y3)
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    K = np.zeros((3, 3), dtype=np.float64)
    if A == 0.0:
        return K
    area_inv = 1.0 / (4.0 * A)
    b = np.array([b1, b2, b3], dtype=np.float64)
    c = np.array([c1, c2, c3], dtype=np.float64)
    for i in range(3):
        for j in range(3):
            K[i, j] = area_inv * (b[i] * b[j] + c[i] * c[j])
    return K

def formulate_C_matrix(x1, x2, x3, y1, y2, y3):
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    C = np.full((3, 3), A, dtype=np.float64)
    for i in range(3):
        C[i, i] = 2.0 * A
    return C

def formulate_F_vector(x1, x2, x3, y1, y2, y3, Q):
    A = compute_area_of_triangle(x1, x2, x3, y1, y2, y3)
    q = (Q * A) / 3.0
    return np.array([q, q, q], dtype=np.float64)

def process_triangle(x1, y1, x2, y2, x3, y3, Q):
    Kloc = formulate_k_matrix(x1, x2, x3, y1, y2, y3)
    Cloc = formulate_C_matrix(x1, x2, x3, y1, y2, y3)
    Floc = formulate_F_vector(x1, x2, x3, y1, y2, y3, Q)
    return Kloc, Cloc, Floc

# ---------- Assembly helpers (sequential) ----------

def accumulate_matrix(global_mat: np.ndarray, nodes: np.ndarray, local_mat: np.ndarray):
    # nodes: length-3 global node indices
    for a in range(3):
        gi = nodes[a]
        for b in range(3):
            gj = nodes[b]
            global_mat[gi, gj] += local_mat[a, b]

def accumulate_vector(global_vec: np.ndarray, nodes: np.ndarray, local_vec: np.ndarray):
    for a in range(3):
        global_vec[nodes[a]] += local_vec[a]

# ---------- Global matrix/vector creators ----------

def create_global_K_matrix(KMatrix: np.ndarray, thermal_conductivity: float) -> np.ndarray:
    return thermal_conductivity * KMatrix

def create_global_C_matrix(CMatrix: np.ndarray, specific_heat_capacity: float, density: float) -> np.ndarray:
    return (density * specific_heat_capacity / 12.0) * CMatrix  # consistent mass scaling outside element

def create_global_F_matrix(FMatrix: np.ndarray) -> np.ndarray:
    return FMatrix

def create_global_T_matrix(TVector: np.ndarray) -> np.ndarray:
    return TVector

def formulate_A_matrix(K: np.ndarray, C: np.ndarray, timestep: float) -> np.ndarray:
    return K + (1.0 / timestep) * C

def formulate_D_matrix(F: np.ndarray, C: np.ndarray, timestep: float, Tprev: np.ndarray) -> np.ndarray:
    return F + (1.0 / timestep) * (np.dot(C,Tprev))

def _initialize_temp_vec(num_div_x: int, num_div_y: int, initialTemp: float) -> np.ndarray:
    return np.full((num_div_y + 1) * (num_div_x + 1), initialTemp, dtype=np.float64)

# ---------- Element sweep (sequential) ----------

def generate_temp_points(width: float, height: float,
                         num_div_x: int, num_div_y: int,
                         TempVector: np.ndarray, Q: float, timestep: float,
                         thermal_conductivity: float, specific_heat_capacity: float, density: float) -> np.ndarray:

    x_interval = width / num_div_x
    y_interval = height / num_div_y
    base_index = num_div_x + 1

    n_nodes = (num_div_y + 1) * (num_div_x + 1)
    KMatrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    CMatrix = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    FMatrix = np.zeros(n_nodes, dtype=np.float64)

    # loop over cells; each cell -> two triangles
    for i in range(num_div_y):
        for j in range(num_div_x):
            # Lower triangle (T1, T2, T3)
            nodes = np.array([base_index * (i + 1) + j,
                              base_index * i + j,
                              base_index * (i + 1) + (j + 1)], dtype=np.int32)
            x1, y1 = j * x_interval,         (i + 1) * y_interval
            x2, y2 = j * x_interval,         i * y_interval
            x3, y3 = (j + 1) * x_interval,   (i + 1) * y_interval

            Kloc, Cloc, Floc = process_triangle(x1, y1, x2, y2, x3, y3, Q)
            accumulate_matrix(KMatrix, nodes, Kloc)
            accumulate_matrix(CMatrix, nodes, Cloc)
            accumulate_vector(FMatrix, nodes, Floc)

            # Upper triangle (T4, T5, T6)
            nodes = np.array([base_index * i + (j + 1),
                              base_index * i + j,
                              base_index * (i + 1) + (j + 1)], dtype=np.int32)
            x4, y4 = (j + 1) * x_interval,   i * y_interval
            x5, y5 = j * x_interval,         i * y_interval
            x6, y6 = (j + 1) * x_interval,   (i + 1) * y_interval

            Kloc, Cloc, Floc = process_triangle(x4, y4, x5, y5, x6, y6, Q)
            accumulate_matrix(KMatrix, nodes, Kloc)
            accumulate_matrix(CMatrix, nodes, Cloc)
            accumulate_vector(FMatrix, nodes, Floc)

    K = create_global_K_matrix(KMatrix, thermal_conductivity)
    C = create_global_C_matrix(CMatrix, specific_heat_capacity, density)
    F = create_global_F_matrix(FMatrix)
    Tprev = create_global_T_matrix(TempVector)

    A = formulate_A_matrix(K, C, timestep)
    D = formulate_D_matrix(F, C, timestep, Tprev)

    return np.linalg.solve(A, D)

# ---------- Coordinate grid (CPU) ----------

def make_point_coords(num_rows: int, num_cols: int, x_interval: float, y_interval: float) -> np.ndarray:
    # shape (rows, cols, 2), stored as [x, y]
    xx = (np.arange(num_cols, dtype=np.float64)[None, :] * x_interval).repeat(num_rows, axis=0)
    yy = (np.arange(num_rows, dtype=np.float64)[:, None] * y_interval).repeat(num_cols, axis=1)
    return np.stack([xx, yy], axis=2)

# ---------- Driver ----------

def compute_T(timestep: float, duration: float, initialTemp: float,
              num_div_x: int, num_div_y: int, width: float,
              height: float,  Q: float,
              thermal_conductivity: float, specific_heat_capacity: float, density: float):

    # initial temperature vector (flattened node order: row-major)
    TempMatrix = _initialize_temp_vec(num_div_x, num_div_y, initialTemp)

    # geometry
    x_interval = width / num_div_x
    y_interval = height / num_div_y
    num_rows = num_div_y + 1
    num_cols = num_div_x + 1
    base_index = num_cols

    # coordinates for CSV headers (x,y)
    point_coords = make_point_coords(num_rows, num_cols, x_interval, y_interval)

    # CSV
    csv_filename = "temperature_output_seq.csv"
    headers = ["Timestamp", "Q"] + [f"({x:.6g},{y:.6g})"
                                    for i in range(num_rows)
                                    for j in range(num_cols)
                                    for (x, y) in [point_coords[i, j]]]

    # live plot
    plt.ion()
    fig, ax = plt.subplots()
    img = ax.imshow(np.full((num_rows, num_cols), initialTemp, dtype=np.float64),
                    cmap='hot', origin='lower', aspect='auto',
                    vmin=initialTemp, vmax=initialTemp + 100.0)
    plt.colorbar(img, ax=ax, label="Temperature")
    ax.set_title("Temperature Evolution")
    ax.set_xlabel("X divisions")
    ax.set_ylabel("Y divisions")
    plt.tight_layout()
    plt.show()


    perf_csv_filename = "generate_temp_points_timing_seq.csv"  # NEW: timing file

    with open(csv_filename, mode='w', newline='') as csvfile, open(perf_csv_filename, mode='w', newline='') as perffile:   # NEW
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

            T_matrix = T.reshape((num_rows, num_cols))
            try:
                img.set_data(T_matrix) 
            except Exception:
                img.set_data(T_matrix) 
            ax.set_title(f"Temperature at t = {t:.2f}s")
            plt.pause(0.05)

            TempMatrix = T.astype(np.float64, copy=False)  # NumPy
            t += timestep

    plt.ioff()
    plt.show()

compute_T(
    timestep=0.1,
    duration=10.0,
    initialTemp=30.0,
    num_div_x=100,
    num_div_y=100,
    width=1.0,
    height=1.0,
    Q=2.192,
    thermal_conductivity=10.0,
    specific_heat_capacity=0.96,
    density=1.68
)
