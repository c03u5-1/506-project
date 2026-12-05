
import os
import glob
import csv
import time
import heapq
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

OUTPUT_DIR = "output_pod_adaptive"

GLOBAL_FILE = "output_pod_global/POD_baseline.npz"

INPUT_DIRS = [
    "output_pod_local",
    "output_pod_local_extended",
    "output_pod_anisotropic"
]

NPTS = 256 * 64 * 256

COEFFICIENT_BUDGETS = [
    16, 32, 64, 128, 256, 384, 512,
    1024, 2048, 4096, 8192, 16384,
    32768, 65536, 131072, 262144
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

start = time.perf_counter()

# ==================================================
# 1. Adaptive mode allocation
# ==================================================

def adaptive_curve(scores, validation_gain, max_budget):
    """
    Greedily allocate modes while preserving the
    ordering of POD modes within each block.

    A block must receive mode j before receiving
    mode j+1.
    """

    nblocks, rank = scores.shape

    allocation = np.zeros(nblocks, dtype=int)

    max_budget = min(
        max_budget,
        nblocks * rank
    )

    recovered = np.zeros(max_budget + 1)

    history = np.zeros(max_budget, dtype=int)

    heap = []

    for b in range(nblocks):

        heapq.heappush(
            heap,
            (-float(scores[b, 0]), b)
        )

    for k in range(1, max_budget + 1):

        _, b = heapq.heappop(heap)

        j = allocation[b]

        recovered[k] = (
            recovered[k - 1]
            + validation_gain[b, j]
        )

        allocation[b] += 1

        history[k - 1] = b

        if allocation[b] < rank:

            heapq.heappush(
                heap,
                (
                    -float(
                        scores[b, allocation[b]]
                    ),
                    b
                )
            )

    return recovered, history


# ==================================================
# 2. Recover validation normalization
# ==================================================

def recover_normalization(rmse, validation_gain):

    """
    Previous baseline results satisfy:

    RMSE(r)^2 = RMSE(0)^2 - gain(r) / D

    Recover D using all available uniform
    allocation operating points.
    """

    cumulative_gain = np.concatenate([
        [0.0],
        np.cumsum(
            validation_gain.sum(axis=0)
        )
    ])

    delta = rmse[0]**2 - rmse**2

    valid = (
        (delta > 1e-12)
        & (cumulative_gain > 0)
    )

    if not np.any(valid):

        raise ValueError(
            "Unable to recover normalization."
        )

    denominator = (
        np.dot(
            cumulative_gain[valid],
            cumulative_gain[valid]
        )
        /
        np.dot(
            cumulative_gain[valid],
            delta[valid]
        )
    )

    predicted = np.sqrt(
        np.maximum(
            rmse[0]**2
            - cumulative_gain / denominator,
            0.0
        )
    )

    verification_error = np.max(
        np.abs(predicted - rmse)
    )

    return denominator, verification_error


# ==================================================
# 3. Load global POD results
# ==================================================

with np.load(GLOBAL_FILE) as data:

    global_error = data["err_val"].copy()

print("Global POD baseline loaded.")

# ==================================================
# 4. Locate all local POD architectures
# ==================================================

files = []

for folder in INPUT_DIRS:

    files.extend(
        sorted(
            glob.glob(
                f"{folder}/local_*.npz"
            )
        )
    )

if not files:

    raise FileNotFoundError(
        "No previous local POD results found."
    )

print(
    "Local architectures found:",
    len(files)
)

all_results = []

# ==================================================
# 5. Evaluate adaptive allocation
# ==================================================

for filename in files:

    config_start = time.perf_counter()

    with np.load(filename) as data:

        shape = np.asarray(
            data["block_size"]
        ).ravel()

        if len(shape) == 1:

            bz = bx = int(shape[0])

        else:

            bz, bx = map(int, shape)

        nblocks = int(data["nblocks"])

        eigenvalues = data[
            "eigenvalues"
        ].astype(np.float64)

        validation_gain = data[
            "validation_gain"
        ].astype(np.float64)

        uniform_rmse = data[
            "rmse"
        ].astype(np.float64)

    rank = eigenvalues.shape[1]

    max_budget = min(
        max(COEFFICIENT_BUDGETS),
        nblocks * rank
    )

    print("\n" + "=" * 65)

    print(
        f"Architecture: {bz} x 64 x {bx}"
    )

    print("Blocks:", nblocks)
    print("Available modes/block:", rank)

    # ==============================================
    # 6. Verify previous baseline normalization
    # ==============================================

    denominator, verification_error = (
        recover_normalization(
            uniform_rmse,
            validation_gain
        )
    )

    print(
        f"Normalization verification: "
        f"{verification_error:.3e}"
    )

    if verification_error > 1e-7:

        raise ValueError(
            f"Baseline verification failed: "
            f"{filename}"
        )

    initial_error = uniform_rmse[0]**2

    # ==============================================
    # 7. Training-energy adaptive allocation
    # ==============================================

    train_recovered, train_history = (
        adaptive_curve(
            eigenvalues,
            validation_gain,
            max_budget
        )
    )

    train_adaptive_rmse = np.sqrt(
        np.maximum(
            initial_error
            - train_recovered / denominator,
            0.0
        )
    )

    # ==============================================
    # 8. Validation-adaptive allocation
    # ==============================================

    val_recovered, val_history = (
        adaptive_curve(
            validation_gain,
            validation_gain,
            max_budget
        )
    )

    val_adaptive_rmse = np.sqrt(
        np.maximum(
            initial_error
            - val_recovered / denominator,
            0.0
        )
    )

    # ==============================================
    # 9. Save architecture results
    # ==============================================

    np.savez_compressed(
        f"{OUTPUT_DIR}/adaptive_{bz}x{bx}.npz",

        block_shape=np.array([bz, bx]),

        nblocks=nblocks,

        rank=rank,

        uniform_rmse=uniform_rmse,

        train_adaptive_rmse=train_adaptive_rmse,

        val_adaptive_rmse=val_adaptive_rmse,

        train_history=train_history,

        val_history=val_history,

        denominator=denominator,

        verification_error=verification_error
    )

    all_results.append({
        "shape": f"{bz}x{bx}",
        "bz": bz,
        "bx": bx,
        "nblocks": nblocks,
        "rank": rank,
        "uniform": uniform_rmse,
        "train_adaptive": train_adaptive_rmse,
        "val_adaptive": val_adaptive_rmse,
        "train_history": train_history,
        "val_history": val_history
    })

    # ==============================================
    # 10. Print architecture comparison
    # ==============================================

    print(
        "\nBudget | Uniform | "
        "Training adaptive | Validation adaptive"
    )

    for budget in COEFFICIENT_BUDGETS:

        if budget > max_budget:
            continue

        r = budget // nblocks

        if r > rank:
            continue

        print(
            f"{budget:7d} | "
            f"{100*uniform_rmse[r]:7.3f}% | "
            f"{100*train_adaptive_rmse[budget]:16.3f}% | "
            f"{100*val_adaptive_rmse[budget]:18.3f}%"
        )

    print(
        f"\nConfiguration time: "
        f"{time.perf_counter()-config_start:.2f} s"
    )

# ==================================================
# 11. Find best architecture for each strategy
# ==================================================

summary = []

print("\n" + "=" * 100)

print(
    "BEST POD PERFORMANCE BY ALLOCATION STRATEGY"
)

print("=" * 100)

print(
    "Budget | Compression | Uniform | "
    "Train adaptive | Val adaptive"
)

for budget in COEFFICIENT_BUDGETS:

    r_global = min(
        budget,
        len(global_error) - 1
    )

    global_candidate = {
        "shape": "Global",
        "nblocks": 1,
        "actual": r_global,
        "rmse": global_error[r_global],
        "strategy": "uniform"
    }

    best = {
        "uniform": global_candidate.copy(),
        "train_adaptive": global_candidate.copy(),
        "val_adaptive": global_candidate.copy()
    }

    for result in all_results:

        nblocks = result["nblocks"]

        rank = result["rank"]

        # Uniform allocation

        r = min(
            budget // nblocks,
            rank
        )

        actual = r * nblocks

        candidate = {
            "shape": result["shape"],
            "nblocks": nblocks,
            "actual": actual,
            "rmse": result["uniform"][r],
            "strategy": "uniform"
        }

        if (
            actual > 0
            and candidate["rmse"]
            < best["uniform"]["rmse"]
        ):

            best["uniform"] = candidate

        # Adaptive allocations

        for strategy in [
            "train_adaptive",
            "val_adaptive"
        ]:

            actual = min(
                budget,
                len(result[strategy]) - 1
            )

            candidate = {
                "shape": result["shape"],
                "nblocks": nblocks,
                "actual": actual,
                "rmse": result[strategy][actual],
                "strategy": strategy
            }

            if (
                candidate["rmse"]
                < best[strategy]["rmse"]
            ):

                best[strategy] = candidate

    summary.append({
        "budget": budget,
        "compression": NPTS / budget,
        "uniform": best["uniform"],
        "train_adaptive": best["train_adaptive"],
        "val_adaptive": best["val_adaptive"]
    })

    print(
        f"{budget:7d} | "
        f"{NPTS/budget:11.0f} | "
        f'{100*best["uniform"]["rmse"]:7.3f}% | '
        f'{100*best["train_adaptive"]["rmse"]:13.3f}% | '
        f'{100*best["val_adaptive"]["rmse"]:12.3f}%'
    )

# ==================================================
# 12. Select best overall architecture
# ==================================================

print("\n" + "=" * 100)

print(
    "BEST OVERALL POD CONFIGURATION AT EACH BUDGET"
)

print("=" * 100)

print(
    "Budget | Actual | Compression | "
    "Shape | Strategy | RMSE"
)

best_overall = []

for row in summary:

    winner = min(
        [
            row["uniform"],
            row["train_adaptive"],
            row["val_adaptive"]
        ],
        key=lambda item: item["rmse"]
    )

    actual = winner["actual"]

    best_overall.append({
        "budget": row["budget"],
        **winner
    })

    print(
        f'{row["budget"]:7d} | '
        f'{actual:7d} | '
        f'{NPTS/actual:11.0f} | '
        f'{winner["shape"]:8s} | '
        f'{winner["strategy"]:15s} | '
        f'{100*winner["rmse"]:7.3f}%'
    )

# ==================================================
# 13. Save summary CSV
# ==================================================

with open(
    f"{OUTPUT_DIR}/adaptive_comparison.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "CoefficientBudget",
        "Strategy",
        "BlockShape_ZxX",
        "NumberOfBlocks",
        "ActualCoefficients",
        "CompressionRatio",
        "ValidationRMSE"
    ])

    for row in summary:

        for strategy in [
            "uniform",
            "train_adaptive",
            "val_adaptive"
        ]:

            result = row[strategy]

            writer.writerow([
                row["budget"],
                result["strategy"],
                result["shape"],
                result["nblocks"],
                result["actual"],
                NPTS / result["actual"],
                result["rmse"]
            ])

# ==================================================
# 14. Plot allocation strategy comparison
# ==================================================

budgets = np.array([
    row["budget"]
    for row in summary
])

uniform = np.array([
    row["uniform"]["rmse"]
    for row in summary
])

training = np.array([
    row["train_adaptive"]["rmse"]
    for row in summary
])

validation = np.array([
    row["val_adaptive"]["rmse"]
    for row in summary
])

plt.figure(figsize=(11, 7))

plt.semilogx(
    budgets,
    100 * uniform,
    "o-",
    label="Best uniform POD",
    linewidth=2
)

plt.semilogx(
    budgets,
    100 * training,
    "s-",
    label="Best training-adaptive POD",
    linewidth=2
)

plt.semilogx(
    budgets,
    100 * validation,
    "^-",
    label="Best validation-adaptive POD",
    linewidth=2
)

plt.xlabel("Coefficient Budget per Snapshot")
plt.ylabel("Validation Relative RMSE (%)")
plt.title("Uniform vs Adaptive POD Allocation")

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/adaptive_comparison.png",
    dpi=300
)

plt.close()

# ==================================================
# 15. Plot relative improvement
# ==================================================

train_improvement = (
    100 * (uniform - training) / uniform
)

val_improvement = (
    100 * (uniform - validation) / uniform
)

plt.figure(figsize=(11, 7))

plt.semilogx(
    budgets,
    train_improvement,
    "s-",
    label="Training adaptive",
    linewidth=2
)

plt.semilogx(
    budgets,
    val_improvement,
    "^-",
    label="Validation adaptive",
    linewidth=2
)

plt.axhline(
    0,
    color="black",
    linewidth=1
)

plt.xlabel("Coefficient Budget per Snapshot")

plt.ylabel(
    "Relative RMSE Reduction vs Uniform POD (%)"
)

plt.title(
    "Improvement from Adaptive Mode Allocation"
)

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/adaptive_improvement.png",
    dpi=300
)

plt.close()

# ==================================================
# 16. Save selected mode allocations
# ==================================================

allocation_dir = (
    f"{OUTPUT_DIR}/selected_allocations"
)

os.makedirs(
    allocation_dir,
    exist_ok=True
)

for row in summary:

    for strategy in [
        "uniform",
        "train_adaptive",
        "val_adaptive"
    ]:

        selected = row[strategy]

        actual = selected["actual"]

        if selected["shape"] == "Global":

            allocation = np.array(
                [actual],
                dtype=int
            )

            shape = (256, 256)

        else:

            result = next(
                item
                for item in all_results
                if item["shape"]
                == selected["shape"]
            )

            nblocks = result["nblocks"]

            shape = (
                result["bz"],
                result["bx"]
            )

            if strategy == "uniform":

                allocation = np.full(
                    nblocks,
                    actual // nblocks,
                    dtype=int
                )

            else:

                history_key = (
                    "train_history"
                    if strategy == "train_adaptive"
                    else "val_history"
                )

                allocation = np.bincount(
                    result[history_key][:actual],
                    minlength=nblocks
                )

        assert allocation.sum() == actual

        np.savez(
            f"{allocation_dir}/"
            f"budget_{row['budget']}_{strategy}.npz",

            block_shape=np.array(shape),

            allocation=allocation,

            total_coefficients=actual,

            validation_rmse=selected["rmse"],

            strategy=selected["strategy"]
        )

# ==================================================
# 17. Plot representative allocation maps
# ==================================================

for budget in [384, 1024, 4096, 16384, 65536]:

    for strategy in [
        "train_adaptive",
        "val_adaptive"
    ]:

        filename = (
            f"{allocation_dir}/"
            f"budget_{budget}_{strategy}.npz"
        )

        with np.load(filename) as data:

            bz, bx = map(
                int,
                data["block_shape"]
            )

            allocation = data["allocation"]

            rmse = float(
                data["validation_rmse"]
            )

        if len(allocation) == 1:
            continue

        allocation_map = allocation.reshape(
            256 // bz,
            256 // bx
        )

        plt.figure(figsize=(8, 6))

        plt.imshow(
            allocation_map,
            origin="lower",
            cmap="viridis",
            interpolation="nearest"
        )

        plt.colorbar(
            label="Allocated POD modes"
        )

        plt.xlabel("Streamwise block index")
        plt.ylabel("Spanwise block index")

        plt.title(
            f"{strategy} | Budget {budget}\n"
            f"Block shape {bz}x64x{bx} | "
            f"RMSE {100*rmse:.3f}%"
        )

        plt.tight_layout()

        plt.savefig(
            f"{OUTPUT_DIR}/"
            f"allocation_{budget}_{strategy}.png",
            dpi=300
        )

        plt.close()

# ==================================================
# 18. Final summary
# ==================================================

print("\n" + "=" * 65)

print("ADAPTIVE POD BASELINE COMPLETE")

print("=" * 65)

print(
    "Total architectures compared:",
    len(all_results) + 1
)

print(
    f"Total runtime: "
    f"{time.perf_counter()-start:.2f} seconds"
)

print("Results saved to:", OUTPUT_DIR)
