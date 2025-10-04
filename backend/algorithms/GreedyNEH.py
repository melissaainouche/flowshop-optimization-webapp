import numpy as np
import random
import time
import json
import sys

def load_taillard_instance(filename):
    with open(filename, "r") as f:
        lines = f.readlines()

    first_line = lines[1].strip()
    parts = list(map(int, first_line.split()))
    num_jobs, num_machines, _, upper_bound, lower_bound = parts

    processing_lines = []
    reading = False
    for line in lines:
        if "processing times" in line.lower():
            reading = True
            continue
        if reading and line.strip():
            row = list(map(int, line.strip().split()))
            processing_lines.append(row)
            if len(processing_lines) == num_machines:
                break

    processing_times = np.array(processing_lines).T
    return processing_times, num_jobs, num_machines, lower_bound, upper_bound

def evaluate_sequence(sequence, processing_times):
    n, m = processing_times.shape
    completion = np.zeros((n, m))
    for i, job in enumerate(sequence):
        for j in range(m):
            if i == 0 and j == 0:
                start = 0
            elif i == 0:
                start = completion[i][j - 1]
            elif j == 0:
                start = completion[i - 1][j]
            else:
                start = max(completion[i - 1][j], completion[i][j - 1])
            duration = processing_times[job][j]
            completion[i][j] = start + duration
    return completion[len(sequence) - 1][m - 1], completion

def greedy_neh_algorithm(processing_times, num_candidates=5, num_iterations=10):
    n = len(processing_times)
    total_times = processing_times.sum(axis=1)
    ordered_sequence = list(np.argsort(-total_times))
    best_sequence = []
    best_cmax = float('inf')

    for i in range(num_iterations):
        partial_sequence = [ordered_sequence[0]]
        for k in range(1, n):
            candidates = []
            for job in ordered_sequence:
                if job not in partial_sequence:
                    for i in range(k+1):
                        candidate_sequence = partial_sequence[:i] + [job] + partial_sequence[i:]
                        candidate_cmax, _ = evaluate_sequence(candidate_sequence, processing_times)
                        candidates.append((candidate_sequence, candidate_cmax))
            candidates.sort(key=lambda x: x[1])
            partial_sequence, cmax = random.choice(candidates[:num_candidates])

        if cmax < best_cmax:
            best_sequence = partial_sequence
            best_cmax = cmax

        ordered_sequence.append(ordered_sequence.pop(0))  # Rotation for next iteration

    return best_sequence, best_cmax

def get_gantt_data(sequence, processing_times):
    n, m = processing_times.shape
    completion = np.zeros((n, m))
    gantt_data = []

    for i, job in enumerate(sequence):
        for j in range(m):
            if i == 0 and j == 0:
                start = 0
            elif i == 0:
                start = completion[i][j - 1]
            elif j == 0:
                start = completion[i - 1][j]
            else:
                start = max(completion[i - 1][j], completion[i][j - 1])

            duration = processing_times[job][j]
            completion[i][j] = start + duration

            gantt_data.append({
                "job": int(job),
                "machine": int(j),
                "start": int(start),
                "duration": int(duration),
                "end": int(start + duration)
            })

    return gantt_data

def main():
    if len(sys.argv) < 2:
        print("Usage: python GreedyNEH.py <instance_file>")
        sys.exit(1)

    instance_path = sys.argv[1]
    start_time = time.time()
    processing_times, n_jobs, n_machines, lower_bound, upper_bound = load_taillard_instance(instance_path)
    sequence, makespan = greedy_neh_algorithm(processing_times)
    execution_time = time.time() - start_time
    rdp = ((makespan - upper_bound) / upper_bound) * 100
    gantt_data = get_gantt_data(sequence, processing_times)
    # Convertir toutes les valeurs dans gantt_data en types natifs
    for entry in gantt_data:
        for key in entry:
            entry[key] = int(entry[key]) if isinstance(entry[key], (np.integer, np.int64)) else float(entry[key]) if isinstance(entry[key], (np.floating, np.float64)) else entry[key]
    result = {
        "algorithm": "Greedy NEH Heuristic",
        "sequence": [int(job) for job in sequence],
        "makespan": float(makespan),
        "rdp": round(float(rdp), 2),
        "gantt_data": gantt_data,
        "execution_time": float(execution_time)
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()
