import numpy as np
import sys
import json
import time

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

    processing_times = np.array(processing_lines).T  # ❗️Assume lignes = machines
    return processing_times, num_jobs, num_machines, lower_bound, upper_bound

def evaluate_sequence(sequence, processing_times):
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    completion_times = np.zeros((num_jobs, num_machines))

    completion_times[0][0] = processing_times[sequence[0]][0]
    for i in range(1, num_jobs):
        completion_times[i][0] = completion_times[i-1][0] + processing_times[sequence[i]][0]

    for j in range(1, num_machines):
        completion_times[0][j] = completion_times[0][j-1] + processing_times[sequence[0]][j]
        for i in range(1, num_jobs):
            completion_times[i][j] = max(completion_times[i-1][j], completion_times[i][j-1]) + processing_times[sequence[i]][j]

    return completion_times[num_jobs-1][num_machines-1], completion_times

def get_gantt_data(sequence, processing_times):
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    completion_times = np.zeros((num_jobs, num_machines))
    gantt_data = []

    for i, job in enumerate(sequence):
        for m in range(num_machines):
            if i == 0 and m == 0:
                start = 0
            elif i == 0:
                start = completion_times[i][m-1]
            elif m == 0:
                start = completion_times[i-1][m]
            else:
                start = max(completion_times[i-1][m], completion_times[i][m-1])

            duration = processing_times[job][m]
            completion_times[i][m] = start + duration

            gantt_data.append({
                "job": int(job),
                "machine": int(m),
                "start": int(start),
                "duration": int(duration),
                "end": int(start + duration)
            })

    return gantt_data

def palmer_heuristic(processing_times):
    num_jobs = processing_times.shape[0]
    num_machines = processing_times.shape[1]
    weights = [2 * i - (num_machines - 1) for i in range(num_machines)]
    scores = [sum(processing_times[job][m] * weights[m] for m in range(num_machines)) for job in range(num_jobs)]
    sorted_jobs = np.argsort(scores)
    return sorted_jobs

def local_search_2opt(sequence, processing_times):
    best_seq = sequence.copy()
    best_makespan, _ = evaluate_sequence(best_seq, processing_times)
    improved = True

    while improved:
        improved = False
        for i in range(len(sequence) - 1):
            for j in range(i + 1, len(sequence)):
                new_seq = best_seq.copy()
                new_seq[i], new_seq[j] = new_seq[j], new_seq[i]
                new_makespan, _ = evaluate_sequence(new_seq, processing_times)
                if new_makespan < best_makespan:
                    best_makespan = new_makespan
                    best_seq = new_seq
                    improved = True

    return best_seq

def main(instance_path):
    start_time = time.time()

    processing_times, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_path)

    initial_seq = palmer_heuristic(processing_times)
    improved_seq = local_search_2opt(initial_seq, processing_times)

    makespan, _ = evaluate_sequence(improved_seq, processing_times)
    rdp = ((makespan - upper_bound) / upper_bound) * 100
    execution_time = time.time() - start_time
    gantt_data = get_gantt_data(improved_seq, processing_times)

    result = {
        "algorithm": "Palmer + 2-opt",
        "sequence": [int(job) for job in improved_seq],
        "makespan": float(makespan),
        "rdp": round(rdp, 2),
        "gantt_data": gantt_data,
        "execution_time": execution_time
    }

    print(json.dumps(result))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python palmer.py <instance_file>")
        sys.exit(1)

    instance_path = sys.argv[1]
    main(instance_path)
