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

    processing_times = np.array(processing_lines).T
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

# -------- GUPTA HEURISTIC --------

def sign(x):
    if x > 0:
        return 1
    elif x < 0:
        return -1
    else:
        return 0

def min_gupta(job, processing_times):
    m = float('inf')
    _, machines = processing_times.shape
    for i in range(machines - 1):
        k = processing_times[job][i] + processing_times[job][i + 1]
        if k < m:
            m = k
    return m

def gupta_heuristic(processing_times):
    jobs, machines = processing_times.shape
    f_values = []
    total_times = []

    for i in range(jobs):
        diff = processing_times[i][0] - processing_times[i][machines - 1]
        min_val = min_gupta(i, processing_times)
        f_val = sign(diff) / min_val if min_val != 0 else 0
        f_values.append(f_val)
        total_times.append(sum(processing_times[i]))

    order = sorted(range(jobs), key=lambda k: (f_values[k], total_times[k]))
    return order

# -------- MAIN FUNCTION --------

def main(instance_path):
    start_time = time.time()

    processing_times, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_path)
    best_sequence = gupta_heuristic(processing_times)
    makespan, _ = evaluate_sequence(best_sequence, processing_times)
    execution_time = time.time() - start_time

    rdp = ((makespan - upper_bound) / upper_bound) * 100
    gantt_data = get_gantt_data(best_sequence, processing_times)

    result = {
        "algorithm": "Gupta Heuristic",
        "sequence": [int(job) for job in best_sequence],
        "makespan": float(makespan),
        "rdp": round(rdp, 2),
        "gantt_data": gantt_data,
        "execution_time": execution_time
    }

    print(json.dumps(result))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python gupta.py <instance_file>")
        sys.exit(1)

    instance_path = sys.argv[1]
    main(instance_path)
