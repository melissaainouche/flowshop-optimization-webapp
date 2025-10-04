# algorithms/branchBound.py
import sys
import numpy as np
import json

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

def evaluate_makespan(sequence, processing_times):
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    completion_times = np.zeros((num_jobs, num_machines))

    for i, job in enumerate(sequence):
        for m in range(num_machines):
            if i == 0 and m == 0:
                completion_times[i][m] = processing_times[job][m]
            elif i == 0:
                completion_times[i][m] = completion_times[i][m - 1] + processing_times[job][m]
            elif m == 0:
                completion_times[i][m] = completion_times[i - 1][m] + processing_times[job][m]
            else:
                completion_times[i][m] = max(completion_times[i - 1][m], completion_times[i][m - 1]) + processing_times[job][m]

    return completion_times[-1][-1], completion_times

def branch_and_bound(processing_times, num_jobs):
    best_makespan = float("inf")
    best_sequence = []

    def bnb(path, remaining):
        nonlocal best_makespan, best_sequence
        if not remaining:
            makespan, _ = evaluate_makespan(path, processing_times)
            if makespan < best_makespan:
                best_makespan = makespan
                best_sequence = path
            return

        for job in remaining:
            new_path = path + [job]
            makespan, _ = evaluate_makespan(new_path, processing_times)
            if makespan < best_makespan:
                bnb(new_path, [j for j in remaining if j != job])

    bnb([], list(range(num_jobs)))
    return best_sequence, best_makespan

def get_gantt_data(sequence, processing_times):
    gantt_data = []
    _, num_machines = processing_times.shape
    num_jobs = len(sequence)
    completion_times = np.zeros((num_jobs, num_machines))

    for i, job in enumerate(sequence):
        for m in range(num_machines):
            start_time = 0
            if i == 0 and m == 0:
                start_time = 0
            elif i == 0:
                start_time = completion_times[i][m-1]
            elif m == 0:
                start_time = completion_times[i-1][m]
            else:
                start_time = max(completion_times[i-1][m], completion_times[i][m-1])

            duration = processing_times[job][m]
            completion_times[i][m] = start_time + duration

            gantt_data.append({
                "job": int(job),
                "machine": int(m),
                "start": int(start_time),
                "duration": int(duration),
                "end": int(start_time + duration)
            })

    return gantt_data

def main():
    if len(sys.argv) < 2:
        print("Usage: python branchBound.py <instance_file>")
        sys.exit(1)

    instance_file = sys.argv[1]
    processing_times, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_file)

    sequence, makespan = branch_and_bound(processing_times, num_jobs)

    if lower_bound > 0:
        rdp = ((makespan - upper_bound) / upper_bound) * 100
    else:
        rdp = 0.0

    gantt_data = get_gantt_data(sequence, processing_times)

    print(json.dumps({
        "sequence": sequence,
        "makespan": makespan,
        "rdp": round(rdp, 2),
        "gantt_data": gantt_data
    }))

if __name__ == "__main__":
    main()
