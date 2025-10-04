import numpy as np
import json
import sys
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

def calculate_makespan(sequence, processing_times):
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    completion_times = np.zeros((num_jobs, num_machines))

    for i, job in enumerate(sequence):
        for m in range(num_machines):
            if i == 0 and m == 0:
                completion_times[i][m] = processing_times[job][m]
            elif i == 0:
                completion_times[i][m] = completion_times[i][m-1] + processing_times[job][m]
            elif m == 0:
                completion_times[i][m] = completion_times[i-1][m] + processing_times[job][m]
            else:
                completion_times[i][m] = max(completion_times[i-1][m], completion_times[i][m-1]) + processing_times[job][m]
    return completion_times[-1][-1], completion_times

def get_gantt_data(sequence, processing_times):
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    gantt_data = []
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

def neh_heuristic(processing_times):
    num_jobs = processing_times.shape[0]
    total_processing_times = np.sum(processing_times, axis=1)
    sorted_jobs = sorted(range(num_jobs), key=lambda x: -total_processing_times[x])
    
    sequence = [sorted_jobs[0]]
    for job in sorted_jobs[1:]:
        best_sequence = []
        best_makespan = float('inf')
        for i in range(len(sequence) + 1):
            temp_sequence = sequence[:i] + [job] + sequence[i:]
            makespan, _ = calculate_makespan(temp_sequence, processing_times)
            if makespan < best_makespan:
                best_makespan = makespan
                best_sequence = temp_sequence
        sequence = best_sequence
    return sequence

def main():
    if len(sys.argv) != 2:
        print("Usage: python neh.py <instance_file>")
        sys.exit(1)

    instance_file = sys.argv[1]
    start_time = time.time()

    processing_times, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_file)

    job_sequence = neh_heuristic(processing_times)
    cmax, _ = calculate_makespan(job_sequence, processing_times)

    exec_time = time.time() - start_time

    result = {
        "sequence": job_sequence,
        "makespan": int(cmax),
        "rdp": round(((cmax - upper_bound) / upper_bound) * 100, 2),
        "execution_time": exec_time,
        "gantt_data": get_gantt_data(job_sequence, processing_times)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
