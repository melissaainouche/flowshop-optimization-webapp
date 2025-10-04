import sys
import time
import json
import numpy as np
import random
import math

def load_taillard_instance(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    header = list(map(int, lines[1].strip().split()))
    num_jobs, num_machines, _, upper_bound, lower_bound = header

    matrix = []
    reading = False
    for line in lines:
        if 'processing times' in line.lower():
            reading = True
            continue
        if reading and line.strip():
            matrix.append(list(map(int, line.strip().split())))
            if len(matrix) == num_machines:
                break

    matrix = np.array(matrix)
    return matrix.tolist(), num_jobs, num_machines, lower_bound, upper_bound

def calculate_makespan(matrix, sequence):
    num_machines = len(matrix)
    num_jobs = len(sequence)
    end_times = [[0] * num_jobs for _ in range(num_machines)]

    for j in range(num_jobs):
        job = sequence[j]
        for m in range(num_machines):
            if j == 0 and m == 0:
                end_times[m][j] = matrix[m][job]
            elif m == 0:
                end_times[m][j] = end_times[m][j - 1] + matrix[m][job]
            elif j == 0:
                end_times[m][j] = end_times[m - 1][j] + matrix[m][job]
            else:
                end_times[m][j] = max(end_times[m - 1][j], end_times[m][j - 1]) + matrix[m][job]
    return end_times[-1][-1]

def neh_heuristic(matrix):
    num_jobs = len(matrix[0])
    job_times = [(j, sum(matrix[m][j] for m in range(len(matrix)))) for j in range(num_jobs)]
    sorted_jobs = [j for j, _ in sorted(job_times, key=lambda x: x[1], reverse=True)]

    sequence = [sorted_jobs[0]]
    for job in sorted_jobs[1:]:
        best_seq = None
        best_makespan = float('inf')
        for i in range(len(sequence) + 1):
            temp_seq = sequence[:i] + [job] + sequence[i:]
            mk = calculate_makespan(matrix, temp_seq)
            if mk < best_makespan:
                best_makespan = mk
                best_seq = temp_seq
        sequence = best_seq
    return sequence

def ant_colony_optimization(matrix, n_ants, alpha, beta, rho, q0, max_iter):
    num_jobs = len(matrix[0])
    best_sequence = neh_heuristic(matrix)
    best_makespan = calculate_makespan(matrix, best_sequence)

    pheromone = np.ones((num_jobs, num_jobs)) * (1 / best_makespan)
    heuristic = np.zeros((num_jobs, num_jobs))

    for i in range(num_jobs):
        for j in range(num_jobs):
            if i != j:
                heuristic[i][j] = 1 / (sum(matrix[m][j] for m in range(len(matrix))) + 1e-6)

    for _ in range(max_iter):
        all_solutions = []
        for _ in range(n_ants):
            unvisited = list(range(num_jobs))
            current_job = random.choice(unvisited)
            sequence = [current_job]
            unvisited.remove(current_job)

            while unvisited:
                probabilities = []
                for j in unvisited:
                    tau = pheromone[current_job][j] ** alpha
                    eta = heuristic[current_job][j] ** beta
                    probabilities.append(tau * eta)

                if random.random() < q0:
                    next_job = unvisited[np.argmax(probabilities)]
                else:
                    probabilities = np.array(probabilities)
                    probabilities = probabilities / probabilities.sum()
                    next_job = np.random.choice(unvisited, p=probabilities)

                sequence.append(next_job)
                unvisited.remove(next_job)
                current_job = next_job

            mk = calculate_makespan(matrix, sequence)
            all_solutions.append((sequence, mk))
            if mk < best_makespan:
                best_makespan = mk
                best_sequence = sequence

        # Pheromone evaporation
        pheromone *= (1 - rho)

        # Pheromone update (elitist)
        for seq, mk in sorted(all_solutions, key=lambda x: x[1])[:3]:
            for i in range(len(seq) - 1):
                pheromone[seq[i]][seq[i + 1]] += 1.0 / mk

    return best_sequence, best_makespan

def get_gantt_data(sequence, matrix):
    num_jobs = len(sequence)
    num_machines = len(matrix)
    end_times = np.zeros((num_jobs, num_machines))
    gantt_data = []

    for i, job in enumerate(sequence):
        for m in range(num_machines):
            if i == 0 and m == 0:
                start = 0
            elif m == 0:
                start = end_times[i - 1][m]
            elif i == 0:
                start = end_times[i][m - 1]
            else:
                start = max(end_times[i - 1][m], end_times[i][m - 1])

            duration = matrix[m][job]
            end = start + duration
            end_times[i][m] = end

            gantt_data.append({
                "job": int(job),
                "machine": int(m),
                "start": int(start),
                "duration": int(duration),
                "end": int(end)
            })

    return gantt_data

def main():
    if len(sys.argv) < 8:
        print("Usage: python fourmis.py <instance_file> <n_ants> <alpha> <beta> <rho> <q0> <max_iter>")
        sys.exit(1)

    instance_path = sys.argv[1]
    n_ants = int(sys.argv[2])
    alpha = float(sys.argv[3])
    beta = float(sys.argv[4])
    rho = float(sys.argv[5])
    q0 = float(sys.argv[6])
    max_iter = int(sys.argv[7])

    start_time = time.time()
    matrix, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_path)

    best_seq, best_makespan = ant_colony_optimization(matrix, n_ants, alpha, beta, rho, q0, max_iter)
    execution_time = time.time() - start_time
    rdp = ((best_makespan - lower_bound) / upper_bound) * 100 if upper_bound else 0
    gantt_data = get_gantt_data(best_seq, matrix)

    result = {
        "algorithm": "ACO with NEH init & elite update",
        "sequence": [int(job) for job in best_seq],
        "makespan": float(best_makespan),
        "rdp": round(float(rdp), 2),
        "gantt_data": gantt_data,
        "execution_time": float(execution_time)
    }
    print(json.dumps(result))

if __name__ == '__main__':
    main()
