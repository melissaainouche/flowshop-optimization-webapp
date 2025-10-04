import numpy as np
import json
import sys
import time
import random

def load_taillard_instance(filename):
    with open(filename, "r") as f:
        lines = f.readlines()

    # Extraire nombre de jobs et de machines depuis la première ligne non vide
    for line in lines:
        if line.strip() and all(char.isdigit() or char.isspace() for char in line):
            parts = list(map(int, line.strip().split()))
            if len(parts) >= 5:
                num_jobs, num_machines, _, upper_bound, lower_bound = parts
                break

    # Chercher la section "processing times"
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

    processing_times = np.array(processing_lines).T  # Forme : (num_jobs, num_machines)
    return processing_times, num_jobs, num_machines, lower_bound, upper_bound

class HillClimbing:
    def __init__(self, instance_file, max_iter, neighborhood_size):
        self.processing_times, self.num_jobs, self.num_machines, self.lower_bound, self.upper_bound = load_taillard_instance(instance_file)
        self.max_iter = int(max_iter)
        self.neighborhood_size = int(neighborhood_size)

    def calculate_makespan(self, sequence):
        num_jobs = len(sequence)
        num_machines = self.processing_times.shape[1]
        completion_times = np.zeros((num_jobs, num_machines))

        for i, job in enumerate(sequence):
            for m in range(num_machines):
                if i == 0 and m == 0:
                    completion_times[i][m] = self.processing_times[job][m]
                elif i == 0:
                    completion_times[i][m] = completion_times[i][m - 1] + self.processing_times[job][m]
                elif m == 0:
                    completion_times[i][m] = completion_times[i - 1][m] + self.processing_times[job][m]
                else:
                    completion_times[i][m] = max(completion_times[i - 1][m], completion_times[i][m - 1]) + self.processing_times[job][m]

        return completion_times[-1][-1], completion_times

    def get_gantt_data(self, sequence):
        num_jobs = len(sequence)
        num_machines = self.processing_times.shape[1]
        gantt_data = []
        completion_times = np.zeros((num_jobs, num_machines))

        for i, job in enumerate(sequence):
            for m in range(num_machines):
                start_time = 0
                if i == 0 and m == 0:
                    start_time = 0
                elif i == 0:
                    start_time = completion_times[i][m - 1]
                elif m == 0:
                    start_time = completion_times[i - 1][m]
                else:
                    start_time = max(completion_times[i - 1][m], completion_times[i][m - 1])

                duration = self.processing_times[job][m]
                completion_times[i][m] = start_time + duration

                gantt_data.append({
                    "job": int(job),
                    "machine": int(m),
                    "start": int(start_time),
                    "duration": int(duration),
                    "end": int(start_time + duration)
                })

        return gantt_data

    def run(self):
        current_solution = list(range(self.num_jobs))
        current_makespan, _ = self.calculate_makespan(current_solution)

        for _ in range(self.max_iter):
            all_neighbors = []
            for i in range(self.num_jobs):
                for j in range(i + 1, self.num_jobs):
                    neighbor = current_solution[:]
                    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                    all_neighbors.append(neighbor)

            # Tirage aléatoire d'un sous-ensemble de voisins
            neighbors = random.sample(all_neighbors, min(self.neighborhood_size, len(all_neighbors)))

            improved = False
            for neighbor in neighbors:
                neighbor_makespan, _ = self.calculate_makespan(neighbor)
                if neighbor_makespan < current_makespan:
                    current_solution = neighbor
                    current_makespan = neighbor_makespan
                    improved = True
                    break

            if not improved:
                break

        return current_solution, current_makespan

def main():
    if len(sys.argv) < 4:
        print("Usage: python hill_climbing.py <instance_file> <max_iter> <neighborhood_size>")
        sys.exit(1)

    instance_file = sys.argv[1]
    max_iter = sys.argv[2]
    neighborhood_size = sys.argv[3]

    start_time = time.time()
    hc = HillClimbing(instance_file, max_iter, neighborhood_size)
    solution, cmax = hc.run()
    exec_time = time.time() - start_time

    rdp = round(((cmax - hc.upper_bound) / hc.upper_bound) * 100, 2) if hc.upper_bound else 0

    result = {
        "sequence": solution,
        "makespan": int(cmax),
        "rdp": rdp,
        "execution_time": round(exec_time, 4),
        "gantt_data": hc.get_gantt_data(solution)
    }

    print(json.dumps(result))

if __name__ == "__main__":
    main()
