import numpy as np
import json
import sys
import time
import random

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

class VNS:
    def __init__(self, instance_file, max_iter, k_max):
        self.processing_times, self.num_jobs, self.num_machines, self.lower_bound, self.upper_bound = load_taillard_instance(instance_file)
        self.max_iter = int(max_iter)
        self.k_max = int(k_max)

    def calculate_makespan(self, sequence):
        num_jobs = len(sequence)
        completion_times = np.zeros((num_jobs, self.num_machines))

        for i, job in enumerate(sequence):
            for m in range(self.num_machines):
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
        gantt_data = []
        completion_times = np.zeros((len(sequence), self.num_machines))

        for i, job in enumerate(sequence):
            for m in range(self.num_machines):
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

    def shake(self, sequence, k):
        # k is the neighborhood size: number of swaps to do randomly
        seq = sequence[:]
        for _ in range(k):
            i, j = random.sample(range(len(seq)), 2)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def local_search(self, sequence):
        # Simple local search: swap pairs until no improvement
        best_seq = sequence[:]
        best_makespan, _ = self.calculate_makespan(best_seq)
        improved = True

        while improved:
            improved = False
            for i in range(len(best_seq)):
                for j in range(i + 1, len(best_seq)):
                    neighbor = best_seq[:]
                    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                    neighbor_makespan, _ = self.calculate_makespan(neighbor)
                    if neighbor_makespan < best_makespan:
                        best_seq = neighbor
                        best_makespan = neighbor_makespan
                        improved = True
                        break
                if improved:
                    break

        return best_seq, best_makespan

    def run(self):
        # Initial solution: random permutation
        current_solution = list(range(self.num_jobs))
        random.shuffle(current_solution)
        current_makespan, _ = self.calculate_makespan(current_solution)

        best_solution = current_solution[:]
        best_makespan = current_makespan

        iter_count = 0

        while iter_count < self.max_iter:
            k = 1
            while k <= self.k_max:
                shaken_solution = self.shake(current_solution, k)
                local_opt_solution, local_opt_makespan = self.local_search(shaken_solution)

                if local_opt_makespan < best_makespan:
                    best_solution = local_opt_solution[:]
                    best_makespan = local_opt_makespan
                    current_solution = local_opt_solution[:]
                    k = 1  # restart neighborhood search
                else:
                    k += 1
            iter_count += 1

        return best_solution, best_makespan

def main():
    if len(sys.argv) < 4:
        print("Usage: python vns.py <instance_file> <max_iter> <k_max>")
        sys.exit(1)

    instance_file = sys.argv[1]
    max_iter = sys.argv[2]
    k_max = sys.argv[3]

    start_time = time.time()

    vns = VNS(instance_file, max_iter, k_max)
    solution, cmax = vns.run()

    exec_time = time.time() - start_time
    rdp = round(((cmax - vns.upper_bound) / vns.upper_bound) * 100, 2) if vns.upper_bound else 0

    result = {
        "sequence": solution,
        "makespan": int(cmax),
        "rdp": rdp,
        "execution_time": exec_time,
        "gantt_data": vns.get_gantt_data(solution)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
