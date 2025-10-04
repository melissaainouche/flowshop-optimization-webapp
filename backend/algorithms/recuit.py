import numpy as np
import json
import sys
import time
import random
import math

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

class Recuit:
    def __init__(self, instance_file, max_iter, initial_temp, cooling_rate):
        self.processing_times, self.num_jobs, self.num_machines, self.lower_bound, self.upper_bound = load_taillard_instance(instance_file)
        self.max_iter = int(max_iter)
        self.initial_temp = float(initial_temp)
        self.cooling_rate = float(cooling_rate)

    def calculate_makespan(self, sequence):
        completion_times = np.zeros((len(sequence), self.num_machines))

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

    def shake(self, sequence):
        # Randomly choose between swap or inversion for diversification
        seq = sequence[:]
        if random.random() < 0.5:
            i, j = random.sample(range(len(seq)), 2)
            seq[i], seq[j] = seq[j], seq[i]
        else:
            i, j = sorted(random.sample(range(len(seq)), 2))
            seq[i:j+1] = reversed(seq[i:j+1])
        return seq

    def run(self):
        current_solution = list(range(self.num_jobs))
        random.shuffle(current_solution)
        current_makespan, _ = self.calculate_makespan(current_solution)

        best_solution = current_solution[:]
        best_makespan = current_makespan

        temp = self.initial_temp
        iter_count = 0
        stagnation_count = 0
        max_stagnation = self.max_iter // 10

        while iter_count < self.max_iter and temp > 1e-3:
            candidate_solution = self.shake(current_solution)
            candidate_makespan, _ = self.calculate_makespan(candidate_solution)
            delta = candidate_makespan - current_makespan

            if delta < 0 or random.random() < math.exp(-delta / temp):
                current_solution = candidate_solution
                current_makespan = candidate_makespan
                stagnation_count = 0

                if current_makespan < best_makespan:
                    best_solution = current_solution[:]
                    best_makespan = current_makespan
            else:
                stagnation_count += 1

            # Reheat if stagnation
            if stagnation_count > max_stagnation:
                temp = self.initial_temp / 2  # partial reheating
                stagnation_count = 0

            temp *= self.cooling_rate
            iter_count += 1

        return best_solution, best_makespan

def main():
    if len(sys.argv) < 5:
        print("Usage: python recuit.py <instance_file> <max_iter> <initial_temp> <cooling_rate>")
        sys.exit(1)

    instance_file = sys.argv[1]
    max_iter = sys.argv[2]
    initial_temp = sys.argv[3]
    cooling_rate = sys.argv[4]

    start_time = time.time()
    recuit = Recuit(instance_file, max_iter, initial_temp, cooling_rate)
    solution, cmax = recuit.run()

    exec_time = time.time() - start_time
    rdp = round(((cmax - recuit.upper_bound) / recuit.upper_bound) * 100, 2) if recuit.upper_bound else 0

    result = {
        "sequence": solution,
        "makespan": int(cmax),
        "rdp": rdp,
        "execution_time": exec_time,
        "gantt_data": recuit.get_gantt_data(solution)
    }

    print(json.dumps(result))

if __name__ == "__main__":
    main()
