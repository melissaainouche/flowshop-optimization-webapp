import numpy as np
import json
import sys
import time
import random


def load_taillard_instance(filename):
    with open(filename, "r") as f:
        lines = f.readlines()

    parts = list(map(int, lines[1].strip().split()))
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


class TabuSearch:
    def __init__(self, instance_file, tabu_tenure, max_iter, max_no_improve=None):
        self.processing_times, self.num_jobs, self.num_machines, self.lower_bound, self.upper_bound = load_taillard_instance(instance_file)
        self.tabu_tenure = int(tabu_tenure)
        self.max_iter = int(max_iter)
        self.max_no_improve = int(max_no_improve) if max_no_improve else None

    def calculate_makespan(self, sequence):
        completion = np.zeros((len(sequence), self.num_machines))
        for i, job in enumerate(sequence):
            for m in range(self.num_machines):
                prev_job = completion[i - 1][m] if i > 0 else 0
                prev_machine = completion[i][m - 1] if m > 0 else 0
                completion[i][m] = max(prev_job, prev_machine) + self.processing_times[job][m]
        return completion[-1][-1], completion

    def get_gantt_data(self, sequence):
        gantt = []
        completion = np.zeros((len(sequence), self.num_machines))
        for i, job in enumerate(sequence):
            for m in range(self.num_machines):
                start = max(
                    completion[i - 1][m] if i > 0 else 0,
                    completion[i][m - 1] if m > 0 else 0
                )
                duration = self.processing_times[job][m]
                completion[i][m] = start + duration
                gantt.append({
                    "job": int(job),
                    "machine": int(m),
                    "start": int(start),
                    "duration": int(duration),
                    "end": int(start + duration)
                })
        return gantt

    def get_neighbors(self, sequence):
        neighbors = []
        for i in range(len(sequence)):
            for j in range(i + 1, len(sequence)):
                neighbor = sequence[:]
                neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                move = tuple(sorted((sequence[i], sequence[j])))
                neighbors.append((neighbor, move))
        return neighbors

    def run(self):
        current_solution = list(range(self.num_jobs))
        random.shuffle(current_solution)
        current_makespan, _ = self.calculate_makespan(current_solution)

        best_solution = current_solution[:]
        best_makespan = current_makespan

        tabu_list = []
        no_improve_counter = 0
        iter_count = 0

        while iter_count < self.max_iter:
            neighbors = self.get_neighbors(current_solution)
            neighbors = sorted(neighbors, key=lambda x: self.calculate_makespan(x[0])[0])

            move_accepted = False
            for neighbor, move in neighbors:
                neighbor_makespan, _ = self.calculate_makespan(neighbor)
                if move not in tabu_list or neighbor_makespan < best_makespan:
                    current_solution = neighbor
                    current_makespan = neighbor_makespan
                    move_accepted = True

                    if current_makespan < best_makespan:
                        best_solution = current_solution[:]
                        best_makespan = current_makespan
                        no_improve_counter = 0
                    else:
                        no_improve_counter += 1

                    tabu_list.append(move)
                    if len(tabu_list) > self.tabu_tenure:
                        tabu_list.pop(0)
                    break

            if not move_accepted:
                break

            if self.max_no_improve and no_improve_counter >= self.max_no_improve:
                break

            iter_count += 1

        return best_solution, best_makespan


def main():
    if len(sys.argv) < 4:
        print("Usage: python tabou.py <instance_file> <tabu_tenure> <max_iter> [<max_no_improve>]")
        sys.exit(1)

    instance_file = sys.argv[1]
    tabu_tenure = sys.argv[2]
    max_iter = sys.argv[3]
    max_no_improve = sys.argv[4] if len(sys.argv) > 4 else None

    start_time = time.time()

    ts = TabuSearch(instance_file, tabu_tenure, max_iter, max_no_improve)
    solution, cmax = ts.run()

    exec_time = time.time() - start_time
    rdp = round(((cmax - ts.upper_bound) / ts.upper_bound) * 100, 2) if ts.upper_bound else 0

    result = {
        "sequence": solution,
        "makespan": int(cmax),
        "rdp": rdp,
        "execution_time": exec_time,
        "gantt_data": ts.get_gantt_data(solution)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
