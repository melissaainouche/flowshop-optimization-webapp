import numpy as np
import random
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

class FlowshopGA:
    def __init__(self, instance_file, pop_size, max_generations, crossover_prob, mutation_prob, tournament_size, elite_size):
        self.processing_times, self.num_jobs, self.num_machines, self.lower_bound, self.upper_bound = load_taillard_instance(instance_file)
        self.pop_size = int(pop_size)
        self.max_generations = int(max_generations)
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob)
        self.tournament_size = int(tournament_size)
        self.elite_size = int(elite_size)
        self.population = []
        self.best_solution = None
        self.best_cmax = float('inf')
        self.history = []
        self.execution_time = 0

    def initialize_population(self):
        self.population = []
        for _ in range(self.pop_size):
            perm = list(range(self.num_jobs))
            random.shuffle(perm)
            self.population.append(perm)

    def evaluate(self, permutation):
        completion_times = np.zeros((self.num_jobs, self.num_machines))
        for i, job in enumerate(permutation):
            for m in range(self.num_machines):
                if i == 0 and m == 0:
                    completion_times[i][m] = self.processing_times[job][m]
                elif i == 0:
                    completion_times[i][m] = completion_times[i][m-1] + self.processing_times[job][m]
                elif m == 0:
                    completion_times[i][m] = completion_times[i-1][m] + self.processing_times[job][m]
                else:
                    completion_times[i][m] = max(completion_times[i-1][m], completion_times[i][m-1]) + self.processing_times[job][m]
        return completion_times[-1][-1]

    def get_gantt_data(self, permutation):
        gantt_data = []
        completion_times = np.zeros((self.num_jobs, self.num_machines))
        for i, job in enumerate(permutation):
            for m in range(self.num_machines):
                if i == 0 and m == 0:
                    start_time = 0
                elif i == 0:
                    start_time = completion_times[i][m-1]
                elif m == 0:
                    start_time = completion_times[i-1][m]
                else:
                    start_time = max(completion_times[i-1][m], completion_times[i][m-1])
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

    def tournament_selection(self):
        candidates = random.sample(self.population, self.tournament_size)
        return min(candidates, key=self.evaluate)

    def pmx_crossover(self, parent1, parent2):
        size = len(parent1)
        p1, p2 = sorted(random.sample(range(size), 2))
        child = [-1] * size
        child[p1:p2+1] = parent1[p1:p2+1]
        for i in range(p1, p2+1):
            if parent2[i] not in child:
                val = parent2[i]
                pos = i
                while child[pos] != -1:
                    pos = parent2.index(parent1[pos])
                child[pos] = val
        for i in range(size):
            if child[i] == -1:
                child[i] = parent2[i]
        return child

    def swap_mutation(self, permutation):
        p = permutation.copy()
        i, j = random.sample(range(len(p)), 2)
        p[i], p[j] = p[j], p[i]
        return p

    def evolve(self):
        new_population = []
        sorted_pop = sorted(self.population, key=self.evaluate)
        new_population.extend(sorted_pop[:self.elite_size])
        while len(new_population) < self.pop_size:
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()
            if random.random() < self.crossover_prob:
                child = self.pmx_crossover(parent1, parent2)
            else:
                child = parent1.copy()
            if random.random() < self.mutation_prob:
                child = self.swap_mutation(child)
            new_population.append(child)
        self.population = new_population

    def run(self):
        start_time = time.time()
        self.initialize_population()
        self.best_cmax = float('inf')
        self.history = []

        for _ in range(self.max_generations):
            self.evolve()
            current_best = min(self.population, key=self.evaluate)
            current_cmax = self.evaluate(current_best)
            self.history.append(current_cmax)
            if current_cmax < self.best_cmax:
                self.best_cmax = current_cmax
                self.best_solution = current_best

        self.execution_time = time.time() - start_time
        return self.get_results()

    def get_results(self):
        return {
            "sequence": self.best_solution,
            "makespan": self.best_cmax,
            "rdp": round(((self.best_cmax - self.lower_bound) / self.lower_bound) * 100, 2),
            "gantt_data": self.get_gantt_data(self.best_solution) if self.best_solution else [],
            "execution_time": round(self.execution_time, 4)
        }

def main():
    if len(sys.argv) != 8:
        print("Usage: python genetic.py <instance_file> <pop_size> <max_generations> <crossover_prob> <mutation_prob> <tournament_size> <elite_size>")
        sys.exit(1)

    instance_file = sys.argv[1]
    pop_size = sys.argv[2]
    max_generations = sys.argv[3]
    crossover_prob = sys.argv[4]
    mutation_prob = sys.argv[5]
    tournament_size = sys.argv[6]
    elite_size = sys.argv[7]

    ga = FlowshopGA(instance_file, pop_size, max_generations, crossover_prob, mutation_prob, tournament_size, elite_size)
    results = ga.run()
    print(json.dumps(results))

if __name__ == "__main__":
    main()
