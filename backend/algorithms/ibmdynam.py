"""
Iterative Beam Search dynamique ‑ version NEH + faisceau décroissant
Paramètres exposés : g_id (1‑4)  /  decay_factor (0.5‑0.95)
"""

import numpy as np
import heapq, time, json, sys, os

# ------------------------------------------------------------
# Charger une instance Taillard (retourne aussi l'UB)
# ------------------------------------------------------------
def load_taillard_instance(path, idx=0):
    with open(path, "r") as f:
        txt = f.read()

    parts = txt.split(
        "number of jobs, number of machines, initial seed, upper bound and lower bound :"
    )
    if parts[0].strip() == "":
        parts = parts[1:]

    if idx >= len(parts):
        raise ValueError("Instance index out of range")

    lines = parts[idx].strip().split("\n")
    meta = lines[0].split()
    n_jobs, n_mach, UB = int(meta[0]), int(meta[1]), int(meta[3])

    start = next(i for i, l in enumerate(lines) if "processing times" in l.lower())
    proc = [list(map(int, lines[start + 1 + m].split())) for m in range(n_mach)]
    if any(len(row) != n_jobs for row in proc):
        raise ValueError("Malformed instance")

    return np.array(proc).T, UB                # shape (n_jobs, n_mach)


# ------------------------------------------------------------
# Noeud de recherche
# ------------------------------------------------------------
class Node:
    def __init__(self, seq, rem, cost):
        self.seq, self.rem, self.cost = seq, rem, cost
    def is_complete(self, tot): return len(self.seq) == tot
    def __lt__(self, other):     return self.cost < other.cost


# ------------------------------------------------------------
# Iterative Beam Search
# ------------------------------------------------------------
class IterativeBeamSearch:
    def __init__(self, P, g_id=1, decay=0.8):
        self.P = P
        self.n_jobs, self.n_mach = P.shape
        self.time_limit = (self.n_jobs * self.n_mach * 45) / 1000
        self.g_id = int(g_id)
        self.decay = float(decay)

    # --- makespan exact
    def makespan(self, seq):
        c = np.zeros((len(seq), self.n_mach))
        for i, j in enumerate(seq):
            for m in range(self.n_mach):
                if i == 0 and m == 0:
                    c[i, m] = self.P[j, m]
                elif i == 0:
                    c[i, m] = c[i, m-1] + self.P[j, m]
                elif m == 0:
                    c[i, m] = c[i-1, m] + self.P[j, m]
                else:
                    c[i, m] = max(c[i-1, m], c[i, m-1]) + self.P[j, m]
        return c[-1, -1]

    # --- fonctions de guidage
    def _lb(self, seq):
        cmax = self.makespan(seq) if seq else 0
        rest = sum(self.P[j].sum() for j in range(self.n_jobs) if j not in seq)
        return cmax + rest / self.n_mach

    def _idle(self, seq):
        if not seq: return 0
        idle, c = 0, np.zeros((len(seq), self.n_mach))
        for i, j in enumerate(seq):
            for m in range(self.n_mach):
                if i == 0 and m == 0:
                    c[i, m] = self.P[j, m]
                elif i == 0:
                    c[i, m] = c[i, m-1] + self.P[j, m]
                elif m == 0:
                    c[i, m] = c[i-1, m] + self.P[j, m]
                else:
                    idle += max(0, c[i-1, m] - c[i, m-1])
                    c[i, m] = max(c[i-1, m], c[i, m-1]) + self.P[j, m]
        return idle

    def _w_idle(self, seq):
        if not seq: return 0
        w = np.linspace(1.0, 2.0, self.n_mach)
        idle, c = 0, np.zeros((len(seq), self.n_mach))
        for i, j in enumerate(seq):
            for m in range(self.n_mach):
                if i == 0 and m == 0:
                    c[i, m] = self.P[j, m]
                elif i == 0:
                    c[i, m] = c[i, m-1] + self.P[j, m]
                elif m == 0:
                    c[i, m] = c[i-1, m] + self.P[j, m]
                else:
                    gap = max(0, c[i-1, m] - c[i, m-1])
                    idle += w[m] * gap
                    c[i, m] = max(c[i-1, m], c[i, m-1]) + self.P[j, m]
        return idle

    def _guide(self, seq):
        if self.g_id == 1:
            return self._lb(seq)
        if self.g_id == 2:
            return self._idle(seq)
        if self.g_id == 3:
            a = len(seq) / self.n_jobs
            return a * self._lb(seq) + (1 - a) * self._idle(seq)
        if self.g_id == 4:
            return self._w_idle(seq)
        raise ValueError("g_id out of range")

    # --- NEH initial
    def neh_initial_solution(self):
        tot = self.P.sum(axis=1)
        order = np.argsort(-tot)
        seq = [order[0]]
        for j in order[1:]:
            best, best_cost = None, float("inf")
            for pos in range(len(seq) + 1):
                cand = seq[:pos] + [j] + seq[pos:]
                cost = self.makespan(cand)
                if cost < best_cost:
                    best, best_cost = cand, cost
            seq = best
        return seq

    # --- enfants
    def _kids(self, node):
        return [Node(node.seq + [j],
                     [r for r in node.rem if r != j],
                     self._guide(node.seq + [j]))
                for j in node.rem]

    # --- faisceau dynamique
    def _beam(self, D_max):
        root = Node([], list(range(self.n_jobs)), self._guide([]))
        front, best_seq, best = [root], None, float("inf")
        level = 0
        while front:
            nxt = [kid for n in front for kid in self._kids(n)]
            if not nxt: break
            D_lvl = max(1, int(D_max * (self.decay ** level)))
            front = heapq.nsmallest(D_lvl, nxt)
            for n in front:
                if n.is_complete(self.n_jobs):
                    c = self.makespan(n.seq)
                    if c < best:
                        best_seq, best = n.seq, c
            level += 1
        return best_seq, best

    # --- boucle principale
    def run(self):
        t0, D = time.time(), 1
        best_seq = self.neh_initial_solution()
        best = self.makespan(best_seq)
        while time.time() - t0 < self.time_limit:
            seq, c = self._beam(D)
            if c < best:
                best_seq, best = seq, c
            D *= 2
        return best_seq, best

    # --- Gantt pour frontend
    def gantt(self, seq):
        data, comp = [], np.zeros((self.n_jobs, self.n_mach))
        for i, j in enumerate(seq):
            for m in range(self.n_mach):
                if i == 0 and m == 0:
                    s = 0
                elif i == 0:
                    s = comp[i, m-1]
                elif m == 0:
                    s = comp[i-1, m]
                else:
                    s = max(comp[i-1, m], comp[i, m-1])
                d = self.P[j, m]
                comp[i, m] = s + d
                data.append({"job": int(j), "machine": int(m),
                             "start": int(s), "duration": int(d), "end": int(s+d)})
        return data


# ------------------------------------------------------------
# MAIN – appelé par Flask (ou en ligne de commande)
# ------------------------------------------------------------
def main():
    if len(sys.argv) < 4:
        print("Usage: python ibmdynam.py <instance_name> <g_id> <decay_factor>")
        sys.exit(1)

    instance_name = sys.argv[1]
    g_id          = sys.argv[2]    # 1‑4
    decay_factor  = sys.argv[3]    # 0.5‑0.95

    instance_path = os.path.join("instances", instance_name)
    P, UB = load_taillard_instance(instance_path)

    t0 = time.time()
    ibs = IterativeBeamSearch(P, g_id, decay_factor)
    seq, cmax = ibs.run()
    exec_time = round(time.time() - t0, 2)

    result = {
        "sequence": [int(j) for j in seq],
        "makespan": int(cmax),
        "rdp": round((cmax - UB) / UB * 100, 2),
        "gantt_data": ibs.gantt(seq),
        "execution_time": exec_time
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__": 
    main()