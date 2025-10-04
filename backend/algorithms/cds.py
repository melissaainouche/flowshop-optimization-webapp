import numpy as np
import sys
import json
import time

def load_taillard_instance(filename):
    """Charge une instance Taillard depuis un fichier"""
    with open(filename, "r") as f:
        lines = f.readlines()

    # Parse header
    num_jobs, num_machines, _, upper_bound, lower_bound = map(int, lines[1].split())

    # Find processing times section
    for idx, line in enumerate(lines):
        if "processing times" in line.lower():
            processing_start_idx = idx + 1
            break

    # Parse processing times (machines x jobs format dans Taillard)
    processing_lines = lines[processing_start_idx:processing_start_idx + num_machines]
    processing_times = np.array([list(map(int, line.strip().split())) for line in processing_lines]).T

    return processing_times, num_jobs, num_machines, lower_bound, upper_bound

def evaluate_sequence(sequence, processing_times):
    """Évalue le makespan d'une séquence donnée"""
    num_jobs = len(sequence)
    num_machines = processing_times.shape[1]
    completion_times = np.zeros((num_jobs, num_machines))

    # Premier job sur première machine
    completion_times[0][0] = processing_times[sequence[0]][0]
    
    # Premier job sur autres machines
    for j in range(1, num_machines):
        completion_times[0][j] = completion_times[0][j-1] + processing_times[sequence[0]][j]
    
    # Autres jobs sur première machine
    for i in range(1, num_jobs):
        completion_times[i][0] = completion_times[i-1][0] + processing_times[sequence[i]][0]
    
    # Autres jobs sur autres machines
    for i in range(1, num_jobs):
        for j in range(1, num_machines):
            completion_times[i][j] = max(completion_times[i-1][j], completion_times[i][j-1]) + processing_times[sequence[i]][j]

    return completion_times[-1][-1], completion_times

def get_gantt_data(sequence, processing_times):
    """Génère les données pour le diagramme de Gantt"""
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

def johnson_method(processing_times):
    """Implémente l'algorithme de Johnson pour 2 machines"""
    jobs = list(range(processing_times.shape[0]))
    
    # Séparer les jobs selon la règle de Johnson
    S1 = []  # Jobs où temps_machine1 <= temps_machine2
    S2 = []  # Jobs où temps_machine1 > temps_machine2
    
    job_data = []
    for job in jobs:
        t1 = processing_times[job, 0]
        t2 = processing_times[job, 1]
        if t1 <= t2:
            job_data.append((t1, job, True))  # True = va dans S1
        else:
            job_data.append((t2, job, False))  # False = va dans S2
    
    # Trier par temps croissant
    job_data.sort(key=lambda x: x[0])
    
    # Construire les séquences
    for time_val, job, goes_to_s1 in job_data:
        if goes_to_s1:
            S1.append(job)
        else:
            S2.insert(0, job)  # Insérer au début pour l'ordre décroissant
    
    return S1 + S2

def CDS_heuristic(processing_times):
    """Implémente l'heuristique CDS (Campbell, Dudek, Smith)"""
    jobs, machines = processing_times.shape
    best_makespan = float('inf')
    best_sequence = list(range(jobs))
    
    # Tester toutes les phases k de 1 à machines-1
    for k in range(1, machines):
        # Créer le problème à 2 machines artificielles
        artificial_times = np.zeros((jobs, 2))
        
        # Machine artificielle 1: somme des k premières machines réelles
        artificial_times[:, 0] = np.sum(processing_times[:, :k], axis=1)
        
        # Machine artificielle 2: somme des k dernières machines réelles
        artificial_times[:, 1] = np.sum(processing_times[:, -k:], axis=1)
        
        # Appliquer Johnson sur le problème artificiel
        sequence = johnson_method(artificial_times)
        
        # Évaluer la séquence sur le problème original
        makespan, _ = evaluate_sequence(sequence, processing_times)
        
        # Garder la meilleure solution
        if makespan < best_makespan:
            best_makespan = makespan
            best_sequence = sequence
    
    return best_sequence, best_makespan

def NEH_heuristic(processing_times):
    """Implémente l'heuristique NEH comme méthode alternative"""
    jobs, machines = processing_times.shape
    
    # Calculer la somme des temps de traitement pour chaque job
    job_totals = [(np.sum(processing_times[i, :]), i) for i in range(jobs)]
    
    # Trier par somme décroissante
    job_totals.sort(reverse=True)
    
    # Construire la séquence progressivement
    sequence = [job_totals[0][1]]
    
    for k in range(1, jobs):
        job_to_insert = job_totals[k][1]
        best_position = 0
        best_makespan = float('inf')
        
        # Tester toutes les positions d'insertion
        for pos in range(len(sequence) + 1):
            test_sequence = sequence[:pos] + [job_to_insert] + sequence[pos:]
            makespan, _ = evaluate_sequence(test_sequence, processing_times)
            
            if makespan < best_makespan:
                best_makespan = makespan
                best_position = pos
        
        # Insérer à la meilleure position
        sequence.insert(best_position, job_to_insert)
    
    return sequence, best_makespan

def hybrid_heuristic(processing_times):
    """Combine CDS et NEH pour obtenir la meilleure solution"""
    # Essayer CDS
    cds_sequence, cds_makespan = CDS_heuristic(processing_times)
    
    # Essayer NEH
    neh_sequence, neh_makespan = NEH_heuristic(processing_times)
    
    # Retourner la meilleure solution
    if cds_makespan <= neh_makespan:
        return cds_sequence, cds_makespan, "CDS"
    else:
        return neh_sequence, neh_makespan, "NEH"

def local_search_improvement(sequence, processing_times, max_iterations=100):
    """Améliore une solution avec une recherche locale simple (2-opt)"""
    current_sequence = sequence.copy()
    current_makespan, _ = evaluate_sequence(current_sequence, processing_times)
    improved = True
    iterations = 0
    
    while improved and iterations < max_iterations:
        improved = False
        iterations += 1
        
        # Essayer tous les échanges 2-opt
        for i in range(len(current_sequence)):
            for j in range(i + 1, len(current_sequence)):
                # Créer nouvelle séquence avec échange
                new_sequence = current_sequence.copy()
                new_sequence[i], new_sequence[j] = new_sequence[j], new_sequence[i]
                
                # Évaluer
                new_makespan, _ = evaluate_sequence(new_sequence, processing_times)
                
                # Si amélioration, accepter
                if new_makespan < current_makespan:
                    current_sequence = new_sequence
                    current_makespan = new_makespan
                    improved = True
                    break
            
            if improved:
                break
    
    return current_sequence, current_makespan

def main(instance_path):
    start_time = time.time()
    
    # Charger l'instance
    processing_times, num_jobs, num_machines, lower_bound, upper_bound = load_taillard_instance(instance_path)
    
    # Utiliser l'heuristique hybride
    best_sequence, makespan, method_used = hybrid_heuristic(processing_times)
    
    # Améliorer avec recherche locale
    improved_sequence, improved_makespan = local_search_improvement(best_sequence, processing_times)
    
    execution_time = time.time() - start_time
    
    # Calculer RDP (Relative Deviation Percentage) par rapport à la borne inférieure
    rdp = ((improved_makespan - upper_bound) / upper_bound) * 100
    
    # Générer données Gantt
    gantt_data = get_gantt_data(improved_sequence, processing_times)
    
    # Préparer le résultat
    result = {
        "algorithm": f"Hybrid ({method_used}) + Local Search",
        "sequence": [int(job) for job in improved_sequence],
        "makespan": float(improved_makespan),
        "original_makespan": float(makespan),
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "rdp": round(rdp, 2),
        "improvement": round(((makespan - improved_makespan) / makespan) * 100, 2),
        "gantt_data": gantt_data,
        "execution_time": round(execution_time, 4),
        "num_jobs": num_jobs,
        "num_machines": num_machines
    }
    
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python improved_CDS.py <instance_file>")
        sys.exit(1)
    
    instance_path = sys.argv[1]
    main(instance_path)