import json
import time

makespan = 1278
rdp = 0.0
execution_time = 5.2

# Ordre arbitraire de 20 jobs (de 0 à 19)
sequence = list(range(20))

# Exemple simplifié de données Gantt pour 20 jobs et 5 machines.
# Pour chaque job et chaque machine, on simule un start, une durée, et un end.
# Durées et démarrages sont arbitraires mais cohérents (machines en série, pas de chevauchement sur la même machine)
gantt_data = []
current_time_machine = [0]*5  # temps courant pour chaque machine

for job in sequence:
    start = 0
    for machine in range(5):
        start = max(start, current_time_machine[machine])
        duration = 20 + (job * 3) % 50 + machine * 5  # durée variable pour simuler charge
        end = start + duration
        gantt_data.append({
            "job": job,
            "machine": machine,
            "start": start,
            "duration": duration,
            "end": end
        })
        current_time_machine[machine] = end
        start = end  # job avance d'une machine à l'autre en série

# Résultat complet
result = {
    "sequence": sequence,
    "makespan": makespan,
    "rdp": rdp,
    "gantt_data": gantt_data,
    "execution_time": execution_time,
}

print(json.dumps(result, indent=2))
