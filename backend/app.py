# backend/app.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os, subprocess, json, tempfile, sys, traceback, logging

app = Flask(__name__, static_folder='../frontend')
CORS(app)

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
INSTANCES_DIR  = os.path.join(BASE_DIR, '..', 'instances')
ALGORITHMS_DIR = os.path.join(BASE_DIR, 'algorithms')

logging.basicConfig(level=logging.DEBUG)

# ------------------------------------------------------------
# -------------------  ROUTES STATIQUES  ---------------------
# ------------------------------------------------------------
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(app.static_folder, path)

# ------------------------------------------------------------
# -------------------  /api/optimize  ------------------------
# ------------------------------------------------------------
@app.route('/api/optimize', methods=['POST'])
def optimize():
    try:
        data = request.json or {}
        logging.debug(f"[OPTIMIZE] payload = {data}")

        algorithm     = data.get('algorithm')
        instance_name = data.get('instance')
        instance_path = os.path.join(INSTANCES_DIR, instance_name)

        if not algorithm or not instance_name:
            return jsonify({'error': 'algorithm et instance obligatoires'}), 400
        if not os.path.exists(instance_path):
            return jsonify({'error': f'Instance {instance_name} introuvable'}), 404

        cmd = []

        # Choix de l’algorithme
        if algorithm == 'genetic':
            ga_script = os.path.join(ALGORITHMS_DIR, 'genetic.py')
            cmd = [
                sys.executable, ga_script, instance_path,
                str(data.get('pop_size', 100)),
                str(data.get('generations', 100)),
                str(data.get('crossover_prob', 0.8)),
                str(data.get('mutation_prob', 0.2)),
                str(data.get('tournament_size', 5)),
                str(data.get('elite_size', 10))
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                print("[STDOUT]", result.stdout)
                print("[STDERR]", result.stderr)
                return jsonify({"output": result.stdout})
            except subprocess.CalledProcessError as e:
                print("[ERROR] Subprocess failed!")
                print("Command:", e.cmd)
                print("Return code:", e.returncode)
                print("Output:", e.output)
                print("Error output:", e.stderr)
                return jsonify({"error": "Subprocess failed", "details": e.stderr}), 500
            except Exception as e:
                print("[EXCEPTION] Unhandled error:")
                traceback.print_exc()
                return jsonify({"error": str(e)}), 500

        elif algorithm == 'recuit':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'recuit.py'), instance_path,
                str(data.get('initial_temperature', 1000)),
                str(data.get('cooling_rate', 0.95)),
                str(data.get('max_iterations', 1000))
            ]

        elif algorithm == 'branch_bound':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'branchBound.py'), instance_path]

        elif algorithm == 'neh':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'NEH.py'), instance_path]
        elif algorithm == 'ibm':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'ibm.py'), instance_path]

        elif algorithm == 'cds':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'cds.py'), instance_path]

        elif algorithm == 'Gupta':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'gupta.py'), instance_path]

        elif algorithm == 'greedy_neh':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'GreedyNEH.py'), instance_path]

        elif algorithm == 'palmer':
            cmd = [sys.executable, os.path.join(ALGORITHMS_DIR, 'palmer.py'), instance_path]

        elif algorithm == 'aco':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'aco.py'), instance_path,
                str(data.get('n_ants',   20)),
                str(data.get('alpha',    1.0)),
                str(data.get('beta',     2.0)),
                str(data.get('rho',      0.5)),
                str(data.get('q0',       0.9)),
                str(data.get('max_iter', 100))
            ]

        elif algorithm == 'tabou':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'tabou.py'), instance_path,
                str(data.get('tabu_tenure',     5)),
                str(data.get('max_iter',       100)),
                str(data.get('max_no_improve', 50))
            ]

        elif algorithm == 'hillclimbing':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'hillclimbing.py'), instance_path,
                str(data.get('max_iter', 1000)),
                str(data.get('neighborhood_size', 20))
            ]
        elif algorithm == 'ibmdynam':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'ibmdynam.py'),
                instance_path,
                str(data.get('g_id', 1)),
                str(data.get('decay_factor', 0.8)),
                # str(data.get('neh_percent', 30))  # Optionnel : décommenter si nécessaire
            ]

        elif algorithm == 'vns':
            cmd = [
                sys.executable, os.path.join(ALGORITHMS_DIR, 'vns.py'),
                instance_path,
                str(data.get('max_iter', 1000)),
                str(data.get('k_max', 3))
            ]

        else:
            return jsonify({'error': f'Algorithme « {algorithm} » non géré'}), 400

        logging.debug(f"[OPTIMIZE] running : {' '.join(cmd)}")

        # ---------- exécution du sous‑processus ----------
        with tempfile.NamedTemporaryFile(mode='w+', delete=False) as tmp:
            proc = subprocess.Popen(cmd, stdout=tmp, stderr=subprocess.PIPE)
            _, stderr = proc.communicate()

            if proc.returncode != 0:
                return jsonify({'error': stderr.decode(errors='replace')}), 500

            tmp.seek(0)
            try:
                result = json.load(tmp)
            except json.JSONDecodeError:
                tmp.seek(0)
                return jsonify({'error': f'Le script a renvoyé : {tmp.read()}'}), 500

        os.unlink(tmp.name)
        return jsonify(result)

    except Exception:
        logging.error("Unexpected error", exc_info=True)
        return jsonify({'error': 'Erreur interne'}), 500

# ------------------------------------------------------------
# -------------------  /api/instances  -----------------------
# ------------------------------------------------------------
@app.route('/api/instances', methods=['GET'])
def list_instances():
    try:
        files = [f for f in os.listdir(INSTANCES_DIR) if not f.startswith('.')]
        return jsonify({'instances': files})
    except Exception as e:
        logging.error(e, exc_info=True)
        return jsonify({'error': str(e)}), 500

# ------------------------------------------------------------
# -------------------  /api/algorithms  ----------------------
# ------------------------------------------------------------
@app.route('/api/algorithms', methods=['GET'])
def list_algorithms():
    algorithms = [
        'genetic', 'recuit', 'branch_bound', 'neh', 'cds', 'Gupta',
        'greedy_neh', 'palmer', 'aco', 'tabou', 'hillclimbing',
        'ibm', 'ibmdynam', 'vns'
    ]
    return jsonify({'algorithms': algorithms})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

