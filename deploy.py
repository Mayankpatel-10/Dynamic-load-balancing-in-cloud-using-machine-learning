from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime
import joblib
import numpy as np
import os

from src.load_balancer import DynamicLoadBalancer
from src.models import WorkloadPredictor

# Simple predictor fallback
class SimplePredictor:
    def predict(self, features):
        import numpy as _np
        arr = _np.array(features).reshape(1, -1)
        basic = arr[0, :5]
        weights = _np.array([0.4, 0.3, 0.1, 0.1, 0.1])
        return _np.array([_np.dot(basic, weights) * 200])

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_balancer = None
predictor = None

def initialize_balancer():
    global load_balancer, predictor
    if load_balancer is not None:
        return
    cfg_path = 'config/config.yaml'
    model_base = 'models/saved_models/workload_predictor'
    model_type = 'ensemble'
    if os.path.exists(cfg_path):
        import yaml
        with open(cfg_path,'r') as f:
            cfg = yaml.safe_load(f)
            model_base = cfg.get('model',{}).get('saved_model_basepath', model_base)
            model_type = cfg.get('model',{}).get('type','ensemble')
    predictor = WorkloadPredictor(model_type=model_type)
    loaded = predictor.load_model(model_base, model_type)
    if not loaded:
        logger.warning("No trained model loaded, using SimplePredictor fallback")
        predictor = SimplePredictor()
    load_balancer = DynamicLoadBalancer(predictor, max_vms=10, vm_capacity=100)
    logger.info("Load balancer initialized")

def ensure_balancer():
    if load_balancer is None:
        initialize_balancer()

@app.route('/')
def home():
    return jsonify({
        'message': 'Dynamic Load Balancer API',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status':'healthy','timestamp': datetime.now().isoformat()})

@app.route('/status', methods=['GET'])
def status():
    ensure_balancer()
    try:
        return jsonify({'status':'success','system_status': load_balancer.get_status()})
    except Exception as e:
        return jsonify({'status':'error','message': str(e)}), 500

@app.route('/test', methods=['GET'])
def test_simulation():
    ensure_balancer()
    try:
        incoming = [{'id': f'req_{i}', 'workload': float(np.random.uniform(5,35))} for i in range(25)]
        results = load_balancer.balance_load(incoming)
        return jsonify({'status':'success','test_results': results, 'system_status': load_balancer.get_status()})
    except Exception as e:
        return jsonify({'status':'error','message': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    ensure_balancer()
    data = request.get_json(force=True)
    metrics = data.get('metrics') if data else None
    if not metrics:
        return jsonify({'status':'error','message':'Missing metrics payload'}), 400
    try:
        pred = load_balancer.predict_workload(metrics)
        score = load_balancer.calculate_workload_score(metrics)
        return jsonify({'status':'success','predicted_workload': float(pred), 'workload_score': float(score)})
    except Exception as e:
        return jsonify({'status':'error','message': str(e)}), 500

@app.route('/balance', methods=['POST'])
def balance():
    ensure_balancer()
    data = request.get_json(force=True)
    reqs = data.get('requests') if data else None
    if not isinstance(reqs, list):
        return jsonify({'status':'error','message':'Missing requests array'}), 400
    try:
        results = load_balancer.balance_load(reqs)
        status = load_balancer.get_status()
        return jsonify({'status':'success','results': results, 'system_status': status})
    except Exception as e:
        return jsonify({'status':'error','message': str(e)}), 500

if __name__ == "__main__":
    initialize_balancer()
    app.run(host='127.0.0.1', port=5000, debug=True)
