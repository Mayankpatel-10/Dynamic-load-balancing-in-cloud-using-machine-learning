# Dynamic Load Balancer Backend (ML)

## Setup (recommended)
1. Create venv:
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate      # Windows

2. Install dependencies:
   pip install -r requirements.txt

3. Prepare data:
   - Put your CSV with columns at least:
     timestamp, cpu_usage, memory_usage, network_in, network_out, request_count, response_time
   - Update config/config.yaml `data.file_path` to point to your CSV.

4. Train model:
   python train_model.py

   This saves models to `models/saved_models/` and scalers to `models/saved_models/scalers.joblib`.

5. Run server:
   python deploy.py
   Server will be available at http://127.0.0.1:5000

## API
- GET /health
- GET /status
- GET /test
- POST /predict  -> JSON: {"metrics": {...}}
- POST /balance  -> JSON: {"requests": [{"id": "...", "workload": 12.3}, ...]}

## Example curl
curl http://127.0.0.1:5000/health
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{"metrics": {"cpu_usage":0.6, "memory_usage":0.3, "network_in":100, "network_out":80, "request_count":50}}'
curl -X POST http://127.0.0.1:5000/balance -H "Content-Type: application/json" -d '{"requests":[{"id":"r1","workload":10},{"id":"r2","workload":20}]}'
