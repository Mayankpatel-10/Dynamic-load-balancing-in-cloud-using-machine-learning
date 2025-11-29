import numpy as np
from typing import List, Dict, Optional
import random
from datetime import datetime

class VirtualMachine:
    def __init__(self, vm_id: int, capacity: float = 100):
        self.vm_id = vm_id
        self.capacity = float(capacity)
        self.current_workload = 0.0
        self.utilization = 0.0
        self.assigned_requests: List[str] = []

    def assign_workload(self, workload: float, request_id: Optional[str]) -> bool:
        workload = float(workload)
        if self.current_workload + workload <= self.capacity:
            self.current_workload += workload
            if request_id is not None:
                self.assigned_requests.append(request_id)
            self.utilization = self.current_workload / self.capacity if self.capacity else 0.0
            return True
        return False

    def release_workload(self, workload: float, request_id: Optional[str] = None):
        self.current_workload = max(0.0, self.current_workload - float(workload))
        if request_id and request_id in self.assigned_requests:
            try:
                self.assigned_requests.remove(request_id)
            except ValueError:
                pass
        self.utilization = self.current_workload / self.capacity if self.capacity else 0.0

class DynamicLoadBalancer:
    def __init__(self, predictor, max_vms: int = 10, vm_capacity: float = 100):
        self.predictor = predictor
        self.max_vms = max_vms
        self.vm_capacity = float(vm_capacity)
        self.vms: List[VirtualMachine] = [VirtualMachine(i, self.vm_capacity) for i in range(3)]
        self._rr_index = 0

    def _create_prediction_features(self, current_metrics: Dict) -> Dict:
        cpu = float(current_metrics.get('cpu_usage', 0.0))
        mem = float(current_metrics.get('memory_usage', 0.0))
        net_in = float(current_metrics.get('network_in', 0.0))
        net_out = float(current_metrics.get('network_out', 0.0))
        req_count = float(current_metrics.get('request_count', 0.0))

        features = {
            'cpu_usage': cpu,
            'memory_usage': mem,
            'network_in': net_in,
            'network_out': net_out,
            'request_count': req_count,
            'resource_utilization': cpu * 0.4 + mem * 0.3,
            'workload_intensity': req_count * cpu,
            'network_pressure': (net_in + net_out) / 1000.0
        }
        for lag in range(1, 6):
            features[f'cpu_lag_{lag}'] = cpu
            features[f'memory_lag_{lag}'] = mem
            features[f'requests_lag_{lag}'] = req_count

        features['cpu_rolling_mean'] = cpu
        features['cpu_rolling_std'] = float(current_metrics.get('cpu_rolling_std', 0.0))
        features['requests_rolling_mean'] = req_count

        now = datetime.now()
        features['hour'] = now.hour
        features['day_of_week'] = now.weekday()
        features['is_weekend'] = 1 if now.weekday() in (5, 6) else 0

        features['cpu_change'] = float(current_metrics.get('cpu_change', 0.0))
        features['requests_change'] = float(current_metrics.get('requests_change', 0.0))
        return features

    def predict_workload(self, current_metrics: Dict) -> float:
        try:
            feature_names = [
                'cpu_usage', 'memory_usage', 'network_in', 'network_out', 'request_count',
                'resource_utilization', 'workload_intensity', 'network_pressure',
                'cpu_lag_1', 'cpu_lag_2', 'cpu_lag_3', 'cpu_lag_4', 'cpu_lag_5',
                'memory_lag_1', 'memory_lag_2', 'memory_lag_3', 'memory_lag_4', 'memory_lag_5',
                'requests_lag_1', 'requests_lag_2', 'requests_lag_3', 'requests_lag_4', 'requests_lag_5',
                'cpu_rolling_mean', 'cpu_rolling_std', 'requests_rolling_mean',
                'hour', 'day_of_week', 'is_weekend', 'cpu_change', 'requests_change'
            ]
            fd = self._create_prediction_features(current_metrics)
            arr = [fd.get(n, 0.0) for n in feature_names]
            import numpy as _np
            X = _np.array([arr])
            pred = self.predictor.predict(X)
            pred = _np.array(pred).reshape(-1)
            return float(max(0.0, pred[0])) if pred.size else 0.0
        except Exception:
            return max(0.0, self.calculate_workload_score(current_metrics))

    def calculate_workload_score(self, metrics: Dict) -> float:
        cpu = float(metrics.get('cpu_usage', 0.0))
        mem = float(metrics.get('memory_usage', 0.0))
        net_in = float(metrics.get('network_in', 0.0))
        net_out = float(metrics.get('network_out', 0.0))
        req_count = float(metrics.get('request_count', 0.0))

        cpu_weight = 0.4
        memory_weight = 0.3
        network_weight = 0.2
        requests_weight = 0.1

        score = (
            cpu * cpu_weight +
            mem * memory_weight +
            (net_in + net_out) / 2000.0 * network_weight +
            (req_count / max(1.0, req_count + 1.0)) * requests_weight
        )
        return max(0.0, score)

    def select_vm(self, workload: float, strategy: str = 'least_loaded') -> Optional[VirtualMachine]:
        available = [vm for vm in self.vms if vm.current_workload + float(workload) <= vm.capacity]
        if not available:
            return None
        if strategy == 'least_loaded':
            return min(available, key=lambda v: v.utilization)
        if strategy == 'round_robin':
            vm = available[self._rr_index % len(available)]
            self._rr_index += 1
            return vm
        if strategy == 'random':
            return random.choice(available)
        return min(available, key=lambda v: v.utilization)

    def scale_vms(self, predicted_workload: float, current_workload: float):
        total_capacity = len(self.vms) * self.vm_capacity
        required_capacity = max(predicted_workload, current_workload) * 1.2
        # scale up
        while required_capacity > total_capacity and len(self.vms) < self.max_vms:
            new_id = len(self.vms)
            self.vms.append(VirtualMachine(new_id, self.vm_capacity))
            total_capacity += self.vm_capacity
        # scale down
        while len(self.vms) > 2:
            avg_util = float(np.mean([v.utilization for v in self.vms])) if self.vms else 0.0
            if not (avg_util < 0.3 and required_capacity < total_capacity - self.vm_capacity):
                break
            self.vms.pop()
            total_capacity -= self.vm_capacity

    def balance_load(self, incoming_requests: List[Dict], strategy: str = 'least_loaded') -> Dict:
        results = {'assignments': [], 'failed_assignments': 0, 'avg_utilization': 0.0}
        current_metrics = self._aggregate_current_metrics()
        predicted = self.predict_workload(current_metrics)
        current_workload = sum(float(req.get('workload', 0.0)) for req in incoming_requests)
        self.scale_vms(predicted, current_workload)
        for req in incoming_requests:
            wl = float(req.get('workload', 0.0))
            rid = req.get('id', None)
            vm = self.select_vm(wl, strategy=strategy)
            if vm and vm.assign_workload(wl, rid):
                results['assignments'].append({'request_id': rid, 'vm_id': vm.vm_id, 'workload': wl})
            else:
                results['failed_assignments'] += 1
        results['avg_utilization'] = float(np.mean([v.utilization for v in self.vms])) if self.vms else 0.0
        return results

    def _aggregate_current_metrics(self) -> Dict:
        if not self.vms:
            return {'cpu_usage':0.0,'memory_usage':0.0,'network_in':0.0,'network_out':0.0,'request_count':0.0}
        cpu_mean = float(np.mean([v.utilization for v in self.vms]))
        mem_mean = float(np.mean([v.utilization * 0.8 for v in self.vms]))
        net_in = float(sum([v.current_workload * 10.0 for v in self.vms]))
        net_out = float(sum([v.current_workload * 8.0 for v in self.vms]))
        req_count = float(sum([len(v.assigned_requests) for v in self.vms]))
        return {'cpu_usage': cpu_mean, 'memory_usage': mem_mean, 'network_in': net_in, 'network_out': net_out, 'request_count': req_count}

    def get_status(self) -> Dict:
        total_workload = float(sum(v.current_workload for v in self.vms))
        avg_util = float(np.mean([v.utilization for v in self.vms])) if self.vms else 0.0
        return {
            'total_vms': len(self.vms),
            'total_capacity': len(self.vms) * self.vm_capacity,
            'total_workload': total_workload,
            'avg_utilization': avg_util,
            'vm_statuses': [
                {'vm_id': v.vm_id, 'workload': v.current_workload, 'utilization': v.utilization, 'assigned_requests': len(v.assigned_requests)}
                for v in self.vms
            ]
        }
