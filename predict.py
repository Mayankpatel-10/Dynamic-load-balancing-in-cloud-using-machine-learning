import numpy as np
from src.load_balancer import DynamicLoadBalancer

class SimplePredictor:
    def predict(self, features):
        import numpy as _np
        arr = _np.array(features).reshape(1, -1)
        basic = arr[0, :5]
        weights = _np.array([0.4, 0.3, 0.1, 0.1, 0.1])
        return _np.array([_np.dot(basic, weights) * 200])

def main():
    predictor = SimplePredictor()
    lb = DynamicLoadBalancer(predictor, max_vms=8, vm_capacity=100)
    incoming = [{'id': f'req_{i}', 'workload': float(np.random.uniform(5,25))} for i in range(20)]
    res = lb.balance_load(incoming)
    print("Results:", res)
    print("Status:", lb.get_status())

if __name__ == "__main__":
    main()
