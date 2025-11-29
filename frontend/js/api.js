// js/api.js
class LoadBalancerAPI {
  constructor(baseURL = 'http://127.0.0.1:5000') {
    this.baseURL = baseURL.replace(/\/+$/, '');
  }

  async request(path, options = {}) {
    const url = path.startsWith('/') ? `${this.baseURL}${path}` : `${this.baseURL}/${path}`;
    try {
      const res = await fetch(url, {
        headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
        ...options
      });
      if (!res.ok) {
        const txt = await res.text().catch(()=>'');
        throw new Error(`HTTP ${res.status} ${res.statusText} ${txt}`);
      }
      const ct = res.headers.get('content-type') || '';
      if (ct.includes('application/json')) return await res.json();
      const txt = await res.text();
      try { return JSON.parse(txt); } catch { return txt; }
    } catch (err) {
      console.error('API error', err);
      throw err;
    }
  }

  getStatus(){ return this.request('/status'); }
  runTest(){ return this.request('/test'); }
  predictWorkload(metrics){ return this.request('/predict', { method:'POST', body: JSON.stringify({metrics}) }); }
  balanceLoad(requests){ return this.request('/balance', { method:'POST', body: JSON.stringify({requests}) }); }
  healthCheck(){ return this.request('/health'); }
}

const api = new LoadBalancerAPI('http://127.0.0.1:5000');
window.api = api;
