// js/app.js
(function(){
  const api = window.api;
  const charts = window.chartManager;
  let autoRefresh = null;

  function $(id){ return document.getElementById(id); }
  function toast(msg, kind='info'){
    const t = $('toast');
    if(!t) return;
    const el = document.createElement('div');
    el.className = 'toast-item';
    el.style.background = kind==='error' ? '#ef4444' : kind==='success' ? '#10b981' : '#0f1724';
    el.style.color = '#fff';
    el.style.padding = '10px 14px';
    el.style.borderRadius = '8px';
    el.style.marginTop = '8px';
    el.style.boxShadow = '0 6px 20px rgba(0,0,0,0.25)';
    el.textContent = msg;
    t.appendChild(el);
    setTimeout(()=> el.remove(), 3500);
  }

  function setLoading(on){
    const btn = $('runSimulation');
    if(!btn) return;
    btn.disabled = !!on;
    if(on) btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running...';
    else btn.innerHTML = '<i class="fas fa-play"></i> Run Simulation';
  }

  async function fetchStatus(){
    try {
      const res = await api.getStatus();
      if(res && res.system_status){
        renderStatus(res.system_status);
      } else {
        toast('Unexpected /status response','error');
      }
    } catch (err) {
      console.error(err);
      toast('Cannot reach backend. Is server running?', 'error');
    }
  }

  function renderStatus(s){
    $('totalVms').textContent = s.total_vms ?? 0;
    $('totalCapacity').textContent = (s.total_vms * 100) ?? 0;
    $('avgUtilization').textContent = ((s.avg_utilization ?? 0) * 100).toFixed(1) + '%';
    $('totalRequests').textContent = Math.round(s.total_workload ?? 0);
    $('predictedLoad').textContent = Math.round(s.predicted_workload ?? 0);
    $('lastUpdated').textContent = new Date().toLocaleTimeString();

    // VM cards
    const container = $('vmContainer');
    if(!container) return;
    container.innerHTML = '';
    const vms = s.vm_statuses || [];
    if(!vms.length){
      container.innerHTML = '<div class="muted">No VMs available — run simulation</div>';
    }
    vms.forEach(vm => {
      const div = document.createElement('div');
      div.className = 'vm-card';
      const utilPerc = Math.round((vm.utilization ?? 0) * 100);
      div.innerHTML = `
        <div class="title">VM ${vm.vm_id}</div>
        <div class="muted" style="font-size:13px;margin-top:6px">Assigned: ${vm.assigned_requests ?? 0}</div>
        <div class="util-bar" style="margin-top:10px"><div class="util-fill" style="width:${utilPerc}%;"></div></div>
        <div style="margin-top:8px;font-size:13px;color:var(--muted)">Workload: ${(vm.workload || 0).toFixed(1)}</div>
      `;
      container.appendChild(div);
    });

    // charts
    charts.pushUtil(((s.avg_utilization ?? 0) * 100));
    charts.updateWork(s.assigned_requests_total ?? (s.total_workload ?? 0), s.failed_assignments ?? 0, s.pending_requests ?? 0);
  }

  async function runSimulation(){
    setLoading(true);
    try {
      const res = await api.runTest();
      if(res && res.test_results){
        renderStatus(res.test_results.system_status || res.system_status || {});
        toast('Simulation finished','success');
      } else {
        toast('Simulation returned unexpected response','error');
      }
    } catch (err){
      console.error(err);
      toast('Simulation failed: ' + (err.message || err), 'error');
    } finally {
      setLoading(false);
    }
  }

  async function predictNow(){
    try {
      const metrics = { cpu_usage: 0.5, memory_usage: 0.3, network_in: 120, network_out: 80, request_count: 50 };
      const res = await api.predictWorkload(metrics);
      if(res && res.predicted_workload !== undefined){
        $('predictedLoad').textContent = Math.round(res.predicted_workload);
        toast('Predicted: ' + Math.round(res.predicted_workload), 'success');
      } else {
        toast('Prediction failed','error');
      }
    } catch (err){
      console.error(err);
      toast('Prediction error','error');
    }
  }

  async function doBalanceDemo(){
    try {
      const requests = [];
      for(let i=0;i<8;i++) requests.push({ id:`req_${Date.now()}_${i}`, workload: Math.round(Math.random()*30+5) });
      const res = await api.balanceLoad(requests);
      if(res && res.results){
        renderStatus(res.system_status || res);
        toast('Balanced demo requests','success');
      } else {
        toast('Balance failed','error');
      }
    } catch (err){
      console.error(err);
      toast('Balance error','error');
    }
  }

  function bind(){
    const runBtn = $('runSimulation');
    if(runBtn) runBtn.addEventListener('click', runSimulation);
    const predBtn = $('predictNow');
    if(predBtn) predBtn.addEventListener('click', predictNow);
    const balBtn = $('doBalance');
    if(balBtn) balBtn.addEventListener('click', doBalanceDemo);
    const refBtn = $('refreshStatus');
    if(refBtn) refBtn.addEventListener('click', fetchStatus);

    // auto-refresh
    if(autoRefresh) clearInterval(autoRefresh);
    autoRefresh = setInterval(fetchStatus, 9000);
  }

  // initialize charts and app
  document.addEventListener('DOMContentLoaded', ()=>{
    charts.initCharts();
    bind();
    fetchStatus();
  });

})();
