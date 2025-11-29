// js/charts.js
class ChartManager {
  constructor() {
    this.charts = {};
    this.colors = {
      primary: '#6366f1',
      secondary: '#06b6d4',
      accent: '#f59e0b',
      danger: '#ef4444'
    };
  }

  initCharts() {
    this.initUtilizationChart();
    this.initWorkloadChart();
  }

  initUtilizationChart() {
    const el = document.getElementById('utilizationChart');
    if (!el) return;
    const ctx = el.getContext('2d');
    this.charts.util = new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets: [{ label:'Utilization', data: [], borderColor: this.colors.primary, backgroundColor: 'rgba(99,102,241,0.12)', fill:true, tension:0.3 }]},
      options: { responsive:true, maintainAspectRatio:false, scales:{ y:{ beginAtZero:true, max:100, ticks:{callback: v=>v+'%'} } } }
    });
  }

  initWorkloadChart() {
    const el = document.getElementById('workloadChart');
    if (!el) return;
    const ctx = el.getContext('2d');
    this.charts.work = new Chart(ctx, {
      type: 'doughnut',
      data: { labels:['Assigned','Failed','Pending'], datasets:[{ data:[0,0,0], backgroundColor:[this.colors.secondary,this.colors.danger,this.colors.accent] }]},
      options: { responsive:true, maintainAspectRatio:false, plugins:{legend:{position:'bottom'}} }
    });
  }

  pushUtil(value) {
    if (!this.charts.util) return;
    const now = new Date().toLocaleTimeString();
    this.charts.util.data.labels.push(now);
    this.charts.util.data.datasets[0].data.push(value);
    if (this.charts.util.data.labels.length > 12) {
      this.charts.util.data.labels.shift();
      this.charts.util.data.datasets[0].data.shift();
    }
    this.charts.util.update();
  }

  updateWork(assigned, failed, pending) {
    if (!this.charts.work) return;
    this.charts.work.data.datasets[0].data = [assigned, failed, pending];
    this.charts.work.update();
  }
}

const chartManager = new ChartManager();
window.chartManager = chartManager;
