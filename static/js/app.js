/**
 * Sports Performance Analysis - Interactive Frontend Application Script
 */

document.addEventListener('DOMContentLoaded', () => {
    // App State
    let athleteDataset = [];
    let currentSportFilter = 'All';
    let chartAcwrPerfInstance = null;
    let chartInjuryRiskInstance = null;

    // DOM Elements
    const navButtons = document.querySelectorAll('.nav-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    // Navigation Tab Switching
    navButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            navButtons.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            const targetTab = btn.getAttribute('data-tab');
            document.getElementById(targetTab).classList.add('active');

            if (targetTab === 'dashboard-tab') {
                loadDashboardData();
            } else if (targetTab === 'ds-explorer-tab') {
                loadDataScienceExplorer();
            }
        });
    });

    // Initial Application Load
    initApplication();

    async function initApplication() {
        await loadDashboardData();
        setupMLPredictorEvents();
        setupAIAgentEvents();
        setupMatchSimulatorEvents();
        setupDataScienceEvents();
        // Run initial ML inference for default values
        runMLInference();
    }

    /* ==========================================================================
       TAB 1: DASHBOARD TELEMETRY & CHARTS
       ========================================================================== */
    async function loadDashboardData() {
        try {
            const summaryRes = await fetch('/api/dataset/summary');
            const summary = await summaryRes.json();

            // Update KPI Cards
            document.getElementById('kpi-total-athletes').innerText = summary.total_athletes;
            document.getElementById('kpi-avg-perf').innerText = summary.averages.performance_score + '/100';
            document.getElementById('kpi-avg-acwr').innerText = summary.averages.acwr;
            document.getElementById('kpi-high-risk').innerText = summary.risk_breakdown.High;

            // Fetch Athletes List for Charts
            const sportFilter = document.getElementById('dashboard-sport-filter').value;
            const athletesRes = await fetch(`/api/dataset/athletes?sport=${sportFilter}`);
            const athletesData = await athletesRes.json();
            athleteDataset = athletesData.athletes;

            renderDashboardCharts(summary, athleteDataset);
            renderTopAthletesList(athleteDataset);

        } catch (err) {
            console.error('Error loading dashboard telemetry:', err);
        }
    }

    document.getElementById('dashboard-sport-filter').addEventListener('change', (e) => {
        loadDashboardData();
    });

    function renderDashboardCharts(summary, athletes) {
        // Chart 1: ACWR vs Performance Scatter/Line
        const ctxAcwr = document.getElementById('chart-acwr-perf').getContext('2d');
        if (chartAcwrPerfInstance) chartAcwrPerfInstance.destroy();

        const sortedAthletes = [...athletes].sort((a, b) => a.acwr - b.acwr);

        chartAcwrPerfInstance = new Chart(ctxAcwr, {
            type: 'bubble',
            data: {
                datasets: [{
                    label: 'Athletes (Bubble Size = Sprint Speed)',
                    data: sortedAthletes.map(a => ({
                        x: a.acwr,
                        y: a.performance_score,
                        r: a.sprint_speed_kmh / 3.5,
                        name: a.name,
                        risk: a.injury_risk_level
                    })),
                    backgroundColor: sortedAthletes.map(a => 
                        a.injury_risk_level === 'High' ? 'rgba(255, 51, 102, 0.7)' :
                        (a.injury_risk_level === 'Moderate' ? 'rgba(255, 184, 0, 0.7)' : 'rgba(0, 240, 255, 0.7)')
                    ),
                    borderColor: 'rgba(255, 255, 255, 0.2)',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94A3B8' } },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `${ctx.raw.name} | ACWR: ${ctx.raw.x}, Perf Score: ${ctx.raw.y}`
                        }
                    }
                },
                scales: {
                    x: {
                        title: { display: true, text: 'ACWR (Acute:Chronic Workload Ratio)', color: '#94A3B8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94A3B8' }
                    },
                    y: {
                        title: { display: true, text: 'Performance Rating (35 - 100)', color: '#94A3B8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: { color: '#94A3B8' }
                    }
                }
            }
        });

        // Chart 2: Injury Risk Breakdown Doughnut
        const ctxRisk = document.getElementById('chart-injury-risk').getContext('2d');
        if (chartInjuryRiskInstance) chartInjuryRiskInstance.destroy();

        chartInjuryRiskInstance = new Chart(ctxRisk, {
            type: 'doughnut',
            data: {
                labels: ['Low Risk', 'Moderate Risk', 'High Risk'],
                datasets: [{
                    data: [summary.risk_breakdown.Low, summary.risk_breakdown.Moderate, summary.risk_breakdown.High],
                    backgroundColor: ['#00FF66', '#FFB800', '#FF3366'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#94A3B8' } }
                },
                cutout: '70%'
            }
        });
    }

    function renderTopAthletesList(athletes) {
        const listContainer = document.getElementById('top-athletes-list');
        const sorted = [...athletes].sort((a, b) => b.performance_score - a.performance_score).slice(0, 5);

        listContainer.innerHTML = sorted.map(a => `
            <div class="athlete-mini-card">
                <span class="athlete-name">${a.name}</span>
                <span class="athlete-sport-tag">${a.sport} • ${a.position}</span>
                <div class="athlete-metric-bar">
                    <span>Performance:</span>
                    <strong style="color: var(--accent-cyan)">${a.performance_score} / 100</strong>
                </div>
                <div class="athlete-metric-bar">
                    <span>ACWR: ${a.acwr}</span>
                    <span class="risk-pill ${a.injury_risk_level === 'High' ? 'risk-high' : (a.injury_risk_level === 'Moderate' ? 'risk-moderate' : 'risk-low')}" style="font-size:10px; padding:2px 8px;">
                        ${a.injury_risk_level}
                    </span>
                </div>
            </div>
        `).join('');
    }

    /* ==========================================================================
       TAB 2: INTERACTIVE ML PREDICTOR
       ========================================================================== */
    function setupMLPredictorEvents() {
        const sliders = ['vo2', 'sprint', 'acwr', 'hrv', 'sleep', 'fatigue', 'asymmetry', 'injuries'];
        sliders.forEach(id => {
            const input = document.getElementById(`input-${id}`);
            const valSpan = document.getElementById(`val-${id}`);
            if (input && valSpan) {
                input.addEventListener('input', () => {
                    valSpan.innerText = input.value;
                });
            }
        });

        document.getElementById('btn-recalculate-ml').addEventListener('click', runMLInference);
    }

    async function runMLInference() {
        const payload = {
            vo2_max: parseFloat(document.getElementById('input-vo2').value),
            sprint_speed_kmh: parseFloat(document.getElementById('input-sprint').value),
            acwr: parseFloat(document.getElementById('input-acwr').value),
            hrv_ms: parseFloat(document.getElementById('input-hrv').value),
            sleep_hours: parseFloat(document.getElementById('input-sleep').value),
            fatigue_index: parseFloat(document.getElementById('input-fatigue').value),
            muscle_asymmetry_pct: parseFloat(document.getElementById('input-asymmetry').value),
            past_injuries_count: parseInt(document.getElementById('input-injuries').value)
        };

        try {
            // Parallel API calls for performance regressor & injury classifier
            const [perfRes, riskRes] = await Promise.all([
                fetch('/api/predict/performance', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                }),
                fetch('/api/predict/injury-risk', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                })
            ]);

            const perfData = await perfRes.json();
            const riskData = await riskRes.json();

            // Update UI Score & Risk Badge
            document.getElementById('predicted-score-val').innerText = perfData.predicted_performance_score;
            document.getElementById('model-type-badge').innerText = perfData.model_type;

            const riskBadge = document.getElementById('predicted-risk-badge');
            riskBadge.innerText = riskData.injury_risk_level;
            riskBadge.className = `risk-pill risk-${riskData.injury_risk_level.toLowerCase()}`;
            document.getElementById('acwr-zone-label').innerText = riskData.acwr_status;

            // Probability bars
            const probs = riskData.risk_probabilities;
            updateProbBar('low', probs.Low || 0);
            updateProbBar('mod', probs.Moderate || 0);
            updateProbBar('high', probs.High || 0);

            // Feature Importances List
            const featContainer = document.getElementById('feature-importance-list');
            featContainer.innerHTML = perfData.feature_importance.slice(0, 5).map(f => {
                const pct = Math.round(f.importance * 100);
                return `
                    <div class="feature-item">
                        <div class="feature-meta">
                            <span><code>${f.feature}</code></span>
                            <span>${pct}% Importance</span>
                        </div>
                        <div class="feature-bar-bg">
                            <div class="feature-bar-fill" style="width: ${pct}%"></div>
                        </div>
                    </div>
                `;
            }).join('');

        } catch (err) {
            console.error('Error running ML inference:', err);
        }
    }

    function updateProbBar(type, val) {
        const pct = Math.round(val * 100);
        const bar = document.getElementById(`prob-bar-${type}`);
        bar.style.width = `${pct}%`;
        bar.innerText = `${pct}%`;
    }

    /* ==========================================================================
       TAB 3: AI AGENT STUDIO
       ========================================================================== */
    function setupAIAgentEvents() {
        const chips = document.querySelectorAll('.chip');
        const queryInput = document.getElementById('agent-query-input');

        chips.forEach(c => {
            c.addEventListener('click', () => {
                queryInput.value = c.getAttribute('data-query');
            });
        });

        document.getElementById('btn-run-agent').addEventListener('click', runAIAgent);
    }

    async function runAIAgent() {
        const query = document.getElementById('agent-query-input').value.trim();
        if (!query) {
            alert('Please enter a query or select a prompt chip.');
            return;
        }

        const traceContainer = document.getElementById('agent-trace-container');
        const reportContainer = document.getElementById('agent-report-container');

        traceContainer.innerHTML = `<div class="placeholder-msg"><i class="fa-solid fa-spinner fa-spin"></i><p>Autonomous AI Agent initializing multi-tool reasoning...</p></div>`;
        reportContainer.classList.add('hidden');

        try {
            const res = await fetch('/api/agent/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query })
            });

            const agentOutput = await res.json();

            // Render reasoning trace
            traceContainer.innerHTML = '';
            agentOutput.reasoning_trace.forEach(step => {
                const item = document.createElement('div');
                item.className = `trace-item ${step.phase.toLowerCase().replace(' ', '')}`;
                
                let detailContent = step.content || (step.arguments ? `Arguments: <code>${JSON.stringify(step.arguments)}</code>` : step.result_summary || '');

                item.innerHTML = `
                    <div class="trace-header">
                        <span>Step ${step.step}: ${step.title}</span>
                        <span class="trace-phase-tag">${step.phase}</span>
                    </div>
                    <div>${detailContent}</div>
                `;
                traceContainer.appendChild(item);
            });

            // Render Executive Report
            reportContainer.classList.remove('hidden');
            const report = agentOutput.final_report;
            reportContainer.innerHTML = `
                <h3><i class="fa-solid fa-file-contract"></i> ${report.title}</h3>
                <div class="report-content">${report.summary}</div>
                <div style="margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--border-color)">
                    <h4 style="font-size:13px; color:var(--accent-cyan); margin-bottom:8px;">Key Takeaways:</h4>
                    <ul style="padding-left:18px; font-size:13px; color:var(--text-secondary)">
                        ${report.key_takeaways.map(t => `<li>${t}</li>`).join('')}
                    </ul>
                </div>
            `;

        } catch (err) {
            console.error('Error running AI agent:', err);
            traceContainer.innerHTML = `<div class="placeholder-msg text-danger"><i class="fa-solid fa-circle-xmark"></i><p>Failed to execute AI Agent query.</p></div>`;
        }
    }

    /* ==========================================================================
       TAB 4: MATCH TACTICAL SIMULATOR
       ========================================================================== */
    function setupMatchSimulatorEvents() {
        const inputOpp = document.getElementById('opponent-rating-input');
        const valOpp = document.getElementById('val-opponent-rating');
        if (inputOpp) {
            inputOpp.addEventListener('input', () => valOpp.innerText = inputOpp.value);
        }

        document.getElementById('btn-run-simulation').addEventListener('click', runMatchSimulation);
    }

    async function runMatchSimulation() {
        const oppRating = parseFloat(document.getElementById('opponent-rating-input').value);
        const iterations = parseInt(document.getElementById('sim-iterations').value);

        try {
            const res = await fetch('/api/simulate/match', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ opponent_rating: oppRating })
            });

            const data = await res.json();

            document.getElementById('sim-squad-readiness').innerText = `Readiness: ${data.squad_readiness_index}/100`;
            document.getElementById('sim-opp-rating').innerText = `Rating: ${data.opponent_rating}`;
            document.getElementById('sim-exp-score').innerText = data.expected_score;

            document.getElementById('sim-win-pct').innerText = `${data.probabilities.win}%`;
            document.getElementById('sim-draw-pct').innerText = `${data.probabilities.draw}%`;
            document.getElementById('sim-loss-pct').innerText = `${data.probabilities.loss}%`;

            const insightsList = document.getElementById('sim-insights-list');
            insightsList.innerHTML = `
                <h4 style="font-size:13px; color:var(--text-secondary); margin-bottom:8px;"><i class="fa-solid fa-lightbulb"></i> Tactical Insights:</h4>
                <ul style="padding-left:18px; font-size:13px; color:var(--text-secondary)">
                    ${data.tactical_insights.map(i => `<li>${i}</li>`).join('')}
                </ul>
            `;

        } catch (err) {
            console.error('Error running match simulation:', err);
        }
    }

    /* ==========================================================================
       TAB 5: DATA SCIENCE EXPLORER
       ========================================================================== */
    function setupDataScienceEvents() {
        document.getElementById('search-athlete-input').addEventListener('input', filterDSTable);
        document.getElementById('ds-risk-filter').addEventListener('change', filterDSTable);
        document.getElementById('btn-export-csv').addEventListener('click', exportDatasetCSV);
    }

    async function loadDataScienceExplorer() {
        try {
            const res = await fetch('/api/dataset/athletes');
            const data = await res.json();
            athleteDataset = data.athletes;
            filterDSTable();
        } catch (err) {
            console.error('Error loading DS dataset:', err);
        }
    }

    function filterDSTable() {
        const query = document.getElementById('search-athlete-input').value.toLowerCase();
        const risk = document.getElementById('ds-risk-filter').value;

        const filtered = athleteDataset.filter(a => {
            const matchesQuery = a.name.toLowerCase().includes(query) || a.position.toLowerCase().includes(query) || a.sport.toLowerCase().includes(query);
            const matchesRisk = risk === 'All' || a.injury_risk_level.toLowerCase() === risk.toLowerCase();
            return matchesQuery && matchesRisk;
        });

        const tbody = document.getElementById('ds-table-body');
        tbody.innerHTML = filtered.map(a => `
            <tr>
                <td><code>${a.id}</code></td>
                <td><strong>${a.name}</strong></td>
                <td>${a.sport}</td>
                <td>${a.position}</td>
                <td><strong style="color:var(--accent-cyan)">${a.performance_score}</strong></td>
                <td>
                    <span class="risk-pill ${a.injury_risk_level === 'High' ? 'risk-high' : (a.injury_risk_level === 'Moderate' ? 'risk-moderate' : 'risk-low')}" style="font-size:10px; padding:2px 8px;">
                        ${a.injury_risk_level}
                    </span>
                </td>
                <td>${a.acwr}</td>
                <td>${a.hrv_ms}</td>
                <td>${a.sleep_hours}h</td>
                <td>${a.fatigue_index}/10</td>
                <td>${a.vo2_max}</td>
            </tr>
        `).join('');
    }

    function exportDatasetCSV() {
        if (!athleteDataset.length) return;

        const headers = Object.keys(athleteDataset[0]);
        const rows = athleteDataset.map(a => headers.map(h => JSON.stringify(a[h])).join(','));
        const csvContent = "data:text/csv;charset=utf-8," + [headers.join(','), ...rows].join('\n');

        const encodedUri = encodeURI(csvContent);
        const link = document.createElement("a");
        link.setAttribute("href", encodedUri);
        link.setAttribute("download", "sports_performance_dataset.csv");
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }
});
