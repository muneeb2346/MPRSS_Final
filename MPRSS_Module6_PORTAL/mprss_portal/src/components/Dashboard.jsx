import React, { useState } from 'react';
import UploadArea from './UploadArea';
import RiskScore from './RiskScore';
import RiskBreakdown from './RiskBreakdown';
import LiveLog from './LiveLog';
import FamilyClassification from './FamilyClassification';
import XaiInsights from './XaiInsights';
import { ShieldCheck } from 'lucide-react';
import { plainNames } from './plainNames';

// Module 7 orchestrator: ties static analysis (Module 2), live network
// capture + anomaly scoring (Module 3), and behavioral hooking (Frida)
// together behind one endpoint. See module7_orchestrator.py.
const API_BASE = 'http://localhost:5002';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const Dashboard = () => {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [hasAnalysisStarted, setHasAnalysisStarted] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);

  const [riskData, setRiskData] = useState({
    score: 0,
    isMalicious: false,
    confidence: null
  });

  // NOTE: 'static' (Module 2), 'anomaly' (Module 3) and 'behavioral' (Module 1's
  // LSTM) are real model scores from the orchestrator. 'behavioral' is null when
  // too few monitored API calls were observed (or the Module 1 service is down);
  // 'behavioralNote' then says why. 'mlConfidence' holds Module 6's combined_score
  // (see risk_scorer.py / combinedRisk state below). RiskBreakdown.jsx renders null
  // as "Not scored", not 0%, so the dashboard never implies a score that does not exist.
  const [breakdownScores, setBreakdownScores] = useState({
    static: 0,
    behavioral: null,
    behavioralNote: null,
    anomaly: null,
    mlConfidence: null
  });

  // Real behavioral event data from Module 7's Frida hooks — not a score,
  // just a factual count/summary of what was actually observed at runtime.
  const [behavioralInfo, setBehavioralInfo] = useState(null);

  // Module 6's combined risk score — comes back as `data.combined_risk` from
  // the orchestrator (see risk_scorer.py: compute_combined_risk()). Holds
  // combined_score, risk_level, components_used, weights_used, explanation.
  const [combinedRisk, setCombinedRisk] = useState(null);

  const [familyPredictions, setFamilyPredictions] = useState(null);
  const [xaiFeatures, setXaiFeatures] = useState(null);
  // Module 4 (Shapley explanations): data.xai from the orchestrator, or { error } if the service was unavailable.
  const [xaiResult, setXaiResult] = useState(null);
  const [logs, setLogs] = useState([]);

  const addLog = (message) => {
    const time = new Date().toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit'
    });
    setLogs(prev => [...prev, { time, message: plainNames(message) }]);
  };

  const analyzeAPK = async (file) => {
    setIsAnalyzing(true);
    setHasAnalysisStarted(true);
    setAnalysisError(null);
    setLogs([]);
    setFamilyPredictions(null);
    setXaiFeatures(null);
    setXaiResult(null);
    setBehavioralInfo(null);
    setCombinedRisk(null);

    addLog(`APK uploaded: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)}MB)`);
    await sleep(300);

    addLog('Sending APK to the sandbox: install → ' +
           'behavioral hooks → network capture → static + anomaly scoring...');
    addLog('This runs the app in the emulator for ~2 minutes — please wait.');

    const formData = new FormData();
    formData.append('apk', file);

    try {
      const response = await fetch(`${API_BASE}/api/analyze/full`, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.error || `Server error (HTTP ${response.status})`);
      }

      const data = await response.json();
      const staticResult = data.static_analysis || {};
      const anomalyResult = data.anomaly_analysis || {};
      const behavioralSummary = data.behavioral_summary || {};
      const combined = data.combined_risk || {};
      const familyResult = data.family_classification || {};
      const behaviorResult = data.behavior_analysis || {};
      const hookStatus = data.hook_status || {};
      const xai = data.xai || null;

      if (staticResult.error) {
        throw new Error(`Static analysis failed: ${staticResult.error}`);
      }

      // --- Static (Module 2) ---
      addLog(`[STATIC] Parsed ${staticResult.app_info?.package_name} (${staticResult.app_info?.app_name})`);
      await sleep(300);
      addLog(`[STATIC] ${staticResult.app_info?.permissions_declared} permissions declared, ` +
             `${staticResult.app_info?.total_active_features} risk-relevant features matched`);
      await sleep(300);
      addLog(`[STATIC] Static risk score: ${staticResult.static_score}/100` +
             (staticResult.capability_score > (staticResult.rf_score ?? 0)
               ? ` (RF: ${staticResult.rf_score}/100, capability rules: ${staticResult.capability_score}/100)`
               : ''));
      if (staticResult.capability_analysis?.triggers?.length > 0) {
        addLog(`[STATIC] Capability triggers: ${staticResult.capability_analysis.triggers.map(t => t.rule).join('; ')}`);
      }
      await sleep(300);

      // --- Anomaly (Module 3) ---
      if (anomalyResult.anomaly_score != null) {
        addLog(`[ANOMALY] ${anomalyResult.flows_analyzed} network flow(s) captured and scored`);
        await sleep(300);
        addLog(`[ANOMALY] One-Class SVM anomaly score: ${anomalyResult.anomaly_score}/100 ` +
               `(${anomalyResult.flows_flagged} of ${anomalyResult.flows_analyzed} flows flagged)`);
      } else {
        addLog(`[ANOMALY] ${anomalyResult.note || 'No network flows captured for this run.'}`);
      }
      await sleep(300);

      // --- Combined risk (Module 6) ---
      if (combined.combined_score != null) {
        addLog(`[RISK] Combined risk score: ${combined.combined_score}/100 (${combined.risk_level}) — ` +
               `${combined.explanation}`);
      } else {
        addLog('[RISK] Could not compute a combined score (no components available).');
      }
      await sleep(300);

      // --- Family classification (Module 5) ---
      if (familyResult.static?.name) {
        const confSuffix = familyResult.static.confidence != null
          ? ` (${(familyResult.static.confidence * 100).toFixed(0)}% confidence)`
          : '';
        addLog(`[FAMILY] Static profile: ${familyResult.static.name}${confSuffix}`);
      }
      if (familyResult.flow?.name) {
        const flowCount = familyResult.flow.flows_analyzed != null
          ? ` (${familyResult.flow.flows_analyzed} flows analyzed)`
          : '';
        addLog(`[FAMILY] Behavioral profile: ${familyResult.flow.name}${flowCount}`);
      } else if (familyResult.flow?.note) {
        addLog(`[FAMILY] ${familyResult.flow.note}`);
      }
      await sleep(300);
      setFamilyPredictions(familyResult);

      // --- Saved network capture (kept on disk for manual inspection in Wireshark) ---
      if (data.pcap_saved_path) {
        addLog(`[CAPTURE] Network traffic saved to: ${data.pcap_saved_path}`);
        await sleep(300);
      }

      // --- Behavioral (Module 7's Frida hooks + Module 1's LSTM score) ---
      addLog(`[BEHAVIORAL] ${behavioralSummary.total_events || 0} real API event(s) observed ` +
             `during execution (permissions, telephony, network, file I/O, etc.)`);
      if (behavioralSummary.total_events > 0) {
        const catSummary = Object.entries(behavioralSummary.events_by_category || {})
          .map(([cat, count]) => `${cat}: ${count}`)
          .join(', ');
        addLog(`[BEHAVIORAL] By category — ${catSummary}`);
      }
      if (hookStatus.reported) {
        addLog(`[BEHAVIORAL] Hooks installed: ${hookStatus.model_apis_hooked} model APIs, ` +
               `${hookStatus.alert_apis_hooked} alert APIs` +
               (hookStatus.failed && hookStatus.failed.length > 0 ? `, ${hookStatus.failed.length} FAILED` : ''));
      } else if (hookStatus.note) {
        addLog(`[BEHAVIORAL] ${hookStatus.note}`);
      }
      if (behaviorResult.behavioral_score != null) {
        addLog(`[BEHAVIORAL] LSTM behavioral score: ${behaviorResult.behavioral_score}/100 ` +
               `from ${behaviorResult.n_tokens_used} monitored API calls`);
      } else {
        addLog(`[BEHAVIORAL] No behavioral score: ${behaviorResult.note || 'no result'}`);
      }
      await sleep(300);

      setBehavioralInfo({
        totalEvents: behavioralSummary.total_events || 0,
        eventsByCategory: behavioralSummary.events_by_category || {},
        events: data.behavioral_events || []
      });

      setCombinedRisk(combined.combined_score != null ? combined : null);

      setBreakdownScores({
        static: staticResult.static_score,
        behavioral: behaviorResult.behavioral_score ?? null,
        behavioralNote: behaviorResult.behavioral_score != null ? null
          : (behaviorResult.n_tokens_used != null
              ? `No monitored API calls were observed`
              : 'Behavioral service unavailable'),
        anomaly: anomalyResult.anomaly_score ?? null,
        // Module 6's combined score (static+anomaly+behavioral, weighted).
        // This card now reflects the actual output of risk_scorer.py rather
        // than a hardcoded null.
        mlConfidence: combined.combined_score ?? null
      });

      // --- Module 4: Shapley explanations (static / behavioral / anomaly) ---
      const xaiLine = (label, part) => {
        if (!part) return `[XAI] ${label}: not explained in this run`;
        if (part.error) return `[XAI] ${label}: ${part.error}`;
        if (part.score == null) return `[XAI] ${label}: ${part.note || 'not explained'}`;
        const items = part.top_features || part.top_apis || [];
        const top = items[0]
          ? `; strongest: ${items[0].name} (${items[0].points > 0 ? '+' : ''}${Number(items[0].points).toFixed(1)} points)`
          : '';
        return `[XAI] ${label}: score ${part.score} vs baseline ${part.base_score}${top}`;
      };
      if (xai && !xai.error) {
        addLog(xaiLine('Static', xai.static));
        addLog(xaiLine('Behavioral', xai.behavioral));
        addLog(xaiLine('Anomaly', xai.anomaly));
        await sleep(300);
      } else {
        addLog(`[XAI] Explanations not available: ${(xai && xai.error) || 'no result from the explanation service'}`);
        await sleep(300);
      }
      setXaiResult(xai);

      // Fallback only: Random Forest training importance, shown when there is no Shapley explanation for the static score
      if (staticResult.top_features && staticResult.top_features.length > 0) {
        const features = staticResult.top_features.map(f => ({
          name: f.feature,
          importance: f.importance,
          impact: 'positive',
          description: `${f.category} — contributes to the Random Forest static risk score`
        }));
        setXaiFeatures(features);
      }

      // Main risk gauge now shows Module 6's combined score (static +
      // anomaly, weighted and renormalized — see risk_scorer.py). Falls
      // back to the raw static score only if Module 6 couldn't compute
      // anything (e.g. both static and anomaly came back null).
      const hasCombined = combined.combined_score != null;
      setRiskData({
        score: hasCombined ? combined.combined_score : staticResult.static_score,
        isMalicious: hasCombined
          ? (combined.risk_level === 'High' || combined.risk_level === 'Critical')
          : staticResult.prediction === 'malicious',
        confidence: staticResult.confidence
      });

      addLog(`Static classification: ${(staticResult.prediction || 'unknown').toUpperCase()}`);
      await sleep(300);
      addLog(hasCombined
        ? `✅ Full sandbox analysis complete. Risk score reflects the ` +
          `combined score across ${combined.components_used.join(' + ')}.`
        : '✅ Full sandbox analysis complete. There were no components to ' +
          'combine — falling back to the raw static score.');

    } catch (err) {
      console.error('Analysis failed:', err);
      const message = err.message.includes('Failed to fetch')
        ? 'Could not reach the analysis server. Is the orchestrator running on localhost:5002?'
        : err.message;
      setAnalysisError(plainNames(message));
      addLog(`❌ ERROR: ${message}`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleFileUpload = (file) => {
    analyzeAPK(file);
  };

  const handleReset = () => {
    setHasAnalysisStarted(false);
    setAnalysisError(null);
    setLogs([]);
    setRiskData({ score: 0, isMalicious: false, confidence: null });
    setBreakdownScores({ static: 0, behavioral: null, behavioralNote: null, anomaly: null, mlConfidence: null });
    setFamilyPredictions(null);
    setXaiFeatures(null);
    setXaiResult(null);
    setBehavioralInfo(null);
    setCombinedRisk(null);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="dashboard">
      <main className="page">
      <header className="masthead">
        <span className="brand-mark"><ShieldCheck /></span>
        <h1>MPRSS Analysis Portal</h1>
        <p>Malware Prediction &amp; Risk Scoring System</p>
        <ul className="engine-chips" aria-label="Analysis engines">
          <li><i className="dot c-static" />Static analysis</li>
          <li><i className="dot c-behav" />Behavioral analysis</li>
          <li><i className="dot c-anom" />Network anomaly</li>
          <li><i className="dot c-family" />Family classification</li>
          <li><i className="dot c-xai" />Explainable AI</li>
        </ul>
      </header>

      <div className="upload-log-row">
        <div className="upload-section">
          <UploadArea onFileUpload={handleFileUpload} onReset={handleReset} isAnalyzing={isAnalyzing} />
        </div>
        <div className="log-section">
          <LiveLog logs={logs} isActive={isAnalyzing} isAnalyzing={isAnalyzing} />
        </div>
      </div>

      {analysisError && (
        <div className="analysis-error-banner">
          <strong>Analysis failed:</strong> {analysisError}
        </div>
      )}

      {hasAnalysisStarted && (
        <>
          <div className="risk-assessment-row">
            <div className="risk-gauge-section">
              <RiskScore
                score={riskData.score}
                confidence={riskData.confidence}
              />
            </div>
            <div className="risk-breakdown-section">
              <RiskBreakdown scores={breakdownScores} combinedRisk={combinedRisk} />
            </div>
          </div>

          <div className="full-width-section">
            <FamilyClassification
              classification={familyPredictions}
              isAnalyzing={isAnalyzing}
            />
          </div>

          <div className="full-width-section">
            <XaiInsights
              xai={xaiResult}
              features={xaiFeatures}
              isAnalyzing={isAnalyzing}
              confidence={riskData.confidence}
            />
          </div>
        </>
      )}
      </main>
    </div>
  );
};

export default Dashboard;