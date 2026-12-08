import { useState, useEffect } from 'react';
import {
  Lightbulb,
  TrendingUp,
  Info,
  BarChart3,
  Shield,
  Activity,
  Network
} from 'lucide-react';
import { motion } from 'framer-motion';
import { plainNames } from './plainNames';

// Module 4 - Explainable AI.
// `xai` is data.xai from the orchestrator (see xai_service.py):
//   { static: {...}, behavioral: {...}, anomaly: {...}, method, timing_ms }  or  { error: '...' }
// Every number is in SCORE POINTS relative to the baseline stated in the card.
// `features` (Random Forest importance) is only a fallback shown when no static explanation exists.

const TABS = [
  { key: 'static', label: 'Static', sub: 'Permissions & code', Icon: BarChart3, itemsKey: 'top_features', totalKey: 'n_features_used', unit: 'features' },
  { key: 'behavioral', label: 'Behavioral', sub: 'Runtime API calls', Icon: Activity, itemsKey: 'top_apis', totalKey: 'n_distinct_apis', unit: 'APIs' },
  { key: 'anomaly', label: 'Anomaly', sub: 'Network traffic', Icon: Network, itemsKey: 'top_features', totalKey: 'n_features', unit: 'features' }
];

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const fmt = (v, d = 1) => (isNum(v) ? v.toFixed(d) : '—');
// readable raw values: 4 significant digits, scientific notation for very large numbers
const niceNum = (v) => (!isNum(v) ? '—' : Math.abs(v) >= 1e6 ? v.toExponential(2) : String(Number(v.toPrecision(4))));
const signed = (v) => {
  if (!isNum(v) || Math.abs(v) < 0.05) return '0.0';
  return `${v > 0 ? '+' : '−'}${Math.abs(v).toFixed(1)}`;
};

// ready | loading | unavailable | notExplained
const partState = (xai, key, isAnalyzing) => {
  if (!xai) return isAnalyzing ? { kind: 'loading' } : { kind: 'unavailable', message: 'No explanation was returned for this run.' };
  if (xai.error) return { kind: 'unavailable', message: plainNames(xai.error) };
  const part = xai[key];
  if (!part) return { kind: 'unavailable', message: 'This part was not explained in this run (its input was missing).' };
  if (part.error) return { kind: 'unavailable', message: plainNames(part.error) };
  if (part.score == null) return { kind: 'notExplained', message: plainNames(part.note) || 'Not explained.' };
  return { kind: 'ready', part };
};

const rowMeta = (tabKey, item) => {
  if (tabKey === 'static') return item.category || '';
  if (tabKey === 'behavioral') return `${item.count} call${item.count === 1 ? '' : 's'} in this run`;
  const bits = [];
  if (isNum(item.z_score)) bits.push(`z = ${item.z_score.toFixed(1)}`);
  if (isNum(item.value)) bits.push(`value ${niceNum(item.value)}`);
  if (isNum(item.typical_value)) bits.push(`typical ${niceNum(item.typical_value)}`);
  return bits.join(' · ');
};

const PointsRow = ({ item, rank, maxAbs, meta, index }) => {
  const share = maxAbs > 0 ? (Math.abs(item.points) / maxAbs) * 50 : 0; // each half of the track = 50%
  const width = Math.abs(item.points) < 0.05 ? 0 : Math.max(share, 0.8);
  const raises = item.points >= 0.05;   // anything that rounds to 0.0 is neither red nor green
  const lowers = item.points <= -0.05;
  return (
    <motion.div
      className="xai2-row"
      initial={{ opacity: 0, x: -16 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.04 }}
    >
      <div className="xai2-row-name">
        <span className="xai2-rank">#{rank}</span>
        <div>
          <strong className="xai2-name">{item.name}</strong>
          {meta && <div className="xai2-meta">{meta}</div>}
        </div>
      </div>
      <div className="xai2-track" aria-hidden="true">
        <div className="xai2-axis" />
        {width > 0 && (
          <motion.div
            className={`xai2-bar ${raises ? 'raises' : 'lowers'}`}
            style={raises ? { left: '50%' } : { right: '50%' }}
            initial={{ width: 0 }}
            animate={{ width: `${width}%` }}
            transition={{ duration: 0.5, delay: index * 0.04 }}
          />
        )}
      </div>
      <div className={`xai2-points ${raises ? 'raises' : lowers ? 'lowers' : ''}`}>
        {signed(item.points)}
        {isNum(item.se_points) && item.se_points > 0 && <span className="xai2-se"> ±{item.se_points.toFixed(1)}</span>}
      </div>
    </motion.div>
  );
};

const LegacyImportance = ({ features }) => (
  <div className="xai2-legacy">
    <p className="xai2-legacy-note">
      Fallback view: Random Forest feature importance from training (not a per-sample explanation).
    </p>
    <div className="features-list">
      {features.map((f, i) => (
        <div key={f.name} className="feature-row">
          <div className="feature-info">
            <div className="feature-name">
              <span className="feature-rank">#{i + 1}</span>
              <strong>{f.name}</strong>
            </div>
            <p className="feature-desc">{f.description}</p>
          </div>
          <div className="feature-importance">
            <div className="importance-bar-container">
              <div className="importance-bar" style={{ width: `${f.importance * 100}%`, background: 'linear-gradient(90deg, #ef4444, #f97316)' }} />
            </div>
            <span className="importance-value">{(f.importance * 100).toFixed(0)}%</span>
          </div>
          <div className="feature-impact positive"><TrendingUp size={22} /><span>Risk+</span></div>
        </div>
      ))}
    </div>
  </div>
);

const XaiInsights = ({ xai, features, isAnalyzing, confidence }) => {
  const [showExplanation, setShowExplanation] = useState(false);
  const [userTab, setUserTab] = useState(null);

  useEffect(() => { setUserTab(null); }, [xai]);

  const states = Object.fromEntries(TABS.map((t) => [t.key, partState(xai, t.key, isAnalyzing)]));
  const firstReady = TABS.find((t) => states[t.key].kind === 'ready');
  const activeKey = userTab || (firstReady ? firstReady.key : 'static');
  const tab = TABS.find((t) => t.key === activeKey);
  const state = states[activeKey];

  const renderBody = () => {
    if (state.kind === 'loading') {
      return (
        <div className="xai-loading">
          <div className="loading-dots"><span></span><span></span><span></span></div>
          <p>Computing explanations...</p>
        </div>
      );
    }
    if (state.kind === 'unavailable' || state.kind === 'notExplained') {
      const fallback = activeKey === 'static' && features && features.length > 0;
      return (
        <div>
          <div className="xai2-empty">
            <Info size={30} />
            <div>
              <strong>{state.kind === 'notExplained' ? 'Not explained' : 'Explanation not available'}</strong>
              <p>{state.message}</p>
            </div>
          </div>
          {fallback && <LegacyImportance features={features} />}
        </div>
      );
    }

    const part = state.part;
    const items = part[tab.itemsKey] || [];
    const maxAbs = Math.max(0, ...items.map((i) => Math.abs(i.points || 0)));
    const total = isNum(part[tab.totalKey]) ? part[tab.totalKey] : items.length;
    const hidden = Math.max(total - items.length, 0);

    return (
      <div>
        <p className="xai2-summary">{part.summary}</p>

        <div className="xai2-baseline">
          <div className="xai2-base-box">
            <span className="xai2-small">Baseline</span>
            <strong>{fmt(part.base_score)}</strong>
          </div>
          <div className="xai2-arrow">→</div>
          <div className="xai2-base-box">
            <span className="xai2-small">This run</span>
            <strong>{fmt(part.score)}</strong>
          </div>
          <p className="xai2-baseline-text">Baseline = {part.baseline}.</p>
        </div>

        <div className="xai2-legend">
          <span className="xai2-legend-item"><i className="xai2-dot lowers" /> lowers the score</span>
          <span className="xai2-legend-item">raises the score <i className="xai2-dot raises" /></span>
        </div>

        <div className="xai2-list">
          {items.map((item, i) => (
            <PointsRow key={`${item.name}-${i}`} item={item} rank={i + 1} maxAbs={maxAbs} meta={rowMeta(activeKey, item)} index={i} />
          ))}
          {hidden > 0 && (
            <div className="xai2-other">
              <span>
                {hidden} other {tab.unit} together: <strong>{signed(part.other_points)}</strong>
              </span>
            </div>
          )}
        </div>

        {part.note && (
          <div className={`xai2-note ${part.saturated ? 'warn' : ''}`}>
            <Info size={26} />
            <p>{plainNames(part.note)}</p>
          </div>
        )}
        {activeKey === 'static' && part.n_ignored > 0 && (
          <div className="xai2-note">
            <Info size={26} />
            <p>{part.n_ignored} detected name(s) are not features of the model and were ignored (e.g. {(part.ignored_preview || []).join(', ')}).</p>
          </div>
        )}

        <p className="xai2-method">
          {part.exact
            ? 'Exact Shapley values (every combination was evaluated).'
            : 'Estimated Shapley values (permutation sampling); ± is the sampling uncertainty.'}
          {xai && xai.timing_ms && isNum(xai.timing_ms[activeKey]) ? ` Computed in ${(xai.timing_ms[activeKey] / 1000).toFixed(1)} s.` : ''}
        </p>
      </div>
    );
  };

  return (
    <div className="xai-insights xai2">
      <div className="xai-header">
        <div className="xai-title">
          <Lightbulb size={40} color="#f59e0b" />
          <h3>XAI Insights</h3>
          <span className="xai-badge">Shapley values (SHAP framework)</span>
        </div>
        <button className="info-btn" onClick={() => setShowExplanation(!showExplanation)}>
          <Info size={22} />
          <span>How to read this</span>
        </button>
      </div>

      {showExplanation && (
        <motion.div className="xai-explanation" initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}>
          <Shield size={28} />
          <p>
            Each bar shows how many points of the score an input added (red, to the right) or removed
            (green, to the left) compared with the baseline stated in the card. The points always add up
            exactly to the difference between the score and the baseline. They are Shapley values, the
            quantity SHAP is built on, computed by this project's own implementation: exact for up to 10
            inputs, otherwise estimated by random sampling (the ± shows how uncertain the estimate is).
            They explain what drove the model's score. They do not prove that an app is malicious, and the
            behavioral and anomaly models are weak supporting evidence.
          </p>
        </motion.div>
      )}

      {confidence != null && (
        <div className="xai-summary">
          <div className="summary-item">
            <TrendingUp size={26} />
            <span>Static model confidence:</span>
            <strong>{`${(confidence * 100).toFixed(0)}%`}</strong>
          </div>
        </div>
      )}

      <div className="xai2-tabs" role="tablist">
        {TABS.map((t) => {
          const st = states[t.key];
          const score = st.kind === 'ready' ? Math.round(st.part.score) : null;
          return (
            <button
              key={t.key}
              role="tab"
              aria-selected={t.key === activeKey}
              className={`xai2-tab ${t.key === activeKey ? 'active' : ''} ${st.kind !== 'ready' && st.kind !== 'loading' ? 'dim' : ''}`}
              onClick={() => setUserTab(t.key)}
            >
              <t.Icon size={26} />
              <span className="xai2-tab-label">{t.label}</span>
              <span className="xai2-tab-sub">{t.sub}</span>
              <span className="xai2-tab-score">{score != null ? score : st.kind === 'loading' ? '…' : 'n/a'}</span>
            </button>
          );
        })}
      </div>

      <div className="xai2-body">{renderBody()}</div>
    </div>
  );
};

export default XaiInsights;
