import { Shield, TrendingUp } from 'lucide-react';

// Zone limits aligned with Module 6 risk_scorer.py:
// Low (0-30 -> SAFE), Medium (31-60 -> SUSPICIOUS), High/Critical (61-100 -> MALICIOUS).
const SUSPICIOUS_FROM = 31;
const MALICIOUS_FROM = 61;

// 240-degree gauge: starts bottom-left, sweeps over the top, ends bottom-right.
const CX = 150;
const CY = 150;
const R = 120;
const START = 150;   // degrees (SVG convention: 0 = right, clockwise)
const SWEEP = 240;

const point = (value) => {
  const a = ((START + (SWEEP * value) / 100) * Math.PI) / 180;
  return [CX + R * Math.cos(a), CY + R * Math.sin(a)];
};

const arc = (from, to) => {
  const [x0, y0] = point(from);
  const [x1, y1] = point(to);
  const large = ((to - from) * SWEEP) / 100 > 180 ? 1 : 0;
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${R} ${R} 0 ${large} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
};

const RiskScore = ({ score, confidence }) => {
  const value = Math.max(0, Math.min(100, Number(score) || 0));

  const level = value >= MALICIOUS_FROM ? 'malicious' : value >= SUSPICIOUS_FROM ? 'suspicious' : 'safe';
  const riskLabel = level.toUpperCase();
  const scoreColor = level === 'malicious' ? 'var(--danger)' : level === 'suspicious' ? 'var(--warn)' : 'var(--safe)';

  const [kx, ky] = point(value);
  const [x0, y0] = point(0);
  const [x1, y1] = point(100);

  return (
    <div className="risk-score-container">
      <div className="risk-score-card">
        <h3 className="section-title">Risk Assessment</h3>

        <div className="score-visual">
          <svg
            className="gauge"
            viewBox="0 0 300 250"
            role="img"
            aria-label={`Risk score ${value} out of 100, ${riskLabel}`}
          >
            {/* the three zones, faint */}
            <path className="gauge-zone z-safe" d={arc(0, SUSPICIOUS_FROM)} />
            <path className="gauge-zone z-warn" d={arc(SUSPICIOUS_FROM, MALICIOUS_FROM)} />
            <path className="gauge-zone z-danger" d={arc(MALICIOUS_FROM, 100)} />

            {/* the score, drawn over the zones in the verdict colour */}
            {value > 0 && <path className="gauge-progress" d={arc(0, value)} stroke={scoreColor} />}
            <circle className="gauge-knob" cx={kx} cy={ky} r="11" fill={scoreColor} />

            <text className="gauge-value" x={CX} y={CY - 4}>{value}</text>
            <text className="gauge-caption" x={CX} y={CY + 34}>out of 100</text>
            <text className="gauge-end" x={x0} y={y0 + 30}>0</text>
            <text className="gauge-end" x={x1} y={y1 + 30}>100</text>
          </svg>
        </div>

        <div className={`risk-badge ${level}`}>
          <Shield />
          <span>{riskLabel}</span>
        </div>

        <ul className="zone-legend" aria-label="Score ranges">
          <li><i className="z-safe" />0–{SUSPICIOUS_FROM - 1} safe</li>
          <li><i className="z-warn" />{SUSPICIOUS_FROM}–{MALICIOUS_FROM - 1} suspicious</li>
          <li><i className="z-danger" />{MALICIOUS_FROM}–100 malicious</li>
        </ul>

        <div className="score-metadata">
          <div className="metadata-item">
            <TrendingUp />
            <span>
              {confidence != null
                ? `Model Confidence: ${(confidence * 100).toFixed(0)}%`
                : 'Model Confidence: —'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default RiskScore;
