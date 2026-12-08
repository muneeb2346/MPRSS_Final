// Shows server messages without internal module numbers.
// e.g. "Module 2 returned 500" -> "Static model returned 500". Only affects what is displayed.
const NAMES = {
  1: 'Behavioral model',
  2: 'Static model',
  3: 'Anomaly model',
  4: 'Explanation',
  5: 'Family model',
  6: 'Risk scoring',
  7: 'Orchestrator'
};

export const plainNames = (text) =>
  typeof text === 'string' ? text.replace(/\bModule\s*([1-7])\b/gi, (_, n) => NAMES[n]) : text;

export default plainNames;