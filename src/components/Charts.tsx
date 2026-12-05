import React, { useState } from 'react';
import { MODEL_INFO } from '../i18n/translations';
import { FEATURE_METADATA } from '../ml/dataset';
import {
  Language,
  ModelEvaluation,
  ModelId,
  ResamplingSummary,
  TransactionRecord,
} from '../ml/types';

/* ============================================================================
 * 1. PRECISION-RECALL & ROC MULTI-MODEL CURVE CHART
 * ========================================================================== */
interface CurveChartProps {
  models: Record<ModelId, ModelEvaluation>;
  activeModel: ModelId;
  mode: 'pr' | 'roc';
  fraudRate: number;
  lang: Language;
}

export const ModelCurveChart: React.FC<CurveChartProps> = ({
  models,
  activeModel,
  mode,
  fraudRate,
  lang,
}) => {
  const [hoverModel, setHoverModel] = useState<ModelId | null>(null);
  const w = 520;
  const h = 280;
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const toX = (val: number) => pad.left + val * plotW;
  const toY = (val: number) => pad.top + (1 - val) * plotH;

  const modelIds: ModelId[] = ['logistic_regression', 'random_forest', 'isolation_forest'];

  const buildPath = (pts: { x: number; y: number }[]) =>
    pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`)
      .join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div className="w-full">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto select-none overflow-visible"
        role="img"
        aria-label={mode === 'pr' ? 'Precision-Recall Curve' : 'ROC Curve'}
      >
        {/* Grid lines */}
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={toY(t)}
              x2={w - pad.right}
              y2={toY(t)}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <line
              x1={toX(t)}
              y1={pad.top}
              x2={toX(t)}
              y2={h - pad.bottom}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <text
              x={pad.left - 8}
              y={toY(t) + 3.5}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {t.toFixed(2)}
            </text>
            <text
              x={toX(t)}
              y={h - pad.bottom + 15}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Baseline */}
        {mode === 'roc' ? (
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="#94a3b8"
            strokeDasharray="4 4"
            strokeWidth={1.2}
          />
        ) : (
          <line
            x1={toX(0)}
            y1={toY(fraudRate)}
            x2={toX(1)}
            y2={toY(fraudRate)}
            stroke="#94a3b8"
            strokeDasharray="4 4"
            strokeWidth={1.2}
          />
        )}

        {/* Model Curves */}
        {modelIds.map((id) => {
          const ev = models[id];
          const pts = mode === 'pr' ? ev.prCurve : ev.rocCurve;
          const isActive = id === activeModel || id === hoverModel;
          const opX = mode === 'pr' ? ev.recall : 1 - ev.specificity;
          const opY = mode === 'pr' ? ev.precision : ev.recall;

          return (
            <g
              key={id}
              onMouseEnter={() => setHoverModel(id)}
              onMouseLeave={() => setHoverModel(null)}
              className="cursor-pointer"
            >
              <path
                d={buildPath(pts)}
                fill="none"
                stroke={MODEL_INFO[id].color}
                strokeWidth={isActive ? 2.6 : 1.6}
                strokeOpacity={isActive ? 1 : 0.55}
              />
              <circle
                cx={toX(opX)}
                cy={toY(opY)}
                r={isActive ? 5 : 3.5}
                fill={MODEL_INFO[id].color}
                stroke="#ffffff"
                strokeWidth={1.5}
              />
            </g>
          );
        })}

        {/* Axis Titles */}
        <text
          x={pad.left + plotW / 2}
          y={h - 4}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          {mode === 'pr'
            ? lang === 'fr'
              ? 'Rappel (Taux de détection des fraudes)'
              : 'Recall (Fraud Detection Rate)'
            : lang === 'fr'
              ? 'Taux de Faux Positifs (1 - Spécificité)'
              : 'False Positive Rate (1 - Specificity)'}
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-600 text-[11px] font-medium"
        >
          {mode === 'pr'
            ? lang === 'fr'
              ? 'Précision'
              : 'Precision'
            : lang === 'fr'
              ? 'Taux de Vrais Positifs'
              : 'True Positive Rate'}
        </text>
      </svg>

      {/* Legend */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          {modelIds.map((id) => {
            const ev = models[id];
            const auc = mode === 'pr' ? ev.prAuc : ev.rocAuc;
            return (
              <div key={id} className="flex items-center gap-1.5">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-xs"
                  style={{ backgroundColor: MODEL_INFO[id].color }}
                />
                <span className={id === activeModel ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                  {MODEL_INFO[id].shortName}
                </span>
                <span className="font-mono tabular-nums text-slate-500">
                  {auc.toFixed(3)}
                </span>
              </div>
            );
          })}
        </div>
        <span className="text-slate-400 font-mono tabular-nums">
          {mode === 'pr'
            ? `${lang === 'fr' ? 'Base' : 'Baseline'}: ${(fraudRate * 100).toFixed(1)}%`
            : 'Random: 0.500'}
        </span>
      </div>
    </div>
  );
};

/* ============================================================================
 * 2. IMBALANCE & RESAMPLING DISTRIBUTION VISUALIZER
 * ========================================================================== */
interface ImbalanceVisualizerProps {
  resampling: ResamplingSummary;
  lang: Language;
}

export const ImbalanceVisualizer: React.FC<ImbalanceVisualizerProps> = ({ resampling, lang }) => {
  const origTotal = Math.max(1, resampling.originalTrainTotal);
  const resTotal = Math.max(1, resampling.resampledTotal);

  const origLegitPct = (resampling.originalTrainLegit / origTotal) * 100;
  const origFraudPct = (resampling.originalTrainFraud / origTotal) * 100;

  const realFraudInResampled = resampling.resampledFraud - resampling.syntheticCreated;
  const resLegitPct = (resampling.resampledLegit / resTotal) * 100;
  const resRealFraudPct = (realFraudInResampled / resTotal) * 100;
  const resSynthFraudPct = (resampling.syntheticCreated / resTotal) * 100;

  return (
    <div className="space-y-4">
      <div>
        <div className="mb-1.5 flex items-baseline justify-between text-xs">
          <span className="font-medium text-slate-700">
            {lang === 'fr' ? 'Jeu d’entraînement brut' : 'Raw Stratified Training Split'}
          </span>
          <span className="font-mono tabular-nums text-slate-500">
            {resampling.originalTrainLegit} {lang === 'fr' ? 'légitimes' : 'legit'} ·{' '}
            <span className="text-red-600 font-medium">
              {resampling.originalTrainFraud} {lang === 'fr' ? 'fraudes' : 'fraud'} ({origFraudPct.toFixed(1)}%)
            </span>
          </span>
        </div>
        <div className="flex h-6 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100">
          <div
            style={{ width: `${origLegitPct}%` }}
            className="bg-slate-300 transition-all duration-200"
            title={`Legitimate: ${resampling.originalTrainLegit}`}
          />
          <div
            style={{ width: `${Math.max(1.5, origFraudPct)}%` }}
            className="bg-red-600 transition-all duration-200"
            title={`Fraud: ${resampling.originalTrainFraud}`}
          />
        </div>
      </div>

      <div>
        <div className="mb-1.5 flex items-baseline justify-between text-xs">
          <span className="font-medium text-slate-700">
            {lang === 'fr' ? 'Après traitement du déséquilibre' : 'After Imbalance Strategy'}
          </span>
          <span className="font-mono tabular-nums text-slate-500">
            {resampling.resampledLegit} {lang === 'fr' ? 'légitimes' : 'legit'} ·{' '}
            <span className="text-red-600 font-medium">
              {realFraudInResampled} {lang === 'fr' ? 'réelles' : 'real'}
            </span>
            {resampling.syntheticCreated > 0 && (
              <>
                {' · '}
                <span className="text-amber-600 font-medium">
                  +{resampling.syntheticCreated} SMOTE
                </span>
              </>
            )}
            {resampling.minorityWeight > 1 && (
              <>
                {' · '}
                <span className="text-blue-600 font-medium">
                  {resampling.minorityWeight}x {lang === 'fr' ? 'poids' : 'weight'}
                </span>
              </>
            )}
          </span>
        </div>
        <div className="flex h-6 w-full overflow-hidden rounded-md border border-slate-200 bg-slate-100">
          <div
            style={{ width: `${resLegitPct}%` }}
            className="bg-slate-300 transition-all duration-200"
          />
          <div
            style={{ width: `${Math.max(1.5, resRealFraudPct)}%` }}
            className="bg-red-600 transition-all duration-200"
          />
          {resampling.syntheticCreated > 0 && (
            <div
              style={{ width: `${resSynthFraudPct}%` }}
              className="bg-amber-500 transition-all duration-200"
            />
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-slate-500">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-slate-300" />
          {lang === 'fr' ? 'Légitime (Classe 0)' : 'Legitimate (Class 0)'}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-red-600" />
          {lang === 'fr' ? 'Fraude réelle (Classe 1)' : 'Real Fraud (Class 1)'}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-amber-500" />
          {lang === 'fr' ? 'Synthétique SMOTE' : 'SMOTE Synthetic'}
        </span>
      </div>
    </div>
  );
};

/* ============================================================================
 * 3. CONFUSION MATRIX 2x2 GRID
 * ========================================================================== */
interface ConfusionProps {
  evaluation: ModelEvaluation;
  lang: Language;
}

export const ConfusionMatrixGrid: React.FC<ConfusionProps> = ({ evaluation, lang }) => {
  const { tp, fp, fn, tn } = evaluation.confusion;
  const total = tp + fp + fn + tn || 1;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 gap-2 text-xs">
        <div />
        <div className="text-center font-medium text-slate-500 pb-1">
          {lang === 'fr' ? 'Prédit Légitime' : 'Pred. Legitimate'}
        </div>
        <div className="text-center font-medium text-slate-500 pb-1">
          {lang === 'fr' ? 'Prédit Fraude' : 'Pred. Fraud'}
        </div>

        {/* Row 1: Actual Legit */}
        <div className="flex items-center justify-end pr-2 font-medium text-slate-600 text-right">
          {lang === 'fr' ? 'Réel Légitime' : 'Actual Legit'}
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <div className="text-[11px] text-slate-500">TN · {lang === 'fr' ? 'Autorisée' : 'Cleared'}</div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">{tn}</div>
          <div className="font-mono text-[11px] tabular-nums text-slate-500">
            {((tn / total) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3">
          <div className="text-[11px] text-amber-800">FP · {lang === 'fr' ? 'Fausse alerte' : 'False Alarm'}</div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-amber-900">{fp}</div>
          <div className="font-mono text-[11px] tabular-nums text-amber-700">
            -${evaluation.falsePositiveCostUsd.toLocaleString()} {lang === 'fr' ? 'coût' : 'cost'}
          </div>
        </div>

        {/* Row 2: Actual Fraud */}
        <div className="flex items-center justify-end pr-2 font-medium text-slate-600 text-right">
          {lang === 'fr' ? 'Réelle Fraude' : 'Actual Fraud'}
        </div>
        <div className="rounded-lg border border-red-200 bg-red-50/70 p-3">
          <div className="text-[11px] text-red-800">FN · {lang === 'fr' ? 'Fraude ratée' : 'Missed Fraud'}</div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-red-900">{fn}</div>
          <div className="font-mono text-[11px] tabular-nums text-red-700">
            -${Math.round(evaluation.missedFraudLossUsd).toLocaleString()} {lang === 'fr' ? 'perte' : 'loss'}
          </div>
        </div>
        <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 p-3">
          <div className="text-[11px] text-emerald-800">TP · {lang === 'fr' ? 'Fraude bloquée' : 'Caught Fraud'}</div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-emerald-900">{tp}</div>
          <div className="font-mono text-[11px] tabular-nums text-emerald-700">
            +${Math.round(evaluation.fraudSavingsUsd).toLocaleString()} {lang === 'fr' ? 'sauvé' : 'saved'}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs text-slate-600 font-mono tabular-nums">
        <span>F1: {evaluation.f1.toFixed(3)}</span>
        <span>MCC: {evaluation.mcc.toFixed(3)}</span>
        <span>
          {lang === 'fr' ? 'Exactitude' : 'Accuracy'}: {(evaluation.accuracy * 100).toFixed(1)}%
        </span>
        <span>
          {lang === 'fr' ? 'Bal. Acc' : 'Balanced Acc'}: {(evaluation.balancedAccuracy * 100).toFixed(1)}%
        </span>
      </div>
    </div>
  );
};

/* ============================================================================
 * 4. FEATURE IMPORTANCE HORIZONTAL BAR CHART
 * ========================================================================== */
interface FeatureImportanceProps {
  evaluation: ModelEvaluation;
  lang: Language;
}

export const FeatureDriversChart: React.FC<FeatureImportanceProps> = ({ evaluation, lang }) => {
  const maxImp = Math.max(0.01, ...evaluation.featureImportances.map((f) => f.importance));
  const color = MODEL_INFO[evaluation.modelId].color;

  return (
    <div className="space-y-2.5">
      {evaluation.featureImportances.map((item) => {
        const meta = FEATURE_METADATA.find((m) => m.key === item.feature);
        const label = lang === 'fr' ? meta?.labelFr ?? item.feature : meta?.labelEn ?? item.feature;
        const pct = (item.importance / maxImp) * 100;
        const sign =
          item.signedWeight !== undefined ? (item.signedWeight >= 0 ? '+' : '−') : null;

        return (
          <div key={item.feature} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700">{label}</span>
              <span className="font-mono tabular-nums text-slate-500">
                {sign && (
                  <span
                    className={
                      item.signedWeight! >= 0 ? 'text-red-600 mr-1.5' : 'text-emerald-700 mr-1.5'
                    }
                  >
                    {sign}w
                  </span>
                )}
                {(item.importance * 100).toFixed(1)}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-sm bg-slate-100">
              <div
                className="h-full rounded-sm transition-all duration-200"
                style={{ width: `${Math.max(2, pct)}%`, backgroundColor: color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};

/* ============================================================================
 * 5. ANOMALY SCORE VS AMOUNT SCATTER PLOT
 * ========================================================================== */
interface ScatterProps {
  records: TransactionRecord[];
  evaluation: ModelEvaluation;
  lang: Language;
  onSelectTransaction: (record: TransactionRecord) => void;
}

export const AnomalyScatterPlot: React.FC<ScatterProps> = ({
  records,
  evaluation,
  lang,
  onSelectTransaction,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const w = 520;
  const h = 250;
  const pad = { top: 16, right: 20, bottom: 36, left: 46 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const maxLogAmt = Math.log10(Math.max(100, ...records.map((r) => r.features.amount + 1)));
  const toX = (amt: number) => {
    const l = Math.log10(Math.max(1, amt + 1));
    return pad.left + Math.min(1, l / maxLogAmt) * plotW;
  };
  const toY = (score: number) => pad.top + (1 - score) * plotH;

  // Render up to 350 points cleanly (always keeping all fraud + FP points)
  const displayIndices: number[] = [];
  records.forEach((r, idx) => {
    const pred = evaluation.predictions[idx];
    if (r.isFraud === 1 || pred === 1 || idx % 2 === 0) {
      displayIndices.push(idx);
    }
  });
  const limitedIndices = displayIndices.slice(0, 360);

  return (
    <div className="relative w-full">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((s) => (
          <g key={s}>
            <line
              x1={pad.left}
              y1={toY(s)}
              x2={w - pad.right}
              y2={toY(s)}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <text
              x={pad.left - 8}
              y={toY(s) + 3.5}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {s.toFixed(2)}
            </text>
          </g>
        ))}

        {[10, 50, 250, 1000, 3500].map((amt) => {
          const x = toX(amt);
          if (x > w - pad.right) return null;
          return (
            <g key={amt}>
              <line x1={x} y1={pad.top} x2={x} y2={h - pad.bottom} stroke="#f1f5f9" strokeWidth={1} />
              <text
                x={x}
                y={h - pad.bottom + 14}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                ${amt}
              </text>
            </g>
          );
        })}

        {/* Threshold line */}
        <line
          x1={pad.left}
          y1={toY(evaluation.threshold)}
          x2={w - pad.right}
          y2={toY(evaluation.threshold)}
          stroke="#0f172a"
          strokeDasharray="5 4"
          strokeWidth={1.5}
        />
        <text
          x={w - pad.right - 4}
          y={toY(evaluation.threshold) - 5}
          textAnchor="end"
          className="fill-slate-900 text-[10px] font-mono font-medium"
        >
          τ = {evaluation.threshold.toFixed(2)}
        </text>

        {/* Legitimate first, Fraud on top */}
        {limitedIndices
          .filter((idx) => records[idx].isFraud === 0)
          .map((idx) => {
            const r = records[idx];
            const score = evaluation.scores[idx];
            const isFp = evaluation.predictions[idx] === 1;
            return (
              <circle
                key={r.id}
                cx={toX(r.features.amount)}
                cy={toY(score)}
                r={hoveredIdx === idx ? 5 : isFp ? 3.5 : 2.6}
                fill={isFp ? '#d97706' : '#94a3b8'}
                fillOpacity={isFp ? 0.85 : 0.45}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
                onClick={() => onSelectTransaction(r)}
              />
            );
          })}

        {limitedIndices
          .filter((idx) => records[idx].isFraud === 1)
          .map((idx) => {
            const r = records[idx];
            const score = evaluation.scores[idx];
            const caught = evaluation.predictions[idx] === 1;
            return (
              <circle
                key={r.id}
                cx={toX(r.features.amount)}
                cy={toY(score)}
                r={hoveredIdx === idx ? 6 : 4.2}
                fill={caught ? '#dc2626' : '#7f1d1d'}
                stroke="#ffffff"
                strokeWidth={1}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
                onClick={() => onSelectTransaction(r)}
              />
            );
          })}

        <text
          x={pad.left + plotW / 2}
          y={h - 4}
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-medium"
        >
          {lang === 'fr' ? 'Montant (échelle log USD)' : 'Transaction Amount (Log USD)'}
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-slate-600 text-[11px] font-medium"
        >
          {lang === 'fr' ? 'Score de Risque' : 'Model Risk Score'}
        </text>
      </svg>

      {/* Hover readout or legend */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs text-slate-600">
        {hoveredIdx !== null ? (
          <div className="font-mono tabular-nums text-slate-800">
            {records[hoveredIdx].id} · {records[hoveredIdx].merchant} · $
            {records[hoveredIdx].features.amount.toFixed(2)} · Score{' '}
            {evaluation.scores[hoveredIdx].toFixed(3)} ·{' '}
            {records[hoveredIdx].isFraud === 1 ? 'Fraud' : 'Legit'}
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-4">
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
              {lang === 'fr' ? 'Légitime (TN)' : 'Legitimate (TN)'}
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-600" />
              {lang === 'fr' ? 'Fausse alerte (FP)' : 'False Alarm (FP)'}
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-red-600" />
              {lang === 'fr' ? 'Fraude détectée (TP)' : 'Caught Fraud (TP)'}
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-red-950" />
              {lang === 'fr' ? 'Fraude ratée (FN)' : 'Missed Fraud (FN)'}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
