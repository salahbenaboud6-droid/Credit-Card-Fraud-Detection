import React, { useMemo, useState } from 'react';
import { AlertTriangle, ShieldCheck } from 'lucide-react';
import { getCopy, MODEL_INFO } from '../i18n/translations';
import { FEATURE_METADATA } from '../ml/dataset';
import { Language, ModelEvaluation, ModelId, TransactionFeatures } from '../ml/types';

interface LiveScorerProps {
  lang: Language;
  models: Record<ModelId, ModelEvaluation>;
  scoreSingle: (modelId: ModelId, features: TransactionFeatures) => number;
}

const PRESETS: Record<
  'normal' | 'travel' | 'carding' | 'takeover',
  TransactionFeatures
> = {
  normal: {
    amount: 42.5,
    hour: 15,
    velocity1h: 1,
    geoDistanceKm: 4.2,
    merchantRisk: 0.12,
    deviceMismatch: 0.05,
    cvvMismatch: 0.02,
    ratioToAvg: 0.9,
  },
  travel: {
    amount: 310.0,
    hour: 19,
    velocity1h: 2,
    geoDistanceKm: 840.0,
    merchantRisk: 0.24,
    deviceMismatch: 0.21,
    cvvMismatch: 0.05,
    ratioToAvg: 2.3,
  },
  carding: {
    amount: 19.9,
    hour: 3,
    velocity1h: 11,
    geoDistanceKm: 1450.0,
    merchantRisk: 0.78,
    deviceMismatch: 0.89,
    cvvMismatch: 0.92,
    ratioToAvg: 1.4,
  },
  takeover: {
    amount: 2450.0,
    hour: 2,
    velocity1h: 6,
    geoDistanceKm: 3200.0,
    merchantRisk: 0.91,
    deviceMismatch: 0.94,
    cvvMismatch: 0.86,
    ratioToAvg: 8.5,
  },
};

const SLIDER_BOUNDS: Record<
  keyof TransactionFeatures,
  { min: number; max: number; step: number }
> = {
  amount: { min: 2, max: 4500, step: 5 },
  hour: { min: 0, max: 23, step: 1 },
  velocity1h: { min: 1, max: 16, step: 1 },
  geoDistanceKm: { min: 0, max: 5000, step: 10 },
  merchantRisk: { min: 0, max: 1, step: 0.01 },
  deviceMismatch: { min: 0, max: 1, step: 0.01 },
  cvvMismatch: { min: 0, max: 1, step: 0.01 },
  ratioToAvg: { min: 0.2, max: 15, step: 0.1 },
};

export const LiveScorer: React.FC<LiveScorerProps> = ({
  lang,
  models,
  scoreSingle,
}) => {
  const copy = getCopy(lang);
  const [features, setFeatures] = useState<TransactionFeatures>(PRESETS.takeover);

  const results = useMemo(() => {
    return (['logistic_regression', 'random_forest', 'isolation_forest'] as ModelId[]).map(
      (id) => {
        const score = scoreSingle(id, features);
        const threshold = models[id].threshold;
        const flagged = score >= threshold;
        return { id, score, threshold, flagged };
      }
    );
  }, [features, models, scoreSingle]);

  const flaggedCount = results.filter((r) => r.flagged).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="font-display text-xl font-semibold text-slate-900">
            {copy.scorerTitle}
          </h2>
          <p className="mt-1 text-sm text-slate-600">{copy.scorerSubtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(
            [
              ['normal', copy.presetNormal],
              ['travel', copy.presetTravel],
              ['carding', copy.presetCarding],
              ['takeover', copy.presetTakeover],
            ] as ['normal' | 'travel' | 'carding' | 'takeover', string][]
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setFeatures(PRESETS[key])}
              className="min-h-[38px] rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 whitespace-nowrap shrink-0 hover:bg-slate-50"
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Feature Sliders */}
        <div className="lg:col-span-7 rounded-lg border border-slate-200 bg-white p-5">
          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
            {FEATURE_METADATA.map((meta) => {
              const bounds = SLIDER_BOUNDS[meta.key];
              const value = features[meta.key];
              return (
                <div key={meta.key} className="space-y-1.5">
                  <div className="flex items-baseline justify-between text-xs">
                    <label
                      htmlFor={`scorer-${meta.key}`}
                      className="font-medium text-slate-800"
                    >
                      {lang === 'fr' ? meta.labelFr : meta.labelEn}
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-slate-900">
                      {meta.unit === '$' ? `$${value}` : `${value} ${meta.unit}`}
                    </span>
                  </div>
                  <input
                    id={`scorer-${meta.key}`}
                    type="range"
                    min={bounds.min}
                    max={bounds.max}
                    step={bounds.step}
                    value={value}
                    onChange={(e) =>
                      setFeatures((prev) => ({
                        ...prev,
                        [meta.key]: parseFloat(e.target.value),
                      }))
                    }
                    className="h-2 w-full cursor-pointer accent-slate-900"
                  />
                  <p className="text-[11px] text-slate-500">
                    {lang === 'fr' ? meta.descriptionFr : meta.descriptionEn}
                  </p>
                </div>
              );
            })}
          </div>
        </div>

        {/* Live 3-Model Inference Output */}
        <div className="lg:col-span-5 space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <span className="text-xs font-medium text-slate-500">
                {lang === 'fr' ? 'Décision Ensemble (Vote)' : 'Ensemble Consensus Verdict'}
              </span>
              <span className="font-mono text-xs tabular-nums text-slate-500">
                {flaggedCount}/3 {lang === 'fr' ? 'alertes' : 'models flagged'}
              </span>
            </div>
            <div className="mt-4 flex items-center gap-3">
              {flaggedCount >= 2 ? (
                <AlertTriangle className="h-7 w-7 shrink-0 text-red-600" />
              ) : flaggedCount === 1 ? (
                <AlertTriangle className="h-7 w-7 shrink-0 text-amber-600" />
              ) : (
                <ShieldCheck className="h-7 w-7 shrink-0 text-emerald-600" />
              )}
              <div>
                <div className="font-display text-lg font-semibold text-slate-900">
                  {flaggedCount >= 2
                    ? lang === 'fr'
                      ? 'Transaction à Bloquer / Haute Suspicion'
                      : 'High-Risk Fraud Alert — Block & Challenge'
                    : flaggedCount === 1
                      ? lang === 'fr'
                        ? 'Revue Manuelle Recommandée (3DS)'
                        : 'Borderline Anomaly — Step-Up Verification'
                      : lang === 'fr'
                        ? 'Transaction Autorisée (Comportement Nominal)'
                        : 'Nominal Profile — Authorize Transaction'}
                </div>
                <div className="mt-0.5 text-xs text-slate-500">
                  {lang === 'fr'
                    ? 'Calculé en temps réel sur les paramètres entraînés actuels.'
                    : 'Computed in real time against currently trained model parameters.'}
                </div>
              </div>
            </div>
          </div>

          <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white">
            {results.map(({ id, score, threshold, flagged }) => (
              <div key={id} className="p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-medium text-slate-900">{MODEL_INFO[id].name}</div>
                    <div className="text-xs text-slate-500">
                      {lang === 'fr' ? MODEL_INFO[id].paradigmFr : MODEL_INFO[id].paradigmEn}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-mono text-lg font-semibold tabular-nums text-slate-900">
                      {(score * 100).toFixed(1)}%
                    </div>
                    <div
                      className={`text-xs font-medium ${
                        flagged ? 'text-red-600' : 'text-emerald-700'
                      }`}
                    >
                      {flagged ? copy.flagged : copy.cleared} (τ {threshold.toFixed(2)})
                    </div>
                  </div>
                </div>
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-sm bg-slate-100 relative">
                  <div
                    className="h-full transition-all duration-150"
                    style={{
                      width: `${Math.min(100, score * 100)}%`,
                      backgroundColor: flagged ? '#dc2626' : MODEL_INFO[id].color,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
