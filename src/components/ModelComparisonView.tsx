import React from 'react';
import { getCopy, MODEL_INFO, STRATEGY_INFO } from '../i18n/translations';
import { ImbalanceStrategy, Language, ModelEvaluation, ModelId } from '../ml/types';

interface ModelComparisonProps {
  models: Record<ModelId, ModelEvaluation>;
  activeModel: ModelId;
  onSelectModel: (id: ModelId) => void;
  strategy: ImbalanceStrategy;
  lang: Language;
}

export const ModelComparisonView: React.FC<ModelComparisonProps> = ({
  models,
  activeModel,
  onSelectModel,
  strategy,
  lang,
}) => {
  const copy = getCopy(lang);
  const ids: ModelId[] = ['logistic_regression', 'random_forest', 'isolation_forest'];

  const bestPrAuc = Math.max(...ids.map((id) => models[id].prAuc));
  const bestF1 = Math.max(...ids.map((id) => models[id].f1));

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-xl font-semibold text-slate-900">
          {copy.comparisonTitle}
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          {lang === 'fr' ? STRATEGY_INFO[strategy].labelFr : STRATEGY_INFO[strategy].labelEn} —{' '}
          {lang === 'fr' ? STRATEGY_INFO[strategy].descFr : STRATEGY_INFO[strategy].descEn}
        </p>
      </div>

      {/* Benchmark Matrix */}
      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
              <th className="py-3 pl-4 pr-3">Algorithm</th>
              <th className="px-3 py-3 text-right">PR-AUC</th>
              <th className="px-3 py-3 text-right">ROC-AUC</th>
              <th className="px-3 py-3 text-right">Recall (TPR)</th>
              <th className="px-3 py-3 text-right">Precision</th>
              <th className="px-3 py-3 text-right">F1-Score</th>
              <th className="px-3 py-3 text-right">MCC</th>
              <th className="px-3 py-3 text-right">Accuracy</th>
              <th className="px-3 py-3 text-right">Train (ms)</th>
              <th className="py-3 pl-3 pr-4 text-right">Net Savings</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {ids.map((id) => {
              const ev = models[id];
              const isSelected = id === activeModel;
              return (
                <tr
                  key={id}
                  onClick={() => onSelectModel(id)}
                  className={`h-12 cursor-pointer transition-colors ${
                    isSelected ? 'bg-slate-50 font-medium' : 'hover:bg-slate-50'
                  }`}
                >
                  <td className="py-2.5 pl-4 pr-3 whitespace-nowrap">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-xs"
                        style={{ backgroundColor: MODEL_INFO[id].color }}
                      />
                      <div>
                        <div className="text-slate-900 font-medium">{MODEL_INFO[id].name}</div>
                        <div className="text-xs text-slate-500">
                          {lang === 'fr' ? MODEL_INFO[id].paradigmFr : MODEL_INFO[id].paradigmEn}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td
                    className={`px-3 py-2.5 text-right font-mono tabular-nums ${
                      ev.prAuc === bestPrAuc ? 'font-semibold text-slate-900 underline decoration-slate-400 underline-offset-4' : 'text-slate-700'
                    }`}
                  >
                    {ev.prAuc.toFixed(3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                    {ev.rocAuc.toFixed(3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-900">
                    {(ev.recall * 100).toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                    {(ev.precision * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`px-3 py-2.5 text-right font-mono tabular-nums ${
                      ev.f1 === bestF1 ? 'font-semibold text-slate-900' : 'text-slate-700'
                    }`}
                  >
                    {ev.f1.toFixed(3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                    {ev.mcc.toFixed(3)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-500">
                    {(ev.accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-500">
                    {ev.trainingTimeMs} ms
                  </td>
                  <td
                    className={`py-2.5 pl-3 pr-4 text-right font-mono tabular-nums font-medium ${
                      ev.netBenefitUsd >= 0 ? 'text-emerald-700' : 'text-red-600'
                    }`}
                  >
                    {ev.netBenefitUsd >= 0 ? '+' : '-'}$
                    {Math.abs(Math.round(ev.netBenefitUsd)).toLocaleString()}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Model Architecture Cards */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        {ids.map((id) => {
          const ev = models[id];
          const isSelected = id === activeModel;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectModel(id)}
              className={`text-left rounded-lg border p-5 transition-colors ${
                isSelected
                  ? 'border-slate-900 bg-white'
                  : 'border-slate-200 bg-white hover:border-slate-300'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">
                  {lang === 'fr' ? MODEL_INFO[id].paradigmFr : MODEL_INFO[id].paradigmEn}
                </span>
                <span
                  className="h-2.5 w-2.5 rounded-xs"
                  style={{ backgroundColor: MODEL_INFO[id].color }}
                />
              </div>
              <h3 className="mt-2 font-display text-base font-semibold text-slate-900">
                {MODEL_INFO[id].name}
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                {lang === 'fr' ? MODEL_INFO[id].summaryFr : MODEL_INFO[id].summaryEn}
              </p>
              <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 font-mono text-xs tabular-nums">
                <div>
                  <div className="text-slate-400">TP</div>
                  <div className="font-semibold text-emerald-700">{ev.confusion.tp}</div>
                </div>
                <div>
                  <div className="text-slate-400">FP</div>
                  <div className="font-semibold text-amber-700">{ev.confusion.fp}</div>
                </div>
                <div>
                  <div className="text-slate-400">FN</div>
                  <div className="font-semibold text-red-600">{ev.confusion.fn}</div>
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
