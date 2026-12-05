import React, { useMemo, useRef, useState } from 'react';
import {
  Download,
  Menu,
  RefreshCw,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import {
  AnomalyScatterPlot,
  ConfusionMatrixGrid,
  FeatureDriversChart,
  ImbalanceVisualizer,
  ModelCurveChart,
} from './components/Charts';
import { LiveScorer } from './components/LiveScorer';
import { ModelComparisonView } from './components/ModelComparisonView';
import { TransactionTable } from './components/TransactionTable';
import { getCopy, MODEL_INFO, STRATEGY_INFO } from './i18n/translations';
import { generateImbalancedDataset, parseCustomCsv } from './ml/dataset';
import { evaluateAtThreshold, runDetectionPipeline } from './ml/metrics';
import {
  ImbalanceStrategy,
  Language,
  ModelId,
  TransactionRecord,
} from './ml/types';

type ViewTab = 'overview' | 'models' | 'transactions' | 'scorer';

const DEFAULT_THRESHOLDS: Record<ModelId, number> = {
  logistic_regression: 0.5,
  random_forest: 0.45,
  isolation_forest: 0.56,
};

export default function App() {
  const [lang, setLang] = useState<Language>('en');
  const [activeView, setActiveView] = useState<ViewTab>('overview');
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [seed, setSeed] = useState(4207);
  const [fraudRate, setFraudRate] = useState(0.025);
  const [customRecords, setCustomRecords] = useState<TransactionRecord[] | null>(null);
  const [customDatasetName, setCustomDatasetName] = useState<string>('');
  const [csvError, setCsvError] = useState<string | null>(null);

  const [strategy, setStrategy] = useState<ImbalanceStrategy>('smote');
  const [activeModel, setActiveModel] = useState<ModelId>('random_forest');
  const [thresholds, setThresholds] = useState<Record<ModelId, number>>(DEFAULT_THRESHOLDS);
  const [curveMode, setCurveMode] = useState<'pr' | 'roc'>('pr');
  const [selectedTx, setSelectedTx] = useState<TransactionRecord | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const copy = getCopy(lang);

  // 1. Source records
  const records = useMemo(() => {
    if (customRecords) return customRecords;
    return generateImbalancedDataset(1400, fraudRate, seed);
  }, [customRecords, fraudRate, seed]);

  const datasetLabel = customRecords
    ? customDatasetName
    : `CardAuth-1400 (${(fraudRate * 100).toFixed(1)}% fraud)`;

  // 2. Train & evaluate models when dataset, strategy, or seed changes
  const trainedRun = useMemo(() => {
    return runDetectionPipeline(records, datasetLabel, strategy, DEFAULT_THRESHOLDS, seed);
  }, [records, datasetLabel, strategy, seed]);

  // 3. Recompute threshold-dependent metrics instantaneously without retraining
  const evaluatedModels = useMemo(() => {
    const out = { ...trainedRun.models };
    (['logistic_regression', 'random_forest', 'isolation_forest'] as ModelId[]).forEach((id) => {
      const base = trainedRun.models[id];
      out[id] = evaluateAtThreshold(
        id,
        trainedRun.testRecords,
        base.scores,
        thresholds[id],
        base.featureImportances,
        base.trainingTimeMs,
        {
          rocAuc: base.rocAuc,
          prAuc: base.prAuc,
          rocCurve: base.rocCurve,
          prCurve: base.prCurve,
        }
      );
    });
    return out;
  }, [trainedRun, thresholds]);

  const activeEval = evaluatedModels[activeModel];

  const handleUploadCsv = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCsvError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? '');
        const parsed = parseCustomCsv(text);
        setCustomRecords(parsed);
        setCustomDatasetName(file.name);
        setSelectedTx(null);
      } catch (err) {
        setCsvError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleExportPredictions = () => {
    const headers = [
      'TransactionID',
      'Timestamp',
      'Merchant',
      'Category',
      'Country',
      'Amount',
      'ActualFraud',
      'LogReg_Score',
      'RandomForest_Score',
      'IsolationForest_Score',
      'ActiveModel_Flagged',
    ];
    const lines = [headers.join(',')];
    trainedRun.testRecords.forEach((r, idx) => {
      lines.push(
        [
          r.id,
          r.timestamp,
          `"${r.merchant.replace(/"/g, '""')}"`,
          `"${r.category.replace(/"/g, '""')}"`,
          r.country,
          r.features.amount.toFixed(2),
          r.isFraud,
          evaluatedModels.logistic_regression.scores[idx].toFixed(4),
          evaluatedModels.random_forest.scores[idx].toFixed(4),
          evaluatedModels.isolation_forest.scores[idx].toFixed(4),
          activeEval.predictions[idx],
        ].join(',')
      );
    });
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `fraud_predictions_${activeModel}_${strategy}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRetrain = () => {
    setSeed((s) => s + 13);
    setSelectedTx(null);
  };

  const handleSelectScatterTx = (record: TransactionRecord) => {
    setSelectedTx(record);
    setActiveView('transactions');
  };

  const sidebarContent = (
    <div className="flex h-full flex-col gap-6 p-5 text-sm">
      {/* Dataset & Skew Controls */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-slate-900">{copy.datasetLabel}</span>
          <span className="font-mono text-xs tabular-nums text-slate-500">
            {trainedRun.totalCount} tx
          </span>
        </div>

        {!customRecords ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs text-slate-600">
              <span>{copy.fraudRateLabel}</span>
              <span className="font-mono font-semibold tabular-nums text-red-600">
                {(fraudRate * 100).toFixed(1)}%
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1 rounded-lg bg-slate-100 p-1">
              {[0.015, 0.025, 0.05, 0.08].map((rate) => (
                <button
                  key={rate}
                  type="button"
                  onClick={() => setFraudRate(rate)}
                  className={`min-h-[32px] rounded-md font-mono text-xs tabular-nums transition-colors ${
                    fraudRate === rate
                      ? 'bg-white font-semibold text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {(rate * 100).toFixed(1)}%
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-700">
            <div className="truncate font-medium">{customDatasetName}</div>
            <div className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-500">
              {(trainedRun.fraudRate * 100).toFixed(2)}% fraud · {trainedRun.testFraudCount} in test
            </div>
          </div>
        )}

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleUploadCsv}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex min-h-[38px] flex-1 items-center justify-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 whitespace-nowrap hover:bg-slate-50"
          >
            <Upload className="h-3.5 w-3.5 shrink-0" />
            {copy.uploadCsv}
          </button>
          {customRecords && (
            <button
              type="button"
              onClick={() => {
                setCustomRecords(null);
                setCsvError(null);
              }}
              className="min-h-[38px] rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 whitespace-nowrap hover:bg-slate-50"
            >
              {copy.resetData}
            </button>
          )}
        </div>
        {csvError && <p className="text-xs text-red-600">{csvError}</p>}
      </div>

      <div className="border-t border-slate-200" />

      {/* Imbalanced Dataset Strategy */}
      <div className="space-y-2.5">
        <div className="text-xs font-semibold text-slate-900">{copy.imbalanceLabel}</div>
        <div className="space-y-1.5">
          {(['none', 'smote', 'undersample', 'class_weight'] as ImbalanceStrategy[]).map(
            (strat) => {
              const active = strategy === strat;
              return (
                <button
                  key={strat}
                  type="button"
                  onClick={() => setStrategy(strat)}
                  className={`w-full rounded-md border px-3 py-2 text-left transition-colors ${
                    active
                      ? 'border-slate-900 bg-slate-900 text-white'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'
                  }`}
                >
                  <div className="text-xs font-medium">
                    {lang === 'fr' ? STRATEGY_INFO[strat].labelFr : STRATEGY_INFO[strat].labelEn}
                  </div>
                </button>
              );
            }
          )}
        </div>
        <p className="text-xs leading-relaxed text-slate-500">
          {lang === 'fr' ? STRATEGY_INFO[strategy].descFr : STRATEGY_INFO[strategy].descEn}
        </p>
      </div>

      <div className="border-t border-slate-200" />

      {/* Active Model & Threshold */}
      <div className="space-y-3">
        <div className="text-xs font-semibold text-slate-900">{copy.activeModelLabel}</div>
        <div className="space-y-1.5">
          {(['logistic_regression', 'random_forest', 'isolation_forest'] as ModelId[]).map(
            (id) => {
              const active = activeModel === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveModel(id)}
                  className={`flex w-full items-center justify-between rounded-md border px-3 py-2 text-left text-xs transition-colors ${
                    active
                      ? 'border-slate-900 bg-slate-50 font-semibold text-slate-900'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'
                  }`}
                >
                  <span className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 rounded-xs"
                      style={{ backgroundColor: MODEL_INFO[id].color }}
                    />
                    {MODEL_INFO[id].name}
                  </span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {evaluatedModels[id].prAuc.toFixed(2)}
                  </span>
                </button>
              );
            }
          )}
        </div>

        <div className="space-y-1.5 pt-1">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-700">{copy.thresholdLabel} (τ)</span>
            <span className="font-mono font-semibold tabular-nums text-slate-900">
              {thresholds[activeModel].toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.01}
            value={thresholds[activeModel]}
            onChange={(e) => {
              const val = parseFloat(e.target.value);
              setThresholds((prev) => ({ ...prev, [activeModel]: val }));
            }}
            className="h-2 w-full cursor-pointer accent-slate-900"
          />
          <div className="flex justify-between font-mono text-[11px] tabular-nums text-slate-400">
            <span>0.10 (High Recall)</span>
            <span>0.90 (High Prec.)</span>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* STRICT 3-ZONE TOP BAR CONTRACT */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-8 px-4 sm:px-6">
          {/* Zone 1: Single-element Brand wordmark */}
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => setMobileSidebarOpen((v) => !v)}
              aria-label="Toggle pipeline controls"
              className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-slate-200 text-slate-700 lg:hidden"
            >
              {mobileSidebarOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <a
              href="#overview"
              onClick={(e) => {
                e.preventDefault();
                setActiveView('overview');
              }}
              className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
            >
              FraudLens
            </a>
          </div>

          {/* Zone 2: 4 single-line text nav links */}
          <nav className="hidden md:flex items-center gap-6 text-sm font-medium">
            {(
              [
                ['overview', copy.navOverview],
                ['models', copy.navModels],
                ['transactions', copy.navTransactions],
                ['scorer', copy.navScorer],
              ] as [ViewTab, string][]
            ).map(([tab, label]) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveView(tab)}
                className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                  activeView === tab
                    ? 'border-slate-900 text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={handleRetrain}
              className="inline-flex min-h-[40px] items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-xs font-medium text-white whitespace-nowrap shrink-0 transition-colors hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5 shrink-0" />
              {copy.retrainBtn}
            </button>
          </div>
        </div>
      </header>

      {/* Mobile navigation strip */}
      <div className="flex items-center gap-1 overflow-x-auto border-b border-slate-200 bg-white px-4 py-2 md:hidden">
        {(
          [
            ['overview', copy.navOverview],
            ['models', copy.navModels],
            ['transactions', copy.navTransactions],
            ['scorer', copy.navScorer],
          ] as [ViewTab, string][]
        ).map(([tab, label]) => (
          <button
            key={tab}
            type="button"
            onClick={() => setActiveView(tab)}
            className={`min-h-[36px] rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${
              activeView === tab
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Main Workspace Container */}
      <div className="mx-auto flex w-full max-w-[1440px] flex-1">
        {/* Desktop Sidebar */}
        <aside className="hidden w-[264px] shrink-0 border-r border-slate-200 bg-white lg:block">
          {sidebarContent}
        </aside>

        {/* Mobile Drawer Sidebar */}
        {mobileSidebarOpen && (
          <div className="fixed inset-0 z-40 flex lg:hidden">
            <div className="w-[280px] max-w-[85vw] overflow-y-auto border-r border-slate-200 bg-white">
              <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3">
                <span className="inline-flex items-center gap-2 text-xs font-semibold text-slate-900">
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Pipeline Controls
                </span>
                <button
                  type="button"
                  onClick={() => setMobileSidebarOpen(false)}
                  className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              {sidebarContent}
            </div>
            <div
              className="flex-1 bg-slate-900/30"
              onClick={() => setMobileSidebarOpen(false)}
            />
          </div>
        )}

        {/* Primary Viewport */}
        <main className="min-w-0 flex-1 p-5 sm:p-7 space-y-7">
          {/* Workspace Context Toolbar */}
          <div className="flex flex-col gap-4 border-b border-slate-200 pb-5 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span>{datasetLabel}</span>
                <span aria-hidden="true">·</span>
                <span>
                  {lang === 'fr' ? STRATEGY_INFO[strategy].labelFr : STRATEGY_INFO[strategy].labelEn}
                </span>
                <span aria-hidden="true">·</span>
                <span>{MODEL_INFO[activeModel].name}</span>
              </div>
              <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl [text-wrap:balance]">
                Credit Card Fraud Detection
              </h1>
              <p className="mt-1 text-sm text-slate-600">{copy.subtitle}</p>
            </div>

            <div className="flex flex-wrap items-center gap-3 shrink-0">
              <div className="inline-flex items-center rounded-lg border border-slate-200 bg-slate-100 p-1">
                <button
                  type="button"
                  onClick={() => setLang('en')}
                  className={`min-h-[32px] rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap ${
                    lang === 'en' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  EN
                </button>
                <button
                  type="button"
                  onClick={() => setLang('fr')}
                  className={`min-h-[32px] rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap ${
                    lang === 'fr' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  FR
                </button>
              </div>

              <button
                type="button"
                onClick={handleExportPredictions}
                className="inline-flex min-h-[40px] items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 whitespace-nowrap shrink-0 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5 shrink-0" />
                {copy.exportReport}
              </button>
            </div>
          </div>

          {/* 4-Column KPI Strip */}
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">{copy.kpiPrAuc}</div>
              <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {activeEval.prAuc.toFixed(3)}
              </div>
              <div className="mt-1 font-mono text-xs tabular-nums text-slate-500">
                ROC-AUC {activeEval.rocAuc.toFixed(3)} · F1 {activeEval.f1.toFixed(3)}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">{copy.kpiRecall}</div>
              <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {(activeEval.recall * 100).toFixed(1)}%
              </div>
              <div className="mt-1 font-mono text-xs tabular-nums text-slate-500">
                {activeEval.confusion.tp}/{trainedRun.testFraudCount}{' '}
                {lang === 'fr' ? 'fraudes bloquées' : 'frauds caught'}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">{copy.kpiPrecision}</div>
              <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                {(activeEval.precision * 100).toFixed(1)}%
              </div>
              <div className="mt-1 font-mono text-xs tabular-nums text-slate-500">
                {activeEval.confusion.fp} {lang === 'fr' ? 'fausses alertes' : 'false positives'}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">{copy.kpiNetBenefit}</div>
              <div
                className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${
                  activeEval.netBenefitUsd >= 0 ? 'text-emerald-700' : 'text-red-600'
                }`}
              >
                {activeEval.netBenefitUsd >= 0 ? '+' : '-'}$
                {Math.abs(Math.round(activeEval.netBenefitUsd)).toLocaleString()}
              </div>
              <div className="mt-1 font-mono text-xs tabular-nums text-slate-500">
                ${Math.round(activeEval.fraudSavingsUsd).toLocaleString()}{' '}
                {lang === 'fr' ? 'sauvé' : 'prevented'} · $
                {Math.round(activeEval.missedFraudLossUsd).toLocaleString()}{' '}
                {lang === 'fr' ? 'raté' : 'missed'}
              </div>
            </div>
          </section>

          {/* View Switching */}
          {activeView === 'overview' && (
            <div className="space-y-6">
              {/* Imbalanced Datasets Educational Insight */}
              <div className="flex flex-col gap-3 rounded-lg border border-slate-200 bg-white px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h2 className="font-display text-sm font-semibold text-slate-900">
                    {copy.accuracyTrapTitle}
                  </h2>
                  <p className="mt-0.5 text-xs leading-relaxed text-slate-600 max-w-3xl">
                    {copy.accuracyTrapBody}
                  </p>
                </div>
                <div className="flex items-center gap-5 shrink-0 font-mono text-xs tabular-nums">
                  <div>
                    <div className="text-slate-400">
                      {lang === 'fr' ? 'Exactitude' : 'Accuracy'}
                    </div>
                    <div className="text-base font-semibold text-slate-700">
                      {(activeEval.accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">MCC</div>
                    <div className="text-base font-semibold text-slate-900">
                      {activeEval.mcc.toFixed(3)}
                    </div>
                  </div>
                </div>
              </div>

              {/* Row 1: Evaluation Curves + Confusion Matrix & Imbalance */}
              <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                <div className="xl:col-span-7 rounded-lg border border-slate-200 bg-white p-5">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <h2 className="font-display text-base font-semibold text-slate-900">
                      {copy.curveSectionTitle}
                    </h2>
                    <div className="inline-flex items-center rounded-lg bg-slate-100 p-1">
                      <button
                        type="button"
                        onClick={() => setCurveMode('pr')}
                        className={`min-h-[32px] rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap ${
                          curveMode === 'pr'
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {copy.prCurveTab}
                      </button>
                      <button
                        type="button"
                        onClick={() => setCurveMode('roc')}
                        className={`min-h-[32px] rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap ${
                          curveMode === 'roc'
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {copy.rocCurveTab}
                      </button>
                    </div>
                  </div>
                  <ModelCurveChart
                    models={evaluatedModels}
                    activeModel={activeModel}
                    mode={curveMode}
                    fraudRate={trainedRun.fraudRate}
                    lang={lang}
                  />
                </div>

                <div className="xl:col-span-5 flex flex-col gap-6">
                  <div className="rounded-lg border border-slate-200 bg-white p-5">
                    <h2 className="mb-3 font-display text-base font-semibold text-slate-900">
                      {copy.imbalanceTitle}
                    </h2>
                    <ImbalanceVisualizer resampling={trainedRun.resampling} lang={lang} />
                  </div>

                  <div className="rounded-lg border border-slate-200 bg-white p-5">
                    <div className="mb-3 flex items-baseline justify-between">
                      <h2 className="font-display text-base font-semibold text-slate-900">
                        {copy.confusionTitle}
                      </h2>
                      <span className="font-mono text-xs tabular-nums text-slate-500">
                        {MODEL_INFO[activeModel].shortName} · τ={activeEval.threshold.toFixed(2)}
                      </span>
                    </div>
                    <ConfusionMatrixGrid evaluation={activeEval} lang={lang} />
                  </div>
                </div>
              </div>

              {/* Row 2: Feature Drivers + Scatter Plot */}
              <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
                <div className="xl:col-span-5 rounded-lg border border-slate-200 bg-white p-5">
                  <div className="mb-4 flex items-baseline justify-between">
                    <h2 className="font-display text-base font-semibold text-slate-900">
                      {copy.driversTitle}
                    </h2>
                    <span className="text-xs text-slate-500">{MODEL_INFO[activeModel].name}</span>
                  </div>
                  <FeatureDriversChart evaluation={activeEval} lang={lang} />
                </div>

                <div className="xl:col-span-7 rounded-lg border border-slate-200 bg-white p-5">
                  <div className="mb-3 flex items-baseline justify-between">
                    <h2 className="font-display text-base font-semibold text-slate-900">
                      {copy.scatterTitle}
                    </h2>
                    <span className="text-xs text-slate-500">
                      {lang === 'fr'
                        ? 'Cliquez sur un point pour inspecter'
                        : 'Click any point to inspect'}
                    </span>
                  </div>
                  <AnomalyScatterPlot
                    records={trainedRun.testRecords}
                    evaluation={activeEval}
                    lang={lang}
                    onSelectTransaction={handleSelectScatterTx}
                  />
                </div>
              </div>
            </div>
          )}

          {activeView === 'models' && (
            <ModelComparisonView
              models={evaluatedModels}
              activeModel={activeModel}
              onSelectModel={setActiveModel}
              strategy={strategy}
              lang={lang}
            />
          )}

          {activeView === 'transactions' && (
            <div className="space-y-4">
              <div>
                <h2 className="font-display text-xl font-semibold text-slate-900">
                  {copy.txStreamTitle}
                </h2>
                <p className="mt-1 text-sm text-slate-600">
                  {lang === 'fr'
                    ? 'Cliquez sur une ligne pour consulter le consensus des trois algorithmes et le vecteur comportemental.'
                    : 'Click any transaction row to inspect its three-model risk consensus and behavioral feature vector.'}
                </p>
              </div>
              <TransactionTable
                records={trainedRun.testRecords}
                models={evaluatedModels}
                activeModel={activeModel}
                lang={lang}
                selectedTx={selectedTx}
                onSelectTx={setSelectedTx}
              />
            </div>
          )}

          {activeView === 'scorer' && (
            <LiveScorer
              lang={lang}
              models={evaluatedModels}
              scoreSingle={trainedRun.trainedPredictors.scoreSingle}
            />
          )}
        </main>
      </div>
    </div>
  );
}
