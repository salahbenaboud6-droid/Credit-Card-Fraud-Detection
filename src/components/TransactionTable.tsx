import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Search,
  ShieldCheck,
  X,
} from 'lucide-react';
import { getCopy, MODEL_INFO } from '../i18n/translations';
import { FEATURE_METADATA } from '../ml/dataset';
import { Language, ModelEvaluation, ModelId, TransactionRecord } from '../ml/types';

interface TransactionTableProps {
  records: TransactionRecord[];
  models: Record<ModelId, ModelEvaluation>;
  activeModel: ModelId;
  lang: Language;
  selectedTx: TransactionRecord | null;
  onSelectTx: (tx: TransactionRecord | null) => void;
}

type FilterMode = 'all' | 'flagged' | 'fraud' | 'errors';

export const TransactionTable: React.FC<TransactionTableProps> = ({
  records,
  models,
  activeModel,
  lang,
  selectedTx,
  onSelectTx,
}) => {
  const copy = getCopy(lang);
  const [filter, setFilter] = useState<FilterMode>('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const pageSize = 15;

  const activeEval = models[activeModel];

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return records
      .map((r, idx) => ({
        record: r,
        idx,
        score: activeEval.scores[idx],
        pred: activeEval.predictions[idx],
        lrScore: models.logistic_regression.scores[idx],
        rfScore: models.random_forest.scores[idx],
        isoScore: models.isolation_forest.scores[idx],
      }))
      .filter((item) => {
        if (filter === 'flagged' && item.pred !== 1) return false;
        if (filter === 'fraud' && item.record.isFraud !== 1) return false;
        if (filter === 'errors' && item.pred === item.record.isFraud) return false;
        if (q) {
          const hay =
            `${item.record.id} ${item.record.merchant} ${item.record.category} ${item.record.country}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => b.score - a.score);
  }, [records, activeEval, models, filter, search]);

  const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const pagedRows = rows.slice(safePage * pageSize, (safePage + 1) * pageSize);

  const selectedIndex = selectedTx
    ? records.findIndex((r) => r.id === selectedTx.id)
    : -1;

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          {(
            [
              ['all', copy.filterAll],
              ['flagged', copy.filterFlagged],
              ['fraud', copy.filterFraud],
              ['errors', copy.filterErrors],
            ] as [FilterMode, string][]
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => {
                setFilter(key);
                setPage(0);
              }}
              className={`min-h-[34px] rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                filter === key
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
            placeholder={copy.searchPlaceholder}
            className="h-10 w-full rounded-lg border border-slate-200 bg-white pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-900 focus:outline-none"
          />
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
              <th className="py-2.5 pl-4 pr-3 whitespace-nowrap">Transaction</th>
              <th className="px-3 py-2.5 whitespace-nowrap">Merchant / Category</th>
              <th className="px-3 py-2.5 text-right whitespace-nowrap">Amount</th>
              <th className="px-3 py-2.5 text-right whitespace-nowrap">Vel. 1h</th>
              <th className="px-3 py-2.5 text-right whitespace-nowrap">Geo</th>
              <th className="px-3 py-2.5 text-right whitespace-nowrap">
                {MODEL_INFO[activeModel].shortName}
              </th>
              <th className="px-3 py-2.5 whitespace-nowrap">Model Decision</th>
              <th className="py-2.5 pl-3 pr-4 whitespace-nowrap">Ground Truth</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {pagedRows.length === 0 ? (
              <tr>
                <td colSpan={8} className="py-10 text-center text-sm text-slate-500">
                  {lang === 'fr'
                    ? 'Aucune transaction ne correspond aux filtres sélectionnés.'
                    : 'No transactions match the current filter criteria.'}
                </td>
              </tr>
            ) : (
              pagedRows.map(({ record, score, pred }) => {
                const isSelected = selectedTx?.id === record.id;
                const isError = pred !== record.isFraud;
                return (
                  <tr
                    key={record.id}
                    onClick={() => onSelectTx(record)}
                    className={`h-11 cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-slate-100'
                        : isError
                          ? 'bg-amber-50/40 hover:bg-amber-50/80'
                          : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2 pl-4 pr-3 font-mono text-xs text-slate-700 whitespace-nowrap tabular-nums">
                      {record.id}
                      <span className="ml-2 text-slate-400">*{record.cardLast4}</span>
                    </td>
                    <td className="px-3 py-2 text-slate-800 whitespace-nowrap">
                      <span className="font-medium">{record.merchant}</span>
                      <span className="mx-1.5 text-slate-300">·</span>
                      <span className="text-xs text-slate-500">
                        {record.category} · {record.country}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-xs font-medium text-slate-900 whitespace-nowrap tabular-nums">
                      ${record.features.amount.toFixed(2)}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-xs text-slate-600 whitespace-nowrap tabular-nums">
                      {record.features.velocity1h}/h
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-xs text-slate-600 whitespace-nowrap tabular-nums">
                      {record.features.geoDistanceKm.toFixed(0)} km
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-xs font-semibold whitespace-nowrap tabular-nums">
                      <span
                        className={
                          pred === 1 ? 'text-red-600' : 'text-slate-700'
                        }
                      >
                        {(score * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-3 py-2 text-xs whitespace-nowrap">
                      {pred === 1 ? (
                        <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          {copy.flagged}
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-slate-600">
                          <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                          {copy.cleared}
                        </span>
                      )}
                    </td>
                    <td className="py-2 pl-3 pr-4 text-xs whitespace-nowrap">
                      <span
                        className={
                          record.isFraud === 1
                            ? 'font-semibold text-red-700'
                            : 'text-slate-500'
                        }
                      >
                        {record.isFraud === 1 ? copy.actualFraud : copy.actualLegit}
                      </span>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span className="font-mono tabular-nums">
          {rows.length} {lang === 'fr' ? 'transactions filtrées' : 'filtered records'} ·{' '}
          {lang === 'fr' ? 'Page' : 'Page'} {safePage + 1}/{totalPages}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={safePage === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            {lang === 'fr' ? 'Préc.' : 'Prev'}
          </button>
          <button
            type="button"
            disabled={safePage >= totalPages - 1}
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
          >
            {lang === 'fr' ? 'Suiv.' : 'Next'}
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Transaction Detail Inspector Drawer/Panel */}
      {selectedTx && selectedIndex !== -1 && (
        <div className="rounded-lg border border-slate-300 bg-white p-5">
          <div className="flex items-start justify-between gap-4 border-b border-slate-100 pb-4">
            <div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                {selectedTx.id} · Card *{selectedTx.cardLast4} · {selectedTx.country} ·{' '}
                {new Date(selectedTx.timestamp).toUTCString().slice(0, 22)}
              </div>
              <h3 className="mt-1 font-display text-lg font-semibold text-slate-900">
                {selectedTx.merchant} — ${selectedTx.features.amount.toFixed(2)}
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onSelectTx(null)}
              aria-label="Close inspector"
              className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-slate-200 text-slate-500 hover:bg-slate-50 hover:text-slate-900"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* 3-Model Score Consensus */}
            <div>
              <div className="mb-2.5 text-xs font-medium text-slate-500">
                {lang === 'fr' ? 'Consensus des 3 modèles' : 'Three-Model Scoring Consensus'}
              </div>
              <div className="divide-y divide-slate-100 border border-slate-200 rounded-lg">
                {(['logistic_regression', 'random_forest', 'isolation_forest'] as ModelId[]).map(
                  (id) => {
                    const ev = models[id];
                    const score = ev.scores[selectedIndex];
                    const pred = ev.predictions[selectedIndex];
                    return (
                      <div key={id} className="flex items-center justify-between px-3.5 py-2.5 text-sm">
                        <div>
                          <div className="font-medium text-slate-900">{MODEL_INFO[id].name}</div>
                          <div className="text-xs text-slate-500 font-mono tabular-nums">
                            τ = {ev.threshold.toFixed(2)}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="font-mono font-semibold tabular-nums text-slate-900">
                            {(score * 100).toFixed(1)}%
                          </div>
                          <div
                            className={`text-xs font-medium ${
                              pred === 1 ? 'text-red-600' : 'text-emerald-700'
                            }`}
                          >
                            {pred === 1 ? copy.flagged : copy.cleared}
                          </div>
                        </div>
                      </div>
                    );
                  }
                )}
              </div>
            </div>

            {/* Raw Behavioral Telemetry */}
            <div>
              <div className="mb-2.5 text-xs font-medium text-slate-500">
                {lang === 'fr' ? 'Vecteur de caractéristiques' : 'Behavioral Feature Vector'}
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg border border-slate-200 p-3.5 text-xs">
                {FEATURE_METADATA.map((meta) => (
                  <div key={meta.key} className="flex items-baseline justify-between border-b border-slate-100 pb-1">
                    <span className="text-slate-600">
                      {lang === 'fr' ? meta.labelFr : meta.labelEn}
                    </span>
                    <span className="font-mono font-medium tabular-nums text-slate-900">
                      {selectedTx.features[meta.key]} {meta.unit !== 'flag' && meta.unit !== 'idx' ? meta.unit : ''}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
