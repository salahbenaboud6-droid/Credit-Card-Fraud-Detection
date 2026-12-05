import {
  applyImbalanceStrategy,
  featuresToVector,
  splitStratifiedTrainTest,
} from './dataset';
import {
  fitStandardScaler,
  trainIsolationForest,
  trainLogisticRegression,
  trainRandomForest,
  transformVector,
  transformWithScaler,
} from './models';
import {
  ConfusionMatrix,
  CurvePoint,
  FeatureImportance,
  ImbalanceStrategy,
  ModelEvaluation,
  ModelId,
  PipelineRun,
  TransactionFeatures,
  TransactionRecord,
} from './types';

export function computeConfusion(
  yTrue: (0 | 1)[],
  scores: number[],
  threshold: number
): { confusion: ConfusionMatrix; predictions: (0 | 1)[] } {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  const predictions: (0 | 1)[] = new Array(scores.length);

  for (let i = 0; i < scores.length; i++) {
    const pred: 0 | 1 = scores[i] >= threshold ? 1 : 0;
    predictions[i] = pred;
    if (pred === 1 && yTrue[i] === 1) tp++;
    else if (pred === 1 && yTrue[i] === 0) fp++;
    else if (pred === 0 && yTrue[i] === 1) fn++;
    else tn++;
  }

  return { confusion: { tp, fp, fn, tn }, predictions };
}

export function evaluateAtThreshold(
  modelId: ModelId,
  testRecords: TransactionRecord[],
  scores: number[],
  threshold: number,
  featureImportances: FeatureImportance[],
  trainingTimeMs: number,
  cachedCurves?: { rocAuc: number; prAuc: number; rocCurve: CurvePoint[]; prCurve: CurvePoint[] }
): ModelEvaluation {
  const yTrue = testRecords.map((r) => r.isFraud);
  const { confusion, predictions } = computeConfusion(yTrue, scores, threshold);
  const { tp, fp, fn, tn } = confusion;

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const total = tp + fp + fn + tn || 1;
  const accuracy = (tp + tn) / total;
  const balancedAccuracy = (recall + specificity) / 2;

  const mccDenom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = mccDenom > 0 ? (tp * tn - fp * fn) / mccDenom : 0;

  let rocCurve: CurvePoint[] = [];
  let prCurve: CurvePoint[] = [];
  let rocAuc = 0;
  let prAuc = 0;

  if (cachedCurves) {
    rocCurve = cachedCurves.rocCurve;
    prCurve = cachedCurves.prCurve;
    rocAuc = cachedCurves.rocAuc;
    prAuc = cachedCurves.prAuc;
  } else {
    // Build thresholds from unique score quantiles + uniform grid
    const thresholds: number[] = [];
    for (let i = 0; i <= 50; i++) thresholds.push(i / 50);
    const sortedUnique = Array.from(new Set(scores.map((s) => Number(s.toFixed(4))))).sort((a, b) => b - a);
    const step = Math.max(1, Math.floor(sortedUnique.length / 40));
    for (let i = 0; i < sortedUnique.length; i += step) thresholds.push(sortedUnique[i]);
    const uniqueThresholds = Array.from(new Set(thresholds)).sort((a, b) => b - a);

    const rocRaw: CurvePoint[] = [{ x: 0, y: 0, threshold: 1.01 }];
    const prRaw: CurvePoint[] = [{ x: 0, y: 1, threshold: 1.01 }];

    for (const th of uniqueThresholds) {
      const c = computeConfusion(yTrue, scores, th).confusion;
      const tpr = c.tp + c.fn > 0 ? c.tp / (c.tp + c.fn) : 0;
      const fpr = c.fp + c.tn > 0 ? c.fp / (c.fp + c.tn) : 0;
      const prec = c.tp + c.fp > 0 ? c.tp / (c.tp + c.fp) : 1;
      rocRaw.push({ x: fpr, y: tpr, threshold: th });
      prRaw.push({ x: tpr, y: prec, threshold: th });
    }

    rocRaw.push({ x: 1, y: 1, threshold: -0.01 });
    const baseRate = yTrue.filter((v) => v === 1).length / total;
    prRaw.push({ x: 1, y: baseRate, threshold: -0.01 });

    rocCurve = rocRaw.sort((a, b) => a.x - b.x || a.y - b.y);
    prCurve = prRaw.sort((a, b) => a.x - b.x || b.y - a.y);

    for (let i = 1; i < rocCurve.length; i++) {
      const dx = rocCurve[i].x - rocCurve[i - 1].x;
      const avgY = (rocCurve[i].y + rocCurve[i - 1].y) / 2;
      rocAuc += dx * avgY;
    }

    for (let i = 1; i < prCurve.length; i++) {
      const dx = prCurve[i].x - prCurve[i - 1].x;
      const avgY = (prCurve[i].y + prCurve[i - 1].y) / 2;
      prAuc += dx * avgY;
    }
  }

  // Financial impact calculation based on real transaction amounts in test set
  let fraudSavingsUsd = 0;
  let missedFraudLossUsd = 0;
  const REVIEW_COST_PER_FP = 18; // Analyst review + customer friction cost
  for (let i = 0; i < testRecords.length; i++) {
    const amt = testRecords[i].features.amount;
    if (yTrue[i] === 1 && predictions[i] === 1) fraudSavingsUsd += amt;
    else if (yTrue[i] === 1 && predictions[i] === 0) missedFraudLossUsd += amt;
  }
  const falsePositiveCostUsd = fp * REVIEW_COST_PER_FP;
  const netBenefitUsd = fraudSavingsUsd - missedFraudLossUsd - falsePositiveCostUsd;

  return {
    modelId,
    threshold,
    scores,
    predictions,
    confusion,
    precision,
    recall,
    f1,
    specificity,
    accuracy,
    balancedAccuracy,
    mcc,
    rocAuc,
    prAuc,
    rocCurve,
    prCurve,
    featureImportances,
    trainingTimeMs,
    fraudSavingsUsd,
    missedFraudLossUsd,
    falsePositiveCostUsd,
    netBenefitUsd,
  };
}

export function runDetectionPipeline(
  records: TransactionRecord[],
  datasetName: string,
  strategy: ImbalanceStrategy,
  thresholds: Record<ModelId, number>,
  seed = 4207
): PipelineRun {
  const { train, test } = splitStratifiedTrainTest(records, 0.7, seed);

  // Train supervised models on resampled/weighted train split
  const trainMatrix = applyImbalanceStrategy(train, strategy, seed + 17);
  const normStats = fitStandardScaler(trainMatrix.X);
  const scaledTrainX = transformWithScaler(trainMatrix.X, normStats);

  // Unsupervised Isolation Forest fits strictly on raw unlabeled training distribution
  const rawTrainX = train.map((r) => featuresToVector(r.features));
  const isoNormStats = fitStandardScaler(rawTrainX);
  const scaledIsoTrainX = transformWithScaler(rawTrainX, isoNormStats);

  const testX = test.map((r) => featuresToVector(r.features));
  const scaledTestX = transformWithScaler(testX, normStats);
  const scaledIsoTestX = transformWithScaler(testX, isoNormStats);

  const logReg = trainLogisticRegression(scaledTrainX, trainMatrix.y, trainMatrix.weights);
  const rf = trainRandomForest(trainMatrix.X, trainMatrix.y, trainMatrix.weights, 28, 6, seed + 55);
  const iso = trainIsolationForest(scaledIsoTrainX, 64, 256, seed + 99);

  const lrScores = logReg.predictProba(scaledTestX);
  const rfScores = rf.predictProba(testX);
  const isoScores = iso.predictAnomalyScore(scaledIsoTestX);

  const models: Record<ModelId, ModelEvaluation> = {
    logistic_regression: evaluateAtThreshold(
      'logistic_regression',
      test,
      lrScores,
      thresholds.logistic_regression,
      logReg.featureImportances,
      logReg.trainingTimeMs
    ),
    random_forest: evaluateAtThreshold(
      'random_forest',
      test,
      rfScores,
      thresholds.random_forest,
      rf.featureImportances,
      rf.trainingTimeMs
    ),
    isolation_forest: evaluateAtThreshold(
      'isolation_forest',
      test,
      isoScores,
      thresholds.isolation_forest,
      iso.featureImportances,
      iso.trainingTimeMs
    ),
  };

  const totalFrauds = records.filter((r) => r.isFraud === 1).length;
  const testFraudCount = test.filter((r) => r.isFraud === 1).length;

  return {
    datasetName,
    fraudRate: totalFrauds / records.length,
    totalCount: records.length,
    trainCount: train.length,
    testCount: test.length,
    testFraudCount,
    resampling: trainMatrix.summary,
    testRecords: test,
    models,
    trainNormStats: normStats,
    trainedPredictors: {
      scoreSingle: (modelId: ModelId, features: TransactionFeatures): number => {
        const vec = featuresToVector(features);
        if (modelId === 'logistic_regression') {
          return logReg.predictSingle(transformVector(vec, normStats));
        }
        if (modelId === 'random_forest') {
          return rf.predictSingle(vec);
        }
        return iso.predictSingle(transformVector(vec, isoNormStats));
      },
    },
  };
}
