export type ModelId = 'logistic_regression' | 'random_forest' | 'isolation_forest';

export type ImbalanceStrategy = 'none' | 'smote' | 'undersample' | 'class_weight';

export type Language = 'en' | 'fr';

export interface FeatureMeta {
  key: keyof TransactionFeatures;
  labelEn: string;
  labelFr: string;
  unit: string;
  descriptionEn: string;
  descriptionFr: string;
}

export interface TransactionFeatures {
  amount: number;
  hour: number;
  velocity1h: number;
  geoDistanceKm: number;
  merchantRisk: number;
  deviceMismatch: number;
  cvvMismatch: number;
  ratioToAvg: number;
}

export interface TransactionRecord {
  id: string;
  timestamp: string;
  merchant: string;
  category: string;
  cardLast4: string;
  country: string;
  features: TransactionFeatures;
  isFraud: 0 | 1;
}

export interface ResamplingSummary {
  strategy: ImbalanceStrategy;
  originalTrainTotal: number;
  originalTrainFraud: number;
  originalTrainLegit: number;
  resampledTotal: number;
  resampledFraud: number;
  resampledLegit: number;
  syntheticCreated: number;
  minorityWeight: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold: number;
}

export interface FeatureImportance {
  feature: keyof TransactionFeatures;
  importance: number; // normalized 0..1
  signedWeight?: number; // for logistic regression
}

export interface ModelEvaluation {
  modelId: ModelId;
  threshold: number;
  scores: number[]; // aligned with testSet
  predictions: (0 | 1)[];
  confusion: ConfusionMatrix;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  accuracy: number;
  balancedAccuracy: number;
  mcc: number;
  rocAuc: number;
  prAuc: number;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  featureImportances: FeatureImportance[];
  trainingTimeMs: number;
  fraudSavingsUsd: number;
  missedFraudLossUsd: number;
  falsePositiveCostUsd: number;
  netBenefitUsd: number;
}

export interface PipelineRun {
  datasetName: string;
  fraudRate: number;
  totalCount: number;
  trainCount: number;
  testCount: number;
  testFraudCount: number;
  resampling: ResamplingSummary;
  testRecords: TransactionRecord[];
  models: Record<ModelId, ModelEvaluation>;
  trainNormStats: {
    means: number[];
    stds: number[];
  };
  trainedPredictors: {
    scoreSingle: (modelId: ModelId, features: TransactionFeatures) => number;
  };
}
