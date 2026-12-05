import { ImbalanceStrategy, Language, ModelId } from '../ml/types';

export const MODEL_INFO: Record<
  ModelId,
  {
    name: string;
    shortName: string;
    paradigmEn: string;
    paradigmFr: string;
    color: string;
    summaryEn: string;
    summaryFr: string;
  }
> = {
  logistic_regression: {
    name: 'Logistic Regression',
    shortName: 'Logistic Reg.',
    paradigmEn: 'Supervised · Linear Probability',
    paradigmFr: 'Supervisé · Probabilité Linéaire',
    color: '#2563eb',
    summaryEn:
      'L2-regularized linear classifier optimizing log-loss with sample weights. Fast, interpretable feature weights; sensitive to raw class skew unless weighted or resampled.',
    summaryFr:
      'Classifieur linéaire régularisé L2 optimisant la log-loss avec pondération. Rapide et interprétable, sensible au déséquilibre brut sans rééchantillonnage.',
  },
  random_forest: {
    name: 'Random Forest',
    shortName: 'Random Forest',
    paradigmEn: 'Supervised · 28-Tree Ensemble',
    paradigmFr: 'Supervisé · Ensemble 28 Arbres',
    color: '#0f766e',
    summaryEn:
      'Bagged CART ensemble capturing non-linear interactions across velocity, geo-distance, and spend anomalies via weighted Gini splits.',
    summaryFr:
      'Ensemble d’arbres CART capturant les interactions non linéaires entre vélocité, distance géographique et écarts de montant.',
  },
  isolation_forest: {
    name: 'Isolation Forest',
    shortName: 'Isolation Forest',
    paradigmEn: 'Unsupervised · Anomaly Partitioning',
    paradigmFr: 'Non supervisé · Partitionnement d’Anomalies',
    color: '#d97706',
    summaryEn:
      'Isolates rare transactions using random recursive splits without needing fraud labels during training. Shorter path length signals higher anomaly risk.',
    summaryFr:
      'Isole les transactions rares par partitionnement aléatoire sans étiquettes de fraude à l’entraînement. Un chemin court indique une anomalie.',
  },
};

export const STRATEGY_INFO: Record<
  ImbalanceStrategy,
  {
    labelEn: string;
    labelFr: string;
    descEn: string;
    descFr: string;
  }
> = {
  none: {
    labelEn: 'None (Raw Skew)',
    labelFr: 'Aucun (Brut)',
    descEn: 'Trains directly on skewed data (~97.5% legitimate). Demonstrates the accuracy trap.',
    descFr: 'Entraînement sur données brutes déséquilibrées (~97,5 % légitimes). Illustre le piège de l’exactitude.',
  },
  smote: {
    labelEn: 'SMOTE Oversampling',
    labelFr: 'Suréchantillonnage SMOTE',
    descEn: 'Synthesizes minority fraud vectors via k=5 nearest-neighbor interpolation in feature space.',
    descFr: 'Génère des fraudes synthétiques par interpolation des k=5 plus proches voisins.',
  },
  undersample: {
    labelEn: 'Random Undersampling',
    labelFr: 'Sous-échantillonnage',
    descEn: 'Downsamples majority legitimate records to a 2:1 ratio while retaining all fraud cases.',
    descFr: 'Réduit la classe majoritaire légitime à un ratio 2:1 en conservant toutes les fraudes.',
  },
  class_weight: {
    labelEn: 'Class-Weighted Loss',
    labelFr: 'Pondération des Classes',
    descEn: 'Applies inverse frequency penalty (N_neg / N_pos) to missed fraud errors during training.',
    descFr: 'Applique une pénalité inversement proportionnelle (N_neg / N_pos) aux erreurs sur les fraudes.',
  },
};

export function getCopy(lang: Language) {
  if (lang === 'fr') {
    return {
      navOverview: 'Vue Globale',
      navModels: 'Comparatif Modèles',
      navTransactions: 'Transactions',
      navScorer: 'Simulateur',
      retrainBtn: 'Réentraîner',
      subtitle: 'Détecter automatiquement les transactions potentiellement frauduleuses.',
      datasetLabel: 'Jeu de données',
      fraudRateLabel: 'Taux de fraude',
      imbalanceLabel: 'Stratégie de déséquilibre',
      activeModelLabel: 'Modèle inspecté',
      thresholdLabel: 'Seuil de décision',
      uploadCsv: 'Importer CSV',
      resetData: 'Réinitialiser',
      exportReport: 'Exporter CSV',
      kpiPrAuc: 'PR-AUC (Modèle actif)',
      kpiRecall: 'Rappel Fraude (TPR)',
      kpiPrecision: 'Précision Alerte',
      kpiNetBenefit: 'Impact Financier Net',
      accuracyTrapTitle: 'Piège de l’Exactitude (Accuracy Trap)',
      accuracyTrapBody:
        'Sur un jeu déséquilibré, prédire « Légitime » à 100 % atteint une exactitude élevée tout en ratant toutes les fraudes. Privilégiez PR-AUC, F1 et Rappel.',
      curveSectionTitle: 'Performance sur Données Déséquilibrées',
      prCurveTab: 'Courbe Précision-Rappel',
      rocCurveTab: 'Courbe ROC',
      imbalanceTitle: 'Distribution & Rééchantillonnage (Train)',
      confusionTitle: 'Matrice de Confusion (Test)',
      driversTitle: 'Facteurs de Décision du Modèle',
      scatterTitle: 'Distribution des Scores d’Anomalie vs Montant',
      comparisonTitle: 'Comparaison Comparative des Trois Algorithmes',
      txStreamTitle: 'Flux de Transactions Évaluées',
      scorerTitle: 'Simulateur & Scoreur Temps Réel',
      scorerSubtitle:
        'Ajustez les signaux comportementaux d’une transaction pour observer en direct l’inférence des trois modèles.',
      scoreBtn: 'Évaluer avec les 3 modèles',
      presetsLabel: 'Scénarios rapides',
      presetNormal: 'Achat courant',
      presetTravel: 'Voyageur légitime',
      presetCarding: 'Rafale nocturne',
      presetTakeover: 'Usurpation montant élevé',
      actualFraud: 'Fraude réelle',
      actualLegit: 'Légitime',
      flagged: 'Bloquée',
      cleared: 'Autorisée',
      filterAll: 'Toutes',
      filterFlagged: 'Signalées',
      filterFraud: 'Fraudes réelles',
      filterErrors: 'Erreurs (FP/FN)',
      searchPlaceholder: 'Rechercher ID, marchand, pays...',
    };
  }
  return {
    navOverview: 'Overview',
    navModels: 'Model Lab',
    navTransactions: 'Transactions',
    navScorer: 'Live Scorer',
    retrainBtn: 'Retrain Models',
    subtitle: 'Détecter automatiquement les transactions potentiellement frauduleuses.',
    datasetLabel: 'Dataset Profile',
    fraudRateLabel: 'Fraud Prevalence',
    imbalanceLabel: 'Imbalance Strategy',
    activeModelLabel: 'Inspected Model',
    thresholdLabel: 'Decision Threshold',
    uploadCsv: 'Upload CSV',
    resetData: 'Reset Dataset',
    exportReport: 'Export Predictions',
    kpiPrAuc: 'PR-AUC (Active Model)',
    kpiRecall: 'Fraud Recall (TPR)',
    kpiPrecision: 'Alert Precision',
    kpiNetBenefit: 'Net Fraud Savings',
    accuracyTrapTitle: 'Why Accuracy Misleads on Skewed Data',
    accuracyTrapBody:
      'With rare fraud, a naive classifier predicting 100% legitimate scores high accuracy while catching zero fraud. Evaluate using PR-AUC, F1, and Recall.',
    curveSectionTitle: 'Imbalanced Evaluation Curves',
    prCurveTab: 'Precision-Recall Curve',
    rocCurveTab: 'ROC Curve',
    imbalanceTitle: 'Training Split & Resampling Impact',
    confusionTitle: 'Test Confusion Matrix',
    driversTitle: 'Model Feature Drivers',
    scatterTitle: 'Risk Score vs Transaction Amount',
    comparisonTitle: 'Side-by-Side Algorithm Benchmark',
    txStreamTitle: 'Scored Test Transaction Ledger',
    scorerTitle: 'Real-Time Transaction Scorer',
    scorerSubtitle:
      'Tune behavioral and payment signals to inspect live inference across Logistic Regression, Random Forest, and Isolation Forest.',
    scoreBtn: 'Run 3-Model Inference',
    presetsLabel: 'Test Presets',
    presetNormal: 'Routine Grocery',
    presetTravel: 'Legit Traveler',
    presetCarding: 'Night Carding Burst',
    presetTakeover: 'High-Value Takeover',
    actualFraud: 'Confirmed Fraud',
    actualLegit: 'Legitimate',
    flagged: 'Flagged',
    cleared: 'Cleared',
    filterAll: 'All Records',
    filterFlagged: 'Flagged',
    filterFraud: 'Actual Fraud',
    filterErrors: 'Errors (FP/FN)',
    searchPlaceholder: 'Search ID, merchant, country...',
  };
}
