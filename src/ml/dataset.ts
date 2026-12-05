import {
  FeatureMeta,
  ImbalanceStrategy,
  ResamplingSummary,
  TransactionFeatures,
  TransactionRecord,
} from './types';

export const FEATURE_KEYS: (keyof TransactionFeatures)[] = [
  'amount',
  'hour',
  'velocity1h',
  'geoDistanceKm',
  'merchantRisk',
  'deviceMismatch',
  'cvvMismatch',
  'ratioToAvg',
];

export const FEATURE_METADATA: FeatureMeta[] = [
  {
    key: 'amount',
    labelEn: 'Transaction Amount',
    labelFr: 'Montant',
    unit: '$',
    descriptionEn: 'Transaction monetary value in USD',
    descriptionFr: 'Valeur monétaire de la transaction en USD',
  },
  {
    key: 'hour',
    labelEn: 'Hour of Day',
    labelFr: 'Heure',
    unit: 'h',
    descriptionEn: 'Local hour of authorization (0–23)',
    descriptionFr: "Heure locale d'autorisation (0–23)",
  },
  {
    key: 'velocity1h',
    labelEn: '1h Velocity',
    labelFr: 'Vélocité 1h',
    unit: 'tx',
    descriptionEn: 'Number of card authorizations in past 60 minutes',
    descriptionFr: 'Nombre de transactions sur la carte sur 60 min',
  },
  {
    key: 'geoDistanceKm',
    labelEn: 'Geo Distance',
    labelFr: 'Distance Géo',
    unit: 'km',
    descriptionEn: 'Distance from cardholder home billing coordinates',
    descriptionFr: 'Distance depuis le domicile du titulaire',
  },
  {
    key: 'merchantRisk',
    labelEn: 'Merchant Risk',
    labelFr: 'Risque Marchand',
    unit: 'idx',
    descriptionEn: 'Historical MCC category chargeback index (0–1)',
    descriptionFr: 'Indice historique de fraude du secteur MCC (0–1)',
  },
  {
    key: 'deviceMismatch',
    labelEn: 'Device Mismatch',
    labelFr: 'Écart Appareil',
    unit: 'idx',
    descriptionEn: 'Browser/IP fingerprint divergence score (0–1)',
    descriptionFr: "Score de divergence d'empreinte appareil/IP (0–1)",
  },
  {
    key: 'cvvMismatch',
    labelEn: 'CNP / CVV Signal',
    labelFr: 'Signal CVV / CNP',
    unit: 'flag',
    descriptionEn: 'Card-not-present or failed AVS/CVV verification (0–1)',
    descriptionFr: 'Paiement à distance ou échec vérification CVV (0–1)',
  },
  {
    key: 'ratioToAvg',
    labelEn: 'Spend Ratio',
    labelFr: 'Ratio Dépense',
    unit: 'x',
    descriptionEn: 'Multiple over 30-day cardholder rolling mean',
    descriptionFr: 'Multiple par rapport à la moyenne sur 30 jours',
  },
];

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

const LEGIT_MERCHANTS = [
  { name: 'Carrefour Market', cat: 'Grocery' },
  { name: 'Whole Foods #104', cat: 'Grocery' },
  { name: 'SNCF Connect', cat: 'Transit' },
  { name: 'Shell Station', cat: 'Fuel' },
  { name: 'Fnac Paris', cat: 'Retail' },
  { name: 'Spotify AB', cat: 'Subscription' },
  { name: 'Pret A Manger', cat: 'Dining' },
  { name: 'Pharmacie Centrale', cat: 'Healthcare' },
  { name: 'Amazon EU', cat: 'E-Commerce' },
  { name: 'Uber Trip', cat: 'Transit' },
];

const RISK_MERCHANTS = [
  { name: 'CryptoVault OTC', cat: 'Digital Assets' },
  { name: 'Apex Electronics HK', cat: 'Cross-Border Retail' },
  { name: 'FastWire Remit', cat: 'Money Transfer' },
  { name: 'LuxuryWatch Direct', cat: 'High-Value Goods' },
  { name: 'GlobalGiftCards24', cat: 'Digital Vouchers' },
  { name: 'BetSphere Intl', cat: 'Gaming' },
];

const COUNTRIES_NORMAL = ['FR', 'FR', 'FR', 'DE', 'GB', 'US', 'ES'];
const COUNTRIES_ANOMALY = ['NG', 'RU', 'BR', 'HK', 'UA', 'ID', 'US'];

export function generateImbalancedDataset(
  totalCount = 1400,
  fraudRate = 0.025,
  seed = 4207
): TransactionRecord[] {
  const rng = mulberry32(seed);
  const fraudTarget = Math.max(12, Math.round(totalCount * fraudRate));
  const legitTarget = totalCount - fraudTarget;

  const records: TransactionRecord[] = [];
  const baseDate = new Date('2026-12-01T00:00:00Z').getTime();

  for (let i = 0; i < totalCount; i++) {
    const isFraud: 0 | 1 = i < fraudTarget ? 1 : 0;

    let features: TransactionFeatures;
    let merchantInfo: { name: string; cat: string };
    let country: string;

    if (isFraud === 0) {
      const amount = clamp(Math.exp(3.6 + randomNormal(rng) * 0.85), 3.5, 1650);
      const hour = clamp(Math.round(14 + randomNormal(rng) * 4.2), 0, 23);
      const velocity1h = clamp(Math.round(Math.abs(randomNormal(rng)) * 1.1 + 1), 1, 5);
      const geoDistanceKm = clamp(Math.abs(randomNormal(rng)) * 22, 0.2, 240);
      const merchantRisk = clamp(0.14 + Math.abs(randomNormal(rng)) * 0.14, 0.02, 0.65);
      const deviceMismatch = clamp(0.08 + Math.abs(randomNormal(rng)) * 0.12, 0.0, 0.58);
      const cvvMismatch = rng() < 0.06 ? clamp(0.45 + rng() * 0.35, 0, 1) : clamp(rng() * 0.18, 0, 0.25);
      const ratioToAvg = clamp(0.85 + Math.abs(randomNormal(rng)) * 0.65, 0.15, 4.2);

      // Inject ~4% edge-case legitimate travelers so decision boundary isn't trivial
      if (rng() < 0.04) {
        features = {
          amount: Number((amount * 2.1).toFixed(2)),
          hour,
          velocity1h: clamp(velocity1h + 1, 1, 6),
          geoDistanceKm: Number(clamp(320 + rng() * 900, 100, 2400).toFixed(1)),
          merchantRisk: Number(clamp(merchantRisk + 0.15, 0, 0.72).toFixed(3)),
          deviceMismatch: Number(clamp(deviceMismatch + 0.18, 0, 0.62).toFixed(3)),
          cvvMismatch: Number(cvvMismatch.toFixed(3)),
          ratioToAvg: Number(clamp(ratioToAvg + 1.4, 0.5, 5.5).toFixed(2)),
        };
      } else {
        features = {
          amount: Number(amount.toFixed(2)),
          hour,
          velocity1h,
          geoDistanceKm: Number(geoDistanceKm.toFixed(1)),
          merchantRisk: Number(merchantRisk.toFixed(3)),
          deviceMismatch: Number(deviceMismatch.toFixed(3)),
          cvvMismatch: Number(cvvMismatch.toFixed(3)),
          ratioToAvg: Number(ratioToAvg.toFixed(2)),
        };
      }

      merchantInfo = LEGIT_MERCHANTS[Math.floor(rng() * LEGIT_MERCHANTS.length)];
      country = COUNTRIES_NORMAL[Math.floor(rng() * COUNTRIES_NORMAL.length)];
    } else {
      // Realistic fraud archetypes: (A) High-value card takeover, (B) Rapid micro-carding burst, (C) Subtle stealth mimicry
      const archetype = rng();
      if (archetype < 0.52) {
        // High-value cross-border CNP takeover
        features = {
          amount: Number(clamp(Math.exp(6.15 + randomNormal(rng) * 0.7), 180, 4800).toFixed(2)),
          hour: rng() < 0.72 ? Math.floor(rng() * 6) : Math.floor(19 + rng() * 5),
          velocity1h: clamp(Math.round(3 + Math.abs(randomNormal(rng)) * 3.5), 2, 14),
          geoDistanceKm: Number(clamp(480 + Math.abs(randomNormal(rng)) * 1850, 140, 8500).toFixed(1)),
          merchantRisk: Number(clamp(0.58 + rng() * 0.4, 0.35, 0.99).toFixed(3)),
          deviceMismatch: Number(clamp(0.62 + rng() * 0.36, 0.3, 0.99).toFixed(3)),
          cvvMismatch: Number(clamp(0.55 + rng() * 0.45, 0.25, 1.0).toFixed(3)),
          ratioToAvg: Number(clamp(3.8 + Math.abs(randomNormal(rng)) * 3.6, 1.8, 16.0).toFixed(2)),
        };
      } else if (archetype < 0.82) {
        // Rapid burst card-testing / credential stuffing
        features = {
          amount: Number(clamp(8 + rng() * 145, 2, 290).toFixed(2)),
          hour: Math.floor(rng() * 6),
          velocity1h: clamp(Math.round(6 + rng() * 9), 4, 16),
          geoDistanceKm: Number(clamp(220 + rng() * 1600, 60, 4200).toFixed(1)),
          merchantRisk: Number(clamp(0.45 + rng() * 0.45, 0.25, 0.96).toFixed(3)),
          deviceMismatch: Number(clamp(0.58 + rng() * 0.38, 0.3, 0.98).toFixed(3)),
          cvvMismatch: Number(clamp(0.65 + rng() * 0.35, 0.4, 1.0).toFixed(3)),
          ratioToAvg: Number(clamp(1.2 + rng() * 2.5, 0.4, 6.0).toFixed(2)),
        };
      } else {
        // Subtle/borderline fraud overlapping legitimate distribution
        features = {
          amount: Number(clamp(95 + rng() * 480, 45, 890).toFixed(2)),
          hour: clamp(Math.round(11 + randomNormal(rng) * 6), 0, 23),
          velocity1h: clamp(Math.round(2 + rng() * 3), 1, 6),
          geoDistanceKm: Number(clamp(45 + rng() * 420, 12, 950).toFixed(1)),
          merchantRisk: Number(clamp(0.32 + rng() * 0.42, 0.18, 0.85).toFixed(3)),
          deviceMismatch: Number(clamp(0.35 + rng() * 0.42, 0.15, 0.84).toFixed(3)),
          cvvMismatch: Number(clamp(0.25 + rng() * 0.55, 0.1, 0.9).toFixed(3)),
          ratioToAvg: Number(clamp(1.9 + rng() * 3.1, 1.1, 7.5).toFixed(2)),
        };
      }

      merchantInfo = RISK_MERCHANTS[Math.floor(rng() * RISK_MERCHANTS.length)];
      country = COUNTRIES_ANOMALY[Math.floor(rng() * COUNTRIES_ANOMALY.length)];
    }

    const offsetMs = Math.floor(rng() * 5 * 24 * 3600 * 1000);
    const ts = new Date(baseDate + offsetMs);
    ts.setUTCHours(features.hour);

    records.push({
      id: `TX-${String(100000 + i)}`,
      timestamp: ts.toISOString(),
      merchant: merchantInfo.name,
      category: merchantInfo.cat,
      cardLast4: String(Math.floor(1000 + rng() * 9000)),
      country,
      features,
      isFraud,
    });
  }

  // Shuffle deterministically
  for (let i = records.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [records[i], records[j]] = [records[j], records[i]];
  }

  // Ensure exact legitTarget + fraudTarget sanity
  void legitTarget;
  return records;
}

export function featuresToVector(f: TransactionFeatures): number[] {
  return FEATURE_KEYS.map((k) => f[k]);
}

export function splitStratifiedTrainTest(
  records: TransactionRecord[],
  trainRatio = 0.7,
  seed = 901
): { train: TransactionRecord[]; test: TransactionRecord[] } {
  const rng = mulberry32(seed);
  const frauds = records.filter((r) => r.isFraud === 1);
  const legits = records.filter((r) => r.isFraud === 0);

  const shuffle = <T,>(arr: T[]) => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };

  const sFrauds = shuffle(frauds);
  const sLegits = shuffle(legits);

  const fraudSplit = Math.max(4, Math.floor(sFrauds.length * trainRatio));
  const legitSplit = Math.max(10, Math.floor(sLegits.length * trainRatio));

  const train = shuffle([...sFrauds.slice(0, fraudSplit), ...sLegits.slice(0, legitSplit)]);
  const test = shuffle([...sFrauds.slice(fraudSplit), ...sLegits.slice(legitSplit)]);

  return { train, test };
}

export interface TrainingMatrix {
  X: number[][];
  y: (0 | 1)[];
  weights: number[];
  summary: ResamplingSummary;
}

function euclideanDistance(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

export function applyImbalanceStrategy(
  trainRecords: TransactionRecord[],
  strategy: ImbalanceStrategy,
  seed = 1337
): TrainingMatrix {
  const rng = mulberry32(seed);
  const fraudVectors = trainRecords.filter((r) => r.isFraud === 1).map((r) => featuresToVector(r.features));
  const legitVectors = trainRecords.filter((r) => r.isFraud === 0).map((r) => featuresToVector(r.features));

  const origFraud = fraudVectors.length;
  const origLegit = legitVectors.length;

  let X: number[][] = [];
  let y: (0 | 1)[] = [];
  let weights: number[] = [];
  let syntheticCreated = 0;
  let minorityWeight = 1;

  if (strategy === 'none') {
    X = [...legitVectors, ...fraudVectors];
    y = [...legitVectors.map(() => 0 as const), ...fraudVectors.map(() => 1 as const)];
    weights = X.map(() => 1);
  } else if (strategy === 'class_weight') {
    X = [...legitVectors, ...fraudVectors];
    y = [...legitVectors.map(() => 0 as const), ...fraudVectors.map(() => 1 as const)];
    minorityWeight = Math.min(35, Math.max(1, origLegit / Math.max(1, origFraud)));
    weights = y.map((label) => (label === 1 ? minorityWeight : 1));
  } else if (strategy === 'undersample') {
    // Keep all minority fraud, undersample majority to 2:1 ratio
    const targetLegit = Math.min(origLegit, Math.max(origFraud * 2, 24));
    const shuffledLegit = [...legitVectors];
    for (let i = shuffledLegit.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffledLegit[i], shuffledLegit[j]] = [shuffledLegit[j], shuffledLegit[i]];
    }
    const keptLegit = shuffledLegit.slice(0, targetLegit);
    X = [...keptLegit, ...fraudVectors];
    y = [...keptLegit.map(() => 0 as const), ...fraudVectors.map(() => 1 as const)];
    weights = X.map(() => 1);
  } else {
    // SMOTE: Synthetic Minority Over-sampling Technique (k=5 nearest neighbors in scaled space)
    const targetFraud = Math.min(origLegit, Math.max(origFraud * 4, Math.floor(origLegit * 0.45)));
    const needed = Math.max(0, targetFraud - origFraud);

    // Scale features temporarily so distance across Amount vs Ratios is balanced
    const dim = FEATURE_KEYS.length;
    const allVecs = [...legitVectors, ...fraudVectors];
    const mins = new Array(dim).fill(Infinity);
    const maxs = new Array(dim).fill(-Infinity);
    for (const v of allVecs) {
      for (let d = 0; d < dim; d++) {
        if (v[d] < mins[d]) mins[d] = v[d];
        if (v[d] > maxs[d]) maxs[d] = v[d];
      }
    }
    const ranges = mins.map((mn, d) => Math.max(1e-6, maxs[d] - mn));
    const scaledFrauds = fraudVectors.map((v) => v.map((val, d) => (val - mins[d]) / ranges[d]));

    const k = Math.min(5, Math.max(1, fraudVectors.length - 1));
    const neighbors: number[][] = fraudVectors.map((_, i) => {
      const dists = scaledFrauds
        .map((other, j) => ({ j, dist: i === j ? Infinity : euclideanDistance(scaledFrauds[i], other) }))
        .sort((a, b) => a.dist - b.dist);
      return dists.slice(0, k).map((item) => item.j);
    });

    const syntheticFrauds: number[][] = [];
    for (let s = 0; s < needed; s++) {
      const idx = s % fraudVectors.length;
      const nnList = neighbors[idx];
      const nnIdx = nnList[Math.floor(rng() * nnList.length)] ?? idx;
      const base = fraudVectors[idx];
      const neighbor = fraudVectors[nnIdx];
      const alpha = rng();
      const synth = base.map((val, d) => val + alpha * (neighbor[d] - val));
      syntheticFrauds.push(synth);
    }

    syntheticCreated = syntheticFrauds.length;
    const allFrauds = [...fraudVectors, ...syntheticFrauds];
    X = [...legitVectors, ...allFrauds];
    y = [...legitVectors.map(() => 0 as const), ...allFrauds.map(() => 1 as const)];
    weights = X.map(() => 1);
  }

  // Shuffle combined training matrix
  const indices = X.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const shuffledX = indices.map((i) => X[i]);
  const shuffledY = indices.map((i) => y[i]);
  const shuffledW = indices.map((i) => weights[i]);

  const resampledFraud = shuffledY.filter((v) => v === 1).length;
  const resampledLegit = shuffledY.length - resampledFraud;

  return {
    X: shuffledX,
    y: shuffledY,
    weights: shuffledW,
    summary: {
      strategy,
      originalTrainTotal: trainRecords.length,
      originalTrainFraud: origFraud,
      originalTrainLegit: origLegit,
      resampledTotal: shuffledY.length,
      resampledFraud,
      resampledLegit,
      syntheticCreated,
      minorityWeight: Number(minorityWeight.toFixed(1)),
    },
  };
}

export function parseCustomCsv(csvText: string): TransactionRecord[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 30) {
    throw new Error('CSV must contain at least 30 transaction rows plus a header row.');
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const lowerHeaders = headers.map((h) => h.toLowerCase());

  const classIdx = lowerHeaders.findIndex((h) => h === 'class' || h === 'isfraud' || h === 'fraud' || h === 'label');
  if (classIdx === -1) {
    throw new Error('CSV must include a target label column named "Class", "isFraud", or "Fraud" (0 or 1).');
  }

  const findCol = (candidates: string[], fallbackIdx: number): number => {
    for (const c of candidates) {
      const idx = lowerHeaders.indexOf(c);
      if (idx !== -1 && idx !== classIdx) return idx;
    }
    return fallbackIdx;
  };

  const amountIdx = findCol(['amount', 'amt', 'transaction_amount'], -1);
  const hourIdx = findCol(['hour', 'time', 'v1'], -1);
  const velIdx = findCol(['velocity1h', 'velocity', 'v2'], -1);
  const geoIdx = findCol(['geodistancekm', 'distance', 'v3'], -1);
  const merchIdx = findCol(['merchantrisk', 'v4'], -1);
  const devIdx = findCol(['devicemismatch', 'v5'], -1);
  const cvvIdx = findCol(['cvvmismatch', 'v6'], -1);
  const ratioIdx = findCol(['ratiotoavg', 'v7'], -1);

  const numericCols = lowerHeaders
    .map((h, i) => ({ h, i }))
    .filter(({ i }) => i !== classIdx);

  const pickVal = (cols: string[], preferred: number, slot: number): number => {
    const idx = preferred !== -1 ? preferred : numericCols[slot % numericCols.length]?.i ?? 0;
    const num = parseFloat(cols[idx]);
    return Number.isFinite(num) ? num : 0;
  };

  const records: TransactionRecord[] = [];
  const limit = Math.min(lines.length, 2501);

  for (let r = 1; r < limit; r++) {
    const cols = lines[r].split(',').map((c) => c.trim().replace(/^"|"$/g, ''));
    if (cols.length < 3) continue;
    const rawClass = parseFloat(cols[classIdx]);
    const isFraud: 0 | 1 = rawClass >= 0.5 ? 1 : 0;

    const rawTime = pickVal(cols, hourIdx, 0);
    const hourVal = rawTime > 24 ? Math.floor((rawTime / 3600) % 24) : clamp(Math.round(Math.abs(rawTime)), 0, 23);

    records.push({
      id: `CSV-${1000 + r}`,
      timestamp: new Date(Date.now() - (limit - r) * 60000).toISOString(),
      merchant: `Imported Merchant #${(r % 25) + 1}`,
      category: 'Uploaded Ledger',
      cardLast4: String(4000 + (r % 5999)),
      country: 'CSV',
      features: {
        amount: Number(Math.abs(pickVal(cols, amountIdx, 1)).toFixed(2)),
        hour: hourVal,
        velocity1h: Number(Math.abs(pickVal(cols, velIdx, 2)).toFixed(2)),
        geoDistanceKm: Number(Math.abs(pickVal(cols, geoIdx, 3)).toFixed(2)),
        merchantRisk: Number(clamp(Math.abs(pickVal(cols, merchIdx, 4)), 0, 10).toFixed(3)),
        deviceMismatch: Number(clamp(Math.abs(pickVal(cols, devIdx, 5)), 0, 10).toFixed(3)),
        cvvMismatch: Number(clamp(Math.abs(pickVal(cols, cvvIdx, 6)), 0, 10).toFixed(3)),
        ratioToAvg: Number(Math.abs(pickVal(cols, ratioIdx, 7)).toFixed(2)),
      },
      isFraud,
    });
  }

  const fraudCount = records.filter((r) => r.isFraud === 1).length;
  if (fraudCount < 3 || records.length - fraudCount < 10) {
    throw new Error('CSV needs at least 3 fraud rows (Class=1) and 10 legitimate rows (Class=0).');
  }

  return records;
}
