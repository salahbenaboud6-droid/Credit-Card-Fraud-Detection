import { FEATURE_KEYS, mulberry32 } from './dataset';
import { FeatureImportance } from './types';

export interface NormStats {
  means: number[];
  stds: number[];
}

export function fitStandardScaler(X: number[][]): NormStats {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  if (n === 0) return { means, stds };

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      means[j] += X[i][j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= n;
  }

  const variances = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = X[i][j] - means[j];
      variances[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.sqrt(variances[j] / n) || 1;
  }

  return { means, stds };
}

export function transformWithScaler(X: number[][], stats: NormStats): number[][] {
  return X.map((row) => row.map((v, j) => (v - stats.means[j]) / stats.stds[j]));
}

export function transformVector(row: number[], stats: NormStats): number[] {
  return row.map((v, j) => (v - stats.means[j]) / stats.stds[j]);
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/* ============================================================================
 * 1. LOGISTIC REGRESSION (L2-Regularized, Sample-Weighted Gradient Descent)
 * ========================================================================== */
export interface TrainedLogisticRegression {
  weights: number[];
  bias: number;
  predictProba: (scaledX: number[][]) => number[];
  predictSingle: (scaledVec: number[]) => number;
  featureImportances: FeatureImportance[];
  trainingTimeMs: number;
}

export function trainLogisticRegression(
  scaledX: number[][],
  y: (0 | 1)[],
  sampleWeights: number[]
): TrainedLogisticRegression {
  const t0 = performance.now();
  const n = scaledX.length;
  const d = scaledX[0]?.length ?? FEATURE_KEYS.length;

  const w = new Array(d).fill(0);
  let b = 0;
  const lr = 0.25;
  const l2 = 0.015;
  const epochs = 180;

  let totalWeight = 0;
  for (let i = 0; i < n; i++) totalWeight += sampleWeights[i];
  totalWeight = Math.max(1, totalWeight);

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = scaledX[i];
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * xi[j];
      const pred = sigmoid(z);
      const err = (pred - y[i]) * sampleWeights[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    b -= lr * (gradB / totalWeight);
    for (let j = 0; j < d; j++) {
      w[j] -= lr * (gradW[j] / totalWeight + l2 * w[j]);
    }
  }

  const predictSingle = (scaledVec: number[]): number => {
    let z = b;
    for (let j = 0; j < d; j++) z += w[j] * scaledVec[j];
    return sigmoid(z);
  };

  const predictProba = (X: number[][]): number[] => X.map(predictSingle);

  const absSum = w.reduce((acc, val) => acc + Math.abs(val), 0) || 1;
  const featureImportances: FeatureImportance[] = FEATURE_KEYS.map((feature, j) => ({
    feature,
    importance: Math.abs(w[j]) / absSum,
    signedWeight: w[j],
  })).sort((a, b) => b.importance - a.importance);

  return {
    weights: w,
    bias: b,
    predictProba,
    predictSingle,
    featureImportances,
    trainingTimeMs: Math.max(1, Math.round(performance.now() - t0)),
  };
}

/* ============================================================================
 * 2. RANDOM FOREST (CART Ensemble with Weighted Gini + Feature Subsampling)
 * ========================================================================== */
interface TreeNode {
  isLeaf: boolean;
  prob: number;
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface TrainedRandomForest {
  trees: TreeNode[];
  predictProba: (X: number[][]) => number[];
  predictSingle: (vec: number[]) => number;
  featureImportances: FeatureImportance[];
  trainingTimeMs: number;
}

export function trainRandomForest(
  X: number[][],
  y: (0 | 1)[],
  sampleWeights: number[],
  numTrees = 28,
  maxDepth = 6,
  seed = 771
): TrainedRandomForest {
  const t0 = performance.now();
  const rng = mulberry32(seed);
  const n = X.length;
  const d = X[0]?.length ?? FEATURE_KEYS.length;
  const mtry = Math.max(2, Math.floor(Math.sqrt(d)));
  const minSamplesSplit = 4;

  const importanceAcc = new Array(d).fill(0);

  function buildTree(indices: number[], depth: number): TreeNode {
    let w0 = 0;
    let w1 = 0;
    for (const idx of indices) {
      if (y[idx] === 1) w1 += sampleWeights[idx];
      else w0 += sampleWeights[idx];
    }
    const wTotal = w0 + w1;
    const prob = wTotal > 0 ? w1 / wTotal : 0;

    if (depth >= maxDepth || indices.length < minSamplesSplit || w0 === 0 || w1 === 0) {
      return { isLeaf: true, prob };
    }

    const p0 = w0 / wTotal;
    const p1 = w1 / wTotal;
    const parentGini = 1 - (p0 * p0 + p1 * p1);

    // Sample mtry random features
    const featIndices = Array.from({ length: d }, (_, i) => i);
    for (let i = featIndices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [featIndices[i], featIndices[j]] = [featIndices[j], featIndices[i]];
    }
    const chosenFeats = featIndices.slice(0, mtry);

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];

    for (const f of chosenFeats) {
      // Evaluate up to 14 quantile candidate thresholds for speed & precision
      const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
      const minV = vals[0];
      const maxV = vals[vals.length - 1];
      if (maxV - minV < 1e-8) continue;

      const stepCount = Math.min(12, vals.length - 1);
      for (let s = 1; s <= stepCount; s++) {
        const qIdx = Math.floor((s * vals.length) / (stepCount + 1));
        const thresh = vals[qIdx];

        let lw0 = 0,
          lw1 = 0,
          rw0 = 0,
          rw1 = 0;
        let lCount = 0,
          rCount = 0;

        for (const idx of indices) {
          const w = sampleWeights[idx];
          if (X[idx][f] <= thresh) {
            lCount++;
            if (y[idx] === 1) lw1 += w;
            else lw0 += w;
          } else {
            rCount++;
            if (y[idx] === 1) rw1 += w;
            else rw0 += w;
          }
        }

        if (lCount === 0 || rCount === 0) continue;

        const lw = lw0 + lw1;
        const rw = rw0 + rw1;
        const lGini = 1 - ((lw0 / lw) ** 2 + (lw1 / lw) ** 2);
        const rGini = 1 - ((rw0 / rw) ** 2 + (rw1 / rw) ** 2);
        const weightedChildGini = (lw / wTotal) * lGini + (rw / wTotal) * rGini;
        const gain = parentGini - weightedChildGini;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-6) {
      return { isLeaf: true, prob };
    }

    importanceAcc[bestFeat] += bestGain * wTotal;

    bestLeft = [];
    bestRight = [];
    for (const idx of indices) {
      if (X[idx][bestFeat] <= bestThresh) bestLeft.push(idx);
      else bestRight.push(idx);
    }

    return {
      isLeaf: false,
      prob,
      featureIdx: bestFeat,
      threshold: bestThresh,
      left: buildTree(bestLeft, depth + 1),
      right: buildTree(bestRight, depth + 1),
    };
  }

  const trees: TreeNode[] = [];
  for (let t = 0; t < numTrees; t++) {
    const bootIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      bootIndices.push(Math.floor(rng() * n));
    }
    trees.push(buildTree(bootIndices, 0));
  }

  function predictTree(node: TreeNode, vec: number[]): number {
    let curr = node;
    while (!curr.isLeaf) {
      if (vec[curr.featureIdx!] <= curr.threshold!) {
        curr = curr.left!;
      } else {
        curr = curr.right!;
      }
    }
    return curr.prob;
  }

  const predictSingle = (vec: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictTree(trees[t], vec);
    }
    return sum / trees.length;
  };

  const predictProba = (rows: number[][]): number[] => rows.map(predictSingle);

  const totalImp = importanceAcc.reduce((a, b) => a + b, 0) || 1;
  const featureImportances: FeatureImportance[] = FEATURE_KEYS.map((feature, j) => ({
    feature,
    importance: importanceAcc[j] / totalImp,
  })).sort((a, b) => b.importance - a.importance);

  return {
    trees,
    predictProba,
    predictSingle,
    featureImportances,
    trainingTimeMs: Math.max(1, Math.round(performance.now() - t0)),
  };
}

/* ============================================================================
 * 3. ISOLATION FOREST (Unsupervised Recursive Random Partitioning)
 *    Liu, Ting, Zhou (2008): s(x, psi) = 2^(-E(h(x)) / c(psi))
 * ========================================================================== */
interface IsoNode {
  isLeaf: boolean;
  size: number;
  splitAttr?: number;
  splitVal?: number;
  left?: IsoNode;
  right?: IsoNode;
}

export interface TrainedIsolationForest {
  trees: IsoNode[];
  subsampleSize: number;
  predictAnomalyScore: (scaledX: number[][]) => number[];
  predictSingle: (scaledVec: number[]) => number;
  featureImportances: FeatureImportance[];
  trainingTimeMs: number;
}

function harmonicC(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  const H = Math.log(n - 1) + 0.5772156649;
  return 2 * H - (2 * (n - 1)) / n;
}

export function trainIsolationForest(
  scaledX: number[][],
  numTrees = 64,
  subsampleSize = 256,
  seed = 3141
): TrainedIsolationForest {
  const t0 = performance.now();
  const rng = mulberry32(seed);
  const n = scaledX.length;
  const d = scaledX[0]?.length ?? FEATURE_KEYS.length;
  const psi = Math.min(subsampleSize, n);
  const heightLimit = Math.ceil(Math.log2(Math.max(2, psi)));
  const cPsi = harmonicC(psi) || 1;

  const splitCounts = new Array(d).fill(0);

  function buildIsoTree(indices: number[], currentHeight: number): IsoNode {
    if (currentHeight >= heightLimit || indices.length <= 1) {
      return { isLeaf: true, size: indices.length };
    }

    // Pick random feature that has range > 0
    const perm = Array.from({ length: d }, (_, i) => i);
    for (let i = perm.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }

    let chosenAttr = -1;
    let minVal = 0;
    let maxVal = 0;

    for (const attr of perm) {
      let mn = Infinity;
      let mx = -Infinity;
      for (const idx of indices) {
        const v = scaledX[idx][attr];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      if (mx - mn > 1e-8) {
        chosenAttr = attr;
        minVal = mn;
        maxVal = mx;
        break;
      }
    }

    if (chosenAttr === -1) {
      return { isLeaf: true, size: indices.length };
    }

    const splitVal = minVal + rng() * (maxVal - minVal);
    splitCounts[chosenAttr] += 1 / (currentHeight + 1);

    const left: number[] = [];
    const right: number[] = [];
    for (const idx of indices) {
      if (scaledX[idx][chosenAttr] < splitVal) left.push(idx);
      else right.push(idx);
    }

    if (left.length === 0 || right.length === 0) {
      return { isLeaf: true, size: indices.length };
    }

    return {
      isLeaf: false,
      size: indices.length,
      splitAttr: chosenAttr,
      splitVal,
      left: buildIsoTree(left, currentHeight + 1),
      right: buildIsoTree(right, currentHeight + 1),
    };
  }

  const trees: IsoNode[] = [];
  for (let t = 0; t < numTrees; t++) {
    const sampleIndices: number[] = [];
    for (let i = 0; i < psi; i++) {
      sampleIndices.push(Math.floor(rng() * n));
    }
    trees.push(buildIsoTree(sampleIndices, 0));
  }

  function pathLength(node: IsoNode, vec: number[], currentHeight: number): number {
    if (node.isLeaf) {
      return currentHeight + harmonicC(node.size);
    }
    if (vec[node.splitAttr!] < node.splitVal!) {
      return pathLength(node.left!, vec, currentHeight + 1);
    }
    return pathLength(node.right!, vec, currentHeight + 1);
  }

  const predictSingle = (scaledVec: number[]): number => {
    let totalLen = 0;
    for (let t = 0; t < trees.length; t++) {
      totalLen += pathLength(trees[t], scaledVec, 0);
    }
    const avgPath = totalLen / trees.length;
    const rawScore = Math.pow(2, -avgPath / cPsi);
    // Stretch around 0.5 boundary slightly into clean [0,1] score while preserving monotonicity
    return Math.min(0.999, Math.max(0.001, rawScore));
  };

  const predictAnomalyScore = (rows: number[][]): number[] => rows.map(predictSingle);

  // Measure real anomaly sensitivity per feature via perturbation on a 120-row sample
  const sampleCheck = scaledX.slice(0, Math.min(120, scaledX.length));
  const baseScores = sampleCheck.map(predictSingle);
  const featSens = new Array(d).fill(0);
  for (let f = 0; f < d; f++) {
    let deltaSum = 0;
    for (let i = 0; i < sampleCheck.length; i++) {
      const perturbed = [...sampleCheck[i]];
      perturbed[f] = 2.8; // high anomaly shift along feature f
      deltaSum += Math.max(0, predictSingle(perturbed) - baseScores[i]);
    }
    featSens[f] = deltaSum + splitCounts[f] * 0.01;
  }

  const totalSens = featSens.reduce((a, b) => a + b, 0) || 1;
  const featureImportances: FeatureImportance[] = FEATURE_KEYS.map((feature, j) => ({
    feature,
    importance: featSens[j] / totalSens,
  })).sort((a, b) => b.importance - a.importance);

  return {
    trees,
    subsampleSize: psi,
    predictAnomalyScore,
    predictSingle,
    featureImportances,
    trainingTimeMs: Math.max(1, Math.round(performance.now() - t0)),
  };
}
