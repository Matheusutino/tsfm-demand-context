# Experimental methodology

Method names follow [the terminology specification](NAMING.md). Activity-Weighted Ensemble Transfer is the
continuous, validation-calibrated combination of individual and ensemble forecasts.

Chronos-2 revision `29ec3766d36d6f73f0696f85560a422f50e8498c` is evaluated
without fine-tuning, using float32 inference and nonnegative q50 forecasts.
Products within a cluster share attention context; query blocking preserves all
keys and values and does not split a cluster into independent channel forecasts.

TimesFM 3 and Toto 2.0-313M are additional backends with the source and checkpoint pinned in
`configs/timesfm3.yaml` and `configs/toto313m.yaml`. They use the same cohorts, K candidates, origins, seeds,
point rule and calibration protocol. Moirai 1.1-R Base is the fourth backbone.

## Grouping and interventions

Soft-DTW divergence is computed on log1p-transformed, standardized recent demand.
The weekly representation uses 52 weeks and two-week bins (UCI Weekly: 26 weeks); the monthly
representation uses 12 months and one-month bins. K-medoids uses the exact distance matrix of the clustered products, gamma 0.1, five initializations, and at most 100 iterations.
K is selected per dataset and backbone on validation MAE; see [PROTOCOL_V10.md](PROTOCOL_V10.md).

Five treatments of inactive and intermittent products are compared and one is selected on validation; see [PROTOCOL_V10.md](PROTOCOL_V10.md).
Partition Ensemble averages forecasts across partitions. The seed sequence is
`[11,29,47,61,73,89,97,103,113,127]`;
smaller ensembles use its prefix.
Soft-DTW contexts report averages of seed-level MAEs. Ensembles average predictions
before computing errors.

## Continuous transfer

Mixtures use `(1-w) * individual + w * Partition Ensemble`. Equal Transfer fixes `w=0.5`;
Global Transfer calibrates a global weight. Activity-Weighted Ensemble Transfer uses a sigmoid
of four standardized historical features: weighted soft frequency, frequency
change, relative log volume, and historical log volume.

Soft activity is `a=1-exp(-units)`. A pooled pseudo-period regularizes the rate,
`p=(sum(a)+population_mean(a))/(c+1)`. Exponential decay uses `tau=multiplier/p`
with the full observed history. The multiplier candidates are `[0.5,1,2,4]`;
L2 penalties are `[0.0001,0.001,0.01]`. No threshold resets a product's state when
one unit is sold. These are explicit modelling choices, not a parameter-free rule.

Origins are listed in [PROTOCOL_V10.md](PROTOCOL_V10.md). The gate is fitted on the first half of
the validation origins, its decay and penalty are selected on later origins with disjoint
targets, and it is refitted on all validation origins. Calibrations of every ensemble size
are frozen before test evaluation. Post-refit validation metrics are in-sample.

## Interpretation

Report per-product MAE across concatenated horizons, then average across products.
Aggregate forecasts by summation for family and total metrics. No statistical
tests or intervals are computed: products, origins and backbones of one dataset are
not independent. Weekly tests
were inspected during method development, so their gate results remain exploratory.

## Shared mathematical formulation

These equations describe the experimental mechanisms for all four backends;
backend documents describe tensor layouts, attention and checkpoint settings.
Let $F_\theta(Y_{G,<c})_i$ denote the frozen model's clipped median for product
$i$ using the complete group $G$ and history strictly before origin $c$.
For partition $G_s$ at seed $s$,

$$\hat y^{\mathrm{ind}}_{i,c+h}=F_\theta(Y_{\{i\},<c})_{i,h},\qquad
\hat y^{s}_{i,c+h}=F_\theta(Y_{G_s(i),<c})_{i,h}.$$

Unknown periods cannot establish inactivity.

Let PE denote Partition Ensemble.

$$\hat y^{\mathrm{PE}}_{i,c+h}=\frac1S\sum_{s=1}^{S}\hat y^s_{i,c+h}.$$

Activity-Weighted Ensemble Transfer acts on forecasts through a convex mixture:

$$\hat y^{\mathrm{AWET}}_{i,c+h}=(1-w_{ic})\hat y^{\mathrm{ind}}_{i,c+h}
+w_{ic}\hat y^{\mathrm{PE}}_{i,c+h},\qquad
w_{ic}=\sigma(\beta_0+\beta^\top z_{ic}).$$

Here $z$ contains the four historical features standardized using validation
calibration blocks; the intercept is unpenalized. Fixed transfer uses a single
$w\in[0,1]$; equal transfer uses $w=1/2$. Gate parameters minimize validation
mean SKU MAE (normalized by the individual validation MAE) plus
$\lambda\|\beta\|_2^2/2$, with the implementation's non-intercept parameter
penalty. Optimization starts at both the fitted fixed weight and the neutral gate.
The feature decay multiplier and penalty are selected on the later validation origins
before refitting on all of them. No model weights are updated.

For Food Demand, observed-history counts replace calendar counts in activity-rate
estimation; weighted features normalize over observed records. Its origins and
validation-only K selection are specified in [FOOD_DEMAND.md](FOOD_DEMAND.md).
The model-independent equations for all errors, including ForecastBias, and
computational-cost accounting are specified in [EVALUATION.md](EVALUATION.md).

## Historical activity features

For observed past periods $t<c$, let $a_{it}=1-\exp(-y_{it})$,
$\bar a_i$ be its historical mean and $\bar y_i$ the historical mean demand.
With $n_i$ observed past periods and the pooled observed activity $\bar a$,

$$p_{ic}=\frac{\sum_{t<c,\,\mathrm{obs}}a_{it}+\bar a}{n_i+1},\qquad
\tau_{ic}=\frac{m}{\max(p_{ic},10^{-12})},\qquad
v_{itc}=\frac{\mathbf1_{it,\mathrm{obs}}\exp[-(c-1-t)/\tau_{ic}]}
{\sum_{u<c,\,\mathrm{obs}}\exp[-(c-1-u)/\tau_{ic}]}.$$

The feature vector before validation standardization is

$$x_{ic}=\left[
\sum_t v_{itc}a_{it},\quad
\sum_t v_{itc}a_{it}-\bar a_i,\quad
\log(1+\sum_t v_{itc}y_{it})-\log(1+\bar y_i),\quad
\log(1+\bar y_i)
\right].$$

The multiplier $m$ controls decay in native calendar periods. Missing observations
are excluded from both historical averages and weight normalization. The numerical
implementation stabilizes exponentials by subtracting their row maximum.
Neither the feature calculation nor the gate reads future labels at inference.

## Temporal distance

After binning, log transformation and within-series standardization, denote the
recent temporal representation by $r_i$. For local squared Euclidean cost, the
Soft-DTW divergence used for grouping is

$$D_\gamma(r_i,r_j)=\max\left(0,
\mathrm{sDTW}_\gamma(r_i,r_j)-\tfrac12\mathrm{sDTW}_\gamma(r_i,r_i)
-\tfrac12\mathrm{sDTW}_\gamma(r_j,r_j)\right),\qquad\gamma=0.1.$$

K-medoids is initialized with `seed + K` and may choose any clustered product as a medoid. All model backends receive the same grouping protocol; model
accuracy is not used to change partitions on test origins.

For a calibration block set, let $s$ be individual-forecast mean SKU MAE, bounded
below by $10^{-6}$. The fitted gate objective is

$$\mathcal L(\beta)=\frac{1}{sN_{\mathrm{obs}}}\sum_{i:n_i>0}
\frac{1}{n_i}\sum_{c,h:\,\mathrm{obs}}\left(\sqrt{e_{ich}(\beta)^2+d^2}-d\right)
+\frac\lambda2\sum_{j=1}^4\beta_j^2,\qquad d=0.01\,s.$$

The intercept is bounded in $[-12,12]$ and slopes in $[-8,8]$. L-BFGS-B uses at
most 300 iterations, `ftol=1e-10` and `gtol=1e-7`; among successful starts, the
smaller penalized training objective is retained. These bounds and numerical
stabilizers are common to all backends and are not selected using test labels.

Moirai 1.1-R Base is an additional multivariate backbone with the same grouping,
transfer and evaluation protocol. Its native distribution is converted to an
empirical median under a predefined sampling rule; see [MOIRAI11.md](MOIRAI11.md).
Its environment, fixed patch size and sampling cost are recorded explicitly.

Protocol v10 includes the matched-random, feature,
fixed-decay, classical and all-product-context controls specified in
[ABLATIONS.md](ABLATIONS.md).
