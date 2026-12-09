# Forecasting Five-Day Volatility with LSTM Models: SPY vs. Tesla

## Introduction

Predicting stock market volatility is important for managing financial risk because it helps investors understand market uncertainty. This project examines whether Long Short-Term Memory (LSTM) models can forecast short-term volatility more accurately than traditional statistical methods. We focus on SPY, an exchange-traded fund (ETF) that tracks the S&P 500 index, and Tesla (TSLA), a more volatile stock.

Each model uses 30 trading days of historical data with four features per day, forming a 30 × 4 matrix, to predict daily volatility over the next five trading days. We compare the LSTM models with historical-volatility persistence (the trailing five-day volatility), Heterogeneous Autoregressive (HAR) regression on 1-, 5-, and 22-day trailing volatility fitted on the training set, and a constant training-mean forecast.

## Model

### Model Architecture

Each model used 30 trading days of historical data with four features per day, forming a 30 × 4 matrix, to predict one nonnegative value of daily volatility over the next five trading days, in percent.

![LSTM Model Architecture](figures/simplified/figure_architecture_simplified.png)

The initial hidden state and cell state were zero. The days were processed sequentially using shared parameters. The final hidden state passed through dropout with probability q, a 16-neuron fully connected layer with rectified linear unit (ReLU) activation, and a single output unit. The Softplus function makes sure that predicted volatility is positive. Dropout was disabled during evaluation.

### Model Parameters

SPY used 16 hidden units and dropout of 0, while Tesla used 64 hidden units and dropout of 0.2.

| Component | SPY | TSLA |
|---|---:|---:|
| LSTM layer | 1,408 | 17,920 |
| First fully connected layer | 272 | 1,040 |
| Output layer | 17 | 17 |
| **Total parameters per model** | **1,697** | **18,977** |

The LSTM had 4(4H + H² + 2H) parameters, including input and recurrent weights and two PyTorch biases per component, where H is the number of hidden units. The fully connected layers added 16H + 16 and 17 parameters. Dropout and activations had no trainable parameters.

### Successful and Unsuccessful Predictions

We selected the forecast that had the lowest absolute error among the above median targets and the forecast that had the largest absolute error for each asset, and did not select forecasts randomly.

#### Successful Example (SPY, November 7, 2025)

The forecast given by the LSTM was 1.023%, compared to the true volatility of 1.025% and HAR's forecast of 0.762%. HAR forecast too low because SPY's five-day trailing volatility was only 0.742%, while the LSTM input also included higher values from about 20 trading days before.

#### Unsuccessful Example (SPY, April 2, 2025)

The largest errors were made when the tariff shock hit in April 2025. At the close of April 2, the LSTM model predicted 1.271%, whereas the actual volatility was 5.730%. Tariffs announced after the April 2 close were followed by price declines and an April 9 rally after a partial tariff pause. HAR also underestimated the target.

## Data

### Data Collection and Preprocessing

We collected historical daily open, high, low, close, and volume (OHLCV) data from Yahoo Finance using `yfinance`, requesting January 1, 2010, to January 1, 2026 (end date excluded). SPY had 4,024 trading days from January 4, 2010, and Tesla had 3,902 from its initial public offering (IPO) on June 29, 2010. Both ended on December 31, 2025. We used adjusted prices (`auto_adjust=True`) to account for splits and dividends.

We sorted both datasets by date and checked for missing values, duplicates, nonpositive prices or volumes, and inconsistent high and low prices (tolerance of 10⁻⁶ times the closing price). No rows were removed, and the New York Stock Exchange calendar confirmed that no expected trading days were missing.

### Summary Statistics

Summary statistics for the common return period (June 30, 2010–December 31, 2025). Returns and volatility are in daily percentages.

| Statistic | SPY | TSLA |
|---|---:|---:|
| Number of daily returns | 3,901 | 3,901 |
| Mean daily return | 0.055% | 0.145% |
| Return standard deviation | 1.079% | 3.624% |
| Minimum daily return | -11.59% | -23.65% |
| Maximum daily return | 9.99% | 21.83% |
| Mean trailing five-day volatility | 0.865% | 3.138% |
| 95th-percentile trailing volatility | 1.885% | 6.658% |
| Excess kurtosis of returns | 13.09 | 4.72 |

Tesla's average historical five-day volatility was about 3.6 times SPY's. Both assets had heavy-tailed returns, with about 30 observations each beyond four standard deviations from the mean, compared with 0.25 expected under normality.

SPY's volatility was more persistent than Tesla's, with correlations of 0.66 and 0.27 between nonoverlapping five-day volatility values. In training, the intraday price range had correlations of 0.58 and 0.20 with future volatility for SPY and Tesla, while historical five-day volatility had correlations of 0.58 and 0.12, respectively. This suggested that Tesla's volatility would be harder to predict.

### Features and Target

The following four input features were available at the close of each trading day.

| Feature | Purpose |
|---|---|
| Daily log return | Daily price changes |
| Intraday price range | Within-day price fluctuations |
| Volume change | Changes in trading activity |
| Trailing five-day volatility | Recent volatility and clustering |

Five-day volatility requires six prices, so removing five rows left 4,019 SPY and 3,897 Tesla rows. All features were finite. Recomputing them at 25 dates using only available history reproduced the stored values.

The prediction target was calculated using the root mean square of the next five daily log returns. This measures daily volatility, not cumulative five-day volatility. Future returns were used only to calculate targets. No data augmentation was used.

### Data Split and Normalization

We split forecast dates chronologically into training, validation, and testing sets.

| Dataset | Period | Samples per Asset |
|---|---|---:|
| Training | 2011–2019 | 2,259 |
| Validation | 2020–2022 | 751 |
| Testing | 2023–2025 | 747 |

Data from 2010 provided both assets with history for the 30-day window and 22-day HAR feature. Random splitting could cause leakage because consecutive inputs overlap by 29 days and targets by four. We excluded samples whose target window crossed a split boundary. Input windows could include earlier periods because those values were known at the forecast date.

Each input window ended on the forecast date. For both datasets, we standardized all features based on the training set mean and standard deviation, applying this transformation on both validation and test datasets too. We multiplied the decimal targets by 100 to express them in percentages and avoid small magnitudes. All methods used identical forecast dates for both assets.

## Training

### Training Curve

![Training and Validation Loss](figures/simplified/figure_training_curves_simplified.png)

Training and validation MSE for SPY (seed 4) and Tesla (seed 0). Faint lines show other seeds' validation losses; dashed lines mark best epochs (24 and 20).

Training loss fell sharply, whereas validation loss rose eventually. The best epochs ranged from 17–25 for SPY and 12–20 for Tesla. Validation volatility could have played a role in differences of losses; however, their divergence later made early stopping important.

### Hyperparameter Tuning

We trained both models using Adam, with default momentum coefficients of 0.9 and 0.999 and no weight decay. Each model trained for at most 100 epochs, stopping after 10 consecutive epochs without validation improvement and restoring the best weights.

We tested the following hyperparameters:

| Hyperparameter | Values Tested |
|---|---|
| Hidden size | 16, 32, 64 |
| Learning rate | 0.001, 0.0003 |
| Batch size | 32, 64 |
| Dropout rate | 0, 0.2 |

Each of the 24 configurations was trained with seeds 0–2 (72 runs per asset). We selected the configuration with the lowest average best-epoch validation MSE, trained five models with seeds 0–4, and averaged their predictions.

| Hyperparameter | SPY | TSLA |
|---|---:|---:|
| Hidden size | 16 | 64 |
| Learning rate | 0.001 | 0.001 |
| Batch size | 64 | 32 |
| Dropout rate | 0 | 0.2 |

Tuning of hyperparameters resulted in validation MSE being dropped down from 0.580 to 0.548 for SPY, and from 4.584 to 4.373 for Tesla, compared with the configurations in the proposal. For Tesla, all four best configurations used 64 hidden units, while SPY exhibited less variation between the configurations.

## Results

### Evaluation Metrics

We evaluated the models using mean absolute error (MAE) and root mean squared error (RMSE) on 747 test samples per asset. Both metrics use percentage points (pp) of daily volatility. MAE measures average absolute error, while RMSE penalizes larger errors more heavily.

We used a two-sided Diebold–Mariano (DM) test on squared-error differences, with a four-lag Newey–West variance estimate to account for overlapping targets. The normal-approximation p-values are unadjusted pairwise tests, not MAE tests.

### Quantitative Results

Test results (2023–2025). Errors are in percentage points; improvement columns show relative LSTM improvements from unrounded errors. The p-values are from DM tests against LSTM. Bold marks the lowest error per asset.

| Asset | Model | MAE | RMSE | MAE Improvement | RMSE Improvement | p-value |
|---|---|---:|---:|---:|---:|---:|
| SPY | LSTM ensemble | **0.252** | **0.428** | — | — | — |
| SPY | HAR | 0.274 | 0.465 | 7.9% | 8.0% | 0.027 |
| SPY | Persistence | 0.328 | 0.542 | 23.0% | 21.1% | 0.079 |
| SPY | Training mean | 0.294 | 0.529 | 14.1% | 19.2% | 0.099 |
| TSLA | LSTM ensemble | 1.146 | **1.578** | — | — | — |
| TSLA | HAR | **1.145** | 1.646 | -0.1% | 4.1% | 0.068 |
| TSLA | Persistence | 1.653 | 2.235 | 30.7% | 29.4% | <0.001 |
| TSLA | Training mean | 1.210 | 1.751 | 5.3% | 9.9% | 0.004 |

The LSTM achieved the lowest MAE and RMSE for SPY. Only the improvement over HAR was statistically significant in squared-error loss at the nominal 5% level (p = 0.027).

For Tesla, the LSTM achieved the lowest RMSE but a slightly higher MAE than HAR. Its squared-error improvement over HAR was not statistically significant at 5% (p = 0.068), unlike its improvements over persistence and the training mean. Persistence had the highest RMSE for both assets.

Across five seeds, individual-model RMSE was 0.430 ± 0.007 pp for SPY and 1.589 ± 0.013 pp for Tesla (mean ± standard deviation). All seeds performed better than HAR in terms of test RMSE.

### Qualitative Results

![Test Predictions](figures/simplified/figure_test_predictions_simplified.png)

Realized five-day volatility and LSTM ensemble, HAR, and persistence forecasts on the 2023–2025 test set.

The LSTM model had better performance in tracking the volatility movements of SPY than Tesla. The predicted volatility for Tesla was in the range of 2.30% to 4.64% while actual volatility was between 0.5% and 11.21%. The forecast correlation coefficient with realized volatility was 0.587 for SPY and 0.223 for Tesla against 0.480 and 0.225 for HAR.

The largest errors were made when the tariff shock hit in April 2025. At the close of April 2 for SPY and April 3 for Tesla, the LSTM model predicted 1.271% and 4.077%, whereas actual volatility was 5.730% and 11.209%, respectively. HAR also underestimated both targets.

### Justification of Model Performance

The LSTM performed reasonably given the difficulty of predicting short-term volatility, reducing errors by 21–31% compared with persistence across both assets and metrics.

SPY's more persistent volatility may explain why the models performed better for SPY. HAR explained 35.9% of training target variance for SPY but only 3.8% for Tesla. The LSTM's test R² (coefficient of determination relative to the test mean) was 0.340 and 0.049, respectively.

The LSTM showed better performance than HAR for the 75 most volatile targets per asset (top 10%, selected after testing).

| Asset | Volatility Group | LSTM RMSE | HAR RMSE |
|---|---|---:|---:|
| SPY | Top 10% | **1.113** | 1.230 |
| SPY | Remaining 90% | **0.256** | 0.268 |
| TSLA | Top 10% | **3.822** | 4.221 |
| TSLA | Remaining 90% | 1.067 | **1.011** |

For SPY, approximately 83% of the reduction in total squared error compared with HAR came from the most volatile 10% of targets.

Loss function choice could be another possible factor. Expected squared error is minimized by the conditional mean, while expected absolute error is minimized by the conditional median. Higher predictions may have reduced large errors while making predictions during calmer periods less accurate, explaining why RMSE improved but MAE did not for Tesla.

The top 10% of volatile targets represented 68% and 59% of LSTM squared errors for SPY and Tesla, respectively. The LSTM underestimated 80% of those targets for SPY and all of them for Tesla. Historical prices and volume cannot reflect unexpected future announcements.

Without feature ablation tests, we cannot separate the effects of the architecture from those of the additional price-range and volume features.

## Ethical Considerations

Predictions of volatility may turn out to be wrong. When this happens, people tend to underestimate
risks at a point where they should be most careful. In the April 2025 SPY example, actual volatility
was more than four times the predicted value. Relying on the model’s output while deciding on
exposures and margins might create unnecessary risks. Such practices could further increase the
severity of the sell-off because everyone will be caught off guard and respond simultaneously. Only
reporting averages will fail to show these flaws in the system. For it to be applicable, there needs to be stress tests done as well as proper monitoring. We selected Tesla with hindsight as a prominent
firm, and training covered a mostly calm bull market, so these findings may not apply to other stocks
or market conditions. Our results are for academic research, not investment advice. We used public
market data without redistributing it

## Authors

I (Shawn Le) completed this project individually and did all of the work.
