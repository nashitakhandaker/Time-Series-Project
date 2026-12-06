library(readxl)
library(dplyr)
library(lubridate)
library(forecast)
library(tseries)
library(vars)
library(nnfor)
library(ggplot2)

# Load and Prepare Dataset

data <- read.csv("data/DFW.csv")

dfw <- data %>%
  filter(AIRPORT_ID %in% c("KDFW", "DFW"),
         INCIDENT_YEAR >= 2010,
         INCIDENT_YEAR <= 2025) %>%
  mutate(INCIDENT_DATE = as.Date(INCIDENT_DATE))

# Aggregate monthly wildlife strikes
monthly <- dfw %>%
  mutate(month = floor_date(INCIDENT_DATE, "month")) %>%
  count(month, name = "strikes")

all_months <- data.frame(
  month = seq(as.Date("2010-01-01"),
              as.Date("2025-12-01"),
              by = "month")
)

monthly <- all_months %>%
  left_join(monthly, by = "month")

monthly$strikes[is.na(monthly$strikes)] <- 0

# Create monthly time series
y <- ts(monthly$strikes,
        start = c(2010, 1),
        frequency = 12)


# Exploratory Data Analysis

summary(y)

plot(y,
     main = "Monthly Wildlife Strikes at DFW",
     xlab = "Year",
     ylab = "Number of Strikes")

ggseasonplot(y)

plotts.sample.wge(
  y,
  lag.max = 48,
  arlimits = TRUE,
  periodogram = TRUE
)

pacf(y, lag.max = 48)
spec.pgram(y, log = "no")

# Stationarity and differencing
adf.test(y)
y_seasdiff <- diff(y, lag = 12)
plotts.sample.wge(
  y_seasdiff,
  lag.max = 36,
  arlimits = TRUE
)
adf.test(y_seasdiff)
ndiffs(y_seasdiff)

# Training and Testing Split
h <- 12
y_train <- window(y, end = c(2024, 12))
y_test <- window(y, start = c(2025, 1))



# ARIMA Model Selection
# Candidate 1
model1 <- auto.arima(y_train,
                     seasonal = TRUE,
                     stepwise = FALSE,
                     ic = "aicc")

# Candidate 2
model2 <- Arima(y_train,
                order = c(1, 1, 1),
                seasonal = c(0, 1, 1))

summary(model1) # AR order: 1, 0, 0, Seasonal order: 2, 1, 0; No Drift
summary(model2)

AIC(model1, model2)


# ARIMA Model Diagnostics
checkresiduals(model1)
checkresiduals(model2)

# Model coefficients
coef(model1)
coef(model2)

# White-noise variance
model1$sigma2
model2$sigma2

# White-noise standard deviation
sqrt(model1$sigma2)
sqrt(model2$sigma2)


# ARIMA Forecasting
# Six-month forecasts
plot(forecast(model1, h = 6),
     main = "ARIMA Model 1: Six-Month Forecast")

plot(forecast(model2, h = 6),
     main = "ARIMA Model 2: Six-Month Forecast")

# Twelve-month forecasts
forecast1 <- forecast(model1, h = 12)
forecast2 <- forecast(model2, h = 12)

plot(forecast1,
     main = "ARIMA Model 1: Twelve-Month Forecast")

plot(forecast2,
     main = "ARIMA Model 2: Twelve-Month Forecast")


# ARIMA Forecast Accuracy
accuracy(forecast1, y_test)
accuracy(forecast2, y_test)

# One-month forecast error
rmse1_model1 <- abs(y_test[1] - forecast1$mean[1])
rmse1_model2 <- abs(y_test[1] - forecast2$mean[1])

# First six months forecast RMSE
rmse6_model1 <- sqrt(mean(
  (y_test[1:6] - forecast1$mean[1:6])^2
))

rmse6_model2 <- sqrt(mean(
  (y_test[1:6] - forecast2$mean[1:6])^2
))


# Rolling-Window ARIMA Forecast Accuracy
window_size <- 120

errors1_1 <- c()
errors1_6 <- c()
errors2_1 <- c()
errors2_6 <- c()

for (i in window_size:(length(y) - 6)) {
  
  train <- window(
    y,
    start = time(y)[i - window_size + 1],
    end = time(y)[i]
  )
  test <- y[(i + 1):(i + 6)]
  
  fit1 <- Arima(
    train,
    order = c(1, 0, 0),
    seasonal = c(2, 1, 0),
    include.drift = FALSE)
  
  fit2 <- Arima(
    train,
    order = c(1, 1, 1),
    seasonal = c(0, 1, 1)
  )
  
  pred1 <- forecast(fit1, h = 6)
  pred2 <- forecast(fit2, h = 6)
  
  errors1_1 <- c(errors1_1,
                 (test[1] - pred1$mean[1])^2)
  
  errors2_1 <- c(errors2_1,
                 (test[1] - pred2$mean[1])^2)
  
  errors1_6 <- c(errors1_6,
                 mean((test[1:6] - pred1$mean[1:6])^2))
  
  errors2_6 <- c(errors2_6,
                 mean((test[1:6] - pred2$mean[1:6])^2))
}

rolling_results <- data.frame(
  Model = c("ARIMA Model 1", "ARIMA Model 2"),
  RMSE_1 = c(
    sqrt(mean(errors1_1)),
    sqrt(mean(errors2_1))
  ),
  RMSE_6 = c(
    sqrt(mean(errors1_6)),
    sqrt(mean(errors2_6))
  )
)


# Prepare VAR Dataset
small_monthly <- dfw %>%
  filter(SIZE == "Small") %>%
  mutate(month = floor_date(INCIDENT_DATE, "month")) %>%
  count(month, name = "small")

var_monthly <- monthly %>%
  left_join(small_monthly, by = "month")

# Counts by size. "Large" is very minimal while small dominates
# So, we split into small and all other sizes as var model inputs
table(data$SIZE, useNA = "ifany")

# Small series vs all remaining wildlife strikes
var_monthly$other <- var_monthly$strikes - var_monthly$small

var_data <- ts(
  var_monthly[, c("small", "other")],
  start = c(2010, 1),
  frequency = 12
)

plot(var_data)
cor(var_data)
plotts.sample.wge(var_data[, "small"])
plotts.sample.wge(var_data[, "other"])

# Cross-correlation
ccf(var_data[, "small"],
    var_data[, "other"],
    lag.max = 36,
    main = "Small vs Other Wildlife Strikes")

# VAR Model Selection and Estimation
var_train <- window(var_data,
                    end = c(2024, 12))

var_test <- window(var_data,
                   start = c(2025, 1))

# Select lag order
lag_selection <- VARselect(
  var_train,
  lag.max = 12,
  type = "const",
  season = 12
)

lag_selection$selection
p <- lag_selection$selection["AIC(n)"]

# Fit VAR model
var_model <- VAR(
  var_train,
  p = p,
  type = "const",
  season = 12
)

summary(var_model)


# VAR Model Diagnostics
# Stability
roots(var_model)

# Residual autocorrelation
serial.test(
  var_model,
  lags.pt = 16,
  type = "PT.adjusted"
)

var_total_res <- rowSums(residuals(var_model))
plotts.sample.wge(
  var_res,
  arlimits = TRUE,
  lag.max = 36
)

# VAR Forecasting
var_forecast <- predict(
  var_model,
  n.ahead = 12,
  ci = 0.95
)

plot(var_forecast)

# VAR Forecast Accuracy
actual <- rowSums(var_test)
small_pred <- var_forecast$fcst$small[, "fcst"]
other_pred <- var_forecast$fcst$other[, "fcst"]
predicted <- small_pred + other_pred # Total strike forecasts

# One-month forecast error
var_rmse1 <- abs(actual[1] - predicted[1])

# First six months forecast RMSE

var_rmse6 <- sqrt(mean(
  (actual[1:6] - predicted[1:6])^2
))

# Twelve-month forecast RMSE
var_rmse12 <- sqrt(mean(
  (actual - predicted)^2
))


# Rolling-Window VAR Forecast Accuracy
var_errors1 <- c()
var_errors6 <- c()

for (i in window_size:(nrow(var_data) - 6)) {
  train <- var_data[(i - window_size + 1):i, ]
  
  fit <- VAR(
    train,
    p = p,
    type = "const",
    season = 12
  )
  
  pred <- predict(fit, n.ahead = 6)
  actual6 <- rowSums(var_data[(i + 1):(i + 6), c("small", "other")])
  actual1 <- actual6[1]

  pred6 <- pred$fcst$small[1:6, "fcst"] + pred$fcst$other[1:6, "fcst"]
  pred1 <- pred6[1]

  var_errors1 <- c(
     var_errors1,
    (actual1 - pred1)^2
  )
  
  var_errors6 <- c(
    var_errors6,
    mean((actual6 - pred6)^2)
  )
}

var_rolling1 <- sqrt(mean(var_errors1))
var_rolling6 <- sqrt(mean(var_errors6))

# ===========================================================================

# 11. MLP  Model Selection and Estimation

# Fit MLP model

mlp_model <- mlp(y_train, reps = 30, comb = "mean")
mlp_model

# 11. MLP Model Diagnostics

# plot
plot(mlp_model)

# Residual diagnostics
mlp_res <- na.omit(mlp_forecast$residuals)
plotts.sample.wge(
  mlp_res,
  lag.max = 36,
  arlimits = TRUE
)

# MLP Forecasting
f_lag = h # 12 Months test
mlp_forecast <- forecast(mlp_model, h = f_lag)
plot(mlp_forecast)


# MLP Forecast Accuracy
actual <- y_test
predicted <- mlp_forecast$mean

# One-month forecast error
mlp_rmse1 <- abs(actual[1] - predicted[1])

# First six months forecast RMSE
mlp_rmse6 <- sqrt(mean(
  (actual[1:6] - predicted[1:6])^2
))

# Twelve-month forecast RMSE
mlp_rmse12 <- sqrt(mean(
  (actual - predicted)^2
))


# Rolling-Window MLP Forecast Accuracy
mlp_errors1 <- c()
mlp_errors6 <- c()

for (i in window_size:(length(y) - 6)) {
    
  train <- window(
    y,
    start = time(y)[i - window_size + 1],
    end = time(y)[i]
  )
  test <- as.numeric(y[(i + 1):(i + 6)])
  print(i)
  mlp.fit <- mlp(train, reps = 30, comb = "mean")
  mlp.pred <- forecast(mlp.fit, h = 6)

  mlp_errors1 <- c(mlp_errors1, (test[1] - mlp.pred$mean[1])^2)
  mlp_errors6 <- c(mlp_errors6, mean((test[1:6] - mlp.pred$mean[1:6])^2))
}

mlp_rolling1 <- sqrt(mean(mlp_errors1))
mlp_rolling6 <- sqrt(mean(mlp_errors6))

# ===========================================================================
# Final Model Comparison

final_results <- data.frame(
  Model = c(
    "ARIMA Model 1",
    "ARIMA Model 2",
    "VAR",
    "MLP"
  ),
  
  RMSE_1 = c(
    rmse1_model1,
    rmse1_model2,
    var_rmse1,
    mlp_rmse1
  ),
  
  RMSE_6 = c(
    rmse6_model1,
    rmse6_model2,
    var_rmse6,
    mlp_rmse6
  ),
  
  Rolling_RMSE_1 = c(
    rolling_results$RMSE_1,
    var_rolling1,
    mlp_rolling1
  ),
  
  Rolling_RMSE_6 = c(
    rolling_results$RMSE_6,
    var_rolling6,
    mlp_rolling6
  )
)

print(final_results)

# ===========================================================================
# Ensemble: SARIMA + VAR

actual <- y_test

# SARIMA forecasts
sarima_pred <- forecast1$mean

# VAR forecasts (reconstruct total wildlife strikes)
var_pred <- var_forecast$fcst$small[, "fcst"] + var_forecast$fcst$other[, "fcst"]

# Equal-weight ensemble
ensemble_pred <- 0.5 * sarima_pred + 0.5 * var_pred

# Convert to time series
ensemble_ts <- ts(
  ensemble_pred,
  start = start(y_test),
  frequency = 12
)

# Forecast errors
ensemble_res <- actual - ensemble_pred

# Forecast accuracy
ensemble_rmse1 <- abs(ensemble_res[1])
ensemble_rmse6 <- sqrt(mean(ensemble_res[1:6]^2))
ensemble_rmse12 <- sqrt(mean(ensemble_res^2))

print(c(
  RMSE_1 = ensemble_rmse1,
  RMSE_6 = ensemble_rmse6,
  RMSE_12 = ensemble_rmse12
))

plot(
  y_test,
  type = "o",
  col = "black",
  lwd = 2,
  ylim = range(c(actual,
                 sarima_pred,
                 var_pred,
                 ensemble_pred)),
  main = "SARIMA + VAR Ensemble Forecast",
  xlab = "Year",
  ylab = "Number of Wildlife Strikes"
)
