library(readxl)
library(dplyr)
library(lubridate)
library(forecast)
library(tseries)
library(vars)
library(ggplot2)

# 1. Load and Prepare Dataset

data <- read_excel("data/Public.xlsx")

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


# 2. Exploratory Data Analysis

summary(y)

plot(y,
     main = "Monthly Wildlife Strikes at DFW",
     xlab = "Year",
     ylab = "Number of Strikes")

ggseasonplot(y)

acf(y)
pacf(y)

spec.pgram(y, log = "no")

# Stationarity and differencing

adf.test(y)
ndiffs(y)
nsdiffs(y)


# 3. Training and Testing Split

h <- 12

y_train <- head(y, length(y) - h)
y_test <- tail(y, h)


# 4. ARIMA Model Selection

# Candidate 1

model1 <- auto.arima(y_train,
                     seasonal = TRUE)

# Candidate 2

model2 <- Arima(y_train,
                order = c(1, 1, 1),
                seasonal = c(0, 1, 1))

summary(model1)
summary(model2)

AIC(model1, model2)


# 5. ARIMA Model Diagnostics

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


# 6. ARIMA Forecasting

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


# 7. ARIMA Forecast Accuracy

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


# 8. Rolling-Window ARIMA Forecast Accuracy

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
  
  test <- as.numeric(y[(i + 1):(i + 6)])
  
  fit1 <- Arima(
    train,
    order = c(1, 0, 0),
    seasonal = c(1, 1, 0),
    include.drift = TRUE
  )
  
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
                 (test[6] - pred1$mean[6])^2)
  
  errors2_6 <- c(errors2_6,
                 (test[6] - pred2$mean[6])^2)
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


# 9. Prepare VAR Dataset

large_monthly <- dfw %>%
  filter(SIZE == "Large") %>%
  mutate(month = floor_date(INCIDENT_DATE, "month")) %>%
  count(month, name = "large")

var_monthly <- monthly %>%
  left_join(large_monthly, by = "month")

var_monthly$large[is.na(var_monthly$large)] <- 0

var_data <- ts(
  var_monthly[, c("strikes", "large")],
  start = c(2010, 1),
  frequency = 12
)

plot(var_data)
cor(var_data)


# 10. VAR Model Selection and Estimation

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


# 11. VAR Model Diagnostics

# Stability

roots(var_model)

# Residual autocorrelation

serial.test(
  var_model,
  lags.pt = 16,
  type = "PT.adjusted"
)

plot(residuals(var_model))


# 12. VAR Forecasting

var_forecast <- predict(
  var_model,
  n.ahead = 12,
  ci = 0.95
)

plot(var_forecast)


# 13. VAR Forecast Accuracy

actual <- as.numeric(var_test[, "strikes"])
predicted <- var_forecast$fcst$strikes[, "fcst"]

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


# 14. Rolling-Window VAR Forecast Accuracy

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
  
  actual1 <- var_data[i + 1, "strikes"]
  actual6 <- var_data[i + 6, "strikes"]
  
  pred1 <- pred$fcst$strikes[1, "fcst"]
  pred6 <- pred$fcst$strikes[6, "fcst"]
  
  var_errors1 <- c(
    var_errors1,
    (actual1 - pred1)^2
  )
  
  var_errors6 <- c(
    var_errors6,
    (actual6 - pred6)^2
  )
}

var_rolling1 <- sqrt(mean(var_errors1))
var_rolling6 <- sqrt(mean(var_errors6))


# 15. Final Model Comparison

final_results <- data.frame(
  Model = c(
    "ARIMA Model 1",
    "ARIMA Model 2",
    "VAR"
  ),
  
  RMSE_1 = c(
    rmse1_model1,
    rmse1_model2,
    var_rmse1
  ),
  
  RMSE_6 = c(
    rmse6_model1,
    rmse6_model2,
    var_rmse6
  ),
  
  Rolling_RMSE_1 = c(
    rolling_results$RMSE_1,
    var_rolling1
  ),
  
  Rolling_RMSE_6 = c(
    rolling_results$RMSE_6,
    var_rolling6
  )
)

print(final_results)