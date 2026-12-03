# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome <- "gdm"
# Use three measurements available at booking as predictors.
predictors <- c("age", "bmi", "fpg_booking")

# Identify the columns required for this complete-case example.
needed <- c(outcome, predictors, "booking_year")
# Keep only rows with complete values for those columns.
df <- df[complete.cases(df[needed]), ]
# Build the model formula from the outcome and predictor names.
formula <- reformulate(predictors, response = outcome)

# Step 3. Fit the model in the earlier years
# Select early bookings as the development data.
train <- df[df$booking_year <= 2022, ]
# Reserve all 2023–2024 rows for evaluating the locked model.
test <- df[df$booking_year >= 2023, ]

# Fit a logistic model using only the development data.
model <- glm(formula, data = train, family = binomial())

# Step 4. Tune a lasso in the development data
# Fix the random fold assignments so you can repeat the example.
set.seed(2026)
# Convert the predictor columns into the numeric matrix glmnet expects.
x_train <- as.matrix(train[predictors])
# Read the outcomes in the same row order as x_train.
y_train <- train[[outcome]]
# Select a lasso penalty with five-fold cross-validation of the training rows.
lasso <- glmnet::cv.glmnet(x_train, y_train, family = "binomial", alpha = 1,
  nfolds = 5, type.measure = "deviance")
# Read the penalty minimising the average validation error.
print(lasso$lambda.min)

# Step 5. Compare held-out Brier score
# Get the ordinary regression model's predictions for the later rows.
baseline <- predict(model, newdata = test, type = "response")
# Construct the later predictor matrix with the same column order.
x_test <- as.matrix(test[predictors])
# Apply the lasso at the penalty chosen in training.
penalised <- drop(predict(lasso, newx = x_test, s = "lambda.min", type = "response"))
# Read the matching observed outcomes.
observed <- test[[outcome]]
# Square prediction errors separately for ordinary regression and lasso.
errors <- cbind(ordinary = (observed - baseline)^2, lasso = (observed - penalised)^2)
# Compute Brier score on the same later records for both models.
print(colMeans(errors))
