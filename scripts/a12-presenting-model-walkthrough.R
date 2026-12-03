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
# Fit a logistic model using only the development data.
model <- glm(formula, data = train, family = binomial())

# Step 4. Read the coefficients and calculate the linear predictor
# Read the fitted intercept and slopes by their column names.
beta <- coef(model)
# Print all the terms needed to reproduce a prediction.
print(beta)
# Define the patient's age, BMI and fasting glucose at booking.
patient <- data.frame(age = 34, bmi = 32, fpg_booking = 4.9)
# Start the linear predictor at the fitted intercept.
lp <- beta[["(Intercept)"]]
# Add each predictor multiplied by its own coefficient.
for (name in predictors) {
  # Extract the patient's value for this predictor.
  lp <- lp + beta[[name]] * patient[[name]]
}
# Print the result on the log-odds scale.
print(lp)

# Step 5. Turn log-odds into a probability
# Apply the inverse logistic transformation to obtain a probability.
risk <- plogis(lp)
# Get the same prediction through the fitted model's built-in function.
check <- predict(model, newdata = patient, type = "response")
# Confirm that the two values agree before formatting.
stopifnot(abs(risk - check) < 1e-10)
# Report the predicted GDM risk as a percentage.
print(100 * risk)
