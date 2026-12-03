# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Choose the outcome and predictors
# Use GDM status as the outcome. A value of 1 is an event and 0 is no event.
outcome <- "gdm"
# Use three measurements available at booking as predictors.
predictors <- c("age", "bmi", "fpg_booking")

# Step 3. Check identifiers, ranges and missing values
# Verify that one identifier corresponds to one pregnancy.
stopifnot(!anyDuplicated(df$id))
# Show age, BMI and fasting glucose ranges, medians and quartiles.
print(summary(df[predictors]))
# Count missing predictors and outcomes before removing any rows.
print(colSums(is.na(df[c(outcome, predictors)])))
# Check that every recorded outcome is coded 0 or 1.
stopifnot(all(na.omit(df[[outcome]]) %in% c(0, 1)))

# Step 4. Compare the outcome across sites and years
# Count patients in each outcome group within each hospital.
by_site <- table(df$site, df[[outcome]])
# Print the counts and the proportions within hospitals.
print(by_site)
# Divide each count by its site's total to obtain proportions.
print(prop.table(by_site, margin = 1))
# Show the GDM proportion by booking year.
print(aggregate(df[[outcome]], list(year = df$booking_year), mean, na.rm = TRUE))
# Describe the predictors within each observed outcome group.
print(aggregate(df[predictors], list(event = df[[outcome]]), median, na.rm = TRUE))
