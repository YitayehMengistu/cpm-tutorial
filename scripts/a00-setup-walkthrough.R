# Run from the course folder containing _quarto.yml.

# Step 1. Load the teaching cohort
# Store the CSV as a data frame called df. Each row is one pregnancy.
df <- read.csv("data/cpm_pregnancy_cohort.csv")

# Step 2. Check the rows and the identifier
# Print the number of pregnancies and variables.
print(dim(df))
# Stop if a patient ID appears more than once.
stopifnot(!anyDuplicated(df$id))
# Show five pregnancies with their hospital, year and GDM outcome.
print(head(df[c("id", "site", "booking_year", "gdm")], 5))

# Step 3. Count outcomes and missing values
# Read the three binary outcome columns. Each event is coded 1.
outcomes <- c("gdm", "gdm_adips2025", "preeclampsia")
# Sum the ones in each column to count the events.
print(colSums(df[outcomes], na.rm = TRUE))
# Count missing BMI and booking fasting glucose values.
print(colSums(is.na(df[c("bmi", "fpg_booking")])))
# Summarise 2-hour glucose in its original units.
print(summary(df$ogtt_2h))

# Step 4. Record the software version
# Print the R version and attached packages for your analysis notes.
sessionInfo()
