# Run from the course folder containing _quarto.yml.

# Step 1. Enter the planning assumptions for GDM
# Specify the anticipated GDM event proportion in the target population.
prevalence <- 0.166
# Count candidate terms, including separate terms for factors or splines.
parameters <- 20
# Set the anticipated Cox–Snell R² from the planning scenario.
expected_r2 <- 0.1613
# Target no more than about 10% shrinkage.
shrinkage <- 0.90

# Step 2. Calculate the required size and try the rare outcome
# Ask for the sample size for a binary model with these GDM inputs.
gdm_size <- pmsampsize::pmsampsize(type = "b", csrsquared = expected_r2,
  parameters = parameters, prevalence = prevalence, shrinkage = shrinkage)
# Read the minimum sample size and expected events in the calculator output.
print(gdm_size)
# Repeat with the pre-eclampsia assumptions, including its lower prevalence.
pe_size <- pmsampsize::pmsampsize(type = "b", csrsquared = 0.0316,
  parameters = 15, prevalence = 0.029, shrinkage = shrinkage)
# Compare the sample sizes required for the two planned models.
print(pe_size)
