# Native R examples for the simulated pregnancy cohort. Run from the Quarto root.
# Each fit estimates predictor imputation and spline knots from its training set.
set.seed(2026)

course_read <- function() {
  d <- read.csv("data/cpm_pregnancy_cohort.csv", stringsAsFactors = FALSE)
  stopifnot(nrow(d) == 10000L, !anyNA(d$id), !anyDuplicated(d$id))
  d$map <- d$dbp + (d$sbp - d$dbp) / 3
  d
}
course_save <- function(name, object) {
  dir.create("outputs", showWarnings = FALSE)
  write.csv(object, file.path("outputs", paste0(name, "-r.csv")), row.names = FALSE)
}
course_columns <- function(outcome, marker = FALSE) {
  if (outcome == "preeclampsia") {
    return(c("age", "bmi", "map", "nulliparous", "prior_pe", "chronic_htn", "ivf",
             if (marker) "plgf_mom"))
  }
  c("age", "bmi", "fpg_booking", "parity_1", "parity_2", "eth_sa", "eth_ea",
    "eth_pacific", "prior_gdm", "family_hx_dm", "pcos_pmos",
    if (marker) "hba1c_booking")
}
course_base <- function(d) {
  d$nulliparous <- as.integer(d$parity == 0)
  d$parity_1 <- as.integer(d$parity == 1)
  d$parity_2 <- as.integer(d$parity == 2)
  d$eth_sa <- as.integer(d$ethnicity == "South Asian")
  d$eth_ea <- as.integer(d$ethnicity == "East Asian")
  d$eth_pacific <- as.integer(d$ethnicity == "Pacific")
  d
}
course_aux <- function(d) {
  with(d, cbind(1, (age - 30) / 10, parity_1, parity_2, eth_sa, eth_ea,
                eth_pacific, family_hx_dm, chronic_htn))
}
course_scale <- list(age = c(30, 10), bmi = c(25, 5), fpg_booking = c(4.5, 1),
                     hba1c_booking = c(30, 10), map = c(80, 10), plgf_mom = c(1, 1))
course_fill <- function(spec, frame) {
  d <- course_base(frame)
  auxiliary <- course_aux(d)
  for (name in spec$names) {
    rule <- spec$imp[[name]]
    if (!is.null(rule)) {
      miss <- is.na(d[[name]])
      values <- as.numeric(auxiliary[miss, , drop = FALSE] %*% rule$coef)
      d[[name]][miss] <- pmin(pmax(values, rule$range[1]), rule$range[2])
    }
    stopifnot(!anyNA(d[[name]]))
    unit <- course_scale[[name]]
    if (!is.null(unit)) d[[name]] <- (d[[name]] - unit[1]) / unit[2]
  }
  d
}
course_rcs <- function(x, k) {
  cube <- function(z) pmax(z, 0)^3
  (cube(x - k[1]) - cube(x - k[2]) * (k[3] - k[1]) / (k[3] - k[2]) +
     cube(x - k[3]) * (k[2] - k[1]) / (k[3] - k[2])) / (k[3] - k[1])^2
}
course_build <- function(frame, outcome, marker = FALSE) {
  d <- course_base(frame)
  columns <- course_columns(outcome, marker)
  auxiliary <- course_aux(d)
  spec <- list(names = columns, imp = list(), knots = list())
  targets <- intersect(columns, c("bmi", "fpg_booking", "hba1c_booking", "map", "plgf_mom"))
  for (name in targets) {
    observed <- !is.na(d[[name]])
    coef <- lm.fit(auxiliary[observed, , drop = FALSE], d[[name]][observed])$coefficients
    coef[is.na(coef)] <- 0
    spec$imp[[name]] <- list(coef = coef, range = range(d[[name]][observed]))
  }
  filled <- course_fill(spec, frame)
  for (name in c("age", "bmi")) {
    knots <- unname(quantile(filled[[name]], c(.1, .5, .9)))
    if (all(diff(knots) > 0)) spec$knots[[name]] <- knots
  }
  spec
}
course_design <- function(spec, frame) {
  d <- course_fill(spec, frame)
  result <- matrix(1, nrow(d), 1, dimnames = list(NULL, "Intercept"))
  for (name in spec$names) {
    result <- cbind(result, d[[name]])
    colnames(result)[ncol(result)] <- name
    knots <- spec$knots[[name]]
    if (!is.null(knots)) {
      result <- cbind(result, course_rcs(d[[name]], knots))
      colnames(result)[ncol(result)] <- paste0(name, "_rcs")
    }
  }
  result
}
course_fit <- function(d, outcome, marker = FALSE) {
  spec <- course_build(d, outcome, marker)
  x <- course_design(spec, d)
  y <- d[[outcome]]
  binary <- outcome != "ogtt_2h"
  if (binary) {
    m <- glm.fit(x, y, family = binomial())
    stopifnot(m$converged, all(is.finite(m$coefficients)))
    sigma <- NA_real_
    information <- crossprod(x, m$weights * x)
  } else {
    m <- lm.fit(x, y)
    sigma <- sqrt(sum(m$residuals^2) / m$df.residual)
    information <- crossprod(x) / sigma^2
  }
  list(spec = spec, coefficients = m$coefficients, binary = binary,
       sigma = sigma, df = nrow(x) - ncol(x), covariance = solve(information))
}
course_predict <- function(model, data, link = FALSE) {
  p <- as.numeric(course_design(model$spec, data) %*% model$coefficients)
  if (model$binary && !link) plogis(p) else p
}
course_metrics <- function(y, p, outcome) {
  if (outcome == "ogtt_2h") {
    return(c(r2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2), mean_error = mean(y - p),
             slope = unname(coef(lm(y ~ p))[2]), rmse = sqrt(mean((y - p)^2)),
             mae = mean(abs(y - p))))
  }
  p <- pmin(pmax(p, 1e-8), 1 - 1e-8)
  lp <- qlogis(p)
  events <- sum(y)
  rate <- mean(y)
  auc <- if (events > 0 && events < length(y)) {
    (sum(rank(p)[y == 1]) - events * (events + 1) / 2) / (events * (length(y) - events))
  } else NA_real_
  if (rate == 0 || rate == 1) return(c(auc = auc, oe = rate / mean(p), brier = mean((y-p)^2)))
  intercept <- unname(coef(glm(y ~ 1, family = binomial(), offset = lp))[1])
  slope <- unname(coef(glm(y ~ lp, family = binomial()))[2])
  lnull <- mean(dbinom(y, 1, rate, log = TRUE))
  leval <- mean(dbinom(y, 1, p, log = TRUE))
  cox <- -expm1(2 * (lnull - leval))
  c(auc = auc, oe = rate / mean(p), cal_intercept = intercept, slope = slope,
    brier = mean((y-p)^2), scaled_brier = 1 - mean((y-p)^2) / (rate * (1 - rate)),
    cox_snell_r2 = cox, nagelkerke_r2 = cox / -expm1(2 * lnull))
}
course_nb <- function(y, p, threshold) {
  mean(y * (p >= threshold)) - threshold / (1 - threshold) * mean((1 - y) * (p >= threshold))
}
course_hold <- function(d, outcome, group = "site") {
  parts <- lapply(sort(unique(d[[group]])), function(level) {
    held <- d[[group]] == level
    model <- course_fit(d[!held, ], outcome)
    data.frame(level = level, n = sum(held),
               t(course_metrics(d[[outcome]][held], course_predict(model, d[held, ]), outcome)))
  })
  do.call(rbind, parts)
}
course_bootstrap <- function(d, outcome, reps = 500L) {
  y <- d[[outcome]]
  base <- course_predict(course_fit(d, outcome), d)
  apparent <- course_metrics(y, base, outcome)
  optimism <- matrix(NA_real_, reps, length(apparent))
  predictions <- matrix(NA_real_, nrow(d), reps)
  for (i in seq_len(reps)) {
    records <- sample.int(nrow(d), replace = TRUE)
    fit <- course_fit(d[records, ], outcome)
    p <- course_predict(fit, d)
    optimism[i, ] <- course_metrics(y[records], p[records], outcome) - course_metrics(y, p, outcome)
    predictions[, i] <- p
  }
  o <- colMeans(optimism)
  course_save(paste0(outcome, "-optimism"),
              data.frame(measure = names(apparent), apparent, optimism = o, corrected = apparent - o))
  course_save(paste0(outcome, "-leave-site-out"), course_hold(d, outcome))
  course_save(paste0(outcome, "-leave-year-out"), course_hold(d, outcome, "booking_year"))
  width <- apply(predictions, 1, function(x) diff(quantile(x, c(.025, .975))))
  course_save(paste0(outcome, "-stability"), data.frame(reps = reps,
      mean_abs_difference = mean(abs(predictions - base)), median_interval_width = median(width)))
}
course_eval <- function(train, test, outcome, reps) {
  model <- course_fit(train, outcome)
  y <- test[[outcome]]
  p <- course_predict(model, test)
  m <- course_metrics(y, p, outcome)
  intervals <- replicate(reps, {
    i <- sample.int(length(y), replace = TRUE)
    course_metrics(y[i], p[i], outcome)
  })
  course_save(paste0(outcome, "-temporal-metrics"),
              data.frame(metric = names(m), estimate = m,
                         lower_95 = apply(intervals, 1, quantile, .025, na.rm = TRUE),
                         upper_95 = apply(intervals, 1, quantile, .975, na.rm = TRUE)))
  conditional <- lapply(c("site", "ethnicity"), function(group) {
    do.call(rbind, lapply(unique(test[[group]]), function(level) {
      j <- test[[group]] == level
      result <- course_metrics(y[j], p[j], outcome)
      data.frame(group = group, level = level, n = sum(j), metric = names(result), value = result)
    }))
  })
  course_save(paste0(outcome, "-temporal-subgroups"), do.call(rbind, conditional))
  if (outcome == "ogtt_2h") {
    x <- course_design(model$spec, test)
    se <- sqrt(model$sigma^2 + rowSums((x %*% model$covariance) * x))
    q <- qt(.975, model$df)
    course_save("ogtt_2h-coverage", data.frame(coverage = mean(abs(y - p) <= q * se),
                                               mean_width = mean(2 * q * se)))
    thresholds <- seq(.05, .25, .05)
    rows <- lapply(c(8.5, 9), function(cut) {
      risk <- pt((cut - p) / se, df = model$df, lower.tail = FALSE)
      data.frame(cutoff = cut, threshold = thresholds,
                 net_benefit = sapply(thresholds, function(t) course_nb(y >= cut, risk, t)))
    })
    course_save("ogtt_2h-decision", do.call(rbind, rows))
  } else {
    thresholds <- if (outcome == "gdm") seq(.05, .25, .05) else seq(.01, .05, .01)
    course_save(paste0(outcome, "-temporal-decision"),
                data.frame(threshold = thresholds,
                           model = sapply(thresholds, function(t) course_nb(y, p, t)),
                           all = sapply(thresholds, function(t) course_nb(y, rep(1,length(y)), t)),
                           none = 0))
  }
}
course_update <- function(train, test, outcome) {
  model <- course_fit(train, outcome)
  lp <- course_predict(model, test, link = TRUE)
  fit_rows <- test$booking_year == 2023
  eval_rows <- test$booking_year == 2024
  targets <- if (outcome == "gdm") c(outcome, "gdm_adips2025") else outcome
  rows <- lapply(targets, function(target) {
    y <- test[[target]][fit_rows]
    score <- lp[fit_rows]
    if (model$binary) {
      shift <- coef(glm(y ~ 1, offset = score, family = binomial()))
      update <- coef(glm(y ~ score, family = binomial()))
      preds <- list(locked = plogis(lp[eval_rows]), intercept = plogis(shift + lp[eval_rows]),
                    both = plogis(update[1] + update[2] * lp[eval_rows]))
    } else {
      shift <- mean(y - score)
      update <- coef(lm(y ~ score))
      preds <- list(locked = lp[eval_rows], intercept = shift + lp[eval_rows],
                    both = update[1] + update[2] * lp[eval_rows])
    }
    do.call(rbind, lapply(names(preds), function(name) {
      data.frame(target = target, update = name,
                 t(course_metrics(test[[target]][eval_rows], preds[[name]], outcome)))
    }))
  })
  course_save(paste0(outcome, "-external-update"), do.call(rbind, rows))
}
course_external_size <- function(train, outcome) {
  model <- course_fit(train, outcome)
  lp <- course_predict(model, train, link = TRUE)
  prevalence <- if (outcome == "gdm") .166 else .029
  auc <- if (outcome == "gdm") .80 else .78
  threshold <- if (outcome == "gdm") .10 else .02
  print(pmvalsampsize::pmvalsampsize(type = "b", prevalence = prevalence,
           cstatistic = auc, lpnormal = c(mean(lp), sd(lp)),
           oeciwidth = .2, csciwidth = .2, cstatciwidth = .1,
           threshold = threshold, sensitivity = .65, specificity = .70,
           nbciwidth = .02, simobs = 100000, seed = 2026))
}
course_multiple <- function(d, outcome) {
  names <- course_columns(outcome)
  frame <- course_base(d)
  candidates <- unique(c(names, "site", "booking_year", outcome))
  original <- frame[, candidates]
  m <- max(20L, ceiling(100 * mean(!complete.cases(original))))
  spec <- course_build(d, outcome)
  # Keep one set of knots when pooling coefficients from completed datasets.
  method <- ifelse(colSums(is.na(original)) > 0, "pmm", "")
  imp <- mice::mice(original, m = m, maxit = 5, method = method, seed = 2026,
                    donors = 5, printFlag = FALSE)
  estimates <- variances <- vector("list", m)
  for (k in seq_len(m)) {
    completion <- mice::complete(imp, k)
    imputed <- d
    for (name in intersect(names, names(d))) imputed[[name]] <- completion[[name]]
    x <- course_design(spec, imputed)
    y <- imputed[[outcome]]
    if (outcome == "ogtt_2h") {
      model <- lm.fit(x, y)
      covariance <- solve(crossprod(x)) * sum(model$residuals^2) / model$df.residual
    } else {
      model <- glm.fit(x, y, family = binomial())
      covariance <- solve(crossprod(x, model$weights * x))
    }
    estimates[[k]] <- model$coefficients
    variances[[k]] <- diag(covariance)
  }
  within <- rowMeans(do.call(cbind, variances))
  estimates <- do.call(cbind, estimates)
  between <- apply(estimates, 1, var)
  total <- within + (1 + 1/m) * between
  pooled <- rowMeans(estimates)
  course_save(paste0(outcome, "-pooled"), data.frame(term = names(pooled), m,
      coefficient = pooled, within, between, total, lower_95 = pooled - 1.96 * sqrt(total),
      upper_95 = pooled + 1.96 * sqrt(total)))
}
course_sample <- function(outcome) {
  if (outcome == "ogtt_2h") {
    for (r2 in c(.20, .25, .30)) {
      print(pmsampsize::pmsampsize(type = "c", rsquared = r2, parameters = 14,
                                  intercept = 6.22, sd = 1.45, shrinkage = .9))
    }
  } else {
    inputs <- if (outcome == "gdm") c(.166, 20, .80) else c(.029, 15, .78)
    for (cstat in inputs[3] + c(-.05, 0, .05)) {
      print(pmsampsize::pmsampsize(type = "b", cstatistic = cstat,
        parameters = inputs[2], prevalence = inputs[1], shrinkage = .9, seed = 2026))
    }
  }
}
course_continuous_validation_size <- function(r2, outcome_sd, slope = 1,
                                              r2_se = .0255, mean_error_se = .10 / 1.96,
                                              slope_se = .051) {
  # Equations 7, 10, 13 and 14 of Archer et al. (2021).
  n_r2 <- ceiling(4 * r2 * (1 - r2)^2 / r2_se^2)
  n_mean <- ceiling(outcome_sd^2 * (1 - r2) / mean_error_se^2)
  n_slope <- ceiling(slope^2 * (1 - r2) / (slope_se^2 * r2) + 1)
  df <- 2L
  while (sqrt(max(qchisq(.975, df) / df, df / qchisq(.025, df))) > 1.10) {
    df <- df + 1L
  }
  n_variance <- df + 2L
  data.frame(n_r2 = n_r2, n_mean_error = n_mean, n_slope = n_slope,
             n_residual_variance = n_variance,
             minimum_n = pmax(n_r2, n_mean, n_slope, n_variance))
}
course_bridge <- function(module, outcome, reps) {
  python <- Sys.getenv("CPM_PYTHON", unset = "python")
  status <- system2(python, c("scripts/cpm_examples.py", module, "--outcome", outcome,
                             "--reps", as.character(reps)))
  if (status != 0) stop("Activate the course Python environment or set CPM_PYTHON.")
}
course_run <- function(module, outcome = NULL, reps = 500L, include_mi = TRUE) {
  d <- course_read()
  outcomes <- if (startsWith(module, "b")) "ogtt_2h" else c("gdm", "preeclampsia")
  if (!is.null(outcome)) {
    stopifnot(outcome %in% outcomes)
    outcomes <- outcome
  }
  train <- d[d$booking_year <= 2022, ]
  test <- d[d$booking_year >= 2023, ]
  for (y in outcomes) {
    if (module %in% c("a03", "b01")) course_sample(y)
    if (module == "a04") {
      for (group in c("site", "booking_year")) {
        course_save(paste0(y, "-by-", group), aggregate(d[[y]], list(group = d[[group]]), mean))
      }
      print(with(d, table(ethnicity, d[[y]])))
      print(summary(d[, c("age", "bmi", "map", "fpg_booking", "hba1c_booking", "plgf_mom")]))
      print(colSums(is.na(d)))
    }
    if (module == "a05") course_multiple(d, y)
    if (module == "a06") print(course_build(d, y)$knots)
    if (module %in% c("a07", "b03")) {
      m <- course_fit(d, y)
      se <- sqrt(diag(m$covariance))
      course_save(paste0(y, "-coefficients"), data.frame(term = names(m$coefficients),
                  coefficient = m$coefficients, lower_95 = m$coefficients - 1.96 * se,
                  upper_95 = m$coefficients + 1.96 * se))
      dir.create("outputs", showWarnings = FALSE)
      saveRDS(m, file.path("outputs", paste0(y, "-model.rds")))
      print(course_metrics(d[[y]], course_predict(m, d), y))
      if (include_mi && requireNamespace("mice", quietly = TRUE)) course_multiple(d, y)
    }
    if (module %in% c("a08", "b04")) course_bridge(module, y, reps)
    if (module %in% c("a09", "a11", "b05")) course_bootstrap(d, y, reps)
    if (module %in% c("a10", "b06")) course_eval(train, test, y, reps)
    if (module == "a12") {
      m <- course_fit(d, y)
      woman <- data.frame(age=34, bmi=32, ethnicity="South Asian", parity=0,
        family_hx_dm=1, prior_gdm=0, pcos_pmos=0, prior_pe=0, chronic_htn=0, ivf=0,
        map=86, hba1c_booking=35, fpg_booking=4.9)
      x <- drop(course_design(m$spec, woman))
      course_save(paste0(y, "-worked-equation"),
                  data.frame(term = names(x), basis_value = x, coefficient = m$coefficients,
                             contribution = x * m$coefficients))
      values <- replicate(reps, course_predict(course_fit(d[sample.int(nrow(d), replace=TRUE), ], y), woman))
      print(c(risk = course_predict(m, woman), quantile(values, c(.025,.975))))
    }
    if (module %in% c("a13", "b07")) course_update(train, test, y)
    if (module == "b07") {
      settings <- data.frame(anticipated_r2 = c(.20, .30, .40, .30),
                             anticipated_outcome_sd = c(1.45, 1.45, 1.45, 1.70),
                             anticipated_slope = 1)
      sizes <- with(settings, course_continuous_validation_size(
        anticipated_r2, anticipated_outcome_sd, anticipated_slope
      ))
      course_save(paste0(y, "-validation-precision"), cbind(settings, sizes))
    }
    if (module == "a13" && requireNamespace("pmvalsampsize", quietly = TRUE)) {
      course_external_size(train, y)
    }
    if (module == "b02") {
      m <- course_build(d, y)
      x <- course_design(m, d)
      log_y <- log(d[[y]])
      fit <- lm.fit(x, log_y)
      smearing <- mean(exp(fit$residuals))
      print(summary(d[[y]]))
      print(c(smearing = smearing, mean_back_transformed = mean(exp(x %*% fit$coefficients) * smearing)))
      dir.create("outputs", showWarnings = FALSE)
      png("outputs/ogtt_2h-histogram-r.png", width = 720, height = 480)
      hist(d[[y]], breaks = 28, xlab = "2-hour glucose (mmol/L)", main = "")
      invisible(dev.off())
    }
    cat(toupper(module), y, "finished. See outputs/.\n")
  }
  print(sessionInfo())
}
