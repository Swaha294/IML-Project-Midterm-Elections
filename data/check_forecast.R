# check_forecast.R -- PLSC 2219, 2026 Election Forecast
#
# Runs the same checks the scoring code runs. Use it before every upload.
#
#   source("check_forecast.R")
#   check_forecast()                                   # final forecast: forecast.csv + seat_sims.csv
#   check_forecast(stage = "prelim")                   # preliminary forecast (HW4 to HW6): forecast.csv only
#   check_forecast("forecast_deluca.csv", "seat_sims_deluca.csv")   # your own file names
#
# By default it looks for the course files in data/. Change data_dir if yours are elsewhere.
# Uses base R only, so it runs without any packages.

check_forecast <- function(forecast_file = "forecast.csv",
                           sims_file     = "seat_sims.csv",
                           stage         = c("final", "prelim"),
                           data_dir      = "data") {
  stage <- match.arg(stage)
  errors <- character(0); warnings <- character(0)
  err  <- function(...) errors   <<- c(errors,   paste0(...))
  warn <- function(...) warnings <<- c(warnings, paste0(...))
  show <- function(x, n = 5) {
    x <- unique(x)
    paste0(paste(head(x, n), collapse = ", "), if (length(x) > n) paste0(" ... (", length(x), " in all)") else "")
  }

  races_file <- file.path(data_dir, "races_2026.csv")
  notup_file <- file.path(data_dir, "senate_seats_not_up_2026.csv")
  for (f in c(races_file, notup_file))
    if (!file.exists(f)) stop("Can't find ", f, ". Set data_dir to the folder that holds the course data.")
  races <- read.csv(races_file, stringsAsFactors = FALSE)
  notup <- read.csv(notup_file, stringsAsFactors = FALSE)
  dem_not_up <- notup$seats_not_up[grepl("^D", notup$party)]

  cat("\nChecking", forecast_file, if (stage == "final") paste("and", sims_file), paste0("(", stage, " forecast)\n"))

  # ------------------------------------------------------------ forecast.csv
  if (!file.exists(forecast_file)) stop("Can't find ", forecast_file, " in ", getwd())
  fc <- read.csv(forecast_file, stringsAsFactors = FALSE, strip.white = TRUE)
  names(fc) <- trimws(names(fc))

  required <- if (stage == "final") c("race_id", "pred_dem_share", "p_dem_win", "lo_80", "hi_80")
              else c("race_id", "pred_dem_share")
  missing_cols <- setdiff(required, names(fc))
  if (length(missing_cols)) err("Missing column(s): ", paste(missing_cols, collapse = ", "),
                                ". Column names must match exactly, in lower case.")
  num_cols <- intersect(setdiff(required, c("race_id", "asof")), names(fc))
  bad_vars <- character(0)   # columns with type or range errors are left out of the cross-checks below

  if ("race_id" %in% names(fc)) {
    ids <- trimws(fc$race_id)
    dup <- ids[duplicated(ids)]
    if (length(dup)) err(length(unique(dup)), " race_id(s) appear more than once: ", show(dup))
    miss <- setdiff(races$race_id, ids)
    if (length(miss)) err(length(miss), " race(s) from the race file are missing: ", show(miss))
    extra <- setdiff(ids, races$race_id)
    if (length(extra)) err(length(extra), " race_id(s) are not in the race file (check spelling, e.g. HOU_PA_03_2026): ", show(extra))
  }

  for (v in num_cols) {
    x <- suppressWarnings(as.numeric(fc[[v]]))
    bad_num <- is.na(x) & !is.na(fc[[v]]) & fc[[v]] != ""
    if (any(bad_num)) err(v, " has non-numeric values in ", sum(bad_num), " row(s), e.g. '", fc[[v]][bad_num][1], "'")
    if (any(is.na(x) & !bad_num)) err(v, " is blank or NA in ", sum(is.na(x) & !bad_num), " row(s): ", show(fc$race_id[is.na(x)]))
    if (any(x > 1, na.rm = TRUE)) {
      if (max(x, na.rm = TRUE) <= 100) err(v, " has values above 1. Use proportions (0.53), not percentages (53).")
      else err(v, " has values above 1.")
    }
    if (any(x < 0, na.rm = TRUE)) err(v, " has values below 0 in ", sum(x < 0, na.rm = TRUE), " row(s).")
    if (any(bad_num) || any(x < 0 | x > 1, na.rm = TRUE)) bad_vars <- c(bad_vars, v)
    fc[[v]] <- x
  }

  good <- setdiff(num_cols, bad_vars)
  if (stage == "final" && all(c("lo_80", "hi_80", "pred_dem_share") %in% good)) {
    ok <- complete.cases(fc[, c("lo_80", "hi_80", "pred_dem_share")])
    b1 <- ok & fc$lo_80 > fc$hi_80
    if (any(b1)) err("lo_80 is above hi_80 in ", sum(b1), " row(s): ", show(fc$race_id[b1]))
    b2 <- ok & !b1 & (fc$pred_dem_share < fc$lo_80 - 1e-9 | fc$pred_dem_share > fc$hi_80 + 1e-9)
    if (any(b2)) err("pred_dem_share falls outside [lo_80, hi_80] in ", sum(b2), " row(s): ", show(fc$race_id[b2]))
    sc <- ok & fc$race_id %in% races$race_id[races$scored == 1]
    b3 <- sc & abs(fc$hi_80 - fc$lo_80) < 1e-9
    if (any(b3)) warn("lo_80 equals hi_80 (no uncertainty) in ", sum(b3), " scored race(s): ", show(fc$race_id[b3]))
  }
  # combined_D_side (Montana Senate): the seat is assumed Republican, so p_dem_win must be 0
  cmb <- races$race_id[races$race_type == "combined_D_side"]
  if (stage == "final" && "p_dem_win" %in% good) {
    b <- fc$race_id %in% cmb & !is.na(fc$p_dem_win) & abs(fc$p_dem_win) > 1e-9
    if (any(b)) err("p_dem_win must be 0 in ", show(fc$race_id[b]),
                    ": the seat is assumed Republican (race_type combined_D_side; see the README).")
  }
  if (stage == "final" && all(c("p_dem_win", "pred_dem_share") %in% good)) {
    sc <- fc$race_id %in% races$race_id[races$scored == 1] & !(fc$race_id %in% cmb)
    odd <- sc & ((fc$pred_dem_share > 0.5 & fc$p_dem_win < 0.5) | (fc$pred_dem_share < 0.5 & fc$p_dem_win > 0.5))
    odd[is.na(odd)] <- FALSE
    if (any(odd)) warn("In ", sum(odd), " race(s) the predicted share and the win probability point to different winners: ",
                       show(fc$race_id[odd]), ". Allowed, but check that it's intended.")
  }

  # unscored races must carry the race file's fixed value
  fx <- races[!is.na(races$fixed_prediction), c("race_id", "fixed_prediction")]
  m <- merge(fx, fc, by = "race_id")
  for (v in good) {
    bad <- !is.na(m[[v]]) & abs(m[[v]] - m$fixed_prediction) > 1e-9
    if (any(bad)) err(v, " must equal the race file's fixed_prediction in unscored races; ", sum(bad), " differ: ", show(m$race_id[bad]))
  }

  if ("asof" %in% names(fc)) {          # optional column; checked only if it is there
    d <- as.Date(as.character(fc$asof), format = "%Y-%m-%d")
    if (any(is.na(d))) warn("asof is not written YYYY-MM-DD in ", sum(is.na(d)), " row(s).")
  }

  # ------------------------------------------------------------ seat_sims.csv
  if (stage == "final") {
    if (!file.exists(sims_file)) err("Can't find ", sims_file, ".") else {
      s <- read.csv(sims_file, stringsAsFactors = FALSE); names(s) <- trimws(names(s))
      need <- c("sim", "house_dem_seats", "senate_dem_seats")
      mc <- setdiff(need, names(s))
      if (length(mc)) err(sims_file, " is missing column(s): ", paste(mc, collapse = ", ")) else {
        if (nrow(s) < 1000) err(sims_file, " has ", nrow(s), " simulations; at least 1,000 are required.")
        if (any(duplicated(s$sim))) err("sim should number each simulation once; ", sum(duplicated(s$sim)), " repeat.")
        for (v in c("house_dem_seats", "senate_dem_seats")) {
          x <- suppressWarnings(as.numeric(s[[v]]))
          if (any(is.na(x))) err(v, " has blank or non-numeric values.")
          else if (any(x != round(x))) err(v, " must be whole numbers of seats.")
          s[[v]] <- x
        }
        h <- s$house_dem_seats; sn <- s$senate_dem_seats
        n_sen <- sum(races$office == "senate")
        if (all(!is.na(h)) && any(h < 0 | h > 435)) err("house_dem_seats must be between 0 and 435.")
        if (all(!is.na(sn)) && any(sn < dem_not_up | sn > dem_not_up + n_sen))
          err("senate_dem_seats must be between ", dem_not_up, " and ", dem_not_up + n_sen,
              ". Did you add the ", dem_not_up, " Democratic seats not up in 2026?")
        if (all(!is.na(h)) && sd(h) == 0) warn("house_dem_seats is the same in every simulation. The simulation should vary.")
        # consistency with forecast.csv
        if ("p_dem_win" %in% good && !any(is.na(fc$p_dem_win))) {
          exp_h <- sum(fc$p_dem_win[fc$race_id %in% races$race_id[races$office == "house"]])
          exp_s <- dem_not_up + sum(fc$p_dem_win[fc$race_id %in% races$race_id[races$office == "senate"]])
          if (all(!is.na(h)) && abs(mean(h) - exp_h) > 5)
            warn("Average simulated House seats (", round(mean(h), 1), ") differs from the sum of your House p_dem_win (",
                 round(exp_h, 1), ") by more than 5 seats. They should roughly agree.")
          if (all(!is.na(sn)) && abs(mean(sn) - exp_s) > 2)
            warn("Average simulated Senate seats (", round(mean(sn), 1), ") differs from ", dem_not_up,
                 " + the sum of your Senate p_dem_win (", round(exp_s, 1), ") by more than 2 seats.")
        }
        if (all(!is.na(h)) && all(!is.na(sn))) {
          cat(sprintf("  House: median %d Democratic seats, 80%% interval %d to %d, P(majority, 218+) = %.2f\n",
                      as.integer(median(h)), as.integer(quantile(h, .1)), as.integer(quantile(h, .9)), mean(h >= 218)))
          cat(sprintf("  Senate: median %d Democratic seats, 80%% interval %d to %d, P(majority, 51+) = %.2f\n",
                      as.integer(median(sn)), as.integer(quantile(sn, .1)), as.integer(quantile(sn, .9)), mean(sn >= 51)))
        }
      }
    }
  }

  # ------------------------------------------------------------ report
  if (length(warnings)) { cat("\nWARNINGS (allowed, but look at these):\n"); cat(paste0("  - ", warnings, "\n"), sep = "") }
  if (length(errors)) {
    cat("\nFAILED: ", length(errors), " problem(s) to fix before you submit:\n", sep = "")
    cat(paste0("  - ", errors, "\n"), sep = "")
  } else cat("\nPASSED. Your files are ready to submit.\n")
  invisible(list(passed = length(errors) == 0, errors = errors, warnings = warnings))
}
