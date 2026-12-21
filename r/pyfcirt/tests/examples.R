library(pyfcirt)

if (identical(Sys.getenv("PYFCIRT_R_INTEGRATION"), "true")) {
  mixed <- load_example("mixed_measurement", model = list(fc = "MGPPM", items = "GPCM"),
                        n_persons = 3L)
  stopifnot(all(c("blocks", "administration", "statement_features") %in% names(mixed$fc)),
            all(c("items", "administration") %in% names(mixed$items)))
  joint <- model()
  do.call(joint$add_fc, c(mixed$fc, list(model = "MGPPM")))
  do.call(joint$add_items, c(mixed$items, list(model = "GPCM")))
  joint$prepare()
  coverage <- joint$data_coverage()
  stopifnot(sum(coverage$n_blocks) == 4L,
            sum(coverage$n_items[coverage$n_categories == 2L]) == 1L,
            sum(coverage$n_items[coverage$n_categories == 5L]) == 3L)

  binary <- load_example("single_binary", model = "DichotomousIRT")
  stopifnot(is.data.frame(binary$administration), nrow(binary$administration) == 5L)
  items <- model()
  items$add_items(binary$design, binary$responses, format = binary$format,
                  model = "DichotomousIRT", categories = binary$categories,
                  items = binary$items, administration = binary$administration)
  items$prepare()
  stopifnot(items$data_coverage()$n_missing == 5L)

  custom <- load_example("custom_tirt", model = "TIRT", n_persons = 3L)
  stopifnot("response_format" %in% names(custom), is.null(custom$response_format),
            is.data.frame(custom$statement_features),
            is.numeric(custom$statement_features$likert_loading))
  pairs <- model()
  pairs$add_fc(custom$design, custom$responses, format = custom$format, model = "TIRT",
               blocks = custom$blocks, administration = custom$administration,
               statement_features = custom$statement_features)
  pairs$prepare()
  features <- attr(pairs, "python")$prepared$design$statement_features
  stopifnot(reticulate::py_len(features) == ncol(custom$statement_features) - 1L,
            pairs$data_coverage()$model_response_format == "TIRT",
            pairs$data_coverage()$n_answered == 27L)
}
