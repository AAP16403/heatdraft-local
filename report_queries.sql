-- DuckDB-compatible source queries for the PFAS simulation validation report.
-- The Python benchmark produces pfas_external_predictions.csv; these queries
-- reproduce the report's reviewed aggregates from that row-level output.

CREATE OR REPLACE VIEW pfas_predictions AS
SELECT *
FROM read_csv_auto('pfas_external_predictions.csv', header = true);

-- Primary uncensored model summary.
SELECT
  model,
  COUNT(*) AS n,
  AVG(ABS(error)) AS mae,
  SQRT(AVG(error * error)) AS rmse,
  AVG(error) AS bias,
  100.0 * AVG(CASE WHEN ABS(error) <= 20 THEN 1 ELSE 0 END) AS within_20_pct
FROM (
  SELECT 'Physics' AS model, physics_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
  UNION ALL
  SELECT 'Hybrid' AS model, hybrid_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
)
GROUP BY model;

-- Error by observed rejection band.
SELECT actual_band, model, COUNT(*) AS n, AVG(ABS(error)) AS mae, AVG(error) AS bias
FROM (
  SELECT actual_band, 'Physics' AS model, physics_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
  UNION ALL
  SELECT actual_band, 'Hybrid' AS model, hybrid_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
)
GROUP BY actual_band, model
ORDER BY actual_band, model;

-- Error by PFAS chemistry class.
SELECT pfas_class, model, COUNT(*) AS n, AVG(ABS(error)) AS mae, AVG(error) AS bias
FROM (
  SELECT pfas_class, 'Physics' AS model, physics_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
  UNION ALL
  SELECT pfas_class, 'Hybrid' AS model, hybrid_error AS error
  FROM pfas_predictions
  WHERE NOT right_censored
)
GROUP BY pfas_class, model
ORDER BY pfas_class, model;

-- Membrane and feed-water segments.
SELECT 'Membrane' AS segment_type, membrane_class AS segment, model,
       COUNT(*) AS n, AVG(ABS(error)) AS mae
FROM (
  SELECT membrane_class, 'Physics' AS model, physics_error AS error
  FROM pfas_predictions WHERE NOT right_censored
  UNION ALL
  SELECT membrane_class, 'Hybrid' AS model, hybrid_error AS error
  FROM pfas_predictions WHERE NOT right_censored
)
GROUP BY membrane_class, model
UNION ALL
SELECT 'Feed type' AS segment_type, COALESCE(feed_type, 'Missing label') AS segment,
       model, COUNT(*) AS n, AVG(ABS(error)) AS mae
FROM (
  SELECT feed_type, 'Physics' AS model, physics_error AS error
  FROM pfas_predictions WHERE NOT right_censored
  UNION ALL
  SELECT feed_type, 'Hybrid' AS model, hybrid_error AS error
  FROM pfas_predictions WHERE NOT right_censored
)
GROUP BY COALESCE(feed_type, 'Missing label'), model;

-- Study-level ranking used for the highest/lowest performance table.
SELECT reference, COUNT(*) AS n,
       AVG(ABS(physics_error)) AS physics_mae,
       AVG(ABS(hybrid_error)) AS hybrid_mae,
       AVG(ABS(hybrid_error)) - AVG(ABS(physics_error)) AS mae_change
FROM pfas_predictions
WHERE NOT right_censored
GROUP BY reference
ORDER BY hybrid_mae DESC;

-- Plain-language glossary used in the reader guide.
SELECT *
FROM (
  VALUES
    (1, 'Rejection (%)', 'Share of a contaminant stopped by the membrane',
     '100% means complete removal; 0% means no removal'),
    (2, 'MAE', 'Average size of the prediction miss, ignoring direction',
     'Lower is better'),
    (3, 'Bias', 'Average direction of the prediction error',
     'Positive is too high; negative is too low'),
    (4, 'Unseen molecule', 'Molecular structure absent from model fitting',
     'Stronger test of chemistry generalization'),
    (5, 'Right-censored', 'A lower bound rather than an exact measurement',
     'Use one-sided scoring'),
    (6, 'Situation gate', 'A 0-to-1 control on the ML correction',
     'Near 0 stays close to physics'),
    (7, 'Out of distribution', 'Different from the model-fitting conditions',
     'Requires more caution and uncertainty')
) AS glossary(order_id, term, plain_meaning, how_to_read)
ORDER BY order_id;

-- Reader-facing model workflow. These stages document the implemented
-- benchmark path; they do not create or alter model predictions.
SELECT *
FROM (
  VALUES
    (1, 'Physics baseline', 'Run the mechanistic equation',
     'Physics remains the prediction anchor'),
    (2, 'Empirical bounds', 'Apply membrane-specific input ranges',
     'Inputs remain physically plausible'),
    (3, 'Small residual ML', 'Estimate the error left by physics',
     'ML corrects the residual rather than replacing the equation'),
    (4, 'Situation-aware gate', 'Scale the correction by validation support',
     'Weakly supported cases stay close to physics'),
    (5, 'Bounded final result', 'Cap the correction and constrain rejection',
     'Prevents extreme or impossible outputs'),
    (6, 'External evaluation', 'Score held-out and external observations',
     'Evaluation data remain separate from model fitting')
) AS model_steps(step, stage, what_happens, safeguard)
ORDER BY step;
