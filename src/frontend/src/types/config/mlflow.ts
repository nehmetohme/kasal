export interface MLflowBackend {
  kind: 'databricks' | 'local' | 'none';
  // Whether this backend is usable right now (workspace configured / local URI set).
  available?: boolean;
  uri?: string | null;
  reachable?: boolean | null;
  experiment?: string | null;
  url?: string | null;
}

export interface MLflowSettings {
  installation_managed?: boolean;
  resource_error?: string | null;
  enabled: boolean;
  // Finished runs may be evaluated, one at a time by hand.
  evaluation_enabled: boolean;
  // Every completed run is evaluated once, when tracing and evaluation are on too.
  auto_evaluation_enabled?: boolean;
  experiment_name?: string | null;
  // Judge model for evaluation and the default judge for prompt optimization.
  // null = not set (inside Databricks Apps the installed model is used).
  evaluation_judge_model?: string | null;
  // Advanced, with the built-in defaults filled in by the backend.
  evaluation_max_rows?: number;
  optimization_judge_samples?: number;
  // The local (OSS) MLflow server this workspace traces to; null when unset.
  local_tracking_uri?: string | null;
  // The backend a run WILL use (derived, not chosen).
  backend: MLflowBackend;
  // Every backend the environment offers, so Databricks / Local / None can be
  // shown side by side. The one whose kind === backend.kind is active.
  available?: MLflowBackend[];
}

/** A started evaluation (``MLflowEvaluateResponse`` in the backend). */
export interface MLflowEvaluation {
  experiment_id?: string | null;
  run_id?: string | null;
  experiment_name?: string | null;
  // Its page on the teamspace's own MLflow server; empty for one on Databricks.
  url?: string | null;
}

/** A partial update. For the Advanced fields, null resets to the default. */
export type MLflowSettingsPatch = Partial<
  Pick<
    MLflowSettings,
    'enabled' | 'evaluation_enabled' | 'auto_evaluation_enabled' | 'experiment_name'
  >
> & {
  evaluation_judge_model?: string;
  evaluation_max_rows?: number | null;
  optimization_judge_samples?: number | null;
  // An empty string clears the local server.
  local_tracking_uri?: string;
};
