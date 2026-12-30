import { useEffect, useState } from 'react';
import { PromptOptimizationService } from '../../../../api/config/PromptOptimizationService';

export interface CrewInputsState {
  /** The values this crew needs, in the order they appear in its text. */
  names: string[];
  values: Record<string, string>;
  setValue: (name: string, value: string) => void;
  /** The names still without a value. */
  missing: string[];
  /** Every value is there, and we know which ones the crew needs. */
  ready: boolean;
  /** What the crew needs could not be found out. */
  failed: boolean;
  /** The values a run starts with, or undefined when the crew needs none. */
  payload: () => Record<string, string> | undefined;
}

/** The values a crew's prompts need, asked for before an optimization starts. */
export const useCrewInputs = (open: boolean, crewId: string | null): CrewInputsState => {
  const [names, setNames] = useState<string[] | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setNames(null);
    setValues({});
    setFailed(false);
    if (!open || !crewId) return;
    let cancelled = false;
    PromptOptimizationService.getCrewInputs(crewId)
      .then((info) => {
        if (!cancelled) setNames(info.inputs);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [open, crewId]);

  const needed = names ?? [];
  const missing = needed.filter((name) => !values[name]?.trim());
  return {
    names: needed,
    values,
    setValue: (name, value) => setValues((previous) => ({ ...previous, [name]: value })),
    missing,
    ready: names !== null && missing.length === 0,
    failed,
    payload: () =>
      needed.length ? Object.fromEntries(needed.map((name) => [name, values[name]])) : undefined,
  };
};
