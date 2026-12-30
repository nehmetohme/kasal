/** "Run MLflow Evaluation" opens the evaluation, or says why there is none. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { Run } from '../../../types/execution/run';

const { get, post, toastError } = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  toastError: vi.fn(),
}));

vi.mock('../../../shared/api/client', () => ({
  default: { get, post },
  apiClient: { get, post },
}));
vi.mock('react-hot-toast', () => ({ toast: { error: toastError } }));
vi.mock('../../../store/userPreferencesStore', () => ({
  useUserPreferencesStore: (pick: (state: object) => unknown) =>
    pick({ useNewExecutionUI: true }),
}));
vi.mock('../../../hooks/global/useExecutionResult', () => ({
  useRunResult: () => ({ showRunResult: vi.fn() }),
}));
vi.mock('../trace/hooks/useTraceData', () => ({ useTraceData: () => ({}) }));
vi.mock('./TraceTimelineContent', () => ({ default: () => null }));
vi.mock('./ShowLogs', () => ({ default: () => null }));

import ShowTraceTimeline from './ShowTraceTimeline';

const run = { id: '1', job_id: 'job-1', status: 'completed' } as Run;
const evaluated = { run_id: 'r1', experiment_id: '7', experiment_name: 'traces' };

/** What the server answers when Databricks is, or is not, configured. */
const databricks = (host: string) => (path: string) =>
  Promise.resolve({
    data: {
      '/mlflow/evaluation-status': { enabled: true },
      '/databricks/environment': { databricks_host: host },
      '/databricks/workspace-url': { workspace_url: host },
    }[path],
  });

const evaluate = async () => {
  render(<ShowTraceTimeline open onClose={vi.fn()} runId="1" run={run} />);
  const button = await screen.findByRole('button', { name: 'Run MLflow Evaluation' });
  await waitFor(() => expect(button).toBeEnabled());
  await userEvent.click(button);
  await waitFor(() => expect(button).toBeEnabled());
};

describe('Run MLflow Evaluation', () => {
  const open = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubGlobal('open', open);
    get.mockImplementation(databricks(''));
  });

  it('opens an evaluation on the MLflow server of the teamspace', async () => {
    const url = 'http://mlflow.example.com/#/experiments/7/runs/r1';
    post.mockResolvedValue({ data: { ...evaluated, url } });

    await evaluate();

    expect(open).toHaveBeenCalledWith(url, '_blank', 'noopener');
    expect(toastError).not.toHaveBeenCalled();
  });

  it('opens an evaluation on Databricks in the workspace', async () => {
    get.mockImplementation(databricks('https://workspace.example.com'));
    post.mockResolvedValue({ data: { ...evaluated, url: null } });

    await evaluate();

    expect(open).toHaveBeenCalledWith(
      'https://workspace.example.com/ml/experiments/7/runs/r1',
      '_blank',
      'noopener',
    );
  });

  it('shows the reason when the evaluation cannot start', async () => {
    const detail = 'No MLflow server answers at http://mlflow.example.com.';
    post.mockRejectedValue({ response: { status: 503, data: { detail } } });

    await evaluate();

    expect(toastError).toHaveBeenCalledWith(detail);
    expect(open).not.toHaveBeenCalled();
  });

  it('shows a message when the server gives no reason', async () => {
    post.mockRejectedValue(new Error('Network Error'));

    await evaluate();

    expect(toastError).toHaveBeenCalledWith('The evaluation could not be started.');
  });

  it('says so when it cannot tell where the evaluation can be opened', async () => {
    post.mockResolvedValue({ data: evaluated });

    await evaluate();

    expect(toastError).toHaveBeenCalledWith(
      'The evaluation was started, but its page could not be found.',
    );
  });
});
