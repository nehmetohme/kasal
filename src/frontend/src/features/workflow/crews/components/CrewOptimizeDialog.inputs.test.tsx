/**
 * The values a crew needs, asked for in the Optimize dialog before a run starts.
 */

import { beforeEach, describe, expect, it, vi, Mock } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import CrewOptimizeDialog from './CrewOptimizeDialog';
import { PromptOptimizationService } from '../../../../api/config/PromptOptimizationService';

vi.mock('react-markdown', () => ({ default: () => null }));
vi.mock('remark-gfm', () => ({ default: () => {} }));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, options?: { defaultValue?: string }) => options?.defaultValue || key,
  }),
}));
vi.mock('react-hot-toast', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock('../../../../api/config/PromptOptimizationService', () => ({
  PromptOptimizationService: {
    listRuns: vi.fn(),
    listCrewEvals: vi.fn(),
    listJudges: vi.fn(),
    judgeRegistryInfo: vi.fn(),
    listBuiltinJudges: vi.fn(),
    getCrewLabels: vi.fn(),
    getCrewInputs: vi.fn(),
    startCrewOptimization: vi.fn(),
  },
}));
vi.mock('../../../../api/config/ModelService', () => ({
  ModelService: { getInstance: () => ({ getEnabledModels: vi.fn().mockResolvedValue({}) }) },
}));

const service = PromptOptimizationService as unknown as Record<string, Mock>;
const dialog = (crewId: string) => <CrewOptimizeDialog open onClose={vi.fn()} crewId={crewId} />;
const startButton = () => screen.getByRole('button', { name: 'Start optimization' });
const fill = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

beforeEach(() => {
  vi.clearAllMocks();
  service.listRuns.mockResolvedValue([]);
  service.listCrewEvals.mockResolvedValue([]);
  service.listJudges.mockResolvedValue([]);
  service.judgeRegistryInfo.mockResolvedValue({ kind: 'local', location: 'here' });
  service.listBuiltinJudges.mockResolvedValue([]);
  service.getCrewLabels.mockResolvedValue({ labels: null, suggestions: [], has_review_notes: false });
  service.getCrewInputs.mockResolvedValue({ inputs: ['topic', 'style'] });
  service.startCrewOptimization.mockResolvedValue({ run_id: 'r1', status: 'pending', dataset_size: 1 });
});

describe('the values a crew needs', () => {
  it('asks for each one and only starts once all are filled in', async () => {
    render(dialog('crew-1'));
    expect(await screen.findByLabelText('topic')).toBeInTheDocument();
    expect(service.getCrewInputs).toHaveBeenCalledWith('crew-1');
    expect(startButton()).toBeDisabled();
    expect(screen.getByText('Fill in first: topic, style')).toBeInTheDocument();

    fill('topic', 'tides');
    fill('style', '   ');
    expect(startButton()).toBeDisabled();
    expect(screen.getByText('Fill in first: style')).toBeInTheDocument();

    fill('style', 'haiku');
    await userEvent.click(startButton());

    await waitFor(() => expect(service.startCrewOptimization).toHaveBeenCalled());
    expect(service.startCrewOptimization.mock.calls[0][0].inputs).toEqual({
      topic: 'tides',
      style: 'haiku',
    });
  });

  it('hides what is typed for a secret', async () => {
    service.getCrewInputs.mockResolvedValue({ inputs: ['api_key', 'topic'] });
    render(dialog('crew-1'));

    expect(await screen.findByLabelText('api_key')).toHaveAttribute('type', 'password');
    expect(screen.getByLabelText('topic')).not.toHaveAttribute('type', 'password');
  });

  it('asks for nothing and sends nothing for a crew without any', async () => {
    service.getCrewInputs.mockResolvedValue({ inputs: [] });
    render(dialog('crew-1'));
    await waitFor(() => expect(startButton()).toBeEnabled());
    expect(screen.queryByText('Input values')).not.toBeInTheDocument();

    await userEvent.click(startButton());

    await waitFor(() => expect(service.startCrewOptimization).toHaveBeenCalled());
    expect(service.startCrewOptimization.mock.calls[0][0].inputs).toBeUndefined();
  });

  it('forgets one crew’s values when another crew is opened', async () => {
    const { rerender } = render(dialog('crew-1'));
    await screen.findByLabelText('topic');
    fill('topic', 'tides');
    fill('style', 'haiku');
    service.getCrewInputs.mockResolvedValue({ inputs: ['topic'] });

    rerender(dialog('crew-2'));

    await waitFor(() => expect(screen.queryByLabelText('style')).not.toBeInTheDocument());
    expect(await screen.findByLabelText('topic')).toHaveValue('');
    expect(startButton()).toBeDisabled();
  });

  it('does not start before it knows what to ask for', async () => {
    service.getCrewInputs.mockReturnValue(new Promise(() => {}));
    render(dialog('crew-1'));
    await waitFor(() => expect(service.getCrewInputs).toHaveBeenCalled());

    expect(startButton()).toBeDisabled();
  });

  it('says so when it cannot find out', async () => {
    service.getCrewInputs.mockRejectedValue(new Error('down'));
    render(dialog('crew-1'));

    expect(
      await screen.findByText(/Could not check which input values this crew needs/),
    ).toBeInTheDocument();
    expect(startButton()).toBeDisabled();
  });
});
