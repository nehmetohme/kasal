import React from 'react';
import { Alert, Box, TextField } from '@mui/material';
import { isSensitive } from '../../../chat/components/Cards/inputVariablesPromptUtils';
import type { CrewInputsState } from '../hooks/useCrewInputs';
import SectionHeader from './CrewOptimizeDialog/SectionHeader';

interface CrewInputsFieldsProps {
  inputs: CrewInputsState;
}

/** One field for each value the crew's prompts need. Nothing for a crew without any. */
const CrewInputsFields: React.FC<CrewInputsFieldsProps> = ({ inputs }) => {
  if (inputs.failed) {
    return (
      <Alert severity="error" sx={{ mb: 2 }}>
        Could not check which input values this crew needs. Close and reopen this page to try again.
      </Alert>
    );
  }
  if (inputs.names.length === 0) return null;
  return (
    <Box sx={{ mb: 2.5 }}>
      <SectionHeader title="Input values" hint="This crew’s prompts use these values. Every evaluation runs the crew with them." />
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
        {inputs.names.map((name) => (
          <TextField
            key={name}
            size="small"
            fullWidth
            label={name}
            type={isSensitive(name) ? 'password' : 'text'}
            autoComplete="off"
            multiline={!isSensitive(name)}
            value={inputs.values[name] ?? ''}
            onChange={(event) => inputs.setValue(name, event.target.value)}
            InputLabelProps={{ shrink: true }}
          />
        ))}
      </Box>
    </Box>
  );
};

export default CrewInputsFields;
