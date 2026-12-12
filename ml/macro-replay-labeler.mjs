export { tapeFor, flightDirection, flightMacro, forcedSpan } from '../macro/replay/labeler.ts';
import { inverse as label } from '../macro/replay/labeler.ts';

// Keep the legacy record shape for consumers comparing entire labels.
export function legacyLabel(sample) {
  if (!sample) return sample;
  const { roundIndex, frameIndex, ...legacy } = sample;
  return legacy;
}
export function inverse(...args) {
  return legacyLabel(label(...args));
}
