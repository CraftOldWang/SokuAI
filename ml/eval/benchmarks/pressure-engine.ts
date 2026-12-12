import { getInstrumentedEngine } from '../../../battle/instrumentation.ts';
export { readReplay } from '../../datasets/replay-io.ts';
export {
  ids,
  guard,
  crush,
  zone,
  stance,
  remaining,
  defenderMove,
  live,
  observer,
  walk,
} from '../../analyzers/replay.ts';
export const { advance, loadMatchData, startMatch, fighting, initialize, stepper } =
  await getInstrumentedEngine();
