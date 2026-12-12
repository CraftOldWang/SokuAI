import {
  MacroEnv,
  WorkerRuntime,
  buildOpponent,
  makeHello,
  encodePacket,
  decodePacket,
  type ResetSpec,
} from '../../env/index.ts';
import type { BattleData } from '../../battle/types.ts';
import type { FrameAgent } from '../../agents/frame-agent.ts';

export async function singleStep(data: BattleData, spec: ResetSpec, opponent?: FrameAgent) {
  const env = new MacroEnv({
    data,
    horizon: 1,
    gamma: 1,
    opponent: opponent ?? (await buildOpponent({ type: 'noop' })),
  });
  const { layout } = env;
  const first = env.reset(spec);
  const worker = new WorkerRuntime(0, new Map([[1, env]]), layout);
  await worker.request(
    encodePacket({ workerId: 0, requestId: 0, type: 'hello', hello: makeHello(layout) }, layout),
  );
  const macroId = first.masks.macroMask.findIndex(Boolean);
  const action = { envId: 1, macroId, delayBucket: 0 };
  const packet = decodePacket(
    await worker.request(
      encodePacket({ workerId: 0, requestId: 1, type: 'step', actions: [action] }, layout),
    ),
    layout,
  );
  if (packet.type !== 'stepResult') throw Error('Expected worker transition');
  return packet.transitions[0];
}
