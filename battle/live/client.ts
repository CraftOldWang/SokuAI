import { once } from 'node:events';
import { createConnection } from 'node:net';
import type { Side } from '../types.ts';
import {
  WireDecoder,
  encodeDualInput,
  encodeInput,
  type Hello,
  type WireInput,
  type WireTick,
} from './wire.ts';

export interface BridgeOptions {
  port: number;
  child?: 'lockstep' | 'replay';
  signal?: AbortSignal;
  onFrame?: (seq: number, milliseconds: number) => void;
}
type Decide = (tick: WireTick, side: Side) => WireInput;

/** One TCP session. Dropping the connection also drops any partial triple. */
export async function playSession(
  { port, child, signal, onFrame }: BridgeOptions,
  onHello: (hello: Hello) => Decide,
) {
  const socket = createConnection({ host: '127.0.0.1', port, signal });
  const decoder = new WireDecoder();
  let decide: Decide | undefined;
  let mode = 0,
    side: Side = 0,
    terminal = false;
  let elapsed = 0;
  try {
    socket.setNoDelay();
    await once(socket, 'connect');
    if (child) socket.write(child === 'lockstep' ? 'RL3!' : 'REP2');
    for await (const chunk of socket) {
      // Accumulate decoder work across fragments, excluding socket wait time.
      let start = performance.now();
      decoder.push(chunk, (item) => {
        if ('control' in item) {
          mode = item.control & 0x7f;
          side = item.side === 1 ? 1 : 0;
          decide = onHello(item);
        } else {
          if (!decide) throw Error('Missing soku_bridge v4 Hello');
          if (mode >= 3 && (item.frame.p1Wins >= 2 || item.frame.p2Wins >= 2)) {
            // Disposable child waits for EOF here instead of another input barrier.
            terminal = true;
            return;
          }
          const input = decide(item, side);
          if (mode === 4) {
            const other = decide(item, side === 0 ? 1 : 0);
            socket.write(encodeDualInput(item.seq, side ? other : input, side ? input : other));
          } else if (mode !== 0) {
            socket.write(encodeInput(item.seq, input));
          }
          onFrame?.(item.seq, elapsed + performance.now() - start);
        }
        elapsed = 0;
        start = performance.now();
      });
      elapsed += performance.now() - start;
      if (terminal) {
        socket.end();
        await once(socket, 'finish');
        return;
      }
      if (socket.writableNeedDrain) await once(socket, 'drain');
    }
  } finally {
    socket.destroy();
  }
}
