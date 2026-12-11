// 链路 4 · 流式二进制拆包。调用方用 packetLength 解释各自的包头，生成器按顺序交出完整包，能处理半包和同一块里的多个包。
// Pipe chunks can split a header or payload at any byte. Copy a fragmented
// payload once into its final buffer instead of concatenating it per chunk.
export async function* readBinaryPackets(stream, packetLength) {
  let header = null,
    packet = null,
    written = 0;
  for await (let chunk of stream) {
    if (header) {
      chunk = Buffer.concat([header, chunk]);
      header = null;
    }
    while (chunk.length) {
      if (packet) {
        const count = Math.min(packet.length - written, chunk.length);
        chunk.copy(packet, written, 0, count);
        written += count;
        chunk = chunk.subarray(count);
        if (written === packet.length) {
          yield packet;
          packet = null;
        }
      } else {
        const length = packetLength(chunk);
        // 包头不足时暂存到下次读取；总长已知但负载不全时，一次分配最终缓冲区再分段填充。
        if (!Number.isFinite(length)) {
          header = chunk;
          break;
        }
        if (chunk.length >= length) {
          yield chunk.subarray(0, length);
          chunk = chunk.subarray(length);
        } else {
          packet = Buffer.allocUnsafe(length);
          chunk.copy(packet);
          written = chunk.length;
          break;
        }
      }
    }
  }
  if (packet || header) throw Error('Incomplete binary macro request');
}
