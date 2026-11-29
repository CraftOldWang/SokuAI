// Pipe chunks can split a header or payload at any byte. Copy a fragmented
// payload once into its final buffer instead of concatenating it per chunk.
export async function* readBinaryPackets(stream, packetLength) {
  let header = null, packet = null, written = 0;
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
