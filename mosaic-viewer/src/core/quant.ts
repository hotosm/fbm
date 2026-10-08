// predictions are stored as low-bit probabilities packed into fixed-size binary cells; the first value sits in the high bits,
// matching the 4-bit `b >> 4, b & 15` layout of the original packed-channel files
export function unpack(bytes: Uint8Array, levels: number, size: number): Uint8Array {
  const bits = Math.ceil(Math.log2(levels));
  const n = size * size;
  const out = new Uint8Array(n);
  if (bits === 8) {
    out.set(bytes.subarray(0, n));
    return out;
  }
  const mask = (1 << bits) - 1;
  for (let i = 0; i < n; i++) {
    const bit = i * bits;
    const byte = bit >> 3;
    const word = ((bytes[byte] ?? 0) << 8) | (bytes[byte + 1] ?? 0);
    out[i] = (word >> (16 - bits - (bit & 7))) & mask;
  }
  return out;
}
