import { describe, expect, it } from "vitest";

import vocab from "../../public/part-b/vocab.json";
import parity from "./parity.json";
import { Encoder, tokenize } from "./text";

describe("Part B text encoding matches Python (part_b/sentiment/text.py)", () => {
  const enc = new Encoder(vocab);
  for (const entry of parity.texts) {
    it(`encodes ${JSON.stringify(entry.text.slice(0, 30))}`, () => {
      expect(tokenize(entry.text)).toEqual(entry.tokens);
      expect(Array.from(enc.encode(entry.text))).toEqual(entry.ids);
    });
  }

  it("keeps the first max_len tokens and pads at the front", () => {
    const small = new Encoder({ pad_id: 0, oov_id: 1, max_len: 4, words: ["good", "bad"] });
    expect(Array.from(small.encode("good zzz"))).toEqual([0, 0, 2, 1]);
    expect(Array.from(small.encode("bad good bad good bad"))).toEqual([3, 2, 3, 2]);
  });
});
