import { describe, expect, it } from "vitest";
import { formatScore } from "./format";

describe("formatScore", () => {
  it("never shows a score below the threshold as 0.50", () => {
    expect(formatScore(0.496)).toBe("0.49");
    expect(formatScore(0.5)).toBe("0.50");
  });

  it("keeps two decimals at the ends of the scale", () => {
    expect(formatScore(0)).toBe("0.00");
    expect(formatScore(1)).toBe("1.00");
  });
});
