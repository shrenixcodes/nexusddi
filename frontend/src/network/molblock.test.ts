import { describe, expect, it } from "vitest";
import { parseMolBlock } from "./molblock";

const ETHANOL_MOL = `
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.5000    1.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
`;

describe("parseMolBlock", () => {
  it("parses V2000 atoms and bonds and centers coordinates", () => {
    const parsed = parseMolBlock(ETHANOL_MOL);
    expect(parsed).not.toBeNull();
    expect(parsed!.atoms).toHaveLength(3);
    expect(parsed!.bonds).toEqual([
      { a: 0, b: 1, order: 1 },
      { a: 1, b: 2, order: 1 },
    ]);
    expect(parsed!.atoms[2].element).toBe("O");
    const meanX = parsed!.atoms.reduce((s, a) => s + a.x, 0) / 3;
    expect(meanX).toBeCloseTo(0, 5);
    expect(parsed!.radius).toBeGreaterThan(1);
  });

  it("returns null on empty or invalid molblocks", () => {
    expect(parseMolBlock(null)).toBeNull();
    expect(parseMolBlock("")).toBeNull();
    expect(parseMolBlock("not a mol")).toBeNull();
  });
});
