/** A score with two decimals, cut rather than rounded, so 0.496 never reads as the 0.50 threshold. */
export const formatScore = (score: number) => (Math.floor(score * 100) / 100).toFixed(2);
