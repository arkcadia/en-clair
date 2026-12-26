import { describe, expect, test } from "vitest";
import type { SimilarPuzzleItem } from "@/bindings";
import {
  applyUciSequence,
  buildSimilarPuzzleTree,
  buildSrsBoardShapes,
  computeLegalDests,
  formatSrsIntervalHours,
  getSrsRatingMeta,
  getTurnColor,
  isPromotionMove,
} from "../coachSrsUtils";

describe("coachSrsUtils interval formatting & ratings", () => {
  test("formats minutes, hours, days, months, years, and very small/zero values", () => {
    expect(formatSrsIntervalHours(0)).toBe("1 min");
    expect(formatSrsIntervalHours(-5)).toBe("1 min");
    expect(formatSrsIntervalHours(0.005)).toBe("1 min");
    expect(formatSrsIntervalHours(10 / 60)).toBe("10 min");
    expect(formatSrsIntervalHours(12)).toBe("12 h");
    expect(formatSrsIntervalHours(96)).toBe("4 j");
    expect(formatSrsIntervalHours(1440)).toBe("2 mois");
    expect(formatSrsIntervalHours(8760 * 1.2)).toBe("1,2 an");
    expect(formatSrsIntervalHours(8760 * 2)).toBe("2 ans");
  });

  test("returns coherent French labels and Mantine colors for FSRS ratings", () => {
    expect(getSrsRatingMeta("again")).toEqual({
      value: "again",
      label: "À revoir",
      color: "red",
    });
    expect(getSrsRatingMeta("hard")).toEqual({
      value: "hard",
      label: "Difficile",
      color: "orange",
    });
    expect(getSrsRatingMeta("good")).toEqual({
      value: "good",
      label: "Bien",
      color: "green",
    });
    expect(getSrsRatingMeta("easy")).toEqual({
      value: "easy",
      label: "Facile",
      color: "blue",
    });
  });
});

describe("coachSrsUtils chessops legal moves, promotions & PV sequences", () => {
  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

  test("computes legal destinations and turn color from FEN", () => {
    expect(getTurnColor(START_FEN)).toBe("white");
    const dests = computeLegalDests(START_FEN);
    expect(dests.get("e2")).toEqual(expect.arrayContaining(["e3", "e4"]));
    expect(dests.get("g1")).toEqual(expect.arrayContaining(["f3", "h3"]));
    expect(dests.get("e7")).toBeUndefined();
    expect(computeLegalDests("invalid-fen").size).toBe(0);
  });

  test("detects legal White and Black pawn promotions cleanly", () => {
    const whitePromoFen = "6k1/4P3/8/8/8/8/8/6K1 w - - 0 1";
    expect(isPromotionMove(whitePromoFen, "e7", "e8")).toBe(true);
    expect(isPromotionMove(whitePromoFen, "g1", "f1")).toBe(false);
    expect(isPromotionMove(whitePromoFen, "e7", "d8")).toBe(false);

    const blackPromoFen = "6k1/8/8/8/8/8/3p4/2Q3K1 b - - 0 1";
    expect(getTurnColor(blackPromoFen)).toBe("black");
    expect(isPromotionMove(blackPromoFen, "d2", "d1")).toBe(true);
    expect(isPromotionMove(blackPromoFen, "d2", "c1")).toBe(true);
    expect(isPromotionMove(blackPromoFen, "d2", "e1")).toBe(false);
  });

  test("applies multi-move UCI sequences including captures, checks, and promotions", () => {
    // 1. e7e8q+ (promotion with check) 1... Kh7 2. Qxa8 (capture)
    const fen = "r5k1/4P3/8/8/8/8/8/6K1 w - - 0 1";
    const { fens, sans } = applyUciSequence(fen, ["e7e8q", "g8h7", "e8a8"]);
    expect(sans).toEqual(["e8=Q+", "Kh7", "Qxa8"]);
    expect(fens).toHaveLength(4);
    expect(fens[0]).toBe(fen);
    expect(getTurnColor(fens[1])).toBe("black");
    expect(getTurnColor(fens[2])).toBe("white");
    expect(fens[3]).toContain("Q7");
  });

  test("builds similar puzzle tree starting after opponent setup move", () => {
    const puzzle: SimilarPuzzleItem = {
      id: 42,
      fen: "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
      moves: "f1b5 g8f6",
      rating: 1520,
      popularity: 95,
      matched_themes: ["hangingPiece"],
    };

    const tree = buildSimilarPuzzleTree(puzzle);
    expect(tree.position).toEqual([0]);
    expect(tree.headers.orientation).toBe("black");
    expect(tree.root.children[0]?.san).toBe("Bb5");
  });
});

describe("coachSrsUtils anti-spoiler board shape rules", () => {
  const sampleHintResult = {
    highlight_squares: ["f6", "d5"],
    arrows: [
      { from: "d2", to: "b4", color: "green" },
      { from: "f3", to: "e5", color: "red" },
    ],
  };

  test("shows zero shapes before resolution at hint levels 0 and 1", () => {
    expect(
      buildSrsBoardShapes({
        solved: false,
        hintLevelUsed: 0,
        hintResult: sampleHintResult,
        bestUci: "d2b4",
      }),
    ).toEqual([]);

    expect(
      buildSrsBoardShapes({
        solved: false,
        hintLevelUsed: 1,
        hintResult: sampleHintResult,
        bestUci: "d2b4",
      }),
    ).toEqual([]);
  });

  test("shows only yellow circles (no arrows) before resolution at hint level 2", () => {
    const shapes = buildSrsBoardShapes({
      solved: false,
      hintLevelUsed: 2,
      hintResult: sampleHintResult,
      bestUci: "d2b4",
    });

    expect(shapes).toEqual([
      { orig: "f6", brush: "yellow" },
      { orig: "d5", brush: "yellow" },
    ]);
    expect(shapes.every((s) => s.dest === undefined)).toBe(true);
  });

  test("shows solution arrows at hint level 3 and once solved", () => {
    const level3Shapes = buildSrsBoardShapes({
      solved: false,
      hintLevelUsed: 3,
      hintResult: sampleHintResult,
      bestUci: "d2b4",
    });
    expect(level3Shapes).toContainEqual({ orig: "d2", dest: "b4", brush: "green" });
    expect(level3Shapes).toContainEqual({ orig: "f3", dest: "e5", brush: "red" });

    const solvedNoHintShapes = buildSrsBoardShapes({
      solved: true,
      hintLevelUsed: 0,
      hintResult: null,
      bestUci: "d2b4",
    });
    expect(solvedNoHintShapes).toEqual([{ orig: "d2", dest: "b4", brush: "green" }]);
  });
});
