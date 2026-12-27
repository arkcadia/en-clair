import { describe, expect, test } from "vitest";
import {
    buildAutoplayFrames,
    buildClassificationBadgeShape,
    buildEvalGraphData,
    buildReviewBoardShapes,
    CLASSIFICATION_META,
    CLASSIFICATION_ORDER,
    formatReviewEvalBadge,
    type ReviewBubbleToken,
} from "../coachReviewUtils";

describe("coachReviewUtils classification metadata & badges", () => {
    test("defines all 11 classifications with French labels, colors, hex fills, and symbols", () => {
        expect(CLASSIFICATION_ORDER).toEqual([
            "book",
            "brilliant",
            "great",
            "best",
            "excellent",
            "good",
            "inaccuracy",
            "mistake",
            "miss",
            "blunder",
            "tricky",
        ]);

        for (const key of CLASSIFICATION_ORDER) {
            const meta = CLASSIFICATION_META[key];
            expect(meta.key).toBe(key);
            expect(meta.label.length).toBeGreaterThan(0);
            expect(meta.color).toBeTruthy();
            expect(meta.hex).toMatch(/^#[0-9a-f]{6}$/i);
            expect(meta.symbol.length).toBeGreaterThan(0);
        }
    });

    test("buildClassificationBadgeShape generates valid customSvg shapes for all 11 classifications", () => {
        for (const key of CLASSIFICATION_ORDER) {
            const shape = buildClassificationBadgeShape("e4", key);
            expect(shape).not.toBeNull();
            expect(shape?.orig).toBe("e4");
            expect(shape?.customSvg?.center).toBe("orig");
            expect(shape?.customSvg?.html).toMatch(/^<svg viewBox="0 0 100 100">.*<\/svg>$/);
            expect(shape?.customSvg?.html).toContain(CLASSIFICATION_META[key].hex);
            expect(shape?.customSvg?.html).toContain("<circle ");
        }

        // Normalizes case and surrounding whitespace
        const normalized = buildClassificationBadgeShape(" H8 ", " BLUNDER ");
        expect(normalized?.orig).toBe("h8");
        expect(normalized?.customSvg?.center).toBe("orig");
        expect(normalized?.customSvg?.html).toContain("??");
    });

    test("buildClassificationBadgeShape returns null for invalid squares or unknown classifications", () => {
        expect(buildClassificationBadgeShape("", "best")).toBeNull();
        expect(buildClassificationBadgeShape("z9", "best")).toBeNull();
        expect(buildClassificationBadgeShape("e9", "blunder")).toBeNull();
        expect(buildClassificationBadgeShape("a0", "great")).toBeNull();
        expect(buildClassificationBadgeShape("e2e4", "book")).toBeNull();
        expect(buildClassificationBadgeShape("e4", "unknown_class")).toBeNull();
        expect(buildClassificationBadgeShape("e4", "")).toBeNull();
    });
});

describe("coachReviewUtils eval graph data", () => {
    test("normalizes expected_points_white, clamps bounds, and preserves key move markers", () => {
        expect(buildEvalGraphData([])).toEqual([]);

        const single = buildEvalGraphData([
            {
                ply: 1,
                eval_after_white_cp: 0,
                expected_points_white: 0.5,
                classification: "book",
                is_key_move: false,
            },
        ]);
        expect(single).toHaveLength(1);
        expect(single[0].xPct).toBe(50);
        expect(single[0].yPct).toBe(50);
        expect(single[0].color).toBe(CLASSIFICATION_META.book.hex);

        const series = buildEvalGraphData([
            {
                ply: 1,
                eval_after_white_cp: 15,
                expected_points_white: 0.5,
                classification: "book",
                is_key_move: false,
            },
            {
                ply: 2,
                eval_after_white_cp: 650,
                expected_points_white: 1.4, // out of bounds -> clamp to 1
                classification: "brilliant",
                is_key_move: true,
            },
            {
                ply: 3,
                eval_after_white_cp: -900,
                expected_points_white: -0.25, // out of bounds -> clamp to 0
                classification: "blunder",
                is_key_move: true,
            },
        ]);

        expect(series.map((p) => p.xPct)).toEqual([0, 50, 100]);
        expect(series.map((p) => p.expectedPointsWhite)).toEqual([0.5, 1, 0]);
        expect(series.map((p) => p.yPct)).toEqual([50, 0, 100]);
        expect(series.map((p) => p.isKeyMove)).toEqual([false, true, true]);
        expect(series[1].color).toBe(CLASSIFICATION_META.brilliant.hex);
        expect(series[2].color).toBe(CLASSIFICATION_META.blunder.hex);
    });

    test("falls back to clamped [-1000, 1000] sigmoid when expected_points_white is absent", () => {
        const points = buildEvalGraphData([
            {
                ply: 1,
                eval_after_white_cp: -5000,
                expected_points_white: null,
                classification: "blunder",
                is_key_move: true,
            },
            {
                ply: 2,
                eval_after_white_cp: -1000,
                expected_points_white: undefined,
                classification: "mistake",
                is_key_move: false,
            },
            {
                ply: 3,
                eval_after_white_cp: 0,
                classification: "best",
                is_key_move: false,
            },
            {
                ply: 4,
                eval_after_white_cp: 1000,
                classification: "great",
                is_key_move: true,
            },
            {
                ply: 5,
                eval_after_white_cp: 5000,
                classification: "brilliant",
                is_key_move: true,
            },
        ]);

        expect(points[0].expectedPointsWhite).toBeCloseTo(points[1].expectedPointsWhite, 6);
        expect(points[2].expectedPointsWhite).toBeCloseTo(0.5, 6);
        expect(points[2].yPct).toBeCloseTo(50, 6);
        expect(points[3].expectedPointsWhite).toBeCloseTo(points[4].expectedPointsWhite, 6);
        expect(points[0].expectedPointsWhite).toBeGreaterThan(0);
        expect(points[0].expectedPointsWhite).toBeLessThan(0.1);
        expect(points[4].expectedPointsWhite).toBeGreaterThan(0.9);
        expect(points[4].expectedPointsWhite).toBeLessThan(1);
        // Preserves raw centipawn eval for tooltip display
        expect(points[4].evalWhiteCp).toBe(5000);
    });

    test("maps forced mate_after_white directly to 1.0 (White) and 0.0 (Black)", () => {
        const points = buildEvalGraphData([
            {
                ply: 1,
                eval_after_white_cp: 1000,
                mate_after_white: 3,
                expected_points_white: 0.96,
                classification: "best",
                is_key_move: false,
            },
            {
                ply: 2,
                eval_after_white_cp: -1000,
                mate_after_white: -2,
                expected_points_white: 0.04,
                classification: "blunder",
                is_key_move: true,
            },
        ]);

        expect(points[0].expectedPointsWhite).toBe(1);
        expect(points[0].yPct).toBe(0);
        expect(points[1].expectedPointsWhite).toBe(0);
        expect(points[1].yPct).toBe(100);
    });
});

describe("coachReviewUtils board overlay shapes", () => {
    const samplePly = {
        dest_square: "f3",
        classification: "mistake",
        best_uci: "e2e4",
        played_uci: "f2f3",
    };

    test("toggles destination badge and green best arrow cleanly", () => {
        const badgeOnly = buildReviewBoardShapes(samplePly, null, false, true);
        expect(badgeOnly).toHaveLength(1);
        expect(badgeOnly[0].orig).toBe("f3");
        expect(badgeOnly[0].customSvg?.center).toBe("orig");

        const none = buildReviewBoardShapes(samplePly, null, false, false);
        expect(none).toEqual([]);

        const withBest = buildReviewBoardShapes(samplePly, null, true, true);
        expect(withBest).toHaveLength(2);
        expect(withBest[0]).toEqual({ orig: "e2", dest: "e4", brush: "green" });
        expect(withBest[1].orig).toBe("f3");
        expect(withBest[1].customSvg?.center).toBe("orig");

        // 5-char promotion UCI best move
        const promoBest = buildReviewBoardShapes(
            { dest_square: "d7", classification: "miss", best_uci: "e7e8q" },
            null,
            true,
            false,
        );
        expect(promoBest).toEqual([{ orig: "e7", dest: "e8", brush: "green" }]);
    });

    test("gives hoveredToken arrows & yellow circles highest visual priority and deduplicates", () => {
        const conflictingToken: ReviewBubbleToken = {
            text: "e4",
            highlight_squares: ["d5", "D5", "invalid"],
            arrows: [
                { from: "e2", to: "e4", color: "blue" },
                { from: "E2", to: "E4", color: "red" }, // duplicate endpoint ignored
                { from: "d1", to: "h5", color: "purple" }, // unknown color -> blue fallback
                { from: "a1", to: "a1", color: "red" }, // self-arrow ignored
            ],
            emphasis: "move",
        };

        const shapes = buildReviewBoardShapes(samplePly, conflictingToken, true, true);

        // Best arrow on e2->e4 is suppressed in favor of hoveredToken's blue e2->e4 arrow
        const e2e4Arrows = shapes.filter((s) => s.orig === "e2" && s.dest === "e4");
        expect(e2e4Arrows).toEqual([{ orig: "e2", dest: "e4", brush: "blue" }]);

        // Yellow highlight circle deduplicated
        expect(shapes.filter((s) => s.orig === "d5" && !s.dest)).toEqual([
            { orig: "d5", brush: "yellow" },
        ]);

        // Second token arrow normalized to blue
        expect(shapes.find((s) => s.orig === "d1" && s.dest === "h5")).toEqual({
            orig: "d1",
            dest: "h5",
            brush: "blue",
        });

        // Badge still present
        expect(shapes.some((s) => s.orig === "f3" && s.customSvg?.center === "orig")).toBe(true);
    });

    test("stacks hoveredToken shapes after non-conflicting best arrow", () => {
        const token: ReviewBubbleToken = {
            text: "Qh5",
            highlight_squares: ["f7"],
            arrows: [{ from: "d1", to: "h5", color: "red" }],
            emphasis: null,
        };

        const shapes = buildReviewBoardShapes(samplePly, token, true, false);
        expect(shapes).toEqual([
            { orig: "e2", dest: "e4", brush: "green" },
            { orig: "f7", brush: "yellow" },
            { orig: "d1", dest: "h5", brush: "red" },
        ]);
    });

    test("returns empty array when ply is null or undefined", () => {
        expect(buildReviewBoardShapes(null, null, true, true)).toEqual([]);
        expect(buildReviewBoardShapes(undefined, null, true, true)).toEqual([]);
    });
});

describe("coachReviewUtils autoplay frames & eval badge formatting", () => {
    test("buildAutoplayFrames replays captures, castling (O-O & O-O-O), and 5-char UCI promotions", () => {
        // Position where White can capture on d5, Black can castle O-O-O, White can castle O-O, and White promotes on h8
        const startFen = "r3k2r/6P1/8/3p4/4P3/8/8/R3K2R w KQkq - 0 1";
        const frames = buildAutoplayFrames(startFen, ["e4d5", "e8c8", "e1g1", "c8b8", "g7h8q"]);

        expect(frames).toHaveLength(5);

        // 1. Capture
        expect(frames[0].san).toBe("exd5");
        expect(frames[0].lastMove).toEqual(["e4", "d5"]);
        expect(frames[0].uci).toBe("e4d5");

        // 2. Black queenside castling
        expect(frames[1].san).toBe("O-O-O");
        expect(frames[1].lastMove).toEqual(["e8", "c8"]);
        expect(frames[1].fen.startsWith("2kr3r/")).toBe(true);

        // 3. White kingside castling
        expect(frames[2].san).toBe("O-O");
        expect(frames[2].lastMove).toEqual(["e1", "g1"]);
        expect(frames[2].fen).toContain("R4RK1");

        // 4. Black king move
        expect(frames[3].san).toBe("Kb8");
        expect(frames[3].lastMove).toEqual(["c8", "b8"]);

        // 5. 5-char UCI capture-promotion
        expect(frames[4].san).toBe("gxh8=Q");
        expect(frames[4].lastMove).toEqual(["g7", "h8"]);
        expect(frames[4].uci).toBe("g7h8q");
        expect(frames[4].fen.startsWith("1k1r3Q/")).toBe(true);

        // Verify illegal move stops cleanly instead of throwing (g8 occupied by rook -> g7g8q illegal)
        const partial = buildAutoplayFrames(startFen, ["e4d5", "e8c8", "e1g1", "h8g8", "g7g8q"]);
        expect(partial).toHaveLength(4);
        expect(partial[3].san).toBe("Rhg8");
    });

    test("buildAutoplayFrames supports underpromotion and handles invalid FEN/empty PV safely", () => {
        const promoFen = "8/4P3/8/8/8/8/5k2/7K w - - 0 1";
        const frames = buildAutoplayFrames(promoFen, ["e7e8N"]);
        expect(frames).toHaveLength(1);
        expect(frames[0].san).toBe("e8=N");
        expect(frames[0].lastMove).toEqual(["e7", "e8"]);
        expect(frames[0].uci).toBe("e7e8n");

        expect(buildAutoplayFrames("not-a-fen", ["e2e4"])).toEqual([]);
        expect(buildAutoplayFrames(promoFen, [])).toEqual([]);
    });

    test("formatReviewEvalBadge formats centipawns and mates concisely", () => {
        expect(formatReviewEvalBadge(180, null)).toBe("+1.8");
        expect(formatReviewEvalBadge(-340, null)).toBe("-3.4");
        expect(formatReviewEvalBadge(0, null)).toBe("0.0");
        expect(formatReviewEvalBadge(-2, undefined)).toBe("0.0");
        expect(formatReviewEvalBadge(1000, 3)).toBe("M3");
        expect(formatReviewEvalBadge(-1000, -2)).toBe("-M2");
        expect(formatReviewEvalBadge(Number.NaN, null)).toBe("0.0");
    });
});
