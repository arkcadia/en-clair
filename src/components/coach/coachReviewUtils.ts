import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import type { MantineColor } from "@mantine/core";
import { Chess, isNormal, makeSquare, parseUci } from "chessops";
import { makeFen, parseFen } from "chessops/fen";
import { makeSan } from "chessops/san";

export type MoveClassification =
    | "book"
    | "brilliant"
    | "great"
    | "best"
    | "excellent"
    | "good"
    | "inaccuracy"
    | "mistake"
    | "miss"
    | "blunder"
    | "tricky";

export interface ClassificationMeta {
    key: MoveClassification;
    label: string;
    color: MantineColor;
    hex: string;
    symbol: string;
}

/**
 * Structural equivalent of `ConceptArrow` from `@/bindings`.
 */
export interface ReviewConceptArrow {
    from: string;
    to: string;
    color: string;
}

/**
 * Structural equivalent of `BubbleToken` from `@/bindings`.
 */
export interface ReviewBubbleToken {
    text: string;
    highlight_squares: string[];
    arrows: ReviewConceptArrow[];
    emphasis?: string | null;
}

/**
 * Structural subset of `GameReviewPly` required to build evaluation graph points.
 */
export interface ReviewEvalGraphInput {
    ply: number;
    eval_after_white_cp: number;
    mate_after_white?: number | null;
    expected_points_white?: number | null;
    classification: string;
    is_key_move: boolean;
}

/**
 * Structural subset of `GameReviewPly` required to build board overlay shapes.
 */
export interface ReviewBoardShapesPlyInput {
    dest_square: string;
    classification: string;
    best_uci?: string | null;
    played_uci?: string | null;
}

export interface EvalGraphPoint {
    ply: number;
    xPct: number;
    yPct: number;
    evalWhiteCp: number;
    expectedPointsWhite: number;
    classification: string;
    isKeyMove: boolean;
    color: string;
}

export interface ReviewAutoplayFrame {
    fen: string;
    lastMove: [Key, Key];
    san: string;
    uci: string;
}

export const CLASSIFICATION_ORDER: readonly MoveClassification[] = [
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
];

export const CLASSIFICATION_META: Record<MoveClassification, ClassificationMeta> = {
    book: {
        key: "book",
        label: "Théorie",
        color: "orange",
        hex: "#a88865",
        symbol: "📖",
    },
    brilliant: {
        key: "brilliant",
        label: "Brillant",
        color: "cyan",
        hex: "#1baca6",
        symbol: "!!",
    },
    great: {
        key: "great",
        label: "Très bon",
        color: "blue",
        hex: "#5c8bb0",
        symbol: "!",
    },
    best: {
        key: "best",
        label: "Meilleur",
        color: "green",
        hex: "#81b64c",
        symbol: "★",
    },
    excellent: {
        key: "excellent",
        label: "Excellent",
        color: "lime",
        hex: "#5ea85b",
        symbol: "✓",
    },
    good: {
        key: "good",
        label: "Bon",
        color: "teal",
        hex: "#7fa67a",
        symbol: "✓",
    },
    inaccuracy: {
        key: "inaccuracy",
        label: "Imprécision",
        color: "yellow",
        hex: "#d8a31a",
        symbol: "?!",
    },
    mistake: {
        key: "mistake",
        label: "Erreur",
        color: "orange",
        hex: "#e67e22",
        symbol: "?",
    },
    miss: {
        key: "miss",
        label: "Occasion manquée",
        color: "pink",
        hex: "#f06565",
        symbol: "⊘",
    },
    blunder: {
        key: "blunder",
        label: "Gaffe",
        color: "red",
        hex: "#ca3431",
        symbol: "??",
    },
    tricky: {
        key: "tricky",
        label: "Piégeux",
        color: "grape",
        hex: "#9b59b6",
        symbol: "!?",
    },
};

const SQUARE_PATTERN = /^[a-h][1-8]$/i;
const UCI_PATTERN = /^([a-h][1-8])([a-h][1-8])[qrbn]?$/i;
const EVAL_CP_CLAMP = 1000;
const SIGMOID_K = 0.00368208;

export function isMoveClassification(value: string): value is MoveClassification {
    return Object.prototype.hasOwnProperty.call(CLASSIFICATION_META, value);
}

export function getClassificationMeta(classification: string): ClassificationMeta {
    const normalized = classification.trim().toLowerCase();
    if (isMoveClassification(normalized)) {
        return CLASSIFICATION_META[normalized];
    }
    return {
        key: "good",
        label: classification || "Bon",
        color: "gray",
        hex: "#868e96",
        symbol: "•",
    };
}

function normalizeSquare(square: string | null | undefined): Key | null {
    if (!square) return null;
    const trimmed = square.trim().toLowerCase();
    return SQUARE_PATTERN.test(trimmed) ? (trimmed as Key) : null;
}

function parseUciEndpoints(uci: string | null | undefined): { orig: Key; dest: Key } | null {
    if (!uci) return null;
    const match = UCI_PATTERN.exec(uci.trim());
    if (!match) return null;
    return {
        orig: match[1].toLowerCase() as Key,
        dest: match[2].toLowerCase() as Key,
    };
}

function normalizeArrowBrush(color: string): "green" | "red" | "blue" | "yellow" {
    const normalized = color.trim().toLowerCase();
    if (
        normalized === "green" ||
        normalized === "red" ||
        normalized === "blue" ||
        normalized === "yellow"
    ) {
        return normalized;
    }
    return "blue";
}

function renderBadgeGlyph(meta: ClassificationMeta): string {
    switch (meta.key) {
        case "book":
            return '<path d="M77 17.5 C73.5 15.5 69.5 15.5 66.5 17 V29.5 C69.5 28 73.5 28 77 30 C80.5 28 84.5 28 87.5 29.5 V17 C84.5 15.5 80.5 15.5 77 17.5 Z M77 17.5 V30" fill="none" stroke="#ffffff" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>';
        case "best":
            return '<polygon points="77,11.5 79.8,19.1 87.9,19.4 81.6,24.5 83.8,32.3 77,27.8 70.2,32.3 72.4,24.5 66.1,19.4 74.2,19.1" fill="#ffffff"/>';
        case "excellent":
        case "good":
            return '<path d="M68.5 23.5 L74.5 29.5 L86 17" fill="none" stroke="#ffffff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>';
        case "miss":
            return '<circle cx="77" cy="23" r="9" fill="none" stroke="#ffffff" stroke-width="3.2"/><line x1="70.8" y1="29.2" x2="83.2" y2="16.8" stroke="#ffffff" stroke-width="3.2" stroke-linecap="round"/>';
        default: {
            const fontSize = meta.symbol.length > 1 ? 18 : 23;
            return `<text x="77" y="23.5" text-anchor="middle" dominant-baseline="central" fill="#ffffff" font-family="system-ui,-apple-system,sans-serif" font-size="${fontSize}" font-weight="800">${meta.symbol}</text>`;
        }
    }
}

/**
 * Generates a Chessground `DrawShape` rendering a crisp circular classification badge
 * in the top-right corner of `destSquare` using Chessground's `customSvg` API.
 * Returns `null` if `destSquare` is not a valid algebraic square or `classification` is unknown.
 */
export function buildClassificationBadgeShape(
    destSquare: string,
    classification: string,
): DrawShape | null {
    const orig = normalizeSquare(destSquare);
    if (!orig) return null;

    const normalizedClass = classification.trim().toLowerCase();
    if (!isMoveClassification(normalizedClass)) return null;

    const meta = CLASSIFICATION_META[normalizedClass];
    const glyph = renderBadgeGlyph(meta);
    const html = `<svg viewBox="0 0 100 100"><title>${meta.label} (${meta.symbol})</title><circle cx="77" cy="23" r="20" fill="${meta.hex}" stroke="#ffffff" stroke-width="2.5"/>${glyph}</svg>`;

    return {
        orig,
        customSvg: {
            html,
            center: "orig",
        },
    };
}

function clamp(value: number, min: number, max: number): number {
    return Math.min(max, Math.max(min, value));
}

function resolveExpectedPointsWhite(ply: ReviewEvalGraphInput): number {
    if (
        ply.mate_after_white !== null &&
        ply.mate_after_white !== undefined &&
        Number.isFinite(ply.mate_after_white) &&
        ply.mate_after_white !== 0
    ) {
        return ply.mate_after_white > 0 ? 1 : 0;
    }
    if (
        ply.expected_points_white !== null &&
        ply.expected_points_white !== undefined &&
        Number.isFinite(ply.expected_points_white)
    ) {
        return clamp(ply.expected_points_white, 0, 1);
    }
    const cp = Number.isFinite(ply.eval_after_white_cp)
        ? clamp(ply.eval_after_white_cp, -EVAL_CP_CLAMP, EVAL_CP_CLAMP)
        : 0;
    return clamp(1 / (1 + Math.exp(-SIGMOID_K * cp)), 0, 1);
}

/**
 * Maps review plies into normalized `[0, 100]` SVG coordinates for the evaluation graph:
 * - `xPct`: horizontal position (`0` = first ply, `100` = last ply; `50` for a single ply)
 * - `yPct`: SVG vertical coordinate (`0` = top / White winning `ep = 1`, `50` = equal `ep = 0.5`,
 *   `100` = bottom / Black winning `ep = 0`)
 */
export function buildEvalGraphData(plies: readonly ReviewEvalGraphInput[]): EvalGraphPoint[] {
    if (plies.length === 0) return [];
    const lastIndex = plies.length - 1;

    return plies.map((ply, index) => {
        const expectedPointsWhite = resolveExpectedPointsWhite(ply);
        const xPct = lastIndex === 0 ? 50 : (index / lastIndex) * 100;
        const yPct = clamp((1 - expectedPointsWhite) * 100, 0, 100);
        const evalWhiteCp = Number.isFinite(ply.eval_after_white_cp) ? ply.eval_after_white_cp : 0;
        const normalizedClass = ply.classification.trim().toLowerCase();
        const meta = getClassificationMeta(normalizedClass);

        return {
            ply: ply.ply,
            xPct,
            yPct,
            evalWhiteCp,
            expectedPointsWhite,
            classification: normalizedClass,
            isKeyMove: Boolean(ply.is_key_move),
            color: meta.hex,
        };
    });
}

/**
 * Combines non-destructive review board overlay shapes for a ply:
 * - Green `best_uci` arrow when `showBestArrow` is true (unless overridden on the same endpoints by `hoveredToken`)
 * - Yellow highlight circles and arrows from `hoveredToken` (highest visual priority, rendered on top)
 * - Destination classification badge when `showBadge` is true
 * Deduplicates arrows by `(orig, dest)` and circles by square.
 */
export function buildReviewBoardShapes(
    ply: ReviewBoardShapesPlyInput | null | undefined,
    hoveredToken: ReviewBubbleToken | null | undefined = null,
    showBestArrow = false,
    showBadge = true,
): DrawShape[] {
    if (!ply) return [];

    const tokenArrowEndpoints = new Set<string>();
    const tokenArrows: DrawShape[] = [];
    const tokenCircles: DrawShape[] = [];

    if (hoveredToken) {
        const seenCircles = new Set<Key>();
        for (const rawSquare of hoveredToken.highlight_squares) {
            const sq = normalizeSquare(rawSquare);
            if (!sq || seenCircles.has(sq)) continue;
            seenCircles.add(sq);
            tokenCircles.push({ orig: sq, brush: "yellow" });
        }

        for (const arrow of hoveredToken.arrows) {
            const orig = normalizeSquare(arrow.from);
            const dest = normalizeSquare(arrow.to);
            if (!orig || !dest || orig === dest) continue;
            const endpointKey = `${orig}:${dest}`;
            if (tokenArrowEndpoints.has(endpointKey)) continue;
            tokenArrowEndpoints.add(endpointKey);
            tokenArrows.push({
                orig,
                dest,
                brush: normalizeArrowBrush(arrow.color),
            });
        }
    }

    const shapes: DrawShape[] = [];

    if (showBestArrow) {
        const bestEndpoints = parseUciEndpoints(ply.best_uci);
        if (bestEndpoints && bestEndpoints.orig !== bestEndpoints.dest) {
            const endpointKey = `${bestEndpoints.orig}:${bestEndpoints.dest}`;
            if (!tokenArrowEndpoints.has(endpointKey)) {
                shapes.push({
                    orig: bestEndpoints.orig,
                    dest: bestEndpoints.dest,
                    brush: "green",
                });
            }
        }
    }

    // Render hoveredToken shapes after best arrow so they have highest visual priority in SVG stacking.
    shapes.push(...tokenCircles, ...tokenArrows);

    if (showBadge) {
        const badge = buildClassificationBadgeShape(ply.dest_square, ply.classification);
        if (badge) {
            shapes.push(badge);
        }
    }

    return shapes;
}

function resolveLastMoveSquares(pos: Chess, from: number, to: number): [Key, Key] {
    const orig = makeSquare(from) as Key;
    const rawDest = makeSquare(to) as Key;
    const fromPiece = pos.board.get(from);
    const toPiece = pos.board.get(to);
    if (
        fromPiece?.role === "king" &&
        toPiece?.role === "rook" &&
        fromPiece.color === toPiece.color
    ) {
        if (orig === "e1" && rawDest === "h1") return ["e1", "g1"];
        if (orig === "e1" && rawDest === "a1") return ["e1", "c1"];
        if (orig === "e8" && rawDest === "h8") return ["e8", "g8"];
        if (orig === "e8" && rawDest === "a8") return ["e8", "c8"];
    }
    return [orig, rawDest];
}

/**
 * Replays a PV UCI move sequence from `startFen` using `chessops` to build sequential
 * board frames for "Show" / "Best" autoplay modes. Supports captures, castling,
 * and 5-character UCI promotions. Stops cleanly if an illegal or malformed move is encountered.
 */
export function buildAutoplayFrames(
    startFen: string,
    pvUci: readonly string[],
): ReviewAutoplayFrame[] {
    if (!startFen || pvUci.length === 0) return [];

    const setupRes = parseFen(startFen.trim());
    if (!setupRes.isOk) return [];
    const posRes = Chess.fromSetup(setupRes.value);
    if (!posRes.isOk) return [];

    const pos = posRes.value;
    const frames: ReviewAutoplayFrame[] = [];

    for (const rawUci of pvUci) {
        const uci = rawUci.trim().toLowerCase();
        if (!uci) continue;
        const move = parseUci(uci);
        if (!move || !isNormal(move) || !pos.isLegal(move)) {
            break;
        }

        const lastMove = resolveLastMoveSquares(pos, move.from, move.to);
        const san = makeSan(pos, move);
        pos.play(move);
        const fen = makeFen(pos.toSetup());

        frames.push({
            fen,
            lastMove,
            san,
            uci,
        });
    }

    return frames;
}

/**
 * Formats an evaluation from White's perspective into a compact pill badge string
 * (e.g., `"+1.8"`, `"-3.4"`, `"0.0"`, `"M3"`, `"-M2"`).
 */
export function formatReviewEvalBadge(
    evalAfterWhiteCp: number,
    mateAfterWhite?: number | null,
): string {
    if (
        mateAfterWhite !== null &&
        mateAfterWhite !== undefined &&
        Number.isFinite(mateAfterWhite)
    ) {
        const plies = Math.abs(Math.trunc(mateAfterWhite));
        if (mateAfterWhite > 0) return `M${plies}`;
        if (mateAfterWhite < 0) return `-M${plies}`;
        return evalAfterWhiteCp < 0 ? "-M0" : "M0";
    }

    if (!Number.isFinite(evalAfterWhiteCp)) return "0.0";
    const pawns = evalAfterWhiteCp / 100;
    if (Math.abs(pawns) < 0.05) return "0.0";
    return pawns > 0 ? `+${pawns.toFixed(1)}` : `-${Math.abs(pawns).toFixed(1)}`;
}
