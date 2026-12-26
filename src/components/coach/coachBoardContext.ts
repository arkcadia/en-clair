import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import { type Color, isNormal, makeSquare, makeUci, type Move, parseUci } from "chessops";
import { normalizeMove } from "chessops/chess";
import { makeSan, parseSan } from "chessops/san";
import { atom } from "jotai";
import type {
  BestMoves,
  CoachExplanationResult,
  ConceptExtractInput,
  CriticalMomentItem,
} from "@/bindings";
import type { Annotation } from "@/utils/annotation";
import { positionFromFen } from "@/utils/chessops";
import { getWinChance, normalizeScore, resolveMateScore } from "@/utils/score";
import { getNodeAtPath, type TreeNode } from "@/utils/treeReducer";

export type CoachBoardPreferredMode = "explain" | "socratic_hint";

export interface CoachTabMomentLink {
  moment: CriticalMomentItem;
  preferredMode: CoachBoardPreferredMode;
}

export const coachTabMomentsAtom = atom<Record<string, CoachTabMomentLink>>({});

export type ResolvedBoardCoachContext =
  | {
      kind: "moment";
      moment: CriticalMomentItem;
      preferredMode: CoachBoardPreferredMode;
      matchedAt: "before" | "after";
    }
  | {
      kind: "position";
      conceptsInput: ConceptExtractInput;
      hasMove: boolean;
      playedSan: string | null;
      bestSan: string | null;
      hasEngineLine: boolean;
      engineSource: "live_engine" | "variation" | "none";
    };

const SQUARE_PATTERN = /^[a-h][1-8]$/i;
const MAX_VARIATION_PV_MOVES = 10;

function normalizeSquare(square: string): Key | null {
  const trimmed = square.trim().toLowerCase();
  return SQUARE_PATTERN.test(trimmed) ? (trimmed as Key) : null;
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

/**
 * Converts a backend `CoachExplanationResult` into Chessground `DrawShape[]`
 * while strictly enforcing Socratic anti-spoiler rules:
 * - `socratic_hint` level 1 (or unspecified): always `[]`
 * - `socratic_hint` level 2: yellow circles only (`orig` with NO `dest`), never arrows
 * - `socratic_hint` level 3 / `explain` / `compare_plans`: arrows + discrete non-overlapping yellow circles
 */
export function buildExplanationShapes(
  result: Pick<CoachExplanationResult, "highlight_squares" | "arrows">,
  mode: string,
  hintLevel?: number | null,
): DrawShape[] {
  const normalizedMode = mode.trim().toLowerCase();

  if (normalizedMode === "socratic_hint") {
    if (hintLevel == null || hintLevel <= 1) {
      return [];
    }
    if (hintLevel === 2) {
      const shapes: DrawShape[] = [];
      const seenSquares = new Set<Key>();
      for (const rawSquare of result.highlight_squares) {
        const sq = normalizeSquare(rawSquare);
        if (!sq || seenSquares.has(sq)) continue;
        seenSquares.add(sq);
        shapes.push({ orig: sq, brush: "yellow" });
      }
      return shapes;
    }
  }

  const shapes: DrawShape[] = [];
  const usedArrowSquares = new Set<Key>();
  const seenArrows = new Set<string>();

  for (const arrow of result.arrows) {
    const orig = normalizeSquare(arrow.from);
    const dest = normalizeSquare(arrow.to);
    if (!orig || !dest || orig === dest) continue;
    const brush = normalizeArrowBrush(arrow.color);
    const key = `${orig}:${dest}:${brush}`;
    if (seenArrows.has(key)) continue;
    seenArrows.add(key);
    usedArrowSquares.add(orig);
    usedArrowSquares.add(dest);
    shapes.push({ orig, dest, brush });
  }

  const seenCircles = new Set<Key>();
  for (const rawSquare of result.highlight_squares) {
    const sq = normalizeSquare(rawSquare);
    if (!sq || usedArrowSquares.has(sq) || seenCircles.has(sq)) continue;
    seenCircles.add(sq);
    shapes.push({ orig: sq, brush: "yellow" });
  }

  return shapes;
}

function fenPlacementKey(fen: string): string {
  return fen.trim().split(/\s+/).slice(0, 4).join(" ");
}

function getSideToMove(fen: string): Color {
  const [pos] = positionFromFen(fen);
  if (pos) {
    return pos.turn;
  }
  const activeColor = fen.trim().split(/\s+/)[1];
  return activeColor === "b" ? "black" : "white";
}

function moveToStandardUci(fen: string, move: Move): string {
  const rawUci = makeUci(move);
  if (!isNormal(move)) {
    return rawUci;
  }
  const [pos] = positionFromFen(fen);
  if (!pos) {
    return rawUci;
  }
  const fromPiece = pos.board.get(move.from);
  const toPiece = pos.board.get(move.to);
  if (
    fromPiece?.role === "king" &&
    toPiece?.role === "rook" &&
    fromPiece.color === toPiece.color
  ) {
    const fromSq = makeSquare(move.from);
    const toSq = makeSquare(move.to);
    if (fromSq === "e1" && toSq === "h1") return "e1g1";
    if (fromSq === "e1" && toSq === "a1") return "e1c1";
    if (fromSq === "e8" && toSq === "h8") return "e8g8";
    if (fromSq === "e8" && toSq === "a8") return "e8c8";
  }
  return rawUci;
}

function getNodeMoveUci(parentFen: string, node: TreeNode): string | null {
  if (node.move) {
    return moveToStandardUci(parentFen, node.move);
  }
  if (node.san) {
    const [pos] = positionFromFen(parentFen);
    if (pos) {
      const parsed = parseSan(pos, node.san.trim());
      if (parsed) {
        return moveToStandardUci(parentFen, parsed);
      }
    }
  }
  return null;
}

function computeSanFromUci(fen: string, uci: string | null): string | null {
  if (!uci) return null;
  const [pos] = positionFromFen(fen);
  if (!pos) return null;
  const parsed = parseUci(uci.trim());
  if (!parsed) return null;
  const normalized = normalizeMove(pos, parsed);
  if (!pos.isLegal(normalized)) return null;
  return makeSan(pos, normalized);
}

function normalizeSanForComparison(san: string): string {
  return san.trim().replace(/[+#?!]+$/, "");
}

function nodeMatchesMomentMove(
  parentFen: string,
  node: TreeNode,
  moment: CriticalMomentItem,
): boolean {
  const nodeUci = getNodeMoveUci(parentFen, node);
  if (
    nodeUci &&
    moment.played_uci.trim() &&
    nodeUci.toLowerCase() === moment.played_uci.trim().toLowerCase()
  ) {
    return true;
  }
  if (
    node.san &&
    moment.played_san.trim() &&
    normalizeSanForComparison(node.san) === normalizeSanForComparison(moment.played_san)
  ) {
    return true;
  }
  return false;
}

function pickTopEngineLine(moves: BestMoves[] | null | undefined): BestMoves | null {
  if (!moves || moves.length === 0) return null;
  let best: BestMoves | null = null;
  for (const candidate of moves) {
    if (!candidate.uciMoves || candidate.uciMoves.length === 0) continue;
    if (!best || candidate.multipv < best.multipv) {
      best = candidate;
    }
  }
  return best;
}

function getAnnotationPriority(annotations: Annotation[]): number {
  if (annotations.includes("!!")) return 3;
  if (annotations.includes("!")) return 2;
  if (annotations.includes("!?")) return 1;
  if (annotations.includes("?!")) return -1;
  if (annotations.includes("?")) return -2;
  if (annotations.includes("??")) return -3;
  return 0;
}

function getNormalizedNodeScoreCp(node: TreeNode, perspective: Color): number | null {
  if (!node.score) return null;
  const resolved = resolveMateScore(node.score.value, node.fen);
  return Math.round(normalizeScore(resolved, perspective));
}

function extractMainlineUciFromNode(parentFen: string, startNode: TreeNode): string[] {
  const pv: string[] = [];
  let prevFen = parentFen;
  let cur: TreeNode | undefined = startNode;

  while (cur && pv.length < MAX_VARIATION_PV_MOVES) {
    const uci = getNodeMoveUci(prevFen, cur);
    if (!uci) break;
    pv.push(uci);
    prevFen = cur.fen;
    cur = cur.children[0];
  }

  return pv;
}

function pickBestSiblingVariation(
  parentNode: TreeNode,
  currentChildIndex: number,
  currentNode: TreeNode,
  sideToMove: Color,
): { bestUci: string; bestPvUci: string[]; bestSan: string | null } | null {
  const currentScore = getNormalizedNodeScoreCp(currentNode, sideToMove);

  interface SiblingCandidate {
    node: TreeNode;
    index: number;
    pvUci: string[];
    score: number | null;
    annotationPriority: number;
  }

  const candidates: SiblingCandidate[] = [];
  for (let i = 0; i < parentNode.children.length; i++) {
    if (i === currentChildIndex) continue;
    const sibling = parentNode.children[i];
    if (!sibling || sibling === currentNode) continue;
    const pvUci = extractMainlineUciFromNode(parentNode.fen, sibling);
    if (pvUci.length === 0) continue;
    candidates.push({
      node: sibling,
      index: i,
      pvUci,
      score: getNormalizedNodeScoreCp(sibling, sideToMove),
      annotationPriority: getAnnotationPriority(sibling.annotations),
    });
  }

  if (candidates.length === 0) return null;

  candidates.sort((a, b) => {
    const aPositive = a.annotationPriority >= 2;
    const bPositive = b.annotationPriority >= 2;

    if (a.score !== null && b.score !== null && a.score !== b.score) {
      return b.score - a.score;
    }

    if (aPositive !== bPositive) {
      return aPositive ? -1 : 1;
    }

    if (a.score !== null && b.score === null) {
      if (currentScore === null || a.score > currentScore) return -1;
      if (b.annotationPriority >= 0 && a.score < currentScore) return 1;
    } else if (b.score !== null && a.score === null) {
      if (currentScore === null || b.score > currentScore) return 1;
      if (a.annotationPriority >= 0 && b.score < currentScore) return -1;
    }

    if (a.annotationPriority !== b.annotationPriority) {
      return b.annotationPriority - a.annotationPriority;
    }

    return a.index - b.index;
  });

  const winner = candidates[0];
  const bestUci = winner.pvUci[0];
  const bestSan =
    winner.node.san?.trim() || computeSanFromUci(parentNode.fen, bestUci);

  return {
    bestUci,
    bestPvUci: winner.pvUci,
    bestSan,
  };
}

/**
 * Resolves whether the current board node matches a linked `CriticalMomentItem`
 * (either right before `fen_before` or right after `played_uci` / `played_san`)
 * or falls back to a free position / move context for ad-hoc coach analysis.
 */
export function resolveBoardCoachContext({
  root,
  position,
  linkedMoment,
  liveEngineMoves,
  parentLiveEngineMoves,
}: {
  root: TreeNode;
  position: number[];
  linkedMoment?: CoachTabMomentLink | null;
  liveEngineMoves?: BestMoves[] | null;
  parentLiveEngineMoves?: BestMoves[] | null;
}): ResolvedBoardCoachContext {
  const currentNode = getNodeAtPath(root, position);

  if (linkedMoment) {
    const { moment, preferredMode } = linkedMoment;
    const targetBeforeKey = fenPlacementKey(moment.fen_before);
    const rootIsBefore = fenPlacementKey(root.fen) === targetBeforeKey;
    const desiredBeforeDepth = Math.max(0, moment.ply - 1);

    // 1. Exact FEN match at ply - 1 ("before")
    if (fenPlacementKey(currentNode.fen) === targetBeforeKey) {
      return {
        kind: "moment",
        moment,
        preferredMode,
        matchedAt: "before",
      };
    }

    // 2. Match at ply ("after"): parent is fen_before (or mainline ply - 1) and move matches played_uci / played_san
    if (position.length > 0) {
      const parentPath = position.slice(0, -1);
      const parentNode = getNodeAtPath(root, parentPath);
      const parentIsMainlineBefore =
        moment.ply >= 1 &&
        parentPath.length === desiredBeforeDepth &&
        parentPath.every((idx) => idx === 0) &&
        (parentPath.length === 0 || !rootIsBefore);

      const parentMatchesBefore =
        fenPlacementKey(parentNode.fen) === targetBeforeKey || parentIsMainlineBefore;

      if (parentMatchesBefore && nodeMatchesMomentMove(parentNode.fen, currentNode, moment)) {
        return {
          kind: "moment",
          moment,
          preferredMode,
          matchedAt: "after",
        };
      }
    }

    // 3. Exact mainline depth fallback for ply - 1 ("before") in full games
    //    (guards against false match in fallback trees whose root is already fen_before)
    if (
      moment.ply >= 1 &&
      position.length === desiredBeforeDepth &&
      position.every((idx) => idx === 0) &&
      (position.length === 0 || !rootIsBefore)
    ) {
      return {
        kind: "moment",
        moment,
        preferredMode,
        matchedAt: "before",
      };
    }
  }

  // Case B: Free position / move analysis
  if (position.length > 0) {
    const parentPath = position.slice(0, -1);
    const currentChildIndex = position[position.length - 1];
    const parentNode = getNodeAtPath(root, parentPath);
    const fenBefore = parentNode.fen;
    const sideToMove = getSideToMove(fenBefore);

    const playedUci = getNodeMoveUci(fenBefore, currentNode);
    const playedSan =
      currentNode.san?.trim() || computeSanFromUci(fenBefore, playedUci);
    const hasMove = Boolean(playedUci || playedSan);

    const topParentEngine = pickTopEngineLine(parentLiveEngineMoves);
    const topLiveEngine = pickTopEngineLine(liveEngineMoves);

    let bestUci: string | null = null;
    let bestPvUci: string[] = [];
    let bestSan: string | null = null;
    let engineSource: "live_engine" | "variation" | "none" = "none";

    if (topParentEngine) {
      const cleanedPv = topParentEngine.uciMoves
        .map((m) => m.trim())
        .filter(Boolean)
        .slice(0, MAX_VARIATION_PV_MOVES);
      if (cleanedPv.length > 0) {
        bestPvUci = cleanedPv;
        bestUci = cleanedPv[0];
        bestSan =
          topParentEngine.sanMoves?.[0]?.trim() ||
          computeSanFromUci(fenBefore, bestUci);
        engineSource = "live_engine";
      }
    } else {
      const sibling = pickBestSiblingVariation(
        parentNode,
        currentChildIndex,
        currentNode,
        sideToMove,
      );
      if (sibling) {
        bestUci = sibling.bestUci;
        bestPvUci = sibling.bestPvUci;
        bestSan = sibling.bestSan;
        engineSource = "variation";
      }
    }

    let evalBeforeCp = getNormalizedNodeScoreCp(parentNode, sideToMove);
    if (evalBeforeCp === null && topParentEngine?.score) {
      evalBeforeCp = Math.round(
        normalizeScore(
          resolveMateScore(topParentEngine.score.value, fenBefore),
          sideToMove,
        ),
      );
    }

    let evalAfterCp = getNormalizedNodeScoreCp(currentNode, sideToMove);
    if (evalAfterCp === null && topLiveEngine?.score) {
      evalAfterCp = Math.round(
        normalizeScore(
          resolveMateScore(topLiveEngine.score.value, currentNode.fen),
          sideToMove,
        ),
      );
    }

    const winChanceLoss =
      evalBeforeCp !== null && evalAfterCp !== null
        ? Math.max(0, getWinChance(evalBeforeCp) - getWinChance(evalAfterCp))
        : null;

    return {
      kind: "position",
      conceptsInput: {
        fen_before: fenBefore,
        played_uci: playedUci,
        best_uci: bestUci,
        best_pv_uci: bestPvUci,
        eval_before_cp: evalBeforeCp,
        eval_after_cp: evalAfterCp,
        win_chance_loss: winChanceLoss,
        tactical_tags: [],
      },
      hasMove,
      playedSan,
      bestSan,
      hasEngineLine: bestUci !== null,
      engineSource,
    };
  }

  // Root position (position.length === 0)
  const fenBefore = root.fen;
  const sideToMove = getSideToMove(fenBefore);
  const topLiveEngine = pickTopEngineLine(liveEngineMoves);

  let bestUci: string | null = null;
  let bestPvUci: string[] = [];
  let bestSan: string | null = null;
  let engineSource: "live_engine" | "variation" | "none" = "none";

  if (topLiveEngine) {
    const cleanedPv = topLiveEngine.uciMoves
      .map((m) => m.trim())
      .filter(Boolean)
      .slice(0, MAX_VARIATION_PV_MOVES);
    if (cleanedPv.length > 0) {
      bestPvUci = cleanedPv;
      bestUci = cleanedPv[0];
      bestSan =
        topLiveEngine.sanMoves?.[0]?.trim() ||
        computeSanFromUci(fenBefore, bestUci);
      engineSource = "live_engine";
    }
  }

  let evalBeforeCp = getNormalizedNodeScoreCp(root, sideToMove);
  if (evalBeforeCp === null && topLiveEngine?.score) {
    evalBeforeCp = Math.round(
      normalizeScore(
        resolveMateScore(topLiveEngine.score.value, fenBefore),
        sideToMove,
      ),
    );
  }

  return {
    kind: "position",
    conceptsInput: {
      fen_before: fenBefore,
      played_uci: null,
      best_uci: bestUci,
      best_pv_uci: bestPvUci,
      eval_before_cp: evalBeforeCp,
      eval_after_cp: null,
      win_chance_loss: null,
      tactical_tags: [],
    },
    hasMove: false,
    playedSan: null,
    bestSan,
    hasEngineLine: bestUci !== null,
    engineSource,
  };
}
