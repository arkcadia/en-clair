import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import { makeUci } from "chessops";
import { atom, getDefaultStore } from "jotai";
import type {
    GameReviewReport,
    MoveAnalysis,
    PrecomputedLine,
    PrecomputedPositionEval,
} from "@/bindings";
import type { TreeNode } from "@/utils/treeReducer";

export interface CoachBoardOverride {
    mode: "show" | "retry" | "best";
    fen: string;
    lastMove?: [Key, Key];
    shapes?: DrawShape[];
    movableDests?: Map<Key, Key[]>;
    turnColor?: "white" | "black";
    onUserMove?: (orig: Key, dest: Key) => void;
}

export interface CachedNativeAnalysis {
    startFen: string;
    movesUci: string[];
    engineName: string;
    analysis: MoveAnalysis[];
    recordedAt: number;
}

/**
 * Ephemeral per-tab board override used by Coach Game Review modes ("show", "retry", "best")
 * to display sandboxed positions, autoplay PV frames, or interactive retry prompts
 * without mutating `TreeStore`.
 */
export const coachBoardOverrideAtom = atom<Record<string, CoachBoardOverride | null>>({});

/**
 * Non-destructive per-tab overlay shapes (e.g., classification badge, hovered bubble token
 * highlights/arrows, best-move arrow) appended to `Chessground`'s `autoShapes` when no
 * active `CoachBoardOverride` is set, without mutating `TreeStore`.
 */
export const coachReviewOverlayShapesAtom = atom<Record<string, DrawShape[]>>({});

/**
 * In-memory cache of completed native Analysis Reports (`commands.analyzeGame`), keyed by
 * `${startFen}:${movesUci.join(" ")}`, so switching to the Coach tab reuses the full
 * MultiPV=2 evaluation instantaneously without re-running Stockfish.
 */
export const nativeAnalysisReportsAtom = atom<Record<string, CachedNativeAnalysis>>({});

/**
 * Persistent in-memory Coach Game Review state across panel unmounts (e.g., switching
 * between Analysis / Coach tabs or navigating to another route and coming back).
 */
export const coachReviewReportsAtom = atom<Record<string, GameReviewReport>>({});
export const coachReviewScreenAtom = atom<Record<string, "report" | "walkthrough">>({});
export const coachPanelViewByTabAtom = atom<Record<string, "review" | "position">>({});
export const coachAutoImportedSigAtom = atom<Record<string, string>>({});

function normalizeMoveForKey(uci: string): string {
    return uci.trim().toLowerCase();
}

export function makeNativeAnalysisKey(startFen: string, movesUci: readonly string[]): string {
    return `${startFen.trim()}:${movesUci.map(normalizeMoveForKey).join(" ")}`;
}

export function recordNativeAnalysisReport(
    startFen: string,
    movesUci: readonly string[],
    enginePathOrName: string,
    analysis: MoveAnalysis[],
): void {
    if (analysis.length === 0) return;
    const key = makeNativeAnalysisKey(startFen, movesUci);
    const engineName = enginePathOrName.split(/[\\/]/).filter(Boolean).pop() || "Rapport d'analyse";
    const store = getDefaultStore();
    store.set(nativeAnalysisReportsAtom, (prev) => ({
        ...prev,
        [key]: {
            startFen: startFen.trim(),
            movesUci: movesUci.map(normalizeMoveForKey),
            engineName,
            analysis,
            recordedAt: Date.now(),
        },
    }));
}

function convertNativeAnalysisToPrecomputed(
    analysis: readonly MoveAnalysis[],
    expectedLength: number,
): { evals: PrecomputedPositionEval[]; maxDepth: number } | null {
    if (analysis.length < expectedLength) return null;
    const evals: PrecomputedPositionEval[] = [];
    let maxDepth = 0;

    for (let i = 0; i < expectedLength; i++) {
        const entry = analysis[i];
        const lines: PrecomputedLine[] = [];
        for (const bm of entry?.best ?? []) {
            const depth = Math.max(0, Math.round(Number(bm.depth) || 0));
            if (depth > maxDepth) maxDepth = depth;
            const scoreVal = bm.score?.value;
            if (!scoreVal) continue;
            lines.push({
                depth,
                score_cp: scoreVal.type === "cp" ? scoreVal.value : null,
                score_mate: scoreVal.type === "mate" ? scoreVal.value : null,
                uci_moves: (bm.uciMoves ?? []).slice(0, 8),
            });
        }
        evals.push({ lines });
    }

    return { evals, maxDepth };
}

function extractVariationPvUci(node: TreeNode, maxPlies = 8): string[] {
    const out: string[] = [];
    let cur: TreeNode | undefined = node;
    while (cur && out.length < maxPlies) {
        if (cur.move) {
            out.push(makeUci(cur.move));
        }
        cur = cur.children[0];
    }
    return out;
}

function convertTreeScoresToPrecomputed(
    root: TreeNode,
    expectedLength: number,
): { evals: PrecomputedPositionEval[]; maxDepth: number } | null {
    const mainlineNodes: TreeNode[] = [];
    let cursor: TreeNode | undefined = root;
    while (cursor && mainlineNodes.length < expectedLength) {
        mainlineNodes.push(cursor);
        cursor = cursor.children[0];
    }
    if (mainlineNodes.length < expectedLength || expectedLength <= 1) return null;

    let scoredPlies = 0;
    const totalPlies = expectedLength - 1;
    const evals: PrecomputedPositionEval[] = [];

    for (let i = 0; i < expectedLength; i++) {
        const node = mainlineNodes[i];
        const scoreVal = node.score?.value;
        if (i > 0 && scoreVal) {
            scoredPlies += 1;
        }

        // If the native report added a best-move variation as a sibling of the played move,
        // reuse its UCI sequence as best_pv_uci.
        const altVariation = node.children.length > 1 ? node.children[1] : undefined;
        const nextMainline = node.children[0];
        const pvUci = altVariation
            ? extractVariationPvUci(altVariation)
            : nextMainline?.move
              ? [makeUci(nextMainline.move)]
              : [];

        if (scoreVal) {
            evals.push({
                lines: [
                    {
                        depth: 16,
                        score_cp: scoreVal.type === "cp" ? scoreVal.value : null,
                        score_mate: scoreVal.type === "mate" ? scoreVal.value : null,
                        uci_moves: pvUci,
                    },
                ],
            });
        } else {
            evals.push({ lines: [] });
        }
    }

    // Require at least 80% of played moves to have stored scores before auto-importing.
    if (scoredPlies / totalPlies < 0.8) return null;
    return { evals, maxDepth: 16 };
}

export interface ResolvedPrecomputedReviewSource {
    source: "native_report" | "tree_scores";
    signature: string;
    engineName: string;
    depth: number;
    evals: PrecomputedPositionEval[];
}

export function resolvePrecomputedReviewSource(
    root: TreeNode,
    movesUci: readonly string[],
    cachedNative: CachedNativeAnalysis | undefined,
): ResolvedPrecomputedReviewSource | null {
    const expectedLength = movesUci.length + 1;
    if (movesUci.length === 0) return null;

    if (cachedNative) {
        const converted = convertNativeAnalysisToPrecomputed(cachedNative.analysis, expectedLength);
        if (converted) {
            return {
                source: "native_report",
                signature: `native:${cachedNative.recordedAt}:${converted.maxDepth}`,
                engineName: `${cachedNative.engineName} (Analyse)`,
                depth: converted.maxDepth > 0 ? converted.maxDepth : 16,
                evals: converted.evals,
            };
        }
    }

    const fromTree = convertTreeScoresToPrecomputed(root, expectedLength);
    if (fromTree) {
        return {
            source: "tree_scores",
            signature: `tree:${expectedLength}`,
            engineName: "Rapport d'analyse",
            depth: fromTree.maxDepth,
            evals: fromTree.evals,
        };
    }

    return null;
}
