import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import { atom } from "jotai";

export interface CoachBoardOverride {
    mode: "show" | "retry" | "best";
    fen: string;
    lastMove?: [Key, Key];
    shapes?: DrawShape[];
    movableDests?: Map<Key, Key[]>;
    turnColor?: "white" | "black";
    onUserMove?: (orig: Key, dest: Key) => void;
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
