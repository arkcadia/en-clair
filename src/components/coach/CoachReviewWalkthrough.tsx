import type { DrawShape } from "@lichess-org/chessground/draw";
import type { Key } from "@lichess-org/chessground/types";
import {
  ActionIcon,
  Alert,
  Badge,
  Box,
  Button,
  Divider,
  Group,
  Paper,
  ScrollArea,
  SegmentedControl,
  Stack,
  Switch,
  Text,
  Tooltip,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconArrowLeft,
  IconBook,
  IconCheck,
  IconChevronLeft,
  IconChevronRight,
  IconEye,
  IconPlayerPause,
  IconPlayerPlay,
  IconRefresh,
  IconSparkles,
  IconStar,
  IconVolume,
  IconVolumeOff,
  IconX,
} from "@tabler/icons-react";
import { useSetAtom } from "jotai";
import {
  type CSSProperties,
  Fragment,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type BubbleToken,
  type CoachExplanationResult,
  type ConceptArrow,
  commands,
  type GameReviewPly,
  type GameReviewReport,
  type ReviewRetryMoveResult,
  type ReviewShowAction,
} from "@/bindings";
import { unwrap } from "@/utils/unwrap";
import { CoachMarkdown } from "./CoachMarkdown";
import {
  type CoachBoardOverride,
  coachBoardOverrideAtom,
  coachReviewOverlayShapesAtom,
} from "./coachReviewState";
import {
  buildAutoplayFrames,
  buildReviewBoardShapes,
  formatReviewEvalBadge,
  getClassificationMeta,
} from "./coachReviewUtils";
import { computeLegalDests, getTurnColor, isPromotionMove } from "./coachSrsUtils";
import { formatMoveNumber } from "./coachUtils";

export interface CoachReviewWalkthroughProps {
  tabId: string;
  report: GameReviewReport;
  currentPly: number; // 0 = start pos, 1..N = 1-indexed half-move
  isInVariation?: boolean;
  variationBranchPly?: number;
  onGoToPly: (ply: number) => void;
  onBackToReport: () => void;
}

type WalkthroughMode = "idle" | "show" | "retry" | "best";
type ShowSpeed = "0.5x" | "1x" | "1.5x";
type PromotionPiece = "q" | "r" | "b" | "n";

interface PendingPromotion {
  orig: Key;
  dest: Key;
}

interface RetryResolvedBoard {
  fen: string;
  lastMove?: [Key, Key];
  shapes: DrawShape[];
}

interface PlyInteractionState {
  plyKey: string;
  mode: WalkthroughMode;
  hoveredTokenIndex: number | null;
  pinnedTokenIndex: number | null;
  showSource: "default" | "best";
  showFrameIndex: number;
  showPlaying: boolean;
  retryPendingPromotion: PendingPromotion | null;
  retrySubmitting: boolean;
  retryError: string | null;
  retryResult: ReviewRetryMoveResult | null;
  retryResolvedBoard: RetryResolvedBoard | null;
  retryAttemptNonce: number;
}

const SPEED_DELAY_MS: Record<ShowSpeed, number> = {
  "0.5x": 1200,
  "1x": 700,
  "1.5x": 450,
};

const SPEED_OPTIONS: { value: ShowSpeed; label: string }[] = [
  { value: "0.5x", label: "0.5x" },
  { value: "1x", label: "1x" },
  { value: "1.5x", label: "1.5x" },
];

const PROMOTION_OPTIONS: readonly { piece: PromotionPiece; label: string; title: string }[] = [
  { piece: "q", label: "D", title: "Dame" },
  { piece: "r", label: "T", title: "Tour" },
  { piece: "b", label: "F", title: "Fou" },
  { piece: "n", label: "C", title: "Cavalier" },
];

const SQUARE_PATTERN = /^[a-h][1-8]$/i;

function createIdleInteraction(plyKey: string): PlyInteractionState {
  return {
    plyKey,
    mode: "idle",
    hoveredTokenIndex: null,
    pinnedTokenIndex: null,
    showSource: "default",
    showFrameIndex: 0,
    showPlaying: false,
    retryPendingPromotion: null,
    retrySubmitting: false,
    retryError: null,
    retryResult: null,
    retryResolvedBoard: null,
    retryAttemptNonce: 0,
  };
}

function isTokenInteractive(token: BubbleToken): boolean {
  return token.highlight_squares.length > 0 || token.arrows.length > 0;
}

function resolveTokenMantineColor(emphasis: string | null | undefined): string {
  switch ((emphasis ?? "").trim().toLowerCase()) {
    case "best":
      return "green";
    case "played":
      return "red";
    case "threat":
    case "refutation":
      return "orange";
    case "opening":
      return "orange";
    case "tactic":
      return "violet";
    default:
      return "blue";
  }
}

function buildInteractiveTokenStyle(
  emphasis: string | null | undefined,
  isPinned: boolean,
  isHovered: boolean,
): CSSProperties {
  const color = resolveTokenMantineColor(emphasis);
  return {
    cursor: "pointer",
    textDecoration: "underline",
    textDecorationStyle: "dotted",
    textUnderlineOffset: "3px",
    padding: "0 4px",
    borderRadius: "4px",
    fontWeight: 600,
    backgroundColor: `var(--mantine-color-${color}-light)`,
    color: `var(--mantine-color-${color}-light-color)`,
    outline: isPinned || isHovered ? `1px solid var(--mantine-color-${color}-filled)` : undefined,
  };
}

function buildStaticFeedbackTokenStyle(emphasis: string | null | undefined): CSSProperties {
  const color = resolveTokenMantineColor(emphasis);
  return {
    padding: "0 4px",
    borderRadius: "4px",
    fontWeight: 600,
    backgroundColor: `var(--mantine-color-${color}-light)`,
    color: `var(--mantine-color-${color}-light-color)`,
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
  return "green";
}

function conceptArrowsToShapes(arrows: readonly ConceptArrow[]): DrawShape[] {
  const seen = new Set<string>();
  const shapes: DrawShape[] = [];
  for (const arrow of arrows) {
    const orig = arrow.from.trim().toLowerCase();
    const dest = arrow.to.trim().toLowerCase();
    if (!SQUARE_PATTERN.test(orig) || !SQUARE_PATTERN.test(dest) || orig === dest) {
      continue;
    }
    const key = `${orig}:${dest}`;
    if (seen.has(key)) continue;
    seen.add(key);
    shapes.push({
      orig: orig as Key,
      dest: dest as Key,
      brush: normalizeArrowBrush(arrow.color),
    });
  }
  return shapes;
}

function cancelBrowserSpeech(): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return;
  }
  try {
    window.speechSynthesis.cancel();
  } catch {
    // Ignore speechSynthesis cancellation errors in restricted WebViews.
  }
}

export function CoachReviewWalkthrough({
  tabId,
  report,
  currentPly,
  isInVariation = false,
  variationBranchPly = 0,
  onGoToPly,
  onBackToReport,
}: CoachReviewWalkthroughProps) {
  const setBoardOverrideMap = useSetAtom(coachBoardOverrideAtom);
  const setOverlayShapesMap = useSetAtom(coachReviewOverlayShapesAtom);

  const [showBadges, setShowBadges] = useState(true);
  const [ttsEnabled, setTtsEnabled] = useState(false);
  const [showSpeed, setShowSpeed] = useState<ShowSpeed>("1x");

  const plyKey = isInVariation
    ? `${report.review_key}:var:${variationBranchPly}`
    : `${report.review_key}:${currentPly}`;
  const plyKeyRef = useRef(plyKey);
  useEffect(() => {
    plyKeyRef.current = plyKey;
  }, [plyKey]);

  // All interactive state is keyed by `plyKey` so jumping to any ply via PGN notation
  // or Prev/Next automatically resets mode/overlays without calling setState inside useEffect.
  const [rawInteraction, setRawInteraction] = useState<PlyInteractionState>(() =>
    createIdleInteraction(plyKey),
  );

  const interaction: PlyInteractionState = useMemo(
    () => (rawInteraction.plyKey === plyKey ? rawInteraction : createIdleInteraction(plyKey)),
    [rawInteraction, plyKey],
  );

  const [deepExplainByKey, setDeepExplainByKey] = useState<Record<string, CoachExplanationResult>>(
    {},
  );
  const [deepExplainLoadingKey, setDeepExplainLoadingKey] = useState<string | null>(null);
  const [deepExplainErrorState, setDeepExplainErrorState] = useState<{
    key: string;
    message: string;
  } | null>(null);

  const deepExplainReqIdRef = useRef(0);
  const retryReqIdRef = useRef(0);

  const activePly: GameReviewPly | null = useMemo(() => {
    if (isInVariation) return null;
    return report.plies.find((p) => p.ply === currentPly) ?? null;
  }, [isInVariation, report.plies, currentPly]);

  const sortedKeyMovePlies = useMemo(
    () => [...report.key_move_plies].sort((a, b) => a - b),
    [report.key_move_plies],
  );

  const keyMoveIndex = useMemo(
    () => (isInVariation ? -1 : sortedKeyMovePlies.indexOf(currentPly)),
    [isInVariation, sortedKeyMovePlies, currentPly],
  );

  const prevKeyMovePly = useMemo(() => {
    for (let i = sortedKeyMovePlies.length - 1; i >= 0; i -= 1) {
      if (
        isInVariation
          ? sortedKeyMovePlies[i] <= variationBranchPly
          : sortedKeyMovePlies[i] < currentPly
      ) {
        return sortedKeyMovePlies[i];
      }
    }
    return null;
  }, [sortedKeyMovePlies, isInVariation, variationBranchPly, currentPly]);

  const nextKeyMovePly = useMemo(() => {
    const anchorPly = isInVariation ? variationBranchPly : currentPly;
    for (let i = 0; i < sortedKeyMovePlies.length; i += 1) {
      if (sortedKeyMovePlies[i] > anchorPly) {
        return sortedKeyMovePlies[i];
      }
    }
    return null;
  }, [sortedKeyMovePlies, isInVariation, variationBranchPly, currentPly]);

  const lastKeyMovePly =
    sortedKeyMovePlies.length > 0 ? sortedKeyMovePlies[sortedKeyMovePlies.length - 1] : null;

  const isOnLastKeyMove =
    !isInVariation &&
    ((lastKeyMovePly !== null && currentPly === lastKeyMovePly) ||
      (sortedKeyMovePlies.length === 0 && currentPly > 0));

  const effectiveMode: WalkthroughMode = activePly ? interaction.mode : "idle";

  const canShowBest = useMemo(() => {
    if (!activePly) return false;
    const best = activePly.best_uci.trim().toLowerCase();
    const played = activePly.played_uci.trim().toLowerCase();
    return best.length > 0 && best !== played;
  }, [activePly]);

  const activeShowAction: ReviewShowAction | null = useMemo(() => {
    if (!activePly) return null;
    if (effectiveMode === "show") {
      if (interaction.showSource === "best" && activePly.best_line_action) {
        return activePly.best_line_action;
      }
      return activePly.show_action;
    }
    if (effectiveMode === "best" && activePly.best_line_action) {
      return activePly.best_line_action;
    }
    return activePly.show_action;
  }, [activePly, effectiveMode, interaction.showSource]);

  const showFrames = useMemo(() => {
    if (!activeShowAction) return [];
    return buildAutoplayFrames(activeShowAction.start_fen, activeShowAction.pv_uci);
  }, [activeShowAction]);

  const clampedShowFrameIndex =
    showFrames.length > 0
      ? Math.min(Math.max(0, interaction.showFrameIndex), showFrames.length - 1)
      : 0;

  const retryLegalDests = useMemo(
    () => (activePly ? computeLegalDests(activePly.fen_before) : new Map<Key, Key[]>()),
    [activePly],
  );

  const retryTurnColor = useMemo(
    () => (activePly ? getTurnColor(activePly.fen_before) : "white"),
    [activePly],
  );

  const isRetrySolved =
    interaction.retryResult?.outcome === "best" ||
    interaction.retryResult?.outcome === "acceptable";

  const retrySubmittingRef = useRef(interaction.retrySubmitting);
  useEffect(() => {
    retrySubmittingRef.current = interaction.retrySubmitting;
  }, [interaction.retrySubmitting]);

  const submitRetryCandidate = useCallback(
    async (candidateUci: string, revealSolution: boolean) => {
      if (!activePly) return;
      const capturedPlyKey = plyKey;
      const reqId = retryReqIdRef.current + 1;
      retryReqIdRef.current = reqId;

      setRawInteraction((prev) => {
        const base = prev.plyKey === capturedPlyKey ? prev : createIdleInteraction(capturedPlyKey);
        return {
          ...base,
          mode: "retry",
          retryPendingPromotion: null,
          retrySubmitting: true,
          retryError: null,
        };
      });

      try {
        const result = unwrap(
          await commands.coachCheckReviewRetryMove({
            fen_before: activePly.fen_before,
            played_uci: activePly.played_uci,
            best_uci: activePly.best_uci,
            acceptable_ucis: activePly.retry_acceptable_ucis,
            candidate_uci: candidateUci,
            language: report.language,
            tone: report.tone,
            reveal_solution: revealSolution,
          }),
        );

        if (retryReqIdRef.current !== reqId || plyKeyRef.current !== capturedPlyKey) {
          return;
        }

        const solved = result.outcome === "best" || result.outcome === "acceptable";
        let resolvedBoard: RetryResolvedBoard | null = null;

        if (solved) {
          const playedFrames = buildAutoplayFrames(activePly.fen_before, [candidateUci]);
          const firstFrame = playedFrames[0];
          resolvedBoard = firstFrame
            ? {
                fen: firstFrame.fen,
                lastMove: firstFrame.lastMove,
                shapes: conceptArrowsToShapes(result.arrows),
              }
            : {
                fen: activePly.fen_before,
                shapes: conceptArrowsToShapes(result.arrows),
              };
        } else if (revealSolution && result.arrows.length > 0) {
          resolvedBoard = {
            fen: activePly.fen_before,
            shapes: conceptArrowsToShapes(result.arrows),
          };
        }

        setRawInteraction((prev) => {
          if (prev.plyKey !== capturedPlyKey || prev.mode !== "retry") {
            return prev;
          }
          return {
            ...prev,
            retrySubmitting: false,
            retryPendingPromotion: null,
            retryError: null,
            retryResult: result,
            retryResolvedBoard: resolvedBoard,
            // Increment nonce on unsuccessful attempts so Chessground resets to fen_before.
            retryAttemptNonce:
              solved || revealSolution ? prev.retryAttemptNonce : prev.retryAttemptNonce + 1,
          };
        });
      } catch (err) {
        if (retryReqIdRef.current !== reqId || plyKeyRef.current !== capturedPlyKey) {
          return;
        }
        setRawInteraction((prev) => {
          if (prev.plyKey !== capturedPlyKey || prev.mode !== "retry") {
            return prev;
          }
          return {
            ...prev,
            retrySubmitting: false,
            retryPendingPromotion: null,
            retryError: err instanceof Error ? err.message : String(err),
            retryAttemptNonce: prev.retryAttemptNonce + 1,
          };
        });
      }
    },
    [activePly, plyKey, report.language, report.tone],
  );

  const handleRetryBoardMove = useCallback(
    (orig: Key, dest: Key) => {
      if (!activePly || retrySubmittingRef.current || isRetrySolved) {
        return;
      }
      if (isPromotionMove(activePly.fen_before, orig, dest)) {
        setRawInteraction((prev) => {
          const base = prev.plyKey === plyKey ? prev : createIdleInteraction(plyKey);
          return {
            ...base,
            mode: "retry",
            retryPendingPromotion: { orig, dest },
            retryError: null,
          };
        });
        return;
      }
      void submitRetryCandidate(`${orig}${dest}`, false);
    },
    [activePly, isRetrySolved, plyKey, submitRetryCandidate],
  );

  const handleRetryBoardMoveRef = useRef(handleRetryBoardMove);
  useEffect(() => {
    handleRetryBoardMoveRef.current = handleRetryBoardMove;
  }, [handleRetryBoardMove]);

  const activeToken: BubbleToken | null = useMemo(() => {
    if (!activePly || effectiveMode !== "idle") return null;
    if (interaction.hoveredTokenIndex !== null) {
      return activePly.tokens[interaction.hoveredTokenIndex] ?? null;
    }
    if (interaction.pinnedTokenIndex !== null) {
      return activePly.tokens[interaction.pinnedTokenIndex] ?? null;
    }
    return null;
  }, [activePly, effectiveMode, interaction.hoveredTokenIndex, interaction.pinnedTokenIndex]);

  const idleOverlayShapes = useMemo(() => {
    if (!activePly || effectiveMode !== "idle") return [];
    return buildReviewBoardShapes(activePly, activeToken, false, showBadges);
  }, [activePly, effectiveMode, activeToken, showBadges]);

  const bestBoardShapes = useMemo(() => {
    if (!activePly || effectiveMode !== "best") return [];
    return buildReviewBoardShapes(activePly, null, true, false);
  }, [activePly, effectiveMode]);

  const retryAttemptNonce = interaction.retryAttemptNonce;
  const retryResolvedBoard = interaction.retryResolvedBoard;

  const desiredBoardOverride: CoachBoardOverride | null = useMemo(() => {
    if (!activePly || effectiveMode === "idle") {
      return null;
    }

    if (effectiveMode === "show") {
      const frame = showFrames[clampedShowFrameIndex];
      if (!frame) return null;
      return {
        mode: "show",
        fen: frame.fen,
        lastMove: frame.lastMove,
        turnColor: getTurnColor(frame.fen),
        shapes: [],
      };
    }

    if (effectiveMode === "best") {
      return {
        mode: "best",
        fen: activePly.fen_before,
        turnColor: retryTurnColor,
        shapes: bestBoardShapes,
      };
    }

    // Retry mode: once solved or solution revealed, show resolved position & positive arrows
    // in non-movable mode; otherwise stay strictly zero-spoiler & interactive on fen_before.
    if (retryResolvedBoard) {
      return {
        mode: "best",
        fen: retryResolvedBoard.fen,
        lastMove: retryResolvedBoard.lastMove,
        turnColor: getTurnColor(retryResolvedBoard.fen),
        shapes: retryResolvedBoard.shapes,
      };
    }

    return {
      mode: "retry",
      fen: activePly.fen_before,
      turnColor: retryTurnColor,
      shapes: [],
      movableDests: retryLegalDests,
      onUserMove: (orig, dest) => {
        if (retryAttemptNonce >= 0) {
          handleRetryBoardMoveRef.current(orig, dest);
        }
      },
    };
  }, [
    activePly,
    effectiveMode,
    showFrames,
    clampedShowFrameIndex,
    retryTurnColor,
    bestBoardShapes,
    retryResolvedBoard,
    retryLegalDests,
    retryAttemptNonce,
  ]);

  // External Jotai atom synchronization (no React local setState here).
  useEffect(() => {
    if (!tabId) return;
    setBoardOverrideMap((prev) => {
      if (prev[tabId] === desiredBoardOverride) return prev;
      return { ...prev, [tabId]: desiredBoardOverride };
    });
    setOverlayShapesMap((prev) => {
      const nextShapes = desiredBoardOverride ? [] : idleOverlayShapes;
      const current = prev[tabId];
      if (current && current.length === 0 && nextShapes.length === 0) {
        return prev;
      }
      return { ...prev, [tabId]: nextShapes };
    });
  }, [tabId, desiredBoardOverride, idleOverlayShapes, setBoardOverrideMap, setOverlayShapesMap]);

  // Guaranteed cleanup on unmount or tab switch.
  useEffect(() => {
    if (!tabId) return;
    return () => {
      setBoardOverrideMap((prev) => {
        if (prev[tabId] === null || prev[tabId] === undefined) return prev;
        return { ...prev, [tabId]: null };
      });
      setOverlayShapesMap((prev) => {
        if (!prev[tabId] || prev[tabId].length === 0) return prev;
        return { ...prev, [tabId]: [] };
      });
    };
  }, [tabId, setBoardOverrideMap, setOverlayShapesMap]);

  // Show mode autoplay timer (setState only inside async interval callback).
  useEffect(() => {
    if (effectiveMode !== "show" || !interaction.showPlaying || showFrames.length <= 1) {
      return;
    }
    const delayMs = SPEED_DELAY_MS[showSpeed];
    const intervalId = window.setInterval(() => {
      setRawInteraction((prev) => {
        if (prev.plyKey !== plyKey || prev.mode !== "show" || !prev.showPlaying) {
          return prev;
        }
        if (prev.showFrameIndex >= showFrames.length - 1) {
          return { ...prev, showPlaying: false };
        }
        const nextIndex = prev.showFrameIndex + 1;
        return {
          ...prev,
          showFrameIndex: nextIndex,
          showPlaying: nextIndex < showFrames.length - 1,
        };
      });
    }, delayMs);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [effectiveMode, interaction.showPlaying, showFrames.length, showSpeed, plyKey]);

  // Optional Web Speech API TTS (external browser side-effect only, suppressed during Retry).
  useEffect(() => {
    cancelBrowserSpeech();

    if (!ttsEnabled || !activePly || effectiveMode === "retry") {
      return () => {
        cancelBrowserSpeech();
      };
    }

    if (
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    ) {
      return;
    }

    const tokenText = activePly.tokens.map((t) => t.text).join("");
    const fullText = [activePly.headline, tokenText].filter(Boolean).join(". ").trim();
    if (!fullText) {
      return;
    }

    try {
      const utterance = new SpeechSynthesisUtterance(fullText);
      utterance.lang = report.language.trim().toLowerCase() === "en" ? "en-US" : "fr-FR";
      window.speechSynthesis.speak(utterance);
    } catch {
      // Ignore speechSynthesis runtime errors.
    }

    return () => {
      cancelBrowserSpeech();
    };
  }, [ttsEnabled, activePly, effectiveMode, report.language]);

  const clearBoardStateNow = useCallback(() => {
    cancelBrowserSpeech();
    if (!tabId) return;
    setBoardOverrideMap((prev) => ({ ...prev, [tabId]: null }));
    setOverlayShapesMap((prev) => ({ ...prev, [tabId]: [] }));
  }, [tabId, setBoardOverrideMap, setOverlayShapesMap]);

  const handleBackToReport = useCallback(() => {
    retryReqIdRef.current += 1;
    setRawInteraction(createIdleInteraction(plyKey));
    clearBoardStateNow();
    onBackToReport();
  }, [plyKey, clearBoardStateNow, onBackToReport]);

  const handleExitOverride = useCallback(() => {
    retryReqIdRef.current += 1;
    setRawInteraction(createIdleInteraction(plyKey));
  }, [plyKey]);

  const handleJumpToPly = useCallback(
    (targetPly: number) => {
      retryReqIdRef.current += 1;
      setRawInteraction(createIdleInteraction(`${report.review_key}:${targetPly}`));
      if (tabId) {
        setBoardOverrideMap((prev) => ({ ...prev, [tabId]: null }));
      }
      onGoToPly(targetPly);
    },
    [report.review_key, tabId, setBoardOverrideMap, onGoToPly],
  );

  const handleStartShow = useCallback(() => {
    if (!activePly) return;
    const useBestLine = effectiveMode === "best" && activePly.best_line_action !== null;
    const action = useBestLine ? activePly.best_line_action : activePly.show_action;
    if (!action) return;
    const frames = buildAutoplayFrames(action.start_fen, action.pv_uci);
    if (frames.length === 0) return;

    setRawInteraction({
      ...createIdleInteraction(plyKey),
      mode: "show",
      showSource: useBestLine ? "best" : "default",
      showFrameIndex: 0,
      showPlaying: frames.length > 1,
    });
  }, [activePly, effectiveMode, plyKey]);

  const handleToggleShowPlay = useCallback(() => {
    if (showFrames.length <= 1) return;
    setRawInteraction((prev) => {
      if (prev.plyKey !== plyKey || prev.mode !== "show") return prev;
      if (prev.showPlaying) {
        return { ...prev, showPlaying: false };
      }
      const restartFromZero = prev.showFrameIndex >= showFrames.length - 1;
      return {
        ...prev,
        showFrameIndex: restartFromZero ? 0 : prev.showFrameIndex,
        showPlaying: true,
      };
    });
  }, [plyKey, showFrames.length]);

  const handleStepShowFrame = useCallback(
    (nextIndex: number) => {
      if (showFrames.length === 0) return;
      const bounded = Math.min(Math.max(0, nextIndex), showFrames.length - 1);
      setRawInteraction((prev) => {
        if (prev.plyKey !== plyKey || prev.mode !== "show") return prev;
        return {
          ...prev,
          showFrameIndex: bounded,
          showPlaying: false,
        };
      });
    },
    [plyKey, showFrames.length],
  );

  const handleStartRetry = useCallback(() => {
    if (!activePly || !activePly.retry_eligible) return;
    retryReqIdRef.current += 1;
    setRawInteraction((prev) => ({
      ...createIdleInteraction(plyKey),
      mode: "retry",
      retryAttemptNonce: prev.plyKey === plyKey ? prev.retryAttemptNonce + 1 : 0,
    }));
  }, [activePly, plyKey]);

  const handleCancelPromotion = useCallback(() => {
    setRawInteraction((prev) => {
      if (prev.plyKey !== plyKey || prev.mode !== "retry") return prev;
      return {
        ...prev,
        retryPendingPromotion: null,
        retryAttemptNonce: prev.retryAttemptNonce + 1,
      };
    });
  }, [plyKey]);

  const handleChoosePromotion = useCallback(
    (piece: PromotionPiece) => {
      const pending = interaction.retryPendingPromotion;
      if (!pending) return;
      void submitRetryCandidate(`${pending.orig}${pending.dest}${piece}`, false);
    },
    [interaction.retryPendingPromotion, submitRetryCandidate],
  );

  const handleRetryContinue = useCallback(() => {
    if (nextKeyMovePly !== null) {
      handleJumpToPly(nextKeyMovePly);
    } else {
      handleExitOverride();
    }
  }, [nextKeyMovePly, handleJumpToPly, handleExitOverride]);

  const handleToggleBest = useCallback(() => {
    if (!activePly || !canShowBest) return;
    retryReqIdRef.current += 1;
    if (effectiveMode === "best") {
      setRawInteraction(createIdleInteraction(plyKey));
    } else {
      setRawInteraction({
        ...createIdleInteraction(plyKey),
        mode: "best",
      });
    }
  }, [activePly, canShowBest, effectiveMode, plyKey]);

  const handleRevealSolutionFromRetry = useCallback(() => {
    if (canShowBest) {
      retryReqIdRef.current += 1;
      setRawInteraction({
        ...createIdleInteraction(plyKey),
        mode: "best",
      });
      return;
    }
    if (activePly) {
      void submitRetryCandidate(activePly.best_uci || activePly.played_uci, true);
    }
  }, [canShowBest, plyKey, activePly, submitRetryCandidate]);

  const handleTokenHover = useCallback(
    (index: number | null) => {
      setRawInteraction((prev) => {
        const base = prev.plyKey === plyKey ? prev : createIdleInteraction(plyKey);
        if (base.mode !== "idle" || base.hoveredTokenIndex === index) return base;
        return { ...base, hoveredTokenIndex: index };
      });
    },
    [plyKey],
  );

  const handleTokenTogglePin = useCallback(
    (index: number) => {
      setRawInteraction((prev) => {
        const base = prev.plyKey === plyKey ? prev : createIdleInteraction(plyKey);
        if (base.mode !== "idle") return base;
        return {
          ...base,
          pinnedTokenIndex: base.pinnedTokenIndex === index ? null : index,
        };
      });
    },
    [plyKey],
  );

  const handleDeepExplain = useCallback(async () => {
    if (!activePly) return;
    const capturedKey = plyKey;
    const reqId = deepExplainReqIdRef.current + 1;
    deepExplainReqIdRef.current = reqId;
    setDeepExplainLoadingKey(capturedKey);
    setDeepExplainErrorState(null);

    try {
      const result = unwrap(
        await commands.coachExplainPosition({
          mode: "explain",
          hint_level: null,
          concepts_input: {
            fen_before: activePly.fen_before,
            played_uci: activePly.played_uci,
            best_uci: activePly.best_uci,
            best_pv_uci: activePly.best_pv_uci,
            eval_before_cp: activePly.eval_before_cp,
            eval_after_cp: activePly.eval_after_cp,
            win_chance_loss: activePly.expected_points_loss * 100,
            tactical_tags: activePly.concepts_summary_tags,
            refutation_pv_uci: activePly.refutation_pv_uci,
            null_move_threat_uci: activePly.null_move_threat_uci,
          },
        }),
      );

      if (deepExplainReqIdRef.current !== reqId || plyKeyRef.current !== capturedKey) {
        return;
      }
      setDeepExplainByKey((prev) => ({
        ...prev,
        [capturedKey]: result,
      }));
    } catch (err) {
      if (deepExplainReqIdRef.current !== reqId || plyKeyRef.current !== capturedKey) {
        return;
      }
      setDeepExplainErrorState({
        key: capturedKey,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (deepExplainReqIdRef.current === reqId) {
        setDeepExplainLoadingKey(null);
      }
    }
  }, [activePly, plyKey]);

  const deepExplainResult = deepExplainByKey[plyKey] ?? null;
  const deepExplainLoading = deepExplainLoadingKey === plyKey;
  const deepExplainError =
    deepExplainErrorState?.key === plyKey ? deepExplainErrorState.message : null;

  const keyMovesSuffix = `${sortedKeyMovePlies.length} ${
    sortedKeyMovePlies.length > 1 ? "moments clés" : "moment clé"
  }`;

  const keyCounterLabel = isInVariation
    ? `Variante · ${keyMovesSuffix}`
    : keyMoveIndex >= 0
      ? `Moment clé ${keyMoveIndex + 1} / ${sortedKeyMovePlies.length}`
      : currentPly > 0
        ? `Coup ${formatMoveNumber(currentPly)} · ${keyMovesSuffix}`
        : `Début · ${keyMovesSuffix}`;

  const classificationMeta = activePly ? getClassificationMeta(activePly.classification) : null;
  const evalBadgeText = activePly
    ? formatReviewEvalBadge(activePly.eval_after_white_cp, activePly.mate_after_white)
    : null;

  const isRetrySpoilerLocked = effectiveMode === "retry" && !isRetrySolved;

  const showButtonDisabled =
    !activePly || !activeShowAction || showFrames.length === 0 || isRetrySpoilerLocked;

  const showButtonLabel = isRetrySpoilerLocked
    ? "Voir la suite"
    : activeShowAction?.label || "Voir la suite";

  const renderFeedbackTokens = (tokens: readonly BubbleToken[]) => (
    <Text size="xs" lh={1.55}>
      {tokens.map((token, idx) => {
        const key = `retry-tok-${idx}`;
        if (isTokenInteractive(token) || token.emphasis) {
          return (
            <span key={key} style={buildStaticFeedbackTokenStyle(token.emphasis)}>
              {token.text}
            </span>
          );
        }
        return <Fragment key={key}>{token.text}</Fragment>;
      })}
    </Text>
  );

  return (
    <ScrollArea h="100%" p="sm">
      <Stack gap="sm">
        {/* 1. Compact Header */}
        <Paper withBorder p="xs" radius="md">
          <Stack gap="xs">
            <Group justify="space-between" align="center" gap="xs" wrap="wrap">
              <Button
                size="xs"
                variant="subtle"
                color="gray"
                leftSection={<IconArrowLeft size={14} />}
                onClick={handleBackToReport}
              >
                Bilan
              </Button>

              <Badge
                size="sm"
                variant="light"
                color={isInVariation ? "grape" : keyMoveIndex >= 0 ? "blue" : "gray"}
              >
                {keyCounterLabel}
              </Badge>
            </Group>

            <Divider />

            <Group justify="space-between" align="center" gap="xs" wrap="wrap">
              <Group gap="sm" align="center" wrap="wrap">
                <Switch
                  size="xs"
                  label="Badges"
                  checked={showBadges}
                  onChange={(event) => setShowBadges(event.currentTarget.checked)}
                />

                <Tooltip
                  label={
                    ttsEnabled
                      ? "Désactiver la lecture vocale"
                      : "Lire les explications à voix haute"
                  }
                >
                  <Switch
                    size="xs"
                    label={
                      <Group gap={4} wrap="nowrap">
                        {ttsEnabled ? <IconVolume size={13} /> : <IconVolumeOff size={13} />}
                        <Text span size="xs">
                          Voix
                        </Text>
                      </Group>
                    }
                    checked={ttsEnabled}
                    onChange={(event) => setTtsEnabled(event.currentTarget.checked)}
                  />
                </Tooltip>
              </Group>

              <Group gap={6} align="center" wrap="nowrap">
                <Text size="xs" c="dimmed">
                  Vitesse
                </Text>
                <SegmentedControl
                  size="xs"
                  value={showSpeed}
                  onChange={(value) => setShowSpeed(value as ShowSpeed)}
                  data={SPEED_OPTIONS}
                />
              </Group>
            </Group>
          </Stack>
        </Paper>

        {/* 2. Interactive Coach Bubble OR Variation Card OR Intro Prompt OR Zero-Spoiler Retry Card */}
        {!activePly ? (
          isInVariation ? (
            <Paper withBorder p="sm" radius="md">
              <Stack gap="xs">
                <Group gap="xs" align="center" wrap="wrap">
                  <Badge size="sm" variant="light" color="grape">
                    Variante secondaire
                  </Badge>
                  {variationBranchPly > 0 && (
                    <Badge size="xs" variant="outline" color="gray" ff="monospace">
                      Bifurcation · coup {formatMoveNumber(variationBranchPly)}
                    </Badge>
                  )}
                </Group>

                <Text size="xs" c="dimmed">
                  Vous explorez une variante hors de la partie principale. Les badges et
                  commentaires de la revue s&apos;appliquent uniquement à la ligne principale.
                </Text>

                <Group gap="xs" wrap="wrap">
                  <Button
                    size="xs"
                    variant="light"
                    color="blue"
                    leftSection={<IconArrowLeft size={14} />}
                    onClick={() => handleJumpToPly(variationBranchPly)}
                  >
                    Revenir à la ligne principale
                    {variationBranchPly > 0 ? ` (${formatMoveNumber(variationBranchPly)})` : ""}
                  </Button>
                </Group>
              </Stack>
            </Paper>
          ) : (
            <Paper withBorder p="sm" radius="md">
              <Stack gap="xs">
                <Group gap="xs" align="center" wrap="wrap">
                  <Badge size="sm" variant="light" color="blue">
                    Revue guidée
                  </Badge>
                  {report.opening_name && (
                    <Badge size="xs" variant="outline" color="orange" tt="none">
                      {report.opening_eco ? `${report.opening_eco} · ` : ""}
                      {report.opening_name}
                    </Badge>
                  )}
                </Group>

                {report.summary_line && (
                  <Text size="sm" fw={500}>
                    {report.summary_line}
                  </Text>
                )}

                <Text size="xs" c="dimmed">
                  {sortedKeyMovePlies.length > 0
                    ? `Cliquez sur « Suivant » pour aller directement au premier moment clé (${sortedKeyMovePlies.length} au total), ou sélectionnez n'importe quel coup dans la notation PGN.`
                    : "Aucun moment clé critique n'a été détecté sur cette partie. Vous pouvez parcourir les coups dans la notation PGN pour lire le commentaire de chaque coup."}
                </Text>
              </Stack>
            </Paper>
          )
        ) : effectiveMode === "retry" ? (
          <Paper withBorder p="sm" radius="md">
            <Stack gap="xs">
              <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                <Group gap={6} wrap="wrap">
                  <Badge size="sm" variant="filled" color="violet">
                    Réessayer · coup {formatMoveNumber(activePly.ply)}
                  </Badge>
                  <Badge
                    size="xs"
                    variant="outline"
                    color={retryTurnColor === "black" ? "dark" : "gray"}
                  >
                    Trait aux {retryTurnColor === "black" ? "Noirs" : "Blancs"}
                  </Badge>
                </Group>

                <Button
                  size="xs"
                  variant="subtle"
                  color="gray"
                  leftSection={<IconX size={13} />}
                  onClick={handleExitOverride}
                >
                  Retour
                </Button>
              </Group>

              {!isRetrySolved && (
                <Text size="xs" c="dimmed">
                  Jouez un meilleur coup directement sur l&apos;échiquier. Les indices visuels sont
                  masqués pour éviter tout spoiler.
                </Text>
              )}

              {interaction.retryPendingPromotion && (
                <Paper withBorder p="xs" radius="sm">
                  <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                    <Text size="xs" fw={600}>
                      Promotion ({interaction.retryPendingPromotion.orig} →{" "}
                      {interaction.retryPendingPromotion.dest}) :
                    </Text>
                    <Group gap={4} wrap="nowrap">
                      {PROMOTION_OPTIONS.map((opt) => (
                        <Tooltip key={opt.piece} label={opt.title}>
                          <Button
                            size="xs"
                            variant="light"
                            color="blue"
                            px="xs"
                            loading={interaction.retrySubmitting}
                            onClick={() => handleChoosePromotion(opt.piece)}
                          >
                            {opt.label}
                          </Button>
                        </Tooltip>
                      ))}
                      <Tooltip label="Annuler la promotion">
                        <ActionIcon
                          size="sm"
                          variant="subtle"
                          color="gray"
                          onClick={handleCancelPromotion}
                          aria-label="Annuler la promotion"
                        >
                          <IconX size={14} />
                        </ActionIcon>
                      </Tooltip>
                    </Group>
                  </Group>
                </Paper>
              )}

              {interaction.retryError && (
                <Alert color="red" variant="light" p="xs" icon={<IconAlertTriangle size={15} />}>
                  <Text size="xs">{interaction.retryError}</Text>
                </Alert>
              )}

              {interaction.retryResult && (
                <Alert
                  color={
                    isRetrySolved
                      ? "teal"
                      : interaction.retryResult.outcome === "repeated_mistake"
                        ? "orange"
                        : "red"
                  }
                  variant="light"
                  p="xs"
                  icon={isRetrySolved ? <IconCheck size={15} /> : <IconAlertTriangle size={15} />}
                >
                  <Stack gap="xs">
                    {renderFeedbackTokens(interaction.retryResult.feedback_tokens)}

                    {isRetrySolved ? (
                      <Group gap="xs" wrap="wrap">
                        <Button
                          size="xs"
                          color="teal"
                          rightSection={<IconChevronRight size={14} />}
                          onClick={handleRetryContinue}
                        >
                          Continuer
                        </Button>
                        <Button
                          size="xs"
                          variant="subtle"
                          color="gray"
                          onClick={handleExitOverride}
                        >
                          Retour
                        </Button>
                      </Group>
                    ) : (
                      <Group gap="xs" wrap="wrap">
                        <Button
                          size="xs"
                          variant="light"
                          color="green"
                          leftSection={<IconStar size={14} />}
                          onClick={handleRevealSolutionFromRetry}
                        >
                          Voir le meilleur coup
                        </Button>
                        <Button
                          size="xs"
                          variant="subtle"
                          color="gray"
                          onClick={handleExitOverride}
                        >
                          Retour
                        </Button>
                      </Group>
                    )}
                  </Stack>
                </Alert>
              )}
            </Stack>
          </Paper>
        ) : (
          <Paper withBorder p="sm" radius="md">
            <Stack gap="xs">
              {/* Bubble Header: Classification + Move + Eval */}
              <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                <Group gap={6} align="center" wrap="wrap">
                  {classificationMeta && (
                    <Badge
                      size="sm"
                      variant="filled"
                      style={{ backgroundColor: classificationMeta.hex, color: "#ffffff" }}
                    >
                      {classificationMeta.symbol} {classificationMeta.label}
                    </Badge>
                  )}
                  <Badge size="sm" variant="outline" color="gray" tt="none" ff="monospace">
                    {formatMoveNumber(activePly.ply)} {activePly.played_san}
                  </Badge>
                </Group>

                {evalBadgeText && (
                  <Tooltip
                    label={
                      activePly.eval_after_white_cp > 40
                        ? `Avantage Blancs (${evalBadgeText})`
                        : activePly.eval_after_white_cp < -40
                          ? `Avantage Noirs (${evalBadgeText})`
                          : `Position équilibrée (${evalBadgeText})`
                    }
                    withArrow
                  >
                    <Badge
                      size="sm"
                      variant="filled"
                      ff="monospace"
                      style={
                        activePly.eval_after_white_cp > 40
                          ? {
                              backgroundColor: "#f1f3f5",
                              color: "#1a1b1e",
                              border: "1px solid rgba(134, 142, 150, 0.45)",
                            }
                          : activePly.eval_after_white_cp < -40
                            ? {
                                backgroundColor: "#25262b",
                                color: "#f8f9fa",
                                border: "1px solid rgba(134, 142, 150, 0.45)",
                              }
                            : {
                                backgroundColor: "var(--mantine-color-gray-6)",
                                color: "#ffffff",
                              }
                      }
                    >
                      {evalBadgeText}
                    </Badge>
                  </Tooltip>
                )}
              </Group>

              {/* Headline */}
              {activePly.headline && (
                <Text size="sm" fw={600} lh={1.4}>
                  {activePly.headline}
                </Text>
              )}

              {/* Interactive Tokens Paragraph */}
              {activePly.tokens.length > 0 && (
                <Text size="sm" lh={1.6}>
                  {activePly.tokens.map((token, idx) => {
                    const tokenKey = `${plyKey}-tok-${idx}`;
                    if (!isTokenInteractive(token)) {
                      return <Fragment key={tokenKey}>{token.text}</Fragment>;
                    }
                    const isPinned =
                      effectiveMode === "idle" && interaction.pinnedTokenIndex === idx;
                    const isHovered =
                      effectiveMode === "idle" && interaction.hoveredTokenIndex === idx;
                    const handleKeyDown = (event: KeyboardEvent<HTMLSpanElement>) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        handleTokenTogglePin(idx);
                      }
                    };
                    return (
                      <span
                        key={tokenKey}
                        role="button"
                        tabIndex={0}
                        title="Survoler ou cliquer pour afficher sur l'échiquier"
                        style={buildInteractiveTokenStyle(token.emphasis, isPinned, isHovered)}
                        onMouseEnter={() => handleTokenHover(idx)}
                        onMouseLeave={() => handleTokenHover(null)}
                        onClick={() => handleTokenTogglePin(idx)}
                        onKeyDown={handleKeyDown}
                      >
                        {token.text}
                      </span>
                    );
                  })}
                </Text>
              )}

              {/* Opening Banner on Last Book Move */}
              {activePly.is_last_book_move && activePly.opening_context && (
                <Paper withBorder p="xs" radius="sm">
                  <Group gap="xs" align="flex-start" wrap="nowrap">
                    <Box pt={2} style={{ flexShrink: 0 }}>
                      <IconBook size={15} />
                    </Box>
                    <Stack gap={2} style={{ minWidth: 0 }}>
                      <Text size="xs" fw={600}>
                        {activePly.opening_context.eco ? `${activePly.opening_context.eco} · ` : ""}
                        {activePly.opening_context.name}
                      </Text>
                      <Text size="xs" c="dimmed">
                        Bilan personnel : {activePly.opening_context.personal_games}{" "}
                        {activePly.opening_context.personal_games > 1 ? "parties" : "partie"} :{" "}
                        <Text span fw={600} c="teal">
                          {activePly.opening_context.personal_wins} V
                        </Text>{" "}
                        /{" "}
                        <Text span fw={600}>
                          {activePly.opening_context.personal_draws} N
                        </Text>{" "}
                        /{" "}
                        <Text span fw={600} c="red">
                          {activePly.opening_context.personal_losses} D
                        </Text>
                      </Text>
                    </Stack>
                  </Group>
                </Paper>
              )}

              {/* Active Best Mode Banner */}
              {effectiveMode === "best" && (
                <Alert color="green" variant="light" p="xs" icon={<IconStar size={15} />}>
                  <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                    <Text size="xs" fw={600}>
                      Meilleur coup :{" "}
                      <Text span ff="monospace">
                        {activePly.best_san || activePly.best_uci}
                      </Text>
                    </Text>
                    <Button
                      size="xs"
                      variant="subtle"
                      color="gray"
                      leftSection={<IconX size={13} />}
                      onClick={handleExitOverride}
                    >
                      Retour
                    </Button>
                  </Group>
                </Alert>
              )}

              {/* Active Show Mode Control Bar */}
              {effectiveMode === "show" && activeShowAction && showFrames.length > 0 && (
                <Paper withBorder p="xs" radius="sm">
                  <Stack gap="xs">
                    <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                      <Group gap={6} align="center" wrap="nowrap">
                        <Badge size="xs" variant="filled" color="blue">
                          {activeShowAction.label}
                        </Badge>
                        <Text size="xs" c="dimmed" ff="monospace">
                          {clampedShowFrameIndex + 1} / {showFrames.length}
                        </Text>
                      </Group>

                      <Button
                        size="xs"
                        variant="subtle"
                        color="gray"
                        leftSection={<IconX size={13} />}
                        onClick={handleExitOverride}
                      >
                        Retour
                      </Button>
                    </Group>

                    <Group gap={6} align="center" wrap="wrap">
                      <Button
                        size="xs"
                        variant="light"
                        color="blue"
                        leftSection={
                          interaction.showPlaying ? (
                            <IconPlayerPause size={13} />
                          ) : (
                            <IconPlayerPlay size={13} />
                          )
                        }
                        disabled={showFrames.length <= 1}
                        onClick={handleToggleShowPlay}
                      >
                        {interaction.showPlaying ? "Pause" : "Reprendre"}
                      </Button>

                      <ActionIcon
                        size="sm"
                        variant="default"
                        disabled={clampedShowFrameIndex <= 0}
                        onClick={() => handleStepShowFrame(clampedShowFrameIndex - 1)}
                        aria-label="Coup précédent de la variante"
                      >
                        <IconChevronLeft size={14} />
                      </ActionIcon>

                      <ActionIcon
                        size="sm"
                        variant="default"
                        disabled={clampedShowFrameIndex >= showFrames.length - 1}
                        onClick={() => handleStepShowFrame(clampedShowFrameIndex + 1)}
                        aria-label="Coup suivant de la variante"
                      >
                        <IconChevronRight size={14} />
                      </ActionIcon>
                    </Group>

                    {/* Clickable SAN Tokens of the Variation */}
                    <Group gap={4} wrap="wrap">
                      {showFrames.map((frame, idx) => {
                        const sanLabel = activeShowAction.pv_san[idx] ?? frame.san;
                        const isCurrent = idx === clampedShowFrameIndex;
                        return (
                          <Button
                            key={`${frame.uci}-${idx}`}
                            size="compact-xs"
                            variant={isCurrent ? "filled" : "light"}
                            color={isCurrent ? "blue" : "gray"}
                            ff="monospace"
                            onClick={() => handleStepShowFrame(idx)}
                          >
                            {sanLabel}
                          </Button>
                        );
                      })}
                    </Group>
                  </Stack>
                </Paper>
              )}

              {/* Secondary Button: Approfondir (IA) */}
              <Group justify="space-between" align="center" gap="xs" wrap="wrap">
                <Button
                  size="xs"
                  variant="light"
                  color="violet"
                  leftSection={<IconSparkles size={14} />}
                  loading={deepExplainLoading}
                  onClick={() => void handleDeepExplain()}
                >
                  Approfondir (IA)
                </Button>

                {effectiveMode === "idle" && interaction.pinnedTokenIndex !== null && (
                  <Button
                    size="compact-xs"
                    variant="subtle"
                    color="gray"
                    onClick={() => handleTokenTogglePin(interaction.pinnedTokenIndex!)}
                  >
                    Effacer la surbrillance
                  </Button>
                )}
              </Group>

              {deepExplainError && (
                <Alert color="red" variant="light" p="xs" icon={<IconAlertTriangle size={15} />}>
                  <Text size="xs">{deepExplainError}</Text>
                </Alert>
              )}

              {deepExplainResult && (
                <Stack gap="xs">
                  <Divider />
                  <Group gap={6} wrap="wrap">
                    <Badge size="xs" variant="light" color="gray" tt="none">
                      {deepExplainResult.provider_used} · {deepExplainResult.model_used}
                    </Badge>
                    {deepExplainResult.from_cache && (
                      <Badge size="xs" variant="light" color="blue">
                        Cache
                      </Badge>
                    )}
                    {deepExplainResult.used_fallback && (
                      <Badge size="xs" variant="light" color="orange">
                        Mode hors-ligne
                      </Badge>
                    )}
                    {deepExplainResult.repaired && (
                      <Badge size="xs" variant="light" color="teal">
                        Auto-réparé
                      </Badge>
                    )}
                  </Group>

                  {deepExplainResult.grounding_warnings.length > 0 && (
                    <Alert
                      color="yellow"
                      variant="light"
                      p="xs"
                      icon={<IconAlertTriangle size={15} />}
                    >
                      <Stack gap={2}>
                        <Text size="xs" fw={600}>
                          Avertissements de vérification (
                          {deepExplainResult.grounding_warnings.length})
                        </Text>
                        {deepExplainResult.grounding_warnings.map((warning, idx) => (
                          <Text key={`${warning}-${idx}`} size="xs">
                            • {warning}
                          </Text>
                        ))}
                      </Stack>
                    </Alert>
                  )}

                  <Paper withBorder p="xs" radius="sm">
                    <CoachMarkdown content={deepExplainResult.explanation_md} />
                  </Paper>
                </Stack>
              )}
            </Stack>
          </Paper>
        )}

        {/* 3. The 4 Chess.com Action Buttons */}
        <Paper withBorder p="xs" radius="md">
          <Stack gap="xs">
            {activePly && (
              <Group gap="xs" grow wrap="wrap">
                <Button
                  size="xs"
                  variant={effectiveMode === "show" ? "filled" : "light"}
                  color="blue"
                  leftSection={<IconEye size={14} />}
                  disabled={showButtonDisabled}
                  onClick={handleStartShow}
                >
                  {showButtonLabel}
                </Button>

                <Button
                  size="xs"
                  variant={effectiveMode === "retry" ? "filled" : "light"}
                  color="violet"
                  leftSection={<IconRefresh size={14} />}
                  disabled={!activePly.retry_eligible}
                  onClick={handleStartRetry}
                >
                  Réessayer
                </Button>

                <Button
                  size="xs"
                  variant={effectiveMode === "best" ? "filled" : "light"}
                  color="green"
                  leftSection={<IconStar size={14} />}
                  disabled={!canShowBest}
                  onClick={handleToggleBest}
                >
                  Meilleur
                </Button>
              </Group>
            )}

            <Group gap="xs" grow>
              <Button
                size="xs"
                variant="default"
                leftSection={<IconChevronLeft size={14} />}
                disabled={prevKeyMovePly === null}
                onClick={() => {
                  if (prevKeyMovePly !== null) {
                    handleJumpToPly(prevKeyMovePly);
                  }
                }}
              >
                Précédent
              </Button>

              <Button
                size="xs"
                variant="filled"
                color="blue"
                rightSection={<IconChevronRight size={14} />}
                disabled={nextKeyMovePly === null}
                onClick={() => {
                  if (nextKeyMovePly !== null) {
                    handleJumpToPly(nextKeyMovePly);
                  }
                }}
              >
                Suivant
              </Button>
            </Group>
          </Stack>
        </Paper>

        {/* 4. Conclusion Footer on Last Key Move */}
        {isOnLastKeyMove && (
          <Paper withBorder p="sm" radius="md">
            <Stack gap="xs" align="stretch">
              <Group gap={6} align="center">
                <IconCheck size={16} />
                <Text size="sm" fw={600}>
                  Fin de la revue guidée
                </Text>
              </Group>
              <Text size="xs" c="dimmed">
                Vous avez parcouru tous les moments clés de cette partie. Revenez au bilan complet
                ou cliquez sur n&apos;importe quel coup de la notation PGN pour continuer
                l&apos;exploration.
              </Text>
              <Button
                size="xs"
                variant="light"
                color="blue"
                leftSection={<IconArrowLeft size={14} />}
                onClick={handleBackToReport}
              >
                Retour au bilan
              </Button>
            </Stack>
          </Paper>
        )}
      </Stack>
    </ScrollArea>
  );
}

export default CoachReviewWalkthrough;
