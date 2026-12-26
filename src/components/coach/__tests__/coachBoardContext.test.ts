import { MantineProvider } from "@mantine/core";
import { parseUci } from "chessops";
import { INITIAL_FEN, makeFen } from "chessops/fen";
import { makeSan, parseSan } from "chessops/san";
import type { Dispatch, SetStateAction } from "react";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test, vi } from "vitest";
import type { BestMoves, CriticalMomentItem } from "@/bindings";
import { positionFromFen } from "@/utils/chessops";
import type { Tab } from "@/utils/tabs";
import { createNode, defaultTree, type TreeNode } from "@/utils/treeReducer";
import { CoachMarkdown, parseCoachMarkdown } from "../CoachMarkdown";
import {
  buildExplanationShapes,
  type CoachTabMomentLink,
  coachTabMomentsAtom,
  type ResolvedBoardCoachContext,
  resolveBoardCoachContext,
} from "../coachBoardContext";
import { buildFallbackMomentTree, openCriticalMomentInBoardTab } from "../coachUtils";

function expectPositionContext(
  ctx: ResolvedBoardCoachContext,
): Extract<ResolvedBoardCoachContext, { kind: "position" }> {
  expect(ctx.kind).toBe("position");
  if (ctx.kind !== "position") {
    throw new Error(`Expected position context, got ${ctx.kind}`);
  }
  return ctx;
}

function playSanSequence(startFen: string, sans: string[]): TreeNode {
  const tree = defaultTree(startFen);
  const [pos] = positionFromFen(startFen);
  if (!pos) {
    throw new Error(`Invalid test FEN: ${startFen}`);
  }
  let curNode = tree.root;
  const curPos = pos.clone();

  for (const san of sans) {
    const move = parseSan(curPos, san);
    if (!move) {
      throw new Error(`Illegal test SAN ${san} on ${makeFen(curPos.toSetup())}`);
    }
    const canonicalSan = makeSan(curPos, move);
    curPos.play(move);
    const child = createNode({
      fen: makeFen(curPos.toSetup()),
      move,
      san: canonicalSan,
      halfMoves: curNode.halfMoves + 1,
    });
    curNode.children.push(child);
    curNode = child;
  }

  return tree.root;
}

function appendSanBranch(parentNode: TreeNode, sans: string[]): TreeNode {
  const [pos] = positionFromFen(parentNode.fen);
  if (!pos) {
    throw new Error(`Invalid parent FEN: ${parentNode.fen}`);
  }
  const curPos = pos.clone();
  let curNode = parentNode;
  let firstBranchNode: TreeNode | null = null;

  for (const san of sans) {
    const move = parseSan(curPos, san);
    if (!move) {
      throw new Error(`Illegal branch SAN ${san} on ${makeFen(curPos.toSetup())}`);
    }
    const canonicalSan = makeSan(curPos, move);
    curPos.play(move);
    const child = createNode({
      fen: makeFen(curPos.toSetup()),
      move,
      san: canonicalSan,
      halfMoves: curNode.halfMoves + 1,
    });
    curNode.children.push(child);
    if (!firstBranchNode) {
      firstBranchNode = child;
    }
    curNode = child;
  }

  return firstBranchNode!;
}

function makeSampleMoment(overrides: Partial<CriticalMomentItem> = {}): CriticalMomentItem {
  // Position after 1. e4 e5 2. Nf3 Nc6 (White to move, ply 5)
  const root = playSanSequence(INITIAL_FEN, ["e4", "e5", "Nf3", "Nc6"]);
  const fenBefore = root.children[0].children[0].children[0].children[0].fen;

  return {
    id: "db:42:5",
    source_db: "",
    source_game_id: 42,
    player_name: "Alice",
    ply: 5,
    fen_before: fenBefore,
    played_uci: "f3e5",
    played_san: "Nxe5",
    best_uci: "f1b5",
    best_san: "Bb5",
    best_pv_uci: "f1b5 a7a6 b5a4",
    eval_before_cp: 35,
    eval_after_cp: -280,
    win_chance_loss: 28.4,
    severity: "blunder",
    phase: "opening",
    clock_remaining_sec: 160,
    move_time_sec: 4.2,
    is_sacrifice: false,
    tactical_tags: ["hanging_piece"],
    concepts_json: null,
    explanation_md: null,
    opponent_name: "Bob",
    player_color: "white",
    played_at: "2026-04-12T10:00:00Z",
    opening_eco: "C44",
    opening_name: "Scotch / Ruy Lopez",
    time_control: "180+2",
    result: "loss",
    ...overrides,
  };
}

describe("coachBoardContext buildExplanationShapes", () => {
  const sampleResult = {
    highlight_squares: ["e5", "f3", "b5", "c6", "b5", "invalid", "Z9"],
    arrows: [
      { from: "f1", to: "b5", color: "green" },
      { from: "f3", to: "e5", color: "red" },
      { from: "d2", to: "d4", color: "blue" },
    ],
  };

  test("socratic_hint level 1 (and missing level) ALWAYS returns [] (strict anti-spoiler)", () => {
    expect(buildExplanationShapes(sampleResult, "socratic_hint", 1)).toEqual([]);
    expect(buildExplanationShapes(sampleResult, "socratic_hint", null)).toEqual([]);
    expect(buildExplanationShapes(sampleResult, "socratic_hint", undefined)).toEqual([]);
  });

  test("socratic_hint level 2 returns ONLY yellow circles without dest and NEVER arrows", () => {
    const shapes = buildExplanationShapes(sampleResult, "socratic_hint", 2);
    expect(shapes).toEqual([
      { orig: "e5", brush: "yellow" },
      { orig: "f3", brush: "yellow" },
      { orig: "b5", brush: "yellow" },
      { orig: "c6", brush: "yellow" },
    ]);
    for (const shape of shapes) {
      expect(shape.dest).toBeUndefined();
      expect("dest" in shape).toBe(false);
      expect(shape.brush).toBe("yellow");
    }
  });

  test("socratic_hint level 3, explain, and compare_plans emit arrows + non-overlapping yellow circles", () => {
    const expected = [
      { orig: "f1", dest: "b5", brush: "green" },
      { orig: "f3", dest: "e5", brush: "red" },
      { orig: "d2", dest: "d4", brush: "blue" },
      // e5, f3, b5 are already arrow endpoints; only c6 stays as a discrete yellow circle
      { orig: "c6", brush: "yellow" },
    ];

    expect(buildExplanationShapes(sampleResult, "socratic_hint", 3)).toEqual(expected);
    expect(buildExplanationShapes(sampleResult, "explain")).toEqual(expected);
    expect(buildExplanationShapes(sampleResult, "compare_plans")).toEqual(expected);
  });
});

describe("coachBoardContext resolveBoardCoachContext", () => {
  test("exports coachTabMomentsAtom with empty default map", () => {
    expect(coachTabMomentsAtom.init).toEqual({});
  });

  test("matches linked CriticalMomentItem at ply-1 (before) and ply (after), and falls back elsewhere", () => {
    const root = playSanSequence(INITIAL_FEN, ["e4", "e5", "Nf3", "Nc6", "Nxe5", "Nxe5"]);
    const moment = makeSampleMoment();
    const linkedMoment = { moment, preferredMode: "socratic_hint" as const };

    // At ply - 1 (after 1.e4 e5 2.Nf3 Nc6 -> 4 plies deep)
    const beforeCtx = resolveBoardCoachContext({
      root,
      position: [0, 0, 0, 0],
      linkedMoment,
    });
    expect(beforeCtx).toEqual({
      kind: "moment",
      moment,
      preferredMode: "socratic_hint",
      matchedAt: "before",
    });

    // At ply (after 3.Nxe5 -> 5 plies deep)
    const afterCtx = resolveBoardCoachContext({
      root,
      position: [0, 0, 0, 0, 0],
      linkedMoment,
    });
    expect(afterCtx).toEqual({
      kind: "moment",
      moment,
      preferredMode: "socratic_hint",
      matchedAt: "after",
    });

    // Navigating earlier (after 1.e4 e5) falls back to free position mode
    const earlierCtx = expectPositionContext(
      resolveBoardCoachContext({
        root,
        position: [0, 0],
        linkedMoment,
      }),
    );
    expect(earlierCtx.hasMove).toBe(true);
    expect(earlierCtx.playedSan).toBe("e5");
    expect(earlierCtx.conceptsInput.played_uci).toBe("e7e5");

    // Navigating further (after 3... Nxe5) falls back to free position mode
    const laterCtx = expectPositionContext(
      resolveBoardCoachContext({
        root,
        position: [0, 0, 0, 0, 0, 0],
        linkedMoment,
      }),
    );
    expect(laterCtx.hasMove).toBe(true);
    expect(laterCtx.playedSan).toBe("Nxe5");
    expect(laterCtx.conceptsInput.played_uci).toBe("c6e5");
  });

  test("matches linked moment by exact mainline depth when en passant FEN field differs", () => {
    const root = playSanSequence(INITIAL_FEN, ["e4", "e5", "Nf3", "Nc6", "Nxe5"]);
    const baseMoment = makeSampleMoment();
    // Simulate a slight EP field difference in fen_before while mainline depth matches ply - 1
    const parts = baseMoment.fen_before.split(" ");
    parts[3] = "e6";
    const moment = makeSampleMoment({ fen_before: parts.join(" ") });

    const beforeCtx = resolveBoardCoachContext({
      root,
      position: [0, 0, 0, 0],
      linkedMoment: { moment, preferredMode: "explain" },
    });
    expect(beforeCtx).toEqual({
      kind: "moment",
      moment,
      preferredMode: "explain",
      matchedAt: "before",
    });

    const afterCtx = resolveBoardCoachContext({
      root,
      position: [0, 0, 0, 0, 0],
      linkedMoment: { moment, preferredMode: "explain" },
    });
    expect(afterCtx).toEqual({
      kind: "moment",
      moment,
      preferredMode: "explain",
      matchedAt: "after",
    });
  });

  test("fallback tree with ply=2 does not falsely match alternative move as 'before'", () => {
    const afterE4 = playSanSequence(INITIAL_FEN, ["e4"]).children[0].fen;
    const moment = makeSampleMoment({
      ply: 2,
      fen_before: afterE4,
      played_uci: "f7f6",
      played_san: "f6",
      best_uci: "e7e5",
      best_san: "e5",
      player_color: "black",
    });
    const fallbackRoot = playSanSequence(afterE4, ["e5"]); // alternative move, not played f6
    const ctx = expectPositionContext(
      resolveBoardCoachContext({
        root: fallbackRoot,
        position: [0],
        linkedMoment: { moment, preferredMode: "explain" },
      }),
    );
    expect(ctx.playedSan).toBe("e5");
    expect(ctx.conceptsInput.played_uci).toBe("e7e5");
  });

  test("free position with parent move computes fen_before, UCI (via move or SAN fallback including castling), live engine, and scores", () => {
    const castlingFen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1";
    const root = playSanSequence(castlingFen, ["O-O"]);
    // Clear `.move` to verify SAN fallback conversion via chessops/san
    root.children[0].move = null;
    root.score = { value: { type: "cp", value: 120 }, wdl: null };
    root.children[0].score = { value: { type: "cp", value: -80 }, wdl: null };

    const parentEngine: BestMoves[] = [
      {
        nodes: 50000,
        depth: 20,
        score: { value: { type: "cp", value: 130 }, wdl: null },
        uciMoves: ["e1c1", "e8c8"],
        sanMoves: ["O-O-O", "O-O-O"],
        multipv: 1,
        nps: 100000,
      },
    ];

    const ctx = expectPositionContext(
      resolveBoardCoachContext({
        root,
        position: [0],
        parentLiveEngineMoves: parentEngine,
      }),
    );

    expect(ctx.hasMove).toBe(true);
    expect(ctx.playedSan).toBe("O-O");
    expect(ctx.bestSan).toBe("O-O-O");
    expect(ctx.hasEngineLine).toBe(true);
    expect(ctx.engineSource).toBe("live_engine");
    expect(ctx.conceptsInput.fen_before).toBe(castlingFen);
    expect(ctx.conceptsInput.played_uci).toBe("e1g1");
    expect(ctx.conceptsInput.best_uci).toBe("e1c1");
    expect(ctx.conceptsInput.best_pv_uci).toEqual(["e1c1", "e8c8"]);
    expect(ctx.conceptsInput.eval_before_cp).toBe(120);
    expect(ctx.conceptsInput.eval_after_cp).toBe(-80);
    expect(ctx.conceptsInput.win_chance_loss).toBeGreaterThan(0);
  });

  test("free position picks up best sibling variation when no live engine is running", () => {
    const root = playSanSequence(INITIAL_FEN, ["e4", "e5", "Nf3", "Nc6", "Nxe5"]);
    const parentNode = root.children[0].children[0].children[0].children[0];
    // Add two sibling variations: Bc4 (unannotated) and Bb5 (!, better line)
    appendSanBranch(parentNode, ["Bc4", "Nf6"]);
    const bestBranch = appendSanBranch(parentNode, ["Bb5", "a6", "Ba4", "Nf6"]);
    bestBranch.annotations = ["!"];

    const ctx = expectPositionContext(
      resolveBoardCoachContext({
        root,
        position: [0, 0, 0, 0, 0],
      }),
    );

    expect(ctx.hasMove).toBe(true);
    expect(ctx.playedSan).toBe("Nxe5");
    expect(ctx.bestSan).toBe("Bb5");
    expect(ctx.hasEngineLine).toBe(true);
    expect(ctx.engineSource).toBe("variation");
    expect(ctx.conceptsInput.played_uci).toBe("f3e5");
    expect(ctx.conceptsInput.best_uci).toBe("f1b5");
    expect(ctx.conceptsInput.best_pv_uci).toEqual(["f1b5", "a7a6", "b5a4", "g8f6"]);
  });

  test("free position normalizes evals to Black's POV when Black is the mover", () => {
    const root = playSanSequence(INITIAL_FEN, ["e4", "f6"]);
    const afterE4 = root.children[0];
    const afterF6 = afterE4.children[0];
    // Scores stored from White's POV: +30 before (so -30 for Black), +250 after (so -250 for Black)
    afterE4.score = { value: { type: "cp", value: 30 }, wdl: null };
    afterF6.score = { value: { type: "cp", value: 250 }, wdl: null };

    const ctx = expectPositionContext(
      resolveBoardCoachContext({
        root,
        position: [0, 0],
      }),
    );

    expect(ctx.conceptsInput.played_uci).toBe("f7f6");
    expect(ctx.conceptsInput.eval_before_cp).toBe(-30);
    expect(ctx.conceptsInput.eval_after_cp).toBe(-250);
    expect(ctx.conceptsInput.win_chance_loss).toBeGreaterThan(15);
  });

  test("root position returns hasMove=false, played_uci=null, and uses liveEngineMoves when present", () => {
    const tree = defaultTree(INITIAL_FEN);

    const withoutEngine = expectPositionContext(
      resolveBoardCoachContext({
        root: tree.root,
        position: [],
      }),
    );
    expect(withoutEngine.hasMove).toBe(false);
    expect(withoutEngine.playedSan).toBeNull();
    expect(withoutEngine.bestSan).toBeNull();
    expect(withoutEngine.hasEngineLine).toBe(false);
    expect(withoutEngine.engineSource).toBe("none");
    expect(withoutEngine.conceptsInput.played_uci).toBeNull();
    expect(withoutEngine.conceptsInput.best_uci).toBeNull();
    expect(withoutEngine.conceptsInput.best_pv_uci).toEqual([]);
    expect(withoutEngine.conceptsInput.eval_before_cp).toBeNull();

    const liveMoves: BestMoves[] = [
      {
        nodes: 10000,
        depth: 18,
        score: { value: { type: "cp", value: 28 }, wdl: null },
        uciMoves: ["e2e4", "e7e5", "g1f3"],
        sanMoves: ["e4", "e5", "Nf3"],
        multipv: 1,
        nps: 50000,
      },
    ];

    const withEngine = expectPositionContext(
      resolveBoardCoachContext({
        root: tree.root,
        position: [],
        liveEngineMoves: liveMoves,
      }),
    );
    expect(withEngine.hasMove).toBe(false);
    expect(withEngine.playedSan).toBeNull();
    expect(withEngine.bestSan).toBe("e4");
    expect(withEngine.hasEngineLine).toBe(true);
    expect(withEngine.engineSource).toBe("live_engine");
    expect(withEngine.conceptsInput.fen_before).toBe(INITIAL_FEN);
    expect(withEngine.conceptsInput.played_uci).toBeNull();
    expect(withEngine.conceptsInput.best_uci).toBe("e2e4");
    expect(withEngine.conceptsInput.best_pv_uci).toEqual(["e2e4", "e7e5", "g1f3"]);
    expect(withEngine.conceptsInput.eval_before_cp).toBe(28);
    expect(withEngine.conceptsInput.eval_after_cp).toBeNull();
  });
});

describe("CoachMarkdown parser & safe rendering", () => {
  test("parses headings, paragraphs, bullet lists, numbered lists, bold, italic, and inline code", () => {
    const md = [
      "# Analyse du coup",
      "",
      "## Pourquoi l'erreur coûte cher",
      "Le coup **Nxe5** perd du matériel, alors que *le contrôle central* avec `Be3` reste solide.",
      "",
      "- Menace sur `f7`",
      "* Développement *rapide*",
      "",
      "1. Vérifier les **pièces non défendues**",
      "2. Calculer `Bb5` avant d'échanger",
      "",
      "### À retenir",
      "Calculer 2 * 3 * 4 variantes simples.",
    ].join("\n");

    const blocks = parseCoachMarkdown(md);
    expect(blocks).toHaveLength(7);

    expect(blocks[0]).toEqual({
      type: "heading",
      level: 1,
      inlines: [{ type: "text", text: "Analyse du coup" }],
    });
    expect(blocks[1]).toEqual({
      type: "heading",
      level: 2,
      inlines: [{ type: "text", text: "Pourquoi l'erreur coûte cher" }],
    });
    expect(blocks[2]).toEqual({
      type: "paragraph",
      inlines: [
        { type: "text", text: "Le coup " },
        { type: "bold", text: "Nxe5" },
        { type: "text", text: " perd du matériel, alors que " },
        { type: "italic", text: "le contrôle central" },
        { type: "text", text: " avec " },
        { type: "code", text: "Be3" },
        { type: "text", text: " reste solide." },
      ],
    });
    expect(blocks[3]).toEqual({
      type: "bullet_list",
      items: [
        [
          { type: "text", text: "Menace sur " },
          { type: "code", text: "f7" },
        ],
        [
          { type: "text", text: "Développement " },
          { type: "italic", text: "rapide" },
        ],
      ],
    });
    expect(blocks[4]).toEqual({
      type: "ordered_list",
      items: [
        [
          { type: "text", text: "Vérifier les " },
          { type: "bold", text: "pièces non défendues" },
        ],
        [
          { type: "text", text: "Calculer " },
          { type: "code", text: "Bb5" },
          { type: "text", text: " avant d'échanger" },
        ],
      ],
    });
    expect(blocks[5]).toEqual({
      type: "heading",
      level: 3,
      inlines: [{ type: "text", text: "À retenir" }],
    });
    expect(blocks[6]).toEqual({
      type: "paragraph",
      inlines: [{ type: "text", text: "Calculer 2 * 3 * 4 variantes simples." }],
    });
  });

  test("keeps raw HTML payloads as literal escaped text and never injects DOM nodes", () => {
    const malicious =
      "Attention <img src=x onerror=alert(1)> et <script>alert(1)</script> avec `Be3`.";
    const blocks = parseCoachMarkdown(malicious);
    expect(blocks).toEqual([
      {
        type: "paragraph",
        inlines: [
          {
            type: "text",
            text: "Attention <img src=x onerror=alert(1)> et <script>alert(1)</script> avec ",
          },
          { type: "code", text: "Be3" },
          { type: "text", text: "." },
        ],
      },
    ]);

    const html = renderToStaticMarkup(
      createElement(MantineProvider, null, createElement(CoachMarkdown, { content: malicious })),
    );
    expect(html).not.toContain("<img");
    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
    expect(html).toContain("&lt;script&gt;alert(1)&lt;/script&gt;");
    expect(html).toContain("Be3");
  });
});

describe("coachUtils socratic anti-spoiler tab opening", () => {
  test("buildFallbackMomentTree in socratic mode hides arrows, comment, and variations", () => {
    const moment = makeSampleMoment();
    const tree = buildFallbackMomentTree(moment, "socratic");

    expect(tree.root.fen).toBe(moment.fen_before);
    expect(tree.root.shapes).toEqual([]);
    expect(tree.root.comment).toBe("");
    expect(tree.root.children).toEqual([]);
    expect(tree.root.comment).not.toContain(moment.best_san);
    expect(tree.root.comment).not.toContain(moment.played_san);
  });

  test("openCriticalMomentInBoardTab wires socratic and explain modes cleanly", async () => {
    sessionStorage.clear();
    const moment = makeSampleMoment({ source_db: "" });
    const setTabs = vi.fn<Dispatch<SetStateAction<Tab[]>>>();
    const setActiveTab = vi.fn<Dispatch<SetStateAction<string | null>>>();
    const navigateToBoard = vi.fn<() => void>();
    const onLinkTab = vi.fn<(tabId: string, link: CoachTabMomentLink) => void>();
    const onSelectCoachPanel = vi.fn<(tabId: string) => void>();

    const socraticRes = await openCriticalMomentInBoardTab({
      moment,
      mode: "socratic",
      setTabs,
      setActiveTab,
      navigateToBoard,
      onLinkTab,
      onSelectCoachPanel,
    });

    expect(socraticRes.openedFullGame).toBe(false);
    expect(onLinkTab).toHaveBeenCalledWith(socraticRes.tabId, {
      moment,
      preferredMode: "socratic_hint",
    });
    expect(onSelectCoachPanel).toHaveBeenCalledWith(socraticRes.tabId);
    expect(navigateToBoard).toHaveBeenCalledTimes(1);

    const savedSocratic = JSON.parse(sessionStorage.getItem(socraticRes.tabId) ?? "{}") as {
      state?: { root?: TreeNode };
    };
    expect(savedSocratic.state?.root?.shapes).toEqual([]);
    expect(savedSocratic.state?.root?.comment).toBe("");
    expect(savedSocratic.state?.root?.children).toEqual([]);

    const explainRes = await openCriticalMomentInBoardTab({
      moment,
      mode: "explain",
      setTabs,
      setActiveTab,
      navigateToBoard,
      onLinkTab,
      onSelectCoachPanel,
    });

    expect(onLinkTab).toHaveBeenCalledWith(explainRes.tabId, {
      moment,
      preferredMode: "explain",
    });
    expect(onSelectCoachPanel).toHaveBeenCalledWith(explainRes.tabId);

    const savedExplain = JSON.parse(sessionStorage.getItem(explainRes.tabId) ?? "{}") as {
      state?: { root?: TreeNode };
    };
    const playedMove = parseUci(moment.played_uci);
    expect(playedMove).toBeDefined();
    expect(savedExplain.state?.root?.shapes).toEqual([
      { orig: "f3", dest: "e5", brush: "red" },
      { orig: "f1", dest: "b5", brush: "green" },
    ]);
  });
});
