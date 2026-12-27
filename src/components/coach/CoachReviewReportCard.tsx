import {
  Alert,
  Badge,
  Box,
  Button,
  Collapse,
  Group,
  type MantineColor,
  Paper,
  Progress,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  Tooltip,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconBook2,
  IconChevronDown,
  IconChevronUp,
  IconCpu,
  IconPlayerPlay,
  IconPlayerStop,
  IconRefresh,
  IconSettings,
  IconSparkles,
} from "@tabler/icons-react";
import { useAtomValue } from "jotai";
import { useMemo, useState } from "react";
import type { GameReviewPly, GameReviewProgress, GameReviewReport, PhaseGrade } from "@/bindings";
import { enginesAtom } from "@/state/atoms";
import type { LocalEngine } from "@/utils/engines";
import {
  buildEvalGraphData,
  CLASSIFICATION_ORDER,
  type EvalGraphPoint,
  formatReviewEvalBadge,
  getClassificationMeta,
  isMoveClassification,
} from "./coachReviewUtils";
import { formatMoveNumber } from "./coachUtils";

export interface CoachReviewReportCardProps {
  report: GameReviewReport | null;
  running: boolean;
  cancelling: boolean;
  progress: GameReviewProgress | null;
  error: string | null;
  selectedEngineId: string | null;
  onSelectEngineId: (id: string | null) => void;
  depth: number;
  onDepthChange: (depth: number) => void;
  tone: "classic" | "direct" | "socratic";
  onToneChange: (tone: "classic" | "direct" | "socratic") => void;
  enableNullMoveThreat: boolean;
  onEnableNullMoveThreatChange: (enabled: boolean) => void;
  canRun: boolean;
  movesCount: number;
  whiteName: string;
  blackName: string;
  onRunReview: (forceRecompute: boolean) => void;
  onCancelReview: () => void;
  onStartWalkthrough: () => void;
  onJumpToPly: (ply: number) => void;
}

const SVG_WIDTH = 320;
const SVG_HEIGHT = 96;
const SVG_PAD_X = 6;

const BASE_DEPTH_VALUES = [12, 14, 16] as const;

const TONE_OPTIONS: Array<{ value: "classic" | "direct" | "socratic"; label: string }> = [
  { value: "classic", label: "Classique" },
  { value: "direct", label: "Direct" },
  { value: "socratic", label: "Socratique" },
];

const PHASE_ROWS: ReadonlyArray<{ key: string; label: string }> = [
  { key: "opening", label: "Ouverture" },
  { key: "middlegame", label: "Milieu de jeu" },
  { key: "endgame", label: "Finale" },
];

const STAGE_LABELS: Record<string, string> = {
  evaluating: "Évaluation des coups",
  threats: "Analyse des menaces",
  building_report: "Construction du bilan",
};

interface PhaseGradeBadgeMeta {
  label: string;
  description: string;
  color: MantineColor;
  hex: string;
}

const LETTER_GRADE_META: Record<string, PhaseGradeBadgeMeta> = {
  "A+": { label: "A+", description: "Brillant", color: "cyan", hex: "#1baca6" },
  A: { label: "A", description: "Excellent", color: "green", hex: "#81b64c" },
  "A-": { label: "A-", description: "Très bon", color: "green", hex: "#5ea85b" },
  "B+": { label: "B+", description: "Solide", color: "teal", hex: "#5ea85b" },
  B: { label: "B", description: "Bon", color: "teal", hex: "#7fa67a" },
  "B-": { label: "B-", description: "Correct", color: "lime", hex: "#7fa67a" },
  "C+": { label: "C+", description: "Moyen", color: "yellow", hex: "#d8a31a" },
  C: { label: "C", description: "Imprécis", color: "yellow", hex: "#d8a31a" },
  D: { label: "D", description: "Fragile", color: "orange", hex: "#e67e22" },
  F: { label: "F", description: "Critique", color: "red", hex: "#ca3431" },
};

interface EnrichedGraphPoint extends EvalGraphPoint {
  x: number;
  y: number;
  dotY: number;
  moveLabel: string;
  evalLabel: string;
  classLabel: string;
  classSymbol: string;
  tooltip: string;
}

function clampAccuracy(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

function getAccuracyColor(accuracy: number): MantineColor {
  if (accuracy >= 90) return "teal";
  if (accuracy >= 80) return "green";
  if (accuracy >= 70) return "blue";
  if (accuracy >= 55) return "yellow";
  if (accuracy >= 40) return "orange";
  return "red";
}

function getStageLabel(stage: string | null | undefined): string {
  if (!stage) return "Préparation de l'analyse";
  const key = stage.trim().toLowerCase();
  return STAGE_LABELS[key] ?? stage;
}

function getPhaseGradeMeta(grade: string | null | undefined): PhaseGradeBadgeMeta | null {
  if (!grade) return null;
  const trimmed = grade.trim();
  if (!trimmed) return null;

  const lower = trimmed.toLowerCase();
  if (isMoveClassification(lower)) {
    const meta = getClassificationMeta(lower);
    return {
      label: meta.symbol,
      description: meta.label,
      color: meta.color,
      hex: meta.hex,
    };
  }

  const upper = trimmed.toUpperCase();
  if (Object.prototype.hasOwnProperty.call(LETTER_GRADE_META, upper)) {
    return LETTER_GRADE_META[upper];
  }

  return {
    label: trimmed,
    description: trimmed,
    color: "gray",
    hex: "#868e96",
  };
}

function formatPhaseTooltip(
  sideLabel: string,
  phaseLabel: string,
  phaseGrade: PhaseGrade | undefined,
): string {
  if (!phaseGrade || phaseGrade.grade === null) {
    return `${sideLabel} · ${phaseLabel} : aucun coup évalué`;
  }
  const movesLabel = `${phaseGrade.moves_count} coup${phaseGrade.moves_count > 1 ? "s" : ""}`;
  if (phaseGrade.accuracy !== null && Number.isFinite(phaseGrade.accuracy)) {
    return `${sideLabel} · ${phaseLabel} : ${clampAccuracy(phaseGrade.accuracy).toFixed(1)} % (${movesLabel})`;
  }
  return `${sideLabel} · ${phaseLabel} : ${phaseGrade.grade} (${movesLabel})`;
}

function SideColorDot({ side }: { side: "white" | "black" }) {
  return (
    <Box
      component="span"
      style={{
        display: "inline-block",
        width: 10,
        height: 10,
        borderRadius: 3,
        flexShrink: 0,
        backgroundColor: side === "white" ? "#f8f9fa" : "#212529",
        border: `1px solid ${side === "white" ? "#adb5bd" : "#868e96"}`,
      }}
    />
  );
}

function SideAccuracyCard({
  side,
  playerName,
  accuracy,
  estimatedRating,
}: {
  side: "white" | "black";
  playerName: string;
  accuracy: number;
  estimatedRating: number;
}) {
  const clamped = clampAccuracy(accuracy);
  const accColor = getAccuracyColor(clamped);
  const fallbackName = side === "white" ? "Blancs" : "Noirs";
  const displayName = playerName.trim() || fallbackName;
  const ratingText = Number.isFinite(estimatedRating) ? String(Math.round(estimatedRating)) : "—";

  return (
    <Paper withBorder p="xs" radius="md">
      <Stack gap={6}>
        <Group gap={6} wrap="nowrap" align="center">
          <SideColorDot side={side} />
          <Tooltip label={displayName} openDelay={400}>
            <Text size="xs" fw={600} lineClamp={1} style={{ flex: 1 }}>
              {displayName}
            </Text>
          </Tooltip>
        </Group>

        <Group justify="space-between" align="baseline" gap={4} wrap="nowrap">
          <Text size="lg" fw={800} lh={1.1} c={accColor} ff="monospace">
            {clamped.toFixed(1)}%
          </Text>
          <Text size="xs" c="dimmed">
            Précision
          </Text>
        </Group>

        <Progress value={clamped} color={accColor} size={5} radius="xl" />

        <Group justify="space-between" align="center" gap={4} wrap="nowrap">
          <Text size="xs" c="dimmed">
            Élo estimé
          </Text>
          <Badge size="sm" variant="light" color="gray" ff="monospace">
            {ratingText}
          </Badge>
        </Group>
      </Stack>
    </Paper>
  );
}

function PhaseGradeBadge({
  sideLabel,
  phaseLabel,
  phaseGrade,
}: {
  sideLabel: string;
  phaseLabel: string;
  phaseGrade: PhaseGrade | undefined;
}) {
  const meta = getPhaseGradeMeta(phaseGrade?.grade);
  const tooltipLabel = formatPhaseTooltip(sideLabel, phaseLabel, phaseGrade);

  if (!meta) {
    return (
      <Tooltip label={tooltipLabel} withArrow>
        <Badge size="sm" variant="subtle" color="gray" tt="none" style={{ minWidth: 34 }}>
          —
        </Badge>
      </Tooltip>
    );
  }

  return (
    <Tooltip label={tooltipLabel} withArrow>
      <Badge
        size="sm"
        variant="filled"
        tt="none"
        style={{
          minWidth: 34,
          backgroundColor: meta.hex,
          color: "#ffffff",
          fontWeight: 700,
        }}
      >
        {meta.label}
      </Badge>
    </Tooltip>
  );
}

export function CoachReviewReportCard({
  report,
  running,
  cancelling,
  progress,
  error,
  selectedEngineId,
  onSelectEngineId,
  depth,
  onDepthChange,
  tone,
  onToneChange,
  enableNullMoveThreat,
  onEnableNullMoveThreatChange,
  canRun,
  movesCount,
  whiteName,
  blackName,
  onRunReview,
  onCancelReview,
  onStartWalkthrough,
  onJumpToPly,
}: CoachReviewReportCardProps) {
  const engines = useAtomValue(enginesAtom);

  const localEngines = useMemo(
    () => (engines ?? []).filter((e): e is LocalEngine => e.type === "local" && Boolean(e.path)),
    [engines],
  );

  const engineSelectData = useMemo(
    () =>
      localEngines.map((e) => ({
        value: e.id,
        label: e.version ? `${e.name} (${e.version})` : e.name,
      })),
    [localEngines],
  );

  const validSelectedEngineId = useMemo(
    () =>
      selectedEngineId && localEngines.some((e) => e.id === selectedEngineId)
        ? selectedEngineId
        : null,
    [localEngines, selectedEngineId],
  );

  const depthOptions = useMemo(() => {
    const values = new Set<number>(BASE_DEPTH_VALUES);
    if (Number.isFinite(depth) && depth > 0) {
      values.add(Math.round(depth));
    }
    return Array.from(values)
      .sort((a, b) => a - b)
      .map((val) => ({ value: String(val), label: String(val) }));
  }, [depth]);

  // Collapsible state keyed by report.review_key so new reports collapse cleanly without useEffect.
  const [controlsToggle, setControlsToggle] = useState<{
    reviewKey: string;
    expanded: boolean;
  } | null>(null);

  const canCollapseControls = report !== null && !running;
  const controlsExpanded = canCollapseControls
    ? controlsToggle?.reviewKey === report.review_key
      ? controlsToggle.expanded
      : false
    : true;

  // Hover state keyed by report.review_key so report changes clear hover cleanly without useEffect.
  const [hoveredGraphState, setHoveredGraphState] = useState<{
    reviewKey: string;
    index: number;
  } | null>(null);

  const hoveredGraphIndex =
    report !== null && hoveredGraphState?.reviewKey === report.review_key
      ? hoveredGraphState.index
      : null;

  const graphPoints = useMemo<EnrichedGraphPoint[]>(() => {
    if (!report || report.plies.length === 0) return [];
    const rawPoints = buildEvalGraphData(report.plies);
    const plyMap = new Map<number, GameReviewPly>();
    for (const ply of report.plies) {
      plyMap.set(ply.ply, ply);
    }

    return rawPoints.map((pt) => {
      const plyObj = plyMap.get(pt.ply);
      const meta = getClassificationMeta(pt.classification);
      const moveLabel = plyObj
        ? `${formatMoveNumber(pt.ply)} ${plyObj.played_san}`
        : `Coup ${formatMoveNumber(pt.ply)}`;
      const evalLabel = formatReviewEvalBadge(pt.evalWhiteCp, plyObj?.mate_after_white ?? null);
      const x = SVG_PAD_X + (pt.xPct / 100) * (SVG_WIDTH - SVG_PAD_X * 2);
      const y = (pt.yPct / 100) * SVG_HEIGHT;
      const dotY = Math.min(SVG_HEIGHT - 5, Math.max(5, y));

      return {
        ...pt,
        x,
        y,
        dotY,
        moveLabel,
        evalLabel,
        classLabel: meta.label,
        classSymbol: meta.symbol,
        tooltip: `${moveLabel} · ${meta.label} (${meta.symbol}) · ${evalLabel}`,
      };
    });
  }, [report]);

  const { whiteAreaPoints, curvePolylinePoints } = useMemo(() => {
    if (graphPoints.length === 0) {
      return { whiteAreaPoints: "", curvePolylinePoints: "" };
    }
    const first = graphPoints[0];
    const last = graphPoints[graphPoints.length - 1];
    const middleCoords = graphPoints.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`);
    const curveCoords = [
      `0,${first.y.toFixed(1)}`,
      ...middleCoords,
      `${SVG_WIDTH},${last.y.toFixed(1)}`,
    ];
    const areaCoords = [`0,${SVG_HEIGHT}`, ...curveCoords, `${SVG_WIDTH},${SVG_HEIGHT}`];
    return {
      whiteAreaPoints: areaCoords.join(" "),
      curvePolylinePoints: curveCoords.join(" "),
    };
  }, [graphPoints]);

  const phaseTransitions = useMemo(() => {
    if (!report || graphPoints.length === 0) return [];
    const markers: Array<{ label: string; x: number }> = [];
    let sawMiddlegame = false;
    let sawEndgame = false;
    for (let i = 0; i < report.plies.length && i < graphPoints.length; i++) {
      const phase = report.plies[i].phase.trim().toLowerCase();
      if (!sawMiddlegame && phase === "middlegame" && i > 0) {
        sawMiddlegame = true;
        markers.push({ label: "Milieu", x: graphPoints[i].x });
      } else if (!sawEndgame && phase === "endgame" && i > 0) {
        sawEndgame = true;
        markers.push({ label: "Finale", x: graphPoints[i].x });
      }
    }
    return markers;
  }, [report, graphPoints]);

  const firstPlyByClassification = useMemo(() => {
    const map = new Map<string, number>();
    if (!report) return map;
    for (const ply of report.plies) {
      const key = ply.classification.trim().toLowerCase();
      if (!map.has(key)) {
        map.set(key, ply.ply);
      }
    }
    return map;
  }, [report]);

  const phaseGradesByKey = useMemo(() => {
    const whiteMap = new Map<string, PhaseGrade>();
    const blackMap = new Map<string, PhaseGrade>();
    if (!report) return { whiteMap, blackMap };

    for (const pg of report.white.phase_grades) {
      whiteMap.set(pg.phase.trim().toLowerCase(), pg);
    }
    for (const pg of report.black.phase_grades) {
      blackMap.set(pg.phase.trim().toLowerCase(), pg);
    }
    return { whiteMap, blackMap };
  }, [report]);

  const hoveredPoint =
    hoveredGraphIndex !== null && hoveredGraphIndex < graphPoints.length
      ? graphPoints[hoveredGraphIndex]
      : null;

  const hasDeterminateProgress = Boolean(progress && progress.total_steps > 0);
  const progressPct =
    progress && progress.total_steps > 0
      ? Math.min(100, Math.round((progress.completed_steps / progress.total_steps) * 100))
      : 0;

  const openingLabel = report
    ? [report.opening_eco, report.opening_name].filter(Boolean).join(" · ")
    : "";

  const isRunDisabled = !canRun || movesCount === 0 || running;

  const handleTriggerRun = () => {
    const forceRecompute = report !== null;
    if (forceRecompute) {
      setControlsToggle(null);
    }
    onRunReview(forceRecompute);
  };

  return (
    <Stack gap="sm">
      {/* 1. Launch / Recompute Control Panel */}
      <Paper withBorder p="xs" radius="md">
        <Stack gap="xs">
          <Group justify="space-between" align="center" wrap="nowrap" gap="xs">
            <Group gap={6} wrap="wrap" align="center">
              <IconSparkles size={15} />
              <Text size="xs" fw={700}>
                Bilan de partie
              </Text>
              {running && (
                <Badge size="xs" color="teal" variant="filled">
                  Analyse en cours
                </Badge>
              )}
              {!running && report && (
                <Badge size="xs" variant="light" color="gray" tt="none">
                  {report.engine_name} · prof. {report.analysis_depth}
                </Badge>
              )}
              {!running && !report && movesCount > 0 && (
                <Badge size="xs" variant="light" color="blue">
                  {movesCount} demi-coup{movesCount > 1 ? "s" : ""}
                </Badge>
              )}
            </Group>

            {canCollapseControls && report && (
              <Button
                size="compact-xs"
                variant="subtle"
                color="gray"
                leftSection={<IconSettings size={13} />}
                rightSection={
                  controlsExpanded ? <IconChevronUp size={13} /> : <IconChevronDown size={13} />
                }
                onClick={() =>
                  setControlsToggle({
                    reviewKey: report.review_key,
                    expanded: !controlsExpanded,
                  })
                }
              >
                {controlsExpanded ? "Masquer" : "Options"}
              </Button>
            )}
          </Group>

          <Collapse expanded={controlsExpanded}>
            <Stack gap="xs" pt={4}>
              {localEngines.length === 0 && (
                <Alert color="yellow" variant="light" p="xs" icon={<IconAlertTriangle size={14} />}>
                  <Text size="xs">
                    Aucun moteur UCI local configuré. Ajoutez Stockfish dans l&apos;onglet Moteurs
                    pour analyser la partie.
                  </Text>
                </Alert>
              )}

              <Select
                size="xs"
                label="Moteur UCI local"
                placeholder="Sélectionner un moteur"
                leftSection={<IconCpu size={14} />}
                data={engineSelectData}
                value={validSelectedEngineId}
                onChange={onSelectEngineId}
                disabled={running || localEngines.length === 0}
              />

              <Group justify="space-between" align="center" gap="xs" wrap="nowrap">
                <Text size="xs" fw={500}>
                  Profondeur
                </Text>
                <SegmentedControl
                  size="xs"
                  disabled={running}
                  value={String(Math.round(depth))}
                  onChange={(val) => onDepthChange(Number(val))}
                  data={depthOptions}
                />
              </Group>

              <Stack gap={4}>
                <Text size="xs" fw={500}>
                  Ton du coach
                </Text>
                <SegmentedControl
                  fullWidth
                  size="xs"
                  disabled={running}
                  value={tone}
                  onChange={(val) => onToneChange(val as "classic" | "direct" | "socratic")}
                  data={TONE_OPTIONS}
                />
              </Stack>

              <Switch
                size="xs"
                label="Menaces par coup nul"
                description="Identifie la menace adverse directe sur les moments clés"
                checked={enableNullMoveThreat}
                onChange={(e) => onEnableNullMoveThreatChange(e.currentTarget.checked)}
                disabled={running}
              />

              {running ? (
                <Paper withBorder p="xs" radius="sm">
                  <Stack gap={6}>
                    <Group justify="space-between" align="center" gap="xs" wrap="nowrap">
                      <Text size="xs" fw={600} lineClamp={1}>
                        {getStageLabel(progress?.stage)}
                      </Text>
                      <Text size="xs" ff="monospace" c="dimmed">
                        {hasDeterminateProgress && progress
                          ? `${progress.completed_steps} / ${progress.total_steps} (${progressPct}%)`
                          : "En cours…"}
                      </Text>
                    </Group>

                    <Progress
                      value={hasDeterminateProgress ? progressPct : 100}
                      color="teal"
                      size="sm"
                      animated
                      striped={!hasDeterminateProgress}
                    />

                    <Group justify="space-between" align="center" gap="xs">
                      <Text size="xs" c="dimmed">
                        {progress && progress.current_ply > 0
                          ? `Coup ${formatMoveNumber(progress.current_ply)} (demi-coup ${progress.current_ply})`
                          : "Initialisation du moteur…"}
                      </Text>
                      <Button
                        size="compact-xs"
                        color="red"
                        variant="light"
                        leftSection={<IconPlayerStop size={13} />}
                        loading={cancelling}
                        disabled={cancelling}
                        onClick={onCancelReview}
                      >
                        Annuler
                      </Button>
                    </Group>
                  </Stack>
                </Paper>
              ) : (
                <Stack gap={4}>
                  <Button
                    fullWidth
                    size="xs"
                    variant={report === null ? "filled" : "light"}
                    leftSection={
                      report === null ? <IconPlayerPlay size={14} /> : <IconRefresh size={14} />
                    }
                    disabled={isRunDisabled}
                    onClick={handleTriggerRun}
                  >
                    {report === null ? "Analyser la partie" : "Recalculer"}
                  </Button>

                  {movesCount === 0 && (
                    <Text size="xs" c="dimmed" ta="center">
                      Jouez ou chargez une partie pour lancer le bilan.
                    </Text>
                  )}
                </Stack>
              )}
            </Stack>
          </Collapse>
        </Stack>
      </Paper>

      {/* Error Banner */}
      {error !== null && (
        <Alert
          color="red"
          variant="light"
          p="xs"
          icon={<IconAlertTriangle size={15} />}
          title="Erreur du bilan de partie"
        >
          <Text size="xs">{error}</Text>
        </Alert>
      )}

      {/* 2. Report Card Body */}
      {report !== null && (
        <Stack gap="sm">
          {/* Summary + Opening / Cache Badges + Prominent CTA */}
          <Paper withBorder p="sm" radius="md">
            <Stack gap="xs">
              <Group gap={6} wrap="wrap" align="center">
                {openingLabel && (
                  <Badge
                    size="xs"
                    variant="light"
                    color="blue"
                    tt="none"
                    leftSection={<IconBook2 size={11} />}
                    style={{ maxWidth: "100%" }}
                  >
                    {openingLabel}
                  </Badge>
                )}
                {report.from_cache && (
                  <Badge size="xs" variant="light" color="teal">
                    Cache
                  </Badge>
                )}
                <Badge size="xs" variant="outline" color="gray">
                  {report.key_move_plies.length} moment
                  {report.key_move_plies.length > 1 ? "s" : ""} clé
                  {report.key_move_plies.length > 1 ? "s" : ""}
                </Badge>
              </Group>

              <Text size="xs" fw={500} lh={1.45}>
                {report.summary_line}
              </Text>

              <Button
                fullWidth
                size="sm"
                color="teal"
                leftSection={<IconPlayerPlay size={16} />}
                disabled={report.plies.length === 0}
                onClick={onStartWalkthrough}
              >
                Lancer la revue
              </Button>
            </Stack>
          </Paper>

          {/* Clickable SVG Advantage Graph */}
          <Paper withBorder p="xs" radius="md">
            <Stack gap={6}>
              <Group justify="space-between" align="center" wrap="nowrap">
                <Text size="xs" fw={700}>
                  Courbe d&apos;avantage
                </Text>
                <Text size="xs" c="dimmed">
                  {report.plies.length} demi-coup{report.plies.length > 1 ? "s" : ""}
                </Text>
              </Group>

              {graphPoints.length === 0 ? (
                <Text size="xs" c="dimmed" ta="center" py="xs">
                  Aucun coup analysé pour tracer la courbe.
                </Text>
              ) : (
                <>
                  <Box
                    style={{
                      borderRadius: "var(--mantine-radius-sm)",
                      overflow: "hidden",
                      border: "1px solid var(--mantine-color-default-border)",
                      backgroundColor: "#2b2d31",
                    }}
                  >
                    <svg
                      viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
                      role="img"
                      aria-label="Graphique d'avantage de la partie"
                      style={{
                        display: "block",
                        width: "100%",
                        height: "auto",
                        aspectRatio: `${SVG_WIDTH} / ${SVG_HEIGHT}`,
                        cursor: "pointer",
                      }}
                      onMouseLeave={() => setHoveredGraphState(null)}
                    >
                      {/* Black territory background */}
                      <rect x={0} y={0} width={SVG_WIDTH} height={SVG_HEIGHT} fill="#2b2d31" />

                      {/* White advantage filled area (from curve down to bottom) */}
                      <polygon points={whiteAreaPoints} fill="#f1f3f5" />

                      {/* 50% equilibrium dashed midline */}
                      <line
                        x1={0}
                        y1={SVG_HEIGHT / 2}
                        x2={SVG_WIDTH}
                        y2={SVG_HEIGHT / 2}
                        stroke="rgba(134, 142, 150, 0.8)"
                        strokeWidth={1}
                        strokeDasharray="4 3"
                      />

                      {/* Phase transition dividers (Middlegame / Endgame) */}
                      {phaseTransitions.map((marker) => (
                        <g key={marker.label} pointerEvents="none">
                          <line
                            x1={marker.x}
                            y1={0}
                            x2={marker.x}
                            y2={SVG_HEIGHT}
                            stroke="rgba(134, 142, 150, 0.55)"
                            strokeWidth={1}
                            strokeDasharray="3 3"
                          />
                          <text
                            x={Math.min(SVG_WIDTH - 36, marker.x + 4)}
                            y={12}
                            fill="rgba(222, 226, 230, 0.9)"
                            fontSize={8.5}
                            fontWeight={600}
                            stroke="rgba(26, 27, 30, 0.85)"
                            strokeWidth={2.2}
                            paintOrder="stroke"
                          >
                            {marker.label}
                          </text>
                        </g>
                      ))}

                      {/* Crisp advantage curve */}
                      <polyline
                        points={curvePolylinePoints}
                        fill="none"
                        stroke="#5c636a"
                        strokeWidth={1.6}
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />

                      {/* Hover crosshair guide */}
                      {hoveredPoint && (
                        <line
                          x1={hoveredPoint.x}
                          y1={0}
                          x2={hoveredPoint.x}
                          y2={SVG_HEIGHT}
                          stroke="rgba(51, 154, 240, 0.75)"
                          strokeWidth={1}
                          strokeDasharray="2 2"
                          pointerEvents="none"
                        />
                      )}

                      {/* Clickable vertical slices for every ply */}
                      {graphPoints.map((point, index) => {
                        const prevX = index === 0 ? 0 : (graphPoints[index - 1].x + point.x) / 2;
                        const nextX =
                          index === graphPoints.length - 1
                            ? SVG_WIDTH
                            : (point.x + graphPoints[index + 1].x) / 2;
                        const sliceWidth = Math.max(1, nextX - prevX);

                        return (
                          <rect
                            key={`slice-${point.ply}`}
                            x={prevX}
                            y={0}
                            width={sliceWidth}
                            height={SVG_HEIGHT}
                            fill="transparent"
                            style={{ cursor: "pointer" }}
                            onMouseEnter={() =>
                              setHoveredGraphState({ reviewKey: report.review_key, index })
                            }
                            onClick={() => onJumpToPly(point.ply)}
                          >
                            <title>{point.tooltip}</title>
                          </rect>
                        );
                      })}

                      {/* Hover indicator for non-key move */}
                      {hoveredPoint && !hoveredPoint.isKeyMove && (
                        <circle
                          cx={hoveredPoint.x}
                          cy={hoveredPoint.dotY}
                          r={3.2}
                          fill={hoveredPoint.color}
                          stroke="#ffffff"
                          strokeWidth={1.2}
                          pointerEvents="none"
                        />
                      )}

                      {/* Clickable colored circles for key moves */}
                      {graphPoints.map((point, index) => {
                        if (!point.isKeyMove) return null;
                        const isHovered = hoveredGraphIndex === index;
                        return (
                          <circle
                            key={`key-${point.ply}`}
                            cx={point.x}
                            cy={point.dotY}
                            r={isHovered ? 5 : 3.6}
                            fill={point.color}
                            stroke="#ffffff"
                            strokeWidth={1.25}
                            style={{ cursor: "pointer" }}
                            onMouseEnter={() =>
                              setHoveredGraphState({ reviewKey: report.review_key, index })
                            }
                            onClick={() => onJumpToPly(point.ply)}
                          >
                            <title>{point.tooltip}</title>
                          </circle>
                        );
                      })}
                    </svg>
                  </Box>

                  <Group justify="space-between" align="center" gap="xs" mih={18} wrap="nowrap">
                    {hoveredPoint ? (
                      <>
                        <Group gap={6} wrap="nowrap" style={{ minWidth: 0 }}>
                          <Badge
                            size="xs"
                            variant="filled"
                            tt="none"
                            style={{
                              backgroundColor: hoveredPoint.color,
                              color: "#ffffff",
                              flexShrink: 0,
                            }}
                          >
                            {hoveredPoint.classSymbol}
                          </Badge>
                          <Text size="xs" fw={600} lineClamp={1}>
                            {hoveredPoint.moveLabel} · {hoveredPoint.classLabel}
                          </Text>
                        </Group>
                        <Text
                          size="xs"
                          ff="monospace"
                          fw={600}
                          c="dimmed"
                          style={{ flexShrink: 0 }}
                        >
                          {hoveredPoint.evalLabel}
                        </Text>
                      </>
                    ) : (
                      <Text size="xs" c="dimmed">
                        Cliquez sur un point ou une zone pour accéder au coup.
                      </Text>
                    )}
                  </Group>
                </>
              )}
            </Stack>
          </Paper>

          {/* Side-by-Side Accuracy + Estimated Game Rating Cards */}
          <SimpleGrid cols={2} spacing="xs">
            <SideAccuracyCard
              side="white"
              playerName={whiteName}
              accuracy={report.white.accuracy}
              estimatedRating={report.white.estimated_rating}
            />
            <SideAccuracyCard
              side="black"
              playerName={blackName}
              accuracy={report.black.accuracy}
              estimatedRating={report.black.estimated_rating}
            />
          </SimpleGrid>

          {/* 11-Classifications Table */}
          <Paper withBorder p="xs" radius="md">
            <Stack gap={6}>
              <Group justify="space-between" align="center" wrap="nowrap">
                <Text size="xs" fw={700}>
                  Classifications des coups
                </Text>
                <Text size="xs" c="dimmed">
                  Cliquer pour sauter
                </Text>
              </Group>

              <Table
                highlightOnHover
                withRowBorders={false}
                verticalSpacing={4}
                horizontalSpacing={6}
              >
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>
                      <Text size="xs" fw={600} c="dimmed">
                        Type
                      </Text>
                    </Table.Th>
                    <Table.Th ta="center" w={64}>
                      <Group justify="center" gap={4} wrap="nowrap">
                        <SideColorDot side="white" />
                        <Text size="xs" fw={600} c="dimmed">
                          Blancs
                        </Text>
                      </Group>
                    </Table.Th>
                    <Table.Th ta="center" w={64}>
                      <Group justify="center" gap={4} wrap="nowrap">
                        <SideColorDot side="black" />
                        <Text size="xs" fw={600} c="dimmed">
                          Noirs
                        </Text>
                      </Group>
                    </Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {CLASSIFICATION_ORDER.map((key) => {
                    const meta = getClassificationMeta(key);
                    const whiteCount = report.white.counts[key];
                    const blackCount = report.black.counts[key];
                    const totalCount = whiteCount + blackCount;
                    const firstPly = firstPlyByClassification.get(key) ?? null;
                    const isClickable = totalCount > 0 && firstPly !== null;

                    return (
                      <Table.Tr
                        key={key}
                        tabIndex={isClickable ? 0 : undefined}
                        role={isClickable ? "button" : undefined}
                        aria-label={
                          isClickable
                            ? `${meta.label} : aller au coup ${formatMoveNumber(firstPly)}`
                            : undefined
                        }
                        title={
                          isClickable
                            ? `Aller au premier coup « ${meta.label} » (${formatMoveNumber(firstPly)})`
                            : undefined
                        }
                        style={{
                          cursor: isClickable ? "pointer" : "default",
                          opacity: totalCount > 0 ? 1 : 0.48,
                        }}
                        onClick={() => {
                          if (isClickable) {
                            onJumpToPly(firstPly);
                          }
                        }}
                        onKeyDown={(e) => {
                          if (isClickable && (e.key === "Enter" || e.key === " ")) {
                            e.preventDefault();
                            onJumpToPly(firstPly);
                          }
                        }}
                      >
                        <Table.Td>
                          <Group gap={8} wrap="nowrap" align="center">
                            <Box
                              component="span"
                              style={{
                                display: "inline-flex",
                                alignItems: "center",
                                justifyContent: "center",
                                minWidth: 24,
                                height: 20,
                                paddingInline: 4,
                                borderRadius: 6,
                                backgroundColor: meta.hex,
                                color: "#ffffff",
                                fontSize: 11,
                                fontWeight: 800,
                                lineHeight: 1,
                                flexShrink: 0,
                              }}
                            >
                              {meta.symbol}
                            </Box>
                            <Text size="xs" fw={totalCount > 0 ? 600 : 400} lineClamp={1}>
                              {meta.label}
                            </Text>
                          </Group>
                        </Table.Td>
                        <Table.Td ta="center">
                          <Text
                            size="xs"
                            ff="monospace"
                            fw={whiteCount > 0 ? 700 : 400}
                            c={whiteCount > 0 ? undefined : "dimmed"}
                          >
                            {whiteCount}
                          </Text>
                        </Table.Td>
                        <Table.Td ta="center">
                          <Text
                            size="xs"
                            ff="monospace"
                            fw={blackCount > 0 ? 700 : 400}
                            c={blackCount > 0 ? undefined : "dimmed"}
                          >
                            {blackCount}
                          </Text>
                        </Table.Td>
                      </Table.Tr>
                    );
                  })}
                </Table.Tbody>
              </Table>
            </Stack>
          </Paper>

          {/* Phase Grades (Opening / Middlegame / Endgame) */}
          <Paper withBorder p="xs" radius="md">
            <Stack gap={6}>
              <Text size="xs" fw={700}>
                Notes par phase
              </Text>

              <Table withRowBorders={false} verticalSpacing={5} horizontalSpacing={6}>
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>
                      <Text size="xs" fw={600} c="dimmed">
                        Phase
                      </Text>
                    </Table.Th>
                    <Table.Th ta="center" w={64}>
                      <Group justify="center" gap={4} wrap="nowrap">
                        <SideColorDot side="white" />
                        <Text size="xs" fw={600} c="dimmed">
                          Blancs
                        </Text>
                      </Group>
                    </Table.Th>
                    <Table.Th ta="center" w={64}>
                      <Group justify="center" gap={4} wrap="nowrap">
                        <SideColorDot side="black" />
                        <Text size="xs" fw={600} c="dimmed">
                          Noirs
                        </Text>
                      </Group>
                    </Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {PHASE_ROWS.map((row) => {
                    const whiteGrade = phaseGradesByKey.whiteMap.get(row.key);
                    const blackGrade = phaseGradesByKey.blackMap.get(row.key);

                    return (
                      <Table.Tr key={row.key}>
                        <Table.Td>
                          <Text size="xs" fw={500}>
                            {row.label}
                          </Text>
                        </Table.Td>
                        <Table.Td ta="center">
                          <PhaseGradeBadge
                            sideLabel={whiteName.trim() || "Blancs"}
                            phaseLabel={row.label}
                            phaseGrade={whiteGrade}
                          />
                        </Table.Td>
                        <Table.Td ta="center">
                          <PhaseGradeBadge
                            sideLabel={blackName.trim() || "Noirs"}
                            phaseLabel={row.label}
                            phaseGrade={blackGrade}
                          />
                        </Table.Td>
                      </Table.Tr>
                    );
                  })}
                </Table.Tbody>
              </Table>
            </Stack>
          </Paper>
        </Stack>
      )}
    </Stack>
  );
}

export default CoachReviewReportCard;
