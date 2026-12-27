import {
  ActionIcon,
  Alert,
  Badge,
  Button,
  Code,
  Collapse,
  Group,
  MultiSelect,
  NumberInput,
  Paper,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Table,
  Tabs,
  Text,
  Title,
  Tooltip,
} from "@mantine/core";
import {
  IconAdjustments,
  IconAlertTriangle,
  IconBook,
  IconCheck,
  IconChevronDown,
  IconChevronUp,
  IconCloudOff,
  IconDatabase,
  IconExternalLink,
  IconInfoCircle,
  IconRefresh,
  IconScissors,
  IconSearch,
  IconSparkles,
  IconTargetArrow,
  IconWorld,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useSetAtom } from "jotai";
import { useMemo, useState } from "react";
import useSWR from "swr";
import {
  commands,
  type RepertoireAuditReport,
  type RepertoireFileInfo,
  type RepertoireGap,
  type RepertoirePruningCandidate,
} from "@/bindings";
import { activeTabAtom, tabsAtom } from "@/state/atoms";
import type { SuccessDatabaseInfo } from "@/utils/db";
import { getDocumentDir } from "@/utils/directories";
import { unwrap } from "@/utils/unwrap";
import {
  CoachRepertoireSheetDrawer,
  type RepertoireSheetTarget,
} from "./CoachRepertoireSheetDrawer";
import {
  buildRepertoireGapShapes,
  formatPercent,
  formatPlyAsMoves,
  getExplorerMovePlayerWinPct,
  getGapKindMeta,
  getPruningReasonMeta,
  inferDefaultExplorerRatings,
  LICHESS_EXPLORER_RATING_OPTIONS,
  LICHESS_EXPLORER_SPEED_OPTIONS,
  openRepertoireLineInBoardTab,
  scoreColor,
} from "./coachRepertoireUtils";
import { formatSourceDbName } from "./coachUtils";

interface CoachRepertoirePanelProps {
  playerName: string;
  databases: SuccessDatabaseInfo[];
  defaultSourceDb: string | null;
  playerElo: number | null;
  refreshNonce: number;
}

type GapKindFilter = "all" | "uncovered_opponent_move" | "underperforming_line";

function SummaryKpi({
  label,
  value,
  subtitle,
  accent,
}: {
  label: string;
  value: string;
  subtitle?: string;
  accent?: string;
}) {
  return (
    <Paper withBorder p="sm" radius="md">
      <Stack gap={2}>
        <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
          {label}
        </Text>
        <Text size="lg" fw={700} c={accent}>
          {value}
        </Text>
        {subtitle && (
          <Text size="xs" c="dimmed" truncate>
            {subtitle}
          </Text>
        )}
      </Stack>
    </Paper>
  );
}

function formatRepertoireOptionLabel(file: RepertoireFileInfo): string {
  const details: string[] = [];
  if (file.inferred_color === "white") details.push("Blancs");
  else if (file.inferred_color === "black") details.push("Noirs");
  if (file.tags.length > 0) details.push(file.tags.slice(0, 2).join(", "));
  details.push(`${file.games_count} ${file.games_count > 1 ? "lignes" : "ligne"}`);
  return `${file.name} (${details.join(" · ")})`;
}

export function CoachRepertoirePanel({
  playerName,
  databases,
  defaultSourceDb,
  playerElo,
  refreshNonce,
}: CoachRepertoirePanelProps) {
  const navigate = useNavigate();
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);

  const [selectedRepertoirePath, setSelectedRepertoirePath] = useState<string>("");
  const [playerColor, setPlayerColor] = useState<"white" | "black">("white");
  const [customSourceDb, setCustomSourceDb] = useState<string | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [customRatings, setCustomRatings] = useState<string[] | null>(null);
  const [selectedSpeeds, setSelectedSpeeds] = useState<string[]>(["blitz", "rapid"]);
  const [maxPly, setMaxPly] = useState<number>(16);
  const [minReachPct, setMinReachPct] = useState<number>(0.5);
  const [maxExplorerRequests, setMaxExplorerRequests] = useState<number>(25);

  const [auditing, setAuditing] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [report, setReport] = useState<RepertoireAuditReport | null>(null);

  const [resultTab, setResultTab] = useState<string>("gaps");
  const [gapFilter, setGapFilter] = useState<GapKindFilter>("all");
  const [openingId, setOpeningId] = useState<string | null>(null);

  const [sheetTarget, setSheetTarget] = useState<RepertoireSheetTarget | null>(null);

  const {
    data: rawRepertoireFiles,
    error: repertoiresErr,
    isLoading: loadingRepertoires,
    mutate: mutateRepertoires,
  } = useSWR(["coach-repertoire-files", refreshNonce], async () => {
    const dir = await getDocumentDir();
    return unwrap(await commands.coachListRepertoireFiles(dir));
  });

  const repertoireFiles = useMemo(
    () => rawRepertoireFiles ?? [],
    [rawRepertoireFiles],
  );
  const repertoiresError = repertoiresErr
    ? repertoiresErr instanceof Error
      ? repertoiresErr.message
      : String(repertoiresErr)
    : null;

  const activeSourceDb = useMemo(() => {
    if (customSourceDb && databases.some((db) => db.file === customSourceDb)) {
      return customSourceDb;
    }
    if (defaultSourceDb && databases.some((db) => db.file === defaultSourceDb)) {
      return defaultSourceDb;
    }
    return databases[0]?.file ?? null;
  }, [customSourceDb, defaultSourceDb, databases]);

  const defaultRatings = useMemo(
    () => inferDefaultExplorerRatings(playerElo).map(String),
    [playerElo],
  );
  const selectedRatings = customRatings ?? defaultRatings;

  const repertoireOptions = useMemo(
    () => [
      {
        value: "",
        label: "Aucun fichier — auditer mes ouvertures réelles",
      },
      ...repertoireFiles.map((file) => ({
        value: file.path,
        label: formatRepertoireOptionLabel(file),
      })),
    ],
    [repertoireFiles],
  );

  const dbOptions = useMemo(
    () =>
      databases.map((db) => ({
        value: db.file,
        label: `${db.title || formatSourceDbName(db.file)} (${db.game_count} parties)`,
      })),
    [databases],
  );

  const effectiveRepertoireValue = useMemo(() => {
    if (!selectedRepertoirePath) return "";
    return repertoireFiles.some((f) => f.path === selectedRepertoirePath)
      ? selectedRepertoirePath
      : "";
  }, [repertoireFiles, selectedRepertoirePath]);

  const handleSelectRepertoire = (value: string | null) => {
    const next = value ?? "";
    setSelectedRepertoirePath(next);
    if (next) {
      const match = repertoireFiles.find((f) => f.path === next);
      if (match?.inferred_color === "white" || match?.inferred_color === "black") {
        setPlayerColor(match.inferred_color);
      }
    }
  };

  const trimmedPlayer = playerName.trim();
  const canAudit = Boolean(trimmedPlayer && activeSourceDb && !auditing);

  const handleRunAudit = async () => {
    if (!trimmedPlayer || !activeSourceDb || auditing) return;
    setAuditing(true);
    setAuditError(null);
    try {
      const parsedRatings = selectedRatings
        .map((r) => Number.parseInt(r, 10))
        .filter((n) => Number.isFinite(n) && n > 0);

      const res = unwrap(
        await commands.coachAuditRepertoire({
          source_db: activeSourceDb,
          player_name: trimmedPlayer,
          player_color: playerColor,
          repertoire_path: effectiveRepertoireValue || null,
          ratings:
            parsedRatings.length > 0
              ? parsedRatings
              : inferDefaultExplorerRatings(playerElo),
          speeds:
            selectedSpeeds.length > 0 ? selectedSpeeds : ["blitz", "rapid"],
          max_ply: maxPly,
          min_reach_pct: minReachPct,
          max_explorer_requests: maxExplorerRequests,
          use_explorer: true,
        }),
      );
      setReport(res);
      setGapFilter("all");
      if (res.gaps.length === 0 && res.pruning_candidates.length > 0) {
        setResultTab("pruning");
      } else {
        setResultTab("gaps");
      }
    } catch (err) {
      setAuditError(err instanceof Error ? err.message : String(err));
    } finally {
      setAuditing(false);
    }
  };

  const handleOpenGapOnBoard = async (gap: RepertoireGap) => {
    if (openingId) return;
    setOpeningId(gap.id);
    try {
      const shapes = buildRepertoireGapShapes(gap);
      const commentParts: string[] = [];
      if (gap.gap_kind === "uncovered_opponent_move" && gap.trigger_move_san) {
        commentParts.push(`Coup adverse non couvert : ${gap.trigger_move_san}`);
      } else if (gap.gap_kind === "underperforming_line") {
        commentParts.push(
          `Ligne coûteuse (${gap.player_games} parties, ${formatPercent(gap.player_score_pct, 1)})`,
        );
      }
      if (gap.recommended_moves.length > 0) {
        commentParts.push(
          `Options Explorer : ${gap.recommended_moves.map((m) => m.san).join(", ")}`,
        );
      }

      await openRepertoireLineInBoardTab({
        lineSan: gap.line_san,
        fen: gap.fen,
        playerColor: report?.summary.player_color ?? playerColor,
        playerName: trimmedPlayer || null,
        openingEco: gap.opening_eco,
        openingName: gap.opening_name,
        shapes,
        comment: commentParts.join(" — "),
        setTabs,
        setActiveTab,
        navigateToBoard: () => navigate({ to: "/" }),
      });
    } finally {
      setOpeningId(null);
    }
  };

  const handleOpenPruningOnBoard = async (
    candidate: RepertoirePruningCandidate,
    idx: number,
  ) => {
    const key = `pruning-${idx}`;
    if (openingId) return;
    setOpeningId(key);
    try {
      const reasonMeta = getPruningReasonMeta(candidate.reason);
      await openRepertoireLineInBoardTab({
        lineSan: candidate.line_san,
        fen: candidate.fen,
        playerColor: report?.summary.player_color ?? playerColor,
        playerName: trimmedPlayer || null,
        openingName: report?.summary.repertoire_name ?? "Élagage répertoire",
        comment: `Candidat à l'élagage (${reasonMeta.label}) — ${candidate.subtree_nodes_saved} nœud(s) économisés.`,
        setTabs,
        setActiveTab,
        navigateToBoard: () => navigate({ to: "/" }),
      });
    } finally {
      setOpeningId(null);
    }
  };

  const handleOpenSheetForGap = (gap: RepertoireGap) => {
    const replies =
      gap.gap_kind === "uncovered_opponent_move" && gap.trigger_move_san.trim()
        ? [gap.trigger_move_san.trim()]
        : [];
    setSheetTarget({
      fen: gap.fen,
      playerColor: report?.summary.player_color ?? playerColor,
      lineSan: gap.line_san,
      openingEco: gap.opening_eco,
      openingName: gap.opening_name,
      commonOpponentReplies: replies,
      shapes: buildRepertoireGapShapes(gap),
    });
  };

  const gapCounts = useMemo(() => {
    const gaps = report?.gaps ?? [];
    let uncovered = 0;
    let underperforming = 0;
    for (const g of gaps) {
      if (g.gap_kind === "uncovered_opponent_move") uncovered += 1;
      else if (g.gap_kind === "underperforming_line") underperforming += 1;
    }
    return {
      all: gaps.length,
      uncovered,
      underperforming,
    };
  }, [report]);

  const filteredGaps = useMemo(() => {
    const gaps = report?.gaps ?? [];
    if (gapFilter === "all") return gaps;
    return gaps.filter((g) => g.gap_kind === gapFilter);
  }, [report, gapFilter]);

  const summary = report?.summary ?? null;
  const explorerLocalOnly = Boolean(
    summary &&
      (summary.explorer_offline_fallback ||
        (summary.explorer_requests_used === 0 && summary.explorer_cache_hits === 0)),
  );

  return (
    <Stack gap="md">
      {/* A. Configuration & Launch Bar */}
      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" align="center" wrap="wrap">
            <Group gap="xs">
              <IconBook size={18} />
              <Title order={4}>Optimiseur de répertoire</Title>
              {playerElo && (
                <Badge size="xs" variant="light" color="blue">
                  Elo récent : ~{playerElo}
                </Badge>
              )}
            </Group>

            <Button
              size="xs"
              variant="subtle"
              leftSection={<IconAdjustments size={14} />}
              rightSection={
                advancedOpen ? (
                  <IconChevronUp size={14} />
                ) : (
                  <IconChevronDown size={14} />
                )
              }
              onClick={() => setAdvancedOpen((o) => !o)}
            >
              Paramètres avancés
            </Button>
          </Group>

          <SimpleGrid
            cols={{ base: 1, md: 3 }}
            spacing="sm"
            style={{ alignItems: "end" }}
          >
            <Group gap={6} align="flex-end" wrap="nowrap">
              <Select
                label="Fichier de répertoire (.pgn)"
                description={
                  loadingRepertoires
                    ? "Recherche des répertoires..."
                    : repertoireFiles.length > 0
                      ? `${repertoireFiles.length} répertoire(s) détecté(s)`
                      : "Aucun .pgn de répertoire détecté (audit libre disponible)"
                }
                data={repertoireOptions}
                value={effectiveRepertoireValue}
                onChange={handleSelectRepertoire}
                searchable
                style={{ flex: 1 }}
              />
              <Tooltip label="Rafraîchir la liste des répertoires">
                <ActionIcon
                  variant="default"
                  size="lg"
                  mb={1}
                  loading={loadingRepertoires}
                  onClick={() => void mutateRepertoires()}
                  aria-label="Rafraîchir les répertoires"
                >
                  <IconRefresh size={15} />
                </ActionIcon>
              </Tooltip>
            </Group>

            <Select
              label="Base de parties source (.duckdb)"
              description={
                trimmedPlayer
                  ? `Joueur suivi : ${trimmedPlayer}`
                  : "Renseignez un joueur dans le panneau d'analyse ci-dessus"
              }
              leftSection={<IconDatabase size={14} />}
              placeholder="Sélectionner une base"
              data={dbOptions}
              value={activeSourceDb}
              onChange={(val) => setCustomSourceDb(val)}
              disabled={databases.length === 0}
            />

            <Stack gap={4}>
              <Text size="sm" fw={500}>
                Couleur à auditer
              </Text>
              <Group gap="xs" wrap="nowrap">
                <SegmentedControl
                  value={playerColor}
                  onChange={(val) =>
                    setPlayerColor(val === "black" ? "black" : "white")
                  }
                  data={[
                    { value: "white", label: "Blancs" },
                    { value: "black", label: "Noirs" },
                  ]}
                  style={{ flex: 1 }}
                />
                <Button
                  leftSection={<IconSearch size={15} />}
                  loading={auditing}
                  disabled={!canAudit}
                  onClick={() => void handleRunAudit()}
                >
                  Auditer le répertoire
                </Button>
              </Group>
            </Stack>
          </SimpleGrid>

          {repertoiresError && (
            <Alert color="yellow" variant="light" icon={<IconAlertTriangle size={15} />}>
              <Text size="xs">
                Impossible de lister les fichiers de répertoire : {repertoiresError}
              </Text>
            </Alert>
          )}

          {/* Collapsible advanced Explorer & depth parameters */}
          <Collapse expanded={advancedOpen}>
            <Paper withBorder p="sm" radius="md" mt="xs">
              <SimpleGrid
                cols={{ base: 1, sm: 2, lg: 5 }}
                spacing="sm"
                style={{ alignItems: "end" }}
              >
                <MultiSelect
                  label="Tranches Elo Lichess"
                  description="Comparaison Explorer"
                  data={LICHESS_EXPLORER_RATING_OPTIONS}
                  value={selectedRatings}
                  onChange={(vals) => setCustomRatings(vals)}
                  placeholder="1400, 1600"
                />

                <MultiSelect
                  label="Cadences Lichess"
                  description="Filtre Explorer"
                  data={LICHESS_EXPLORER_SPEED_OPTIONS}
                  value={selectedSpeeds}
                  onChange={setSelectedSpeeds}
                  placeholder="Blitz, Rapide"
                />

                <NumberInput
                  label="Profondeur max (demi-coups)"
                  description="4 à 24 demi-coups"
                  min={4}
                  max={24}
                  step={2}
                  value={maxPly}
                  onChange={(val) => {
                    const num = typeof val === "number" ? val : Number(val);
                    if (Number.isFinite(num)) {
                      setMaxPly(Math.max(4, Math.min(24, Math.round(num))));
                    }
                  }}
                />

                <NumberInput
                  label="Seuil de portée min (%)"
                  description="Fréquence min. attendue"
                  min={0.1}
                  max={25}
                  step={0.1}
                  decimalScale={1}
                  suffix="%"
                  value={minReachPct}
                  onChange={(val) => {
                    const num = typeof val === "number" ? val : Number(val);
                    if (Number.isFinite(num)) {
                      setMinReachPct(Math.max(0.1, Math.min(25, num)));
                    }
                  }}
                />

                <NumberInput
                  label="Plafond requêtes Explorer"
                  description="0 = 100% local / cache"
                  min={0}
                  max={60}
                  step={5}
                  value={maxExplorerRequests}
                  onChange={(val) => {
                    const num = typeof val === "number" ? val : Number(val);
                    if (Number.isFinite(num)) {
                      setMaxExplorerRequests(Math.max(0, Math.min(60, Math.round(num))));
                    }
                  }}
                />
              </SimpleGrid>
            </Paper>
          </Collapse>

          {!trimmedPlayer && (
            <Alert color="blue" variant="light" icon={<IconInfoCircle size={15} />}>
              <Text size="xs">
                Renseignez le nom de votre joueur dans le panneau d&apos;analyse en haut de page
                pour auditer vos ouvertures réelles.
              </Text>
            </Alert>
          )}

          {auditError && (
            <Alert color="red" variant="light" title="Erreur lors de l'audit du répertoire">
              <Text size="xs">{auditError}</Text>
            </Alert>
          )}
        </Stack>
      </Paper>

      {/* Initial empty state before first audit */}
      {!report && !auditing && (
        <Paper withBorder p="xl" radius="md">
          <Stack align="center" gap="xs">
            <IconBook size={28} opacity={0.55} />
            <Text fw={600} size="sm">
              Prêt à auditer vos ouvertures orientées « vraie vie »
            </Text>
            <Text size="xs" c="dimmed" ta="center" maw={560}>
              Sélectionnez éventuellement un fichier de répertoire <Code fz="xs">.pgn</Code> ou
              lancez directement un audit sur vos parties locales pour identifier les réponses
              adverses non préparées, vos lignes coûteuses et les variantes trop rares à élaguer.
            </Text>
          </Stack>
        </Paper>
      )}

      {/* B. Summary Banner & C. Results */}
      {report && summary && (
        <Stack gap="md">
          <Stack gap="xs">
            <Group justify="space-between" align="center" wrap="wrap">
              <Group gap="xs" wrap="wrap">
                <Badge
                  size="sm"
                  variant={summary.player_color === "black" ? "filled" : "outline"}
                  color={summary.player_color === "black" ? "dark" : "gray"}
                >
                  {summary.player_color === "black" ? "Noirs" : "Blancs"}
                </Badge>
                {summary.repertoire_name ? (
                  <Badge size="sm" variant="light" color="blue">
                    Répertoire : {summary.repertoire_name}
                  </Badge>
                ) : (
                  <Badge size="sm" variant="light" color="gray">
                    Audit des ouvertures réelles (sans .pgn)
                  </Badge>
                )}
              </Group>

              {explorerLocalOnly ? (
                <Badge
                  size="sm"
                  variant="light"
                  color={summary.explorer_offline_fallback ? "orange" : "gray"}
                  leftSection={<IconCloudOff size={12} />}
                >
                  Hors-ligne / Local uniquement
                  {summary.explorer_cache_hits > 0
                    ? ` · Cache: ${summary.explorer_cache_hits}`
                    : ""}
                </Badge>
              ) : (
                <Badge
                  size="sm"
                  variant="light"
                  color="teal"
                  leftSection={<IconWorld size={12} />}
                >
                  Explorer · Cache: {summary.explorer_cache_hits} · Réseau:{" "}
                  {summary.explorer_requests_used}
                </Badge>
              )}
            </Group>

            <SimpleGrid cols={{ base: 2, sm: 3, lg: 5 }} spacing="sm">
              <SummaryKpi
                label="Parties scannées"
                value={String(summary.player_games_scanned)}
                subtitle={summary.player_color === "black" ? "Avec les Noirs" : "Avec les Blancs"}
              />
              <SummaryKpi
                label="Couverture (coup 5)"
                value={
                  summary.repertoire_name
                    ? formatPercent(summary.covered_games_pct, 1)
                    : "—"
                }
                subtitle={
                  summary.repertoire_name
                    ? "Parties restées en théorie"
                    : "Requiert un fichier .pgn"
                }
                accent={
                  summary.repertoire_name
                    ? scoreColor(summary.covered_games_pct)
                    : undefined
                }
              />
              <SummaryKpi
                label="Nœuds du répertoire"
                value={
                  summary.repertoire_name ? String(summary.repertoire_nodes) : "—"
                }
                subtitle={summary.repertoire_name ?? "Mode ouvertures réelles"}
              />
              <SummaryKpi
                label="Trous & fuites"
                value={String(summary.gaps_count)}
                subtitle="Classés par impact réel"
                accent={summary.gaps_count > 0 ? "orange" : "green"}
              />
              <SummaryKpi
                label="Branches à élaguer"
                value={String(summary.pruning_candidates_count)}
                subtitle={
                  summary.repertoire_name
                    ? "Trop rares ou trop profondes"
                    : "Disponible avec un .pgn"
                }
                accent={summary.pruning_candidates_count > 0 ? "grape" : undefined}
              />
            </SimpleGrid>
          </Stack>

          {/* C. Sub-views: Gaps & Pruning */}
          <Tabs
            value={resultTab}
            onChange={(val) => setResultTab(val ?? "gaps")}
          >
            <Tabs.List mb="md">
              <Tabs.Tab
                value="gaps"
                leftSection={<IconTargetArrow size={15} />}
                rightSection={
                  <Badge
                    size="xs"
                    variant="light"
                    color={report.gaps.length > 0 ? "orange" : "gray"}
                  >
                    {report.gaps.length}
                  </Badge>
                }
              >
                Trous réels & lignes coûteuses
              </Tabs.Tab>
              <Tabs.Tab
                value="pruning"
                leftSection={<IconScissors size={15} />}
                rightSection={
                  <Badge
                    size="xs"
                    variant="light"
                    color={report.pruning_candidates.length > 0 ? "grape" : "gray"}
                  >
                    {report.pruning_candidates.length}
                  </Badge>
                }
              >
                Élagage intelligent
              </Tabs.Tab>
            </Tabs.List>

            {/* Tab 1: Gaps & underperforming lines */}
            <Tabs.Panel value="gaps">
              <Stack gap="sm">
                <Group justify="space-between" align="center" wrap="wrap">
                  <SegmentedControl
                    size="xs"
                    value={gapFilter}
                    onChange={(val) => setGapFilter(val as GapKindFilter)}
                    data={[
                      { value: "all", label: `Tous (${gapCounts.all})` },
                      {
                        value: "uncovered_opponent_move",
                        label: `Coups non couverts (${gapCounts.uncovered})`,
                      },
                      {
                        value: "underperforming_line",
                        label: `Lignes coûteuses (${gapCounts.underperforming})`,
                      },
                    ]}
                  />
                  <Text size="xs" c="dimmed">
                    Triés par score de priorité (fréquence × gravité)
                  </Text>
                </Group>

                {filteredGaps.length === 0 ? (
                  <Paper withBorder p="lg" radius="md">
                    <Group gap="xs" justify="center">
                      <IconCheck size={16} />
                      <Text size="sm" c="dimmed">
                        {report.gaps.length === 0
                          ? "Aucun trou majeur ni ligne coûteuse détecté sur cet échantillon."
                          : "Aucun résultat pour ce filtre."}
                      </Text>
                    </Group>
                  </Paper>
                ) : (
                  <Stack gap="sm">
                    {filteredGaps.map((gap) => {
                      const kindMeta = getGapKindMeta(gap.gap_kind);
                      const isOpening = openingId === gap.id;
                      const isUncovered =
                        gap.gap_kind === "uncovered_opponent_move";

                      return (
                        <Paper key={gap.id} withBorder p="md" radius="md">
                          <Stack gap="xs">
                            {/* Header line */}
                            <Group justify="space-between" align="flex-start" wrap="wrap">
                              <Group gap="xs" wrap="wrap" align="center">
                                <Badge color={kindMeta.color} variant="filled" size="sm">
                                  {kindMeta.label}
                                </Badge>
                                {gap.opening_eco && (
                                  <Badge
                                    color="blue"
                                    variant="light"
                                    size="sm"
                                    ff="monospace"
                                  >
                                    {gap.opening_eco}
                                  </Badge>
                                )}
                                <Text fw={600} size="sm">
                                  {gap.opening_name || "Ouverture non classée"}
                                </Text>
                              </Group>

                              <Badge variant="outline" color="gray" size="xs">
                                Priorité {gap.priority_score.toFixed(0)}
                              </Badge>
                            </Group>

                            {/* SAN line + trigger move */}
                            <Group gap="xs" wrap="wrap" align="center">
                              {gap.line_san && (
                                <Code fz="xs">{gap.line_san}</Code>
                              )}
                              {gap.trigger_move_san && (
                                <Badge
                                  size="xs"
                                  variant="light"
                                  color={isUncovered ? "orange" : "red"}
                                  tt="none"
                                >
                                  {isUncovered
                                    ? `Réponse adverse : ${gap.trigger_move_san}`
                                    : `Coup fréquent : ${gap.trigger_move_san}`}
                                </Badge>
                              )}
                            </Group>

                            {/* Key metrics */}
                            <Group gap="md" wrap="wrap">
                              <Text size="xs">
                                <Text span c="dimmed">
                                  Parties perso :{" "}
                                </Text>
                                <Text span fw={600}>
                                  {gap.player_games}
                                </Text>
                              </Text>

                              <Text size="xs">
                                <Text span c="dimmed">
                                  Score perso :{" "}
                                </Text>
                                <Text
                                  span
                                  fw={600}
                                  c={
                                    gap.player_games > 0
                                      ? scoreColor(gap.player_score_pct)
                                      : "dimmed"
                                  }
                                >
                                  {gap.player_games > 0
                                    ? formatPercent(gap.player_score_pct, 1)
                                    : "—"}
                                </Text>
                              </Text>

                              <Text size="xs">
                                <Text span c="dimmed">
                                  Erreurs ouverture :{" "}
                                </Text>
                                <Text
                                  span
                                  fw={600}
                                  c={gap.opening_errors_count > 0 ? "red" : undefined}
                                >
                                  {gap.opening_errors_count}
                                </Text>
                              </Text>

                              {gap.explorer_play_rate_pct !== null && (
                                <Text size="xs">
                                  <Text span c="dimmed">
                                    Fréquence Lichess :{" "}
                                  </Text>
                                  <Text span fw={600}>
                                    {formatPercent(gap.explorer_play_rate_pct, 1)}
                                  </Text>
                                </Text>
                              )}

                              {gap.estimated_reach_pct !== null && (
                                <Text size="xs">
                                  <Text span c="dimmed">
                                    Portée estimée :{" "}
                                  </Text>
                                  <Text span fw={600}>
                                    {formatPercent(gap.estimated_reach_pct, 2)}
                                  </Text>
                                </Text>
                              )}
                            </Group>

                            {/* Recommended moves chips + action buttons */}
                            <Group
                              justify="space-between"
                              align="center"
                              wrap="wrap"
                              gap="xs"
                              mt={2}
                            >
                              <Group gap={6} wrap="wrap" align="center">
                                {gap.recommended_moves.length > 0 ? (
                                  <>
                                    <Text size="xs" c="dimmed">
                                      Coups recommandés :
                                    </Text>
                                    {gap.recommended_moves.map((move, idx) => {
                                      const playerWinPct = getExplorerMovePlayerWinPct(
                                        move,
                                        summary.player_color,
                                      );
                                      return (
                                        <Tooltip
                                          key={`${gap.id}-${move.uci}`}
                                          label={`${move.san} — ${move.total_games.toLocaleString()} parties (Blancs ${move.white_win_pct.toFixed(0)}% · Nul ${move.draw_pct.toFixed(0)}% · Noirs ${move.black_win_pct.toFixed(0)}%)`}
                                        >
                                          <Badge
                                            size="sm"
                                            variant="light"
                                            color={idx === 0 ? "teal" : "blue"}
                                            tt="none"
                                          >
                                            {move.san} · {Math.round(move.play_rate_pct)}% ·{" "}
                                            {Math.round(playerWinPct)}% V
                                          </Badge>
                                        </Tooltip>
                                      );
                                    })}
                                  </>
                                ) : (
                                  <Text size="xs" c="dimmed">
                                    Aucune suggestion Explorer disponible pour cette position.
                                  </Text>
                                )}
                              </Group>

                              <Group gap="xs" wrap="wrap">
                                <Button
                                  size="xs"
                                  variant="light"
                                  color="violet"
                                  leftSection={<IconSparkles size={14} />}
                                  onClick={() => handleOpenSheetForGap(gap)}
                                >
                                  Fiche d&apos;idées
                                </Button>
                                <Button
                                  size="xs"
                                  variant="default"
                                  leftSection={<IconExternalLink size={14} />}
                                  loading={isOpening}
                                  disabled={Boolean(openingId && !isOpening)}
                                  onClick={() => void handleOpenGapOnBoard(gap)}
                                >
                                  Ouvrir sur l&apos;échiquier
                                </Button>
                              </Group>
                            </Group>
                          </Stack>
                        </Paper>
                      );
                    })}
                  </Stack>
                )}
              </Stack>
            </Tabs.Panel>

            {/* Tab 2: Intelligent pruning */}
            <Tabs.Panel value="pruning">
              {!summary.repertoire_name ? (
                <Paper withBorder p="lg" radius="md">
                  <Stack align="center" gap="xs">
                    <IconScissors size={24} opacity={0.55} />
                    <Text size="sm" c="dimmed" ta="center" maw={520}>
                      Sélectionne un fichier de répertoire <Code fz="xs">.pgn</Code> pour
                      détecter les branches trop rares ou trop profondes à simplifier.
                    </Text>
                  </Stack>
                </Paper>
              ) : report.pruning_candidates.length === 0 ? (
                <Paper withBorder p="lg" radius="md">
                  <Group gap="xs" justify="center">
                    <IconCheck size={16} />
                    <Text size="sm" c="dimmed">
                      Répertoire déjà épuré : aucune branche trop rare ou trop profonde
                      détectée selon vos seuils actuels.
                    </Text>
                  </Group>
                </Paper>
              ) : (
                <Paper withBorder radius="md" p="xs">
                  <Table.ScrollContainer minWidth={720}>
                    <Table striped highlightOnHover verticalSpacing="xs">
                      <Table.Thead>
                        <Table.Tr>
                          <Table.Th>Raison</Table.Th>
                          <Table.Th>Branche</Table.Th>
                          <Table.Th>Profondeur</Table.Th>
                          <Table.Th>Portée estimée</Table.Th>
                          <Table.Th>Parties perso</Table.Th>
                          <Table.Th>Gain</Table.Th>
                          <Table.Th ta="right">Action</Table.Th>
                        </Table.Tr>
                      </Table.Thead>
                      <Table.Tbody>
                        {report.pruning_candidates.map((cand, idx) => {
                          const reasonMeta = getPruningReasonMeta(cand.reason);
                          const key = `pruning-${idx}`;
                          const isOpening = openingId === key;

                          return (
                            <Table.Tr key={`${cand.fen}-${idx}`}>
                              <Table.Td>
                                <Badge
                                  size="xs"
                                  variant="light"
                                  color={reasonMeta.color}
                                >
                                  {reasonMeta.label}
                                </Badge>
                              </Table.Td>
                              <Table.Td maw={340}>
                                <Code fz="xs">
                                  {cand.line_san || cand.fen}
                                </Code>
                              </Table.Td>
                              <Table.Td>
                                <Text size="xs">
                                  {formatPlyAsMoves(cand.depth_ply)}
                                </Text>
                              </Table.Td>
                              <Table.Td>
                                <Text size="xs" fw={500}>
                                  {formatPercent(cand.estimated_reach_pct, 2)}
                                </Text>
                              </Table.Td>
                              <Table.Td>
                                <Text size="xs">{cand.player_games}</Text>
                              </Table.Td>
                              <Table.Td>
                                <Badge size="xs" variant="light" color="teal">
                                  -{cand.subtree_nodes_saved}{" "}
                                  {cand.subtree_nodes_saved > 1 ? "nœuds" : "nœud"}
                                </Badge>
                              </Table.Td>
                              <Table.Td ta="right">
                                <Button
                                  size="xs"
                                  variant="default"
                                  leftSection={<IconExternalLink size={13} />}
                                  loading={isOpening}
                                  disabled={Boolean(openingId && !isOpening)}
                                  onClick={() =>
                                    void handleOpenPruningOnBoard(cand, idx)
                                  }
                                >
                                  Ouvrir sur l&apos;échiquier
                                </Button>
                              </Table.Td>
                            </Table.Tr>
                          );
                        })}
                      </Table.Tbody>
                    </Table>
                  </Table.ScrollContainer>
                </Paper>
              )}
            </Tabs.Panel>
          </Tabs>
        </Stack>
      )}

      {/* Strategy Idea Sheet Drawer */}
      <CoachRepertoireSheetDrawer
        opened={sheetTarget !== null}
        onClose={() => setSheetTarget(null)}
        target={sheetTarget}
        playerName={trimmedPlayer}
      />
    </Stack>
  );
}
