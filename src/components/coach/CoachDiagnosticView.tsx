import {
  Alert,
  Badge,
  Button,
  Card,
  Divider,
  Group,
  Paper,
  Progress,
  SegmentedControl,
  Select,
  SimpleGrid,
  Skeleton,
  Stack,
  Table,
  Text,
  ThemeIcon,
  Title,
} from "@mantine/core";
import {
  IconArrowRight,
  IconBrain,
  IconCards,
  IconClock,
  IconFlame,
  IconInfoCircle,
  IconTargetArrow,
} from "@tabler/icons-react";
import { useMemo } from "react";
import type { CoachDiagnosticReport, TrainingPriority } from "@/bindings";
import type { SuccessDatabaseInfo } from "@/utils/db";
import {
  formatMoveTimeSeconds,
  formatSourceDbName,
  getCategoryMeta,
  getPhaseMeta,
  getTagMeta,
} from "./coachUtils";

export interface DiagnosticFiltersState {
  sourceDb: string | null;
  timeClass: string | null;
  playerColor: string | null;
  lastNGames: number | null;
}

export interface MomentDrilldownFilter {
  tag?: string | null;
  phase?: string | null;
  severity?: string | null;
  openingEco?: string | null;
  momentIds?: string[] | null;
  label?: string;
}

interface CoachDiagnosticViewProps {
  playerName: string;
  databases: SuccessDatabaseInfo[];
  filters: DiagnosticFiltersState;
  onFiltersChange: (next: DiagnosticFiltersState) => void;
  report: CoachDiagnosticReport | null;
  loading: boolean;
  error: string | null;
  onInspectMoments: (drilldown: MomentDrilldownFilter) => void;
  onTrainSrsTag?: (tag: string | null) => void;
}

function KpiCard({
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
    <Paper withBorder p="md" radius="md">
      <Stack gap={4}>
        <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
          {label}
        </Text>
        <Text size="xl" fw={700} c={accent}>
          {value}
        </Text>
        {subtitle && (
          <Text size="xs" c="dimmed">
            {subtitle}
          </Text>
        )}
      </Stack>
    </Paper>
  );
}

export function CoachDiagnosticView({
  playerName,
  databases,
  filters,
  onFiltersChange,
  report,
  loading,
  error,
  onInspectMoments,
  onTrainSrsTag,
}: CoachDiagnosticViewProps) {
  const dbOptions = useMemo(
    () => [
      { value: "", label: "Toutes les bases" },
      ...databases.map((db) => ({
        value: db.file,
        label: db.title || formatSourceDbName(db.file),
      })),
    ],
    [databases],
  );

  const handleInspectPriority = (priority: TrainingPriority) => {
    if (priority.sample_moment_ids.length > 0) {
      onInspectMoments({
        momentIds: priority.sample_moment_ids,
        label: priority.title,
      });
      return;
    }
    if (priority.code.startsWith("phase_")) {
      const phase = priority.code.replace("phase_", "");
      onInspectMoments({ phase, label: priority.title });
      return;
    }
    onInspectMoments({ label: priority.title });
  };

  const maxBandLoss = useMemo(() => {
    if (!report) return 1;
    return Math.max(1, ...report.move_bands.map((b) => b.total_win_chance_loss));
  }, [report]);

  const overview = report?.overview;
  const totalWdl = overview ? overview.wins + overview.draws + overview.losses : 0;
  const winPct = totalWdl > 0 && overview ? (overview.wins / totalWdl) * 100 : 0;
  const drawPct = totalWdl > 0 && overview ? (overview.draws / totalWdl) * 100 : 0;
  const lossPct = totalWdl > 0 && overview ? (overview.losses / totalWdl) * 100 : 0;

  return (
    <Stack gap="lg">
      {/* Filter bar */}
      <Paper withBorder p="sm" radius="md">
        <SimpleGrid
          cols={{ base: 1, sm: 2, lg: 4 }}
          spacing="sm"
          style={{ alignItems: "end" }}
        >
          <Select
            label="Base source"
            data={dbOptions}
            value={filters.sourceDb ?? ""}
            onChange={(val) =>
              onFiltersChange({ ...filters, sourceDb: val ? val : null })
            }
            size="xs"
          />

          <Select
            label="Cadence"
            size="xs"
            value={filters.timeClass ?? ""}
            onChange={(val) =>
              onFiltersChange({ ...filters, timeClass: val ? val : null })
            }
            data={[
              { value: "", label: "Toutes" },
              { value: "bullet", label: "Bullet" },
              { value: "blitz", label: "Blitz" },
              { value: "rapid", label: "Rapide" },
              { value: "classical", label: "Classique" },
            ]}
          />

          <Stack gap={4}>
            <Text size="xs" fw={500}>
              Couleur
            </Text>
            <SegmentedControl
              size="xs"
              value={filters.playerColor ?? ""}
              onChange={(val) =>
                onFiltersChange({ ...filters, playerColor: val ? val : null })
              }
              data={[
                { value: "", label: "Toutes" },
                { value: "white", label: "Blancs" },
                { value: "black", label: "Noirs" },
              ]}
            />
          </Stack>

          <Select
            label="Fenêtre d'analyse"
            size="xs"
            value={filters.lastNGames ? String(filters.lastNGames) : ""}
            onChange={(val) =>
              onFiltersChange({
                ...filters,
                lastNGames: val ? Number(val) : null,
              })
            }
            data={[
              { value: "", label: "Toutes les parties" },
              { value: "20", label: "20 dernières parties" },
              { value: "50", label: "50 dernières parties" },
              { value: "100", label: "100 dernières parties" },
            ]}
          />
        </SimpleGrid>
      </Paper>

      {error && (
        <Alert color="red" title="Impossible de charger le diagnostic">
          <Text size="sm">{error}</Text>
        </Alert>
      )}

      {!playerName.trim() ? (
        <Alert color="blue" icon={<IconInfoCircle size={16} />} title="Sélectionnez un joueur">
          <Text size="sm">
            Indiquez un nom de joueur dans le panneau d&apos;analyse ci-dessus pour afficher son
            diagnostic multi-parties.
          </Text>
        </Alert>
      ) : loading && !report ? (
        <Stack gap="md">
          <SimpleGrid cols={{ base: 1, md: 3 }}>
            <Skeleton height={130} radius="md" />
            <Skeleton height={130} radius="md" />
            <Skeleton height={130} radius="md" />
          </SimpleGrid>
          <SimpleGrid cols={{ base: 2, md: 3, lg: 6 }}>
            <Skeleton height={90} radius="md" />
            <Skeleton height={90} radius="md" />
            <Skeleton height={90} radius="md" />
            <Skeleton height={90} radius="md" />
            <Skeleton height={90} radius="md" />
            <Skeleton height={90} radius="md" />
          </SimpleGrid>
        </Stack>
      ) : !report || report.overview.games_analyzed === 0 ? (
        <Alert
          color="blue"
          icon={<IconInfoCircle size={16} />}
          title="Aucune partie analysée pour ces filtres"
        >
          <Text size="sm">
            Lancez une analyse batch pour « {playerName} » ou élargissez vos filtres (base,
            cadence, couleur) afin de générer votre diagnostic.
          </Text>
        </Alert>
      ) : (
        <>
          {/* Section 1 — Top 3 Training Priorities */}
          <Stack gap="xs">
            <Group gap="xs">
              <ThemeIcon variant="light" color="red" size="sm">
                <IconTargetArrow size={14} />
              </ThemeIcon>
              <Title order={4}>Top 3 Priorités d&apos;entraînement</Title>
            </Group>

            {report.priorities.length === 0 ? (
              <Paper withBorder p="md" radius="md">
                <Text size="sm" c="dimmed">
                  Aucun biais majeur détecté sur cet échantillon.
                </Text>
              </Paper>
            ) : (
              <SimpleGrid cols={{ base: 1, md: 3 }} spacing="md">
                {report.priorities.map((priority, idx) => {
                  const cat = getCategoryMeta(priority.category);
                  return (
                    <Card key={priority.code} withBorder radius="md" p="md">
                      <Stack justify="space-between" h="100%" gap="sm">
                        <Stack gap="xs">
                          <Group justify="space-between" align="center">
                            <Badge variant="filled" color={cat.color} size="sm">
                              #{idx + 1} · {cat.label}
                            </Badge>
                            <Text size="xs" c="dimmed">
                              Impact {priority.impact_score.toFixed(1)}
                            </Text>
                          </Group>
                          <Text fw={600} size="sm">
                            {priority.title}
                          </Text>
                          <Text size="xs" c="dimmed">
                            {priority.evidence}
                          </Text>
                        </Stack>

                        <Group gap="xs" wrap="wrap">
                          <Button
                            variant="light"
                            color={cat.color}
                            size="xs"
                            style={{ flex: 1 }}
                            rightSection={<IconArrowRight size={14} />}
                            onClick={() => handleInspectPriority(priority)}
                          >
                            Inspecter les exemples
                            {priority.sample_moment_ids.length > 0
                              ? ` (${priority.sample_moment_ids.length})`
                              : ""}
                          </Button>
                          {onTrainSrsTag && (
                            <Button
                              variant="subtle"
                              color="teal"
                              size="xs"
                              leftSection={<IconCards size={14} />}
                              onClick={() => {
                                const isDirectTag =
                                  !priority.code.startsWith("tilt_") &&
                                  !priority.code.startsWith("opening_") &&
                                  !priority.code.startsWith("phase_");
                                onTrainSrsTag(isDirectTag ? priority.code : null);
                              }}
                            >
                              Réviser en SRS
                            </Button>
                          )}
                        </Group>
                      </Stack>
                    </Card>
                  );
                })}
              </SimpleGrid>
            )}
          </Stack>

          {/* Section 2 — Overview KPIs */}
          <Stack gap="xs">
            <Title order={4}>Vue d&apos;ensemble</Title>
            <SimpleGrid cols={{ base: 2, sm: 3, lg: 6 }} spacing="sm">
              <KpiCard
                label="Parties analysées"
                value={String(report.overview.games_analyzed)}
                subtitle={`${report.overview.total_critical_moments} moments critiques`}
              />

              <Paper withBorder p="md" radius="md">
                <Stack gap={6}>
                  <Text size="xs" c="dimmed" tt="uppercase" fw={600}>
                    Ratio V / N / D
                  </Text>
                  <Text size="lg" fw={700}>
                    {report.overview.wins} / {report.overview.draws} / {report.overview.losses}
                  </Text>
                  <Progress.Root size="sm">
                    <Progress.Section value={winPct} color="teal" />
                    <Progress.Section value={drawPct} color="gray" />
                    <Progress.Section value={lossPct} color="red" />
                  </Progress.Root>
                </Stack>
              </Paper>

              <KpiCard
                label="Précision moyenne"
                value={`${report.overview.avg_accuracy.toFixed(1)}%`}
                subtitle="Moyenne harmonique"
                accent={report.overview.avg_accuracy >= 80 ? "teal" : undefined}
              />

              <KpiCard
                label="ACPL moyen"
                value={`${report.overview.avg_acpl.toFixed(1)}`}
                subtitle="Centipions perdus / coup"
              />

              <KpiCard
                label="Gaffes / partie"
                value={report.overview.blunders_per_game.toFixed(2)}
                subtitle={`${report.overview.mistakes_per_game.toFixed(2)} err. · ${report.overview.inaccuracies_per_game.toFixed(2)} imp.`}
                accent={report.overview.blunders_per_game >= 2 ? "red" : undefined}
              />

              <KpiCard
                label="Couverture horloge"
                value={`${report.overview.clock_coverage_pct.toFixed(0)}%`}
                subtitle="Moments avec [%clk]"
              />
            </SimpleGrid>
          </Stack>

          {/* Section 3 — Phases & Move Bands */}
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Group justify="space-between">
                  <Title order={5}>Répartition par phase</Title>
                  <Text size="xs" c="dimmed">
                    Cliquez une phase pour filtrer
                  </Text>
                </Group>
                <Stack gap="sm">
                  {report.phase_breakdown.map((phase) => {
                    const meta = getPhaseMeta(phase.phase);
                    return (
                      <Paper
                        key={phase.phase}
                        withBorder
                        p="xs"
                        radius="sm"
                        style={{ cursor: phase.moments_count > 0 ? "pointer" : "default" }}
                        onClick={() => {
                          if (phase.moments_count > 0) {
                            onInspectMoments({ phase: phase.phase, label: meta.label });
                          }
                        }}
                      >
                        <Stack gap={6}>
                          <Group justify="space-between" wrap="wrap">
                            <Group gap="xs">
                              <Badge color={meta.color} variant="light" size="sm">
                                {meta.label}
                              </Badge>
                              <Text size="xs" c="dimmed">
                                {phase.moments_count} moments ({phase.blunders} gaffes,{" "}
                                {phase.mistakes} err., {phase.inaccuracies} imp.
                                {phase.missed_wins > 0
                                  ? `, ${phase.missed_wins} gains manqués`
                                  : ""}
                                )
                              </Text>
                            </Group>
                            <Text size="xs" fw={600}>
                              {phase.share_of_total_loss_pct.toFixed(1)}% perte WC (moy.{" "}
                              {phase.avg_win_chance_loss.toFixed(1)}%)
                            </Text>
                          </Group>
                          <Progress
                            value={Math.min(100, phase.share_of_total_loss_pct)}
                            color={meta.color}
                            size="sm"
                          />
                        </Stack>
                      </Paper>
                    );
                  })}
                </Stack>
              </Stack>
            </Paper>

            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Title order={5}>Pertes par bande de coups</Title>
                <Stack gap="xs">
                  {report.move_bands.map((band) => {
                    const pct = (band.total_win_chance_loss / maxBandLoss) * 100;
                    return (
                      <Stack key={band.band} gap={4}>
                        <Group justify="space-between">
                          <Group gap="xs">
                            <Text size="xs" fw={600} w={52}>
                              Coups {band.band}
                            </Text>
                            <Text size="xs" c="dimmed">
                              {band.moments_count} moments · {band.blunders} gaffes
                            </Text>
                          </Group>
                          <Text size="xs" fw={500}>
                            -{band.total_win_chance_loss.toFixed(1)} WC (moy.{" "}
                            {band.avg_win_chance_loss.toFixed(1)}%)
                          </Text>
                        </Group>
                        <Progress
                          value={Math.min(100, pct)}
                          color={band.blunders > 0 ? "orange" : "blue"}
                          size="sm"
                        />
                      </Stack>
                    );
                  })}
                </Stack>
              </Stack>
            </Paper>
          </SimpleGrid>

          {/* Section 4 — Tag Patterns */}
          <Paper withBorder p="md" radius="md">
            <Stack gap="sm">
              <Group justify="space-between" wrap="wrap">
                <Title order={5}>Patterns d&apos;erreurs détectés</Title>
                <Text size="xs" c="dimmed">
                  Cliquez un pattern pour ouvrir les moments correspondants
                </Text>
              </Group>

              {report.tag_patterns.length === 0 ? (
                <Text size="sm" c="dimmed">
                  Aucun pattern spécifique classifié sur les moments actuels.
                </Text>
              ) : (
                <Table highlightOnHover striped withTableBorder>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Pattern</Table.Th>
                      <Table.Th ta="right">Occurrences</Table.Th>
                      <Table.Th ta="right">Part des moments</Table.Th>
                      <Table.Th ta="right">Perte moy. WC</Table.Th>
                      <Table.Th ta="right">Perte cumulée WC</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {report.tag_patterns.map((pattern) => {
                      const meta = getTagMeta(pattern.tag);
                      return (
                        <Table.Tr
                          key={pattern.tag}
                          style={{ cursor: "pointer" }}
                          onClick={() =>
                            onInspectMoments({
                              tag: pattern.tag,
                              label: meta.label,
                            })
                          }
                        >
                          <Table.Td>
                            <Badge color={meta.color} variant="light">
                              {meta.label}
                            </Badge>
                          </Table.Td>
                          <Table.Td ta="right" fw={600}>
                            {pattern.count}
                          </Table.Td>
                          <Table.Td ta="right">{pattern.pct_of_moments.toFixed(1)}%</Table.Td>
                          <Table.Td ta="right">
                            -{pattern.avg_win_chance_loss.toFixed(1)}%
                          </Table.Td>
                          <Table.Td ta="right" fw={600}>
                            -{pattern.total_win_chance_loss.toFixed(1)}
                          </Table.Td>
                        </Table.Tr>
                      );
                    })}
                  </Table.Tbody>
                </Table>
              )}
            </Stack>
          </Paper>

          {/* Section 5 — Psychology (Tilt) & Time Management */}
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Group gap="xs">
                  <ThemeIcon variant="light" color="violet" size="sm">
                    <IconFlame size={14} />
                  </ThemeIcon>
                  <Title order={5}>Psychologie & Tilt</Title>
                </Group>

                <Stack gap={6}>
                  <Group justify="space-between">
                    <Text size="sm" fw={500}>
                      Cascade intra-partie (≤ 3 coups après une erreur)
                    </Text>
                    <Badge
                      color={report.tilt.cascade_rate_pct >= 25 ? "red" : "teal"}
                      variant="light"
                    >
                      {report.tilt.cascade_rate_pct.toFixed(1)}%
                    </Badge>
                  </Group>
                  <Text size="xs" c="dimmed">
                    {report.tilt.cascade_error_count} erreur
                    {report.tilt.cascade_error_count > 1 ? "s" : ""} suivie
                    {report.tilt.cascade_error_count > 1 ? "s" : ""} d&apos;une autre erreur sur{" "}
                    {report.tilt.eligible_error_count} erreur
                    {report.tilt.eligible_error_count > 1 ? "s" : ""} majeure
                    {report.tilt.eligible_error_count > 1 ? "s" : ""}.
                  </Text>
                </Stack>

                <Divider />

                <Stack gap="xs">
                  <Group justify="space-between">
                    <Text size="sm" fw={500}>
                      Enchaînement après défaite (&lt; 30 min)
                    </Text>
                    {report.tilt.accuracy_delta_after_loss !== null ? (
                      <Badge
                        color={report.tilt.accuracy_delta_after_loss <= -3 ? "red" : "teal"}
                        variant="filled"
                      >
                        {report.tilt.accuracy_delta_after_loss > 0 ? "+" : ""}
                        {report.tilt.accuracy_delta_after_loss.toFixed(1)} pts précision
                      </Badge>
                    ) : (
                      <Badge color="gray" variant="light">
                        Échantillon insuffisant (&lt; 3 parties)
                      </Badge>
                    )}
                  </Group>

                  <SimpleGrid cols={2} spacing="xs">
                    <Paper withBorder p="xs" radius="sm">
                      <Stack gap={2}>
                        <Text size="xs" c="dimmed" fw={600}>
                          Après défaite ({report.tilt.after_loss_games} parties)
                        </Text>
                        <Text size="sm" fw={600}>
                          Précision : {report.tilt.after_loss_avg_accuracy.toFixed(1)}%
                        </Text>
                        <Text size="xs" c="dimmed">
                          {report.tilt.after_loss_blunders_per_game.toFixed(2)} gaffes/partie ·{" "}
                          {report.tilt.after_loss_win_rate_pct.toFixed(0)}% victoires
                        </Text>
                      </Stack>
                    </Paper>

                    <Paper withBorder p="xs" radius="sm">
                      <Stack gap={2}>
                        <Text size="xs" c="dimmed" fw={600}>
                          Baseline ({report.tilt.baseline_games} parties)
                        </Text>
                        <Text size="sm" fw={600}>
                          Précision : {report.tilt.baseline_avg_accuracy.toFixed(1)}%
                        </Text>
                        <Text size="xs" c="dimmed">
                          {report.tilt.baseline_blunders_per_game.toFixed(2)} gaffes/partie ·{" "}
                          {report.tilt.baseline_win_rate_pct.toFixed(0)}% victoires
                        </Text>
                      </Stack>
                    </Paper>
                  </SimpleGrid>
                </Stack>
              </Stack>
            </Paper>

            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Group gap="xs">
                  <ThemeIcon variant="light" color="pink" size="sm">
                    <IconClock size={14} />
                  </ThemeIcon>
                  <Title order={5}>Gestion du temps</Title>
                </Group>

                {report.time_management.moments_with_clock === 0 ? (
                  <Alert color="gray" icon={<IconBrain size={16} />}>
                    <Text size="sm">
                      Aucune donnée d&apos;horloge <code>[%clk]</code> sur les parties filtrées.
                    </Text>
                  </Alert>
                ) : (
                  <Stack gap="sm">
                    <SimpleGrid cols={2} spacing="xs">
                      <Paper
                        withBorder
                        p="xs"
                        radius="sm"
                        style={{
                          cursor:
                            report.time_management.time_trouble_moments > 0
                              ? "pointer"
                              : "default",
                        }}
                        onClick={() => {
                          if (report.time_management.time_trouble_moments > 0) {
                            onInspectMoments({ tag: "time_trouble", label: "Zeitnot" });
                          }
                        }}
                      >
                        <Text size="xs" c="dimmed">
                          Erreurs en zeitnot
                        </Text>
                        <Text size="lg" fw={700} c="pink">
                          {report.time_management.time_trouble_share_pct.toFixed(1)}%
                        </Text>
                        <Text size="xs" c="dimmed">
                          {report.time_management.time_trouble_moments} moments · moy. -
                          {report.time_management.time_trouble_avg_loss.toFixed(1)}% WC
                        </Text>
                      </Paper>

                      <Paper
                        withBorder
                        p="xs"
                        radius="sm"
                        style={{
                          cursor:
                            report.time_management.impulsive_moments > 0 ? "pointer" : "default",
                        }}
                        onClick={() => {
                          if (report.time_management.impulsive_moments > 0) {
                            onInspectMoments({
                              tag: "impulsive_move",
                              label: "Coups impulsifs",
                            });
                          }
                        }}
                      >
                        <Text size="xs" c="dimmed">
                          Coups impulsifs (hors zeitnot)
                        </Text>
                        <Text size="lg" fw={700} c="violet">
                          {report.time_management.impulsive_share_pct.toFixed(1)}%
                        </Text>
                        <Text size="xs" c="dimmed">
                          {report.time_management.impulsive_moments} moments · moy. -
                          {report.time_management.impulsive_avg_loss.toFixed(1)}% WC
                        </Text>
                      </Paper>
                    </SimpleGrid>

                    <Group justify="space-between">
                      <Text size="xs" c="dimmed">
                        Erreurs après sur-réflexion :{" "}
                        <Text span fw={600}>
                          {report.time_management.overthinking_moments}
                        </Text>
                      </Text>
                      <Text size="xs" c="dimmed">
                        Temps moyen sur erreur :{" "}
                        <Text span fw={600}>
                          {formatMoveTimeSeconds(
                            report.time_management.avg_move_time_on_errors_sec,
                          )}
                        </Text>
                      </Text>
                    </Group>
                  </Stack>
                )}
              </Stack>
            </Paper>
          </SimpleGrid>

          {/* Section 6 — Opening Leaks & Endgame Breakdown */}
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="md">
            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Group justify="space-between" wrap="wrap">
                  <Title order={5}>Ouvertures coûteuses</Title>
                  <Text size="xs" c="dimmed">
                    Cliquez une ligne pour filtrer par ECO
                  </Text>
                </Group>

                {report.opening_leaks.length === 0 ? (
                  <Text size="sm" c="dimmed">
                    Aucune ouverture renseignée avec suffisamment de parties.
                  </Text>
                ) : (
                  <Table highlightOnHover striped withTableBorder>
                    <Table.Thead>
                      <Table.Tr>
                        <Table.Th>Couleur</Table.Th>
                        <Table.Th>ECO</Table.Th>
                        <Table.Th>Ouverture</Table.Th>
                        <Table.Th ta="right">V/N/D</Table.Th>
                        <Table.Th ta="right">Préc.</Table.Th>
                        <Table.Th ta="right">Err. ouv.</Table.Th>
                        <Table.Th ta="right">Perte WC</Table.Th>
                      </Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {report.opening_leaks.map((leak) => (
                        <Table.Tr
                          key={`${leak.player_color}-${leak.opening_eco}-${leak.opening_name}`}
                          style={{ cursor: "pointer" }}
                          onClick={() =>
                            onInspectMoments({
                              openingEco: leak.opening_eco,
                              label: `${leak.opening_eco} ${leak.opening_name}`,
                            })
                          }
                        >
                          <Table.Td>
                            <Badge
                              size="xs"
                              variant="outline"
                              color={leak.player_color === "white" ? "gray" : "dark"}
                            >
                              {leak.player_color === "white" ? "Blancs" : "Noirs"}
                            </Badge>
                          </Table.Td>
                          <Table.Td fw={600}>{leak.opening_eco}</Table.Td>
                          <Table.Td>
                            <Text size="xs" lineClamp={1} title={leak.opening_name}>
                              {leak.opening_name}
                            </Text>
                          </Table.Td>
                          <Table.Td ta="right" fz="xs">
                            {leak.wins}/{leak.draws}/{leak.losses}
                          </Table.Td>
                          <Table.Td ta="right" fz="xs">
                            {leak.avg_accuracy.toFixed(1)}%
                          </Table.Td>
                          <Table.Td ta="right" fz="xs">
                            {leak.opening_phase_errors}
                          </Table.Td>
                          <Table.Td ta="right" fw={600} fz="xs">
                            -{leak.opening_total_loss.toFixed(1)}
                          </Table.Td>
                        </Table.Tr>
                      ))}
                    </Table.Tbody>
                  </Table>
                )}
              </Stack>
            </Paper>

            <Paper withBorder p="md" radius="md">
              <Stack gap="sm">
                <Group justify="space-between" wrap="wrap">
                  <Title order={5}>Finales par sous-type</Title>
                  <Text size="xs" c="dimmed">
                    Cliquez un type de finale pour filtrer
                  </Text>
                </Group>

                {report.endgame_breakdown.length === 0 ? (
                  <Text size="sm" c="dimmed">
                    Aucun moment critique en finale sur cet échantillon.
                  </Text>
                ) : (
                  <Table highlightOnHover striped withTableBorder>
                    <Table.Thead>
                      <Table.Tr>
                        <Table.Th>Type de finale</Table.Th>
                        <Table.Th ta="right">Moments</Table.Th>
                        <Table.Th ta="right">Gaffes</Table.Th>
                        <Table.Th ta="right">Perte moy.</Table.Th>
                        <Table.Th ta="right">Perte tot.</Table.Th>
                      </Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {report.endgame_breakdown.map((eg) => {
                        const meta = getTagMeta(eg.endgame_type);
                        return (
                          <Table.Tr
                            key={eg.endgame_type}
                            style={{ cursor: "pointer" }}
                            onClick={() =>
                              onInspectMoments({
                                tag: eg.endgame_type,
                                label: meta.label,
                              })
                            }
                          >
                            <Table.Td>
                              <Badge color={meta.color} variant="light" size="sm">
                                {meta.label}
                              </Badge>
                            </Table.Td>
                            <Table.Td ta="right" fw={600}>
                              {eg.moments_count}
                            </Table.Td>
                            <Table.Td ta="right">{eg.blunders}</Table.Td>
                            <Table.Td ta="right">
                              -{eg.avg_win_chance_loss.toFixed(1)}%
                            </Table.Td>
                            <Table.Td ta="right" fw={600}>
                              -{eg.total_win_chance_loss.toFixed(1)}
                            </Table.Td>
                          </Table.Tr>
                        );
                      })}
                    </Table.Tbody>
                  </Table>
                )}
              </Stack>
            </Paper>
          </SimpleGrid>
        </>
      )}
    </Stack>
  );
}
