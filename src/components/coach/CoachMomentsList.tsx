import {
  ActionIcon,
  Alert,
  Badge,
  Button,
  Group,
  Paper,
  Select,
  Skeleton,
  Stack,
  Text,
} from "@mantine/core";
import {
  IconArrowRight,
  IconBulb,
  IconChess,
  IconChevronLeft,
  IconChevronRight,
  IconClock,
  IconInfoCircle,
  IconX,
} from "@tabler/icons-react";
import { useNavigate } from "@tanstack/react-router";
import { useAtom, useSetAtom, useStore } from "jotai";
import { useState } from "react";
import useSWR from "swr";
import { commands, type CriticalMomentItem } from "@/bindings";
import { activeTabAtom, tabFamily, tabsAtom } from "@/state/atoms";
import { unwrap } from "@/utils/unwrap";
import { coachTabMomentsAtom } from "./coachBoardContext";
import {
  formatClockSeconds,
  formatCoachDate,
  formatCoachScoreCp,
  formatMoveNumber,
  formatMoveTimeSeconds,
  getPhaseMeta,
  getResultMeta,
  getSeverityMeta,
  getTagMeta,
  openCriticalMomentInBoardTab,
} from "./coachUtils";

const PAGE_SIZE = 20;

export interface MomentsFilterState {
  tag: string | null;
  phase: string | null;
  severity: string | null;
  openingEco: string | null;
  momentIds: string[] | null;
  momentIdsLabel: string | null;
  sortBy: "loss_desc" | "recent";
}

export const DEFAULT_MOMENTS_FILTER: MomentsFilterState = {
  tag: null,
  phase: null,
  severity: null,
  openingEco: null,
  momentIds: null,
  momentIdsLabel: null,
  sortBy: "loss_desc",
};

interface CoachMomentsListProps {
  playerName: string;
  sourceDb: string | null;
  filter: MomentsFilterState;
  onFilterChange: (next: MomentsFilterState) => void;
  refreshNonce: number;
}

export function CoachMomentsList({
  playerName,
  sourceDb,
  filter,
  onFilterChange,
  refreshNonce,
}: CoachMomentsListProps) {
  const navigate = useNavigate();
  const [, setTabs] = useAtom(tabsAtom);
  const setActiveTab = useSetAtom(activeTabAtom);
  const setCoachTabMoments = useSetAtom(coachTabMomentsAtom);
  const jotaiStore = useStore();

  const trimmedPlayer = playerName.trim();
  const filterKey = JSON.stringify([
    trimmedPlayer,
    sourceDb,
    filter.tag,
    filter.phase,
    filter.severity,
    filter.openingEco,
    filter.momentIds,
    filter.sortBy,
  ]);
  const [pageState, setPageState] = useState<{ key: string; page: number }>({
    key: filterKey,
    page: 0,
  });
  const page = pageState.key === filterKey ? pageState.page : 0;

  const [openingAction, setOpeningAction] = useState<{
    id: string;
    mode: "explain" | "socratic";
  } | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);

  const {
    data: rawRows,
    error: fetchError,
    isLoading: loading,
  } = useSWR(
    trimmedPlayer ? ["coach-moments", filterKey, page, refreshNonce] : null,
    async () =>
      unwrap(
        await commands.coachListCriticalMoments({
          player_name: trimmedPlayer,
          source_db: sourceDb,
          tag: filter.tag,
          phase: filter.phase,
          severity: filter.severity,
          opening_eco: filter.openingEco,
          moment_ids: filter.momentIds,
          sort_by: filter.sortBy,
          limit: PAGE_SIZE + 1,
          offset: page * PAGE_SIZE,
        }),
      ),
  );

  const hasNextPage = (rawRows?.length ?? 0) > PAGE_SIZE;
  const items = rawRows ? rawRows.slice(0, PAGE_SIZE) : [];
  const error =
    openError ??
    (fetchError ? (fetchError instanceof Error ? fetchError.message : String(fetchError)) : null);

  const hasActiveFilters = Boolean(
    filter.tag ||
      filter.phase ||
      filter.severity ||
      filter.openingEco ||
      (filter.momentIds && filter.momentIds.length > 0),
  );

  const handleOpenBoard = async (
    moment: CriticalMomentItem,
    mode: "explain" | "socratic",
  ) => {
    setOpeningAction({ id: moment.id, mode });
    setOpenError(null);
    try {
      await openCriticalMomentInBoardTab({
        moment,
        mode,
        setTabs,
        setActiveTab,
        onLinkTab: (tabId, link) => {
          setCoachTabMoments((prev) => ({
            ...prev,
            [tabId]: link,
          }));
        },
        onSelectCoachPanel: (tabId) => {
          jotaiStore.set(tabFamily(tabId), "coach");
        },
        navigateToBoard: () => navigate({ to: "/" }),
      });
    } catch (err) {
      setOpenError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpeningAction(null);
    }
  };

  return (
    <Stack gap="md">
      {/* Quick selectors & active filter pills */}
      <Paper withBorder p="sm" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" align="end" wrap="wrap" gap="sm">
            <Group gap="sm" wrap="wrap">
              <Select
                label="Sévérité"
                size="xs"
                w={150}
                value={filter.severity ?? ""}
                onChange={(val) =>
                  onFilterChange({ ...filter, severity: val ? val : null })
                }
                data={[
                  { value: "", label: "Toutes" },
                  { value: "blunder", label: "Gaffe" },
                  { value: "missed_win", label: "Gain manqué" },
                  { value: "mistake", label: "Erreur" },
                  { value: "inaccuracy", label: "Imprécision" },
                ]}
              />

              <Select
                label="Phase"
                size="xs"
                w={150}
                value={filter.phase ?? ""}
                onChange={(val) =>
                  onFilterChange({ ...filter, phase: val ? val : null })
                }
                data={[
                  { value: "", label: "Toutes" },
                  { value: "opening", label: "Ouverture" },
                  { value: "middlegame", label: "Milieu de jeu" },
                  { value: "endgame", label: "Finale" },
                ]}
              />

              <Select
                label="Tri"
                size="xs"
                w={160}
                value={filter.sortBy}
                onChange={(val) =>
                  onFilterChange({
                    ...filter,
                    sortBy: val === "recent" ? "recent" : "loss_desc",
                  })
                }
                data={[
                  { value: "loss_desc", label: "Plus coûteux" },
                  { value: "recent", label: "Plus récents" },
                ]}
              />
            </Group>

            {hasActiveFilters && (
              <Button
                variant="subtle"
                size="xs"
                color="gray"
                onClick={() => onFilterChange(DEFAULT_MOMENTS_FILTER)}
              >
                Effacer tous les filtres
              </Button>
            )}
          </Group>

          {hasActiveFilters && (
            <Group gap="xs" wrap="wrap">
              {filter.tag && (
                <Badge
                  variant="light"
                  color={getTagMeta(filter.tag).color}
                  rightSection={
                    <ActionIcon
                      size="xs"
                      variant="transparent"
                      color="inherit"
                      onClick={() => onFilterChange({ ...filter, tag: null })}
                      aria-label="Retirer le filtre tag"
                    >
                      <IconX size={12} />
                    </ActionIcon>
                  }
                >
                  Tag : {getTagMeta(filter.tag).label}
                </Badge>
              )}

              {filter.phase && (
                <Badge
                  variant="light"
                  color={getPhaseMeta(filter.phase).color}
                  rightSection={
                    <ActionIcon
                      size="xs"
                      variant="transparent"
                      color="inherit"
                      onClick={() => onFilterChange({ ...filter, phase: null })}
                      aria-label="Retirer le filtre phase"
                    >
                      <IconX size={12} />
                    </ActionIcon>
                  }
                >
                  Phase : {getPhaseMeta(filter.phase).label}
                </Badge>
              )}

              {filter.severity && (
                <Badge
                  variant="light"
                  color={getSeverityMeta(filter.severity).color}
                  rightSection={
                    <ActionIcon
                      size="xs"
                      variant="transparent"
                      color="inherit"
                      onClick={() => onFilterChange({ ...filter, severity: null })}
                      aria-label="Retirer le filtre sévérité"
                    >
                      <IconX size={12} />
                    </ActionIcon>
                  }
                >
                  Sévérité : {getSeverityMeta(filter.severity).label}
                </Badge>
              )}

              {filter.openingEco && (
                <Badge
                  variant="light"
                  color="blue"
                  rightSection={
                    <ActionIcon
                      size="xs"
                      variant="transparent"
                      color="inherit"
                      onClick={() => onFilterChange({ ...filter, openingEco: null })}
                      aria-label="Retirer le filtre ouverture"
                    >
                      <IconX size={12} />
                    </ActionIcon>
                  }
                >
                  ECO : {filter.openingEco}
                </Badge>
              )}

              {filter.momentIds && filter.momentIds.length > 0 && (
                <Badge
                  variant="filled"
                  color="blue"
                  rightSection={
                    <ActionIcon
                      size="xs"
                      variant="transparent"
                      color="white"
                      onClick={() =>
                        onFilterChange({
                          ...filter,
                          momentIds: null,
                          momentIdsLabel: null,
                        })
                      }
                      aria-label="Retirer la sélection d'exemples"
                    >
                      <IconX size={12} />
                    </ActionIcon>
                  }
                >
                  {filter.momentIdsLabel
                    ? `${filter.momentIdsLabel} (${filter.momentIds.length})`
                    : `Sélection (${filter.momentIds.length} exemples)`}
                </Badge>
              )}
            </Group>
          )}
        </Stack>
      </Paper>

      {error && (
        <Alert color="red" title="Erreur de chargement">
          <Text size="sm">{error}</Text>
        </Alert>
      )}

      {!trimmedPlayer ? (
        <Alert color="blue" icon={<IconInfoCircle size={16} />}>
          <Text size="sm">Sélectionnez un joueur pour parcourir ses moments critiques.</Text>
        </Alert>
      ) : loading ? (
        <Stack gap="sm">
          <Skeleton height={86} radius="md" />
          <Skeleton height={86} radius="md" />
          <Skeleton height={86} radius="md" />
        </Stack>
      ) : items.length === 0 ? (
        <Alert color="gray" icon={<IconInfoCircle size={16} />}>
          <Text size="sm">
            Aucun moment critique ne correspond aux filtres sélectionnés.
          </Text>
        </Alert>
      ) : (
        <Stack gap="sm">
          {items.map((moment) => {
            const sev = getSeverityMeta(moment.severity);
            const phase = getPhaseMeta(moment.phase);
            const result = getResultMeta(moment.result);
            const moveNum = formatMoveNumber(moment.ply);

            return (
              <Paper key={moment.id} withBorder p="md" radius="md">
                <Group justify="space-between" align="flex-start" wrap="wrap" gap="md">
                  <Stack gap="xs" style={{ flex: 1, minWidth: 260 }}>
                    {/* Meta line */}
                    <Group gap="xs" wrap="wrap">
                      <Badge color={sev.color} variant="filled" size="sm">
                        {sev.label} (-{moment.win_chance_loss.toFixed(1)}% WC)
                      </Badge>
                      <Badge color={phase.color} variant="light" size="sm">
                        {phase.label}
                      </Badge>
                      <Badge
                        variant="outline"
                        size="sm"
                        color={moment.player_color === "white" ? "gray" : "dark"}
                      >
                        {moment.player_color === "white" ? "Blancs" : "Noirs"}
                      </Badge>
                      <Badge color={result.color} variant="dot" size="sm">
                        {result.label}
                      </Badge>
                      <Text size="xs" c="dimmed">
                        vs{" "}
                        <Text span fw={600}>
                          {moment.opponent_name || "Adversaire inconnu"}
                        </Text>
                      </Text>
                      <Text size="xs" c="dimmed">
                        · {formatCoachDate(moment.played_at)}
                      </Text>
                      {moment.time_control && (
                        <Text size="xs" c="dimmed">
                          · {moment.time_control}
                        </Text>
                      )}
                      {moment.opening_eco && (
                        <Text size="xs" c="dimmed">
                          · {moment.opening_eco}
                          {moment.opening_name ? ` ${moment.opening_name}` : ""}
                        </Text>
                      )}
                    </Group>

                    {/* Move & eval delta */}
                    <Group gap="md" wrap="wrap" align="center">
                      <Group gap={6} align="center">
                        <Text size="sm" fw={700} ff="monospace">
                          {moveNum}
                        </Text>
                        <Badge color="red" variant="light" size="md" tt="none">
                          Joué : {moment.played_san}
                        </Badge>
                        <IconArrowRight size={14} />
                        <Badge color="teal" variant="light" size="md" tt="none">
                          Meilleur : {moment.best_san}
                        </Badge>
                      </Group>

                      <Group gap={6} align="center">
                        <Text size="xs" c="dimmed">
                          Éval :
                        </Text>
                        <Text size="xs" fw={600} ff="monospace">
                          {formatCoachScoreCp(moment.eval_before_cp)} →{" "}
                          {formatCoachScoreCp(moment.eval_after_cp)}
                        </Text>
                      </Group>

                      {(moment.clock_remaining_sec !== null ||
                        moment.move_time_sec !== null) && (
                        <Group gap={4} align="center">
                          <IconClock size={14} />
                          <Text size="xs" c="dimmed">
                            {moment.clock_remaining_sec !== null
                              ? `Pendule ${formatClockSeconds(moment.clock_remaining_sec)}`
                              : ""}
                            {moment.clock_remaining_sec !== null &&
                            moment.move_time_sec !== null
                              ? " · "
                              : ""}
                            {moment.move_time_sec !== null
                              ? `Réflexion ${formatMoveTimeSeconds(moment.move_time_sec)}`
                              : ""}
                          </Text>
                        </Group>
                      )}
                    </Group>

                    {/* Tactical & behavioral tags */}
                    {moment.tactical_tags.length > 0 && (
                      <Group gap="xs" wrap="wrap">
                        {moment.tactical_tags.map((tag) => {
                          const meta = getTagMeta(tag);
                          return (
                            <Badge
                              key={tag}
                              size="xs"
                              variant="light"
                              color={meta.color}
                              style={{ cursor: "pointer" }}
                              onClick={() =>
                                onFilterChange({
                                  ...filter,
                                  tag,
                                  momentIds: null,
                                  momentIdsLabel: null,
                                })
                              }
                            >
                              {meta.label}
                            </Badge>
                          );
                        })}
                      </Group>
                    )}
                  </Stack>

                  <Stack gap="xs" align="stretch">
                    <Button
                      variant="light"
                      size="xs"
                      leftSection={<IconChess size={15} />}
                      loading={
                        openingAction?.id === moment.id && openingAction.mode === "explain"
                      }
                      disabled={
                        openingAction?.id === moment.id && openingAction.mode !== "explain"
                      }
                      onClick={() => void handleOpenBoard(moment, "explain")}
                    >
                      Analyser sur l&apos;échiquier
                    </Button>
                    <Button
                      variant="outline"
                      color="violet"
                      size="xs"
                      leftSection={<IconBulb size={15} />}
                      loading={
                        openingAction?.id === moment.id && openingAction.mode === "socratic"
                      }
                      disabled={
                        openingAction?.id === moment.id && openingAction.mode !== "socratic"
                      }
                      onClick={() => void handleOpenBoard(moment, "socratic")}
                    >
                      S&apos;entraîner (Socratique)
                    </Button>
                  </Stack>
                </Group>
              </Paper>
            );
          })}

          {/* Pagination */}
          <Group justify="space-between" align="center" pt="xs">
            <Text size="xs" c="dimmed">
              Page {page + 1} · {items.length} moment{items.length > 1 ? "s" : ""} affiché
              {items.length > 1 ? "s" : ""}
            </Text>
            <Group gap="xs">
              <Button
                variant="default"
                size="xs"
                leftSection={<IconChevronLeft size={14} />}
                disabled={page === 0}
                onClick={() =>
                  setPageState({ key: filterKey, page: Math.max(0, page - 1) })
                }
              >
                Précédent
              </Button>
              <Button
                variant="default"
                size="xs"
                rightSection={<IconChevronRight size={14} />}
                disabled={!hasNextPage}
                onClick={() => setPageState({ key: filterKey, page: page + 1 })}
              >
                Suivant
              </Button>
            </Group>
          </Group>
        </Stack>
      )}
    </Stack>
  );
}
