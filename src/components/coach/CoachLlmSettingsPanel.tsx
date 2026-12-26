import {
  Alert,
  Badge,
  Button,
  Chip,
  Collapse,
  Group,
  Loader,
  NumberInput,
  Paper,
  PasswordInput,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconCheck,
  IconChevronDown,
  IconChevronUp,
  IconDeviceFloppy,
  IconKey,
  IconPlugConnected,
  IconRefresh,
  IconTrash,
  IconWifiOff,
  IconX,
} from "@tabler/icons-react";
import { useState } from "react";
import useSWR from "swr";
import {
  commands,
  type CoachLlmConfigInput,
  type CoachLlmConfigView,
  type CoachLlmConnectionStatus,
} from "@/bindings";
import { unwrap } from "@/utils/unwrap";

type LlmProvider = "ollama" | "openai_compatible" | "offline";
type LlmLanguage = "fr" | "en";

const DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434";
const DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1";
const DEFAULT_OLLAMA_MODEL = "qwen2.5:7b";
const DEFAULT_OPENAI_MODEL = "gpt-4o-mini";
const DEFAULT_TIMEOUT_SEC = 45;
const MIN_TIMEOUT_SEC = 5;
const MAX_TIMEOUT_SEC = 180;

interface LlmFormDraft {
  provider?: LlmProvider;
  base_url?: string;
  model?: string;
  language?: LlmLanguage;
  timeout_sec?: number | string;
}

function normalizeProvider(raw?: string | null): LlmProvider {
  const value = (raw ?? "").trim().toLowerCase();
  if (value === "openai_compatible") return "openai_compatible";
  if (value === "offline") return "offline";
  return "ollama";
}

function normalizeLanguage(raw?: string | null): LlmLanguage {
  return (raw ?? "").trim().toLowerCase() === "en" ? "en" : "fr";
}

function stripTrailingSlashes(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

function clampTimeout(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_TIMEOUT_SEC;
  return Math.min(MAX_TIMEOUT_SEC, Math.max(MIN_TIMEOUT_SEC, Math.round(value)));
}

function parseTimeout(value: number | string): number {
  if (typeof value === "number") return clampTimeout(value);
  const parsed = Number.parseInt(value.trim(), 10);
  return Number.isFinite(parsed) ? clampTimeout(parsed) : DEFAULT_TIMEOUT_SEC;
}

function modelMatchesCandidate(
  currentModel: string,
  candidate: string,
  provider: LlmProvider,
): boolean {
  const current = currentModel.trim().toLowerCase();
  const target = candidate.trim().toLowerCase();
  if (!current || !target) return false;
  if (current === target) return true;
  if (provider === "ollama" && !current.includes(":")) {
    return `${current}:latest` === target;
  }
  return false;
}

export function CoachLlmSettingsPanel() {
  const {
    data: config,
    error: loadErr,
    isLoading,
    mutate,
  } = useSWR("coach-llm-config", async () => unwrap(await commands.coachGetLlmConfig()));

  const [draft, setDraft] = useState<LlmFormDraft>({});
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [clearApiKey, setClearApiKey] = useState(false);
  const [ollamaKeyOpen, setOllamaKeyOpen] = useState(false);

  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [connectionStatus, setConnectionStatus] = useState<CoachLlmConnectionStatus | null>(
    null,
  );
  const [autoSavedBeforeTest, setAutoSavedBeforeTest] = useState(false);

  const loadError = loadErr
    ? loadErr instanceof Error
      ? loadErr.message
      : String(loadErr)
    : null;

  const savedProvider = normalizeProvider(config?.provider);
  const savedBaseUrl = config?.base_url ?? DEFAULT_OLLAMA_BASE_URL;
  const savedModel = config?.model ?? DEFAULT_OLLAMA_MODEL;
  const savedLanguage = normalizeLanguage(config?.language);
  const savedTimeoutSec = clampTimeout(config?.timeout_sec ?? DEFAULT_TIMEOUT_SEC);

  const provider = draft.provider ?? savedProvider;
  const baseUrl = draft.base_url ?? savedBaseUrl;
  const model = draft.model ?? savedModel;
  const language = draft.language ?? savedLanguage;
  const timeoutSec = draft.timeout_sec ?? savedTimeoutSec;
  const resolvedTimeoutSec = parseTimeout(timeoutSec);

  const isOffline = provider === "offline";
  const isBusy = saving || testing;

  const hasUnsavedChanges = Boolean(
    config &&
      (provider !== savedProvider ||
        (!isOffline &&
          stripTrailingSlashes(baseUrl) !== stripTrailingSlashes(savedBaseUrl)) ||
        (!isOffline && model.trim() !== savedModel.trim()) ||
        language !== savedLanguage ||
        resolvedTimeoutSec !== savedTimeoutSec ||
        apiKeyInput.trim().length > 0 ||
        clearApiKey),
  );

  const handleProviderChange = (nextValue: string) => {
    const nextProvider = normalizeProvider(nextValue);
    setSaveSuccess(null);
    setSaveError(null);
    setTestError(null);
    setConnectionStatus(null);
    setAutoSavedBeforeTest(false);

    setDraft((prev) => {
      const currentUrl = stripTrailingSlashes(prev.base_url ?? savedBaseUrl);
      const currentModel = (prev.model ?? savedModel).trim();
      const nextDraft: LlmFormDraft = { ...prev, provider: nextProvider };

      if (nextProvider === "ollama") {
        if (!currentUrl || currentUrl === DEFAULT_OPENAI_BASE_URL) {
          nextDraft.base_url = DEFAULT_OLLAMA_BASE_URL;
        }
        if (!currentModel || currentModel === "deterministic") {
          nextDraft.model = DEFAULT_OLLAMA_MODEL;
        }
      } else if (nextProvider === "openai_compatible") {
        if (!currentUrl || currentUrl === DEFAULT_OLLAMA_BASE_URL) {
          nextDraft.base_url = DEFAULT_OPENAI_BASE_URL;
        }
        if (!currentModel || currentModel === "deterministic") {
          nextDraft.model = DEFAULT_OPENAI_MODEL;
        }
      }

      return nextDraft;
    });
  };

  const handleApiKeyChange = (value: string) => {
    setApiKeyInput(value);
    setSaveSuccess(null);
    setSaveError(null);
    if (value.trim().length > 0 && clearApiKey) {
      setClearApiKey(false);
    }
  };

  const handleMarkClearApiKey = () => {
    setApiKeyInput("");
    setClearApiKey(true);
    setSaveSuccess(null);
    setSaveError(null);
  };

  const handleCancelClearApiKey = () => {
    setClearApiKey(false);
    setSaveSuccess(null);
    setSaveError(null);
  };

  const handleSelectModel = (selectedModel: string) => {
    setDraft((prev) => ({ ...prev, model: selectedModel }));
    setSaveSuccess(null);
    setSaveError(null);
  };

  const saveCurrentConfig = async (options?: {
    silentSuccess?: boolean;
  }): Promise<CoachLlmConfigView | null> => {
    let apiKeyPayload: string | null = null;
    if (clearApiKey) {
      apiKeyPayload = "";
    } else if (apiKeyInput.trim().length > 0) {
      apiKeyPayload = apiKeyInput.trim();
    }

    const payload: CoachLlmConfigInput = {
      provider,
      base_url: stripTrailingSlashes(baseUrl),
      model: isOffline ? model.trim() || "deterministic" : model.trim(),
      api_key: apiKeyPayload,
      language,
      timeout_sec: resolvedTimeoutSec,
    };

    try {
      const res = await commands.coachSaveLlmConfig(payload);
      if (res.status === "ok") {
        setDraft({});
        setApiKeyInput("");
        setClearApiKey(false);
        await mutate(res.data, { revalidate: false });
        if (!options?.silentSuccess) {
          setSaveSuccess("Configuration IA enregistrée.");
        }
        return res.data;
      }
      setSaveError(res.error);
      return null;
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
      return null;
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setSaveSuccess(null);
    setSaveError(null);
    try {
      await saveCurrentConfig();
    } finally {
      setSaving(false);
    }
  };

  const handleTestConnection = async () => {
    setTesting(true);
    setSaveSuccess(null);
    setSaveError(null);
    setTestError(null);
    setConnectionStatus(null);
    setAutoSavedBeforeTest(false);

    try {
      if (hasUnsavedChanges) {
        const saved = await saveCurrentConfig({ silentSuccess: true });
        if (!saved) {
          return;
        }
        setAutoSavedBeforeTest(true);
      }

      const res = await commands.coachTestLlmConnection();
      if (res.status === "ok") {
        setConnectionStatus(res.data);
      } else {
        setTestError(res.error);
      }
    } catch (err) {
      setTestError(err instanceof Error ? err.message : String(err));
    } finally {
      setTesting(false);
    }
  };

  const handleReload = () => {
    setDraft({});
    setApiKeyInput("");
    setClearApiKey(false);
    setSaveSuccess(null);
    setSaveError(null);
    setTestError(null);
    setConnectionStatus(null);
    setAutoSavedBeforeTest(false);
    void mutate();
  };

  if (isLoading && !config) {
    return (
      <Paper withBorder radius="md" p="md">
        <Group gap="sm">
          <Loader size="xs" />
          <Text size="sm" c="dimmed">
            Chargement de la configuration IA…
          </Text>
        </Group>
      </Paper>
    );
  }

  const showModelMissingWarning = Boolean(
    connectionStatus &&
      provider !== "offline" &&
      connectionStatus.available_models.length > 0 &&
      !connectionStatus.model_available,
  );

  const apiKeyControls = (
    <Stack gap="xs">
      <Group justify="space-between" align="center" wrap="wrap" gap="xs">
        <Group gap="xs">
          <IconKey size={14} />
          <Text size="xs" fw={500}>
            Clé API
          </Text>
          {clearApiKey ? (
            <Badge color="orange" variant="light" size="sm">
              Suppression prévue à l&apos;enregistrement
            </Badge>
          ) : config?.has_api_key ? (
            <Badge color="teal" variant="light" size="sm">
              Clé enregistrée ({config.api_key_masked ?? "***"})
            </Badge>
          ) : (
            <Badge color="gray" variant="light" size="sm">
              Aucune clé enregistrée
            </Badge>
          )}
        </Group>

        {clearApiKey ? (
          <Button
            variant="subtle"
            size="compact-xs"
            onClick={handleCancelClearApiKey}
            disabled={isBusy}
          >
            Annuler la suppression
          </Button>
        ) : config?.has_api_key ? (
          <Button
            variant="subtle"
            color="red"
            size="compact-xs"
            leftSection={<IconTrash size={12} />}
            onClick={handleMarkClearApiKey}
            disabled={isBusy}
          >
            Effacer la clé
          </Button>
        ) : null}
      </Group>

      <PasswordInput
        placeholder={
          config?.has_api_key
            ? "Laisser vide pour conserver la clé enregistrée"
            : provider === "openai_compatible"
              ? "sk-..."
              : "Jeton Bearer optionnel"
        }
        description={
          provider === "openai_compatible"
            ? "Stockée localement dans coach.duckdb et jamais réaffichée en clair. Variable d'environnement COACH_LLM_API_KEY également prise en charge."
            : "Utile uniquement si votre instance Ollama est protégée par un proxy authentifié."
        }
        value={apiKeyInput}
        onChange={(e) => handleApiKeyChange(e.currentTarget.value)}
        disabled={isBusy}
      />
    </Stack>
  );

  return (
    <Paper withBorder radius="md" p="md">
      <Stack gap="md">
        <Group justify="space-between" align="center" wrap="wrap" gap="sm">
          <Stack gap={2}>
            <Group gap="xs">
              <Text fw={600} size="sm">
                Configuration du coach IA
              </Text>
              {hasUnsavedChanges && (
                <Badge size="xs" variant="light" color="yellow">
                  Modifications non enregistrées
                </Badge>
              )}
            </Group>
            <Text size="xs" c="dimmed">
              Choisissez un modèle local (Ollama), une API OpenAI-compatible ou le mode
              hors-ligne déterministe pour les explications et indices socratiques.
            </Text>
          </Stack>

          <Button
            variant="subtle"
            size="xs"
            leftSection={<IconRefresh size={14} />}
            onClick={handleReload}
            disabled={isBusy}
          >
            Recharger
          </Button>
        </Group>

        {loadError && (
          <Alert
            color="red"
            icon={<IconAlertTriangle size={16} />}
            title="Impossible de charger la configuration IA"
          >
            <Group justify="space-between" align="center" wrap="wrap" gap="sm">
              <Text size="sm">{loadError}</Text>
              <Button size="xs" variant="light" color="red" onClick={() => void mutate()}>
                Réessayer
              </Button>
            </Group>
          </Alert>
        )}

        {/* Provider */}
        <Stack gap={4}>
          <Text size="xs" fw={500}>
            Fournisseur
          </Text>
          <SegmentedControl
            fullWidth
            value={provider}
            onChange={handleProviderChange}
            disabled={isBusy}
            data={[
              { value: "ollama", label: "Ollama (local)" },
              { value: "openai_compatible", label: "API OpenAI-compatible" },
              { value: "offline", label: "Hors-ligne déterministe" },
            ]}
          />
        </Stack>

        {isOffline ? (
          <Alert
            color="blue"
            variant="light"
            icon={<IconWifiOff size={16} />}
            title="Mode hors-ligne déterministe"
          >
            <Text size="sm">
              Aucun appel réseau ni clé API requis : le coach génère les explications et
              indices directement à partir des concepts symboliques extraits par le moteur
              local.
            </Text>
          </Alert>
        ) : (
          <>
            <SimpleGrid cols={{ base: 1, md: 2 }} spacing="sm">
              <TextInput
                label="URL de base"
                placeholder={
                  provider === "ollama"
                    ? DEFAULT_OLLAMA_BASE_URL
                    : DEFAULT_OPENAI_BASE_URL
                }
                value={baseUrl}
                onChange={(e) => {
                  const val = e.currentTarget.value;
                  setDraft((prev) => ({ ...prev, base_url: val }));
                  setSaveSuccess(null);
                  setSaveError(null);
                }}
                disabled={isBusy}
              />

              <TextInput
                label="Modèle"
                placeholder={
                  provider === "ollama" ? DEFAULT_OLLAMA_MODEL : DEFAULT_OPENAI_MODEL
                }
                value={model}
                onChange={(e) => {
                  const val = e.currentTarget.value;
                  setDraft((prev) => ({ ...prev, model: val }));
                  setSaveSuccess(null);
                  setSaveError(null);
                }}
                disabled={isBusy}
              />
            </SimpleGrid>

            {provider === "openai_compatible" ? (
              <Paper withBorder radius="sm" p="sm">
                {apiKeyControls}
              </Paper>
            ) : (
              <Paper withBorder radius="sm" p="sm">
                <Stack gap="xs">
                  <Group justify="space-between" align="center" wrap="wrap" gap="xs">
                    <Group gap="xs">
                      <IconKey size={14} />
                      <Text size="xs" fw={500}>
                        Clé API (optionnelle pour Ollama)
                      </Text>
                      {config?.has_api_key && !clearApiKey && (
                        <Badge color="teal" variant="light" size="xs">
                          Clé enregistrée ({config.api_key_masked ?? "***"})
                        </Badge>
                      )}
                      {clearApiKey && (
                        <Badge color="orange" variant="light" size="xs">
                          Suppression prévue
                        </Badge>
                      )}
                    </Group>
                    <Button
                      variant="subtle"
                      size="compact-xs"
                      rightSection={
                        ollamaKeyOpen ? (
                          <IconChevronUp size={14} />
                        ) : (
                          <IconChevronDown size={14} />
                        )
                      }
                      onClick={() => setOllamaKeyOpen((prev) => !prev)}
                    >
                      {ollamaKeyOpen ? "Masquer" : "Configurer"}
                    </Button>
                  </Group>

                  <Collapse expanded={ollamaKeyOpen}>
                    <Stack pt="xs">{apiKeyControls}</Stack>
                  </Collapse>
                </Stack>
              </Paper>
            )}
          </>
        )}

        {/* Language & Timeout */}
        <SimpleGrid
          cols={{ base: 1, sm: 2 }}
          spacing="sm"
          style={{ alignItems: "end" }}
        >
          <Stack gap={4}>
            <Text size="xs" fw={500}>
              Langue des explications
            </Text>
            <SegmentedControl
              value={language}
              onChange={(val) => {
                setDraft((prev) => ({ ...prev, language: normalizeLanguage(val) }));
                setSaveSuccess(null);
                setSaveError(null);
              }}
              disabled={isBusy}
              data={[
                { value: "fr", label: "Français" },
                { value: "en", label: "English" },
              ]}
            />
          </Stack>

          <NumberInput
            label="Timeout (secondes)"
            description="Entre 5 et 180 secondes"
            min={MIN_TIMEOUT_SEC}
            max={MAX_TIMEOUT_SEC}
            step={5}
            clampBehavior="blur"
            allowDecimal={false}
            value={timeoutSec}
            onChange={(val) => {
              setDraft((prev) => ({
                ...prev,
                timeout_sec: val,
              }));
              setSaveSuccess(null);
              setSaveError(null);
            }}
            onBlur={() => {
              if (draft.timeout_sec !== undefined) {
                setDraft((prev) => ({
                  ...prev,
                  timeout_sec: parseTimeout(prev.timeout_sec ?? savedTimeoutSec),
                }));
              }
            }}
            disabled={isBusy}
          />
        </SimpleGrid>

        {/* Actions */}
        <Group gap="sm" align="center" wrap="wrap">
          <Button
            leftSection={<IconDeviceFloppy size={16} />}
            onClick={() => void handleSave()}
            loading={saving}
            disabled={testing || !config}
          >
            Enregistrer
          </Button>

          <Button
            variant="light"
            leftSection={<IconPlugConnected size={16} />}
            onClick={() => void handleTestConnection()}
            loading={testing}
            disabled={saving || !config}
          >
            Tester la connexion
          </Button>

          {hasUnsavedChanges && (
            <Text size="xs" c="dimmed">
              « Tester la connexion » enregistre automatiquement vos modifications avant le
              test.
            </Text>
          )}
        </Group>

        {/* Save feedback */}
        {saveSuccess && (
          <Alert
            color="teal"
            icon={<IconCheck size={16} />}
            withCloseButton
            onClose={() => setSaveSuccess(null)}
          >
            <Text size="sm">{saveSuccess}</Text>
          </Alert>
        )}

        {saveError && (
          <Alert
            color="red"
            icon={<IconX size={16} />}
            title="Erreur d'enregistrement"
            withCloseButton
            onClose={() => setSaveError(null)}
          >
            <Text size="sm">{saveError}</Text>
          </Alert>
        )}

        {testError && (
          <Alert
            color="red"
            icon={<IconX size={16} />}
            title="Erreur lors du test de connexion"
            withCloseButton
            onClose={() => setTestError(null)}
          >
            <Text size="sm">{testError}</Text>
          </Alert>
        )}

        {/* Connection test results */}
        {connectionStatus && (
          <Stack gap="sm">
            <Alert
              color={connectionStatus.ok ? "teal" : "red"}
              icon={connectionStatus.ok ? <IconCheck size={16} /> : <IconX size={16} />}
              title={
                <Group gap="xs" wrap="wrap">
                  <Text size="sm" fw={600}>
                    {connectionStatus.ok
                      ? "Connexion réussie"
                      : "Échec de la connexion"}
                  </Text>
                  <Badge size="xs" variant="light" color={connectionStatus.ok ? "teal" : "red"}>
                    {connectionStatus.latency_ms} ms
                  </Badge>
                  <Badge size="xs" variant="outline" color="gray">
                    {connectionStatus.provider}
                  </Badge>
                </Group>
              }
              withCloseButton
              onClose={() => {
                setConnectionStatus(null);
                setAutoSavedBeforeTest(false);
              }}
            >
              <Stack gap={4}>
                <Text size="sm">{connectionStatus.message}</Text>
                {autoSavedBeforeTest && (
                  <Text size="xs" c="dimmed">
                    Configuration enregistrée automatiquement avant le test.
                  </Text>
                )}
              </Stack>
            </Alert>

            {showModelMissingWarning && (
              <Alert
                color="yellow"
                icon={<IconAlertTriangle size={16} />}
                title="Modèle configuré introuvable sur le serveur"
              >
                <Text size="sm">
                  Le modèle « {savedModel} » ne figure pas parmi les{" "}
                  {connectionStatus.available_models.length} modèle
                  {connectionStatus.available_models.length > 1 ? "s" : ""} disponible
                  {connectionStatus.available_models.length > 1 ? "s" : ""}. Sélectionnez
                  un modèle ci-dessous puis enregistrez
                  {provider === "ollama"
                    ? ` (ou téléchargez-le via « ollama pull ${savedModel} »)`
                    : ""}
                  .
                </Text>
              </Alert>
            )}

            {provider !== "offline" && connectionStatus.available_models.length > 0 && (
              <Paper withBorder radius="sm" p="sm">
                <Stack gap="xs">
                  <Group justify="space-between" align="center" wrap="wrap" gap="xs">
                    <Text size="xs" fw={600}>
                      Modèles disponibles ({connectionStatus.available_models.length})
                    </Text>
                    <Text size="xs" c="dimmed">
                      Cliquez sur un modèle pour remplir le champ « Modèle »
                    </Text>
                  </Group>
                  <Group gap="xs" wrap="wrap">
                    {connectionStatus.available_models.map((candidate) => (
                      <Chip
                        key={candidate}
                        size="xs"
                        variant="light"
                        checked={modelMatchesCandidate(model, candidate, provider)}
                        onChange={() => handleSelectModel(candidate)}
                      >
                        {candidate}
                      </Chip>
                    ))}
                  </Group>
                </Stack>
              </Paper>
            )}
          </Stack>
        )}
      </Stack>
    </Paper>
  );
}
