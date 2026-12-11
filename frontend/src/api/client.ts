import type {
  AccountExecutiveBrief,
  ApiKeySummary,
  AsyncRunAccepted,
  CampaignDetailResponse,
  CampaignSummaryResponse,
  CreateApiKeyResponse,
  IcpProfileResponse,
  OpsStatusResponse,
  OutreachDispatchResponse,
  PendingApprovalDetailResponse,
  RbacRole,
  SessionDetailResponse,
  SessionResponse,
  TaskResponse,
  TaskStepResponse,
  ToolExecutionResponse,
  WhoAmIResponse,
  AlertEvent,
  BootstrapStatusResponse,
  TokenResponse,
  UserSummary,
} from "./types";

export type AuthMethodType = "api_key" | "bearer";

export interface StoredCredentials {
  method: AuthMethodType;
  token: string;
}

const STORAGE_KEY = "prospectiq_auth_creds";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

let onUnauthorizedCallback: (() => void) | null = null;

export function registerUnauthorizedHandler(cb: (() => void) | null): void {
  onUnauthorizedCallback = cb;
}

export function getStoredCredentials(): StoredCredentials | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as StoredCredentials;
    if (parsed && parsed.token && (parsed.method === "api_key" || parsed.method === "bearer")) {
      return parsed;
    }
  } catch {
    // ignore corrupted sessionStorage
  }
  return null;
}

export function setStoredCredentials(creds: StoredCredentials | null): void {
  if (!creds) {
    sessionStorage.removeItem(STORAGE_KEY);
    return;
  }
  sessionStorage.setItem(STORAGE_KEY, JSON.stringify(creds));
}

export function buildAuthHeaders(creds?: StoredCredentials | null): Record<string, string> {
  const active = creds !== undefined ? creds : getStoredCredentials();
  if (!active || !active.token.trim()) return {};
  if (active.method === "api_key") {
    return { "X-API-Key": active.token.trim() };
  }
  return { Authorization: `Bearer ${active.token.trim()}` };
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit & { credsOverride?: StoredCredentials | null; skipUnauthorizedHook?: boolean } = {},
): Promise<T> {
  const { credsOverride, skipUnauthorizedHook, headers, ...rest } = options;
  const authHeaders = buildAuthHeaders(credsOverride);
  const mergedHeaders: Record<string, string> = {
    "Content-Type": "application/json",
    ...authHeaders,
    ...(headers as Record<string, string> | undefined),
  };
  if (rest.body === undefined) {
    delete mergedHeaders["Content-Type"];
  }

  const resp = await fetch(path, { ...rest, headers: mergedHeaders });
  if (resp.status === 401 && !skipUnauthorizedHook && onUnauthorizedCallback) {
    onUnauthorizedCallback();
  }
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: unknown };
      if (typeof errBody.detail === "string") {
        detail = errBody.detail;
      } else if (errBody.detail) {
        detail = JSON.stringify(errBody.detail);
      }
    } catch {
      detail = resp.statusText || detail;
    }
    throw new ApiError(resp.status, detail);
  }
  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

export const api = {
  getReady: () => apiFetch<{ status: string }>("/ready", { skipUnauthorizedHook: true }),
  whoAmI: (creds?: StoredCredentials | null) =>
    apiFetch<WhoAmIResponse>("/api/auth/me", {
      credsOverride: creds,
      skipUnauthorizedHook: true,
    }),
  getBootstrapStatus: () =>
    apiFetch<BootstrapStatusResponse>("/api/auth/bootstrap-status", {
      skipUnauthorizedHook: true,
    }),
  bootstrapAdmin: (body: { username: string; password: string; email?: string }) =>
    apiFetch<TokenResponse>("/api/auth/bootstrap", {
      method: "POST",
      body: JSON.stringify(body),
      skipUnauthorizedHook: true,
    }),
  loginWithPassword: (body: { username: string; password: string }) =>
    apiFetch<TokenResponse>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(body),
      skipUnauthorizedHook: true,
    }),

  listSessions: (limit = 30) => apiFetch<SessionResponse[]>(`/api/sessions?limit=${limit}`),
  getSessionDetail: (sessionId: string) =>
    apiFetch<SessionDetailResponse>(`/api/sessions/${encodeURIComponent(sessionId)}`),
  getSessionBrief: (sessionId: string) =>
    apiFetch<AccountExecutiveBrief>(`/api/sessions/${encodeURIComponent(sessionId)}/brief`),

  runAgentAsync: (payload: {
    goal?: string;
    company_name?: string;
    domain?: string;
    context?: string;
    max_steps?: number;
    allow_write_tools?: boolean;
    session_id?: string;
  }) =>
    apiFetch<AsyncRunAccepted>(
      payload.session_id
        ? `/api/sessions/${encodeURIComponent(payload.session_id)}/agent/run-async`
        : "/api/agent/run-async",
      { method: "POST", body: JSON.stringify(payload) },
    ),

  getTask: (taskId: string) => apiFetch<TaskResponse>(`/api/tasks/${encodeURIComponent(taskId)}`),
  getTaskSteps: (taskId: string) =>
    apiFetch<TaskStepResponse[]>(`/api/tasks/${encodeURIComponent(taskId)}/steps`),
  getTaskTools: (taskId: string) =>
    apiFetch<ToolExecutionResponse[]>(`/api/tasks/${encodeURIComponent(taskId)}/tools`),

  listPendingApprovals: () => apiFetch<PendingApprovalDetailResponse[]>("/api/approvals/pending"),
  approveTaskTool: (
    taskId: string,
    body: {
      tool_execution_id: string;
      reason?: string;
      modified_arguments?: Record<string, unknown>;
    },
  ) =>
    apiFetch<unknown>(`/api/tasks/${encodeURIComponent(taskId)}/approve`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  rejectTaskTool: (
    taskId: string,
    body: { tool_execution_id: string; reason: string },
  ) =>
    apiFetch<unknown>(`/api/tasks/${encodeURIComponent(taskId)}/reject`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelTask: (taskId: string, reason?: string) =>
    apiFetch<TaskResponse>(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({ reason: reason || "Cancelled from dashboard" }),
    }),
  resumeTask: (taskId: string) =>
    apiFetch<unknown>(`/api/tasks/${encodeURIComponent(taskId)}/resume`, {
      method: "POST",
      body: JSON.stringify({}),
    }),
  reconcileTaskTool: (
    taskId: string,
    body: {
      tool_execution_id: string;
      outcome: "CONFIRMED_SUCCEEDED" | "CONFIRMED_NOT_EXECUTED";
      note: string;
      external_id?: string;
    },
  ) =>
    apiFetch<unknown>(`/api/tasks/${encodeURIComponent(taskId)}/reconcile`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  listOutreachDispatches: (status?: string) =>
    apiFetch<OutreachDispatchResponse[]>(
      status ? `/api/outreach/dispatches?status=${encodeURIComponent(status)}` : "/api/outreach/dispatches",
    ),

  listIcpProfiles: () => apiFetch<IcpProfileResponse[]>("/api/icp-profiles"),
  getDefaultIcp: () => apiFetch<{ criteria: string[]; default_outreach_tone: string }>("/api/icp-profiles/defaults"),
  createIcpProfile: (body: {
    name: string;
    description?: string;
    criteria: string[];
    value_proposition?: string;
    default_outreach_tone?: string;
  }) =>
    apiFetch<IcpProfileResponse>("/api/icp-profiles", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deleteIcpProfile: (id: string) =>
    apiFetch<{ status: string }>(`/api/icp-profiles/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  listCampaigns: () => apiFetch<CampaignSummaryResponse[]>("/api/campaigns"),
  getCampaignDetail: (id: string) =>
    apiFetch<CampaignDetailResponse>(`/api/campaigns/${encodeURIComponent(id)}`),
  createCampaign: (body: {
    name: string;
    icp_profile_id?: string;
    icp_criteria?: string[];
    value_proposition?: string;
    outreach_tone?: string;
    allow_write_tools: boolean;
    max_steps_per_lead?: number;
    leads: Array<{
      company_name: string;
      domain?: string;
      recipient_email?: string;
      recipient_name?: string;
      notes?: string;
    }>;
  }) =>
    apiFetch<CampaignDetailResponse>("/api/campaigns", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelCampaign: (id: string) =>
    apiFetch<CampaignDetailResponse>(`/api/campaigns/${encodeURIComponent(id)}/cancel`, {
      method: "POST",
    }),

  getOpsStatus: () => apiFetch<OpsStatusResponse>("/api/ops/status"),
  getOpsAlerts: () => apiFetch<AlertEvent[]>("/api/ops/alerts?limit=50"),
  listApiKeys: () => apiFetch<ApiKeySummary[]>("/api/auth/keys"),
  createApiKey: (body: { name: string; principal_id: string; role: RbacRole; tenant_id?: string }) =>
    apiFetch<CreateApiKeyResponse>("/api/auth/keys", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  revokeApiKey: (keyId: string) =>
    apiFetch<{ id: string; revoked: boolean }>(`/api/auth/keys/${encodeURIComponent(keyId)}`, {
      method: "DELETE",
    }),
  listUsers: () => apiFetch<UserSummary[]>("/api/auth/users"),
  createUser: (body: {
    username: string;
    password: string;
    email?: string;
    role: RbacRole;
    tenant_id?: string;
  }) =>
    apiFetch<UserSummary>("/api/auth/users", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deactivateUser: (userId: string) =>
    apiFetch<{ id: string; revoked: boolean }>(`/api/auth/users/${encodeURIComponent(userId)}`, {
      method: "DELETE",
    }),
};
