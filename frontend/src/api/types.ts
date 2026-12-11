export type RbacRole = "viewer" | "operator" | "reviewer" | "admin";

export const ROLE_LEVELS: Record<RbacRole, number> = {
  viewer: 1,
  operator: 2,
  reviewer: 3,
  admin: 4,
};

export interface WhoAmIResponse {
  principal_id: string;
  role: RbacRole;
  tenant_id: string;
  auth_method: string;
  key_id?: string | null;
  auth_enabled: boolean;
}

export interface SessionResponse {
  id: string;
  title: string;
  company_name?: string | null;
  domain?: string | null;
  context: Record<string, unknown>;
  metadata: Record<string, unknown>;
  tenant_id: string;
  created_by?: string | null;
  created_at: string;
  updated_at: string;
}

export interface SessionMemoryResponse {
  id: string;
  session_id: string;
  memory_type: string;
  key: string;
  value: unknown;
  source_url?: string | null;
  source_quote?: string | null;
  confidence: number;
  is_verified: boolean;
  extracted_at: string;
  updated_at: string;
}

export interface TaskSummaryResponse {
  id: string;
  session_id: string;
  goal: string;
  status: string;
  steps_taken: number;
  total_tokens: number;
  latency_ms: number;
  created_at: string;
  completed_at?: string | null;
}

export interface SessionDetailResponse extends SessionResponse {
  memories: SessionMemoryResponse[];
  tasks: TaskSummaryResponse[];
}

export interface TaskResponse {
  id: string;
  session_id: string;
  goal: string;
  status: string;
  locked_by?: string | null;
  lease_expires_at?: string | null;
  heartbeat_at?: string | null;
  max_steps: number;
  steps_taken: number;
  final_answer?: string | null;
  error_message?: string | null;
  total_tokens: number;
  latency_ms: number;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
}

export interface TaskStepResponse {
  id: string;
  task_id: string;
  step_index: number;
  assistant_message: Record<string, unknown>;
  tool_messages: Record<string, unknown>[];
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
  created_at: string;
}

export interface ToolExecutionResponse {
  id: string;
  task_id: string;
  step_id?: string | null;
  idempotency_key: string;
  tool_name: string;
  tool_call_id: string;
  status: string;
  is_idempotent: boolean;
  input_arguments: Record<string, unknown>;
  output_payload?: unknown;
  error_message?: string | null;
  latency_ms: number;
  permission_level: string;
  approval_status: string;
  created_at: string;
  completed_at?: string | null;
}

export interface PendingApprovalDetailResponse {
  tool_execution_id: string;
  task_id: string;
  session_id: string;
  session_title: string;
  company_name?: string | null;
  task_goal: string;
  tool_name: string;
  tool_call_id: string;
  input_arguments: Record<string, unknown>;
  permission_level: string;
  approval_status: string;
  step_index?: number | null;
  created_at: string;
}

export interface BriefCitation {
  key: string;
  value: unknown;
  source_url?: string | null;
  source_quote?: string | null;
  confidence: number;
}

export interface BriefOutreachItem {
  dispatch_id: string;
  recipient_email: string;
  subject: string;
  channel: string;
  status: string;
  provider_message_id?: string | null;
  sent_at?: string | null;
}

export interface AccountExecutiveBrief {
  session_id: string;
  tenant_id: string;
  title: string;
  company_name?: string | null;
  domain?: string | null;
  qualification?: {
    is_fit?: boolean;
    fit_score?: number;
    status?: string;
    why_fit?: string[];
    why_not_fit?: string[];
    matched_criteria?: string[];
    unmatched_criteria?: string[];
    proposal_hooks?: string[];
  } | null;
  company_profile: BriefCitation[];
  evidence: BriefCitation[];
  outreach_dispatches: BriefOutreachItem[];
  task_count: number;
  total_tokens: number;
  generated_at: string;
  markdown: string;
}

export interface OutreachDispatchResponse {
  id: string;
  task_id: string;
  session_id: string;
  company_name?: string | null;
  tool_execution_id: string;
  idempotency_key: string;
  recipient_email: string;
  subject: string;
  body: string;
  channel: string;
  status: string;
  provider_message_id?: string | null;
  error_message?: string | null;
  created_at: string;
  sent_at?: string | null;
}

export interface IcpProfileResponse {
  id: string;
  tenant_id: string;
  name: string;
  description?: string | null;
  criteria: string[];
  value_proposition?: string | null;
  default_outreach_tone: string;
  created_by?: string | null;
  created_at: string;
  updated_at: string;
}

export interface CampaignCounts {
  total: number;
  queued: number;
  running: number;
  waiting_approval: number;
  completed: number;
  disqualified: number;
  failed: number;
  cancelled: number;
}

export interface CampaignLeadResponse {
  id: string;
  campaign_id: string;
  company_name: string;
  domain?: string | null;
  recipient_email?: string | null;
  recipient_name?: string | null;
  session_id?: string | null;
  task_id?: string | null;
  status: string;
  fit_score?: number | null;
  qualification_status?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
}

export interface CampaignSummaryResponse {
  id: string;
  tenant_id: string;
  name: string;
  icp_profile_id?: string | null;
  icp_criteria_snapshot: string[];
  value_proposition_snapshot?: string | null;
  outreach_tone_snapshot: string;
  allow_write_tools: boolean;
  max_steps_per_lead: number;
  status: string;
  created_by?: string | null;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
  counts: CampaignCounts;
}

export interface CampaignDetailResponse extends CampaignSummaryResponse {
  leads: CampaignLeadResponse[];
}

export interface OpsStatusResponse {
  environment: string;
  auth_enabled: boolean;
  db_connected: boolean;
  backlog: {
    pending_approvals: number;
    stale_pending_approvals: number;
    unknown_non_idempotent_tools: number;
    interrupted_tasks: number;
    expired_leases: number;
  };
  recent_alerts_count: number;
  checked_at: string;
}

export interface AlertEvent {
  id: string;
  severity: "WARNING" | "ERROR" | "CRITICAL";
  category: string;
  title: string;
  message: string;
  details: Record<string, unknown>;
  timestamp: string;
}

export interface ApiKeySummary {
  id: string;
  name: string;
  key_prefix: string;
  principal_id: string;
  role: RbacRole;
  tenant_id: string;
  is_active: boolean;
  expires_at?: string | null;
  last_used_at?: string | null;
  created_at: string;
}

export interface CreateApiKeyResponse extends ApiKeySummary {
  api_key: string;
}

export interface AsyncRunAccepted {
  task_id: string;
  session_id: string;
  status: string;
}

export interface BootstrapStatusResponse {
  has_users: boolean;
  auth_enabled: boolean;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  principal: WhoAmIResponse;
}

export interface UserSummary {
  id: string;
  username: string;
  email?: string | null;
  role: RbacRole;
  tenant_id: string;
  is_active: boolean;
  last_login_at?: string | null;
  created_at: string;
}
