import { useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, RotateCcw, Trash2, UserPlus } from "lucide-react";
import { api, ApiError } from "../api/client";
import { RBAC_ROLES, type RbacRole } from "../api/types";
import { useAuth } from "../context/AuthContext";
import { StatusBadge } from "../components/StatusBadge";

export function OpsAdminPage() {
  const { principal, hasMinRole } = useAuth();
  const qc = useQueryClient();

  const [keyName, setKeyName] = useState("");
  const [principalId, setPrincipalId] = useState("");
  const [role, setRole] = useState<RbacRole>("operator");
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [newUsername, setNewUsername] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [newUserRole, setNewUserRole] = useState<RbacRole>("operator");
  const [userError, setUserError] = useState<string | null>(null);

  const isAdmin = hasMinRole("admin");

  const statusQuery = useQuery({
    queryKey: ["ops-status"],
    queryFn: api.getOpsStatus,
    enabled: isAdmin,
    refetchInterval: 10_000,
  });

  const alertsQuery = useQuery({
    queryKey: ["ops-alerts"],
    queryFn: api.getOpsAlerts,
    enabled: isAdmin,
    refetchInterval: 10_000,
  });

  const keysQuery = useQuery({
    queryKey: ["api-keys"],
    queryFn: api.listApiKeys,
    enabled: isAdmin,
  });

  const usersQuery = useQuery({
    queryKey: ["auth-users"],
    queryFn: api.listUsers,
    enabled: isAdmin,
  });

  if (!isAdmin) {
    return (
      <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-200">
        Admin role required to access Operational Telemetry & API Key Management.
      </div>
    );
  }

  async function handleCreateKey(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setCreatedSecret(null);
    if (!keyName.trim() || !principalId.trim()) {
      setError("Name and principal_id are required.");
      return;
    }
    try {
      const created = await api.createApiKey({
        name: keyName.trim(),
        principal_id: principalId.trim(),
        role,
      });
      setCreatedSecret(created.api_key);
      setKeyName("");
      setPrincipalId("");
      await qc.invalidateQueries({ queryKey: ["api-keys"] });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to create API key.");
    }
  }

  async function handleRevoke(id: string) {
    await api.revokeApiKey(id);
    await qc.invalidateQueries({ queryKey: ["api-keys"] });
  }

  async function handleCreateUser(e: FormEvent) {
    e.preventDefault();
    setUserError(null);
    if (!newUsername.trim() || newPassword.length < 8) {
      setUserError("Username and password (min 8 chars) are required.");
      return;
    }
    try {
      await api.createUser({
        username: newUsername.trim(),
        email: newEmail.trim() || undefined,
        password: newPassword,
        role: newUserRole,
      });
      setNewUsername("");
      setNewEmail("");
      setNewPassword("");
      await qc.invalidateQueries({ queryKey: ["auth-users"] });
    } catch (err) {
      setUserError(err instanceof ApiError ? err.detail : "Failed to create user.");
    }
  }

  async function handleUpdateUserRole(id: string, nextRole: RbacRole) {
    setUserError(null);
    try {
      await api.updateUser(id, { role: nextRole });
      await qc.invalidateQueries({ queryKey: ["auth-users"] });
    } catch (err) {
      setUserError(err instanceof ApiError ? err.detail : "Failed to update user role.");
    }
  }

  async function handleToggleUserActive(id: string, currentlyActive: boolean) {
    setUserError(null);
    try {
      await api.updateUser(id, { is_active: !currentlyActive });
      await qc.invalidateQueries({ queryKey: ["auth-users"] });
    } catch (err) {
      setUserError(err instanceof ApiError ? err.detail : "Failed to update user status.");
    }
  }

  const backlog = statusQuery.data?.backlog;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Operations & API Keys</h1>
        <p className="text-sm text-slate-400">
          Workflow backlog health, alert history, and database API key provisioning.
        </p>
      </div>

      {backlog && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-xs text-slate-400">Pending Approvals</div>
            <div className="mt-1 text-xl font-bold text-amber-300">{backlog.pending_approvals}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-xs text-slate-400">Stale SLA Approvals</div>
            <div className="mt-1 text-xl font-bold text-rose-300">
              {backlog.stale_pending_approvals}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-xs text-slate-400">UNKNOWN Tools</div>
            <div className="mt-1 text-xl font-bold text-rose-400">
              {backlog.unknown_non_idempotent_tools}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-xs text-slate-400">Interrupted Tasks</div>
            <div className="mt-1 text-xl font-bold text-white">{backlog.interrupted_tasks}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-xs text-slate-400">Expired Leases</div>
            <div className="mt-1 text-xl font-bold text-white">{backlog.expired_leases}</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white">Provision API Key</h2>
          <form onSubmit={handleCreateKey} className="space-y-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <input
                type="text"
                value={keyName}
                onChange={(e) => setKeyName(e.target.value)}
                placeholder="Key label"
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              />
              <input
                type="text"
                value={principalId}
                onChange={(e) => setPrincipalId(e.target.value)}
                placeholder="user@company.com"
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              />
              <select
                value={role}
                onChange={(e) => setRole(e.target.value as RbacRole)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              >
                {RBAC_ROLES.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="submit"
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
            >
              <KeyRound className="h-3.5 w-3.5" />
              Generate Key
            </button>
          </form>

          {createdSecret && (
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 p-3 text-xs text-emerald-200">
              <div className="font-semibold">Copy API key now (shown once):</div>
              <code className="mt-1 block break-all font-mono">{createdSecret}</code>
            </div>
          )}

          {error && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <div className="divide-y divide-slate-800/80">
            {(keysQuery.data ?? []).map((k) => (
              <div key={k.id} className="flex items-center justify-between py-2.5 text-xs">
                <div>
                  <div className="font-medium text-white">
                    {k.name} ({k.key_prefix}…)
                  </div>
                  <div className="text-slate-400">
                    {k.principal_id} · {k.role} · tenant: {k.tenant_id}
                  </div>
                </div>
                {k.is_active ? (
                  <button
                    type="button"
                    onClick={() => handleRevoke(k.id)}
                    aria-label={`Revoke ${k.name}`}
                    className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                ) : (
                  <StatusBadge status="CANCELLED" />
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-3 text-sm font-semibold text-white">Recent Operational Alerts</h2>
          <div className="space-y-2.5 max-h-96 overflow-y-auto">
            {(alertsQuery.data ?? []).length === 0 ? (
              <div className="text-xs text-slate-400">No operational alerts triggered.</div>
            ) : (
              (alertsQuery.data ?? []).map((al) => (
                <div
                  key={al.id}
                  className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-white">{al.title}</span>
                    <StatusBadge status={al.severity} />
                  </div>
                  <p className="mt-1 text-slate-300">{al.message}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
        <h2 className="text-sm font-semibold text-white">Dashboard Users</h2>
        <form onSubmit={handleCreateUser} className="grid grid-cols-1 gap-3 sm:grid-cols-5">
          <input
            type="text"
            value={newUsername}
            onChange={(e) => setNewUsername(e.target.value)}
            placeholder="username"
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <input
            type="email"
            value={newEmail}
            onChange={(e) => setNewEmail(e.target.value)}
            placeholder="email (optional)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <input
            type="password"
            value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)}
            placeholder="password (8+ chars)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <select
            value={newUserRole}
            onChange={(e) => setNewUserRole(e.target.value as RbacRole)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          >
            {RBAC_ROLES.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
          >
            <UserPlus className="h-3.5 w-3.5" />
            Add User
          </button>
        </form>
        {userError && (
          <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">
            {userError}
          </div>
        )}
        <div className="divide-y divide-slate-800/80">
          {(usersQuery.data ?? []).map((u) => {
            const isSelf = principal?.principal_id === u.username;
            return (
              <div key={u.id} className="flex flex-wrap items-center justify-between gap-3 py-2.5 text-xs">
                <div>
                  <div className="flex items-center gap-2 font-medium text-white">
                    <span>{u.username}</span>
                    {isSelf && <span className="text-[10px] text-indigo-400">(you)</span>}
                    <StatusBadge status={u.is_active ? "COMPLETED" : "CANCELLED"} />
                  </div>
                  <div className="text-slate-400">
                    {u.email ? `${u.email} · ` : ""}tenant: {u.tenant_id}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <select
                    aria-label={`Role for ${u.username}`}
                    value={u.role}
                    disabled={isSelf}
                    onChange={(e) => handleUpdateUserRole(u.id, e.target.value as RbacRole)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-white disabled:opacity-50"
                  >
                    {RBAC_ROLES.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                  {u.is_active ? (
                    <button
                      type="button"
                      disabled={isSelf}
                      onClick={() => handleToggleUserActive(u.id, true)}
                      aria-label={`Deactivate ${u.username}`}
                      className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400 disabled:opacity-40"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => handleToggleUserActive(u.id, false)}
                      aria-label={`Reactivate ${u.username}`}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-[11px] text-emerald-300 hover:bg-slate-800"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Reactivate
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
