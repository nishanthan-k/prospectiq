import { NavLink, Outlet } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  CheckSquare,
  Compass,
  LayoutDashboard,
  LogOut,
  Mail,
  Send,
  Sliders,
} from "lucide-react";
import { api } from "../api/client";
import { useAuth } from "../context/AuthContext";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, minRole: "viewer" as const },
  { to: "/campaigns", label: "Campaigns", icon: Compass, minRole: "viewer" as const },
  { to: "/approvals", label: "HITL Approvals", icon: CheckSquare, minRole: "viewer" as const },
  { to: "/outreach", label: "Outreach Log", icon: Mail, minRole: "viewer" as const },
  { to: "/icp-profiles", label: "ICP Profiles", icon: Sliders, minRole: "viewer" as const },
  { to: "/ops", label: "Ops & Keys", icon: Activity, minRole: "admin" as const },
];

export function Layout() {
  const { principal, disconnect, hasMinRole } = useAuth();
  const readyQuery = useQuery({
    queryKey: ["ready"],
    queryFn: api.getReady,
    refetchInterval: 30_000,
    retry: false,
  });

  const approvalsQuery = useQuery({
    queryKey: ["pending-approvals-badge"],
    queryFn: api.listPendingApprovals,
    enabled: Boolean(principal),
    refetchInterval: 15_000,
  });

  const pendingCount = approvalsQuery.data?.length ?? 0;

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/80 bg-slate-900/70">
        <div className="flex items-center gap-2.5 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
            <Send className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">ProspectIQ</div>
            <div className="text-[11px] text-slate-400">Level 8 Capstone</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.filter((item) => hasMinRole(item.minRole)).map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `flex items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? "bg-indigo-600/20 text-indigo-300"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                  }`
                }
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4" />
                  {item.label}
                </span>
                {item.to === "/approvals" && pendingCount > 0 && (
                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-xs font-semibold text-amber-300">
                    {pendingCount}
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/80 p-4 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-slate-400">API Readiness</span>
            <span
              className={`inline-flex items-center gap-1.5 font-medium ${
                readyQuery.isSuccess ? "text-emerald-400" : "text-rose-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  readyQuery.isSuccess ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {readyQuery.isSuccess ? "Ready" : "Offline"}
            </span>
          </div>

          {principal && (
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="truncate font-medium text-slate-200">{principal.principal_id}</div>
              <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                <span>Role: {principal.role}</span>
                <span>Tenant: {principal.tenant_id}</span>
              </div>
              {principal.auth_enabled && (
                <button
                  type="button"
                  onClick={disconnect}
                  className="mt-2 flex w-full items-center justify-center gap-1.5 rounded-md border border-slate-700 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                >
                  <LogOut className="h-3 w-3" />
                  Disconnect
                </button>
              )}
            </div>
          )}
        </div>
      </aside>

      <main className="min-w-0 flex-1 overflow-y-auto p-6 lg:p-8">
        <Outlet />
      </main>
    </div>
  );
}
