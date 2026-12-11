import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ConnectModal } from "./components/ConnectModal";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { CampaignsPage } from "./pages/CampaignsPage";
import { SessionDetailPage } from "./pages/SessionDetailPage";
import { ApprovalsPage } from "./pages/ApprovalsPage";
import { OutreachPage } from "./pages/OutreachPage";
import { IcpProfilesPage } from "./pages/IcpProfilesPage";
import { OpsAdminPage } from "./pages/OpsAdminPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      retry: 1,
    },
  },
});

function AppShell() {
  const { isLoading, needsAuthModal } = useAuth();

  if (isLoading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-950 text-sm text-slate-400">
        Connecting to ProspectIQ...
      </div>
    );
  }

  return (
    <>
      {needsAuthModal && <ConnectModal />}
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/campaigns" element={<CampaignsPage />} />
          <Route path="/sessions/:sessionId" element={<SessionDetailPage />} />
          <Route path="/approvals" element={<ApprovalsPage />} />
          <Route path="/outreach" element={<OutreachPage />} />
          <Route path="/icp-profiles" element={<IcpProfilesPage />} />
          <Route path="/ops" element={<OpsAdminPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <BrowserRouter>
          <AppShell />
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>
  );
}

export default App;
