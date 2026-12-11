import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { ConnectModal } from "../components/ConnectModal";
import { ApprovalModal } from "../components/ApprovalModal";
import { parseSseFrame } from "../api/sse";

describe("ProspectIQ Level 8 Frontend", () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("parses authenticated SSE frames safely without losing multi-field JSON payloads", () => {
    const raw =
      'id: step:0\nevent: step_recorded\ndata: {"step_index":0,"prompt_tokens":120}\n';
    const parsed = parseSseFrame(raw);
    expect(parsed).toEqual({
      id: "step:0",
      event: "step_recorded",
      data: { step_index: 0, prompt_tokens: 120 },
    });
    expect(parseSseFrame(": keepalive\n")).toBeNull();
  });

  it("treats 401 on initial /api/auth/me boot probe cleanly as opening Sign In modal without error banner", async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url === "/api/auth/bootstrap-status") {
        return Promise.resolve(
          new Response(JSON.stringify({ has_users: true, auth_enabled: true }), { status: 200 }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({ detail: "Not authenticated" }), { status: 401 }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <AuthProvider>
        <ConnectModal />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Sign In to ProspectIQ")).toBeInTheDocument();
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "Password123!" } });

    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          access_token: "jwt-token-xyz",
          token_type: "bearer",
          expires_in: 28800,
          principal: {
            principal_id: "admin",
            role: "admin",
            tenant_id: "default",
            auth_method: "jwt",
            auth_enabled: true,
          },
        }),
        { status: 200 },
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: "Sign In" }));
    await waitFor(() => {
      expect(sessionStorage.getItem("prospectiq_auth_creds")).toContain("jwt-token-xyz");
    });
  });

  it("shows initial admin setup when bootstrap-status reports has_users=false", async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url === "/api/auth/bootstrap-status") {
        return Promise.resolve(
          new Response(JSON.stringify({ has_users: false, auth_enabled: true }), { status: 200 }),
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify({ detail: "Not authenticated" }), { status: 401 }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <AuthProvider>
        <ConnectModal />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Create Initial Admin Account")).toBeInTheDocument();
    });
  });

  it("allows reviewer to revise arguments and submit HITL approval cleanly", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ status: "COMPLETED" }), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onCompleted = vi.fn();

    const qc = new QueryClient();
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <ApprovalModal
            item={{
              tool_execution_id: "exec_1",
              task_id: "task_1",
              session_id: "sess_1",
              session_title: "Acme Review",
              company_name: "Acme Corp",
              task_goal: "Send outreach",
              tool_name: "send_outreach_email",
              tool_call_id: "call_1",
              input_arguments: {
                recipient_email: "old@acme.test",
                subject: "Original Subject",
                body: "Original body.",
                channel: "email",
              },
              permission_level: "write_action",
              approval_status: "PENDING",
              step_index: 0,
              created_at: new Date().toISOString(),
            }}
            onClose={() => {}}
            onCompleted={onCompleted}
          />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    fireEvent.change(screen.getByLabelText("Subject Line"), {
      target: { value: "Edited Subject" },
    });
    fireEvent.click(screen.getByText("Approve & Dispatch"));

    await waitFor(() => {
      expect(onCompleted).toHaveBeenCalledTimes(1);
    });
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/tasks/task_1/approve");
    const sent = JSON.parse(String(init.body));
    expect(sent.modified_arguments.subject).toBe("Edited Subject");
  });
});
