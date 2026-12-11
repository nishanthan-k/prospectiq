import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  api,
  ApiError,
  getStoredCredentials,
  registerUnauthorizedHandler,
  setStoredCredentials,
  type AuthMethodType,
} from "../api/client";
import { ROLE_LEVELS, type RbacRole, type WhoAmIResponse } from "../api/types";

interface AuthContextValue {
  principal: WhoAmIResponse | null;
  isLoading: boolean;
  needsAuthModal: boolean;
  connect: (method: AuthMethodType, token: string) => Promise<void>;
  loginWithPassword: (username: string, password: string) => Promise<void>;
  bootstrapAdmin: (username: string, password: string, email?: string) => Promise<void>;
  disconnect: () => void;
  hasMinRole: (role: RbacRole) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [principal, setPrincipal] = useState<WhoAmIResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [needsAuthModal, setNeedsAuthModal] = useState(false);

  const probeAuth = useCallback(async () => {
    setIsLoading(true);
    try {
      const me = await api.whoAmI(getStoredCredentials());
      setPrincipal(me);
      setNeedsAuthModal(false);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setStoredCredentials(null);
      }
      setPrincipal(null);
      setNeedsAuthModal(true);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    registerUnauthorizedHandler(() => {
      setStoredCredentials(null);
      setPrincipal(null);
      setNeedsAuthModal(true);
    });
    void probeAuth();
    return () => registerUnauthorizedHandler(null);
  }, [probeAuth]);

  const connect = useCallback(async (method: AuthMethodType, token: string) => {
    const creds = { method, token: token.trim() };
    const me = await api.whoAmI(creds);
    setStoredCredentials(creds);
    setPrincipal(me);
    setNeedsAuthModal(false);
  }, []);

  const loginWithPassword = useCallback(async (username: string, password: string) => {
    const res = await api.loginWithPassword({ username, password });
    setStoredCredentials({ method: "bearer", token: res.access_token });
    setPrincipal(res.principal);
    setNeedsAuthModal(false);
  }, []);

  const bootstrapAdmin = useCallback(
    async (username: string, password: string, email?: string) => {
      const res = await api.bootstrapAdmin({ username, password, email });
      setStoredCredentials({ method: "bearer", token: res.access_token });
      setPrincipal(res.principal);
      setNeedsAuthModal(false);
    },
    [],
  );

  const disconnect = useCallback(() => {
    setStoredCredentials(null);
    void probeAuth();
  }, [probeAuth]);

  const hasMinRole = useCallback(
    (minimum: RbacRole) => {
      if (!principal) return false;
      return (ROLE_LEVELS[principal.role] ?? 0) >= ROLE_LEVELS[minimum];
    },
    [principal],
  );

  return (
    <AuthContext.Provider
      value={{
        principal,
        isLoading,
        needsAuthModal,
        connect,
        loginWithPassword,
        bootstrapAdmin,
        disconnect,
        hasMinRole,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
