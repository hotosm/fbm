import { oauthHandleRedirectIfPresent, oauthLoginUrl } from "@huggingface/hub";

declare global {
  interface Window {
    // set on a Hugging Face Space with hf_oauth
    huggingface?: { variables: { OAUTH_CLIENT_ID?: string; OAUTH_SCOPES?: string } };
  }
}

export interface Auth {
  readonly token: string;
  readonly name: string; // the reviewer's Hugging Face username, stored with their reviews
  readonly expires: number | null; // epoch ms
}

const STORED = "golden-set-auth";
const ORG = "6ababa24689266b0fbb7408d"; // LundAISociety: the token may write the org's repo

const onSpace = (): boolean => !!window.huggingface?.variables.OAUTH_CLIENT_ID;

function stored(): Auth | null {
  const a = JSON.parse(localStorage.getItem(STORED) ?? "null") as Auth | null;
  return a && (a.expires === null || a.expires > Date.now()) ? a : null;
}

// the signed-in reviewer: on a Space from the OAuth redirect, locally from an access token asked once; null: not signed in
export async function signIn(): Promise<Auth | null> {
  if (onSpace()) {
    const r = await oauthHandleRedirectIfPresent();
    if (r) {
      const a = {
        token: r.accessToken,
        name: r.userInfo.preferred_username,
        expires: r.accessTokenExpiresAt.getTime(),
      };
      localStorage.setItem(STORED, JSON.stringify(a));
      history.replaceState(null, "", location.pathname); // drop the code from the address
    }
    return stored();
  }
  const a = stored();
  if (a) return a;
  const token = (window.prompt("A Hugging Face access token that can write the golden set's repo:") ?? "").trim();
  if (!token) return null;
  const res = await fetch("https://huggingface.co/api/whoami-v2", { headers: { Authorization: `Bearer ${token}` } });
  if (!res.ok) throw new Error(`the token was refused: ${res.status}`);
  const me = { token, name: ((await res.json()) as { name: string }).name, expires: null };
  localStorage.setItem(STORED, JSON.stringify(me));
  return me;
}

// off a Space, reloading asks for a token again
export async function logIn(): Promise<void> {
  if (!onSpace()) {
    window.location.reload();
    return;
  }
  const url = await oauthLoginUrl({ scopes: window.huggingface?.variables.OAUTH_SCOPES ?? "" });
  window.location.href = `${url}&prompt=consent&orgIds=${ORG}`;
}

export function signOut(): void {
  localStorage.removeItem(STORED);
  window.location.reload();
}
