// Run a stdio-connected RLM worker with the existing locally authorized SIWC account.
// electron scripts/siwc-broker.mjs DEVKIT_DIRECTORY -- COMMAND [ARG ...]
import { app, safeStorage } from "electron";
import { AsyncLocalStorage } from "node:async_hooks";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { createQuotaFallback } from "./siwc-quota-fallback.mjs";

const localKeyrings = new Set(["gnome_libsecret", "kwallet", "kwallet5", "kwallet6"]);
const encryptionAvailable = () => safeStorage.isEncryptionAvailable() &&
  (process.platform !== "linux" || localKeyrings.has(safeStorage.getSelectedStorageBackend()));
const report = (record) => process.stdout.write(JSON.stringify(record) + "\n");
const allowed = new Set(["model", "input", "instructions", "reasoning", "store", "stream"]);
const same = (left, right) => {
  const normalize = (value) => Object.fromEntries(Object.keys(value).sort().map((key) => [key, value[key]]));
  return JSON.stringify(normalize(left)) === JSON.stringify(normalize(right));
};

async function run() {
  const [devkit, delimiter, command, ...args] = process.argv.slice(2);
  if (!devkit || delimiter !== "--" || !command) {
    throw new Error("Usage: siwc-broker.mjs DEVKIT_DIRECTORY -- COMMAND [ARG ...]");
  }

  await app.whenReady();
  if (!encryptionAvailable()) throw new Error("The local credential keyring is unavailable");
  const entry = resolve(devkit, "packages/local/dist/index.js");
  const { ChatGPTError, createChatGPT } = await import(pathToFileURL(entry));
  const storageDir = join(homedir(), ".config", "rlm-siwc");
  const chatgpt = createChatGPT({
    appName: "RLM Supervised Recursion", appId: "rlm-supervised-recursion", redirectPort: 0,
    sendHostId: true, storageDir,
    credentialEncryption: {
      id: "electron-safe-storage", isAvailable: encryptionAvailable,
      encrypt: value => safeStorage.encryptString(value),
      decrypt: value => safeStorage.decryptString(Buffer.from(value)),
    },
  });
  const session = await chatgpt.getSession();
  if (session.status !== "connected" || !session.sharing) {
    throw new Error("An authorized SIWC account with plan sharing is required");
  }

  let policy;
  try {
    const saved = JSON.parse(await readFile(join(storageDir, "rlm-quota-fallback.json"), "utf8"));
    if (typeof saved.primaryProfileId === "string" && saved.primaryProfileId &&
        typeof saved.fallbackProfileId === "string" && saved.fallbackProfileId &&
        saved.primaryProfileId !== saved.fallbackProfileId) policy = saved;
  } catch (error) {
    if (error.code !== "ENOENT") report({ type: "siwc_quota_policy_unavailable" });
  }
  const withQuotaFallback = createQuotaFallback({
    chatgpt, policy, profileId: session.profileId,
    onSwitch: () => report({ type: "siwc_quota_fallback", reason: "subscription_sharing_usage_limit_exceeded" }),
  });

  const worker = spawn(command, args, { stdio: ["pipe", "pipe", "inherit"] });
  worker.stdin.on("error", () => {});
  const exited = once(worker, "close");
  const directFetch = globalThis.fetch;
  const calls = new Map();
  const context = new AsyncLocalStorage();
  const send = (message) => {
    if (!worker.stdin.destroyed) worker.stdin.write(JSON.stringify(message) + "\n");
  };
  globalThis.fetch = async (target, init) => {
    if (String(target) !== "https://api.openai.com/v1/responses") return directFetch(target, init);
    const call = context.getStore();
    if (!call || call.sent || init.method !== "POST") {
      throw new Error("Unexpected SIWC inference request");
    }
    // The worker sends the signed request through its proxy. Compare the SDK's
    // payload first, then carry over the caller's exact supported settings.
    const expected = { ...call.payload };
    delete expected.reasoning;
    if (!same(JSON.parse(init.body), expected)) throw new Error("SIWC request settings changed");
    const authorization = new Headers(init.headers).get("authorization");
    if (!authorization?.startsWith("Bearer ")) throw new Error("Missing SIWC authorization");
    init.signal.throwIfAborted();
    call.sent = true;
    return new Promise((resolveResponse, reject) => {
      const abort = () => {
        call.takeResponse = undefined;
        reject(init.signal.reason);
      };
      init.signal.addEventListener("abort", abort, { once: true });
      call.takeResponse = (reply) => {
        call.takeResponse = undefined;
        init.signal.removeEventListener("abort", abort);
        call.reportedUsage = reply.reportedUsage;
        call.upstream = {
          status: reply.status, request_id: reply.requestId, content_type: reply.contentType,
          attempts: reply.attempts, transport_failures: reply.failures,
          requested_reasoning: reply.requestedReasoning, effective_reasoning: reply.effectiveReasoning,
          account_slot: call.accountSlot, ...(call.quotaPrevious ? { quota_previous: call.quotaPrevious } : {}),
        };
        if (reply.transportError) {
          reject(new Error("SIWC proxy request failed"));
          return;
        }
        const headers = new Headers();
        if (reply.contentType) headers.set("content-type", reply.contentType);
        if (reply.requestId) headers.set("x-request-id", reply.requestId);
        resolveResponse(new Response(new TextEncoder().encode(reply.body), { status: reply.status, headers }));
      };
      send({ type: "wire_request", id: call.id, authorization });
    });
  };

  const answer = async (call) => {
    let result;
    try {
      let usage = null;
      const { model, input, instructions } = call.payload;
      if (Object.keys(call.payload).some(key => !allowed.has(key)) ||
          call.payload.store !== false || call.payload.stream !== true) {
        throw new ChatGPTError("unsupported_siwc_request", "Unexpected SIWC request fields");
      }
      const signal = AbortSignal.timeout(Math.max(1, Math.min(180_000, Math.floor(call.timeout * 1000))));
      let hasOutput = false;
      const { text } = await withQuotaFallback(accountSlot => {
        call.accountSlot = accountSlot;
        return chatgpt.streamResponse({
          model, input, instructions, signal,
          onDelta(delta) { if (delta) hasOutput = true; },
          onUsage(value) { usage = value; },
        });
      }, {
        enabled: call.quota_fallback === true,
        signal,
        canReplay: () => !hasOutput && usage == null && call.reportedUsage == null,
        onReplay() {
          call.quotaPrevious = call.upstream;
          call.sent = false;
          call.upstream = undefined;
          call.reportedUsage = undefined;
        },
      });
      result = { text, usage: usage ?? call.reportedUsage ?? null };
    } catch (error) {
      result = { usage: call.reportedUsage ?? null, error: error instanceof ChatGPTError ? error.toJSON() :
        { code: "broker_error", message: "The local SIWC broker failed" } };
    }
    send({ id: call.id, ...result, upstream: call.upstream });
    calls.delete(call.id);
  };

  try {
    for await (const line of createInterface({ input: worker.stdout, crlfDelay: Infinity })) {
      const message = JSON.parse(line);
      if (message.type === "inference") {
        if (typeof message.id !== "string" || calls.has(message.id)) {
          throw new Error("Invalid SIWC request ID");
        }
        calls.set(message.id, message);
        message.work = context.run(message, () => answer(message));
        continue;
      }
      if (message.type === "wire_response") {
        calls.get(message.id)?.takeResponse?.(message);
        continue;
      }
      if (message.type === "finished") worker.stdin.end();
      report(message);
    }
    const pending = [...calls.values()];
    for (const call of pending) call.takeResponse?.({ transportError: "worker_closed" });
    await Promise.all(pending.map(call => call.work));
    const [status] = await exited;
    return status ?? 1;
  } finally {
    globalThis.fetch = directFetch;
    if (worker.exitCode === null) worker.kill();
  }
}

void run().then(code => app.exit(code), () => {
  process.stderr.write("SIWC broker could not run the worker. Check its command and local authorization.\n");
  app.exit(1);
});
