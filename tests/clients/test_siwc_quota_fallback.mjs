import assert from "node:assert/strict";
import test from "node:test";
import { createQuotaFallback } from "../../scripts/siwc-quota-fallback.mjs";

const limit = { code: "subscription_sharing_usage_limit_exceeded", status: 429 };
const opts = () => ({
  enabled: true, signal: new AbortController().signal, canReplay: () => true, onReplay() {},
});
const defer = () => {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
};

function fake() {
  let profileId = "primary";
  const switches = [];
  const chatgpt = {
    getSession: async () => ({ profileId }),
    listProfiles: async () => [{ id: "fallback", status: "connected", sharing: true }],
    async selectProfile(id) {
      switches.push(id);
      profileId = id;
      return { profileId, status: "connected", sharing: true };
    },
  };
  const run = createQuotaFallback({
    chatgpt, profileId,
    policy: { primaryProfileId: "primary", fallbackProfileId: "fallback" },
  });
  return { run, switches };
}

test("drains primary requests and serializes selection under simultaneous quota refusals", async () => {
  const { run, switches } = fake();
  const held = defer();
  const entered = defer();
  const running = run(async slot => {
    assert.equal(slot, "primary");
    entered.resolve();
    await held.promise;
    return "primary-completion";
  }, opts());
  await entered.promise;
  const attempts = [];
  let replays = 0;
  const denied = () => run(async slot => {
    attempts.push(slot);
    if (slot === "primary") throw limit;
    return "fallback-completion";
  }, { ...opts(), onReplay() { replays++; } });
  const first = denied();
  const second = denied();
  await new Promise(done => setImmediate(done));
  assert.deepEqual(switches, []);
  const afterQuota = run(async slot => slot, opts());
  held.resolve();
  assert.deepEqual(await Promise.all([running, first, second, afterQuota]),
    ["primary-completion", "fallback-completion", "fallback-completion", "fallback"]);
  assert.deepEqual(attempts, ["primary", "primary", "fallback", "fallback"]);
  assert.deepEqual(switches, ["fallback"]);
  assert.equal(replays, 2);
});

test("ignores overloads, generic rate limits, and requests that cannot be replayed", async () => {
  const { run, switches } = fake();
  for (const [error, options] of [
    [{ status: 200, code: "server_is_overloaded" }, opts()],
    [{ status: 429, code: "rate_limit_exceeded" }, opts()],
    [limit, { ...opts(), enabled: false }],
    [limit, { ...opts(), canReplay: () => false }],
  ]) {
    await assert.rejects(run(async () => { throw error; }, options), caught => caught === error);
  }
  assert.deepEqual(switches, []);
});

test("replays once and leaves further fallback refusals to the caller", async () => {
  const { run, switches } = fake();
  const attempts = [];
  await assert.rejects(run(async slot => { attempts.push(slot); throw limit; }, opts()),
    caught => caught === limit);
  await assert.rejects(run(async slot => { attempts.push(slot); throw limit; }, opts()),
    caught => caught === limit);
  assert.deepEqual(switches, ["fallback"]);
  assert.deepEqual(attempts, ["primary", "fallback", "fallback"]);
});
