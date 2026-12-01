const QUOTA_LIMIT = "subscription_sharing_usage_limit_exceeded";

export function createQuotaFallback({ chatgpt, policy, profileId, onSwitch }) {
  const active = new Set();
  let switching;
  let switchAttempted = false;

  const accountSlot = () => {
    if (policy && profileId === policy.primaryProfileId) return "primary";
    if (policy && profileId === policy.fallbackProfileId) return "fallback";
    return "active";
  };

  const track = (attempt) => {
    const work = Promise.resolve().then(() => attempt(accountSlot()));
    active.add(work);
    return work.finally(() => active.delete(work));
  };

  const selectFallback = async () => {
    // selectProfile aborts all SDK requests. Wait for primary attempts to settle.
    await Promise.allSettled([...active]);
    const current = await chatgpt.getSession();
    if (current.profileId !== policy.primaryProfileId) return;
    const profiles = await chatgpt.listProfiles();
    const fallback = profiles.find(profile => profile.id === policy.fallbackProfileId);
    if (!fallback || fallback.status !== "connected" || !fallback.sharing) return;
    const selected = await chatgpt.selectProfile(fallback.id);
    if (selected.profileId !== fallback.id || selected.status !== "connected" || !selected.sharing) return;
    profileId = selected.profileId;
    onSwitch?.();
  };

  return async (attempt, { enabled, signal, canReplay, onReplay }) => {
    if (switching) await switching;
    signal.throwIfAborted();
    const initial = profileId;
    try {
      return await track(attempt);
    } catch (error) {
      if (!enabled || !policy || initial !== policy.primaryProfileId ||
          error?.code !== QUOTA_LIMIT || error.status !== 429 || !canReplay()) throw error;
      signal.throwIfAborted();
      if (!switching && !switchAttempted) {
        switchAttempted = true;
        switching = selectFallback().catch(() => {}).finally(() => { switching = undefined; });
      }
      if (switching) await switching;
      if (profileId !== policy.fallbackProfileId) throw error;
      signal.throwIfAborted();
      onReplay();
      return track(attempt);
    }
  };
}
