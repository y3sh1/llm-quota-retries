'use strict';

// Real-inference study client. Admission observes HTTP evidence only; it never
// reads backend lifecycle logs, task gold answers, or future service duration.
const http = require('node:http');
const now = () => Number(process.hrtime.bigint()) / 1e6;
const sleep = milliseconds => new Promise(resolve => setTimeout(resolve, Math.max(1, Math.ceil(milliseconds))));

async function waitUntil(absolute) {
  // One monotonic reference, with a final recheck. No performance/hrtime
  // conversion and no busy polling that could compete with real inference.
  while (now() < absolute) await sleep(absolute - now());
}

function uniform(seed, original, attempt, purpose = 4) {
  let bits = (seed ^ Math.imul(original + 1, 0x9e3779b9) ^
    Math.imul(attempt + 1, 0x85ebca6b) ^ Math.imul(purpose, 0xc2b2ae35)) >>> 0;
  bits = Math.imul(bits ^ (bits >>> 16), 0x7feb352d);
  bits = Math.imul(bits ^ (bits >>> 15), 0x846ca68b);
  return (((bits ^ (bits >>> 16)) >>> 0) + .5) / 4294967296;
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  }
  return value;
}

function score(content, gold) {
  // Exact JSON semantics, object-key order ignored, array order/types retained.
  // An optional whole-answer ```json ... ``` fence is accepted. No prose or
  // substring extraction is accepted; no LLM judges its own answer.
  let text = typeof content === 'string' ? content.trim() : '';
  const fenced = /^```(?:json)?\s*\n?([\s\S]*?)\n?```$/i.exec(text);
  if (fenced) text = fenced[1].trim();
  try {
    const parsed = JSON.parse(text);
    return { correct: JSON.stringify(canonical(parsed)) === JSON.stringify(canonical(gold)), parsed,
      scoring: 'exact-json-with-optional-whole-answer-fence', parseError: null };
  } catch (error) {
    return { correct: false, parsed: null, scoring: 'exact-json-with-optional-whole-answer-fence',
      parseError: error.message };
  }
}

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

function requireValue(condition, message) {
  if (!condition) throw new Error(message);
}

async function run(message) {
  const { config: supplied, seed, epoch, port, arrivals, tasks, policy } = message;
  const config = {
    maxAttempts: 3, pollIntervalMs: 50, clientCap: 2, clientQueueSlots: 32,
    retryCreditPerOriginal: .2, retryCreditCap: 10, backoffBaseMs: 100,
    backoffCapMs: 1000, networkTimeoutMs: 30000, finalizeTimeoutMs: 30000,
    uncertaintyReplayMs: 250, ...supplied,
  };
  requireValue(['jitter', 'budget', 'bulkhead', 'coordinator'].includes(policy), 'Unknown policy');
  for (const key of ['deadlineMs', 'attemptTimeoutMs', 'pollIntervalMs', 'clientCap', 'clientQueueSlots',
    'retryCreditPerOriginal', 'retryCreditCap', 'backoffBaseMs', 'backoffCapMs', 'maxAttempts']) {
    requireValue(Number.isFinite(config[key]) && config[key] >= 0, `Invalid ${key}`);
  }
  requireValue(config.deadlineMs > 0 && config.attemptTimeoutMs > 0 && config.pollIntervalMs > 0 &&
    Number.isInteger(config.clientCap) && config.clientCap > 0 && Number.isInteger(config.maxAttempts) &&
    config.maxAttempts > 0 && Number.isInteger(config.clientQueueSlots), 'Invalid timing/cap configuration');
  requireValue(Number.isInteger(seed) && Number.isFinite(epoch) && Number.isInteger(port), 'Invalid trial identity');
  const controlled = policy === 'bulkhead' || policy === 'coordinator';
  const coordinated = policy === 'coordinator';
  const agent = new http.Agent({ keepAlive: true, maxSockets: Infinity });
  const at = () => now() - epoch;
  const outcomes = [];
  const attempts = [];
  const posts = [];
  const gets = [];
  const budgetLedger = [];
  const slotLedger = [];
  const quotaLedger = [];
  const reservations = [];
  const contexts = new Map();
  const operations = new Map();
  const monitors = new Set();
  const pendingNetwork = new Set();
  const physicalSlots = new Set();
  const slotQueue = [];
  const quotaQueue = [];
  const outstandingReservations = new Map();
  const finalization = deferred();
  const fatal = deferred();
  let fatalError = null;
  let finalized = false;
  let credits = 0;
  let budgetDenied = 0;
  let clientQueueDenied = 0;
  let clientQueueExpired = 0;
  let quotaWaitExpired = 0;
  let physicalPeak = 0;
  let pendingNetworkPeak = 0;
  let quotaTimer;
  let quotaSequence = 0;
  let cooldownUntil = -Infinity;
  let lastQuotaUpdate = now();
  let requestTokens = config.requestBucketCapacity;
  let tokenTokens = config.tokenBucketCapacity;
  let quotaWaitMs = 0;
  let quotaWaitCount = 0;
  let request429 = 0;
  let token429 = 0;
  let other429 = 0;

  function fail(error) {
    if (fatalError) return;
    fatalError = error instanceof Error ? error : new Error(String(error));
    fatal.resolve(fatalError);
  }

  function keyFor(opId, attempt) { return `${opId}/${attempt}`; }
  function authKey(key) {
    if (key === 'study-key-a' || key === 'a' || key === 0) return 'study-key-a';
    if (key === 'study-key-b' || key === 'b' || key === 1) return 'study-key-b';
    throw new Error(`Unknown synthetic API key tag ${JSON.stringify(key)}`);
  }

  function network(method, path, body, apiKey, record) {
    record.method = method;
    record.path = path;
    record.sentMs = at();
    record.status = null;
    record.responseMs = null;
    record.error = null;
    record.body = null;
    const payload = body === undefined ? null : Buffer.from(JSON.stringify(body));
    record.requestBytes = payload?.length ?? 0;
    let promise;
    promise = new Promise(resolve => {
      let settled = false;
      function finish(error, response, buffer) {
        if (settled) return;
        settled = true;
        record.responseMs = at();
        record.error = error ? String(error.message ?? error) : null;
        record.status = response?.statusCode ?? null;
        record.responseBytes = buffer?.length ?? 0;
        if (buffer?.length) {
          const text = buffer.toString('utf8');
          try { record.body = JSON.parse(text); }
          catch { record.body = { unparsed: text }; }
        }
        const header = response?.headers['retry-after'];
        const seconds = header === undefined ? NaN : Number(header);
        record.retryAfterMs = Number.isFinite(seconds) ? Math.max(0, seconds * 1000) : null;
        resolve(record);
      }
      const request = http.request({ host: '127.0.0.1', port, agent, method, path,
        headers: { Authorization: `Bearer ${apiKey}`, ...(payload ? {
          'Content-Type': 'application/json', 'Content-Length': String(payload.length),
        } : {}) } }, response => {
        const chunks = [];
        response.on('data', chunk => chunks.push(chunk));
        response.on('end', () => finish(null, response, Buffer.concat(chunks)));
        response.on('error', error => finish(error, response));
        response.on('aborted', () => finish(new Error('Response aborted'), response));
      });
      request.on('error', error => finish(error));
      request.setTimeout(config.networkTimeoutMs, () => request.destroy(new Error('Network safety timeout')));
      if (payload) request.write(payload);
      request.end();
    }).finally(() => pendingNetwork.delete(promise));
    pendingNetwork.add(promise);
    pendingNetworkPeak = Math.max(pendingNetworkPeak, pendingNetwork.size);
    return promise;
  }

  function creditOriginal(opId) {
    const before = credits;
    credits = Math.min(config.retryCreditCap, credits + config.retryCreditPerOriginal);
    budgetLedger.push({ sequence: budgetLedger.length, atMs: at(), opId, kind: 'offered-credit', before, after: credits });
  }

  function debitRetry(opId, attempt) {
    if (!attempt || policy === 'jitter') return true;
    const before = credits;
    if (credits + 1e-12 < 1) {
      budgetDenied++;
      budgetLedger.push({ sequence: budgetLedger.length, atMs: at(), opId, attempt,
        kind: 'retry-denied', before, after: credits });
      return false;
    }
    credits -= 1;
    budgetLedger.push({ sequence: budgetLedger.length, atMs: at(), opId, attempt,
      kind: 'retry-debit', before, after: credits });
    return true;
  }

  function admitSlots() {
    while (physicalSlots.size < config.clientCap && slotQueue.length) {
      const entry = slotQueue.shift();
      if (!entry.active) continue;
      entry.active = false;
      clearTimeout(entry.timer);
      if (now() >= entry.due) {
        clientQueueExpired++;
        slotLedger.push({ atMs: at(), key: entry.key, kind: 'queue-expired' });
        entry.resolve(false);
      } else {
        physicalSlots.add(entry.key);
        physicalPeak = Math.max(physicalPeak, physicalSlots.size);
        slotLedger.push({ atMs: at(), key: entry.key, kind: 'acquire', size: physicalSlots.size });
        entry.resolve(true);
      }
    }
  }

  function acquireSlot(key, due) {
    if (!controlled) return Promise.resolve(true);
    if (now() >= due) return Promise.resolve(false);
    if (physicalSlots.size < config.clientCap && !slotQueue.length) {
      physicalSlots.add(key);
      physicalPeak = Math.max(physicalPeak, physicalSlots.size);
      slotLedger.push({ atMs: at(), key, kind: 'acquire', size: physicalSlots.size });
      return Promise.resolve(true);
    }
    if (slotQueue.length >= config.clientQueueSlots) {
      clientQueueDenied++;
      slotLedger.push({ atMs: at(), key, kind: 'queue-denied' });
      return Promise.resolve(false);
    }
    return new Promise(resolve => {
      const entry = { key, due, resolve, active: true, timer: null };
      function expire() {
        if (!entry.active) return;
        if (now() < due) { entry.timer = setTimeout(expire, Math.ceil(due - now())); return; }
        entry.active = false;
        slotQueue.splice(slotQueue.indexOf(entry), 1);
        clientQueueExpired++;
        slotLedger.push({ atMs: at(), key, kind: 'queue-expired' });
        resolve(false);
      }
      entry.timer = setTimeout(expire, Math.max(1, Math.ceil(due - now())));
      slotQueue.push(entry);
      slotLedger.push({ atMs: at(), key, kind: 'enqueue', waiting: slotQueue.length });
    });
  }

  function releaseSlot(key, reason) {
    if (!controlled || !physicalSlots.delete(key)) return;
    slotLedger.push({ atMs: at(), key, kind: 'release', reason, size: physicalSlots.size });
    admitSlots();
  }

  function refillQuota() {
    const current = now();
    const seconds = Math.max(0, current - lastQuotaUpdate) / 1000;
    requestTokens = Math.min(config.requestBucketCapacity, requestTokens + seconds * config.requestRefillPerSecond);
    tokenTokens = Math.min(config.tokenBucketCapacity, tokenTokens + seconds * config.tokenRefillPerSecond);
    lastQuotaUpdate = current;
  }

  function recordQuota(event) {
    quotaLedger.push({ ...event, refillAtMs: lastQuotaUpdate - epoch,
      requestTokens, tokenTokens });
  }

  function pumpQuota() {
    if (!coordinated || finalized) return;
    clearTimeout(quotaTimer);
    refillQuota();
    while (quotaQueue.length) {
      const entry = quotaQueue[0];
      const current = now();
      if (current >= entry.due) {
        quotaQueue.shift();
        quotaWaitExpired++;
        quotaWaitMs += current - entry.began;
        recordQuota({ atMs: at(), key: entry.key, kind: 'wait-expired' });
        entry.resolve(null);
        continue;
      }
      if (current >= cooldownUntil && requestTokens + 1e-10 >= 1 && tokenTokens + 1e-10 >= entry.estimate) {
        quotaQueue.shift();
        requestTokens -= 1;
        tokenTokens -= entry.estimate;
        quotaWaitMs += current - entry.began;
        const reservation = { id: quotaSequence++, key: entry.key, estimate: entry.estimate,
          reservedMs: at(), sent: false, settledMs: null, settlement: null, actualUsage: null };
        reservations.push(reservation);
        outstandingReservations.set(entry.key, reservation);
        recordQuota({ atMs: at(), key: entry.key, kind: 'reserve', estimate: entry.estimate,
          requestTokens, tokenTokens, outstanding: outstandingReservations.size });
        entry.resolve(reservation);
        continue;
      }
      const requestWait = requestTokens >= 1 ? 0 : (1 - requestTokens) / config.requestRefillPerSecond * 1000;
      const tokenWait = tokenTokens >= entry.estimate ? 0 : (entry.estimate - tokenTokens) / config.tokenRefillPerSecond * 1000;
      const wait = Math.max(1, Math.min(entry.due - current,
        Math.max(cooldownUntil - current, requestWait, tokenWait, 1)));
      quotaTimer = setTimeout(pumpQuota, Math.ceil(wait));
      return;
    }
  }

  function reserveQuota(key, estimate, due) {
    if (!coordinated) return Promise.resolve(null);
    if (now() >= due) return Promise.resolve(null);
    quotaWaitCount++;
    return new Promise(resolve => {
      quotaQueue.push({ key, estimate, due, resolve, began: now() });
      recordQuota({ atMs: at(), key, kind: 'enqueue', estimate, waiting: quotaQueue.length });
      pumpQuota();
    });
  }

  function settleQuota(ctx, reason, usage, explicitNoGeneration = false) {
    if (!coordinated) return;
    const reservation = outstandingReservations.get(ctx.key);
    if (!reservation) return;
    refillQuota();
    let refund = 0;
    if (!reservation.sent) {
      requestTokens = Math.min(config.requestBucketCapacity, requestTokens + 1);
      refund = reservation.estimate;
    } else if (explicitNoGeneration) {
      refund = reservation.estimate;
    } else if (usage && Number.isFinite(usage.prompt_tokens) && Number.isFinite(usage.completion_tokens)) {
      const actual = usage.prompt_tokens + usage.completion_tokens;
      refund = reservation.estimate - actual;
      reservation.actualUsage = { ...usage };
    }
    // A negative refund charges under-estimation. Actual consumed quota is
    // never refunded. Missing terminal usage conservatively retains all charge.
    tokenTokens = Math.min(config.tokenBucketCapacity, tokenTokens + refund);
    reservation.settledMs = at();
    reservation.settlement = reason;
    reservation.refundTokens = refund;
    outstandingReservations.delete(ctx.key);
    recordQuota({ atMs: at(), key: ctx.key, kind: 'settle', reason, refundTokens: refund,
      requestRefunded: !reservation.sent, requestTokens, tokenTokens,
      outstanding: outstandingReservations.size });
    pumpQuota();
  }

  function notifyAnswer(ctx, body, observedMs) {
    const operation = operations.get(ctx.opId);
    if (!operation || operation.done || operation.answer || epoch + observedMs > operation.due) return;
    const verdict = score(body.content, operation.task.gold);
    operation.answer = { key: ctx.key, attempt: ctx.attempt, observedMs, content: body.content,
      usage: body.usage ?? null, ...verdict };
    operation.answerReady.resolve(operation.answer);
  }

  function completeContext(ctx, body, observedMs, source) {
    if (ctx.terminal) return;
    const noGeneration = ['request_quota', 'token_quota', 'queue'].includes(body.reason) && body.usage == null;
    ctx.terminal = true;
    ctx.record.terminalMs = observedMs;
    ctx.record.terminalStatus = body.status;
    ctx.record.terminalSource = source;
    ctx.record.reason = body.reason ?? null;
    ctx.record.content = body.content ?? null;
    ctx.record.usage = body.usage ?? null;
    ctx.record.noGeneration = noGeneration;
    if (body.status === 'completed') notifyAnswer(ctx, body, observedMs);
    settleQuota(ctx, noGeneration ? 'explicit-no-generation' :
      (body.usage ? 'terminal-actual-usage' : 'terminal-unknown-usage-retained'), body.usage, noGeneration);
    releaseSlot(ctx.key, noGeneration ? 'explicit-rejection' : 'terminal-job-evidence');
    ctx.finished.resolve({ kind: noGeneration ? 'rejected' : body.status, body, observedMs });
  }

  function responseWait(record) {
    const bodyWait = Number(record.body?.waitMs);
    return Math.max(0, Number.isFinite(bodyWait) ? bodyWait : 0, record.retryAfterMs ?? 0);
  }

  function validateIdentity(ctx, body) {
    requireValue(body && body.id === ctx.key && body.opId === ctx.opId && body.attempt === ctx.attempt,
      `Authoritative response identity mismatch for ${ctx.key}`);
  }

  function submit(ctx, replay = false) {
    const record = { sequence: posts.length, opId: ctx.opId, attempt: ctx.attempt,
      key: ctx.key, apiKeyTag: ctx.apiKey.endsWith('-a') ? 'a' : 'b',
      replay, promptTokens: ctx.task.promptTokens, maxOutput: ctx.task.maxOutput };
    posts.push(record);
    ctx.record.postSequences.push(record.sequence);
    ctx.lastPostMs = at();
    ctx.postsInFlight++;
    if (!replay && ctx.reservation) ctx.reservation.sent = true;
    const body = { opId: ctx.opId, attempt: ctx.attempt, prompt: ctx.task.prompt,
      promptTokens: ctx.task.promptTokens, seed: (seed ^ Math.imul(ctx.opId + 1, 0x9e3779b9)) >>> 0,
      maxOutput: ctx.task.maxOutput };
    const promise = network('POST', '/jobs', body, ctx.apiKey, record).then(result => {
      ctx.postsInFlight--;
      if (result.error) {
        ctx.record.transportErrors.push({ atMs: result.responseMs, postSequence: record.sequence, error: result.error });
        return;
      }
      if (result.status === 401 || result.status === 403) throw new Error('Synthetic study authentication failed');
      if (result.status === 429) {
        if (result.body?.reason === 'request_quota') request429++;
        else if (result.body?.reason === 'token_quota') token429++;
        else other429++;
        if (coordinated) {
          cooldownUntil = Math.max(cooldownUntil, now() + responseWait(result));
          recordQuota({ atMs: at(), key: ctx.key, kind: 'project-cooldown',
            cooldownUntilMs: cooldownUntil - epoch, reason: result.body?.reason ?? null });
          pumpQuota();
        }
      }
      if (result.status === 429 || result.status === 503) {
        validateIdentity(ctx, result.body);
        ctx.record.retryNotBeforeMs = Math.max(ctx.record.retryNotBeforeMs ?? 0,
          result.responseMs + responseWait(result));
        completeContext(ctx, { ...result.body, status: 'failed',
          reason: result.body?.reason ?? (result.status === 503 ? 'queue' : 'request_quota'),
          usage: null, content: result.body?.content ?? null }, result.responseMs, 'POST-rejection');
      } else if (result.status === 200 || result.status === 202) {
        validateIdentity(ctx, result.body);
        ctx.record.acknowledgedMs ??= result.responseMs;
        ctx.record.responseId ??= result.body?.id ?? null;
        ctx.known = true;
        if (['completed', 'failed'].includes(result.body?.status)) {
          completeContext(ctx, result.body, result.responseMs, 'POST-terminal');
        }
      } else {
        throw new Error(`Unexpected POST status ${result.status}`);
      }
    }).catch(fail);
    return promise;
  }

  async function monitor(ctx) {
    while (!ctx.terminal && !fatalError && !finalized) {
      const record = { sequence: gets.length, opId: ctx.opId, attempt: ctx.attempt, key: ctx.key,
        apiKeyTag: ctx.apiKey.endsWith('-a') ? 'a' : 'b' };
      gets.push(record);
      const response = await network('GET', `/jobs/${ctx.opId}/${ctx.attempt}`, undefined, ctx.apiKey, record);
      if (ctx.terminal) break;
      if (response.status === 200 && response.body) {
        validateIdentity(ctx, response.body);
        const status = response.body.status;
        requireValue(['queued', 'running', 'completed', 'failed'].includes(status), 'Unknown authoritative job state');
        ctx.known = true;
        ctx.record.responseId ??= response.body.id ?? null;
        ctx.record.firstKnownMs ??= response.responseMs;
        if (status === 'completed' || status === 'failed') {
          if (response.body.reason && responseWait(response) > 0) {
            const wait = responseWait(response);
            ctx.record.retryNotBeforeMs = Math.max(ctx.record.retryNotBeforeMs ?? 0, response.responseMs + wait);
            if (coordinated && ['request_quota', 'token_quota'].includes(response.body.reason)) {
              cooldownUntil = Math.max(cooldownUntil, now() + wait);
              recordQuota({ atMs: at(), key: ctx.key, kind: 'project-cooldown',
                cooldownUntilMs: cooldownUntil - epoch, reason: response.body.reason,
                source: 'GET-rejection-tombstone' });
            }
          }
          completeContext(ctx, response.body, response.responseMs, 'GET-terminal');
          break;
        }
      } else if (response.status === 404) {
        ctx.record.notFoundCount++;
        // Absence is not terminal evidence. Replays are the SAME physical ID,
        // use the same prompt/seed, and never consume another retry credit.
        if (controlled && epoch + at() < ctx.due && ctx.postsInFlight === 0 &&
            at() - ctx.lastPostMs >= config.uncertaintyReplayMs) submit(ctx, true);
      } else if (response.status === 401 || response.status === 403) {
        throw new Error('Synthetic study status authentication failed');
      }
      if (!ctx.terminal) await sleep(config.pollIntervalMs);
    }
  }

  async function createAttempt(operation, index) {
    const key = keyFor(operation.id, index);
    const slotStart = at();
    if (!(await acquireSlot(key, operation.due))) return null;
    let reservation = null;
    if (coordinated) {
      reservation = await reserveQuota(key, operation.task.promptTokens + operation.task.maxOutput, operation.due);
      if (!reservation) { releaseSlot(key, 'quota-wait-expired'); return null; }
    }
    if (now() >= operation.due || operation.answer || !debitRetry(operation.id, index)) {
      if (reservation) settleQuota({ key }, 'unsent-admission-cancelled', null, true);
      releaseSlot(key, 'unsent-admission-cancelled');
      return null;
    }
    const record = { opId: operation.id, attempt: index, key, taskId: operation.taskId,
      admissionBeganMs: slotStart, dispatchMs: at(), timeoutMs: null, acknowledgedMs: null,
      firstKnownMs: null, terminalMs: null, terminalStatus: null, terminalSource: null,
      responseId: null, retryNotBeforeMs: null, postSequences: [], notFoundCount: 0,
      transportErrors: [], content: null, usage: null, noGeneration: null };
    const ctx = { key, opId: operation.id, attempt: index, due: operation.due,
      task: operation.task, apiKey: operation.apiKey, record, reservation,
      terminal: false, known: false, finished: deferred(), lastPostMs: -Infinity, postsInFlight: 0 };
    attempts.push(record);
    contexts.set(key, ctx);
    submit(ctx);
    const watching = monitor(ctx).catch(fail).finally(() => monitors.delete(watching));
    monitors.add(watching);
    return ctx;
  }

  async function oneOperation(arrival, id) {
    requireValue(Number.isFinite(arrival.at) && arrival.at >= 0, 'Invalid offered arrival');
    const task = tasks[arrival.taskId];
    requireValue(task && typeof task.prompt === 'string' && Number.isInteger(task.promptTokens) &&
      task.promptTokens > 0 && Number.isInteger(task.maxOutput) && task.maxOutput > 0 &&
      Object.hasOwn(task, 'gold'), 'Invalid task');
    const offered = epoch + arrival.at;
    const due = offered + config.deadlineMs;
    await waitUntil(offered);
    creditOriginal(id);
    const operation = { id, taskId: arrival.taskId, task, apiKey: authKey(arrival.key), due,
      answerReady: deferred(), answer: null, done: false };
    operations.set(id, operation);
    const result = { opId: id, taskId: arrival.taskId, key: arrival.key, offeredMs: arrival.at,
      actualOfferedMs: at(), deadlineMs: due - epoch, logicalDoneMs: null,
      initialSent: false, answered: false, timely: false, correct: false, correctTimely: false,
      content: null, gold: task.gold, verdict: null, answerAttempt: null, answerObservedMs: null,
      exitReason: null };
    outcomes.push(result);
    const deadline = waitUntil(due).then(() => ({ kind: 'deadline' }));
    for (let index = 0; index < config.maxAttempts && now() < due && !operation.answer && !fatalError; index++) {
      const ctx = await createAttempt(operation, index);
      if (!ctx) { result.exitReason = 'admission-ended'; break; }
      if (!index) result.initialSent = true;
      const timeoutAt = Math.min(epoch + ctx.record.dispatchMs + config.attemptTimeoutMs, due);
      const timeout = waitUntil(timeoutAt).then(() => ({ kind: 'attempt-timeout' }));
      let event = await Promise.race([
        ctx.finished.promise, timeout, deadline,
        operation.answerReady.promise.then(() => ({ kind: 'answer' })),
        fatal.promise.then(error => { throw error; }),
      ]);
      if (event.kind === 'answer' || operation.answer) break;
      if (event.kind === 'deadline') { result.exitReason = 'deadline'; break; }
      if (event.kind === 'attempt-timeout') {
        ctx.record.timeoutMs ??= at();
        if (controlled) {
          event = await Promise.race([
            ctx.finished.promise, deadline,
            operation.answerReady.promise.then(() => ({ kind: 'answer' })),
            fatal.promise.then(error => { throw error; }),
          ]);
          if (event.kind === 'answer' || operation.answer) break;
          if (event.kind === 'deadline') { result.exitReason = 'deadline'; break; }
        }
      }
      if (event.kind === 'completed') break; // wrong output is an answer, not a retry fault.
      if (index + 1 >= config.maxAttempts) { result.exitReason = 'attempt-limit'; break; }
      const jitter = uniform(seed, id, index) * Math.min(config.backoffCapMs, config.backoffBaseMs * 2 ** index);
      const backoffUntil = Math.max(now() + jitter, epoch + (ctx.record.retryNotBeforeMs ?? 0));
      if (backoffUntil >= due) { result.exitReason = 'backoff-past-deadline'; break; }
      await Promise.race([waitUntil(backoffUntil), operation.answerReady.promise]);
    }
    // A denied retry/attempt limit does not discard a previously submitted
    // job's result that is still observed before the original deadline.
    if (!operation.answer && now() < due && !fatalError) {
      await Promise.race([operation.answerReady.promise, deadline,
        fatal.promise.then(error => { throw error; })]);
    }
    operation.done = true;
    result.logicalDoneMs = at();
    if (operation.answer) {
      const answer = operation.answer;
      result.answered = true;
      result.timely = epoch + answer.observedMs <= due;
      result.correct = answer.correct;
      result.correctTimely = answer.correct && result.timely;
      result.content = answer.content;
      result.verdict = { correct: answer.correct, parsed: answer.parsed,
        scoring: answer.scoring, parseError: answer.parseError };
      result.answerAttempt = answer.attempt;
      result.answerObservedMs = answer.observedMs;
      result.exitReason = answer.correct ? 'correct-answer' : 'incorrect-answer';
    } else result.exitReason ??= 'deadline';
  }

  if (coordinated) {
    for (const key of ['requestBucketCapacity', 'requestRefillPerSecond',
      'tokenBucketCapacity', 'tokenRefillPerSecond']) {
      requireValue(Number.isFinite(config[key]) && config[key] > 0, `Invalid ${key}`);
    }
    for (const task of Object.values(tasks)) {
      requireValue(task.promptTokens + task.maxOutput <= config.tokenBucketCapacity,
        'A single estimated job exceeds the controlled token bucket capacity');
    }
    recordQuota({ atMs: at(), key: null, kind: 'initial' });
  }
  const onMessage = command => {
    if (command.type === 'finalize') finalization.resolve(command);
  };
  process.on('message', onMessage);
  requireValue(now() < epoch, 'Client setup missed common epoch');
  const cpuStart = process.cpuUsage();
  process.send?.({ type: 'started', clock: now(), epoch, policy });
  try {
    await Promise.race([Promise.all(arrivals.map(oneOperation)), fatal.promise.then(error => { throw error; })]);
    process.send?.({ type: 'logicalDone', outcomes: outcomes.length });
    await finalization.promise;
    const finalLimit = now() + config.finalizeTimeoutMs;
    while ([...contexts.values()].some(ctx => !ctx.terminal) ||
      monitors.size || pendingNetwork.size || slotQueue.length || quotaQueue.length) {
      if (fatalError) throw fatalError;
      requireValue(now() < finalLimit, `Finalization unresolved: jobs=${[...contexts.values()].filter(ctx => !ctx.terminal).length}, ` +
        `network=${pendingNetwork.size}, slots=${physicalSlots.size}, reservations=${outstandingReservations.size}`);
      await sleep(Math.min(config.pollIntervalMs, 50));
    }
    requireValue(!physicalSlots.size && !outstandingReservations.size, 'Final physical/quota ownership debt');
    finalized = true;
    clearTimeout(quotaTimer);
    const cpu = process.cpuUsage(cpuStart);
    process.send?.({ type: 'result', policy, outcomes: outcomes.sort((a, b) => a.opId - b.opId),
      attempts, posts, gets, budgetLedger, slotLedger, quotaLedger, reservations,
      scoringRule: 'JSON.parse of complete answer, optional whole-answer JSON fence; recursively sorted object keys, exact array order and types',
      physicalPeak, budgetDenied, clientQueueDenied, clientQueueExpired, quotaWaitExpired,
      quotaWaitCount, quotaWaitMs, request429, token429, other429, pendingNetworkPeak,
      finalRetryCredits: credits, finalPhysicalDebt: physicalSlots.size,
      finalReservationDebt: outstandingReservations.size, pendingWaiters: slotQueue.length + quotaQueue.length,
      finalUnknownJobs: [...contexts.values()].filter(ctx => !ctx.terminal).length,
      clientCpuMs: (cpu.user + cpu.system) / 1000 });
  } finally {
    finalized = true;
    clearTimeout(quotaTimer);
    process.off('message', onMessage);
    agent.destroy();
  }
}

if (require.main === module) {
  process.once('message', message => {
    run(message).then(() => process.disconnect()).catch(error => {
      process.send?.({ type: 'fatal', error: error.stack });
      process.exitCode = 1;
      process.disconnect();
    });
  });
}

module.exports = { run, score, canonical, uniform, waitUntil };
