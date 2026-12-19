'use strict';

// The service owns inference jobs independently of outward HTTP response waits.
const http = require('node:http');

function now() {
  return Number(process.hrtime.bigint()) / 1e6;
}

function uniform(seed, request, attempt, purpose) {
  let bits = (seed ^ Math.imul(request + 1, 0x9e3779b9) ^
    Math.imul(attempt + 1, 0x85ebca6b) ^ Math.imul(purpose, 0xc2b2ae35)) >>> 0;
  bits = Math.imul(bits ^ (bits >>> 16), 0x7feb352d);
  bits = Math.imul(bits ^ (bits >>> 15), 0x846ca68b);
  return (((bits ^ (bits >>> 16)) >>> 0) + .5) / 4294967296;
}

function runService() {
  let config;
  let seed;
  let epoch;
  let server;
  let upstreamAgent;
  let stopping = false;
  let failed = false;
  let drainRequested = false;
  let drainTimer;
  let startTime;
  let cpuStart;
  let active = 0;
  let pendingBodies = 0;
  let maxRunning = 0;
  let maxQueued = 0;
  let completed = 0;
  let failedJobs = 0;
  let socketBytesRead = 0;
  let socketBytesWritten = 0;
  let requestBucket;
  let tokenBucket;
  const jobs = new Map();
  const decisions = new Map();
  const queue = [];
  const requests = [];
  const quotaEvents = [];
  const sockets = new Set();
  const acknowledgementTimers = new Set();
  const counters = {
    statusPolls: 0, accepted: 0, requestCharges: 0, requestQuotaDenied: 0,
    tokenQuotaDenied: 0, queueDenied: 0, idempotentReplays: 0, delayedAcks: 0,
    reservedTokens: 0, refundedUnusedTokens: 0, overrunTokensCharged: 0,
    knownActualTokens: 0, unknownUsageJobs: 0, promptTokenMismatches: 0,
  };

  function relative() {
    return now() - epoch;
  }

  function fatal(error) {
    if (failed || stopping) return;
    failed = true;
    const problem = error instanceof Error ? error : new Error(String(error));
    console.error(problem.stack);
    const fallback = setTimeout(() => process.exit(1), 250);
    fallback.unref();
    if (process.connected) {
      process.send({ type: 'error', message: problem.message, stack: problem.stack }, () => process.exit(1));
    } else process.exit(1);
  }

  function snapshot() {
    return { requestTokens: requestBucket.tokens, tokenTokens: tokenBucket.tokens };
  }

  function refill(time) {
    for (const bucket of [requestBucket, tokenBucket]) {
      bucket.tokens = Math.min(bucket.capacity,
        bucket.tokens + Math.max(0, time - bucket.updatedAt) * bucket.refillPerSecond / 1000);
      bucket.updatedAt = time;
    }
  }

  function quotaEvent(type, id, details = {}) {
    quotaEvents.push({ type, id, timeMs: relative(),
      refillAtMs: requestBucket.updatedAt - epoch, ...details, ...snapshot() });
  }

  function waitFor(amount, bucket) {
    const available = Math.min(bucket.capacity, bucket.tokens +
      Math.max(0, now() - bucket.updatedAt) * bucket.refillPerSecond / 1000);
    if (available + 1e-10 >= amount) return 0;
    if (amount > bucket.capacity || bucket.refillPerSecond === 0) return null;
    return Math.max(0, amount - available) * 1000 / bucket.refillPerSecond;
  }

  function wire(record, replay = false) {
    const result = {
      id: record.id, status: record.status, opId: record.opId, attempt: record.attempt,
      content: record.content, usage: record.usage,
    };
    if (record.reason) result.reason = record.reason;
    // A tombstone is permanent, but its relative retry hint must reflect the
    // current project balance when it is observed or replayed later.
    let waitMs = record.waitMs;
    if (record.reason === 'request_quota') waitMs = waitFor(1, requestBucket);
    if (record.reason === 'token_quota') waitMs = waitFor(record.quotaAmount, tokenBucket);
    if (Number.isFinite(waitMs)) result.waitMs = waitMs;
    if (replay) result.idempotentReplay = true;
    return result;
  }

  function respond(res, requestRecord, status, body) {
    requestRecord.intendedStatus = status;
    requestRecord.responseState = body.status ?? null;
    requestRecord.reason = body.reason ?? null;
    if (res.destroyed || res.writableEnded) {
      requestRecord.replySuppressed = true;
      return;
    }
    const payload = Buffer.from(JSON.stringify(body));
    const headers = { 'Content-Type': 'application/json', 'Content-Length': payload.length };
    if (Number.isFinite(body.waitMs)) headers['Retry-After'] = String(Math.ceil(body.waitMs / 1000));
    requestRecord.status = status;
    requestRecord.replyMs = relative();
    requestRecord.responseBodyBytes = payload.length;
    res.writeHead(status, headers);
    res.end(payload);
  }

  function acknowledge(res, requestRecord, job, replay) {
    const delayAck = uniform(seed, job.opId, job.attempt, 9) < config.ackDelayProbability;
    requestRecord.intendedStatus = 202;
    requestRecord.ackDelayMs = delayAck ? config.ackDelayMs : 0;
    if (!delayAck || config.ackDelayMs === 0) {
      respond(res, requestRecord, 202, wire(job, replay));
      return;
    }
    counters.delayedAcks++;
    const timer = setTimeout(() => {
      acknowledgementTimers.delete(timer);
      respond(res, requestRecord, 202, wire(job, replay));
      maybeDrain();
    }, config.ackDelayMs);
    acknowledgementTimers.add(timer);
  }

  function usageFrom(raw) {
    const timing = raw.timings ?? {};
    const prompt = raw.usage?.prompt_tokens ?? raw.tokens_evaluated ??
      (Number.isInteger(timing.prompt_n) ? timing.prompt_n + (timing.cache_n ?? 0) : null);
    const completion = raw.usage?.completion_tokens ?? raw.tokens_predicted ?? timing.predicted_n;
    if (!Number.isInteger(prompt) || prompt < 0 || !Number.isInteger(completion) || completion < 0) {
      return null;
    }
    return { prompt_tokens: prompt, completion_tokens: completion, total_tokens: prompt + completion };
  }

  function settleQuota(job) {
    refill(now());
    if (!job.usage) {
      counters.unknownUsageJobs++;
      quotaEvent('settlement_unknown_usage', job.id, { reserved: job.reservedTokens, refunded: 0 });
      return;
    }
    const actual = job.usage.total_tokens;
    const refunded = Math.max(0, job.reservedTokens - actual);
    const additional = Math.max(0, actual - job.reservedTokens);
    // A caller estimate can be wrong. Charge any actual excess as quota debt;
    // subsequent refills repay it before another reservation can be admitted.
    tokenBucket.tokens = Math.min(tokenBucket.capacity, tokenBucket.tokens + refunded - additional);
    counters.refundedUnusedTokens += refunded;
    counters.overrunTokensCharged += additional;
    counters.knownActualTokens += actual;
    job.promptTokenMismatch = job.promptTokens !== job.usage.prompt_tokens;
    if (job.promptTokenMismatch) counters.promptTokenMismatches++;
    quotaEvent('settlement', job.id, {
      reserved: job.reservedTokens, actualUsed: actual,
      unusedReservationRefund: refunded, additionalActualCharge: additional,
      declaredPromptTokens: job.promptTokens, actualPromptTokens: job.usage.prompt_tokens,
      promptTokenMismatch: job.promptTokenMismatch,
    });
  }

  function finishJob(job, statusCode, rawText) {
    job.nativeFinishMs = relative();
    job.nativeHttpStatus = statusCode;
    job.rawResponseText = rawText;
    try {
      job.rawResponse = JSON.parse(rawText);
    } catch {
      job.rawResponse = null;
    }
    const raw = job.rawResponse;
    job.content = typeof raw?.content === 'string' ? raw.content : null;
    job.usage = raw && typeof raw === 'object' ? usageFrom(raw) : null;
    job.timings = raw?.timings ?? null;
    const nativeSucceeded = statusCode >= 200 && statusCode < 300 &&
      job.content !== null && job.usage !== null;
    job.injectedFailure = nativeSucceeded && uniform(seed, job.opId, job.attempt, 3) <
      config.failureProbability;
    job.status = nativeSucceeded && !job.injectedFailure ? 'completed' : 'failed';
    job.failureDetail = nativeSucceeded ? (job.injectedFailure ? 'injected_after_generation' : null) :
      'native_http_or_response';
    settleQuota(job);
    job.retireMs = relative();
    if (job.status === 'completed') completed++;
    else failedJobs++;
    active--;
    if (queue.length) startJob(queue.shift());
    maybeDrain();
  }

  function startJob(job) {
    active++;
    maxRunning = Math.max(maxRunning, active);
    job.status = 'running';
    job.startMs = relative();
    const payload = Buffer.from(JSON.stringify({
      prompt: job.prompt, n_predict: job.maxOutput, temperature: 0,
      seed: job.seed, stream: false, cache_prompt: false, stop: ['<|im_end|>'],
    }));
    const request = http.request({
      hostname: config.upstreamHost, port: config.upstreamPort, path: '/completion',
      method: 'POST', agent: upstreamAgent,
      headers: { 'Content-Type': 'application/json', 'Content-Length': payload.length },
    }, response => {
      const chunks = [];
      response.on('data', chunk => chunks.push(chunk));
      response.on('end', () => {
        try {
          finishJob(job, response.statusCode, Buffer.concat(chunks).toString('utf8'));
        } catch (error) {
          fatal(error);
        }
      });
      response.on('error', error => fatal(new Error(`Inference response lost for ${job.id}: ${error.message}`)));
    });
    // An inner transport error leaves execution uncertain. Fail the trial
    // instead of emitting a false terminal state or refunding its reservation.
    request.on('error', error => fatal(new Error(`Inference transport lost for ${job.id}: ${error.message}`)));
    request.end(payload);
  }

  function rejectAttempt(res, requestRecord, input, status, reason, waitMs) {
    const rejection = {
      id: `${input.opId}/${input.attempt}`, opId: input.opId, attempt: input.attempt,
      status: 'failed', content: null, usage: null, reason, waitMs,
      quotaAmount: reason === 'token_quota' ? input.promptTokens + input.maxOutput : 1,
    };
    decisions.set(rejection.id, { statusCode: status, record: rejection });
    quotaEvent('denied', rejection.id, { reason, waitMs });
    respond(res, requestRecord, status, wire(rejection));
  }

  function postJob(res, requestRecord, input) {
    if (!Number.isSafeInteger(input.opId) || input.opId < 0 ||
        !Number.isSafeInteger(input.attempt) || input.attempt < 0 ||
        typeof input.prompt !== 'string' || !Number.isSafeInteger(input.promptTokens) ||
        input.promptTokens < 0 || !Number.isSafeInteger(input.maxOutput) || input.maxOutput < 1 ||
        !Number.isSafeInteger(input.promptTokens + input.maxOutput) || !Number.isSafeInteger(input.seed)) {
      respond(res, requestRecord, 400, { error: 'Invalid job input' });
      return;
    }
    const id = `${input.opId}/${input.attempt}`;
    requestRecord.id = id;
    const previous = decisions.get(id);
    if (previous) {
      counters.idempotentReplays++;
      requestRecord.idempotentReplay = true;
      if (previous.statusCode === 202) acknowledge(res, requestRecord, previous.record, true);
      else respond(res, requestRecord, previous.statusCode, wire(previous.record, true));
      return;
    }
    refill(now());
    if (requestBucket.tokens + 1e-10 < 1) {
      counters.requestQuotaDenied++;
      rejectAttempt(res, requestRecord, input, 429, 'request_quota', waitFor(1, requestBucket));
      return;
    }
    requestBucket.tokens -= 1;
    counters.requestCharges++;
    quotaEvent('request_charge', id, { requestCharge: 1 });
    if (active >= config.workers && queue.length >= config.queueSlots) {
      counters.queueDenied++;
      rejectAttempt(res, requestRecord, input, 503, 'queue', null);
      return;
    }
    const reservation = input.promptTokens + input.maxOutput;
    if (tokenBucket.tokens + 1e-10 < reservation) {
      counters.tokenQuotaDenied++;
      rejectAttempt(res, requestRecord, input, 429, 'token_quota', waitFor(reservation, tokenBucket));
      return;
    }
    tokenBucket.tokens -= reservation;
    counters.reservedTokens += reservation;
    quotaEvent('token_reserve', id, { reserved: reservation });
    const job = {
      id, opId: input.opId, attempt: input.attempt, prompt: input.prompt,
      promptTokens: input.promptTokens, seed: input.seed, maxOutput: input.maxOutput,
      reservedTokens: reservation, status: 'queued', content: null, usage: null,
      acceptedMs: relative(), startMs: null, nativeFinishMs: null, retireMs: null,
      nativeHttpStatus: null, rawResponse: null, rawResponseText: null, timings: null,
      injectedFailure: false, promptTokenMismatch: null, failureDetail: null,
    };
    jobs.set(id, job);
    decisions.set(id, { statusCode: 202, record: job });
    counters.accepted++;
    if (active < config.workers) startJob(job);
    else {
      queue.push(job);
      maxQueued = Math.max(maxQueued, queue.length);
    }
    acknowledge(res, requestRecord, job, false);
  }

  function handleRequest(req, res) {
    clearTimeout(drainTimer);
    drainTimer = undefined;
    const record = {
      index: requests.length, method: req.method, path: req.url, receivedMs: relative(),
      credential: null, id: null, status: null, intendedStatus: null,
      requestBodyBytes: 0, responseBodyBytes: 0, replyMs: null, finishedMs: null,
      clientClosedMs: null, closedBeforeFinish: false, idempotentReplay: false,
    };
    requests.push(record);
    res.on('finish', () => {
      record.finishedMs = relative();
      maybeDrain();
    });
    res.on('close', () => {
      record.clientClosedMs = relative();
      record.closedBeforeFinish = !res.writableFinished;
      maybeDrain();
    });
    res.on('error', () => { record.responseError = true; });
    const key = req.headers.authorization?.replace(/^Bearer\s+/i, '') ?? req.headers['x-api-key'];
    if (key !== 'study-key-a' && key !== 'study-key-b') {
      respond(res, record, 401, { error: 'Unknown study credential' });
      req.resume();
      return;
    }
    record.credential = key === 'study-key-a' ? 'a' : 'b';
    const match = /^\/jobs\/(\d+)\/(\d+)$/.exec(req.url);
    if (req.method === 'GET' && match) {
      counters.statusPolls++;
      record.id = `${Number(match[1])}/${Number(match[2])}`;
      const decision = decisions.get(record.id);
      if (decision) respond(res, record, 200, wire(decision.record));
      else respond(res, record, 404, { id: record.id, status: null,
        opId: Number(match[1]), attempt: Number(match[2]), content: null, usage: null });
      return;
    }
    if (req.method !== 'POST' || req.url !== '/jobs') {
      respond(res, record, 404, { error: 'Unknown route' });
      req.resume();
      return;
    }
    const chunks = [];
    pendingBodies++;
    let bodyPending = true;
    function finishBody() {
      if (!bodyPending) return;
      bodyPending = false;
      pendingBodies--;
      maybeDrain();
    }
    req.on('data', chunk => {
      record.requestBodyBytes += chunk.length;
      chunks.push(chunk);
    });
    req.on('aborted', () => { record.bodyAborted = true; finishBody(); });
    req.on('error', () => { record.bodyError = true; finishBody(); });
    req.on('end', () => {
      finishBody();
      let input;
      try {
        input = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      } catch {
        respond(res, record, 400, { error: 'Invalid JSON body' });
        return;
      }
      try {
        if (!input || typeof input !== 'object' || Array.isArray(input)) {
          respond(res, record, 400, { error: 'Expected a job object' });
          return;
        }
        postJob(res, record, input);
      } catch (error) {
        fatal(error);
      }
    });
  }

  function maybeDrain() {
    if (!drainRequested || active || pendingBodies || queue.length ||
        acknowledgementTimers.size || drainTimer || stopping) return;
    drainTimer = setTimeout(() => {
      drainTimer = undefined;
      if (active || pendingBodies || queue.length || acknowledgementTimers.size) return;
      refill(now());
      quotaEvent('drain', null);
      const cpu = process.cpuUsage(cpuStart);
      drainRequested = false;
      process.send({
        type: 'drained', jobs: [...jobs.values()], requests, quotaEvents,
        controls: {
          ...counters, workers: config.workers, queueSlots: config.queueSlots,
          requestBucketCapacity: requestBucket.capacity,
          requestRefillPerSecond: requestBucket.refillPerSecond,
          tokenBucketCapacity: tokenBucket.capacity,
          tokenRefillPerSecond: tokenBucket.refillPerSecond,
          quotaInitialState: 'full', quotaScope: 'one shared project for both synthetic credentials',
          queuePolicy: 'FIFO; timeout does not cancel an owned inference job',
          sameIdReplay: 'accepted jobs and rejection tombstones are permanent in this session',
          missingUsage: 'retain the full reservation and report null usage',
          requestQuotaChargeOrder: 'fresh request charge, queue capacity, then token reservation',
          actualTokenOverrun: 'charge excess as token-bucket debt; never refund actual consumption',
          ...snapshot(),
        },
        accepted: jobs.size, completed, failed: failedJobs, maxRunning, maxQueued,
        apiRequests: requests.length, statusPolls: counters.statusPolls,
        receivedBytes: socketBytesRead + [...sockets].reduce((sum, socket) => sum + socket.bytesRead, 0),
        sentBytes: socketBytesWritten + [...sockets].reduce((sum, socket) => sum + socket.bytesWritten, 0),
        wallMs: now() - startTime, serviceCpuMs: (cpu.user + cpu.system) / 1000,
      });
    }, 10);
  }

  async function start(message) {
    if (config) throw new Error('Service has already started');
    seed = message.seed;
    epoch = message.epoch;
    config = { workers: 2, queueSlots: 32, upstreamHost: '127.0.0.1', upstreamPort: 19841,
      ackDelayProbability: 0, ackDelayMs: 0, failureProbability: .03, ...message.config };
    for (const field of ['requestBucketCapacity', 'tokenBucketCapacity']) {
      if (!Number.isFinite(config[field]) || config[field] < 1) throw new Error(`Invalid ${field}`);
    }
    for (const field of ['requestRefillPerSecond', 'tokenRefillPerSecond', 'ackDelayMs']) {
      if (!Number.isFinite(config[field]) || config[field] < 0) throw new Error(`Invalid ${field}`);
    }
    for (const field of ['ackDelayProbability', 'failureProbability']) {
      if (!Number.isFinite(config[field]) || config[field] < 0 || config[field] > 1) {
        throw new Error(`Invalid ${field}`);
      }
    }
    if (!Number.isSafeInteger(seed) || !Number.isFinite(epoch) ||
        !Number.isInteger(config.workers) || config.workers < 1 ||
        !Number.isInteger(config.queueSlots) || config.queueSlots < 0) {
      throw new Error('Invalid service seed, clock, worker or queue configuration');
    }
    const began = now();
    requestBucket = { capacity: config.requestBucketCapacity, tokens: config.requestBucketCapacity,
      refillPerSecond: config.requestRefillPerSecond, updatedAt: began };
    tokenBucket = { capacity: config.tokenBucketCapacity, tokens: config.tokenBucketCapacity,
      refillPerSecond: config.tokenRefillPerSecond, updatedAt: began };
    quotaEvent('initial', null);
    upstreamAgent = new http.Agent({ keepAlive: true, maxSockets: config.workers });
    server = http.createServer((req, res) => {
      try { handleRequest(req, res); } catch (error) { fatal(error); }
    });
    server.on('error', fatal);
    server.on('connection', socket => {
      sockets.add(socket);
      socket.on('close', () => {
        socketBytesRead += socket.bytesRead;
        socketBytesWritten += socket.bytesWritten;
        sockets.delete(socket);
      });
    });
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    startTime = now();
    cpuStart = process.cpuUsage();
    process.send({ type: 'ready', port: server.address().port, clock: now() });
  }

  function stop() {
    if (stopping) return;
    stopping = true;
    clearTimeout(drainTimer);
    for (const timer of acknowledgementTimers) clearTimeout(timer);
    for (const socket of sockets) socket.destroy();
    upstreamAgent?.destroy();
    server?.close();
    process.exit(0);
  }

  process.on('uncaughtException', fatal);
  process.on('unhandledRejection', fatal);
  process.on('disconnect', stop);
  process.on('SIGTERM', stop);
  process.on('message', message => {
    const command = async () => {
      if (message.type === 'start') await start(message);
      else if (message.type === 'drain') {
        if (!server?.listening) throw new Error('Service is not ready');
        drainRequested = true;
        maybeDrain();
      } else if (message.type === 'stop') stop();
      else throw new Error('Unknown service command');
    };
    command().catch(fatal);
  });
}

module.exports = { uniform, now, runService };
if (require.main === module) runService();
