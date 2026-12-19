"""Audit a complete local LLM study from raw client/service records.

No model requests, benchmark, or cloud calls are made. Main data must contain
all 96 frozen trials; development pilots require --allow-pilot explicitly.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys

POLICIES = ('jitter', 'budget', 'bulkhead', 'coordinator')
FORMS = ('original', 'compact')
PROFILES = ('steady', 'burst')
T975 = {1: 12.7062047364, 2: 4.3026527297, 3: 3.1824463053,
        4: 2.7764451052, 5: 2.5705818356, 6: 2.4469118511,
        7: 2.3646242510, 8: 2.3060041352, 9: 2.2621571628,
        10: 2.2281388520, 11: 2.2009851601}
PAIR_METRICS = ('correctTimelyPct', 'timelyPct', 'inputTokensPerOriginal',
                'outputTokensPerOriginal', 'actualTokensPerOriginal',
                'executionsPerOriginal', 'post429PerOriginal', 'getsPerOriginal',
                'httpBytesPerOriginal', 'actualTokensPerCorrectTimely')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label, tolerance=1e-5):
    need(isinstance(actual, (int, float)) and math.isfinite(actual) and
         math.isclose(actual, expected, rel_tol=1e-9, abs_tol=tolerance),
         f'{label}: {actual!r} != {expected!r}')


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def score(content, gold):
    text = content.strip() if isinstance(content, str) else ''
    fenced = re.fullmatch(r'```(?:json)?\s*\n?([\s\S]*?)\n?```', text, re.I)
    if fenced:
        text = fenced[1].strip()
    try:
        def reject_constant(value):
            raise ValueError('Non-JSON numeric constant')
        parsed = json.loads(text, parse_constant=reject_constant)
    except (ValueError, TypeError):
        return False
    def normalized(value):
        if isinstance(value, float) and value.is_integer():
            return int(value)  # JavaScript JSON.parse treats 1 and 1.0 alike.
        if isinstance(value, list):
            return [normalized(item) for item in value]
        if isinstance(value, dict):
            return {key: normalized(item) for key, item in value.items()}
        return value
    # Preserve booleans separately: Python True == 1 must not imply JSON equality.
    return json.dumps(normalized(parsed), sort_keys=True, ensure_ascii=False, separators=(',', ':')) == \
        json.dumps(normalized(gold), sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def interval(values):
    if any(value is None for value in values):
        return None
    center = mean(values)
    if len(values) < 2:
        return [center, None, None]
    need(len(values) - 1 in T975, 'Unsupported paired degrees of freedom')
    half = T975[len(values) - 1] * stdev(values) / math.sqrt(len(values))
    return [center, center - half, center + half]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def peak(intervals):
    events = [(value, change) for start, end in intervals if end > start
              for value, change in ((start, 1), (end, -1))]
    live = maximum = 0
    for _, change in sorted(events):
        live += change
        need(live >= 0, 'Invalid lifetime sweep')
        maximum = max(maximum, live)
    need(live == 0, 'Unclosed lifetime')
    return maximum


def bucket_audit(events, config, client=False):
    """Replay balances using explicitly logged refill instants, never job duration."""
    request = config['requestBucketCapacity']
    tokens = config['tokenBucketCapacity']
    updated = None
    for event in events:
        refill = event.get('refillAtMs')
        if refill is None:
            return dict(reconstructed=False, reason='Development pilot predates client refill timestamps')
        if updated is not None:
            need(refill >= updated - 1e-6, 'Quota refill clock moved backward')
            seconds = max(0., refill - updated) / 1000
            request = min(config['requestBucketCapacity'], request + seconds * config['requestRefillPerSecond'])
            tokens = min(config['tokenBucketCapacity'], tokens + seconds * config['tokenRefillPerSecond'])
        updated = refill
        kind = event['kind'] if client else event['type']
        if kind == 'request_charge':
            need(request + 1e-8 >= 1, 'Server request admission without quota')
            request -= 1
        elif kind == 'token_reserve':
            need(tokens + 1e-8 >= event['reserved'], 'Server token admission without quota')
            tokens -= event['reserved']
        elif kind == 'settlement':
            close(event['reserved'] - event['actualUsed'],
                  event['unusedReservationRefund'] - event['additionalActualCharge'], 'Actual-use rebate')
            tokens = min(config['tokenBucketCapacity'], tokens + event['unusedReservationRefund'] - event['additionalActualCharge'])
        elif client and kind == 'reserve':
            need(request + 1e-8 >= 1 and tokens + 1e-8 >= event['estimate'], 'Client reserved unavailable quota')
            request -= 1
            tokens -= event['estimate']
        elif client and kind == 'settle':
            if event['requestRefunded']:
                request = min(config['requestBucketCapacity'], request + 1)
            tokens = min(config['tokenBucketCapacity'], tokens + event['refundTokens'])
        close(event['requestTokens'], request, 'Request-bucket replay')
        close(event['tokenTokens'], tokens, 'Token-bucket replay')
    return dict(reconstructed=True, events=len(events), finalRequestTokens=request, finalTokenTokens=tokens)


def audit_trial(trial, tasks, strict):
    config, client, service = trial['config'], trial['client'], trial['service']
    arrivals = trial['arrivals']
    outcomes = {row['opId']: row for row in client['outcomes']}
    need(len(arrivals) == len(outcomes) == len(client['outcomes']) and
         set(outcomes) == set(range(len(arrivals))), 'Missing/duplicate offered operation')
    attempts = {row['key']: row for row in client['attempts']}
    jobs = {row['id']: row for row in service['jobs']}
    need(len(attempts) == len(client['attempts']) and len(jobs) == len(service['jobs']), 'Duplicate physical IDs')
    need(set(jobs) <= set(attempts), 'Backend execution lacks client attempt')
    need(all(not row['error'] for row in client['posts'] + client['gets']), 'Transport errors require explicit audit')
    need(all(client[field] == 0 for field in ('finalPhysicalDebt', 'finalReservationDebt',
                                             'finalUnknownJobs', 'pendingWaiters')), 'Unsettled client debt')
    # Double-drain snapshots allow exact request/status/body-byte reconciliation.
    client_wire = Counter((row['method'], row['path'], row['key'], row['status'],
                           row['requestBytes'], row['responseBytes'])
                          for row in client['posts'] + client['gets'])
    server_wire = Counter((row['method'], row['path'], row['id'], row['status'],
                           row['requestBodyBytes'], row['responseBodyBytes']) for row in service['requests'])
    need(client_wire == server_wire, 'Client/server HTTP request or body-byte mismatch')
    need(service['apiRequests'] == len(service['requests']) == len(client['posts']) + len(client['gets']),
         'HTTP accounting totals differ')

    by_operation = defaultdict(list)
    for attempt in attempts.values():
        need(attempt['key'] == f"{attempt['opId']}/{attempt['attempt']}" and attempt['opId'] in outcomes,
             'Invalid client attempt identity')
        need(attempt['terminalMs'] is not None and attempt['terminalStatus'] in ('completed', 'failed'),
             'Client physical attempt not terminal')
        by_operation[attempt['opId']].append(attempt)
    first_answers = {}
    for row in client['posts'] + client['gets']:
        body = row.get('body') or {}
        if row['status'] in (200, 202) and body.get('status') == 'completed':
            need(body.get('id') == row['key'] and body.get('opId') == row['opId'] and
                 body.get('attempt') == row['attempt'] and row['key'] in jobs and
                 body.get('content') == jobs[row['key']]['content'],
                 'Completed wire evidence differs from the owned backend result')
            op = row['opId']
            candidate = (row['responseMs'], row['attempt'], body.get('content'))
            if op not in first_answers or candidate[:2] < first_answers[op][:2]:
                first_answers[op] = candidate

    templates = defaultdict(lambda: Counter(offered=0, correctTimely=0, timelyWrong=0,
                                             actualInputTokens=0, actualOutputTokens=0, executions=0))
    credentials = defaultdict(lambda: Counter(offered=0, correctTimely=0, timelyWrong=0,
                                               actualInputTokens=0, actualOutputTokens=0, executions=0))
    correct_timely = timely = wrong = 0
    late_backend_correct = 0
    answer_latency = []
    for op, arrival in enumerate(arrivals):
        outcome = outcomes[op]
        task = tasks[arrival['taskId']]
        need(json.dumps(outcome['gold'], sort_keys=True) == json.dumps(task['gold'], sort_keys=True),
             'Client gold differs from frozen task ground truth')
        close(outcome['offeredMs'], arrival['at'], 'Scheduled offering')
        close(outcome['deadlineMs'], arrival['at'] + config['deadlineMs'], 'Original deadline')
        need(outcome['actualOfferedMs'] >= arrival['at'], 'Early actual offering')
        ordered = sorted(by_operation[op], key=lambda row: row['attempt'])
        need([row['attempt'] for row in ordered] == list(range(len(ordered))) and
             len(ordered) <= config['maxAttempts'], 'Skipped/excess attempt index')
        need(outcome['initialSent'] == bool(ordered), 'Initial-send flag mismatch')
        for attempt in ordered:
            need(outcome['actualOfferedMs'] <= attempt['dispatchMs'] <= outcome['deadlineMs'],
                 'Dispatch outside original lifetime')
        answer = first_answers.get(op)
        is_timely = answer is not None and answer[0] <= outcome['deadlineMs']
        is_correct = score(answer[2], task['gold']) if is_timely else False
        need(outcome['timely'] == is_timely and outcome['answered'] == is_timely and
             outcome['correct'] == is_correct and outcome['correctTimely'] == (is_timely and is_correct),
             'Independent exact-JSON/first-answer outcome mismatch')
        if is_timely:
            close(outcome['answerObservedMs'], answer[0], 'First-answer observation')
            need(outcome['content'] == answer[2], 'First-answer content differs')
            answer_latency.append(answer[0] - arrival['at'])
            need(all(attempt['dispatchMs'] <= answer[0] for attempt in ordered),
                 'A fresh retry was sent after receiving an answer (including an incorrect answer)')
        correct_timely += is_timely and is_correct
        timely += is_timely
        wrong += is_timely and not is_correct
        template = task['template']
        templates[template]['offered'] += 1
        templates[template]['correctTimely'] += is_timely and is_correct
        templates[template]['timelyWrong'] += is_timely and not is_correct
        credential = str(arrival['key'])
        credentials[credential]['offered'] += 1
        credentials[credential]['correctTimely'] += is_timely and is_correct
        credentials[credential]['timelyWrong'] += is_timely and not is_correct
        if any(job['status'] == 'completed' and score(job['content'], task['gold'])
               for job in jobs.values() if job['opId'] == op):
            late_backend_correct += 1

    credit = 0.
    debits = grants = 0
    for event in client['budgetLedger']:
        close(event['before'], credit, 'Budget before')
        if event['kind'] == 'offered-credit':
            credit = min(config['retryCreditCap'], credit + config['retryCreditPerOriginal'])
            grants += 1
        elif event['kind'] == 'retry-debit':
            need(credit + 1e-10 >= 1, 'Retry spent an unavailable budget credit')
            credit -= 1
            debits += 1
        elif event['kind'] != 'retry-denied':
            raise ValueError('Unknown budget event')
        close(event['after'], credit, 'Budget after')
    need(grants == len(arrivals), 'Budget earned from a different offered denominator')
    if trial['policy'] != 'jitter':
        need(debits == sum(row['attempt'] > 0 for row in attempts.values()), 'Retry debit/physical-attempt mismatch')
    close(client['finalRetryCredits'], credit, 'Final retry credits')
    slots = set()
    slot_intervals = {}
    slot_peak = 0
    for event in client['slotLedger']:
        if event['kind'] == 'acquire':
            need(event['key'] not in slots, 'Slot charged twice')
            slots.add(event['key'])
            slot_intervals[event['key']] = [event['atMs'], None]
            slot_peak = max(slot_peak, len(slots))
        elif event['kind'] == 'release':
            need(event['key'] in slots, 'Unknown slot released')
            slots.remove(event['key'])
            slot_intervals[event['key']][1] = event['atMs']
    need(not slots and slot_peak == client['physicalPeak'], 'Slot lifetime accounting mismatch')
    if trial['policy'] in ('bulkhead', 'coordinator'):
        need(slot_peak <= config['clientCap'], 'Execution-lifetime cap exceeded')

    actual_input = actual_output = post_deadline_tokens = 0
    native_intervals = []
    accepted_intervals = []
    queue_wait = []
    native_latency = []
    timeouts = Counter(nativeRequestOutstanding=0, gatewayQueued=0, alreadyFinished=0, noGeneration=0)
    reservation_by_key = {row['key']: row for row in client['reservations']}
    for job in jobs.values():
        attempt = attempts[job['id']]
        need(job['status'] in ('completed', 'failed') and job['usage'] is not None,
             'A drained execution lacks authoritative terminal usage')
        need(job['acceptedMs'] <= job['startMs'] <= job['nativeFinishMs'] <= job['retireMs'],
             'Gateway/native lifecycle order invalid')
        need(attempt['dispatchMs'] <= job['acceptedMs'] and attempt['terminalMs'] >= job['retireMs'],
             'Client evidence predates backend ownership/retirement')
        if trial['policy'] in ('bulkhead', 'coordinator'):
            start, end = slot_intervals[job['id']]
            need(start <= job['acceptedMs'] <= job['retireMs'] <= end,
                 'Physical execution escaped a retained client slot')
        usage = job['usage']
        raw = job['rawResponse']
        raw_usage = raw.get('usage') or {}
        raw_timing = raw.get('timings') or {}
        prompt = raw_usage.get('prompt_tokens', raw.get('tokens_evaluated',
                  raw_timing.get('prompt_n', 0) + raw_timing.get('cache_n', 0)))
        output = raw_usage.get('completion_tokens', raw_timing.get('predicted_n', raw.get('tokens_predicted')))
        need(usage['prompt_tokens'] == prompt and usage['completion_tokens'] == output and
             usage['total_tokens'] == prompt + output, 'Native token accounting mismatch')
        need('cache_n' in raw_timing and raw_timing['cache_n'] == 0,
             'Prompt cache is nonzero or not observed')
        need(job['promptTokens'] == prompt, 'Declared and actual input tokenization differ')
        actual_input += prompt
        actual_output += output
        task = tasks[arrivals[job['opId']]['taskId']]
        form = task['forms'][trial['form']]
        need(job['prompt'] == form['prompt'] and job['promptTokens'] == form['promptTokens'] and
             job['maxOutput'] == task['maxOutput'], 'Executed prompt/output cap differs from frozen task/form')
        templates[task['template']]['actualInputTokens'] += prompt
        templates[task['template']]['actualOutputTokens'] += output
        templates[task['template']]['executions'] += 1
        credential = str(arrivals[job['opId']]['key'])
        credentials[credential]['actualInputTokens'] += prompt
        credentials[credential]['actualOutputTokens'] += output
        credentials[credential]['executions'] += 1
        if job['nativeFinishMs'] > outcomes[job['opId']]['deadlineMs']:
            post_deadline_tokens += usage['total_tokens']
        native_intervals.append((job['startMs'], job['nativeFinishMs']))
        accepted_intervals.append((job['acceptedMs'], job['retireMs']))
        queue_wait.append(job['startMs'] - job['acceptedMs'])
        native_latency.append(job['nativeFinishMs'] - job['startMs'])
        timeout = attempt.get('timeoutMs')
        if timeout is not None:
            if job['acceptedMs'] <= timeout < job['startMs']:
                timeouts['gatewayQueued'] += 1
            elif job['startMs'] <= timeout < job['nativeFinishMs']:
                timeouts['nativeRequestOutstanding'] += 1
            else:
                timeouts['alreadyFinished'] += 1
        if trial['policy'] == 'coordinator':
            reservation = reservation_by_key[job['id']]
            need(reservation['sent'] and reservation['settledMs'] >= job['retireMs'], 'Early reservation release')
            close(reservation['refundTokens'], reservation['estimate'] - usage['total_tokens'],
                  'Refund included actual consumed tokens')
    for attempt in attempts.values():
        if attempt['key'] not in jobs and attempt.get('timeoutMs') is not None:
            timeouts['noGeneration'] += 1
    need(all(row['settledMs'] is not None for row in client['reservations']), 'Unresolved quota reservation')
    need(peak(native_intervals) == service['maxRunning'] <= config['workers'], 'Native request concurrency mismatch')
    close(service['controls']['knownActualTokens'], actual_input + actual_output, 'Total token conservation')
    server_bucket = bucket_audit(service['quotaEvents'], config)
    client_bucket = bucket_audit(client['quotaLedger'], config, client=True) if trial['policy'] == 'coordinator' else None
    if strict and trial['policy'] == 'coordinator':
        need(client_bucket['reconstructed'], 'Main client quota history not independently replayable')

    posts429 = sum(row['status'] == 429 for row in client['posts'])
    get_body = sum(row['requestBytes'] + row['responseBytes'] for row in client['gets'])
    post_body = sum(row['requestBytes'] + row['responseBytes'] for row in client['posts'])
    http_bytes = service['receivedBytes'] + service['sentBytes']
    need(http_bytes >= get_body + post_body, 'HTTP socket-byte counter smaller than bodies')
    originals = len(arrivals)
    need(originals > 0, 'Empty offered trace')
    correct_ratio = ratio(actual_input + actual_output, correct_timely)
    result = dict(seed=trial['seed'], profile=trial['profile'], form=trial['form'], policy=trial['policy'],
                  clientCap=config['clientCap'], offered=originals, correctTimely=correct_timely,
                  timelyAnswers=timely, timelyWrong=wrong, noTimelyAnswer=originals - timely,
                  eventuallyCorrectBackendOriginals=late_backend_correct,
                  inputTokens=actual_input, outputTokens=actual_output,
                  actualTokens=actual_input + actual_output,
                  actualTokensPerCorrectTimely=correct_ratio,
                  inputTokensPerCorrectTimely=ratio(actual_input, correct_timely),
                  outputTokensPerCorrectTimely=ratio(actual_output, correct_timely),
                  executions=len(jobs), extraExecutions=sum(max(0, count - 1) for count in Counter(job['opId'] for job in jobs.values()).values()),
                  freshAttempts=len(attempts), posts=len(client['posts']), gets=len(client['gets']),
                  transmittedPromptTokens=sum(row['promptTokens'] for row in client['posts']),
                  post429=posts429, post503=sum(row['status'] == 503 for row in client['posts']),
                  quotaDenialsByCause=dict(Counter(row.get('body', {}).get('reason', 'unknown')
                                                   for row in client['posts'] if row['status'] == 429)),
                  getBodyBytes=get_body, postBodyBytes=post_body, totalHttpBytes=http_bytes,
                  httpFramingBytes=http_bytes - get_body - post_body,
                  serverQueueMeanMs=mean(queue_wait) if queue_wait else None,
                  nativeRequestMeanMs=mean(native_latency) if native_latency else None,
                  timelyAnswerMeanLatencyMs=mean(answer_latency) if answer_latency else None,
                  nativeOutstandingAtTimeout=dict(timeouts),
                  jobsFinishingAfterDeadlineTokenWork=post_deadline_tokens,
                  slotPeak=slot_peak, backendLivePeak=peak(accepted_intervals),
                  correctTimelyPct=100 * correct_timely / originals, timelyPct=100 * timely / originals,
                  inputTokensPerOriginal=actual_input / originals, outputTokensPerOriginal=actual_output / originals,
                  actualTokensPerOriginal=(actual_input + actual_output) / originals,
                  executionsPerOriginal=len(jobs) / originals, post429PerOriginal=posts429 / originals,
                  getsPerOriginal=len(client['gets']) / originals, httpBytesPerOriginal=http_bytes / originals,
                  templates={key: dict(value) for key, value in templates.items()},
                  credentials={key: dict(value) for key, value in credentials.items()},
                  audits=dict(serverQuota=server_bucket, clientQuota=client_bucket,
                              budgetDebits=debits, terminalUsageComplete=True))
    return result


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    need(set(a) == set(b), 'Missing paired seed')
    results = {}
    for metric in PAIR_METRICS:
        values = [None if a[seed][metric] is None or b[seed][metric] is None else
                  a[seed][metric] - b[seed][metric] for seed in seeds]
        results[metric] = dict(interval=interval(values), pairs=len(seeds),
                              undefinedSeeds=[seed for seed, value in zip(seeds, values) if value is None],
                              differences=values)
    return results


def analyze(data, dataset):
    need(data.get('complete') is True, 'Partial/failed studies cannot produce a complete analysis')
    strict = data['kind'] == 'main'
    trials = data['trials']
    tasks = {task['id']: task for task in dataset['tasks']}
    expected_hash = hashlib.sha256(json_bytes(data['protocol'])).hexdigest()
    need(expected_hash == data['protocolSha256'], 'Frozen protocol JSON SHA256 mismatch')
    if strict:
        need(len(trials) == 96, 'Expected all 96 main trials')
        seeds = sorted({trial['seed'] for trial in trials})
        keys = {(trial['seed'], trial['profile'], trial['form'], trial['policy']) for trial in trials}
        need(len(seeds) == 6 and keys == {(seed, profile, form, policy) for seed in seeds
             for profile in PROFILES for form in FORMS for policy in POLICIES}, 'Incomplete frozen main matrix')
        specifications = data['protocol']['specifications']
        need([(trial['seed'], trial['profile'], trial['form'], trial['policy']) for trial in trials] ==
             [(spec['seed'], spec['profile'], spec['form'], spec['policy']) for spec in specifications],
             'Execution order differs from frozen protocol')
        for seed in seeds:
            for profile in PROFILES:
                same_trace = [trial['arrivals'] for trial in trials if trial['seed'] == seed and trial['profile'] == profile]
                need(all(trace == same_trace[0] for trace in same_trace), 'Tasks/arrivals/credential assignments not matched')
    records = [audit_trial(trial, tasks, strict) for trial in trials]
    cells = defaultdict(list)
    for record in records:
        key = (record['profile'], record['form'], record['policy'])
        if data['kind'] == 'cap_pilot':
            key += (record['clientCap'],)
        cells[key].append(record)
    estimates = {}
    for key, rows in cells.items():
        totals = {field: sum(row[field] for row in rows) for field in
                  ('offered', 'correctTimely', 'timelyWrong', 'inputTokens', 'outputTokens',
                   'actualTokens', 'executions', 'posts', 'gets', 'post429', 'totalHttpBytes')}
        estimates['/'.join(map(str, key))] = dict(
            trials=len(rows), totals=totals,
            pooledTokensPerCorrectTimely=ratio(totals['actualTokens'], totals['correctTimely']),
            undefinedEfficiencySeeds=[row['seed'] for row in rows if not row['correctTimely']],
            seedLevel={metric: interval([row[metric] for row in rows]) for metric in PAIR_METRICS},
            byTemplate={template: {field: sum(row['templates'].get(template, {}).get(field, 0) for row in rows)
                                   for field in ('offered', 'correctTimely', 'timelyWrong',
                                                 'actualInputTokens', 'actualOutputTokens', 'executions')}
                        for template in sorted({template for row in rows for template in row['templates']})})
    contrasts = {}
    if data['kind'] != 'cap_pilot':
        indexed = {(row['profile'], row['form'], row['policy']): {} for row in records}
        for row in records:
            indexed[(row['profile'], row['form'], row['policy'])][row['seed']] = row
        for profile in PROFILES:
            for form in FORMS:
                control = indexed.get((profile, form, 'bulkhead'))
                treatment = indexed.get((profile, form, 'coordinator'))
                if control and treatment:
                    contrasts[f'{profile}/{form}/coordinator-minus-bulkhead'] = paired(treatment, control)
            for policy in POLICIES:
                original = indexed.get((profile, 'original', policy))
                compact = indexed.get((profile, 'compact', policy))
                if original and compact:
                    contrasts[f'{profile}/{policy}/compact-minus-original'] = paired(compact, original)
            if all((profile, form, policy) in indexed for form in FORMS for policy in ('bulkhead', 'coordinator')):
                effects = {}
                for form in FORMS:
                    control, treatment = indexed[(profile, form, 'bulkhead')], indexed[(profile, form, 'coordinator')]
                    effects[form] = {seed: {metric: (None if treatment[seed][metric] is None or control[seed][metric] is None
                                                        else treatment[seed][metric] - control[seed][metric])
                                                   for metric in PAIR_METRICS} for seed in treatment}
                contrasts[f'{profile}/interaction-coordination-compact-minus-original'] = paired(effects['compact'], effects['original'])
    result = dict(kind=data['kind'], protocolSha256=data['protocolSha256'],
                validation=dict(completeTrials=len(records), matrix='96 complete paired trials' if strict else 'Development pilot only',
                                numericalConservation='HTTP identity/status/body bytes; native token usage; budget; cap; quota balances',
                                denominator='Every offered original; no quality filtering or outcome exclusions'),
                scope=dict(inference='Actual local native inference under a controlled shared-project quota gateway.',
                           intervals='Seed-level [mean,lower,upper], pointwise two-sided Student t; six main pairs, df5. '
                           'Pilots with one pair have no uncertainty interval.',
                           efficiency='All drained execution input/output tokens, including wrong/duplicate/unused/late work. '
                           'Undefined zero-correct ratios remain null; no seed is silently dropped.',
                           bytes='GET/POST body bytes separately; client–gateway aggregate socket HTTP bytes include framing, exclude TCP/IP. '
                           'Full HTTP header bytes cannot be allocated separately to GETs from these logs.',
                           firstToken='Unmeasured: native generation is nonstreaming. No TTFT is inferred from prompt duration.',
                           timeoutState='Queued/native-HTTP-request-outstanding/finished at recorded client timeout; '
                           'native outstanding is not proof that a GPU was actively decoding.',
                           deadlines='One original deadline from scheduled offering, including all admission/quota waiting.',
                           costs='Token-volume proxies, not commercial billing or provider GPU retirement.'),
                estimates=estimates, pairedContrasts=contrasts, trials=records)
    if strict:
        numbers = {}
        lines = [f"The complete local study contains {len(records)} trials and "
                 f"{sum(row['offered'] for row in records)} offered originals. All drained executions "
                 f"used {sum(row['inputTokens'] for row in records)} input and "
                 f"{sum(row['outputTokens'] for row in records)} output tokens."]
        for profile in PROFILES:
            for form in FORMS:
                effect = contrasts[f'{profile}/{form}/coordinator-minus-bulkhead']
                timely = effect['correctTimelyPct']['interval']
                tokens = effect['actualTokensPerOriginal']['interval']
                c = estimates[f'{profile}/{form}/coordinator']['seedLevel']['correctTimelyPct'][0]
                f = estimates[f'{profile}/{form}/bulkhead']['seedLevel']['correctTimelyPct'][0]
                numbers[f'{profile}/{form}'] = dict(coordinatorCorrectTimelyPct=c,
                    bulkheadCorrectTimelyPct=f, correctTimelyEffectPp=timely,
                    actualTokenEffectPerOriginal=tokens)
                lines.append(f"{profile}/{form}: coordinator {c:.2f}% versus bulkhead {f:.2f}%; "
                    f"paired correct-timely effect {timely[0]:+.2f} pp [{timely[1]:.2f}, {timely[2]:.2f}]; "
                    f"actual token work effect {tokens[0]:+.2f} tokens/original "
                    f"[{tokens[1]:.2f}, {tokens[2]:.2f}].")
        lines.append('Intervals are pointwise 95% paired-seed t intervals (six pairs, df5), conditional '
                     'on the local model, controlled quota, deadlines and conservative Retry-After granularity. '
                     'First-token latency is unmeasured; all token work includes wrong, duplicate and late jobs.')
        result['manuscriptNumbers'] = numbers
        result['manuscriptSummary'] = '\n'.join(lines)
    return result


def render_figure(result, directory):
    need(result['kind'] == 'main' and result['validation']['completeTrials'] == 96,
         'Figures require a complete audited main study')
    # Lazy imports ensure pilot/ongoing-study audits never load a plotting stack.
    bundled_plotting = Path(__file__).resolve().parents[1] / 'plotdeps'
    if bundled_plotting.exists():
        sys.path.insert(0, str(bundled_plotting))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    times = Path('C:/Windows/Fonts/times.ttf')
    if times.exists():
        font_manager.fontManager.addfont(str(times))
    matplotlib.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8,
        'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .6,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    conditions = [(profile, form) for profile in PROFILES for form in FORMS]
    # Match the 81 mm placement in the conference document at 1:1 scale.
    width_in = 81 / 25.4
    height_in = width_in * 3.7 / 3.4
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(width_in, height_in))
    panels = [('correctTimelyPct', 'Correct-timely\nchange (pp)', '#0072B2'),
              ('actualTokensPerOriginal', 'Actual token work change\n(tokens/original)', '#D55E00')]
    for index, (metric, label, color) in enumerate(panels):
        values = [result['pairedContrasts'][f'{profile}/{form}/coordinator-minus-bulkhead'][metric]['interval']
                  for profile, form in conditions]
        centers = [value[0] for value in values]
        error = [[value[0] - value[1] for value in values],
                 [value[2] - value[0] for value in values]]
        axis = axes[index]
        axis.axhline(0, color='black', linewidth=.7)
        axis.grid(axis='y', color='.88', linewidth=.4)
        axis.errorbar(range(4), centers, yerr=error, fmt='o', color=color,
                      markersize=4, linewidth=.9, capsize=3, capthick=.8, zorder=3)
        axis.set_ylabel(label, labelpad=4)
        axis.text(.02, .98, f'({chr(97 + index)})', transform=axis.transAxes, va='top', fontsize=8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(direction='out', length=2.5, width=.6, pad=2)
        axis.set_xlim(-.4, 3.4)
        axis.margins(y=.16)
    axes[-1].set_xticks(range(4), [f'{profile.capitalize()}\n{form}' for profile, form in conditions])
    axes[0].set_title('Coordinator minus Bulkhead', fontsize=8, pad=6)
    figure.subplots_adjust(left=.255, right=.975, top=.93, bottom=.145, hspace=.27)
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / 'paired.png', dpi=600, transparent=False, facecolor='white')
    figure.savefig(directory / 'paired.pdf', transparent=False, facecolor='white')
    plt.close(figure)
    return dict(widthInches=width_in, heightInches=height_in, dpi=600, font='Times New Roman 8pt',
                panels=2, contrast='coordinator minus bulkhead', zeroLine='black',
                png=str(directory / 'paired.png'), pdf=str(directory / 'paired.pdf'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--tasks', type=Path, default=Path(__file__).with_name('tasks.json'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--csv-dir', type=Path)
    parser.add_argument('--allow-pilot', action='store_true')
    parser.add_argument('--figure-dir', type=Path)
    parser.add_argument('--text-out', type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw)
    need(data['kind'] == 'main' or args.allow_pilot, 'Development data require --allow-pilot; not main evidence')
    tasks_raw = args.tasks.read_bytes()
    need(hashlib.sha256(tasks_raw).hexdigest() == data['protocol']['datasetSha256'], 'Dataset bytes differ from frozen protocol')
    result = analyze(data, json.loads(tasks_raw))
    result['rawSha256'] = hashlib.sha256(raw).hexdigest()
    if args.figure_dir:
        result['figure'] = render_figure(result, args.figure_dir)
    if args.text_out:
        need(data['kind'] == 'main', 'Manuscript summary requires the complete main study')
        args.text_out.parent.mkdir(parents=True, exist_ok=True)
        args.text_out.write_text(result['manuscriptSummary'] + '\n', encoding='utf-8')
    output = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding='utf-8')
    else:
        print(output, end='')
    if args.csv_dir:
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        columns = ['seed', 'profile', 'form', 'policy', 'clientCap', 'offered', 'correctTimely',
                   'timelyWrong', 'inputTokens', 'outputTokens', 'actualTokensPerCorrectTimely',
                   'executions', 'extraExecutions', 'posts', 'gets', 'post429', 'getBodyBytes',
                   'postBodyBytes', 'totalHttpBytes', *PAIR_METRICS]
        columns = list(dict.fromkeys(columns))
        with (args.csv_dir / 'trials.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(result['trials'])
        with (args.csv_dir / 'paired_contrasts.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['contrast', 'metric', 'pairs', 'mean', 'lower95', 'upper95', 'undefinedSeeds'])
            for contrast, metrics in result['pairedContrasts'].items():
                for metric, record in metrics.items():
                    writer.writerow([contrast, metric, record['pairs'], *(record['interval'] or [None] * 3),
                                     json.dumps(record['undefinedSeeds'])])
    if args.out:
        print(json.dumps(dict(output=str(args.out), kind=result['kind'],
                              trials=result['validation']['completeTrials'], rawSha256=result['rawSha256'])))


if __name__ == '__main__':
    main()
