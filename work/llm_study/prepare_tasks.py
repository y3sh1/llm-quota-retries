"""Build held-out exact-checkable tasks and a separate no-load model pilot."""
import json
from pathlib import Path
import random
from statistics import mean, median
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:19842'
MAX_OUTPUT = 64


def call(route, body):
    request = Request(BASE + route, data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def quality(text, gold):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    try:
        actual = json.loads(text)
    except (ValueError, IndexError):
        return False
    return actual == gold


def tasks(seed, count):
    rng = random.Random(seed)
    result = []
    for task_id in range(count):
        kind = task_id % 3
        ids = sorted(rng.sample(range(10, 99), 5))
        records = [dict(id=code, score=rng.randrange(1, 20), qty=rng.randrange(1, 10)) for code in ids]
        if kind == 0:
            target = rng.choice(records)
            instruction = (f"Find the record with id {target['id']}. Return its id and qty as a JSON object "
                           'with exactly the keys "id" and "qty" and integer values.')
            gold = dict(id=target['id'], qty=target['qty'])
            template = 'extract'
        elif kind == 1:
            threshold = rng.randrange(5, 15)
            instruction = (f'Return a JSON object with the sole key "ids": the ascending array of record ids '
                           f'whose score is at least {threshold}.')
            gold = dict(ids=[row['id'] for row in records if row['score'] >= threshold])
            template = 'filter'
        else:
            instruction = 'Add the qty values of all records. Return a JSON object with the sole key "sum" and its integer sum.'
            gold = dict(sum=sum(row['qty'] for row in records))
            template = 'sum'
        data = 'Records: ' + json.dumps(records, separators=(',', ':'))
        suffix = '\nReturn only the requested JSON, without explanation.'
        compact = instruction + '\n' + data + suffix
        verbose = ('You are completing a small structured-data task. Please read the entire request carefully '
                   'before producing the answer. Accuracy and following the requested answer format are both '
                   'important. The supplied records are the complete data for this task; there is no need to '
                   'use any external knowledge. Perform exactly the requested operation on these records. '
                   'Check that the result uses the requested field names and value types. Do not add a '
                   'greeting, introductory sentence, explanatory note, concluding sentence, or any extra '
                   'fields. The answer will be checked automatically, so a valid JSON answer is required. '
                   'Here are the task-specific instructions.\n' + compact)
        forms = {}
        for form, user_prompt in (('original', verbose), ('compact', compact)):
            rendered = call('/apply-template', dict(messages=[
                dict(role='system', content='Return only valid JSON for the requested structured-data task.'),
                dict(role='user', content=user_prompt)], add_generation_prompt=True))['prompt']
            token_ids = call('/tokenize', dict(content=rendered, add_special=False))['tokens']
            forms[form] = dict(userPrompt=user_prompt, prompt=rendered, promptTokens=len(token_ids))
        result.append(dict(id=task_id, template=template, gold=gold, maxOutput=MAX_OUTPUT, forms=forms))
    return result


ready_deadline = time.monotonic() + 60
while True:
    try:
        with urlopen(BASE + '/health', timeout=1) as response:
            if response.status == 200:
                break
    except OSError:
        if time.monotonic() >= ready_deadline:
            raise
        time.sleep(.2)
warmups = []
for _ in range(3):
    warmups.append(call('/completion', dict(prompt='Return only this JSON: {"answer":1}',
                                           n_predict=32, temperature=0, cache_prompt=False)))
main_tasks = tasks(2026120710, 48)
dataset = dict(schemaVersion=1, model='Qwen2.5-3B-Instruct Q4_K_M',
               seed=2026120710, qualityRule='Parse whole JSON (optional enclosing code fence), then exact structural equality to deterministic gold; no semantic retry.',
               tasks=main_tasks)
(ROOT / 'tasks.json').write_text(json.dumps(dataset, indent=2) + '\n', encoding='utf-8')
pilot_tasks = tasks(2026120700, 12)
rows = []
for task in pilot_tasks:
    for form in ('original', 'compact'):
        value = task['forms'][form]
        began = time.perf_counter()
        response = call('/completion', dict(prompt=value['prompt'], n_predict=MAX_OUTPUT,
                                           temperature=0, seed=1000 + task['id'], stream=False,
                                           cache_prompt=False, stop=['<|im_end|>']))
        row = dict(taskId=task['id'], template=task['template'], form=form,
                   wallMs=1000 * (time.perf_counter() - began), expected=task['gold'],
                   tokenizerPromptTokens=value['promptTokens'],
                   correct=quality(response['content'], task['gold']), response=response)
        rows.append(row)
        print(json.dumps(dict(task=task['id'], form=form, correct=row['correct'],
                              wallMs=round(row['wallMs'], 1), text=response['content'],
                              evaluated=response.get('tokens_evaluated'),
                              predicted=response.get('tokens_predicted'))), flush=True)
(ROOT / 'no_load_pilot.json').write_text(json.dumps(dict(warmups=warmups, tasks=pilot_tasks, rows=rows), indent=2) + '\n', encoding='utf-8')
for form in ('original', 'compact'):
    selected = [row for row in rows if row['form'] == form]
    print(form, 'accuracy', mean(row['correct'] for row in selected),
          'median ms', median(row['wallMs'] for row in selected),
          'mean prompt', mean(row['tokenizerPromptTokens'] for row in selected), flush=True)
