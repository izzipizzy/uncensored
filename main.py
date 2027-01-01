import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess as sp
import sys
import time

import requests

PRIVATE = Path('.private')
KEY = PRIVATE / 'key'
# Qwen4 требует llama.cpp не старее b12971.
IMAGE = 'ghcr.io/ggml-org/llama.cpp:server-cuda-b13559'
CATALOG = json.loads(Path('models.json').read_text())
MODELS = CATALOG['models']
PORT = 18080  # на этом компьютере
# На машине. Не 8080: его Vast.ai сам открывает в интернет, а у модели нет пароля.
REMOTE_PORT = 18080
# Оттуда не отвечал SSH и не скачивалась модель: Hugging Face в Китае часто недоступен.
EXCLUDED = ('CN',)
TERMS = {'15m': 0.25, '30m': 0.5, '1': 1, '2': 2}
# Контекст в тысячах токенов, по 1024.
CONTEXT = 256
MIN_CONTEXT = 128
# Старые машины помечены glm-…: их тоже считаем своими.
LABEL = re.compile(r'(?:uncensored|glm)-\d+-([a-z0-9]+)(?:-(\d+)k)?')


def size_gb(model):
    return sum(f['size'] for f in model['files']) / 1e9


def load_minutes(model):
    # На минимальной скорости из query(): 500 Мбит/с.
    return size_gb(model) * 8000 / 500 / 60


def term(hours):
    return f'{hours:g} ч' if hours >= 1 else f'{hours * 60:g} мин'


def check_term(name, hours):
    # 10 минут сверху: образ, запуск модели и хоть немного работы.
    need = load_minutes(MODELS[name]) + 10
    if hours * 60 < need:
        enough = next(t for t, h in TERMS.items() if h * 60 >= need)
        sys.exit(f'{term(hours)} мало для {name}: загрузка до ~{load_minutes(MODELS[name]):.0f} мин. '
                 f'Укажи срок {enough} или больше.')


def with_context(name, size=CONTEXT):
    model = MODELS[name]
    limit = model['max_context'] // 1024
    if size > limit:
        sys.exit(f'У {name} контекст не больше {limit}k.')
    # В models.json context_gb указан для 128К. Контекст и ещё 8 ГБ модели должны влезть в видеопамять.
    memory = model['context_gb'] * size / 128
    return dict(model, context=size * 1024, context_gb=memory,
                min_vram_gb=max(model['min_vram_gb'], math.floor(memory + 8)))


def context_size(text):
    match = re.fullmatch(r'(\d+)([km])', text.lower())
    size = int(match[1]) * (1024 if match[2] == 'm' else 1) if match else 0
    if size < MIN_CONTEXT:
        raise argparse.ArgumentTypeError(f'нужно от {MIN_CONTEXT}k, например 512k или 1m')
    return size


def disk_gb(model):
    return math.ceil(size_gb(model)) + 38 + model.get('extra_disk_gb', 0)


def bandwidth(text):
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not 0 < value < 1000:
        raise argparse.ArgumentTypeError('нужно число ГБ/с, например 40')
    return value


def price(text):
    value = float(text)
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError('нужно число больше нуля')
    return value


def speed_range(row, model):
    """Грубо, токенов в секунду от и до: сколько памяти надо прочитать на один токен."""
    bandwidth = row.get('gpu_mem_bw')
    if not bandwidth:
        return 0, 0
    # Basalt запускается на одной карте, остальные простаивают.
    cards = 1 if model.get('engine') == 'basalt' else row['num_gpus']
    memory = row['gpu_total_ram'] * cards / row['num_gpus']
    # Контекст и служебные буферы каждой карты.
    room = memory * 1.048576 / 1000 - 1.5 * cards - model['context_gb']
    on_gpu = min(1, max(0, room / model['gpu_gb']))
    result = []
    # Скорость обычной памяти Vast.ai не сообщает: берём от 15 до 80 ГБ/с.
    for factor, ram in zip(model['speed_factor'], (15, 80)):
        seconds = model['active_gb'] * (on_gpu / (bandwidth * factor) + (1 - on_gpu) / ram)
        result.append(1 / seconds)
    return tuple(result)


def speed(row, model):
    low, high = speed_range(row, model)
    if not high:
        return '?'
    return '–'.join(f'{v:.0f}' if v < 20 else f'{round(v / 5) * 5}' for v in (low, high))


def country(row):
    # Vast.ai пишет «Italy, IT» или просто «, IT».
    return (row.get('geolocation') or '').rsplit(',', 1)[-1].strip() or '?'


# Поиск Vast.ai различает регистр: RTX 5070 Ti найдёт, RTX 5070 TI — нет. Карты не из списка ищем как написано.
GPUS = '''A100 PCIE, A100 SXM4, CMP 170HX, GB10, H100 NVL, H100 PCIE, H100 SXM, H200, H200 NVL, L40, L40S, RTX 3060,
RTX 3060 Ti, RTX 3070, RTX 3070 Ti, RTX 3080, RTX 3080 Ti, RTX 3090, RTX 4060, RTX 4060 Ti, RTX 4070 Ti, RTX 4070S,
RTX 4070S Ti, RTX 4080, RTX 4080S, RTX 4090, RTX 4090D, RTX 5060, RTX 5060 Ti, RTX 5070, RTX 5070 Ti, RTX 5080, RTX 5090,
RTX 6000Ada, RTX 6000D, RTX A4000, RTX A4500, RTX A6000, RTX PRO 4000, RTX PRO 4500, RTX PRO 5000, RTX PRO 6000 Max-Q,
RTX PRO 6000 S, RTX PRO 6000 WS'''.replace('\n', ' ').split(', ')


def gpu_names(text):
    def short(name):
        return re.sub(r'[^a-z0-9]|nvidia|geforce|rtx|cmp', '', name.lower())
    if not re.fullmatch(r'[A-Za-z0-9 _-]+', text) or not short(text):
        raise argparse.ArgumentTypeError('укажи видеокарту, например "5070 ti" или 5090')
    want = short(text)
    # Имя означает всю семью: 5060 — это и 5060 Ti, a100 — оба варианта. Но 507 — не 5070: после имени не цифра.
    family = [g for g in GPUS if short(g).startswith(want) and not short(g)[len(want):len(want) + 1].isdigit()]
    return family or [' '.join(
        {'rtx': 'RTX', 'ti': 'Ti'}.get(w.lower(), w) for w in text.replace('_', ' ').split())]


def query(model, max_price):
    return (f"verified=true rentable=true rented=false gpu_total_ram>={model['min_vram_gb']} "
            f"cpu_ram>={model['min_ram_gb']} inet_down>=500 disk_space>={disk_gb(model)} cuda_vers>=12.8 "
            f"geolocation notin [{','.join(EXCLUDED)}] "
            f'dph_total<={max_price:g} cpu_arch=amd64 compute_cap>=750 reliability>=0.97 {model.get("search", "")}').strip()


def key():
    if not KEY.exists():
        sys.exit('Сначала ./uncensored login')
    return KEY.read_text().strip()


class Rejected(RuntimeError):
    """Vast.ai точно отказал: ничего не создано."""


def reason(stderr, token):
    # С --raw CLI пишет ошибку в stderr строкой JSON, а код возврата оставляет 0.
    lines = [x.strip() for x in stderr.splitlines() if x.strip()]
    status, text = 0, lines[-1] if lines else 'пустой ответ'
    for line in reversed(lines):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get('error'):
            status, text = data.get('status_code') or 0, str(data.get('msg') or 'без пояснения')
            break
    if token:
        text = text.replace(token, '***')
    return status, text[:300]


def cli(*args, token=None):
    env = os.environ.copy()
    env.pop('VAST_URL', None)
    env.pop('VAST_API_KEY', None)
    if token:
        env['VAST_API_KEY'] = token
    try:
        result = sp.run(['.venv/bin/vastai', *map(str, args), '--raw', '--retry', '1'],
                        capture_output=True, text=True, timeout=60, env=env)
    except sp.TimeoutExpired:
        raise RuntimeError('Vast.ai не ответил за 60 секунд.') from None
    if result.returncode or not result.stdout.strip():
        status, text = reason(result.stderr, token)
        if 400 <= status < 500:
            raise Rejected(f'Vast.ai отклонил запрос ({status}): {text}')
        raise RuntimeError(f'Vast.ai не подтвердил операцию: {text}')
    data = json.loads(result.stdout)
    if isinstance(data, dict) and data.get('success') is False:
        raise Rejected(f"Vast.ai отклонил запрос: {data.get('msg') or data.get('error') or 'без пояснения'}")
    return data


def estimate(row, hours, model):
    # Weights + 13 GB allowance for image and traffic. Not a billing limit.
    return row['dph_total'] * hours + (size_gb(model) + 13) * row['inet_down_cost'] + row['inet_up_cost']


def offers(hours, model, max_price, sort='speed', offer=None, gpus=None, pcie=None):
    # Vast.ai отдаёт не больше 64 офферов за запрос, и набор каждый раз разный.
    # Поэтому список собираем из трёх порядков, а один оффер ищем по номеру.
    text, orders = query(model, max_price), ['gpu_mem_bw-', 'dph_total', 'gpu_total_ram-']
    if gpus:
        text += f" gpu_name in [{','.join(g.replace(' ', '_') for g in gpus)}]"
    if pcie:
        text += f' pcie_bw>={pcie:g}'
    if offer is not None:
        # Поле id поиск не понимает, номер оффера лежит в ask_contract_id.
        text, orders = f'{text} ask_contract_id={offer}', orders[:1]

    def fetch(order):
        return cli('search', 'offers', text, '--storage', disk_gb(model), '--limit', 64, '-o', order)

    with ThreadPoolExecutor(len(orders)) as pool:
        found = [r for part in pool.map(fetch, orders) for r in part]
    # Одинаковые части одной машины приходят под разными номерами.
    rows = {(r['machine_id'], r['num_gpus'], r['dph_total']): r for r in found}.values()
    eligible = [r for r in rows if r['verification'] == 'verified' and r['gpu_arch'] == 'nvidia'
                and country(r) not in EXCLUDED
                and r['duration'] >= hours * 3600 and r['dph_total'] <= max_price
                and estimate(r, hours, model) <= max(1, max_price) * max(1, hours)]
    first = {
        'speed': lambda r: -sum(speed_range(r, model)),
        'price': lambda r: 0,
        'vram': lambda r: -r['gpu_total_ram'],
    }[sort]
    # При равенстве сверху то, что дешевле с трафиком.
    return sorted(eligible, key=lambda r: (first(r), estimate(r, hours, model)))


def display(rows, hours, model):
    print(f'{model["name"]} · {term(hours)} · контекст {model["context"] // 1024}k · GPU + RAM · итог с оценкой трафика')
    print('Оффер     GPU                      VRAM   RAM  Страна  Мбит/с  Обмен  $/ч    ~$итог  ~ток/с')
    for r in rows:
        gpu = f"{r['num_gpus']}× {r['gpu_name']}"
        print(f"{r['id']:<10}{gpu:<25}{r['gpu_total_ram']/1024:4.0f} {r['cpu_ram']/1024:5.0f}  {country(r):<6}"
              f" {r['inet_down']:8.0f}  {r.get('pcie_bw') or 0:5.1f}  {r['dph_total']:.3f}  {estimate(r, hours, model):.3f}   {speed(r, model)}")
    if not rows:
        print('Подходящих предложений сейчас нет.')


def destroy(i):
    response = requests.delete(f'https://console.vast.ai/api/v0/instances/{i}/',
                               headers={'Authorization': 'Bearer ' + key()}, timeout=20)
    response.raise_for_status()
    if not response.json().get('success'):
        raise RuntimeError('Удаление не подтверждено! Проверь https://cloud.vast.ai/instances/')
    print(f'Vast.ai принял удаление {i}.', flush=True)


def watch(i, deadline):
    while time.time() < deadline:
        time.sleep(min(15, max(0, deadline - time.time())))
    for _ in range(60):
        try:
            destroy(i)
            return
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return
        except (requests.RequestException, RuntimeError, OSError):
            pass
        time.sleep(30)
    sys.exit('Не удалось подтвердить удаление!')


def start_watch(i, deadline):
    with (PRIVATE / f'{i}.log').open('a') as log:
        return sp.Popen([sys.executable, 'main.py', '_watch', str(i), str(deadline)],
                        start_new_session=True, stdin=sp.DEVNULL, stdout=log, stderr=log)


def watchers(i):
    """Номера процессов локального таймера этой машины."""
    found = []
    for line in sp.run(['ps', '-axo', 'pid=,command='], capture_output=True, text=True, check=True).stdout.splitlines():
        pid, _, command = line.strip().partition(' ')
        if re.search(rf' main\.py _watch {i} \d+$', command):
            found.append(int(pid))
    return found


def extend(i, r, hours):
    """Новые таймеры запускаются до остановки старых: машина не остаётся без автоудаления."""
    old = int(r['label'].split('-')[1])
    deadline = old + int(hours * 3600)
    if old - time.time() < 60:
        sys.exit('До удаления меньше минуты, продлить уже нельзя.')
    if r.get('end_date') and deadline > r['end_date']:
        sys.exit(f"Владелец сдаёт машину только до {time.ctime(r['end_date'])}. Укажи срок меньше.")
    print(f'Сейчас удаление в {time.ctime(old)}, станет в {time.ctime(deadline)}.')
    print(f"Продление на {term(hours)}: ${r['dph_total'] * hours:.2f} без трафика.")
    before = watchers(i)
    if not before:
        print('На этом компьютере таймера нет. Если машина арендована с другого, его таймер удалит её в старое время.')
    if input(f'Для платного продления введи {i}: ').strip() != str(i):
        sys.exit('Отменено.')
    host, port = wait_ssh(i, r)

    def remote(command, text=None):
        result = sp.run(['ssh', '-a', '-p', str(port), '-o', 'ConnectTimeout=15', 'root@' + host, command],
                        input=text, stdout=sp.PIPE, text=True, timeout=90)
        lines = result.stdout.strip().splitlines()
        return result.returncode, lines[-1] if lines else 'нет ответа по SSH'

    unchanged = f'Не продлено, удаление по-прежнему в {time.ctime(old)}.'
    # Новый файл, а не запись поверх: старый может исполняться прямо сейчас.
    code, answer = remote('cat > /root/extend.new && mv /root/extend.new /root/extend.sh && '
                          f'bash /root/extend.sh start {deadline}', Path('extend.sh').read_text())
    started = re.fullmatch(r'timer (\d+)', answer)
    if code or not started:
        sys.exit(f'{unchanged} Машина ответила: {answer}')
    local = start_watch(i, deadline)
    time.sleep(1)
    if local.poll() is not None:
        sys.exit(f'{unchanged} Не запустился таймер на этом компьютере.')
    code, answer = remote(f'bash /root/extend.sh drop {started[1]}')
    if code or answer != 'dropped':
        sys.exit(f'Старый таймер на машине, возможно, остался: считай, что удаление в {time.ctime(old)}. '
                 f'Повтори команду. Машина ответила: {answer}')
    for pid in before:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    print(f'Продлено. Удаление в {time.ctime(deadline)}. Досрочно: ./uncensored destroy {i}', flush=True)
    # В метке хранится время удаления, от него считается следующее продление.
    try:
        cli('label', 'instance', i, re.sub(r'^(uncensored|glm)-\d+', rf'\1-{deadline}', r['label']), token=key())
    except (RuntimeError, ValueError) as e:
        print(f'Метка машины не обновилась, следующее продление посчитается от старого времени: {e}')


def find_created(label, token):
    # Ответ на создание потерян, но машина могла появиться. Ищем по метке.
    for attempt in range(6):
        if attempt:
            time.sleep(10)
        try:
            for r in cli('show', 'instances', token=token):
                if r.get('label') == label:
                    return int(r['id'])
        except (RuntimeError, ValueError):
            pass
    return None


def rent(offer, hours, name, max_price, context=CONTEXT, parallel=1):
    model = with_context(name, context)
    # Strata runs the catalog's Qwen model on NVIDIA, where it supports up to 16 slots.
    parallel_limit = {'strata': 16, 'basalt': 64}.get(model.get('engine'), 256)
    if not 1 <= parallel <= parallel_limit:
        sys.exit(f'Для {name} укажи --parallel от 1 до {parallel_limit}.')
    token = key()
    row = next((r for r in offers(hours, model, max_price, offer=offer) if r['id'] == offer), None)
    if not row:
        # Самая частая причина отказа — предел цены, а не пропавший оффер.
        row = next((r for r in offers(hours, model, 1000, offer=offer) if r['id'] == offer), None)
        if row:
            total = estimate(row, hours, model)
            limit = math.ceil(max(row['dph_total'], total / max(1, hours)))
            sys.exit(f"Оффер на месте, но дороже предела ${max_price:g}: ${row['dph_total']:.2f} за час, "
                     f'итог с трафиком ${total:.2f}. Добавь к команде: --max-price {limit}')
        sys.exit('Оффер исчез или не проходит фильтры. Повтори ./uncensored offers с теми же параметрами.')
    display([row], hours, model)
    print(f'Время включает загрузку ~{size_gb(model):.0f} ГБ. Итог не гарантирован. По таймеру машина и данные удаляются.')
    if input('Для платной аренды введи номер оффера: ').strip() != str(offer):
        sys.exit('Отменено.')
    fresh = next((r for r in offers(hours, model, max_price, offer=offer) if r['id'] == offer), None)
    if not fresh or estimate(fresh, hours, model) > estimate(row, hours, model):
        sys.exit('Цена выросла или оффер недоступен. Повтори поиск.')
    deadline = int(time.time() + hours * 3600)
    script = startup(name, deadline, context, parallel)
    print('При потере связи проверь https://cloud.vast.ai/instances/ перед повтором.', flush=True)
    label = f'uncensored-{deadline}-{name}-{context}k'
    try:
        result = cli('create', 'instance', offer, '--disk', disk_gb(model), '--image', IMAGE, '--ssh',
                     '--cancel-unavail', '--label', label, '--onstart-cmd', script, token=token)
        i = int(result['new_contract'])
    except Rejected:
        raise
    except (RuntimeError, ValueError, KeyError, TypeError) as e:
        print(f'{e}\nОтвет о создании не получен. Ищу машину по метке {label}, до нескольких минут.', flush=True)
        i = find_created(label, token)
        if i is None:
            sys.exit(f'Машина {label} не найдена, но могла быть создана. Не повторяй аренду, пока не проверишь '
                     'https://cloud.vast.ai/instances/')
    print(f'Инстанс {i}. Удаление в {time.ctime(deadline)}. Досрочно: ./uncensored destroy {i}', flush=True)
    try:
        start_watch(i, deadline)
    except OSError:
        print('Не запустился резервный таймер. Удаляю машину.')
        destroy(i)
        raise
    instructions(i, name)


def startup(name, deadline, context=CONTEXT, parallel=1):
    model = with_context(name, context)
    # Эти значения попадают в shell-скрипт на оплаченной машине.
    for text in [model['repo'], model['revision'], *(f['path'] for f in model['files'])]:
        if not re.fullmatch(r'[\w./-]+', text, re.ASCII):
            sys.exit(f'models.json, {name}: недопустимые символы в «{text}».')
    script = Path('startup.sh').read_text()
    for mark, value in {
        '__DEADLINE__': deadline,
        '__BASE__': f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}",
        '__FILES__': '\n'.join(f"{f['size']} {f['path']}" for f in model['files']),
        '__CONTEXT__': model['context'],
        '__PARALLEL__': parallel,
        '__ALIAS__': name,
        '__PORT__': REMOTE_PORT,
        '__ENGINE__': model.get('engine', 'llama'),
    }.items():
        script = script.replace(mark, str(value))
    return script


def ssh_ready(host, port):
    try:
        with socket.create_connection((host, port), timeout=8) as link:
            return link.recv(4) == b'SSH-'
    except OSError:
        return False


def wait_ssh(i, r):
    # Пока Vast.ai скачивает образ, SSH молчит, и пустой экран выглядит как поломка.
    shown = None
    while True:
        host, port = r.get('ssh_host') or '', r.get('ssh_port')
        status = r.get('actual_status') or 'создаётся'
        if status == 'running' and port and re.fullmatch(r'[a-zA-Z0-9.-]+\.vast\.ai', host) and ssh_ready(host, int(port)):
            return host, int(port)
        if status in ('exited', 'offline'):
            sys.exit(f'Машина не работает ({status}). Удали её: ./uncensored destroy {i}')
        detail = ((r.get('status_msg') or '').strip().splitlines() or [''])[-1][:80]
        state = {'loading': 'скачивается образ', 'running': 'запускается SSH'}.get(status, status)
        line = f'Машина ещё не готова: {state}. {detail}'.strip()
        if line != shown:
            print(time.strftime('%H:%M:%S'), line, flush=True)
            shown = line
        time.sleep(5)
        try:
            r = cli('show', 'instance', i, token=key())
        except Rejected:
            raise
        except RuntimeError:
            continue
        if r.get('id') != i:
            sys.exit('Машины больше нет.')


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(('127.0.0.1', port)) == 0:
            return False
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', port))
        except OSError:
            return False
    return True


def local_port(wanted):
    if wanted:
        if not port_free(wanted):
            sys.exit(f'Порт {wanted} занят. Укажи другой или убери --port.')
        return wanted
    for port in range(PORT, PORT + 100):
        if port_free(port):
            return port
    sys.exit('Нет свободного порта. Укажи его через --port.')


def port_number(text):
    value = int(text)
    if not 1024 <= value <= 65535:
        raise argparse.ArgumentTypeError('нужен порт от 1024 до 65535')
    return value


def opencode_config(name, port, context=CONTEXT):
    model = with_context(name, context)
    config = json.loads(Path('uncensored-opencode.json').read_text())
    provider, = config['provider']
    config['model'] = config['small_model'] = f'{provider}/{name}'
    config['provider'][provider]['options']['baseURL'] = f'http://127.0.0.1:{port}/v1'
    config['provider'][provider]['models'] = {name: {
        'name': model['name'], 'tool_call': True,
        'modalities': {'input': ['text', 'image'], 'output': ['text']},
        'limit': {'context': model['context'], 'output': model['output']}}}
    path = PRIVATE / f'opencode-{name}.json'
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    return path.resolve()


def show_models():
    for name, m in MODELS.items():
        mark = ' (по умолчанию)' if name == CATALOG['default'] else ''
        print(f"{name}{mark}: {m['name']}\n  {m['note']}\n  {size_gb(m):.0f} ГБ, загрузка до ~{load_minutes(m):.0f} мин, "
              f"контекст {CONTEXT}k, можно до {m['max_context'] // 1024}k, память машины от {m['min_ram_gb']} ГБ")


def search(words, limit):
    found = {}
    for kind in ['abliterated', 'uncensored', 'heretic', 'derestricted']:
        try:
            response = requests.get('https://huggingface.co/api/models', timeout=30, params={
                'search': ' '.join([*words, kind]), 'filter': 'gguf', 'sort': 'downloads',
                'direction': -1, 'limit': 100})
            response.raise_for_status()
            found.update((m['id'], m) for m in response.json())
        except (requests.RequestException, ValueError) as e:
            sys.exit(f'Hugging Face не ответил: {e}')
    # Без моделей для картинок, видео и звука. Тип указан не у всех.
    rows = [m for m in found.values()
            if m.get('pipeline_tag') in (None, 'text-generation', 'image-text-to-text')]
    rows.sort(key=lambda m: -(m.get('downloads') or 0))
    if not rows:
        print('Ничего не найдено.')
        return
    known = {m['repo']: name for name, m in MODELS.items()}
    print('Загрузок/мес   Лайки  Создана     ID')
    for m in rows[:limit]:
        mark = f"  [--model {known[m['id']]}]" if m['id'] in known else ''
        print(f"{m.get('downloads') or 0:>12} {m.get('likes') or 0:>7}  {(m.get('createdAt') or '')[:10]:<10}  {m['id']}{mark}")
    print('Арендовать можно модели с пометкой --model. Остальные сначала добавь в models.json.')


def instructions(i, name):
    print(f"Модель: {MODELS[name]['name']}")
    print(f'1. Следить за загрузкой: ./uncensored logs {i}')
    print(f'2. Когда модель загрузится, открыть туннель: ./uncensored chat {i}')
    print('   Команда напечатает адрес чата и команду для OpenCode.', flush=True)


def connection(name, port, context=CONTEXT):
    config = shlex.quote(str(opencode_config(name, port, context)))
    print(f"Модель: {MODELS[name]['name']}")
    print(f'Чат в браузере: http://127.0.0.1:{port}')
    print('Страница откроется, когда модель загрузится. Ход загрузки: ./uncensored logs в другом терминале.')
    print('OpenCode, в другом терминале, в папке нужного проекта:')
    print(f'OPENCODE_CONFIG={config} opencode --standalone')
    print('Не закрывай этот терминал. Ctrl+C закроет только туннель, машина продолжит работать.', flush=True)


def main():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    p = argparse.ArgumentParser(description='Vast.ai · модели без цензуры на срок от 15 минут до 2 часов')
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ['login', 'models', 'search', 'status', 'offers', 'rent', 'logs', 'chat', 'how', 'extend', 'destroy']:
        cmd = sub.add_parser(name)
        if name in ['rent', 'logs', 'chat', 'how', 'extend', 'destroy']:
            cmd.add_argument('id', type=int, help='ID оффера' if name == 'rent' else 'ID инстанса')
        if name == 'extend':
            cmd.add_argument('term', choices=list(TERMS), help='на сколько продлить: 15m, 30m, 1 или 2 часа')
        if name in ['offers', 'rent']:
            cmd.add_argument('term', choices=list(TERMS), nargs='?', default='1',
                             help='срок: 15m, 30m, 1 или 2 часа; по умолчанию 1')
            cmd.add_argument('--model', choices=list(MODELS), default=CATALOG['default'],
                             help='модель из ./uncensored models')
            cmd.add_argument('--max-price', type=price, default=1, metavar='ДОЛЛАРЫ',
                             help='максимум за час машины, по умолчанию 1')
            cmd.add_argument('--context', type=context_size, default=CONTEXT, metavar='РАЗМЕР',
                             help=f'контекст от {MIN_CONTEXT}k, например 512k или 1m; по умолчанию {CONTEXT}k')
        if name == 'offers':
            cmd.add_argument('--sort', choices=['speed', 'price', 'vram'], default='speed',
                             help='сверху: быстрые, дешёвые с трафиком или с большей видеопамятью; по умолчанию speed')
            cmd.add_argument('--gpu', type=gpu_names, metavar='КАРТА',
                             help='только эта видеокарта, например "5070 ti" или 5090; по умолчанию любая')
            cmd.add_argument('--pcie', type=bandwidth, metavar='ГБ/С',
                             help='обмен видеокарты с обычной памятью не медленнее, например 40; по умолчанию любой')
        if name == 'rent':
            cmd.add_argument('--parallel', type=int, default=1, metavar='N',
                             help='запрошенное число одновременных запросов, по умолчанию 1')
        if name == 'chat':
            cmd.add_argument('--port', type=port_number, help=f'порт на этом компьютере, иначе первый свободный от {PORT}')
        if name == 'search':
            cmd.add_argument('words', nargs='*', help='слова из названия, например qwen4')
            cmd.add_argument('--limit', type=int, default=20, help='сколько показать, по умолчанию 20')
    a = p.parse_args()
    if a.cmd == 'login':
        if not sys.stdin.isatty():
            sys.exit('Запусти login в терминале.')
        token = getpass.getpass('Новый API-ключ Vast.ai: ').strip()
        if not token:
            sys.exit('Пустой ключ.')
        cli('show', 'instances', token=token)
        tmp = PRIVATE / 'key.new'
        tmp.write_text(token)
        tmp.chmod(0o600)
        tmp.replace(KEY)
        print('Доступ проверен. Ключ сохранён в .private/key (600).')
    elif a.cmd == 'models':
        show_models()
    elif a.cmd == 'search':
        search(a.words, max(1, a.limit))
    elif a.cmd == 'offers':
        hours, model = TERMS[a.term], with_context(a.model, a.context)
        check_term(a.model, hours)
        if a.gpu:
            print('Видеокарта:', ', '.join(a.gpu))
        display(offers(hours, model, a.max_price, a.sort, gpus=a.gpu, pcie=a.pcie)[:15], hours, model)
        print('ток/с — грубая оценка для короткого диалога, на длинном медленнее.')
        print('Обмен — ГБ/с между видеокартой и обычной памятью. Важен, если модель не помещается в видеопамять.')
    elif a.cmd == 'rent':
        check_term(a.model, TERMS[a.term])
        rent(a.id, TERMS[a.term], a.model, a.max_price, a.context, a.parallel)
    elif a.cmd == 'status':
        rows = cli('show', 'instances', token=key())
        for r in rows:
            print(r['id'], r.get('label'), r.get('actual_status'), r.get('gpu_name'), r.get('status_msg') or '')
        if not rows:
            print('Инстансов нет.')
    else:
        r = cli('show', 'instance', a.id, token=key())
        label = LABEL.fullmatch(r.get('label') or '')
        if r.get('id') != a.id or not label:
            sys.exit('Инстанс не найден или создан не через ./uncensored.')
        if a.cmd == 'how':
            if label[1] not in MODELS:
                sys.exit(f'Модели {label[1]} больше нет в models.json.')
            instructions(a.id, label[1])
            return
        if a.cmd == 'extend':
            extend(a.id, r, TERMS[a.term])
            return
        if a.cmd == 'destroy':
            if input(f'Удалить машину и все данные? Введи {a.id}: ').strip() == str(a.id):
                destroy(a.id)
            return
        host, remote = wait_ssh(a.id, r)
        ssh = ['ssh', '-a', '-p', str(remote), '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15']
        if a.cmd == 'chat':
            if label[1] not in MODELS:
                sys.exit(f'Модели {label[1]} больше нет в models.json.')
            port = local_port(a.port)
            connection(label[1], port, int(label[2] or MIN_CONTEXT))
            ssh.extend(['-N', '-L', f'127.0.0.1:{port}:127.0.0.1:{REMOTE_PORT}'])
        ssh.append('root@' + host)
        if a.cmd == 'logs':
            # На машинах, арендованных до переименования, журнал называется glm.log.
            ssh.append('tail -n 40 -F $(ls /tmp/uncensored.log 2>/dev/null || echo /tmp/glm.log)')
        os.execvp('ssh', ssh)


if __name__ == '__main__':
    try:
        if len(sys.argv) == 4 and sys.argv[1] == '_watch':
            watch(int(sys.argv[2]), int(sys.argv[3]))
        else:
            main()
    except KeyboardInterrupt:
        sys.exit('\nПрервано. Арендованные машины продолжают работать: ./uncensored status')
    except (RuntimeError, ValueError, KeyError, sp.TimeoutExpired, requests.RequestException) as e:
        sys.exit(f'{e}\nПроверь https://cloud.vast.ai/instances/')
