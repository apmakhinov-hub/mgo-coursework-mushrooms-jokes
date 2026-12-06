import json, re, os, random, hashlib
from collections import Counter

RAW = r"C:\Users\apmak\AppData\Local\Temp\opencode\jokes_raw.json"
OUT = r"C:\Users\apmak\AppData\Local\Temp\opencode\jokes_clean"
os.makedirs(OUT, exist_ok=True)

with open(RAW, encoding="utf-8") as f:
    data = json.load(f)

def walk(obj):
    if isinstance(obj, str): yield obj
    elif isinstance(obj, list):
        for x in obj: yield from walk(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, str): yield v
            elif isinstance(v, (list, dict)): yield from walk(v)

texts = list(walk(data))

# Cyrillic/Latin homoglyph normalization for filtering
HOMO = str.maketrans("aceopxykABCEHKMOPTXY", "асеорхукАВСЕНКМОРТХУ")

BAD = re.compile(r"(?i)("
    r"ху[йяеё]|хер|пизд|еб[аоуы]|ёб|бля|сук[аи]|суч|муд[ао]|залуп|дроч|онани|мастурб|порн|секс|эрот|извращ|"
    r"трах|минет|оральн|анальн|член|пенис|вагин|сиськ|груд[ьи]|жоп|задниц|попк|письк|писю|трусик|гол(ый|ая|ые)|"
    r"нудист|проститут|шлюх|бляд|девствен|месячн|менструац|аборт|изнасил|насил|убий|убей|смерт|труп|повесил|зарезал|"
    r"наркот|героин|кокаин|марихуан|спид|вич|блев|рвот|геморро|туалет|сортир|какаш|пукн|перд|моч(а|и)|"
    r"тюрьм|зэк|лагер|кров|расчлен|маньяк|суицид|повес|алкогол|пьян|водк|пиво|самогон|"
    r"политик|путин|медведев|трамп|байден|навальн|собянин|лукашенко|саакашвили|киркоров|пирцхалав|соловьев|"
    r"украин|крым|донбасс|росси|сша|лондон|вашингтон|кремл|госдум|конституц|госсовет|депутат|президент|"
    r"правительств|войн|арми|ракет|бомб|теракт|спецоперац|мобилизац|евре|чукч|грузин|армян|узбек|татар|"
    r"кавказ|азерб|молдав|цыган|одесс|иракли|церков|религи|бог[ау]?\b|инвалид|психбольн|"
    r"киск|побре|выпор|порк|порот|патриарх|кирилл|батюшк|монах|храм|молитв|грех|"
    r"груд|цыцк|отверсти|сталин|пупок|позвоночник|потеет|эрекц|оргазм|интим|постел|раздева|обнаж|"
    r"дура|дурак|идиот|дебил|кретин|деградир|майбах|новый русск|блондинк|"
    r"любовник|любовниц|измен(а|я|яет|ял)|адюльтер|гей|гомо|лесби|"
    r"толст|жирн|урод|страшн|лох|чмо|быдл|"
    r"http|www\.|\.com|\.ru|@[a-z0-9_]+|t\.me|telegram"
    r")")

CLASSIC = re.compile(r"(?i)(вовочка|штирлиц|приходит|заходит|спрашивает|говорит|отвечает|мужик|женщина|муж\b|жена|"
                      r"врач|сын|дочь|отец|мать|начальник|программист|студент|профессор|учитель|"
                      r"покупатель|продавец|клиент|официант|таксист|милиционер|полицейск|судья|адвокат)")

def clean(t):
    t = t.replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    t = t.replace("``", '"').replace("''", '"')
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"([,.!?;:])([А-Яа-яЁё])", r"\1 \2", t)
    return t.strip(" \n\t\"'")

seen = set()
candidates = []
stats = Counter()
for t in texts:
    if not isinstance(t, str): continue
    t = clean(t)
    if not (60 <= len(t) <= 300):
        stats["length"] += 1; continue
    if BAD.search(t.translate(HOMO)):
        stats["bad"] += 1; continue
    if len(re.findall(r"[A-Za-z]", t)) > 1 or re.search(r"[А-Яа-я]:[А-Яа-я]", t):
        stats["latin"] += 1; continue
    if len(re.findall(r"[А-Яа-яЁё]", t)) < 30:
        stats["russian"] += 1; continue
    if t.count("\n") > 5:
        stats["lines"] += 1; continue
    if len(re.findall(r"[A-ZА-Я]{4,}", t)) > 2:
        stats["caps"] += 1; continue
    n = re.sub(r"\s+", " ", t.lower()).strip()
    h = hashlib.md5(n.encode("utf-8")).hexdigest()
    if h in seen:
        stats["dup"] += 1; continue
    seen.add(h)
    score = 0
    if t.startswith("-") or "\n-" in t or "\n -" in t: score += 2
    if CLASSIC.search(t): score += 1
    if 80 <= len(t) <= 220: score += 1
    if t.endswith((".", "!", "?", '"')): score += 1
    candidates.append((score, t))

print("candidates", len(candidates), stats)
candidates.sort(key=lambda x: (-x[0], -len(x[1])))
random.seed(13)
selected = [t for score, t in candidates[:10000]]
random.shuffle(selected)
jokes = selected[:8000]
print("selected", len(jokes), "avg", sum(map(len, jokes)) / len(jokes))

def write_jsonl(path, arr):
    with open(path, "w", encoding="utf-8") as f:
        for t in arr:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

write_jsonl(os.path.join(OUT, "train.jsonl"), jokes[:7000])
write_jsonl(os.path.join(OUT, "val.jsonl"), jokes[7000:7500])
write_jsonl(os.path.join(OUT, "test.jsonl"), jokes[7500:8000])
with open(os.path.join(OUT, "all.txt"), "w", encoding="utf-8") as f:
    f.write("\n\n".join(jokes))

print("samples:")
for t in jokes[:20]:
    print("---", t)
