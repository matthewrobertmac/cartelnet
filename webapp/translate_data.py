"""Render every data file the web pages read in English.

  * organisation names: legal forms translated (ТОВ -> LLC, ДП -> SE ...), common public-sector words translated
    (МІСЬКОЇ РАДИ -> City Council), proper names transliterated with Ukraine's official romanisation (KMU 2010);
    quoted brand names are transliterated and kept in capitals
  * regions: English oblast names
  * people (officers, local copy only): transliterated, title case
The Ukrainian originals are kept beside each file as <name>.uk.json; re-running always starts from those.
Run: python3 webapp/translate_data.py
"""
import json
import re
from functools import lru_cache
from pathlib import Path

here = Path(__file__).parent
FILES = ["watch_public.json", "watch_named.json", "lab_public.json", "lab_named.json", "insights.json"]
CYR = re.compile("[А-Яа-яІіЇїЄєҐґЁёЫыЭэЪъ]")

# ---------- transliteration (KMU 2010; Russian extras) ----------
T = {"а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "ie", "ж": "zh", "з": "z", "и": "y", "і": "i",
     "ї": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
     "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ь": "", "ю": "iu", "я": "ia", "ы": "y", "э": "e",
     "ё": "io", "ъ": "", "'": "", "’": "", "ʼ": ""}
INIT = {"є": "ye", "ї": "yi", "й": "y", "ю": "yu", "я": "ya", "ё": "yo"}


def translit(s: str) -> str:
    out, prev_letter = [], False
    i = 0
    while i < len(s):
        ch = s[i]
        lo = ch.lower()
        if lo == "з" and i + 1 < len(s) and s[i + 1].lower() == "г":
            r = "zgh"; i += 1; ch2 = s[i]
            up = ch.isupper() and ch2.isupper()
        elif lo in T:
            r = INIT[lo] if (not prev_letter and lo in INIT) else T[lo]
            up = ch.isupper()
        else:
            out.append(ch); prev_letter = ch.isalpha(); i += 1; continue
        nxt_up = i + 1 < len(s) and s[i + 1].isupper()
        prv_up = i > 0 and s[i - 1].isupper()
        if up and r:
            r = r.upper() if (nxt_up or prv_up) else r[0].upper() + r[1:]
        out.append(r); prev_letter = True; i += 1
    return "".join(out)


# ---------- legal forms and public-sector vocabulary ----------
LEGAL_LONG = [
    ("ТОВАРИСТВО З ОБМЕЖЕНОЮ ВІДПОВІДАЛЬНІСТЮ", "LLC"), ("ТОВАРИСТВО З ДОДАТКОВОЮ ВІДПОВІДАЛЬНІСТЮ", "ALC"),
    ("ПРИВАТНЕ АКЦІОНЕРНЕ ТОВАРИСТВО", "PrJSC"), ("ПУБЛІЧНЕ АКЦІОНЕРНЕ ТОВАРИСТВО", "PJSC"), ("АКЦІОНЕРНЕ ТОВАРИСТВО", "JSC"),
    ("ФІЗИЧНА ОСОБА-ПІДПРИЄМЕЦЬ", "Sole trader"), ("ФІЗИЧНА ОСОБА - ПІДПРИЄМЕЦЬ", "Sole trader"),
    ("КОМУНАЛЬНЕ НЕКОМЕРЦІЙНЕ ПІДПРИЄМСТВО", "Municipal Non-Profit Enterprise"), ("КОМУНАЛЬНЕ ПІДПРИЄМСТВО", "Municipal Enterprise"),
    ("ДЕРЖАВНЕ ПІДПРИЄМСТВО", "State Enterprise"), ("ПРИВАТНЕ ПІДПРИЄМСТВО", "Private Enterprise"), ("КОЛЕКТИВНЕ ПІДПРИЄМСТВО", "Collective Enterprise"),
    ("НАУКОВО-ВИРОБНИЧЕ ПІДПРИЄМСТВО", "Research and Production Enterprise"), ("СПІЛЬНЕ ПІДПРИЄМСТВО", "Joint Venture"),
    ("ФЕРМЕРСЬКЕ ГОСПОДАРСТВО", "Farm"), ("ВИРОБНИЧЕ ПІДПРИЄМСТВО", "Production Enterprise"),
]
ABBR = {"ТОВ": "LLC", "ТЗОВ": "LLC", "ТДВ": "ALC", "ПП": "PE", "ПРАТ": "PrJSC", "ПРАТ.": "PrJSC", "ПРАТ,": "PrJSC", "ПАТ": "PJSC", "АТ": "JSC",
        "ВАТ": "OJSC", "ЗАТ": "CJSC", "ДП": "SE", "КП": "ME", "КНП": "MNPE", "МКП": "Municipal Enterprise", "КЗ": "Municipal Institution",
        "КУ": "Municipal Institution", "ДУ": "State Institution", "ФОП": "Sole trader", "ФГ": "Farm", "СП": "JV", "НВП": "R&P Enterprise",
        "В/Ч": "Military Unit", "ВЧ": "Military Unit", "ЗДО": "Preschool", "ГУНП": "Main Police Directorate", "ГУ": "Main Directorate",
        "ТУ": "Territorial Directorate", "КНТ": "MNPE", "НЕМАЄ": "(not stated)", "ОБЛДЕРЖАДМІНІСТРАЦІЯ": "Regional State Administration",
        "ОДА": "Regional State Administration", "РДА": "District State Administration", "АМКУ": "Antimonopoly Committee",
        "МІНФІН": "Ministry of Finance", "МОЗ": "Ministry of Health", "МОН": "Ministry of Education", "ВИКОНКОМ": "Executive Committee",
        "ЖКГ": "Housing and Utilities", "УЖКГ": "Housing and Utilities Directorate"}
WORDS = {
    "РАДА": "Council", "РАДИ": "Council", "МІСЬКА": "City", "МІСЬКОЇ": "City", "МІСЬКИЙ": "City", "МІСЬКОГО": "City",
    "СІЛЬСЬКА": "Village", "СІЛЬСЬКОЇ": "Village", "СЕЛИЩНА": "Settlement", "СЕЛИЩНОЇ": "Settlement",
    "ОБЛАСНА": "Regional", "ОБЛАСНОЇ": "Regional", "ОБЛАСНИЙ": "Regional", "ОБЛАСНОГО": "Regional", "РАЙОННА": "District", "РАЙОННОЇ": "District",
    "РАЙОННИЙ": "District", "РАЙОННОГО": "District", "ДЕРЖАВНА": "State", "ДЕРЖАВНОЇ": "State", "ДЕРЖАВНИЙ": "State", "ДЕРЖАВНЕ": "State",
    "ДЕРЖАВНОГО": "State", "АДМІНІСТРАЦІЯ": "Administration", "АДМІНІСТРАЦІЇ": "Administration", "ВІДДІЛ": "Department", "ВІДДІЛУ": "Department",
    "УПРАВЛІННЯ": "Directorate", "ДЕПАРТАМЕНТ": "Department", "ДЕПАРТАМЕНТУ": "Department", "ОСВІТИ": "of Education", "ОСВІТА": "Education",
    "КУЛЬТУРИ": "Culture", "ТУРИЗМУ": "Tourism", "МОЛОДІ": "Youth", "СПОРТУ": "Sport", "СІМ'Ї": "Family", "СІМ’Ї": "Family",
    "ОХОРОНИ": "Protection", "ЗДОРОВ'Я": "Health", "ЗДОРОВ’Я": "Health", "ЛІКАРНЯ": "Hospital", "ЛІКАРНІ": "Hospital", "ЦЕНТР": "Centre",
    "ЦЕНТРУ": "Centre", "МЕДИЧНИЙ": "Medical", "МЕДИЧНОЇ": "Medical", "КЛІНІЧНА": "Clinical", "КЛІНІЧНИЙ": "Clinical", "ДИТЯЧА": "Children's",
    "ДИТЯЧИЙ": "Children's", "ШКОЛА": "School", "ЗАГАЛЬНООСВІТНЯ": "General Education", "НАВЧАЛЬНИЙ": "Educational", "ЗАКЛАД": "Institution",
    "ЗАКЛАДУ": "Institution", "ДОШКІЛЬНОЇ": "Preschool", "ДОШКІЛЬНОЇ.": "Preschool", "ЖИТЛОВО-КОМУНАЛЬНОГО": "Housing and Utilities",
    "ГОСПОДАРСТВА": "Economy", "ВИКОНАВЧИЙ": "Executive", "ВИКОНАВЧОГО": "Executive", "КОМІТЕТ": "Committee", "КОМІТЕТУ": "Committee",
    "СОЦІАЛЬНОГО": "Social", "ЗАХИСТУ": "Protection", "НАСЕЛЕННЯ": "Population", "ПОЛІЦІЇ": "Police", "НАЦІОНАЛЬНОЇ": "National",
    "НАЦІОНАЛЬНИЙ": "National", "НАЦІОНАЛЬНА": "National", "ГОЛОВНЕ": "Main", "СЛУЖБА": "Service", "СЛУЖБИ": "Service", "ВІЙСЬКОВА": "Military",
    "ВІЙСЬКОВОЇ": "Military", "ЧАСТИНА": "Unit", "МІНІСТЕРСТВО": "Ministry", "МІНІСТЕРСТВА": "Ministry", "ОБОРОНИ": "of Defence",
    "УКРАЇНИ": "of Ukraine", "УКРАЇНА": "Ukraine", "БАНК": "Bank", "ТА": "and", "І": "and", "Й": "and", "КОМУНАЛЬНЕ": "Municipal",
    "КОМУНАЛЬНИЙ": "Municipal", "КОМУНАЛЬНОГО": "Municipal", "КОМУНАЛЬНА": "Municipal", "НЕКОМЕРЦІЙНЕ": "Non-Profit", "ПІДПРИЄМСТВО": "Enterprise",
    "ПРИВАТНЕ": "Private", "АКЦІОНЕРНЕ": "Joint-Stock", "ТОВАРИСТВО": "Company", "ЛІЦЕЙ": "Lyceum", "ГІМНАЗІЯ": "Gymnasium", "ГІМНАЗІЇ": "Gymnasium",
    "САДОК": "Kindergarten", "ІНСТИТУТ": "Institute", "УНІВЕРСИТЕТ": "University", "АКАДЕМІЯ": "Academy", "ДОРІГ": "Roads", "ДОРОГИ": "Roads",
    "АВТОМОБІЛЬНИХ": "Highway", "ВОДОКАНАЛ": "Water Utility", "ФІНАНСОВЕ": "Financial", "ФІНАНСІВ": "Finance", "РАХУНКОВА": "Accounting",
    "ПАЛАТА": "Chamber", "ВИЩА": "High", "ПРАВОСУДДЯ": "of Justice", "СУД": "Court", "СУДУ": "Court", "ПРОКУРАТУРА": "Prosecutor's Office",
    "ОБЛАСТІ": "Oblast", "ОБЛАСТЬ": "Oblast", "РАЙОНУ": "District", "МІСТА": "City", "ДИРЕКЦІЯ": "Directorate", "ЕКСПЛУАТАЦІЇ": "Maintenance",
    "БУДІВНИЦТВА": "Construction", "КАПІТАЛЬНОГО": "Capital", "ІНФРАСТРУКТУРИ": "Infrastructure", "ЗАГАЛЬНОЇ": "General", "СЕРЕДНЬОЇ": "Secondary",
    "ПРОФЕСІЙНОЇ": "Vocational", "ПРАКТИКИ": "Practice", "ПЕРВИННОЇ": "Primary", "ДОПОМОГИ": "Care", "МЕДИКО-САНІТАРНОЇ": "Health",
    "ЕКСТРЕНОЇ": "Emergency", "НАДЗВИЧАЙНИХ": "Emergency", "СИТУАЦІЙ": "Situations", "ПОЖЕЖНО-РЯТУВАЛЬНИЙ": "Fire and Rescue", "ЗАГІН": "Unit",
    "ОКРЕМИЙ": "Separate", "ПРИКОРДОННОЇ": "Border", "ГВАРДІЇ": "Guard", "ЛІСОВЕ": "Forestry", "ЛІСОВОГО": "Forestry", "МИСЛИВСЬКОГО": "Hunting",
    "КОЛЕКТИВНЕ": "Collective", "НАУКОВО-ВИРОБНИЧЕ": "Research and Production", "НАУКОВО-ВИРОБНИЧА": "Research and Production",
    "ВИРОБНИЧЕ": "Production", "ВИРОБНИЧА": "Production", "КОМЕРЦІЙНА": "Commercial", "ФІРМА": "Firm", "ТОРГОВИЙ": "Trading", "ДІМ": "House",
    "БУДІВЕЛЬНА": "Construction", "КОМПАНІЯ": "Company", "ГРУПА": "Group", "ОБ'ЄДНАННЯ": "Association", "КОРПОРАЦІЯ": "Corporation",
    "ХУДОЖНЯ": "Art", "МУЗИЧНА": "Music", "СПОРТИВНА": "Sports", "БІБЛІОТЕКА": "Library", "МУЗЕЙ": "Museum", "ТЕАТР": "Theatre",
}
REG = {"Київ": "Kyiv Oblast", "Дніпропетровськ": "Dnipropetrovsk Oblast", "Харків": "Kharkiv Oblast", "Львів": "Lviv Oblast",
       "Одес": "Odesa Oblast", "Полтав": "Poltava Oblast", "Запоріз": "Zaporizhzhia Oblast", "Вінниц": "Vinnytsia Oblast",
       "Черкас": "Cherkasy Oblast", "Хмельниц": "Khmelnytskyi Oblast", "Житомир": "Zhytomyr Oblast", "Івано-Франків": "Ivano-Frankivsk Oblast",
       "Сум": "Sumy Oblast", "Чернігів": "Chernihiv Oblast", "Миколаїв": "Mykolaiv Oblast", "Волин": "Volyn Oblast", "Рівнен": "Rivne Oblast",
       "Донец": "Donetsk Oblast", "Кіровоград": "Kirovohrad Oblast", "Закарпат": "Zakarpattia Oblast", "Тернопіл": "Ternopil Oblast",
       "Чернівец": "Chernivtsi Oblast", "Херсон": "Kherson Oblast", "Луган": "Luhansk Oblast", "Автономна Республіка Крим": "Crimea"}


@lru_cache(maxsize=None)
def region(s):
    if s is None:
        return None
    t = s.strip()
    if not t or re.fullmatch(r"0+", t):
        return None
    if t in ("м. Київ", "Київ", "м.Київ", "Kyiv"):
        return "Kyiv City"
    if t in ("м. Севастополь", "Севастополь"):
        return "Sevastopol"
    core = re.sub(r"\s*(область|обл\.?)$", "", t).strip()
    for stem, en in sorted(REG.items(), key=lambda kv: -len(kv[0])):
        if core.startswith(stem):
            return en
    return translit(t) if CYR.search(t) else t


def title(w):
    return "-".join(p[:1].upper() + p[1:].lower() for p in w.split("-"))


@lru_cache(maxsize=None)
def org(s):
    if not s or not CYR.search(s):
        return s
    t = re.sub(r"\s+", " ", s.strip())
    t = t.replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"')
    lead = ""
    up = t.upper()
    for uk, en in LEGAL_LONG:
        if up.startswith(uk):
            lead, t = en, t[len(uk):].strip()
            break
    parts = re.split(r'("[^"]*")', t)
    out = []
    for part in parts:
        if not part:
            continue
        if part.startswith('"'):
            out.append(translit(part).upper() if part[1:-1].isupper() or not part[1:-1] else translit(part))
            continue
        words = []
        for w in part.split(" "):
            if not w:
                continue
            core = w.strip(",.;:()")
            key = core.upper()
            if key in ABBR:
                rep = ABBR[key]
            elif key in WORDS:
                rep = WORDS[key]
            elif CYR.search(core):
                rep = title(translit(core)) if core.isupper() or core.istitle() else translit(core)
            else:
                rep = core
            words.append(w.replace(core, rep) if core else w)
        out.append(" ".join(words))
    res = " ".join(x.strip() for x in out if x.strip())
    res = re.sub(r"\bof of\b", "of", res)
    return (lead + " " + res).strip() if lead else res


@lru_cache(maxsize=None)
def person(s):
    if not s or not CYR.search(s):
        return s
    return " ".join(title(translit(w)) for w in s.split())


def walk(x, key=None):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out[k] = walk(v, k)
            if k == "name" and isinstance(v, str) and CYR.search(v):
                out["name_uk"] = v                       # original kept for the Ukrainian name toggle
            if k == "persons" and isinstance(v, list):
                out["persons_uk"] = v
        return out
    if isinstance(x, list):
        if key == "off":                     # [[role, person_en, person_uk], ...]
            return [[o[0], person(o[1]), o[1]] if isinstance(o[1], str) else list(o) for o in x]
        if key == "persons":
            return [person(p) for p in x]
        return [walk(v, key) for v in x]
    if isinstance(x, str):
        if key in ("reg", "region"):
            return region(x)
        return org(x) if CYR.search(x) else x
    return x


for f in FILES:
    src = here / f.replace(".json", ".uk.json")
    if not src.exists():
        src.write_bytes((here / f).read_bytes())
    data = json.loads(src.read_text())
    if f == "insights.json":
        data["uk"] = {k: region(v) for k, v in data["uk"].items()}
        out = data
    else:
        out = walk(data)
    (here / f).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(f"{f}: done")

for s in ['ТОВ "ТРАНС ВУД - МС"', "ВІДДІЛ ОСВІТИ КАГАРЛИЦЬКОЇ МІСЬКОЇ РАДИ", "МІНІСТЕРСТВО ОБОРОНИ УКРАЇНИ", 'АТ "ОЩАДБАНК"',
          "ЧЕРНІГІВСЬКА ОБЛДЕРЖАДМІНІСТРАЦІЯ", 'КНП "КЛІНІЧНА ЛІКАРНЯ №3"', "ТОВАРИСТВО З ОБМЕЖЕНОЮ ВІДПОВІДАЛЬНІСТЮ \"ЛЮКСКРОНА\""]:
    print(s, "->", org(s))
print(person("ЖУК РОМАН ЄВСТАХІЙОВИЧ"), "|", region("Київська обл."), "|", region("м. Київ"))
