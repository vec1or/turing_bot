"""A small SQL builder for jury questions: it reads the schema named in the
question, keeps the previous query of the round and extends it with
follow-ups (filters, grouping, HAVING, ORDER BY, LIMIT, JOIN)."""
import re

TABLE_WORDS = (("пациент", "patients"), ("урок", "schedule"), ("расписани", "schedule"), ("занят", "schedule"), ("отзыв", "reviews"),
               ("билет", "tickets"), ("товар", "products"), ("продукт", "products"), ("заказ", "orders"), ("чек", "orders"), ("покупк", "orders"),
               ("студент", "students"), ("пользовател", "users"), ("юзер", "users"), ("сотрудник", "employees"), ("работник", "employees"),
               ("клиент", "clients"), ("покупател", "customers"), ("книг", "books"), ("оценк", "grades"))
DEFAULT_COLS = {"patients": ["id", "name", "age", "diagnosis"], "schedule": ["day", "lesson", "teacher", "room"], "books": ["title", "author", "year", "price"],
                "products": ["id", "name", "price", "category", "stock"], "orders": ["id", "client_id", "amount", "created_at"],
                "students": ["id", "name", "gpa", "group_id"], "employees": ["name", "salary", "department"], "users": ["id", "email", "age"],
                "clients": ["id", "name", "city"], "customers": ["id", "name", "city"], "reviews": ["product_id", "rating", "text"],
                "tickets": ["film", "price", "sold_at"], "grades": ["student", "subject", "mark"]}
CONCEPTS = (("salary", r"зарплат|оклад|высокооплач|низкооплач", ["salary"]),
            ("amount", r"сумм|выручк|денег|кассов|оборот|чек", ["total", "amount", "sum", "revenue", "price"]),
            ("rating", r"рейтинг|оценен|оценк\w* товар", ["rating", "score", "stars"]),
            ("grade", r"балл|оценк|отметк|двоек|двойк|пятерк|троек|четверк", ["mark", "grade", "score", "gpa"]),
            ("price", r"цен|стоимост|дорог|дешев", ["price", "cost", "amount", "total"]),
            ("age", r"возраст|старше|младше", ["age"]),
            ("year", r"\bгод|издан|старую|старая|старые|новую|новая|новые", ["year", "published_year", "created_at"]),
            ("pages", r"страниц", ["pages"]))
GROUP_WORDS = (("ученик", ["student", "student_id"]), ("студент", ["student_id", "student"]), ("товар", ["product_id", "product", "category"]),
               ("фильм", ["film", "film_id", "movie"]), ("автор", ["author", "author_id"]), ("город", ["city"]), ("категори", ["category", "category_id"]),
               ("отдел", ["department", "department_id"]), ("диагноз", ["diagnosis"]), ("клиент", ["client_id", "customer_id"]),
               ("покупател", ["customer_id", "client_id"]), ("предмет", ["subject"]), ("кабинет", ["room"]), ("дн", ["day"]), ("день", ["day"]),
               ("учител", ["teacher", "teacher_id"]), ("преподавател", ["teacher", "teacher_id"]), ("групп", ["group_id", "group"]),
               ("магазин", ["shop_id", "store_id"]), ("стран", ["country"]), ("курс", ["course"]), ("врач", ["doctor", "doctor_id"]),
               ("статус", ["status"]), ("месяц", ["month"]), ("пользовател", ["user_id"]))
NUMERIC = ("price", "total", "amount", "salary", "mark", "grade", "rating", "score", "gpa", "age", "year", "pages", "stock", "quantity", "cost", "sum")
# Russian nouns -> English table stems, to find the table a word is about.
RU_EN = (("курьер", "courier"), ("читател", "reader"), ("врач", "doctor"), ("доктор", "doctor"), ("номер", "room"), ("комнат", "room"),
         ("гост", "guest"), ("клиент", "member client customer"), ("участник", "member"), ("посетител", "member visitor"), ("студент", "student"),
         ("ученик", "student pupil"), ("товар", "product item"), ("продукт", "product"), ("книг", "book loan"), ("заказ", "order"), ("доставк", "deliver"),
         ("брон", "booking reservation"), ("посещени", "visit"), ("визит", "visit"), ("прием", "appointment visit"), ("запис", "appointment"),
         ("экзамен", "exam result"), ("продаж", "order_item sale order"), ("продан", "order_item sale"), ("покуп", "order_item order purchase"),
         ("сотрудник", "employee"), ("работник", "employee"), ("пользовател", "user"), ("покупател", "customer client"), ("автор", "author"), ("фильм", "film movie"),
         ("пациент", "patient"), ("отдел", "department"), ("курс", "course"), ("поездк", "trip ride"), ("водител", "driver"), ("рейс", "flight"),
         ("пассажир", "passenger"), ("игрок", "player"), ("команд", "team"), ("матч", "match game"), ("сообщени", "message"), ("пост", "post"),
         ("коммент", "comment"), ("лайк", "like"), ("урок", "lesson"), ("учител", "teacher"), ("преподавател", "teacher"), ("оценк", "grade mark result"))
COL_WORDS = (("тип", ["type", "room_type", "kind"]), ("тариф", ["plan", "tariff"]), ("специальност", ["specialty", "speciality", "specialization"]),
             ("категори", ["category", "category_id"]), ("город", ["city"]), ("жанр", ["genre"]), ("предмет", ["subject"]), ("статус", ["status"]),
             ("групп", ["group_name", "group_id", "group"]), ("адрес", ["address"]), ("стран", ["country"]), ("отдел", ["department", "department_id"]))
NAME_COLS = ("name", "full_name", "title", "number", "username", "guest_name", "login", "email")
MONTHS = ("январ", "феврал", "март", "апрел", "ма[йя]", "июн", "июл", "август", "сентябр", "октябр", "ноябр", "декабр")
SUBJECTS = {"математик": "математика", "физик": "физика", "информатик": "информатика", "истори": "история", "хими": "химия", "биологи": "биология",
            "английск": "английский", "литератур": "литература", "русск": "русский", "казахск": "казахский"}
NUMBERS = {"двух": 2, "трех": 3, "трёх": 3, "четырех": 4, "пяти": 5, "шести": 6, "десяти": 10, "два": 2, "три": 3, "пять": 5, "десять": 10,
           "миллиона": 1000000, "миллион": 1000000, "тысячи": 1000, "тысяча": 1000, "ста": 100, "сто": 100}
TAILS = ("Как-то так, если столбцы так называются.", "Ну, примерно так, на листке бы так и написал.", "Если столбцы так называются, то вот.")


def _singular(table):
    return table[:-3] + "y" if table.endswith("ies") else table[:-1] if table.endswith("s") else table


def _schema(norm):
    found = {}
    for m in re.finditer(r"\b([a-z_]{3,})\s*\(([a-z_ ,]+)\)", norm):
        found[m[1]] = [c.strip() for c in m[2].split(",") if c.strip()]
    for m in re.finditer(r"таблиц\w*\s+([a-z_]{3,})\s*(?:с (?:полями|колонками|столбцами)|:|—|-)?\s*((?:[a-z_]+\s*,\s*)+[a-z_]+)", norm):
        found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    return found


def _tables_in(st):
    return [st["table"]] + ([st["join"]] if st.get("join") else [])


def _cols(st, table):
    return st.get("schema", {}).get(table) or DEFAULT_COLS.get(table, [])


def _pair(st):
    """(parent, child) of a two-table schema where child has <parent>_id."""
    sch = st.get("schema", {})
    for a in sch:
        for b in sch:
            if a != b and f"{_singular(a)}_id" in sch[b]:
                return a, b
    return None


def _join_to(st, t):
    """Join table t to the query if it is related to the main table."""
    if t == st["table"] or t == st.get("join"):
        return True
    if st.get("join"):
        return False
    main = st["table"]
    if f"{_singular(t)}_id" in _cols(st, main) or f"{_singular(main)}_id" in _cols(st, t):
        st["join"] = t
        return True
    return False


def _resolve(st, cands):
    for t in _tables_in(st):
        for c in cands:
            if c in _cols(st, t):
                return c
    for t in st.get("schema", {}):
        for c in cands:
            if c in _cols(st, t) and _join_to(st, t):
                return c
    return None if st.get("schema") else cands[0]


def _table_for(st, word):
    for stem, ens in RU_EN:
        if word.startswith(stem):
            for en in ens.split():
                for t in st.get("schema", {}):
                    if _singular(t).startswith(en) or t.startswith(en):
                        return t
    return None


def _name_col(st, t):
    return next((c for c in NAME_COLS if c in _cols(st, t)), None)


def _mentions_child(st, norm):
    pair = _pair(st)
    if not pair:
        return False
    child = pair[1]
    for w in re.findall(r"[а-я]{4,}", norm):
        if _table_for(st, w) == child:
            return True
    return False


def _date_col(st):
    order = ([st["join"]] if st.get("join") else []) + [st["table"]] + [t for t in st.get("schema", {}) if t not in _tables_in(st)]
    for t in order:
        for c in _cols(st, t):
            if re.search(r"(?:_at|_date|_on|_time)$|^(?:date|check_in|day)$", c) and not re.search(r"^(?:returned|check_out|updated|deleted|closed)", c):
                if t in _tables_in(st) or _join_to(st, t):
                    return c
    return "created_at"


def _concept_col(st, norm, skip_year=False):
    for name, rx, cands in CONCEPTS:
        if name == "year" and skip_year:
            continue
        if re.search(rx, norm):
            col = _resolve(st, cands)
            if col:
                return col
    return None


def _default_num(st):
    for t in _tables_in(st):
        for c in _cols(st, t):
            if c in NUMERIC:
                return c
    for t in st.get("schema", {}):
        for c in _cols(st, t):
            if c in NUMERIC and _join_to(st, t):
                return c
    return "id"


def _group_col(st, word, norm=""):
    if word.startswith("месяц"):
        return f"EXTRACT(MONTH FROM {_date_col(st)})"
    if st.get("schema"):
        for stem, cands in COL_WORDS:
            if word.startswith(stem):
                c = _resolve(st, cands)
                if c:
                    return c
        t = _table_for(st, word)
        if t:
            name = _name_col(st, t)
            pair = _pair(st)
            if pair and t == pair[0]:
                # Grouping by the parent: count or sum the child's rows.
                if not _join_to(st, pair[1]) and st["table"] == t:
                    pass
                return name or f"{_singular(t)}_id"
            if name and _join_to(st, t):
                return name
        for stem, cands in GROUP_WORDS:
            if word.startswith(stem):
                c = _resolve(st, cands)
                if c:
                    return c
        return None
    for stem, cands in GROUP_WORDS:
        if word.startswith(stem):
            return _resolve(st, cands) or cands[0]
    return None


def _num(text):
    text = text.replace(" ", "")
    return int(text) if text.isdigit() else NUMBERS.get(text)


def build(norm, prev=None):
    if re.search(r"\bselect\b", norm):
        return None
    schema = _schema(norm)
    named = re.search(r"таблиц\w* ([a-z_]{3,})", norm)
    table_word = next((t for k, t in TABLE_WORDS if k in norm), None)
    fresh = bool(schema) or re.search(r"\bзапрос\w*|\bsql\b|\bскл\b", norm) or (
        re.search(r"узнать|как (?:\w+ )?(?:вывести|выбрать|найти|получить|посчитать)|выведи\w*|выведите|вывести|выбери\w*|выберите|выбрать|найди\w*|найдите|найти|посчитай\w*|посчитать|покажи\w*|показать|достань\w*|получить|из таблиц", norm)
        and (named or table_word))
    follow = prev and len(norm.split()) <= 16 and re.search(
        r"join|джоин|вместе с|с имен|\bтолько\b|по кажд|у кажд|в кажд|для кажд|с кажд|каждого|каждой|каждый|каждая|каждое|по [а-я]+(?:ам|ям)\b|лучш|худш|популярн|активн|не вернул|не сдал|не оплатил|сейчас|без единого|наибольш|наименьш|отсортир|упорядоч|по убыван|по возрастан|первые|первых|топ|\blimit\b|"
        r"больше|меньше|выше|ниже|дороже|дешевле|старше|младше|\bгде\b|у которых|у кого|кто |какой|какая|какие|самы|самая|самую|самого|чаще|сколько|средн|сумм|выручк|"
        r"с (?:диагнозом|статусом|именем)|групп\w* [а-яa-z]{2,4}-?\d|каком|после \d|до \d|за [а-я]+р[ья]\b|за ма[йя]|из [а-я]+|без [а-я]+|ни разу|по [а-я]+е\b|двойк|двоек|пятерк|в наличии|кабинет|в (?:понедельник|вторник|среду|четверг|пятницу)", norm)
    if not fresh and not follow:
        return None
    if fresh and re.search(r"что такое|что делает|зачем|для чего|чем отлича", norm) and not re.search(r"напиш\w*|составь|запрос\w*,? (?:который|которы)", norm):
        return None
    if schema:
        st = {"schema": schema}
        st["table"] = named[1] if named and named[1] in schema else next(iter(schema))
    elif follow and not (fresh and (named or table_word) and (named[1] if named else table_word) != prev.get("table")):
        st = {k: (list(v) if isinstance(v, list) else v) for k, v in prev.items()}
    else:
        st = {}
    if "table" not in st:
        st["table"] = (named[1] if named else None) or table_word or "students"
    st.setdefault("where", [])
    table = st["table"]

    # JOIN of two tables from the schema: the one with <other>_id.
    others = [t for t in st.get("schema", {}) if t != table]
    if others and not st.get("join"):
        for t2 in others:
            if f"{_singular(t2)}_id" in _cols(st, table) or f"{_singular(table)}_id" in _cols(st, t2):
                if re.search(r"вместе с|с имен|имя|имен|назван|join|джоин|покупател|клиент|из [а-я]{4,}|город|ни разу|не заказ|без заказ|без единого|не вернул|не сдал|не оплатил|сейчас", norm) or _mentions_child(st, norm):
                    st["join"] = t2
                break
    if st.get("join") is None and re.search(r"join|джоин|назван\w* (?:\w+ )?групп", norm) and table == "students" and "групп" in norm:
        st["join"] = "groups"
        st.setdefault("schema", {}).setdefault("groups", ["id", "title"])
        st["schema"].setdefault("students", DEFAULT_COLS["students"])

    # Customers who never ordered: LEFT JOIN ... IS NULL.
    if st.get("join") and re.search(r"ни разу|нет ни одного|не делал|без заказ|не заказ|не покупал|без единого|без (?:\w+ )?(?:брон|экзамен|прием|посещ|доставк|визит)", norm):
        t1, t2 = table, st["join"]
        parent, child = (t2, t1) if f"{_singular(t2)}_id" in _cols(st, t1) else (t1, t2)
        fk = f"{_singular(parent)}_id"
        what = "COUNT(*)" if re.search(r"сколько|количеств", norm) else "p.*"
        return f"SELECT {what} FROM {parent} p LEFT JOIN {child} x ON x.{fk} = p.id WHERE x.{fk} IS NULL; LEFT JOIN и берём тех, у кого пары нет.", st

    # «Какие номера сейчас забронированы»: today between the two dates.
    if re.search(r"сейчас|сегодня|на данный момент", norm) and re.search(r"заня|заброн|свобод|живут|проживают|арендован", norm):
        for t in st.get("schema", {}):
            cs = _cols(st, t)
            ci = next((c for c in cs if re.match(r"check_in|start|date_from|from_date|begin", c)), None)
            co = next((c for c in cs if re.match(r"check_out|end|date_to|to_date|finish", c)), None)
            if ci and co:
                pair = _pair(st)
                if pair and t == pair[1]:
                    parent, child = pair
                    fk = f"{_singular(parent)}_id"
                    nm = _name_col(st, parent) or "id"
                    if re.search(r"свобод", norm):
                        return (f"SELECT p.{nm} FROM {parent} p WHERE p.id NOT IN (SELECT {fk} FROM {child} WHERE CURRENT_DATE BETWEEN {ci} AND {co}); "
                                "Берём те, у кого сегодня нет брони."), st
                    return (f"SELECT DISTINCT p.{nm} FROM {parent} p JOIN {child} b ON b.{fk} = p.id WHERE CURRENT_DATE BETWEEN b.{ci} AND b.{co}; "
                            "Сегодняшняя дата между заездом и выездом."), st

    # Duplicates.
    if re.search(r"дубл\w*|дубликат\w*|повторя\w*", norm):
        col = next((c for k, c in (("email", "email"), ("почт", "email"), ("имен", "name"), ("телефон", "phone"), ("логин", "login")) if k in norm), "email" if table == "users" else "name")
        if re.search(r"удали\w*|удалить", norm):
            return f"DELETE FROM {table} WHERE id NOT IN (SELECT MIN(id) FROM {table} GROUP BY {col}); Остаётся по одной строке на каждый {col}.", None
        return f"SELECT {col}, COUNT(*) FROM {table} GROUP BY {col} HAVING COUNT(*) > 1; Покажет, какие {col} повторяются и сколько раз.", None

    norm = re.sub(r"\b(больше|более|свыше|меньше|менее|выше|ниже) (двух|трех|трёх|четырех|пяти|шести|десяти|два|три|пять|десять|миллиона|миллион|тысячи|ста|сто)\b",
                  lambda m: f"{m[1]} {NUMBERS[m[2]]}", norm)
    concept = _concept_col(st, norm)

    def add_where(cond):
        key = cond.split(" ")[0]
        st["where"] = [c for c in st["where"] if c.split(" ")[0] != key] + [cond]

    # Grouping.
    group_m = re.search(r"(?:(?:по|у|для|в|с|на) )?(?:каждому|каждой|каждого|каждом|каждым|каждый|каждая|каждое|каждую|всем) ([а-я]+)|по ([а-я]+(?:ам|ям))\b|по (месяц\w*)", norm)
    new_group = None
    if group_m:
        new_group = _group_col(st, next(g for g in group_m.groups() if g), norm)
    elif st.get("schema"):
        lead_ = re.search(r"топ[- ]?\d+ ([а-я]{4,})|^(?:а |и )?(?:только |теперь )?([а-я]{4,}(?:и|ы|а))\b(?! с )", norm)
        if lead_:
            cand_ = _group_col(st, next(g for g in lead_.groups() if g), norm)
            if cand_ and (st.get("group") or lead_[1]):
                new_group = cand_
    if not new_group and re.search(r"(?:какой|какая|какие|каком|какому|какого|кто|у кого|^(?:а )?[а-я]+ с) .{0,30}(?:чаще|больше всего|меньше всего|самы|лучш|худш|кассов|популярн|активн|наибольш|наименьш)|^(?:а )?(?:лучш|худш)\w* [а-я]+", norm):
        noun = re.search(r"(?:какой|какая|какие|каком|какому|какого|кто|у кого) ([а-я]+)|^(?:а )?([а-я]+) с (?:наибольш|наименьш|сам)|^(?:а )?(?:лучш|худш)\w* ([а-я]+)", norm)
        noun = (None, next((g for g in noun.groups() if g), None)) if noun else None
        cand = _group_col(st, noun[1], norm) if noun and noun[1] else None
        if not cand and re.search(r"\bкто\b", norm):
            cand = _resolve(st, ["student", "name", "author", "customer_id"])
        if cand:
            new_group = cand
    if new_group and (new_group != st.get("group") or (group_m and not re.search(r"\bтолько\b", norm))):
        if re.search(r"(?:где|у которых|в которых) ", norm):
            keep_h_ = True
        for k in ("order", "limit", "having"):
            st.pop(k, None)
        keep = [c for c in st["where"] if re.match(r"(?:subject|day|diagnosis|year|EXTRACT|stock|mark|c\.city|city|department|author) ", c)] if re.search(r"\bтолько\b|по [а-я]+е\b", norm) else []
        st["where"] = keep
        st["group"] = new_group
        if st.get("join") == "groups":
            st.pop("join", None)
        elif st.get("join") and new_group in _cols(st, table) and new_group not in NAME_COLS and not _mentions_child(st, norm) and not re.search(r"ни разу|без ", norm) and (st.get("col") or "*") not in _cols(st, st["join"]):
            st.pop("join", None)

    # Aggregates.
    agg = next((a for k, a in (("самую больш", "MAX"), ("самый больш", "MAX"), ("наибольш", "MAX"), ("наименьш", "MIN"), ("самую маленьк", "MIN"),
                               ("средн", "AVG"), ("сумм", "SUM"), ("выручк", "SUM"), ("денег", "SUM"), ("кассов", "SUM"), ("максимальн", "MAX"), ("минимальн", "MIN"),
                               ("количеств", "COUNT"), ("сколько", "COUNT"), ("число ", "COUNT")) if k in re.sub(r"наи(?:боль|мень)ш\w* (?:числ|количеств)\w*", "количество", norm)), None)
    if agg == "COUNT" and re.search(r"продаж|продан|штук", norm) and _resolve(st, ["quantity", "qty", "amount"]) in ("quantity", "qty"):
        agg, concept = "SUM", _resolve(st, ["quantity", "qty"])
    if agg == "SUM" and re.search(r"выручк|оборот|денег|заработ", norm):
        qty_ = next((c for t in st.get("schema", {}) for c in _cols(st, t) if c in ("quantity", "qty")), None)
        price_ = _resolve(st, ["price", "cost"]) if qty_ else None
        if qty_ and price_ and _resolve(st, [qty_]):
            concept = f"{price_} * {qty_}"
    row_superlative = re.search(r"сам\w* (дорог|дешев|стар|нов|молод|высок|низк|плох|хорош|длинн|коротк)\w* (книг|товар|фильм|сотрудник|пациент|студент|ученик|заказ|отзыв)", norm) or (
        prev and prev.get("limit") == 1 and not prev.get("group") and re.search(r"^(?:а |и )?(?:теперь )?сам\w* (дорог|дешев|стар|нов|молод|высок|низк)\w*\W*$", norm))
    if row_superlative and not st.get("group") and not re.search(r"(?:самую|самый) (?:больш|маленьк)\w* (?:зарплат|цен)", norm):
        agg = None
        col = concept or _default_num(st)
        asc = re.search(r"дешев|стар|низк|плох|коротк|молод", row_superlative[1]) and not (row_superlative[1].startswith("стар") and col == "age")
        st.update(order=(col, "ASC" if asc else "DESC"), limit=1)
    gpa_m = re.search(r"(?:средн\w* балл\w*|gpa|средн\w* оценк\w*) (?:\w+ )?(выше|больше|ниже|меньше|не ниже|от) ([\d.,]+)", norm)
    if gpa_m and not st.get("group") and "gpa" in [c for t in _tables_in(st) for c in _cols(st, t)]:
        add_where(f"gpa {'<' if gpa_m[1] in ('ниже', 'меньше') else '>=' if gpa_m[1] in ('не ниже', 'от') else '>'} {gpa_m[2].replace(',', '.')}")
        if re.search(r"имен|фамили|кто", norm):
            st["select"] = "name"
        norm = norm.replace(gpa_m[0], " ")
        agg = None
    having_m = re.search(r"(?:где|у которых|в которых|с|со|чтобы)\b.{0,30}?(средн\w*|сумм\w*|выручк\w*|количеств\w*|сколько|рейтинг\w*|продан\w*|продали).{0,25}?(больше|более|свыше|меньше|менее|выше|ниже) (\d+(?:[.,]\d+)?)", norm)
    count_having = re.search(r"(?:где|у которых|в которых|с|со) (?:\w+ ){0,3}?(?:больше|более|свыше|меньше|менее) (\d+) (?!штук|шт\b)[а-я]+", norm)
    if (having_m or count_having) and not st.get("group"):
        noun = re.search(r"\b(товар|автор|фильм|ученик|студент|клиент|покупател|категори|город|отдел|диагноз|дн|кабинет)\w*", norm)
        if noun:
            st["group"] = _group_col(st, noun[1])
    if (having_m or count_having) and st.get("group") and not st.get("having") and not re.search(r"топ|сам|первы|отсортир", norm):
        st.pop("order", None); st.pop("limit", None)
    if having_m and st.get("group"):
        h = having_m[1]
        fn = "AVG" if h.startswith(("средн", "рейтинг")) else "SUM" if h.startswith(("сумм", "выручк", "продан", "продали")) else "COUNT"
        qty_h_ = _resolve(st, ["quantity", "qty"]) if h.startswith("продан") or h.startswith("продали") else None
        hc = "*" if fn == "COUNT" else (qty_h_ or concept or _default_num(st))
        st["having"] = f"{fn}({hc}) {'<' if having_m[2] in ('меньше', 'менее', 'ниже') else '>'} {having_m[3].replace(',', '.')}"
        if not st.get("agg"):
            st["agg"], st["col"] = fn, hc
    elif count_having and st.get("group"):
        st["having"] = f"COUNT(*) {'<' if re.search(r'меньше|менее', count_having[0]) else '>'} {count_having[1]}"
        st["agg"], st["col"] = "COUNT", "*"
    elif agg:
        col = "*" if agg == "COUNT" else (concept or _default_num(st))
        if (agg, col) != (st.get("agg"), st.get("col")):
            st.pop("order", None); st.pop("limit", None)
        if agg == "COUNT" and st.get("group") and not group_m and re.search(r"сколько|количеств", norm) and not re.search(r"отсортир|упорядоч|по количеств", norm):
            for k in ("group", "having", "order", "limit", "select"):
                st.pop(k, None)
        st["agg"], st["col"] = agg, col
    if st.get("group") and not st.get("agg"):
        st["agg"], st["col"] = "COUNT", "*"

    # Filters.
    m = re.search(r"(дороже|дешевле|старше|младше) (\d+)", norm)
    if m:
        add_where(f"{_resolve(st, ['age']) or 'age' if m[1] in ('старше', 'младше') else _resolve(st, ['price', 'cost', 'total']) or 'price'} {'>' if m[1] in ('дороже', 'старше') else '<'} {m[2]}")
    m = re.search(r"(зарплат\w*|окладом|цен\w*|возраст\w*|балл\w*|стоимост\w*|страниц\w*|сумм\w*|рейтинг\w*)\s+(?:\w+ )?(больше|меньше|выше|ниже|от|до|свыше|не меньше|не больше) (\d+(?:[.,]\d+)?)", norm)
    if m and not having_m:
        col = _concept_col(st, m[1]) or "price"
        add_where(f"{col} {'<' if m[2] in ('меньше', 'ниже', 'до', 'не больше') else '>'} {m[3].replace(',', '.')}")
    m = re.search(r"(?:издан\w*|выпущен\w*|вышедш\w*|после|до|раньше|позже)\s+(?:\w+ )?(после|до|раньше|позже)?\s*(\d{4})(?: года| году)?", norm)
    if m and re.search(r"после|позже|до|раньше", m[0]):
        add_where(f"{_resolve(st, ['year', 'created_at']) or 'year'} {'>' if re.search(r'после|позже', m[0]) else '<'} {m[2]}")
    month = next((i + 1 for i, mo in enumerate(MONTHS) if re.search(r"\bза " + mo, norm)), None)
    if month:
        add_where(f"EXTRACT(MONTH FROM {_date_col(st)}) = {month}")
    if re.search(r"не (?:вернул|вернули|сдал|сдали|оплатил|оплатили|закрыл|закрыли|выехал|выехали|доставил|доставлен)|еще не|до сих пор", norm):
        for t in st.get("schema", {}):
            c_ = next((c for c in _cols(st, t) if re.match(r"(?:returned|paid|closed|check_out|delivered|finished|done)", c)), None)
            if c_ and _join_to(st, t):
                add_where(f"{c_} IS NULL")
                break
    if re.search(r"нет в наличии|закончил\w*|не осталось|отсутству", norm):
        add_where("stock = 0")
    elif re.search(r"есть в наличии|\bв наличии", norm):
        add_where("stock > 0")
    m = re.search(r"с (диагнозом|статусом|именем|фамилией) ([а-яa-z0-9-]{2,20})", norm)
    if m and not re.match(r"(?:покупател|клиент|студент|автор|сотрудник|пользовател|ученик|пациент|врач)", m[2]):
        add_where(f"{ {'диагнозом': 'diagnosis', 'статусом': 'status', 'именем': 'name', 'фамилией': 'last_name'}[m[1]] } = '{m[2]}'".replace("{ ", "").replace(" }", ""))
    m = re.search(r"в (понедельник|вторник|среду|четверг|пятницу|субботу)", norm)
    if m and "day" in _cols(st, table):
        add_where(f"day = '{m[1]}'")
    m = re.search(r"(?:ведет|ведёт) ([а-я]{4,}(?:ова|ева|ина|ов|ев|ин))\b", norm)
    if m and "teacher" in _cols(st, table):
        add_where(f"teacher = '{m[1].capitalize()}'")
    m = re.search(r"(?:из |в )?отдел\w* ([a-zа-я0-9-]{2,15})\b", norm)
    if m and m[1] not in ("по", "и", "с", "в", "у", "каждого", "каждом", "отдела", "отделам", "отделы"):
        add_where(f"department = '{m[1].upper() if len(m[1]) <= 3 else m[1]}'")
    m = re.search(r"автор\w* ([а-яa-z]{3,20})\b", norm)
    if m and m[1] not in ("каждого", "книг", "книги", "который", "которого", "которых", "у", "с"):
        add_where(f"author = '{m[1].capitalize()}'")
    m = re.search(r"\bиз ([а-я]{4,})\b", norm)
    city_col = _resolve(st, ["city"])
    if m and city_col and m[1] not in ("таблицы", "таблиц", "отдела", "базы", "этого", "них"):
        add_where(f"city = '{m[1].capitalize()}'")
    m = re.search(r"без ([а-я]+)", norm)
    if m:
        col = {"текст": "text", "отзыв": "text", "email": "email", "почт": "email", "телефон": "phone", "оценк": "mark"}.get(next((k for k in ("текст", "отзыв", "email", "почт", "телефон", "оценк") if m[1].startswith(k)), ""), None)
        if col:
            add_where(f"{col} IS NULL")
    m = re.search(r"по (математик|физик|информатик|истори|хими|биологи|английск|литератур|русск|казахск)\w*", norm)
    if m and "subject" in [c for t in _tables_in(st) for c in _cols(st, t)]:
        add_where(f"subject = '{SUBJECTS[m[1]]}'")
    m = re.search(r"групп\w* ([а-яa-z]{2,4}-?\d{1,3})\b", norm)
    if m and st.get("join") == "groups":
        add_where(f"title = '{m[1].upper()}'")
    m = re.search(r"(двойк|двоек|пятерк|пятерок|троек|тройк|четверк|четверок)", norm)
    if m:
        mark_col = _resolve(st, ["mark", "grade"]) or "mark"
        add_where(f"{mark_col} = {2 if m[1].startswith('дво') else 3 if m[1].startswith('тр') else 4 if m[1].startswith('четв') else 5}")
        if re.search(r"у кого|кто", norm):
            for k in ("agg", "col", "group", "having", "order", "limit"):
                st.pop(k, None)
            st["select"] = "DISTINCT " + (_resolve(st, ["student", "name"]) or "student")
        if re.search(r"сколько", norm):
            for k in ("group", "having", "select", "order", "limit"):
                st.pop(k, None)
            st["agg"], st["col"] = "COUNT", "*"

    # Order and limit.
    if re.search(r"отсортир\w*|упорядоч\w*|по убыван\w*|по возрастан\w*|сначала (?:дорог|дешев)", norm):
        by = re.search(r"по ([а-я]+)", re.sub(r"по (?:убыван|возрастан)\w*", "", norm))
        target = None
        if by:
            if by[1].startswith("количеств") or by[1].startswith(("средн", "сумм", "выручк")):
                target = "AGG"
            else:
                target = {"назван": "title", "имен": "name", "фамили": "last_name", "дат": "created_at", "году": "year", "год": "year"}.get(next((k for k in ("назван", "имен", "фамили", "дат", "году", "год") if by[1].startswith(k)), ""), None) or _concept_col(st, by[1])
        if target is None:
            target = "AGG" if st.get("group") else (st.get("col") if st.get("col") not in (None, "*") else concept or _default_num(st))
        st["order"] = (target, "DESC" if re.search(r"убыван|дорог", norm) or (target == "AGG" and not re.search(r"возрастан", norm)) else "ASC")
        st.pop("limit", None) if not re.search(r"первы|топ", norm) else None
    if re.search(r"высокооплачива", norm):
        st["order"] = (_resolve(st, ["salary"]) or "salary", "DESC")
    if re.search(r"(?:какой|какая|какие|каком|какому|какого|кто|у кого|^(?:а )?[а-я]+ с).{0,40}(?:чаще всего|больше всего|самы\w* (?:больш|популярн|кассов|высок|дорог|активн)|лучш|кассов|популярн|активн|наибольш)|самая больш|самый больш|^(?:а )?(?:лучш|худш)\w* [а-я]+|(?:самых|самые) (?:активн|популярн)", norm) and st.get("group"):
        st["order"], st["limit"] = ("AGG", "DESC"), (None if re.search(r"\bкакие\b|самые|самых", norm) else 1)
        if st["limit"] is None:
            st.pop("limit")
        if re.search(r"лучш", norm) and st.get("agg") == "COUNT":
            st["agg"], st["col"] = "AVG", concept or _default_num(st)
    if re.search(r"(?:какой|какая|какие|кто).{0,40}(?:меньше всего|хуже всего|худш|самы\w* (?:плох|низк|непопулярн))|плохо оцен", norm) and st.get("group"):
        st["order"], st["limit"] = ("AGG", "ASC"), 1
        st.pop("having", None)
    m = re.search(r"(?:первые|первых|топ[- ]?|только|верхние|лучшие|покажите|покажи|выведи|выведите) ?(\d+|три|пять|десять|два|четыре|троих|двоих|пятерых|десятерых)\b|(\d+|три|пять|троих|двоих|пятерых) (?:самых|первых)", norm)
    if m:
        n = m[1] or m[2]
        st["limit"] = {"два": 2, "двоих": 2, "три": 3, "троих": 3, "четыре": 4, "пять": 5, "пятерых": 5, "десять": 10, "десятерых": 10}.get(n, n)
        st.setdefault("order", ("AGG" if st.get("group") else (st.get("col") if st.get("col") not in (None, "*") else concept or _default_num(st)), "DESC"))

    if not (st.get("agg") or st["where"] or st.get("order") or st.get("limit") or st.get("group") or st.get("join") or st.get("select")):
        return None
    return _compose(st) + " " + TAILS[len(norm) % len(TAILS)], st


def _compose(st):
    table, join = st["table"], st.get("join")
    alias = {}
    if join:
        a1, a2 = table[0], join[0]
        if a1 == a2:
            a1, a2 = table[:2], join[:2]
        alias = {table: a1, join: a2}

    def q(col):
        if " * " in col:
            return " * ".join(q(c) for c in col.split(" * "))
        if not join or col in ("*",) or col.startswith(("EXTRACT", "DISTINCT", "COUNT")) or "." in col:
            return col
        for t in (table, join):
            if col in (st.get("schema", {}).get(t) or DEFAULT_COLS.get(t, [])):
                return f"{alias[t]}.{col}"
        return col

    def q_cond(cond):
        head, rest = cond.split(" ", 1)
        if head == "EXTRACT(MONTH":
            return cond
        return f"{q(head)} {rest}"

    agg = st.get("agg")
    col = st.get("col") or "*"
    agg_expr = f"{agg}({q(col)})" if agg else None
    alias_name = {"AVG": "avg_", "SUM": "sum_", "MAX": "max_", "MIN": "min_", "COUNT": "cnt"}.get(agg, "")
    alias_name = (alias_name + ("" if col == "*" else ("revenue" if " * " in col else col))).rstrip("_") if agg else ""
    group = st.get("group")
    if group:
        g_out = "month" if group.startswith("EXTRACT") else q(group)
        select = f"{q(group)}{' AS month' if group.startswith('EXTRACT') else ''}, {agg_expr} AS {alias_name}"
    elif agg_expr:
        select = agg_expr
    elif join:
        if join == "groups":
            select = f"{alias[table]}.name, {alias[join]}.title"
        else:
            jcols = st.get("schema", {}).get(join) or DEFAULT_COLS.get(join, [])
            extra = next((c for c in jcols if c in ("name", "title")), None) or next((c for c in jcols if re.search(r"title|name$", c)), None)
            main_name = next((c for c in (st.get("schema", {}).get(table) or DEFAULT_COLS.get(table, [])) if c in ("name", "title", "full_name")), None)
            select = (f"{alias[table]}.{main_name}" if main_name and extra and extra != main_name else f"{alias[table]}.*") + (f", {alias[join]}.{extra}" if extra else "")
    else:
        select = st.get("select") or "*"
    sql = f"SELECT {select} FROM {table}" + (f" {alias[table]}" if join else "")
    if join:
        fk_child = f"{_singular(join)}_id"
        if fk_child in (st.get("schema", {}).get(table) or DEFAULT_COLS.get(table, [])) or join == "groups":
            on = f"{alias[table]}.{'group_id' if join == 'groups' else fk_child} = {alias[join]}.id"
        else:
            on = f"{alias[join]}.{_singular(table)}_id = {alias[table]}.id"
        sql += f" JOIN {join} {alias[join]} ON {on}"
    if st["where"]:
        sql += " WHERE " + " AND ".join(q_cond(c) for c in st["where"])
    if group:
        sql += f" GROUP BY {'month' if group.startswith('EXTRACT') else q(group)}"
    if st.get("having"):
        h = st["having"]
        hm = re.match(r"(\w+)\(([^)]*)\)(.*)", h)
        sql += f" HAVING {hm[1]}({q(hm[2])}){hm[3]}" if hm else f" HAVING {h}"
    if st.get("order"):
        target, direction = st["order"]
        if target == "AGG":
            target = alias_name if agg else (q(group) if group else "id")
        else:
            target = q(target)
        sql += f" ORDER BY {target}{' DESC' if direction == 'DESC' else ''}"
    if st.get("limit"):
        sql += f" LIMIT {st['limit']}"
    return sql + ";"
