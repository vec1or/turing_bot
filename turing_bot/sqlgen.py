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
            ("balance", r"баланс|остат\w* на счет", ["balance"]),
            ("amount", r"сумм|выручк|денег|кассов|оборот|чек", ["total", "amount", "sum", "revenue", "price"]),
            ("rating", r"рейтинг|оценен|оценк\w* товар", ["rating", "score", "stars"]),
            ("grade", r"балл|оценк|отметк|двоек|двойк|пятерк|троек|четверк", ["mark", "grade", "score", "gpa"]),
            ("price", r"цен|стоимост|дорог|дешев", ["price", "cost", "amount", "total"]),
            ("age", r"возраст|старше|младше", ["age"]),
            ("year", r"\bгод|издан|старую|старая|старые|новую|новая|новые", ["year", "published_year", "created_at"]),
            ("pages", r"страниц", ["pages"]))
GROUP_WORDS = (("ученик", ["student", "student_id"]), ("студент", ["student_id", "student"]), ("товар", ["product_id", "product", "category"]),
               ("фильм", ["film", "film_id", "movie"]), ("автор", ["author", "author_id"]), ("город", ["city"]), ("категори", ["category", "category_id"]),
               ("отдел", ["department", "dept", "department_id", "dept_id"]), ("диагноз", ["diagnosis"]), ("клиент", ["client_id", "customer_id"]),
               ("покупател", ["customer_id", "client_id"]), ("предмет", ["subject"]), ("кабинет", ["room"]), ("дн", ["day"]), ("день", ["day"]),
               ("учител", ["teacher", "teacher_id"]), ("преподавател", ["teacher", "teacher_id"]), ("групп", ["group_id", "group"]),
               ("магазин", ["shop_id", "store_id"]), ("стран", ["country"]), ("курс", ["course"]), ("врач", ["doctor", "doctor_id"]),
               ("статус", ["status"]), ("месяц", ["month"]), ("пользовател", ["user_id"]))
NUMERIC = ("price", "total", "amount", "salary", "balance", "mark", "grade", "rating", "score", "gpa", "age", "year", "pages", "stock", "quantity", "cost", "sum")
# Russian nouns -> English table stems, to find the table a word is about.
RU_EN = (("курьер", "courier"), ("читател", "reader"), ("врач", "doctor"), ("доктор", "doctor"), ("номер", "room"), ("комнат", "room"),
         ("гост", "guest"), ("клиент", "member client customer"), ("участник", "member"), ("посетител", "member visitor"), ("студент", "student"),
         ("ученик", "student pupil"), ("товар", "product item"), ("продукт", "product"), ("книг", "book loan"), ("заказ", "order"), ("доставк", "deliver"),
         ("брон", "booking reservation"), ("посещени", "visit"), ("визит", "visit"), ("прием", "appointment visit"), ("запис", "appointment"),
         ("экзамен", "exam result"), ("продаж", "order_item sale order"), ("продан", "order_item sale"), ("покуп", "order_item order purchase"),
         ("сотрудник", "employee"), ("работник", "employee"), ("пользовател", "user"), ("покупател", "customer client"), ("автор", "author"), ("фильм", "film movie"),
         ("пациент", "patient"), ("отдел", "department"), ("проект", "project"), ("сотрудник", "employee"), ("работник", "employee"), ("сеанс", "screening session"), ("клиник", "clinic"), ("отел", "hotel"), ("гостиниц", "hotel"), ("курс", "course"), ("поездк", "trip ride"), ("водител", "driver"), ("рейс", "flight"),
         ("пассажир", "passenger"), ("игрок", "player"), ("бомбардир", "player"), ("голов", "goal"), ("голы", "goal"), ("гола", "goal"), ("тариф", "plan tariff"), ("подписк", "subscription"), ("подписан", "subscription"), ("команд", "team"), ("матч", "match game"), ("сообщени", "message"), ("пост", "post"),
         ("играл", "match game"), ("игр", "game"), ("коммент", "comment"), ("лайк", "like"), ("оплат", "payment"), ("брал", "loan"), ("брали", "loan"), ("выдач", "loan"), ("выдавал", "loan"), ("оцен", "grade mark result"), ("продав", "seller"), ("склад", "warehouse"), ("отправ", "shipment"), ("отгруз", "shipment"), ("поставок", "supply supplie"), ("маршрут", "route"),
         ("отзыв", "review"), ("ходил", "visit appointment"), ("обращал", "visit appointment"), ("приходил", "visit appointment"), ("платеж", "payment"), ("ресторан", "restaurant"), ("блюд", "dish"),
         ("тренер", "trainer coach"), ("кафе", "cafe restaurant"), ("магазин", "shop store"), ("сеанс", "session"), ("билет", "ticket"), ("поставк", "supply supplie"), ("поставля", "supply supplie"), ("постав", "supply supplie"), ("урок", "lesson"), ("учител", "teacher"), ("преподавател", "teacher"), ("оценк", "grade mark result"))
COL_WORDS = (("тип", ["type", "room_type", "kind"]), ("марк", ["brand", "make"]), ("тариф", ["plan", "tariff"]), ("специальност", ["specialty", "speciality", "specialization"]),
             ("категори", ["category", "category_id"]), ("город", ["city"]), ("жанр", ["genre"]), ("предмет", ["subject"]), ("статус", ["status"]),
             ("групп", ["group_name", "group_id", "group"]), ("адрес", ["address"]), ("стран", ["country"]), ("отдел", ["department", "dept", "department_id", "dept_id"]), ("зал", ["hall", "room"]), ("район", ["district", "area", "region"]))
NAME_COLS = ("name", "full_name", "title", "nickname", "number", "username", "guest_name", "login", "email")
MONTHS = ("январ", "феврал", "март", "апрел", "ма[йя]", "июн", "июл", "август", "сентябр", "октябр", "ноябр", "декабр")
SUBJECTS = {"математик": "математика", "физик": "физика", "информатик": "информатика", "истори": "история", "хими": "химия", "биологи": "биология",
            "английск": "английский", "литератур": "литература", "русск": "русский", "казахск": "казахский"}
NUMBERS = {"двух": 2, "трех": 3, "трёх": 3, "четырех": 4, "пяти": 5, "шести": 6, "десяти": 10, "два": 2, "три": 3, "пять": 5, "десять": 10,
           "миллиона": 1000000, "миллион": 1000000, "тысячи": 1000, "тысяча": 1000, "ста": 100, "сто": 100}
TAILS = ("Как-то так, если столбцы так называются.", "Ну, примерно так, на листке бы так и написал.", "Если столбцы так называются, то вот.")


def _singular(table):
    if table.endswith(("shes", "ches", "xes", "sses")):
        return table[:-2]
    return table[:-3] + "y" if table.endswith("ies") and not table.endswith(("vies", "kies", "oies")) else table[:-1] if table.endswith("s") else table


def _schema(norm):
    found = {}
    # CREATE TABLE t (id INT, name TEXT, ...): the first word of each column definition.
    for m in re.finditer(r"create table (?:if not exists )?([a-z_]{3,})\s*\(((?:[^()]|\([^()]*\))*)\)", norm):
        found[m[1]] = [c.split()[0] for c in re.sub(r"\([^()]*\)", "", m[2]).split(",") if c.split() and re.match(r"[a-z_]+$", c.split()[0]) and c.split()[0] not in ("primary", "foreign", "constraint", "unique", "key")]
    # Markdown rows: | authors | id, name, country |
    for m in re.finditer(r"\|\s*([a-z_]{3,})\s*\|\s*((?:[a-z_]+\s*,\s*)+[a-z_]+)\s*\|", norm):
        found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    for m in re.finditer(r"\b([a-z_]{3,})\s*[(\[]([a-z_ ,]+)[)\]]", norm):
        if m[1] not in found:
            found[m[1]] = [c.split()[0] for c in m[2].split(",") if c.split()]
    for m in re.finditer(r"\(([a-z_]{3,})\s*:\s*([a-z_ ,]+)\)", norm):
        found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    for m in re.finditer(r"таблиц\w*\s+([a-z_]{3,})\s*(?:с (?:полями|колонками|столбцами)|:|—|-)?\s*((?:[a-z_]+\s*,\s*)+[a-z_]+)", norm):
        found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    for m in re.finditer(r"(?:^|[.;:]\s*|\bесть\s+|\bи\s+|(?:^|\s)[-•*]\s*|,\s*)([a-z_]{3,})\s*(?::|—|-|с (?:полями|колонками|столбцами))\s*((?:[a-z_]+\s*,\s*)+[a-z_]+)", norm):
        found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    for m in re.finditer(r"\b([a-z_]{3,})\s+с (?:полями|колонками|столбцами)\s+((?:[a-z_]+ )+[a-z_]+)\b", norm):
        found.setdefault(m[1], m[2].split())
    # Lines glued by normalisation: «clients: id, name, city accounts: id, client_id, balance».
    if found:
        for m in re.finditer(r"(?<=[a-z_]) ([a-z_]{3,})\s*:\s*((?:[a-z_]+\s*,\s*)+[a-z_]+)", norm):
            found.setdefault(m[1], [c.strip() for c in m[2].split(",") if c.strip()])
    return found


def _tables_in(st):
    return [st["table"]] + ([st["join"]] if st.get("join") else [])


def _cols(st, table):
    return st.get("schema", {}).get(table) or DEFAULT_COLS.get(table, [])


def _pair(st):
    """(parent, child) of a two-table schema where child has <parent>_id."""
    sch = st.get("schema", {})
    pairs = [(a, b) for a in sch for b in sch if a != b and f"{_singular(a)}_id" in sch[b]]
    main = st.get("table")
    return next((p_ for p_ in pairs if main in p_), pairs[0] if pairs else None)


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
    # Genitive plural drops the «к»: «доставок», «оценок», «поездок» -> «доставк».
    forms = (word, word[:-2] + "к") if word.endswith("ок") else (word,)
    for stem, ens in RU_EN:
        if any(f.startswith(stem) for f in forms):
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
                if not name and st.get("join") == pair[1] and st["table"] == t:
                    return "id"
                return name or f"{_singular(t)}_id"
            if name and _join_to(st, t):
                return name
            if not name and pair and t == pair[1] and len(st["schema"]) >= 3:
                fk_ = f"{_singular(t)}_id"
                if any(fk_ in cs for cs in st["schema"].values()):
                    return fk_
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


CITY_FIX = {"караганды": "Караганда", "караганде": "Караганда", "астаны": "Астана", "астане": "Астана", "алматы": "Алматы", "шымкента": "Шымкент",
            "шымкенте": "Шымкент", "москвы": "Москва", "москве": "Москва", "актобе": "Актобе", "павлодара": "Павлодар", "павлодаре": "Павлодар"}


def _city(word):
    return CITY_FIX.get(word) or (word[:-1].capitalize() if word.endswith(("е", "а")) and len(word) > 5 else word.capitalize())


def _path(sch, a, b):
    """FK path a -> ... -> b over the schema (child has <parent>_id), as a list of tables."""
    def linked(x, y):
        return f"{_singular(x)}_id" in sch[y] or f"{_singular(y)}_id" in sch[x]
    seen, queue = {a: None}, [a]
    while queue:
        t = queue.pop(0)
        if t == b:
            out = []
            while t:
                out.append(t)
                t = seen[t]
            return out[::-1]
        for u in sch:
            if u not in seen and linked(t, u):
                seen[u] = t
                queue.append(u)
    return None


def _build3(norm, prev, min_tables=3):
    """Schemas with three or more tables: group by one entity, count or sum another along the FK path."""
    sch = _schema(norm) or (prev or {}).get("schema", {})
    if len(sch) < min_tables:
        return None
    st = {"schema": sch, "table": next(iter(sch)), "where": [], "three": True}
    if "goals" in sch:
        norm = re.sub(r"бомбардир\w*", "игроков по числу голов", norm)
    old = prev if prev and prev.get("three") and not _schema(norm) else {}
    if not _schema(norm) and not old:
        return None
    tf = lambda w: _table_for(st, w)
    # «а только пользователи из казахстана» right after an anti-join: keep it, add the filter.
    if old.get("anti") and re.search(r"\bтолько\b", norm) and not re.search(r"сколько|сумм|выручк|средн|топ", norm):
        ga_ = old["g"]
        mf_ = re.search(r"\b(?:из|в) ([а-я]{4,})\b", norm)
        gr_ = re.search(r"групп\w* ([а-яa-z]{2,4}-?\d{1,3})\b", norm)
        gcn_ = next((c for c in ("group_name", "group") if c in sch[ga_]), None)
        dr_ = re.search(r"([а-я]{4,})(?:ого|ом|ий) район", norm)
        dcn_ = next((c for c in ("district", "area", "region") if c in sch[ga_]), None)
        if dr_ and dcn_:
            st.update(g=ga_, x=old.get("x"), money=None, anti=old["anti"])
            return f"{old['anti']} AND g.{dcn_} = '{(dr_[1] + 'ий').capitalize()}'; " + TAILS[len(norm) % len(TAILS)], st
        if gr_ and gcn_:
            st.update(g=ga_, x=old.get("x"), money=None, anti=old["anti"])
            return f"{old['anti']} AND g.{gcn_} = '{gr_[1].upper()}'; " + TAILS[len(norm) % len(TAILS)], st
        if mf_ and not gr_:
            w_ = mf_[1]
            if "country" in sch[ga_] and not "city" in sch[ga_] or re.search(r"стан\w*$|ии$|росси|китая|турци", w_):
                if "country" in sch[ga_]:
                    val_ = (w_[:-1] + "я" if w_.endswith("ии") else w_[:-1] if w_.endswith("а") else w_).capitalize()
                    cond_ = f"g.country = '{val_}'"
                else:
                    cond_ = None
            else:
                cond_ = f"g.city = '{_city(w_)}'" if "city" in sch[ga_] else None
            if cond_:
                st.update(g=ga_, x=old.get("x"), money=None, anti=old["anti"])
                return f"{old['anti']} AND {cond_}; " + TAILS[len(norm) % len(TAILS)], st
    words = re.findall(r"[а-я]{4,}", norm)
    # The entity rows are about.
    g = None
    for m in re.finditer(r"(?:кажд\w+|по|для) (?:кажд\w+ )?([а-я]{4,})", norm):
        if tf(m[1]) and not re.match(r"(?:оплат|сумм|выручк|количеств|кажд|средн)", m[1]):
            g = tf(m[1])
            break
    if not g:
        lead = re.sub(r"^(?:а |и |ну |теперь |только |как(?:ие|их|ой|ая|ое|ого|ую) |топ[- ]?\d+ |первые \d+ |лучш\w* (?:\d+ )?|худш\w* (?:\d+ )?|(?:самы\w*|самое|самая) (?:\w+ )?)+", "", norm.split(".")[-1].strip())
        lw = re.findall(r"[а-я]{4,}", lead)
        if lw and tf(lw[0]):
            g = tf(lw[0])
    g = g or old.get("g")
    # «Выручка по жанрам»: a column, not an entity.
    gcol = None
    m = next((m_ for m_ in re.finditer(r"(?:кажд\w+|по|для) (?:кажд\w+ )?([а-я]{3,})", norm) if any(m_[1].startswith(stem) for stem, _ in COL_WORDS)), None) or re.search(r"(?:кажд\w+|по|для) (?:кажд\w+ )?([а-я]{3,})", norm) or re.search(r"^(?:а )?(?:какой|какая|какое|какие|в каком|в какой|из какого|из какой|из каких|в каких) ([а-я]{3,})", norm.split(".")[-1].strip())
    if m and re.search(re.escape(m[1]) + r"у? [а-я]{3,}", norm) and m[1].endswith("у") and not re.search(re.escape(m[1]) + r" (?:и|с|за|где|в|на)\b", norm):
        m = None
    if not m or not any(m[1].startswith(stem) for stem, _ in COL_WORDS):
        m = re.match(r"(?:а |и |ну )?(?:(?:сам\w+|наиболее) (?:популярн|част|редк)\w* )?([а-я]{4,})", norm.split(".")[-1].strip())
        if m and not any(m[1].startswith(stem) for stem, _ in COL_WORDS):
            m = None
    if m:
        for stem, cands in COL_WORDS:
            if m[1].startswith(stem):
                t_ = next((t for t in sch for c in cands if c in sch[t]), None)
                if t_:
                    g, gcol = t_, next(c for c in cands if c in sch[t_])
                    # «отделы без проектов»: the word names a table of its own, so group by that table, not by an FK column.
                    if gcol.endswith("_id") and tf(m[1]) and tf(m[1]) != t_:
                        g, gcol = tf(m[1]), None
                break
    if re.search(r"\bтолько\b", norm) and old.get("g"):
        lead_ = re.sub(r"^(?:а |и |ну |теперь |только )+", "", norm.split(".")[-1].strip())
        lw_ = re.findall(r"[а-я]{4,}", lead_)
        if lw_ and tf(lw_[0]) and tf(lw_[0]) not in (old["g"], old.get("x")) and not gcol and not re.search(r"(?:зал|аудитори|кабинет|этаж|ряд|комнат)\w* (?:№ ?|номер )?\d", norm):
            g, gcol = tf(lw_[0]), None
        else:
            g, gcol = old["g"], old.get("gcol")
    # What is counted or summed.
    x, money = None, None
    m = re.search(r"(?:сколько|количеств\w*|число|числом) ((?:[а-я]+ ){0,3}[а-я]+)", norm)
    if m:
        x = next((tf(w) for w in m[1].split() if len(w) >= 4 and tf(w) and tf(w) != g), None)
    m2 = re.search(r"(?:больше|меньше) всего ([а-я]{4,})", norm)
    if not x and m2 and tf(m2[1]):
        x = tf(m2[1])
    if re.search(r"средн|по рейтингу|по оценк|по баллам|по баллу", norm):
        money = "avg"
    elif re.search(r"проданн\w* штук|по количеству проданн|штук", norm):
        money = "qty"
    elif re.search(r"\bвес\w*|\bдистанц|расстоян|километр|пробег", norm):
        money = "amount"
    elif re.search(r"популярн", norm) and not re.search(r"выручк|доход|сумм|оплат", norm):
        money = None
    elif re.search(r"выручк|доход|заработ|кассов|оборот", norm):
        money = "revenue"
    elif re.search(r"сумм\w*|оплат\w*|потратил|платил|денег|бюджет|зарплат|баланс|фонд оплат", norm):
        money = "amount"
    if re.search(r"\bтолько\b", norm) and old and not x and not money:
        x, money = old.get("x"), old.get("money")
    if not x and not money and re.search(r"популярн", norm):
        mp_ = re.search(r"\bпо ([а-я]{4,})", norm)
        x = (tf(mp_[1]) if mp_ and tf(mp_[1]) and tf(mp_[1]) != g else None) or old.get("x")
    elif not x and not money:
        x, money = old.get("x"), old.get("money") if re.search(r"популярн|топ|больше всего|чаще|активн|меньше всего", norm) or not re.search(r"без|нет |ни разу", norm) else None
    # Anti-join: «рестораны без заказов».
    aj = re.search(r"\bбез (?:единого |единой |одного |одной )?(?:[а-я]+(?:ого|ой|ых) )?([а-я]{4,})|\bнет (?:ни одного |ни одной )?([а-я]{4,})|ни разу не (?:было |были |был |делали |оформляли )?([а-я]{4,})|\bни одно(?:й|го) ([а-я]{4,})|никто не ([а-я]{4,})|ни на (?:один|одну|одно) ([а-я]{4,})|ни на (?:что|кого|один|одну|одно) (?:\w+ )?не ([а-я]{4,})|не было (?:ни одного |ни одной )?([а-я]{4,})", norm)
    if aj and g:
        child = tf(next(v for v in aj.groups() if v))
        if not child:
            # «каких пациентов ни разу не принимали»: the verb names no table, so take the one that points at the entity.
            child = next((t for t in sch if t != g and f"{_singular(g)}_id" in sch[t]), None)
        sale_t = next((t for t in sch if re.match(r"(?:sales|sale|orders|order_items|purchases)$", t)), None)
        if sale_t and child != sale_t and re.search(r"продан|продаж|купил|куплен|заказ", norm) and _path(sch, g, sale_t):
            child = sale_t
        p_ = _path(sch, g, child) if child and child != g else None
        if p_ and len(p_) >= 2:
            al = _aliases(p_)
            if len(p_) == 2:
                fk = f"{_singular(g)}_id" if f"{_singular(g)}_id" in sch[child] else None
                if fk:
                    st.update(g=g, x=child, money=None, anti=f"SELECT g.* FROM {g} g LEFT JOIN {child} x ON x.{fk} = g.id WHERE x.{fk} IS NULL")
                    mo_ = next((i for i, mo in enumerate(MONTHS) if re.search(r"(?:за|в) " + mo, norm)), None)
                    dc_ = next((c for c in sch[child] if re.search(r"(?:_at|_date|_on)$|^date$|^check_in$", c)), None)
                    extra_ = f" AND EXTRACT(MONTH FROM x.{dc_}) = {mo_ + 1}" if mo_ is not None and dc_ else ""
                    return f"SELECT g.* FROM {g} g LEFT JOIN {child} x ON x.{fk} = g.id{extra_} WHERE x.{fk} IS NULL; LEFT JOIN и берём тех, у кого пары нет.", st
            inner = " JOIN ".join(f"{t} {al[t]}" + ("" if i == 1 else f" ON {_on(sch, p_[i-1], t, al)}") for i, t in enumerate(p_) if i >= 1)
            first = p_[1]
            cond = _on(sch, g, first, {**al, g: "g"})
            st.update(g=g, x=child, money=None, anti=f"SELECT g.* FROM {g} g WHERE NOT EXISTS (SELECT 1 FROM {inner} WHERE {cond})")
            return f"SELECT g.* FROM {g} g WHERE NOT EXISTS (SELECT 1 FROM {inner} WHERE {cond}); Через NOT EXISTS, у кого ни одной записи.", st
    yr_ = re.search(r"\b(?:в|за) (\d{4}) (?:году|год)", norm)
    if yr_ and g and not re.search(r"средн|сумм|выручк|бюджет|зарплат|доход|оплат|сколько|количеств|по кажд|по [а-я]+(?:ам|ям)\b", norm):
        dc_ = next((c for c in sch[g] if re.search(r"(?:_at|_date|_on)$|^date$", c)), None) or ("year" if "year" in sch[g] else None)
        if dc_:
            st.update(g=g, x=None, money=None, where3=[])
            cond_ = f"{dc_} = {yr_[1]}" if dc_ == "year" else f"EXTRACT(YEAR FROM {dc_}) = {yr_[1]}"
            return f"SELECT * FROM {g} WHERE {cond_}; " + TAILS[len(norm) % len(TAILS)], st
    genre = re.search(r"жанр\w* ([а-я]{3,})", norm)
    if not g and (x or money):
        # A total with filters: «сколько билетов продано за декабрь», «а только по жанру драма».
        reach = x or next((t for t in sch if any(c in sch[t] for c in ("amount", "total", "price"))), None)
        if not reach:
            return None
        p_ = [reach]
        gt = next((t for t in sch if "genre" in sch[t]), None) if genre or (re.search(r"\bтолько\b", norm) and any("genre" in w for w in old.get("where3", []))) else None
        if gt and gt != reach:
            p_ = _path(sch, reach, gt) or p_
        al = _aliases(p_)
        frm = f"{p_[0]} {al[p_[0]]}" + "".join(f" JOIN {t} {al[t]} ON {_on(sch, p_[i-1], t, al)}" for i, t in enumerate(p_) if i >= 1)
        where = []
        mm = next((i for i, mo in enumerate(MONTHS) if re.search(r"(?:за|в) " + mo, norm)), None)
        if mm is None and re.search(r"\bтолько\b", norm):
            where = [w for w in old.get("where3", []) if "MONTH" in w]
            where = [re.sub(r"FROM \w+\.", f"FROM {al[reach]}.", w) for w in where]
        if mm is not None:
            c = next((c for t in p_ for c in sch[t] if re.search(r"(?:_at|_date|_on)$|^date$", c)), None) or next((c for t in p_ for c in sch[t] if c.endswith("_time")), None)
            t_ = next((t for t in p_ if c in sch[t]), None) if c else None
            if c:
                where.append(f"EXTRACT(MONTH FROM {al[t_]}.{c}) = {mm + 1}")
        if genre and gt:
            where.append(f"{al[gt]}.genre = '{genre[1].capitalize()}'")
        elif gt and old:
            where += [w for w in old.get("where3", []) if "genre" in w]
        num = next((c for c in ("amount", "total", "price") if c in sch[reach]), None)
        agg = f"SUM({al[reach]}.{num})" if money and num else "COUNT(*)"
        st.update(g=None, x=reach, money=money, where3=where)
        return f"SELECT {agg} FROM {frm}" + (" WHERE " + " AND ".join(where) if where else "") + "; " + TAILS[len(norm) % len(TAILS)], st
    if not g and old.get("x") and gcol is None:
        return None
    if not g:
        return None
    # «топ-5 самых толстых книг»: a row superlative by a column of the entity itself.
    sup_ = re.search(r"сам\w* (толст|тонк|дорог|дешев|длинн|коротк|тяжел|легк|стар|нов|молод|быстр|медлен)\w*", norm)
    if sup_ and g and not re.search(r"сумм|выручк|средн|количеств|сколько|популярн", norm):
        cmap_ = {"толст": ["pages"], "тонк": ["pages"], "дорог": ["price", "cost"], "дешев": ["price", "cost"], "длинн": ["duration", "length", "distance", "pages"],
                 "коротк": ["duration", "length", "distance", "pages"], "тяжел": ["weight"], "легк": ["weight"], "стар": ["year", "birth_year", "created_at", "age"],
                 "нов": ["year", "created_at"], "молод": ["birth_year", "age"], "быстр": ["duration", "speed"], "медлен": ["duration", "speed"]}
        col_ = next((c for c in cmap_[sup_[1]] if c in sch[g]), None)
        if col_:
            asc_ = sup_[1] in ("тонк", "дешев", "коротк", "легк", "стар") and col_ not in ("age",) or (sup_[1] == "молод" and col_ == "age") or (sup_[1] == "быстр" and col_ == "duration")
            if sup_[1] == "молод" and col_ == "birth_year":
                asc_ = False
            lim_ = re.search(r"топ[- ]?(\d+)|(\d+) самых|первые (\d+)", norm)
            nm_ = _name_col(st, g) or "id"
            st.update(g=g, gcol=None, x=None, money=None, where3=[])
            return f"SELECT {nm_}, {col_} FROM {g} ORDER BY {col_} {'ASC' if asc_ else 'DESC'} LIMIT {next((v for v in lim_.groups() if v), 1) if lim_ else 1}; " + TAILS[len(norm) % len(TAILS)], st
    # The numeric expression and the table that must be reached.
    expr, reach = None, x
    if money:
        price_t = next((t for t in sch if "price" in sch[t]), None)
        qty_t = next((t for t in sch if "quantity" in sch[t] or "qty" in sch[t] or "nights" in sch[t]), None)
        amt_t = next((t for t in sch if any(c in sch[t] for c in ("amount", "total", "sum", "cost"))), None)
        for kw_, col_ in (("зарплат|оклад", "salary"), ("бюджет", "budget"), ("баланс", "balance")):
            if re.search(kw_, norm):
                amt_t = next((t for t in sch if col_ in sch[t]), amt_t)
        ex_ = re.search(r"\b([a-z_]+)\s*\*\s*([a-z_]+)\b", norm)
        if money == "revenue" and ex_:
            t1_ = next((t for t in sch if ex_[1] in sch[t]), None)
            t2_ = next((t for t in sch if ex_[2] in sch[t]), None)
            if t1_ and t2_:
                price_t, qty_t = t1_, t2_
        if money == "avg":
            want = (["score", "points"] if re.search(r"счет|очк", norm) else ["price", "cost"] if re.search(r"\bцен|стоим", norm) else ["distance", "distance_km"] if re.search(r"дистанц|расстоян|километр", norm) else ["weight"] if re.search(r"\bвес", norm) else ["rating", "stars"] if re.search(r"рейтинг", norm) else ["score", "mark", "grade"] if re.search(r"балл|оценк", norm)
                    else ["age"] if re.search(r"возраст", norm) else ["fare", "price", "cost"] if re.search(r"тариф|стоимост\w* поезд|fare", norm) else ["distance_km", "distance", "mileage"] if re.search(r"пробег", norm) else ["salary"] if re.search(r"зарплат|оклад", norm) else ["budget"] if re.search(r"бюджет", norm) else ["amount", "total", "price", "rating", "score"])
            t_ = next((t for c in want for t in sch if c in sch[t]), None)
            if t_:
                c_ = next(c for c in want if c in sch[t_])
                reach, expr = t_, (c_, t_, "AVG")
        elif money == "qty" and qty_t:
            reach, expr = qty_t, ("quantity" if "quantity" in sch[qty_t] else "qty", qty_t)
        elif money == "revenue" and price_t and qty_t and price_t != qty_t:
            p1, p2 = _path(sch, g, price_t), _path(sch, g, qty_t)
            reach = qty_t if p2 and price_t in p2 else price_t if p1 and qty_t in p1 else qty_t
            expr = (ex_[1] if ex_ and ex_[1] in sch[price_t] else "price", price_t, ex_[2] if ex_ and ex_[2] in sch[qty_t] else "quantity" if "quantity" in sch[qty_t] else "nights" if "nights" in sch[qty_t] else "qty", qty_t)
        else:
            mn_ = re.search(r"(?:сумм\w*|по сумме|всего) ([а-я]{4,})", norm)
            pref_t = tf(mn_[1]) if mn_ else None
            sc_t = next((t for t in sch if "score" in sch[t] or "points" in sch[t]), None) if re.search(r"очк|счет|балл", norm) else None
            if sc_t:
                amt_t = sc_t
            elif pref_t and any(c in sch[pref_t] for c in ("amount", "total", "sum", "cost", "price")):
                amt_t = pref_t
            w_t = next((t for t in sch if "weight" in sch[t]), None) if re.search(r"\bвес", norm) else None
            d_t = next((t for t in sch if any(c in sch[t] for c in ("distance", "distance_km"))), None) if re.search(r"дистанц|расстоян|километр|пробег", norm) else None
            t_ = w_t or d_t or amt_t or price_t
            if t_:
                c_ = next(c for c in ("salary", "budget", "score", "points", "weight", "distance", "distance_km", "amount", "total", "sum", "cost", "price") if c in sch[t_] and (c not in ("weight",) or w_t) and (not c.startswith("distance") or d_t))
                reach, expr = t_, (c_, t_)
    if not reach:
        if re.search(r"популярн", norm) and old.get("x") and old.get("x") != g:
            reach = old["x"]
        elif not reach:
            return None
    p_ = _path(sch, g, reach) if reach != g else [g]
    if not p_:
        return None
    # «выручка по тарифам»: the price sits on the entity itself, so the rows that bring money are its children.
    if p_ == [g] and money in ("revenue", "amount") and expr and len(expr) == 2 and expr[1] == g:
        kid_ = next((t for t in sch if t != g and f"{_singular(g)}_id" in sch[t]), None)
        if kid_:
            p_ = [g, kid_]
    if expr and len(expr) == 4 and expr[1] not in p_:
        p_ = p_ + [expr[1]] if _path(sch, p_[-1], expr[1]) and len(_path(sch, p_[-1], expr[1])) == 2 else p_
    # A filter column outside the path («только группа ис-21», «клиники в астане»): extend the path from its end.
    need_ = []
    if re.search(r"\b(?:из|в) (?!январ|феврал|март|апрел|ма[йея]|июн|июл|август|сентябр|октябр|ноябр|декабр|месяц|году|прошл|этом)[а-я]{4,}", norm) and not any("city" in sch[t] for t in p_):
        need_.append(next((t for t in sch if "city" in sch[t]), None))
    grp_ = re.search(r"групп\w* ([а-яa-z]{2,4}-?\d{1,3})\b", norm)
    if grp_ and not any(c in sch[t] for t in p_ for c in ("group_name", "group")):
        need_.append(next((t for t in sch if "group_name" in sch[t] or "group" in sch[t]), None))
    for t_ in need_:
        if t_ and t_ not in p_:
            pp_ = _path(sch, p_[-1], t_)
            if pp_ and not set(pp_[1:]) & set(p_):
                p_ = p_ + pp_[1:]
    al = _aliases(p_)
    frm = f"{p_[0]} {al[p_[0]]}" + "".join(f" JOIN {t} {al[t]} ON {_on(sch, p_[i-1], t, al)}" for i, t in enumerate(p_) if i >= 1)
    if expr and len(expr) == 4:
        agg = f"SUM({al.get(expr[1], expr[1])}.{expr[0]} * {al.get(expr[3], expr[3])}.{expr[2]})"
        name = "revenue"
    elif expr and len(expr) == 3:
        agg, name = f"AVG({al[expr[1]]}.{expr[0]})", f"avg_{expr[0]}"
    elif expr:
        agg, name = f"SUM({al[expr[1]]}.{expr[0]})", f"total_{expr[0]}"
    elif re.search(r"популярн|продан|продаж", norm) and any("quantity" in sch[t] for t in p_[1:]):
        qt = next(t for t in p_[1:] if "quantity" in sch[t])
        agg, name = f"SUM({al[qt]}.quantity)", "sold"
    elif re.search(r"разн\w* |уникальн\w* ", norm) and len(p_) > 1:
        agg, name = f"COUNT(DISTINCT {al[p_[-1]]}.id)", "cnt"
    else:
        agg, name = f"COUNT({al[p_[-1]]}.id)" if len(p_) > 1 else "COUNT(*)", "cnt"
    if re.search(r"\bтолько\b", norm) and old.get("agg3") and not re.search(r"средн|сумм|выручк|количеств|сколько|оплат|очк|рейтинг", norm):
        agg, name = old["agg3"]
        if old.get("p3") and all(t in sch for t in old["p3"]) and old["p3"][0] == g:
            merged_ = list(old["p3"]) + [t for t in p_ if t not in old["p3"]]
            if all(_path(sch, merged_[i - 1], merged_[i]) and len(_path(sch, merged_[i - 1], merged_[i])) == 2 for i in range(1, len(merged_))):
                p_ = merged_
            else:
                p_ = old["p3"]
            al = _aliases(p_)
            frm = f"{p_[0]} {al[p_[0]]}" + "".join(f" JOIN {t} {al[t]} ON {_on(sch, p_[i-1], t, al)}" for i, t in enumerate(p_) if i >= 1)
    gname = gcol or _name_col(st, g) or "id"
    where = []
    if re.search(r"\bтолько\b", norm) and old:
        where = list(old.get("where3", []))
    m = re.search(r"\b(?:из|в) ([а-я]{4,})\b", norm)
    city_t = next((t for t in p_ if "city" in sch[t]), None)
    if m and city_t and not re.match(r"(?:месяц|ноябр|декабр|январ|феврал|март|апрел|июн|июл|август|сентябр|октябр|таблиц|сумм|итог|целом|каждом|как|котор|сколь|одн|разн)", m[1]):
        where.append(f"{al[city_t]}.city = '{_city(m[1])}'")
    ctry_t = next((t for t in p_ if "country" in sch[t]), None)
    mc = re.search(r"\bиз ([а-я]{4,})\b", norm)
    if mc and ctry_t and not city_t:
        w_ = mc[1]
        where.append(f"{al[ctry_t]}.country = '{(w_[:-1] if w_.endswith(('стана', 'ии')) is False and w_.endswith('а') else w_[:-1] + 'я' if w_.endswith('ии') else w_[:-1]).capitalize()}'")
    dm_ = re.search(r"район\w* ([а-я]{3,})\b", norm)
    dist_t = next((t for t in p_ for c in ("district", "area", "region") if c in sch[t]), None)
    if dm_ and dist_t and not re.match(r"(?:где|как|котор|кажд)", dm_[1]):
        dc_ = next(c for c in ("district", "area", "region") if c in sch[dist_t])
        where.append(f"{al[dist_t]}.{dc_} = '{dm_[1].capitalize()}'")
    gen_t = next((t for t in p_ if "genre" in sch[t]), None)
    gm_ = re.search(r"(?:только|жанр\w*) ([а-я]{4,})\b", norm)
    if gen_t and gm_ and not tf(gm_[1]) and not re.match(r"(?:за|в|из|для|по|где|как|котор|кажд|сам)", gm_[1]) and not any(re.match(mo, gm_[1]) for mo in MONTHS):
        w_ = gm_[1]
        w_ = w_[:-1] + "а" if w_.endswith("у") else w_[:-1] + "ы" if w_.endswith("ы") else w_
        where.append(f"{al[gen_t]}.genre = '{w_.capitalize()}'")
    grp_ = re.search(r"групп\w* ([а-яa-z]{2,4}-?\d{1,3})\b", norm)
    grp_t = next((t for t in p_ for c in ("group_name", "group") if c in sch[t]), None)
    if grp_ and grp_t:
        gc_ = "group_name" if "group_name" in sch[grp_t] else "group"
        where.append(f"{al[grp_t]}.{gc_} = '{grp_[1].upper()}'")
    nf_ = re.search(r"(зал|аудитори|кабинет|этаж|ряд|комнат)\w* (?:№ ?|номер )?(\d+)\b", norm)
    if nf_:
        nc_ = {"зал": ["hall", "hall_id", "room"], "аудитори": ["room", "auditorium"], "кабинет": ["room", "office"], "этаж": ["floor"], "ряд": ["row", "row_num"], "комнат": ["room", "room_number"]}[nf_[1]]
        nt_ = next(((t, c) for t in p_ for c in nc_ if c in sch[t]), None)
        if nt_:
            where = [w for w in where if not w.startswith(f"{al[nt_[0]]}.{nt_[1]} =")] + [f"{al[nt_[0]]}.{nt_[1]} = {nf_[2]}"]
    mm = next((i for i, mo in enumerate(MONTHS) if re.search(r"(?:за|в) " + mo, norm)), None)
    if mm is not None:
        date_t, date_c = None, None
        for t in reversed(p_):
            c = next((c for c in sch[t] if re.search(r"(?:_at|_date|_on|_time)$|^date$|^check_in$|^start\w*$|^departure$", c)), None)
            if c:
                date_t, date_c = t, c
                break
        if date_c:
            where.append(f"EXTRACT(MONTH FROM {al[date_t]}.{date_c}) = {mm + 1}")
    sql = f"SELECT {al[g]}.{gname}, {agg} AS {name} FROM {frm}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += f" GROUP BY {al[g]}.{gname}" if gcol else f" GROUP BY {al[g]}.id, {al[g]}.{gname}" if gname != "id" else f" GROUP BY {al[g]}.id"
    h = re.search(r"(больше|более|свыше|выше|меньше|менее|ниже) (\d+(?:[.,]\d+)?|миллиона|миллион|тысячи|ста|сто)\b", norm)
    if h:
        sql += f" HAVING {agg} {'<' if h[1] in ('меньше', 'менее', 'ниже') else '>'} {NUMBERS.get(h[2], h[2].replace(',', '.'))}"
    lim = re.search(r"топ[- ]?(\d+)|первые (\d+)|(\d+) (?:самых|лучших)|лучши\w* (\d+)|(\d+) (?:первых|лучш\w*)", norm)
    if lim:
        sql += f" ORDER BY {name} DESC LIMIT {next(v for v in lim.groups() if v)}"
    elif re.search(r"популярн|больше всего|больше всех|чаще всех|лучше всех|чаще всего|самы\w* (?:активн|больш|дорог)|лучш", norm) and not h:
        sql += f" ORDER BY {name} DESC" + ("" if re.search(r"\bкакие\b|самые|самых", norm) else " LIMIT 1")
    elif re.search(r"меньше всего|худш", norm) and not h:
        sql += f" ORDER BY {name} ASC LIMIT 1"
    st.update(g=g, gcol=gcol, x=reach, money=money, where3=where, agg3=(agg, name), p3=p_)
    return sql + "; " + TAILS[len(norm) % len(TAILS)], st


def _aliases(p_):
    al = {}
    for t in p_:
        a = t[0]
        k = 1
        while a in al.values():
            k += 1
            a = t[:k]
        al[t] = a
    return al


def _on(sch, a, b, al):
    if f"{_singular(a)}_id" in sch[b]:
        return f"{al[b]}.{_singular(a)}_id = {al[a]}.id"
    return f"{al[a]}.{_singular(b)}_id = {al[b]}.id"


RU_COLS = {"ид": "id", "id": "id", "имя": "name", "фио": "name", "название": "title", "наименование": "title", "группа": "group_name", "город": "city",
           "цена": "price", "стоимость": "cost", "оценка": "grade", "балл": "score", "кредиты": "credits", "дата": "date", "сумма": "amount", "количество": "quantity",
           "страна": "country", "зарплата": "salary", "возраст": "age", "год": "year", "жанр": "genre", "категория": "category", "email": "email", "телефон": "phone", "район": "district"}
RU_TABLES = (("читател", "readers"), ("выдач", "loans"), ("ресторан", "restaurants"), ("блюд", "dishes"), ("кафе", "cafes"), ("магазин", "shops"), ("водител", "drivers"), ("поездк", "rides"), ("машин", "cars"), ("студент", "students"), ("курс", "courses"), ("запис", "enrollments"), ("преподавател", "teachers"), ("предмет", "subjects"), ("оценк", "grades"),
             ("клиент", "clients"), ("заказ", "orders"), ("товар", "products"), ("продукт", "products"), ("книг", "books"), ("автор", "authors"), ("сотрудник", "employees"),
             ("отдел", "departments"), ("пользовател", "users"), ("покупател", "customers"), ("врач", "doctors"), ("пациент", "patients"), ("прием", "visits"),
             ("фильм", "films"), ("билет", "tickets"), ("сеанс", "sessions"), ("продаж", "sales"), ("категори", "categories"), ("город", "cities"), ("групп", "groups"))


def _ru_schema(norm):
    """«Студенты(ид, имя), Записи(ид, студент_ид, курс_ид)» -> English names to build with, and the way back."""
    found = re.findall(r"(?:^|[\s,.:;])([а-я]{4,})\s*\(([а-яa-z_ ,]+)\)", norm) or re.findall(r"(?:^|\n)\s*[-*•]?\s*(?:таблица\s+)?([а-я]{4,})\s*(?:—|–|-|:)\s*((?:[а-яa-z_]+\s*,\s*)+[а-яa-z_]+)", norm)
    if len(found) < 2:
        return None
    back, tables = {}, {}
    for ru, cols in found:
        en = next((e for st_, e in RU_TABLES if ru.startswith(st_)), None)
        if not en or en in tables:
            return None
        tables[en], back[en] = ru, ru
    sing = {ru: en for en, ru in tables.items()}
    parts = []
    for ru, cols in found:
        en_t, en_cols = sing[ru], []
        for c in [c.strip() for c in cols.split(",") if c.strip()]:
            m = re.match(r"([а-я]+)_(?:ид|id)$", c)
            if m:
                ref = next((e for st_, e in RU_TABLES if m[1].startswith(st_)), None)
                if not ref:
                    return None
                en_c = _singular(ref) + "_id"
            else:
                en_c = RU_COLS.get(c) or next((v for k, v in RU_COLS.items() if c.startswith(k[:4]) and len(k) >= 4), None)
                if not en_c:
                    return None
            en_cols.append(en_c)
            back[en_c] = c
        parts.append(f"{en_t}({', '.join(en_cols)})")
    return "таблицы: " + ", ".join(parts) + ". ", back


def _ru_back(sql, back):
    for en in sorted(back, key=len, reverse=True):
        sql = re.sub(r"(?<![a-zа-я_])" + re.escape(en) + r"(?![a-zа-я_])", back[en], sql)
    return sql


def build(norm, prev=None):
    # «Это ты сам писал или подсмотрел где-то?» after a query is about him, not about the tables.
    if prev and not _schema(norm) and re.search(r"\b(?:ты|тебя|тебе|вы|вас|сам|сама)\b", norm) and not re.search(
            r"запрос|\bsql\b|\bскл\b|select|выведи|выбери|напиши|покажи|посчитай|\bтолько\b|сколько|таблиц|join|джоин|сгруппир|отсортир|топ|средн|сумм|перепиши|исправь|добавь|убери", norm):
        return None
    # «а только из Астаны» right after a two-table anti-join: keep it, add the filter.
    if prev and prev.get("anti2") and not prev.get("three") and re.search(r"\bтолько\b", norm) and not re.search(r"сколько|сумм|выручк|средн|топ", norm):
        base_, par_ = prev["anti2"]
        cols_ = (prev.get("schema") or {}).get(par_, [])
        mc_ = re.search(r"\b(?:из|в) ([а-я]{4,})\b", norm)
        cat_ = re.search(r"категори\w* ([а-яa-z]{3,})", norm)
        if cat_ and "category" in cols_:
            return f"{base_} AND p.category = '{cat_[1].capitalize()}'; " + TAILS[len(norm) % len(TAILS)], dict(prev)
        if mc_ and "city" in cols_ and not ("country" in cols_ and re.search(r"(?:казахстан|узбекистан|кыргызстан|киргизи|таджикистан|росси|кита|турци|герман|сша|америк)", mc_[1])):
            return f"{base_} AND p.city = '{_city(mc_[1])}'; " + TAILS[len(norm) % len(TAILS)], dict(prev)
        if mc_ and "country" in cols_:
            w_ = mc_[1]
            val_ = (w_[:-1] + "я" if w_.endswith("ии") else w_[:-1] if w_.endswith("а") else w_).capitalize()
            return f"{base_} AND p.country = '{val_}'; " + TAILS[len(norm) % len(TAILS)], dict(prev)
    ru_ = _ru_schema(norm)
    back_ = ru_[1] if ru_ else (prev or {}).get("ru_back")
    if ru_:
        tail_ = re.sub(r"(?:^|[\s,.:;])[а-я]{4,}\s*\([а-яa-z_ ,]+\)", " ", norm)
        tail_ = re.sub(r"(?:^|\n)\s*[-*•]?\s*(?:таблица\s+)?[а-я]{4,}\s*(?:—|–|-|:)\s*(?:[а-яa-z_]+\s*,\s*)+[а-яa-z_]+", " ", tail_)
        tail_ = re.sub(r"^\W*(?:схема(?: бд| базы)?|таблицы|дано)\W*", "", tail_.strip())
        tail_ = re.sub(r"^(?:дано|схема)\W*", "", tail_)
        tail_ = re.sub(r"^\W*(?:таблиц\w*|схема|дано|даны|есть)?\W*", "", tail_).strip()
        norm = ru_[0] + tail_
    r = _build_core(norm, prev)
    if r and back_:
        st_ = dict(r[1] or {})
        st_["ru_back"] = back_
        sql_, _, rest_ = r[0].partition("; ")
        return _ru_back(sql_, back_) + ("; " + rest_ if rest_ else ""), st_
    return r


def _build_core(norm, prev=None):
    if re.search(r"\bselect\b", norm):
        return None
    norm = re.sub(r"\b(?:общ\w+ )?объем\w*", "сумма", norm)
    # «отдел с самой большой средней зарплатой» -> «средняя зарплата по отделам, самая большая».
    plur_ = {"отдел": "отделам", "город": "городам", "категори": "категориям", "групп": "группам", "специальност": "специальностям", "жанр": "жанрам"}
    norm = re.sub(r"(?:как\w+ |в каком |в какой |у какого |у какой )?(отдел|город|категори|групп|специальност|жанр)\w* (?:с|где|у которого|у которой|в котором|в которой) (?:самой |самым |самая |самый |наибольш\w* |наименьш\w* )?(больш|высок|низк|маленьк|наименьш|наибольш)\w* (средн\w*|сумм\w*|общ\w*) ([а-я]+)",
                  lambda m_: f"{m_[3]} {m_[4]} по {plur_[m_[1]]}, сам{'ая больш' if m_[2] in ('больш', 'высок', 'наибольш') else 'ая маленьк'}ая", norm)
    norm = re.sub(r"(\d+)\s*(?:млн|миллион\w*)", lambda m_: str(int(m_[1]) * 1000000), norm)
    norm = re.sub(r"(\d+)\s*(?:тыс\w*)", lambda m_: str(int(m_[1]) * 1000), norm)
    if (_schema(norm) and len(_schema(norm)) >= 3) or (prev and prev.get("three")):
        r3 = _build3(norm, prev)
        if r3:
            return r3
    # «Сколько продано штук по каждой категории»: two tables, grouped by a column of the parent.
    if _schema(norm) and len(_schema(norm)) == 2 and re.search(r"\bпо (?:кажд\w+ )?(?:категори|жанр|бренд|марк|специальност)", norm):
        r3 = _build3(norm, prev, min_tables=2)
        if r3 and "GROUP BY" in r3[0]:
            return r3[0], dict(r3[1], three=False)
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

    # «Водители без единой поездки», «учителя у которых нет уроков», «товары которые ни разу не поставляли».
    aj = st.get("schema") and re.search(r"\bбез (?:единого |единой |одного |одной |ни одного |ни одной )?([а-я]{4,})|\bнет (?:ни одного |ни одной |ни единого )?([а-я]{4,})|ни разу не ([а-я]{4,})|не было (?:ни одного |ни одной )?([а-я]{4,})", norm)
    if aj:
        child = _table_for(st, next(g for g in aj.groups() if g))
        parent = None
        for w in re.findall(r"[а-я]{4,}", norm[:aj.start()]):
            t_ = _table_for(st, w)
            if t_ and t_ != child:
                parent = t_
                break
        if child and not parent:
            parent = next((t_ for t_ in st["schema"] if t_ != child and f"{_singular(t_)}_id" in _cols(st, child)), None)
        if child and parent and f"{_singular(parent)}_id" in _cols(st, child):
            fk = f"{_singular(parent)}_id"
            what = "COUNT(*)" if re.search(r"сколько|количеств", norm) else "p.*"
            st2 = dict(st, table=parent, join=child, where=[], group=None, anti2=(f"SELECT {what} FROM {parent} p LEFT JOIN {child} x ON x.{fk} = p.id WHERE x.{fk} IS NULL", parent))
            return f"SELECT {what} FROM {parent} p LEFT JOIN {child} x ON x.{fk} = p.id WHERE x.{fk} IS NULL; LEFT JOIN и берём тех, у кого пары нет.", st2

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
        st = dict(st, anti2=(f"SELECT {what} FROM {parent} p LEFT JOIN {child} x ON x.{fk} = p.id WHERE x.{fk} IS NULL", parent))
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
        elif st.get("join") and new_group in _cols(st, table) and new_group not in NAME_COLS and not _mentions_child(st, norm) and not re.search(r"ни разу|без ", norm) and (st.get("col") or "*") not in _cols(st, st["join"]) and (concept or "*") not in _cols(st, st["join"]):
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
    if not count_having and st.get("schema"):
        ch_ = re.search(r"(?:где|у которых|в которых|у кого) (?:было |есть )?([а-я]{4,}) (больше|более|свыше|меньше|менее) (\d+)\b", norm)
        if ch_ and _table_for(st, ch_[1]):
            count_having = re.search(r"(?:где|у которых|в которых|у кого) (?:было |есть )?[а-я]{4,} (?:больше|более|свыше|меньше|менее) (\d+)", norm)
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
    m = re.search(r"(зарплат\w*|окладом|баланс\w*|цен\w*|возраст\w*|балл\w*|стоимост\w*|страниц\w*|сумм\w*|рейтинг\w*)\s+(?:\w+ )?(больше|меньше|выше|ниже|от|до|свыше|не меньше|не больше) (\d+(?:[.,]\d+)?)", norm)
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
        add_where(f"{_resolve(st, ['stock', 'quantity', 'qty', 'amount']) or 'stock'} = 0")
    elif re.search(r"есть в наличии|\bв наличии", norm):
        add_where(f"{_resolve(st, ['stock', 'quantity', 'qty', 'amount']) or 'stock'} > 0")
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
    if m and re.match(r"(?:где|как|котор|сколь|чей|чья|с|со|больше|меньше|самы|у)\w*$", m[1]):
        m = None
    if m and m[1] not in ("по", "и", "с", "в", "у", "каждого", "каждом", "отдела", "отделам", "отделы"):
        add_where(f"department = '{m[1].upper() if len(m[1]) <= 3 else m[1]}'")
    m = re.search(r"автор\w* ([а-яa-z]{3,20})\b", norm)
    if m and m[1] not in ("каждого", "книг", "книги", "который", "которого", "которых", "у", "с"):
        add_where(f"author = '{m[1].capitalize()}'")
    m = re.search(r"\bиз ([а-я]{4,})\b", norm)
    city_col = _resolve(st, ["city"])
    if m and city_col and m[1] not in ("таблицы", "таблиц", "отдела", "базы", "этого", "них") and not re.match(r"(?:как|котор|сколь|чей|чьих|одн|разн|всех)", m[1]):
        add_where(f"city = '{_city(m[1])}'")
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

    # Three tables (movies -> sessions -> tickets): reach the grandchild when it is named or holds the number.
    sch = st.get("schema", {})
    st.pop("join2", None)
    # «Пользователи из Алматы с количеством постов»: one row per lead noun.
    if re.search(r"с (?:количеством|числом|кол-вом) ", norm) and sch:
        nm_ = _name_col(st, table)
        if nm_:
            st["group"], st["agg"], st["col"] = nm_, "COUNT", "*"
            st.pop("order", None), st.pop("limit", None), st.pop("having", None)
    if len(sch) >= 3 and (st.get("agg") or st.get("group")):
        mentioned = {_table_for(st, w) for w in re.findall(r"[а-я]{4,}", norm)} - {None}
        if not st.get("join"):
            st["join"] = next((t for t in sch if t != table and f"{_singular(table)}_id" in sch[t]), None)
        j = st.get("join")
        if j:
            for t3 in sch:
                if t3 in (table, j) or f"{_singular(j)}_id" not in sch[t3]:
                    continue
                num3 = next((c for c in sch[t3] if c in NUMERIC), None)
                need_num = st.get("agg") in ("SUM", "AVG") and (st.get("col") in (None, "id", "*") or st.get("col") not in sch[table] + sch[j])
                if t3 in mentioned or (need_num and num3):
                    st["join2"] = t3
                    if need_num and num3:
                        st["col"] = num3
                    break
    elif st.get("join2") and st["join2"] not in sch:
        st.pop("join2", None)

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
    join2 = st.get("join2") if join else None
    if join2:
        a3 = join2[0]
        if a3 in alias.values():
            a3 = join2[:2] if join2[:2] not in alias.values() else join2[:3]
        alias[join2] = a3

    def q(col):
        if " * " in col:
            return " * ".join(q(c) for c in col.split(" * "))
        if not join or col in ("*",) or col.startswith(("EXTRACT", "DISTINCT", "COUNT")) or "." in col:
            return col
        for t in (table, join) + ((join2,) if join2 else ()):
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
        if join2:
            sql += f" JOIN {join2} {alias[join2]} ON {alias[join2]}.{_singular(join)}_id = {alias[join]}.id"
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
