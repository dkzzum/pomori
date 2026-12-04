"""Технический отчёт оператора (МТС, Т2) по результатам панели: протоколы, заключение и фотоматериалы.

Шаблоны заказчиков (`Отчеты/Шаблоны/*.xlsx`) содержат EMF- и WDP-изображения, которые openpyxl при пересохранении
теряет. Поэтому ячейки правятся прямо в XML внутри архива, листы с фото добавляются туда же, а остальные записи
копируются побайтно. Заполняется только то, что следует из моделей; вертикальность, оттяжки, заземление, толщину ЛКП
и подписи заполняет инженер. Основа — ветки `docgen_update` и `hoplite/…` проекта DIPLOM/pomorcom.
"""
import io
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import date
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(ROOT, "Отчеты", "Шаблоны")
COMPANY = 'Общество с ограниченной ответственностью "ПоморКом", 163016, г. Архангельск, ул. Октябрьская, д.3, стр.7, каб.1'
PHOTO_MAX_SIDE = 1400
PHOTO_BOX = (330, 250)  # px на листе: 2 колонки × 3 ряда
PHOTOS_PER_SHEET = 6

# Формулировки — из заполненных примеров заказчиков (ветка hoplite проекта диплома).
BOLT_ACTIONS = {
    "missing_bolt": ("Отсутствие болтов во фланцевых соединениях", "Установить отсутствующие болты"),
    "missing_lock_nut": ("Отсутствие контргаек на болтах фланцевых соединений", "Установить контргайки"),
    "loose_bolt": ("Недотяжка болтовых соединений фланцев", "Выполнить затяжку болтовых соединений моментным ключом"),
    "insufficient_threads": ("Недостаточно витков резьбы болтов фланцевых соединений", "Заменить болты фланцевых соединений"),
    "bolt_corrosion": ("Коррозия болтов фланцевых соединений", "Зачистить и окрасить болтовые соединения"),
    "nut_corrosion": ("Коррозия гаек фланцевых соединений", "Зачистить и окрасить метизы фланцевых соединений"),
}
FASTENING = ("missing_bolt", "missing_lock_nut", "loose_bolt", "insufficient_threads")
CORROSION = ("bolt_corrosion", "nut_corrosion")
COATING_ACTION = ("Повреждение лакокрасочного покрытия АМС", "Восстановить ЛКП АМС")
CLEAN = "Дефекты отсутствуют"


@dataclass
class Template:
    key: str
    title: str
    filename: str
    fields: list  # (ключ, подпись, значение по умолчанию)
    bindings: dict  # {лист: {ячейка: ключ значения}}
    hide_sheets: tuple = ()  # листы шаблона с фото примера заказчика

    @property
    def path(self):
        return os.path.join(TEMPLATE_DIR, self.filename)


COMMON = [("bs", "Базовая станция (номер)", ""), ("address", "Адрес объекта", ""), ("tower_type", "Тип опоры", ""),
          ("tower_height", "Высота опоры, м", ""), ("work_date", "Дата проведения работ", date.today().strftime("%d.%m.%Y")),
          ("engineer", "Ведущий инженер", ""), ("installer", "Монтажник-высотник", "")]
TEMPLATES = {
    "mts": Template("mts", "МТС — технический отчёт по ревизии АМС", "МТС.xlsx",
                    [("customer", "Заказчик", 'ПАО "МТС"'), ("object_type", "Тип объекта", "")] + COMMON,
                    {"Титул": {"A14": "bs", "C18": "customer", "C19": "tower_type", "E21": "address", "G27": "engineer"},
                     "Акт Рев1": {"C14": "object_type", "C15": "tower_height"},
                     "Акт Рев2": {"D14": "bolt_defects", "F14": "bolt_actions", "J14": "bolt_photos"},
                     "Акт Рев3": {"D7": "coating_defects", "F7": "coating_actions", "J7": "coating_photos"},
                     "Акт Рев4": {"D19": "work_date", "D25": "installer"},
                     "Заключение": {"A24": "conclusion_header", **{f"A{25 + i}": f"conclusion_{i + 1}" for i in range(10)}}},
                    hide_sheets=tuple(f"Фото{i}" for i in range(1, 9))),
    "t2": Template("t2", "Т2 — технический отчёт по ТО АМС", "Т2.xlsx",
                   [("customer", "Заказчик", 'ООО "Т2 Мобайл"')] + COMMON,
                   {"Титул": {"D21": "cipher", "D26": "customer", "D28": "address", "J38": "engineer"},
                    "Общ. св.": {"B6": "t2_name", "B8": "t2_tower_type", "B9": "t2_tower_height"},
                    "Прот. рев.": {"D8": "fastening_defects", "E8": "fastening_actions", "F8": "fastening_photos",
                                   "D42": "corrosion_defects", "E42": "corrosion_actions", "F42": "corrosion_photos"},
                    "Прот.рев.2": {"D17": "coating_defects", "E17": "coating_actions", "F17": "coating_photos"},
                    "Прот.рев.4": {"B38": "t2_survey_date"},
                    "Заключение": {**{f"B{19 + i}": f"t2_conclusion_{i + 1}" for i in range(4)}, "B48": "t2_date"},
                    "Кр. недостатки": {"B7": "critical_1", "B8": "critical_2", "B10": "critical_none"}}),
}


# ---------------------------------------------------------------- выводы из результатов панели

def units(results):
    """Осмотренные соединения: на фото — каждое, в видео — каждое уникальное (по номеру слежения), с лучшим кадром."""
    best = {}
    for r in results:
        for c in r.connections:
            key = (r.name, c.index) if c.track is None else (r.source, c.track)
            if key not in best or c.score > best[key][1].score:
                best[key] = (r, c)
    return list(best.values())


def defects_of(c):
    if c.missing:
        return ["missing_bolt"]
    return [h for h in BOLT_ACTIONS if c.flags.get(h)]


@dataclass
class Photo:
    image: bytes
    caption: str


def _jpeg(img):
    img = img.convert("RGB")
    img.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def collect(results):
    """Фото в порядке примеров заказчика (общий вид → соединения → ЛКП) и номера фото по каждому дефекту."""
    photos, refs = [], {}

    def add(img, caption, keys=()):
        photos.append(Photo(_jpeg(img), caption.format(n=len(photos) + 1)))
        for k in keys:
            refs.setdefault(k, []).append(len(photos))

    shown = [r for r in results if r.time is None or any(c.defective for c in r.connections) or (r.coating_pct or 0) > 0]
    for r in shown:
        add(Image.open(io.BytesIO(r.preview)), "01.Общий вид АМС. Фото{n:03d}" + (f" ({r.source}, {r.time:.1f} с)" if r.time is not None else ""))
    for r, c in units(results):
        d = defects_of(c)
        if not d:
            continue
        img = Image.open(io.BytesIO(r.frame)).convert("RGB")
        k = img.width / r.width
        x0, y0, x1, y1 = (v * k for v in c.box)
        pad = max(x1 - x0, y1 - y0) * 1.5
        crop = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
        draw = ImageDraw.Draw(crop)
        bx0, by0 = x0 - max(0, x0 - pad), y0 - max(0, y0 - pad)
        draw.rectangle((bx0, by0, bx0 + x1 - x0, by0 + y1 - y0), outline=(255, 170, 0) if c.missing else (255, 56, 56), width=max(3, crop.width // 150))
        add(crop, "02.Болтовые соединения. Фото{n:03d} — " + c.verdict, d)
    for r in results:
        if (r.coating_pct or 0) > 0:
            add(Image.open(io.BytesIO(r.preview)), f"03.Повреждения ЛКП. Фото{{n:03d}} — {r.coating_pct:.1f} % кадра, очагов {r.coating_blobs}", ["coating"])
    return photos, refs


def fmt_refs(numbers):
    """«Фото 003, 005-007» — как в примерах заказчика."""
    numbers = sorted(set(numbers))
    if not numbers:
        return ""
    groups, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:]:
        if n != prev + 1:
            groups.append((start, prev))
            start = n
        prev = n
    groups.append((start, prev))
    return "Фото " + ", ".join(f"{a:03d}" if a == b else f"{a:03d}-{b:03d}" for a, b in groups)


def findings(results, refs, coating_enabled):
    """Строки «выявлено / мероприятие / фото» для предпросмотра и для протоколов."""
    connections = units(results)
    counts = {}
    for _, c in connections:
        for d in defects_of(c):
            counts[d] = counts.get(d, 0) + 1
    total = sum(not c.missing for _, c in connections)
    rows = [{"раздел": "Болтовые соединения", "дефект": d, "выявлено": f"{BOLT_ACTIONS[d][0]} — {counts[d]} из {total} осмотренных соединений",
             "мероприятие": BOLT_ACTIONS[d][1], "фото": fmt_refs(refs.get(d, []))} for d in BOLT_ACTIONS if counts.get(d)]
    coated = [r for r in results if (r.coating_pct or 0) > 0]
    if coating_enabled and coated:
        blobs = sum(r.coating_blobs or 0 for r in coated)
        share = sum(r.coating_pct or 0 for r in results) / max(1, len(results))
        rows.append({"раздел": "Лакокрасочное покрытие", "дефект": "coating", "выявлено": f"{COATING_ACTION[0]} — {blobs} очагов на {len(coated)} кадрах, "
                     f"в среднем {share:.1f} % площади кадра", "мероприятие": COATING_ACTION[1], "фото": fmt_refs(refs.get("coating", []))})
    return rows, total


def build_values(template, header, results, coating_enabled):
    photos, refs = collect(results)
    rows, total = findings(results, refs, coating_enabled)
    v = {k: str(header.get(k, d) or "").strip() for k, _, d in template.fields}
    v["cipher"] = f"Шифр: AR-BS№{v.get('bs', '')} - {v.get('work_date', '')}"
    v["t2_name"] = f"1. Наименование АМС: AR-BS№{v.get('bs', '')}"
    v["t2_tower_type"] = "3. Тип АМС: " + v.get("tower_type", "")
    v["t2_tower_height"] = "4. Высота АМС: " + v.get("tower_height", "")
    v["t2_survey_date"] = "Дата проведения осмотра и ревизии: " + v.get("work_date", "")
    v["t2_date"] = "Дата:             " + v.get("work_date", "")

    def section(keys, name):
        sel = [r for r in rows if r["дефект"] in keys]
        v[f"{name}_defects"] = "; ".join(r["выявлено"] for r in sel) if sel else CLEAN
        v[f"{name}_actions"] = "; ".join(dict.fromkeys(r["мероприятие"] for r in sel))
        v[f"{name}_photos"] = fmt_refs([n for k in keys for n in refs.get(k, [])])

    section(BOLT_ACTIONS, "bolt")
    section(FASTENING, "fastening")
    section(CORROSION, "corrosion")
    section(("coating",), "coating")
    if not coating_enabled:
        for k in ("coating_defects", "coating_actions", "coating_photos"):
            v.pop(k)  # сегментация выключена — пункт ЛКП остаётся шаблонным
    actions = list(dict.fromkeys(r["мероприятие"] for r in rows))
    v["conclusion_header"] = "Провести РВР:" if actions else "РВР не требуются"
    for i in range(1, 11):
        v[f"conclusion_{i}"] = actions[i - 1] if i <= len(actions) else ""
    t2 = actions[:3] + (["; ".join(actions[3:])] if len(actions) > 3 else [])  # в шаблоне Т2 под перечень 4 строки
    for i in range(1, 5):
        v[f"t2_conclusion_{i}"] = f"{i}. {t2[i - 1]}" if i <= len(t2) else ""
    critical = [r["мероприятие"] for r in rows if r["дефект"] in ("missing_bolt", "loose_bolt")]
    v["critical_1"] = critical[0] if critical else ""
    v["critical_2"] = critical[1] if len(critical) > 1 else ""
    v["critical_none"] = "" if critical else "Критические недостатки отсутствуют"
    return v, rows, photos, total


# ---------------------------------------------------------------- запись в XLSX на уровне XML

CELL = '<c r="{ref}"(?: [^>]*?)?(?:/>|>.*?</c>)'


def _patch_cell(xml, ref, value):
    """Значение в ячейку как inlineStr с сохранением её стиля."""
    inline = f'<is><t xml:space="preserve">{escape(value)}</t></is>'
    m = re.search(CELL.format(ref=re.escape(ref)), xml, re.S)
    if m:
        s = re.search(r'\ss="(\d+)"', m.group(0))
        return xml[:m.start()] + f'<c r="{ref}"{f" s={chr(34)}{s.group(1)}{chr(34)}" if s else ""} t="inlineStr">{inline}</c>' + xml[m.end():]
    col, num = re.match(r"^([A-Z]+)(\d+)$", ref).groups()
    cell = f'<c r="{ref}" t="inlineStr">{inline}</c>'
    row = re.search(rf'<row r="{num}"(?: [^>]*?)?(?:/>|>.*?</row>)', xml, re.S)
    if row is None:
        raise KeyError(f"в листе нет строки {num} для ячейки {ref}")
    rx = row.group(0)
    if rx.endswith("/>"):
        new = rx[:-2] + ">" + cell + "</row>"
    else:
        prev = [c for c in re.findall(r'<c r="([A-Z]+)\d+"', rx) if (len(c), c) < (len(col), col)]
        if not prev:
            new = re.sub(r"^(<row[^>]*>)", lambda x: x.group(1) + cell, rx)
        else:
            a = re.search(CELL.format(ref=re.escape(prev[-1] + num)), rx, re.S)
            new = rx[:a.end()] + cell + rx[a.end():]
    return xml[:row.start()] + new + xml[row.end():]


def _sheet_paths(payload):
    wb = payload["xl/workbook.xml"].decode()
    rels = dict(re.findall(r'<Relationship Id="([^"]+)"[^>]*Target="([^"]+)"', payload["xl/_rels/workbook.xml.rels"].decode()))
    return {n: "xl/" + rels[r].lstrip("/").removeprefix("xl/") for n, r in re.findall(r'<sheet [^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', wb) if r in rels}


def _photo_sheet(page, number, images_rid):
    """XML листа «Фото N» и его рисунка: 2 колонки × 3 ряда, подпись под каждым фото."""
    cols = '<cols><col min="1" max="1" width="2" customWidth="1"/><col min="2" max="2" width="48" customWidth="1"/>' \
           '<col min="3" max="3" width="2" customWidth="1"/><col min="4" max="4" width="48" customWidth="1"/></cols>'
    rows = [f'<row r="1" ht="30" customHeight="1"><c r="B1" t="inlineStr"><is><t>{escape(COMPANY)}</t></is></c></row>']
    for i in range(3):
        rows.append(f'<row r="{2 + 2 * i}" ht="195" customHeight="1"/>')
        caps = "".join(f'<c r="{col}{3 + 2 * i}" t="inlineStr"><is><t xml:space="preserve">{escape(page[2 * i + j].caption)}</t></is></c>'
                       for j, col in enumerate("BD") if 2 * i + j < len(page))
        rows.append(f'<row r="{3 + 2 * i}" ht="30" customHeight="1">{caps}</row>')
    sheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
             'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
             '<sheetPr><pageSetUpPr fitToPage="1"/></sheetPr><sheetViews><sheetView showGridLines="0" workbookViewId="0"/></sheetViews>'
             f'<sheetFormatPr defaultRowHeight="15"/>{cols}<sheetData>{"".join(rows)}</sheetData>'
             '<mergeCells count="1"><mergeCell ref="B1:D1"/></mergeCells>'
             '<pageMargins left="0.4" right="0.4" top="0.5" bottom="0.5" header="0.2" footer="0.2"/>'
             '<pageSetup paperSize="9" orientation="portrait" fitToWidth="1" fitToHeight="1"/>'
             f'<headerFooter><oddFooter>&amp;RФотоматериалы, лист {number}</oddFooter></headerFooter>'
             '<drawing r:id="rId1"/></worksheet>')
    anchors = []
    for k, p in enumerate(page):
        w, h = Image.open(io.BytesIO(p.image)).size
        s = min(PHOTO_BOX[0] / w, PHOTO_BOX[1] / h)
        cx, cy = int(w * s * 9525), int(h * s * 9525)
        col, row = (1 if k % 2 == 0 else 3), 1 + 2 * (k // 2)
        anchors.append(
            f'<xdr:oneCellAnchor><xdr:from><xdr:col>{col}</xdr:col><xdr:colOff>19050</xdr:colOff><xdr:row>{row}</xdr:row><xdr:rowOff>19050</xdr:rowOff></xdr:from>'
            f'<xdr:ext cx="{cx}" cy="{cy}"/><xdr:pic><xdr:nvPicPr><xdr:cNvPr id="{k + 2}" name="Фото {k + 1}"/><xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr></xdr:nvPicPr>'
            f'<xdr:blipFill><a:blip r:embed="{images_rid[k]}"/><a:stretch><a:fillRect/></a:stretch></xdr:blipFill>'
            f'<xdr:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></xdr:spPr></xdr:pic><xdr:clientData/></xdr:oneCellAnchor>')
    drawing = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
               'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
               'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">' + "".join(anchors) + '</xdr:wsDr>')
    return sheet, drawing


def _add_photo_sheets(payload, photos):
    REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    ct = payload["[Content_Types].xml"].decode()
    if 'Extension="jpeg"' not in ct:
        ct = ct.replace("<Default ", '<Default Extension="jpeg" ContentType="image/jpeg"/><Default ', 1)
    wb = payload["xl/workbook.xml"].decode()
    rels = payload["xl/_rels/workbook.xml.rels"].decode()
    sheet_id = max(int(x) for x in re.findall(r'sheetId="(\d+)"', wb)) + 1
    def free(prefix, ext):
        n = 1
        while f"{prefix}{n}{ext}" in payload:
            n += 1
        return n
    for p, start in enumerate(range(0, len(photos), PHOTOS_PER_SHEET), 1):
        page = photos[start:start + PHOTOS_PER_SHEET]
        sn, dn = free("xl/worksheets/sheet", ".xml"), free("xl/drawings/drawing", ".xml")
        media = []
        for ph in page:
            m = free("xl/media/report_photo", ".jpeg")
            payload[f"xl/media/report_photo{m}.jpeg"] = ph.image
            media.append(m)
        rids = [f"rId{i + 1}" for i in range(len(page))]
        sheet, drawing = _photo_sheet(page, p, rids)
        payload[f"xl/worksheets/sheet{sn}.xml"] = sheet.encode()
        payload[f"xl/worksheets/_rels/sheet{sn}.xml.rels"] = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                                             f'<Relationship Id="rId1" Type="{REL}/drawing" Target="../drawings/drawing{dn}.xml"/></Relationships>').encode()
        payload[f"xl/drawings/drawing{dn}.xml"] = drawing.encode()
        payload[f"xl/drawings/_rels/drawing{dn}.xml.rels"] = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                                             + "".join(f'<Relationship Id="{r}" Type="{REL}/image" Target="../media/report_photo{m}.jpeg"/>' for r, m in zip(rids, media))
                                                             + "</Relationships>").encode()
        ct = ct.replace("</Types>", f'<Override PartName="/xl/worksheets/sheet{sn}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                                    f'<Override PartName="/xl/drawings/drawing{dn}.xml" ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/></Types>')
        rid = f"rIdReportPhoto{p}"
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="{REL}/worksheet" Target="worksheets/sheet{sn}.xml"/></Relationships>')
        wb = wb.replace("</sheets>", f'<sheet name="Фотоматериалы {p}" sheetId="{sheet_id}" r:id="{rid}"/></sheets>')
        sheet_id += 1
    payload["[Content_Types].xml"], payload["xl/workbook.xml"], payload["xl/_rels/workbook.xml.rels"] = ct.encode(), wb.encode(), rels.encode()


def render(template, values, photos):
    """Заполненный XLSX: ячейки и листы с фото добавляются в XML, остальной архив копируется без изменений."""
    with zipfile.ZipFile(template.path) as src:
        entries = src.infolist()
        payload = {e.filename: src.read(e.filename) for e in entries}
    sheets = _sheet_paths(payload)
    for name, cells in template.bindings.items():
        path = sheets.get(name)
        if path not in payload:
            continue
        xml = payload[path].decode("utf-8")
        for ref, key in cells.items():
            if key in values:
                xml = _patch_cell(xml, ref, values[key])
        payload[path] = xml.encode("utf-8")
    wb = payload["xl/workbook.xml"].decode()
    for name in template.hide_sheets:  # фото примера заказчика в шаблоне МТС — скрываем, наши фото на новых листах
        wb = re.sub(rf'(<sheet [^>]*?name="{re.escape(name)}")(?![^>]*state=)', r'\1 state="hidden"', wb)
    payload["xl/workbook.xml"] = wb.encode()
    if photos:
        _add_photo_sheets(payload, photos)
    names = [e.filename for e in entries] + [n for n in payload if n not in {e.filename for e in entries}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for n in names:
            out.writestr(n, payload[n])
    return buf.getvalue()


def generate(template_key, header, results, coating_enabled):
    """Возвращает (xlsx bytes, строки предпросмотра, число фото, имя файла)."""
    t = TEMPLATES[template_key]
    values, rows, photos, _ = build_values(t, header, results, coating_enabled)
    name = re.sub(r'[\\/:*?"<>|]+', "_", f"Отчет_{t.filename[:-5]}_AR-BS№{values.get('bs') or '000000'} - {values.get('work_date', '')}") + ".xlsx"
    return render(t, values, photos), rows, len(photos), name
