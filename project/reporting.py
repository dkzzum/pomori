"""Генерация отчётов операторов по результатам каскада.

Шаблоны заказчиков (`Отчеты/Шаблоны/*.xlsx`) содержат EMF- и WDP-изображения,
которые openpyxl при пересохранении теряет. Поэтому ячейки правятся прямо в
XML внутри архива, а остальные записи копируются побайтно.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from config import (
    BINARY_DEFECTS,
    DEFECT_LABELS_RU,
    REPORT_TEMPLATE_DIR,
)
from inference import FrameResult

CELL_PATTERN = '<c r="{ref}"(?: [^>]*?)?(?:/>|>.*?</c>)'
CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")


@dataclass
class ReportField:
    """Поле шапки отчёта, которое заполняет оператор."""

    key: str
    label: str
    default: str = ""


@dataclass
class Finding:
    """Строка протокола ревизии, выведенная из результатов моделей."""

    row_label: str
    defect: str
    count: int
    detail: str
    action: str


@dataclass
class Template:
    """Описание шаблона одного оператора."""

    key: str
    title: str
    filename: str
    fields: list[ReportField]
    # Куда писать вычисленные значения: {лист: {ячейка: ключ значения}}
    bindings: dict[str, dict[str, str]] = field(default_factory=dict)
    # Тексты «дефектов нет» для строк, по которым каскад ничего не нашёл.
    clean_text: str = "Дефекты отсутствуют"

    @property
    def path(self) -> Path:
        return REPORT_TEMPLATE_DIR / self.filename

    @property
    def available(self) -> bool:
        return self.path.is_file()


# Формулировки протоколов взяты из заполненных примеров заказчиков:
# по каждому дефекту каскада — та строка акта, куда он относится.
BOLT_DEFECT_ACTIONS: dict[str, tuple[str, str]] = {
    "bolt_corrosion": ("Коррозия болтов фланцевых соединений",
                       "Зачистить и окрасить болтовые соединения"),
    "nut_corrosion": ("Коррозия гаек фланцевых соединений",
                      "Зачистить и окрасить метизы фланцевых соединений"),
    "insufficient_threads": ("Недостаточно витков резьбы болтов фланцевых соединений",
                             "Заменить болты фланцевых соединений"),
    "loose_bolt": ("Недотяжка болтовых соединений фланцев",
                   "Выполнить затяжку болтовых соединений моментным ключом"),
    "missing_lock_nut": ("Отсутствие контргаек на болтах фланцевых соединений",
                         "Установить контргайки"),
    "missing_bolt": ("Отсутствие болтов во фланцевых соединениях",
                     "Установить отсутствующие болты"),
}
COATING_ACTION = ("Повреждение лакокрасочного покрытия АМС",
                  "Восстановить ЛКП АМС")

COMMON_FIELDS = [
    ReportField("bs", "Базовая станция"),
    ReportField("address", "Адрес объекта"),
    ReportField("tower_type", "Тип опоры"),
    ReportField("tower_height", "Высота опоры, м"),
    ReportField("work_date", "Дата проведения работ",
                default=date.today().strftime("%d.%m.%Y")),
    ReportField("engineer", "Ведущий инженер"),
    ReportField("installer", "Монтажник-высотник"),
]

TEMPLATES: dict[str, Template] = {
    "mts": Template(
        key="mts",
        title="МТС — технический отчёт по ревизии АМС",
        filename="МТС.xlsx",
        fields=[ReportField("customer", "Заказчик", default='ПАО "МТС"'),
                ReportField("object_type", "Тип объекта")] + COMMON_FIELDS,
        bindings={
            "Титул": {"A14": "bs", "C18": "customer", "C19": "tower_type",
                      "E21": "address", "G27": "engineer"},
            "Акт Рев1": {"C14": "object_type", "C15": "tower_height"},
            # Строка 10 акта — фланцевые соединения, 11 — маркировка метизов.
            "Акт Рев2": {"D14": "bolt_defects", "F14": "bolt_actions",
                         "J14": "bolt_note"},
            # Строка 16 акта — лакокрасочное покрытие.
            "Акт Рев3": {"D7": "coating_defects", "F7": "coating_actions",
                         "J7": "coating_note"},
            "Акт Рев4": {"D19": "work_date", "D25": "installer"},
            # Список РВР в шаблоне занимает A25:A34 и заполнен примером
            # заказчика — все строки перекрываются, лишние гасятся пустыми.
            "Заключение": {"A24": "conclusion_header",
                           **{f"A{25 + i}": f"conclusion_{i + 1}" for i in range(10)}},
        },
    ),
    "t2": Template(
        key="t2",
        title="Т2 — технический отчёт по ТО АМС",
        filename="Т2.xlsx",
        fields=[ReportField("customer", "Заказчик", default='ООО "Т2 Мобайл"'),
                ReportField("code", "Шифр отчёта")] + COMMON_FIELDS,
        bindings={
            "Титул": {"D21": "code", "D26": "customer", "D28": "address",
                      "J38": "engineer"},
            "Общ. св.": {"B8": "t2_tower_type", "B9": "t2_tower_height"},
            # Строка 1 протокола — соединения и крепления, 4 — степень коррозии.
            "Прот. рев.": {"D8": "bolt_defects", "E8": "bolt_actions",
                           "D42": "coating_defects", "E42": "coating_actions"},
            "Прот.рев.4": {"B38": "t2_survey_date"},
            # B19:B22 — нумерованный перечень мероприятий. Строки ниже
            # (геодезия, вертикальность) каскад не измеряет и не трогает.
            "Заключение": {**{f"B{19 + i}": f"t2_conclusion_{i + 1}" for i in range(4)},
                           "B48": "t2_date"},
            "Кр. недостатки": {"B7": "critical_1", "B8": "critical_2",
                               "B10": "critical_none"},
        },
    ),
}


def bolt_findings(results: Iterable[FrameResult]) -> list[Finding]:
    """Дефекты крепежа с числом соединений, а не срабатываний модели."""
    frames = list(results)
    counts: dict[str, int] = {}
    for frame in frames:
        for connection in frame.connections:
            if connection.is_missing_bolt:
                counts["missing_bolt"] = counts.get("missing_bolt", 0) + 1
                continue
            for defect, _ in connection.fired:
                counts[defect] = counts.get(defect, 0) + 1

    total = sum(len(frame.connections) for frame in frames)
    findings = []
    for defect in list(BINARY_DEFECTS) + ["missing_bolt"]:
        count = counts.get(defect, 0)
        if not count:
            continue
        text, action = BOLT_DEFECT_ACTIONS[defect]
        findings.append(Finding(
            row_label=DEFECT_LABELS_RU.get(defect, defect),
            defect=defect,
            count=count,
            detail=f"{text} — {count} из {total} осмотренных соединений",
            action=action,
        ))
    return findings


def coating_finding(results: Iterable[FrameResult]) -> Finding | None:
    """Повреждения ЛКП: число очагов и доля площади осмотренных кадров."""
    frames = [f for f in results]
    areas = sum(len(frame.coating) for frame in frames)
    if not areas:
        return None
    shares = [frame.coating_share for frame in frames]
    mean_share = sum(shares) / len(shares) if shares else 0.0
    text, action = COATING_ACTION
    return Finding(
        row_label="Лакокрасочное покрытие",
        defect="coating",
        count=areas,
        detail=(f"{text} — {areas} очагов, около "
                f"{mean_share * 100:.1f} % площади осмотренных кадров"),
        action=action,
    )


def build_values(template: Template, header: dict[str, str],
                 results: Iterable[FrameResult]) -> dict[str, str]:
    """Значения для подстановки: шапка оператора плюс выводы каскада."""
    frames = list(results)
    bolts = bolt_findings(frames)
    coating = coating_finding(frames)

    values: dict[str, str] = {key: str(value or "").strip()
                              for key, value in header.items()}
    values.setdefault("work_date", date.today().strftime("%d.%m.%Y"))
    values["t2_date"] = f"Дата:             {values.get('work_date', '')}"
    values["t2_survey_date"] = ("Дата проведения осмотра и ревизии: "
                                + values.get("work_date", ""))
    values["t2_tower_type"] = "3. Тип АМС: " + values.get("tower_type", "")
    values["t2_tower_height"] = "4. Высота АМС: " + values.get("tower_height", "")

    total = sum(len(frame.connections) for frame in frames)
    note = (f"Автоматическая дефектоскопия: {len(frames)} кадров, "
            f"{total} соединений")

    values["bolt_defects"] = ("; ".join(f.detail for f in bolts) if bolts
                              else template.clean_text)
    values["bolt_actions"] = "; ".join(dict.fromkeys(f.action for f in bolts))
    values["bolt_note"] = note

    values["coating_defects"] = coating.detail if coating else template.clean_text
    values["coating_actions"] = coating.action if coating else ""
    values["coating_note"] = note

    actions = list(dict.fromkeys(
        [f.action for f in bolts] + ([coating.action] if coating else [])))
    values["conclusion_header"] = "Провести РВР:" if actions else "РВР не требуются"
    # Перечень мероприятий в шаблонах заполнен примером заказчика, поэтому
    # перекрываются все его строки: лишние гасятся пустым значением.
    for position in range(1, 11):
        action = actions[position - 1] if position <= len(actions) else ""
        values[f"conclusion_{position}"] = action
        values[f"t2_conclusion_{position}"] = f"{position}.{action}" if action else ""

    critical = [f.action for f in bolts if f.defect in ("missing_bolt", "loose_bolt")]
    values["critical_1"] = critical[0] if critical else ""
    values["critical_2"] = critical[1] if len(critical) > 1 else ""
    values["critical_none"] = ("" if critical else "Критические недостатки отсутствуют")
    return values


def _escape(value: str) -> str:
    return (value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _patch_cell(xml: str, ref: str, value: str) -> str:
    """Ставит значение в ячейку как inlineStr, сохраняя её стиль."""
    inline = f'<is><t xml:space="preserve">{_escape(value)}</t></is>'
    existing = re.search(CELL_PATTERN.format(ref=re.escape(ref)), xml, re.S)
    if existing:
        style = re.search(r'\ss="(\d+)"', existing.group(0))
        style_attr = f' s="{style.group(1)}"' if style else ""
        replacement = f'<c r="{ref}"{style_attr} t="inlineStr">{inline}</c>'
        return xml[:existing.start()] + replacement + xml[existing.end():]

    column, row_number = CELL_REF_RE.match(ref).groups()
    cell = f'<c r="{ref}" t="inlineStr">{inline}</c>'
    row = re.search(rf'<row r="{row_number}"(?: [^>]*?)?(?:/>|>.*?</row>)', xml, re.S)
    if row is None:
        raise KeyError(f"в листе нет строки {row_number} для ячейки {ref}")
    row_xml = row.group(0)
    if row_xml.endswith("/>"):
        patched = row_xml[:-2] + ">" + cell + "</row>"
    else:
        # Excel требует ячейки в порядке столбцов — ищем последнюю меньшую.
        previous = None
        for found in re.findall(r'<c r="([A-Z]+)\d+"', row_xml):
            if (len(found), found) < (len(column), column):
                previous = found
        if previous is None:
            patched = re.sub(r"^(<row[^>]*>)", lambda m: m.group(1) + cell, row_xml)
        else:
            anchor = re.search(
                CELL_PATTERN.format(ref=re.escape(previous + row_number)), row_xml, re.S)
            patched = row_xml[:anchor.end()] + cell + row_xml[anchor.end():]
    return xml[:row.start()] + patched + xml[row.end():]


def _sheet_files(archive: zipfile.ZipFile) -> dict[str, str]:
    """Соответствие «имя листа → путь к XML» через workbook.xml и его rels."""
    workbook = archive.read("xl/workbook.xml").decode("utf-8")
    rels = archive.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    targets = dict(re.findall(r'<Relationship Id="([^"]+)"[^>]*Target="([^"]+)"', rels))
    mapping = {}
    for match in re.finditer(r'<sheet [^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', workbook):
        name, rel_id = match.groups()
        target = targets.get(rel_id, "")
        if target:
            mapping[name] = "xl/" + target.lstrip("/")
    return mapping


def render(template: Template, values: dict[str, str]) -> bytes:
    """Заполненный XLSX: ячейки правятся в XML, остальной архив копируется."""
    if not template.available:
        raise FileNotFoundError(f"Шаблон не найден: {template.path}")

    with zipfile.ZipFile(template.path) as source:
        entries = source.infolist()
        payload = {entry.filename: source.read(entry.filename) for entry in entries}
        sheets = _sheet_files(source)

    for sheet_name, cells in template.bindings.items():
        path = sheets.get(sheet_name)
        if path is None or path not in payload:
            continue
        xml = payload[path].decode("utf-8")
        for ref, value_key in cells.items():
            if value_key not in values:
                continue
            xml = _patch_cell(xml, ref, values[value_key])
        payload[path] = xml.encode("utf-8")

    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        for entry in entries:
            out.writestr(entry, payload[entry.filename])
    return buffer.getvalue()


def summary_rows(results: Iterable[FrameResult]) -> list[dict[str, Any]]:
    """Что именно попадёт в отчёт — для предпросмотра перед выгрузкой."""
    frames = list(results)
    rows = []
    for finding in bolt_findings(frames):
        rows.append({"раздел": "Болтовые соединения",
                     "выявлено": finding.detail,
                     "мероприятие": finding.action})
    coating = coating_finding(frames)
    if coating:
        rows.append({"раздел": "Лакокрасочное покрытие",
                     "выявлено": coating.detail,
                     "мероприятие": coating.action})
    if not rows:
        rows.append({"раздел": "—", "выявлено": "Дефекты не выявлены",
                     "мероприятие": ""})
    return rows
