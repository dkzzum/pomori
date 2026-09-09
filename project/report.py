"""Генерация технического отчёта по шаблону Отчеты/Шаблоны/Т2.xlsx.

Заполняются только листы, которые закрывает автоматизированный анализ:
Титул, Общ. св. (наименование), Протоколы ревизии 1-4 (пункты 1, 4, 6),
Кр. недостатки, Заключение, плюс фотоматериалы в конце отчёта. Остальные
листы переносятся из шаблона без изменений. Подписи и печати не генерируются —
отчёт подписывается в бумажной версии.

Итог — заполненный .xlsx и его PDF-экспорт (LibreOffice, при отсутствии —
Excel через COM). Пример итогового вида: Отчеты/Примеры/AR980040.pdf.
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable

import openpyxl
from openpyxl.drawing.image import Image as XlsxImage
from openpyxl.drawing.spreadsheet_drawing import (
    AnchorMarker,
    OneCellAnchor,
    TwoCellAnchor,
)
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.styles import Alignment, Font
from openpyxl.utils.units import pixels_to_EMU
from PIL import Image, ImageDraw

from config import BINARY_DEFECTS, DEFECT_LABELS_RU
from inference import (
    CoatingArea,
    FrameResult,
    annotate,
    COLOR_DEFECT,
    COLOR_MISSING_BOLT,
    COLOR_NORMAL,
)

warnings.filterwarnings("ignore", module="openpyxl")

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "Отчеты" / "Шаблоны" / "Т2.xlsx"
REPORTS_DIR = ROOT / "outputs" / "reports"

COMPANY_HEADER = ('Общество с ограниченной ответственностью "ПоморКом"\n'
                  "163016, г. Архангельск, ул. Октябрьская, д.3, стр.7, каб.1")

EMU_PER_PX = 9525
PHOTO_BOX = (450, 350)          # бокс фото на листе, px (для 6 фото на странице)
PHOTOS_PER_SHEET = 6            # по 6 фото на лист
PHOTO_COLUMN_WIDTH = 40         # ширина колонки с фото, единицы Excel
OVERVIEW_MAX_SIDE = 1200        # даунскейл кадра перед вставкой

# Пункты протокола ревизии, закрываемые анализом: (лист, ячейка дефекта,
# ячейка метода исправления, ячейка фото). Остальные пункты остаются шаблонными.
ITEM_FASTENING = ("Прот. рев.", "D8", "E8", "F8")      # №1 соединения и крепления
ITEM_CORROSION = ("Прот. рев.", "D42", "E42", "F42")   # №4 коррозия м/к
ITEM_COATING = ("Прот.рев.2", "D17", "E17", "F17")     # №6 сигнальная окраска/ЛКП

FASTENING_LABELS = {
    "missing_bolt": "отсутствие болта",
    "missing_lock_nut": "отсутствие контргайки",
    "insufficient_threads": "недостаточно витков резьбы",
    "loose_bolt": "незатянутый болт",
}
FASTENING_REMEDIES = {
    "missing_bolt": "установить болты",
    "missing_lock_nut": "установить контргайки",
    "insufficient_threads": "заменить болты",
    "loose_bolt": "выполнить контрольную затяжку",
}
CORROSION_LABELS = {
    "bolt_corrosion": "коррозия болтов",
    "nut_corrosion": "коррозия гаек",
}
RECOMMENDATIONS = {
    "missing_bolt": "Установить отсутствующие болты.",
    "missing_lock_nut": "Установить контргайки болтовых соединений.",
    "insufficient_threads": "Заменить болты с недостаточным числом витков резьбы.",
    "loose_bolt": "Выполнить контрольную затяжку болтовых соединений.",
    "bolt_corrosion": "Выполнить зачистку и восстановление защитного покрытия болтов.",
    "nut_corrosion": "Выполнить зачистку и восстановление защитного покрытия гаек.",
    "coating": "Восстановить лакокрасочное покрытие металлоконструкций АМС.",
}
# Порядок рекомендаций в Заключении
REC_ORDER = ["missing_bolt", "missing_lock_nut", "insufficient_threads", "loose_bolt",
             "bolt_corrosion", "nut_corrosion", "coating"]


@dataclass
class ReportMeta:
    """Реквизиты отчёта, вводятся в интерфейсе."""
    object_number: str = "000000"
    report_date: str = field(default_factory=lambda: date.today().strftime("%d.%m.%Y"))
    customer: str = ""
    address: str = ""
    manager: str = ""

    @property
    def cipher(self) -> str:
        return f"AR-BS№{self.object_number.strip()} - {self.report_date.strip()}"

    @property
    def file_stem(self) -> str:
        return "Отчет_" + re.sub(r'[\\/:*?"<>|]+', "_", self.cipher)


@dataclass
class PhotoSlot:
    """Одно фото в фотоматериалах: изображение и подпись под ним."""
    image: Image.Image
    caption: str


@dataclass
class ReportOutcome:
    xlsx: Path
    pdf: Path | None
    photo_count: int
    warnings: list[str]


# --------------------------------------------------------------------------
# Сбор данных анализа
# --------------------------------------------------------------------------

def collect_findings(results: Iterable[FrameResult]) -> dict:
    """Счётчики дефектов по кадрам-изображениям (кадры видео не учитываются)."""
    frames = [r for r in results if r.frame_number is None]
    counts = {defect: 0 for defect in BINARY_DEFECTS}
    missing_bolt = 0
    connections = 0
    coating_areas = 0
    for frame in frames:
        connections += len(frame.connections)
        coating_areas += len(frame.coating)
        for connection in frame.connections:
            if connection.is_missing_bolt:
                missing_bolt += 1
            else:
                for defect, _ in connection.fired:
                    counts[defect] += 1
    share = sum(f.coating_share for f in frames) / len(frames) if frames else 0.0
    return {
        "frames": frames,
        "counts": counts,
        "missing_bolt": missing_bolt,
        "connections": connections,
        "coating_areas": coating_areas,
        "coating_share": share,
        "any_defects": missing_bolt > 0 or coating_areas > 0 or any(counts.values()),
    }


def collect_photos(frames: list[FrameResult]) -> tuple[list[PhotoSlot], dict[str, list[int]]]:
    """Фотоматериалы в порядке примера: общий вид → соединения → ЛКП.

    Возвращает слоты фото и номера фото по каждому дефекту для ссылок в актах.
    """
    photos: list[PhotoSlot] = []
    defect_photos: dict[str, list[int]] = {}

    def next_number(defects: list[str]) -> int:
        number = len(photos) + 1
        for defect in defects:
            defect_photos.setdefault(defect, []).append(number)
        return number

    for frame in frames:
        canvas = annotate(frame)
        photos.append(PhotoSlot(_downscale(canvas, OVERVIEW_MAX_SIDE),
                                f"01.Общий вид АМС. Фото{next_number([]):03d}"))

    for frame in frames:
        for connection in frame.connections:
            defects = [d for d, _ in connection.fired]
            if connection.is_missing_bolt:
                defects.append("missing_bolt")
            # Пропускаем соединения без дефектов
            if not defects:
                continue
            number = next_number(defects)
            caption = f"02.Болтовые соединения. Фото{number:03d}"
            if connection.verdict != "normal":
                caption += f" — {connection.verdict_ru}"
            # Показываем оригинальную фотографию с выделенным дефектом
            photo_with_defect = _annotate_single_connection(frame.image, connection)
            photos.append(PhotoSlot(photo_with_defect, caption))

    for frame in frames:
        if not frame.coating:
            continue
        canvas = annotate(frame, show_connections=False)
        for area in frame.coating:
            number = next_number(["coating"])
            photos.append(PhotoSlot(
                _crop_area(canvas, area),
                f"03.Повреждения ЛКП. Фото{number:03d} — "
                f"очаг #{area.index} ({area.area_share * 100:.1f} % кадра)"))

    return photos, defect_photos


def _downscale(image: Image.Image, max_side: int) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, round(image.size[0] * scale)),
                         max(1, round(image.size[1] * scale))))


def _crop_area(canvas: Image.Image, area: CoatingArea) -> Image.Image:
    """Кроп очага ЛКП с запасом, чтобы был виден контекст места."""
    x1, y1, x2, y2 = area.box
    pad_x, pad_y = int((x2 - x1) * 0.15) + 8, int((y2 - y1) * 0.15) + 8
    box = (max(0, x1 - pad_x), max(0, y1 - pad_y),
           min(canvas.size[0], x2 + pad_x), min(canvas.size[1], y2 + pad_y))
    return canvas.crop(box)


def _annotate_single_connection(image: Image.Image, connection: Connection) -> Image.Image:
    """Создаёт копию изображения с выделением одного соединения."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = connection.box

    # Цвет рамки в зависимости от вердикта
    if connection.is_missing_bolt:
        color = COLOR_MISSING_BOLT
    elif connection.fired:
        color = COLOR_DEFECT
    else:
        color = COLOR_NORMAL

    # Рисуем толстую рамку вокруг дефекта
    thickness = 5
    for i in range(thickness):
        draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color, width=2)

    return _downscale(canvas, OVERVIEW_MAX_SIDE)


# --------------------------------------------------------------------------
# Тексты актов и заключения
# --------------------------------------------------------------------------

def fmt_photo_refs(numbers: list[int]) -> str:
    """«Фото 003, 005-007» — сжатие подряд идущих номеров как в примерах."""
    if not numbers:
        return ""
    numbers = sorted(set(numbers))
    groups, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:]:
        if n == prev + 1:
            prev = n
            continue
        groups.append((start, prev))
        start = prev = n
    groups.append((start, prev))
    parts = [f"{a:03d}" if a == b else f"{a:03d}-{b:03d}" for a, b in groups]
    return "Фото " + ", ".join(parts)


def _fastening_parts(findings: dict) -> list[str]:
    counts: dict = findings["counts"]
    parts = [f"{FASTENING_LABELS[d]} — {counts[d]} соед."
             for d in ("missing_lock_nut", "insufficient_threads", "loose_bolt")
             if counts[d]]
    if findings["missing_bolt"]:
        parts.append(f"{FASTENING_LABELS['missing_bolt']} — "
                     f"{findings['missing_bolt']} соед.")
    return parts


def _fill_sheets(wb, meta: ReportMeta, findings: dict,
                 defect_photos: dict[str, list[int]],
                 bolts_enabled: bool, coating_enabled: bool) -> None:
    counts: dict = findings["counts"]
    titul = wb["Титул"]
    titul["D21"] = f"Шифр: {meta.cipher}"
    titul["D26"] = meta.customer
    titul["D28"] = meta.address
    titul["J38"] = meta.manager
    wb["Общ. св."]["B6"] = f"1. Наименование АМС: {meta.cipher}"

    # --- пункт 1: соединения и крепления (крепёж, затяжка, контргайки) ---
    sheet = wb[ITEM_FASTENING[0]]
    parts = _fastening_parts(findings) if bolts_enabled else []
    if parts:
        defect_list = ", ".join(FASTENING_LABELS[d] for d in FASTENING_LABELS
                                if counts.get(d) or (d == "missing_bolt" and findings["missing_bolt"]))
        sheet[ITEM_FASTENING[1]] = f"Дефекты болтовых соединений: {defect_list}."
        remedies = [FASTENING_REMEDIES[d] for d in FASTENING_LABELS
                    if counts.get(d) or (d == "missing_bolt" and findings["missing_bolt"])]
        sheet[ITEM_FASTENING[2]] = "; ".join(r.capitalize() for r in remedies) + "."
        refs = [n for d in FASTENING_LABELS for n in defect_photos.get(d, [])]
        sheet[ITEM_FASTENING[3]] = fmt_photo_refs(refs)
    elif bolts_enabled and not findings["connections"]:
        sheet[ITEM_FASTENING[1]] = ("Болтовые соединения в кадрах не обнаружены "
                                    "(проверка по фотофиксации).")
    # при соединениях без дефектов остаётся шаблонное «В исправном состоянии»

    # --- пункт 4: коррозия болтов и гаек ---
    if bolts_enabled:
        corrosion = [CORROSION_LABELS[d] for d in CORROSION_LABELS if counts[d]]
        if corrosion:
            sheet = wb[ITEM_CORROSION[0]]
            sheet[ITEM_CORROSION[1]] = "Коррозия элементов болтовых соединений."
            sheet[ITEM_CORROSION[2]] = "Выполнить зачистку и восстановление защитного покрытия."
            refs = [n for d in CORROSION_LABELS for n in defect_photos.get(d, [])]
            sheet[ITEM_CORROSION[3]] = fmt_photo_refs(refs)

    # --- пункт 6: ЛКП (сегментация) ---
    if coating_enabled:
        sheet = wb[ITEM_COATING[0]]
        if findings["coating_areas"] > 0:
            sheet[ITEM_COATING[1]] = "Повреждения лакокрасочного покрытия металлоконструкций."
            sheet[ITEM_COATING[2]] = "Восстановить лакокрасочное покрытие."
            sheet[ITEM_COATING[3]] = fmt_photo_refs(defect_photos.get("coating", []))
        else:
            sheet[ITEM_COATING[1]] = "Нарушения лакокрасочного покрытия не выявлены"

    # --- дата ревизии ---
    wb["Прот.рев.4"]["B38"] = f"Дата проведения осмотра и ревизии: {meta.report_date}"

    # --- критические недостатки: анализом не выявляются, перечисление очищается ---
    crit = wb["Кр. недостатки"]
    crit["B7"] = None
    crit["B8"] = None
    crit["B10"] = "Критические недостатки отсутствуют"

    # --- заключение ---
    concl = wb["Заключение"]
    if findings["any_defects"]:
        concl["B6"] = ("В ходе ревизии и осмотра АМС выявлены недостатки, подлежащие "
                       "устранению при проведении работ по техническому обслуживанию. "
                       "Перечень недостатков приведён в протоколе ревизии и осмотра АМС "
                       "(листы 8-11) и фотоматериалах.")
        concl["B15"] = ("Состояние данного АМС оценивается как работоспособное "
                        "при условии выполнения Рекомендаций по бесперебойной работе АМС:")
    _write_recommendations(concl, findings, bolts_enabled, coating_enabled)
    concl["B48"] = f"Дата:             {meta.report_date}"


def _write_recommendations(concl, findings: dict,
                           bolts_enabled: bool, coating_enabled: bool) -> None:
    counts: dict = findings["counts"]
    # Разбираем объединения, в которых шаблон держал пункты 2 и 5-7,
    # иначе запись в B24 упрётся в MergedCell.
    for rng in list(concl.merged_cells.ranges):
        if str(rng) in {"B20:K20", "B23:K24"}:
            concl.unmerge_cells(str(rng))
    for row in range(19, 35):
        concl[f"B{row}"] = None

    lines = []
    for defect in REC_ORDER:
        if defect == "coating" and not coating_enabled:
            continue
        if defect != "coating" and not bolts_enabled:
            continue
        n = (findings["missing_bolt"] if defect == "missing_bolt"
             else findings["coating_areas"] if defect == "coating"
             else counts.get(defect, 0))
        if n:
            lines.append(RECOMMENDATIONS[defect])
    lines.append("Выполнять ежегодный осмотр и контроль болтовых соединений АМС.")
    lines.append("Проводить техническое обслуживание в соответствии с требованиями "
                 "инструкций и проекта.")
    for position, text in enumerate(lines):
        concl[f"B{19 + position}"] = f"{position + 1}. {text}"


# --------------------------------------------------------------------------
# Фотоматериалы
# --------------------------------------------------------------------------

def _add_photo_sheets(wb, photos: list[PhotoSlot], meta: ReportMeta) -> None:
    if not photos:
        return
    pages = [photos[i:i + PHOTOS_PER_SHEET]
             for i in range(0, len(photos), PHOTOS_PER_SHEET)]
    for page_index, page in enumerate(pages, start=1):
        sheet = wb.create_sheet(f"Фото{page_index}")
        _setup_photo_sheet(sheet)
        for slot_index, slot in enumerate(page):
            # Размещаем фото в сетке 3x2 (3 колонки, 2 ряда)
            col = (slot_index % 3) * 2 + 1  # колонки B, D, F (1, 3, 5)
            row = (slot_index // 3) * 4 + 3  # строки 3, 7 (для двух рядов)
            _place_photo(sheet, slot, col, row)
        sheet.print_area = "A1:H14"


def _setup_photo_sheet(sheet) -> None:
    sheet.sheet_view.showGridLines = False
    # Настройка ширины колонок для сетки 3x2
    for col, width in {"A": 2.5, "B": PHOTO_COLUMN_WIDTH, "C": 2.5,
                       "D": PHOTO_COLUMN_WIDTH, "E": 2.5,
                       "F": PHOTO_COLUMN_WIDTH, "G": 2.5}.items():
        sheet.column_dimensions[col].width = width
    header = sheet.cell(row=1, column=2, value=COMPANY_HEADER)
    header.font = Font(bold=True, size=11)
    header.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.merge_cells("B1:F2")
    # Настройка высоты строк для 6 фото (2 ряда по 3)
    sheet.row_dimensions[1].height = 20
    sheet.row_dimensions[2].height = 20
    # Первый ряд фото
    sheet.row_dimensions[3].height = 10  # отступ
    sheet.row_dimensions[4].height = 300  # фото
    sheet.row_dimensions[5].height = 40   # подпись
    sheet.row_dimensions[6].height = 10   # отступ
    # Второй ряд фото
    sheet.row_dimensions[7].height = 10   # отступ
    sheet.row_dimensions[8].height = 300  # фото
    sheet.row_dimensions[9].height = 40   # подпись
    sheet.page_setup.orientation = "portrait"
    sheet.page_setup.paperSize = 9  # A4
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.sheet_properties.pageSetUpPr.fitToPage = True


def _place_photo(sheet, slot: PhotoSlot, col: int, row: int) -> None:
    buffer = io.BytesIO()
    slot.image.save(buffer, format="PNG")
    buffer.seek(0)
    image = XlsxImage(buffer)

    box_w, box_h = PHOTO_BOX
    scale = min(box_w / image.width, box_h / image.height, 1.0)
    image.width = max(1, round(image.width * scale))
    image.height = max(1, round(image.height * scale))
    # Центрируем в колонке: её ширина в пикселях ~ width*7+5
    cell_px = round(PHOTO_COLUMN_WIDTH * 7 + 5)
    col_off = max(0, (cell_px - image.width) // 2)
    image.anchor = OneCellAnchor(
        _from=AnchorMarker(col=col, colOff=pixels_to_EMU(col_off), row=row, rowOff=0),
        ext=XDRPositiveSize2D(cx=pixels_to_EMU(image.width),
                              cy=pixels_to_EMU(image.height)))
    sheet.add_image(image)

    # Подпись под фото (в следующей строке)
    caption = sheet.cell(row=row + 2, column=col + 1, value=slot.caption)
    caption.font = Font(size=9)
    caption.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)


# --------------------------------------------------------------------------
# Логотип, колонтитулы, поля
# --------------------------------------------------------------------------

def _restore_title_logo(wb, template_zip: zipfile.ZipFile) -> None:
    """EMF-логотип с Титула openpyxl не переносит: рендерим его PIL и возвращаем."""
    try:
        raw = template_zip.read("xl/media/image1.emf")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            logo = Image.open(io.BytesIO(raw))
            logo.load()
    except Exception:
        return
    buffer = io.BytesIO()
    logo.save(buffer, format="PNG")
    buffer.seek(0)
    image = XlsxImage(buffer)
    # Якорь из drawing1.xml шаблона: twoCellAnchor editAs=oneCell
    image.anchor = TwoCellAnchor(
        editAs="oneCell",
        _from=AnchorMarker(col=0, colOff=100635, row=0, rowOff=38100),
        to=AnchorMarker(col=10, colOff=552450, row=7, rowOff=114300),
    )
    wb["Титул"].add_image(image)


def _quote_dotted_sheet_refs(wb) -> None:
    """Формулы вида =Прот.Оттяж.!D6 Excel держит без кавычек, а LibreOffice
    при конвертации даёт по ним #ИМЯ? — имена листов с точкой квотируем."""
    pattern = re.compile(r"^=([^'!]+)!")

    def quote(match: re.Match) -> str:
        sheet = match.group(1)
        return f"='{sheet}'!" if "." in sheet else f"={sheet}!"

    for name in wb.sheetnames:
        for row in wb[name].iter_rows():
            for cell in row:
                value = cell.value
                if isinstance(value, str) and value.startswith("=") \
                        and "!" in value and "'" not in value:
                    cell.value = pattern.sub(quote, value)


def _setup_pages(wb, meta: ReportMeta) -> None:
    """Колонтитулы всех листов + нижнее поле (с нулевым LO футер не печатает)."""
    _quote_dotted_sheet_refs(wb)
    for name in wb.sheetnames:
        sheet = wb[name]
        sheet.page_margins.bottom = max(sheet.page_margins.bottom, 0.35)
        sheet.page_margins.footer = 0.25
        sheet.page_margins.header = 0.1
        footer = sheet.oddFooter
        footer.left.text = f"Шифр: {meta.cipher}"
        footer.left.size = 9
        footer.right.text = "Страница &P из &N"
        footer.right.size = 9
        sheet.HeaderFooter.differentOddEven = False
        sheet.HeaderFooter.differentFirst = False


# --------------------------------------------------------------------------
# Конвертация в PDF
# --------------------------------------------------------------------------

def _find_soffice() -> Path | None:
    for candidate in (
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
    ):
        if candidate.is_file():
            return candidate
    which = shutil.which("soffice")
    return Path(which) if which else None


def _convert_libreoffice(xlsx: Path, out_dir: Path) -> Path:
    soffice = _find_soffice()
    if soffice is None:
        raise FileNotFoundError("LibreOffice не найден")
    profile = Path(tempfile.gettempdir()) / "pomorcom_lo_profile"
    command = [
        str(soffice), "--headless", "--norestore", "--nolockcheck",
        f"-env:UserInstallation=file:///{profile.as_posix()}",
        "--convert-to", "pdf", "--outdir", str(out_dir), str(xlsx),
    ]
    done = subprocess.run(command, capture_output=True, timeout=600,
                          encoding="utf-8", errors="replace")
    pdf = out_dir / (xlsx.stem + ".pdf")
    if not pdf.is_file():
        raise RuntimeError(f"LibreOffice не создал PDF: {(done.stderr or done.stdout).strip()[:400]}")
    return pdf


def _convert_excel_com(xlsx: Path, out_dir: Path) -> Path:
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise RuntimeError("pywin32 не установлен") from exc
    pythoncom.CoInitialize()
    excel = win32com.client.DispatchEx("Excel.Application")
    excel.Visible = False
    excel.DisplayAlerts = False
    try:
        book = excel.Workbooks.Open(str(xlsx.resolve()), UpdateLinks=0)
        try:
            pdf = out_dir / (xlsx.stem + ".pdf")
            book.ExportAsFixedFormat(0, str(pdf.resolve()))  # 0 = xlTypePDF
            return pdf
        finally:
            book.Close(SaveChanges=False)
    finally:
        excel.Quit()
        pythoncom.CoUninitialize()


def convert_to_pdf(xlsx: Path, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir else xlsx.parent
    try:
        return _convert_libreoffice(xlsx, out_dir)
    except Exception:
        return _convert_excel_com(xlsx, out_dir)


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------

def generate_report(results: Iterable[FrameResult], meta: ReportMeta,
                    out_dir: Path | str | None = None,
                    make_pdf: bool = True,
                    bolts_enabled: bool = True,
                    coating_enabled: bool = True) -> ReportOutcome:
    """Заполняет копию шаблона Т2 результатами анализа и возвращает пути.

    bolts_enabled/coating_enabled — состояния веток анализа в интерфейсе:
    по выключенной ветке тексты актов и рекомендации не пишутся.
    """
    out_dir = Path(out_dir) if out_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    findings = collect_findings(results)
    photos, defect_photos = collect_photos(findings["frames"])

    warnings_list = []
    if bolts_enabled and findings["frames"] and not findings["connections"] \
            and not findings["missing_bolt"]:
        warnings_list.append("Болтовые соединения на кадрах не найдены — "
                             "проверьте порог детектора.")
    if coating_enabled and findings["frames"] and not findings["coating_areas"]:
        warnings_list.append("Повреждения ЛКП не найдены.")

    with zipfile.ZipFile(TEMPLATE_PATH) as template_zip:
        wb = openpyxl.load_workbook(TEMPLATE_PATH)
        # Скрытые листы шаблона — недоделанная СОМ-часть с битыми внешними
        # ссылками ([1]…); LibreOffice печатает и скрытые листы, поэтому удаляем.
        for name in [n for n in wb.sheetnames if wb[n].sheet_state != "visible"]:
            del wb[name]
        _fill_sheets(wb, meta, findings, defect_photos, bolts_enabled, coating_enabled)
        _add_photo_sheets(wb, photos, meta)
        _restore_title_logo(wb, template_zip)
        _setup_pages(wb, meta)
        wb.calculation.fullCalcOnLoad = True  # пересчёт ссылок на Титул при открытии
        xlsx_path = out_dir / f"{meta.file_stem}.xlsx"
        wb.save(xlsx_path)

    pdf_path = None
    if make_pdf:
        try:
            pdf_path = convert_to_pdf(xlsx_path, out_dir)
        except Exception as exc:
            warnings_list.append(f"PDF не собран: {exc}")

    return ReportOutcome(xlsx=xlsx_path, pdf=pdf_path,
                         photo_count=len(photos), warnings=warnings_list)
