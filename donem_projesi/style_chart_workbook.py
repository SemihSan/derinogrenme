"""Set the embedded chart workbook's visible font and document its source."""
import io
import sys
from copy import copy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import openpyxl


def main():
    source, target = map(Path, sys.argv[1:])
    with ZipFile(source) as incoming, ZipFile(target, "w", ZIP_DEFLATED) as outgoing:
        for item in incoming.infolist():
            content = incoming.read(item)
            if "/charts/embeddings/" in item.filename and item.filename.endswith(".xlsx"):
                workbook = openpyxl.load_workbook(io.BytesIO(content))
                sheet = workbook.active
                sheet["E1"] = "Kaynak: results/metrics.json | history | log10(train_loss, val_loss)"
                for cell in (cell for row in sheet for cell in row if cell.value is not None):
                    font = copy(cell.font)
                    font.name = "Arial"
                    cell.font = font
                updated = io.BytesIO()
                workbook.save(updated)
                content = updated.getvalue()
            outgoing.writestr(item, content)


if __name__ == "__main__":
    main()
