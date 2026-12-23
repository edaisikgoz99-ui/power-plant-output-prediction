from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

url = "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip"
dest = Path("data/CCPP/Folds5x2_pp.xlsx")
dest.parent.mkdir(parents=True, exist_ok=True)
with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
    member = next(n for n in archive.namelist() if n.endswith("/Folds5x2_pp.xlsx"))
    dest.write_bytes(archive.read(member))
print(dest)
