"""Check the eleven separate v5 supplements with Python 3.10+ (standard library)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

EXPECTED = """
22ff4912a20def4744d62ef484bb626c7a5cabe854bb93775b388f81049cd2f6
cba22b3f55b116df662f17ded4232780cb0ea43c87fb12ef6bda184c28f2feb9
71de132a4c06a551dad940a906cca29ad2d87f92b92a25abc20cd4e5d353b801
51cf3805e8cf61218adf3df04369c8d3122e66ac996d8e2da48bb81b58f8db45
dff66c2417ddbe1ced1fdd9b2f41a477f9c4c6728ea52e8819eb75b18f02e122
688eab37b812f55d841f28f255d788149cca847a0155f6b66dd6452f31439771
b5f73dd757a3d6dd7a559bf4c68a4d5258ad06856639a8ad20afb6999871b444
cf94cef780107b343df707f72e4de3511bdee889e175f99c7f169d569a513e2b
216c1f908dd968350c645396a47655998280f7ffcdf10b85dce4a0e8a4147bc9
13dbac8cf54a49d63cf629307fe5cc76fb3fa94332b8f51c31c1e1c88bf75147
ad912b479713a1756ddd72e68afa6c61c5db167f8e0deadf31f96d97ab411f95
""".split()


def main():
    if len(sys.argv) != 2 or len(EXPECTED) != 11:
        raise SystemExit("Supply one directory containing the eleven v5 ZIP files.")
    folder = Path(sys.argv[1]).resolve()
    payloads = {}
    ledger = []
    for i, digest in enumerate(EXPECTED, 1):
        name = f"Supplement_S{i}.zip"
        path = folder / name
        if not path.is_file():
            raise SystemExit("Missing " + name)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise SystemExit("Wrong version or changed bytes in " + name)
        payloads[name] = raw
        ledger.append(f"{digest}  Review/{name}\n")

    # The frozen checker expects an archive with a Review/ prefix and its own ledger.
    with tempfile.TemporaryDirectory(dir=folder) as work:
        work = Path(work)
        view = work / "supplements-only.zip"
        with ZipFile(view, "x") as out:
            for name, raw in payloads.items():
                out.writestr("Review/" + name, raw)
            out.writestr("SHA256SUMS", "".join(ledger))
        with ZipFile(BytesIO(payloads["Supplement_S11.zip"])) as s11:
            for name in s11.namelist():
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Unexpected S11 member path")
                with (work / name).open("xb") as handle:
                    handle.write(s11.read(name))
        subprocess.run([sys.executable, "-I", "-B", "verify.py", str(view)],
                       cwd=work, check=True)


if __name__ == "__main__":
    main()
