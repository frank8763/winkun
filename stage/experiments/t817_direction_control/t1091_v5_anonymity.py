"""Read the sealed v5 review ZIP locally and print a redacted, version-specific inventory.
Run with -I -B from the repository root. No scripts from the package are executed.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tokenize
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image
from pypdf import PdfReader

DOCS = Path("stage/docs/day_20261206/global_static_fixed_panel")
RUNS = Path("stage/runs/t817_direction_control")
REVIEW = DOCS / "Stage_RAS_Review_T1090_v5.zip"
PIN = "fed7587893e413b4b1ec4a271b94dd8c070fd9c706841b6ec962e53ec0cedf10"
TITLE = "Predicting action risk from pedestrian-specific clearances in simulated vehicle crossings"
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,100}\.[A-Za-z]{2,20}\b")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def scan_keys():
    # Keep contact strings in memory only. The public inventory contains no names or addresses.
    src = (DOCS/"author_T1090/Author_information_DRAFT.txt").read_text()
    names = re.findall(r"^\d\. ([A-Za-z ]+) \(([^)]+)\)$",src,re.M)
    emails = EMAIL.findall(src)
    require(len(names)==len(set(emails))==4, "internal contact reference")
    keys = [k for pair in names for k in pair] + emails
    keys.extend([" ".join(en.split()[::-1]) for en,_ in names])
    return [s.casefold() for s in keys + [
        "linghu", "xingxing", "xiaochen", "贵州师范", "Guizhou Normal", "gznu.edu.cn",
        "/home/", "/Users/", "/root/", "/mnt/", "/tmp/", "file://", "C:\\Users\\",
        "winkun", "frank8763", "Authors_only", "Cover_letter_DRAFT", "Author_information_DRAFT",
        "corresponding author", "[confirm", "to be confirmed", "TODO:", "[TBD]"]]


def check_text(label, value, keys):
    text = unquote(value).casefold() if "%" in value else value.casefold()
    require(not any(k in text for k in keys), "identifier, local path or placeholder in "+label)
    if "@" not in value:
        return 0
    if label.endswith(".py"):
        tokens = list(tokenize.generate_tokens(io.StringIO(value).readline))
        # Matrix multiplication is common. Count only actual @ operator tokens as code.
        count = sum(t.type==tokenize.OP and t.string in ("@", "@=") for t in tokens)
        require(count==value.count("@"), "inspect nonoperator @ in "+label)
        return count
    require(not EMAIL.search(value), "email pattern in "+label)
    return 0


def check_container(z, keys, manifest=True):
    require(z.testzip() is None and not z.comment, "archive CRC or comment")
    names = z.namelist()
    require(len(names)==len(set(names)), "duplicate archive member")
    for info in z.infolist():
        name = info.filename
        check_text("archive member name", name, keys)
        require(not (info.extra or info.comment or info.flag_bits & 1 or info.is_dir()
                     or stat.S_ISLNK(info.external_attr >> 16) or Path(name).is_absolute()
                     or ".." in Path(name).parts or "\\" in name), "unexpected member metadata")
    if not manifest:
        return
    m, = [n for n in names if Path(n).name in ("SHA256SUMS", "SHA256SUMS.txt")]
    members = set()
    for line in z.read(m).decode().splitlines():
        h,n = line.split(None,1)
        k = str(Path(m).parent/n)
        require(k not in members and sha(z.read(k))==h, "member digest")
        members.add(k)
    require(members==set(names)-{m}, "incomplete manifest")


def inspect_docx(raw, keys):
    with ZipFile(io.BytesIO(raw)) as doc:
        check_container(doc,keys,False)
        require(not any(any(s in n.casefold() for s in
               ("comments","people","person.xml","vba","embeddings","externallink")) for n in doc.namelist()),
               "unexpected office attachment")
        links = []
        for n in doc.namelist():
            if n.endswith((".xml", ".rels")):
                buf = doc.read(n)
                root = ET.fromstring(buf)
                check_text(n,buf.decode("utf-8"),keys)
                check_text(n,"".join(root.itertext()),keys)
                if n.endswith(".rels"):
                    for item in root:
                        if item.get("TargetMode")=="External":
                            require(item.get("Type").endswith("/hyperlink"),"external resource")
                            links.append(item.get("Target"))
                if n.startswith("word/"):
                    forbidden = {"ins","del","moveFrom","moveTo","commentRangeStart","commentReference",
                                 "vanish","specVanish","webHidden","trackRevisions","altChunk"}
                    require(not any(el.tag.rsplit("}",1)[-1] in forbidden for el in root), "Word review markup")
            elif n=="docProps/thumbnail.jpeg":
                img=Image.open(io.BytesIO(doc.read(n)))
                require(img.getextrema()==((255,255),)*3 and set(img.getexif())<={296,34665,282,283}
                        and set(img.getexif().get_ifd(34665))<={40962,40963}, "thumbnail")
            else:
                require(n in ("word/media/image1.png","word/media/image2.png"), "unknown Word binary")
        props={v.tag.rsplit("}",1)[-1]:v.text for n in ["docProps/core.xml","docProps/app.xml"]
               for v in ET.fromstring(doc.read(n))}
        require(props.get("title")==TITLE and not any(props.get(k) for k in
                ("creator","lastModifiedBy","Manager","Company")), "Word name fields or title")
        return links, dict(parts=len(doc.namelist()),creator_and_modifier_blank=True,
            blank_thumbnail=True,review_markup_detected=False,template_fields={k:props.get(k)
            for k in ("Pages","Words","created","modified")})


def inspect_pdf(raw, keys):
    pdf=PdfReader(io.BytesIO(raw))
    root=pdf.trailer["/Root"]
    require(not pdf.is_encrypted and not any(tag in root for tag in
        ("/Names","/OpenAction","/AA","/AcroForm","/AF")) and not pdf.attachments, "PDF attachments or actions")
    require(not pdf.metadata.get("/Author") and pdf.metadata.get("/Title")==TITLE, "PDF author or title")
    check_text("PDF properties",str(pdf.metadata),keys)
    check_text("XMP",root["/Metadata"].get_object().get_data().decode(),keys)
    links=[]
    for page in pdf.pages:
        check_text("PDF page",page.extract_text(),keys)
        for ptr in page.get("/Annots",[]):
            annot=ptr.get_object()
            require(annot["/Subtype"]=="/Link" and annot["/A"]["/S"]=="/URI","PDF annotation")
            links.append(annot["/A"]["/URI"])
    require(len(pdf.pages)==17,"rendered page count")
    return links,dict(pages=len(pdf.pages),author_blank=True,attachments=0,link_annotations=len(links))


def main():
    require(os.sched_getaffinity(0)=={14} and len(sys.argv)==1, "use CPU 14, no arguments")
    require(sha(REVIEW.read_bytes())==PIN,"review ZIP pin")
    keys=scan_keys()
    records=json.loads((RUNS/"t1091_v5_citations/REFERENCE_CHECK.json").read_bytes())["references"]
    urls=[row["destination"] for row in records]
    out={"review_sha256":PIN,"members":[],"supplement_files":{}}
    with ZipFile(REVIEW) as z, ZipFile(DOCS/"Stage_RAS_Author_T1090_v4.zip") as old:
        check_container(z,keys)
        files=sorted(set(z.namelist())-{"SHA256SUMS"})
        require(len(files)==17 and all(name.startswith("Review/") for name in files),"review inventory")
        for name in files:
            fn=Path(name).name
            subdir="submission_T1090_v5" if fn in (
                "Manuscript_Anonymous.docx","Manuscript_Anonymous.pdf","Captions_and_alt_text.txt",
                "Highlights.txt","Supplement_S11.zip") else "submission_T1090"
            local=DOCS/subdir/fn
            data=z.read(name)
            require(local.read_bytes()==data, "publication path "+name)
            out["members"].append(dict(member=name,local=str(local.relative_to(DOCS)),
                                       bytes=len(data),sha256=sha(data)))
        out["legacy_review_changed"]=[n for n in files if n in old.namelist() and old.read(n)!=z.read(n)]
        out["legacy_review_missing"]=[n for n in files if n not in old.namelist()]
        out["legacy_private_items"]=sum(n.startswith("Authors_only/") for n in old.namelist())
        require(out["legacy_review_missing"]==["Review/Supplement_S11.zip"] and
                len(out["legacy_review_changed"])==4 and out["legacy_private_items"]==3, "legacy delta")
        for filename in ("Captions_and_alt_text.txt","Highlights.txt"):
            check_text(filename,z.read("Review/"+filename).decode(),keys)
        for i in (1,2):
            name=f"Figure_{i}.png"
            png=Image.open(io.BytesIO(z.read("Review/"+name)))
            require(set(png.info)=={"dpi"} and not png.getexif(),"PNG metadata")
            with ZipFile(io.BytesIO(z.read("Review/Manuscript_Anonymous.docx"))) as office:
                require(office.read(f"word/media/image{i}.png")==z.read("Review/"+name),"embedded PNG")
        doclinks,out["docx"]=inspect_docx(z.read("Review/Manuscript_Anonymous.docx"),keys)
        pdflinks,out["pdf"]=inspect_pdf(z.read("Review/Manuscript_Anonymous.pdf"),keys)
        require(len(urls)==len(set(urls))==9 and sorted(doclinks)==sorted(pdflinks)==sorted(urls),
                "external links differ from bibliography")
        operators=0
        for i in range(1,12):
            with ZipFile(io.BytesIO(z.read(f"Review/Supplement_S{i}.zip"))) as inner:
                check_container(inner,keys)
                out["supplement_files"][f"S{i}"]=len(inner.namelist())-1
                for fn in inner.namelist():
                    text=inner.read(fn).decode()
                    operators+=check_text(fn,text,keys)
                    require("https://" not in text and "http://" not in text,"supplement URL")
                    if fn.endswith(".json") and "\\u" in text:
                        check_text(fn,json.dumps(json.loads(text),ensure_ascii=False),keys)
        out["python_at_operator_tokens"]=operators
    require(sum(out["supplement_files"].values())==83, "supplement member count")
    out.update(state="LOCAL_REVIEW_IDENTITY_AND_VERSION_CHECK_PASS",reference_only_destinations=9,
               scope="Known author strings, contact patterns, paths, standard metadata, embedded media, links and package versions. Does not establish anonymity against inference or author consent.",
               warning="Word template metadata report one page, zero words and 2013 dates. The rendered review PDF has 17 pages. Do not use template fields for submission.")
    print(json.dumps(out,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
