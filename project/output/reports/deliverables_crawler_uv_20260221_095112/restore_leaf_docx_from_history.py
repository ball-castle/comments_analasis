import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path


DEFAULT_BASE_DOCX = (
    "project/output/reports/deliverables_crawler_uv_20260221_095112/"
    "crawler_full_chapter_for_merge_leaf_v1.docx"
)
DEFAULT_LEAF_SOURCE_IMAGE = (
    "project/output/reports/deliverables_crawler_uv_20260221_095112/"
    "figures_award_cn7/fig05_wordcloud_overall.png"
)
DEFAULT_OUTPUT_IMAGE = (
    "project/output/reports/deliverables_crawler_uv_20260221_095112/"
    "figures_award_cn7/fig05_wordcloud_overall.png"
)
DEFAULT_OUTPUT_DOCX = (
    "project/output/reports/deliverables_crawler_uv_20260221_095112/"
    "crawler_full_chapter_for_merge_leaf_v1.docx"
)

DOCX_IMAGE_ENTRY = "word/media/image1.png"
DOCX_XML_ENTRY = "word/document.xml"

OLD_CAPTION = "药葫芦轮廓词云图"
NEW_CAPTION = "药叶轮廓词云图"
OLD_SENTENCE = "词云采用药葫芦轮廓，形状与中医药调研对象保持一致，有助于强化章节识别度与主题表达。"
NEW_SENTENCE = "词云采用药叶轮廓，形状与中医药调研对象保持一致，有助于强化章节识别度与主题表达。"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_idempotent(text: str, old: str, new: str, label: str) -> tuple[str, str]:
    old_hits = text.count(old)
    new_hits = text.count(new)
    if old_hits == 1:
        return text.replace(old, new, 1), f"{label}:replaced"
    if old_hits == 0 and new_hits >= 1:
        return text, f"{label}:already_new"
    raise RuntimeError(f"{label} replacement is not idempotent-safe (old_hits={old_hits}, new_hits={new_hits})")


def copy_leaf_image(source: Path, output: Path) -> tuple[str, str]:
    src_hash = sha256_file(source)
    if source.resolve() == output.resolve():
        return src_hash, src_hash
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    out_hash = sha256_file(output)
    if src_hash != out_hash:
        raise RuntimeError("Leaf image hash mismatch after copy.")
    return src_hash, out_hash


def build_leaf_docx(base_docx: Path, output_docx: Path, output_image: Path) -> tuple[str, str, Path]:
    image_bytes = output_image.read_bytes()
    output_docx.parent.mkdir(parents=True, exist_ok=True)

    replace_caption_status = "caption:unknown"
    replace_sentence_status = "sentence:unknown"
    replaced_image = False

    temp_output = output_docx
    same_output = base_docx.resolve() == output_docx.resolve()
    if same_output:
        temp_output = output_docx.with_name(output_docx.name + ".tmp")

    with zipfile.ZipFile(base_docx, "r") as zin, zipfile.ZipFile(temp_output, "w") as zout:
        for item in zin.infolist():
            if item.filename == DOCX_IMAGE_ENTRY:
                data = image_bytes
                replaced_image = True
            elif item.filename == DOCX_XML_ENTRY:
                xml_text = zin.read(item.filename).decode("utf-8")
                xml_text, replace_caption_status = replace_idempotent(xml_text, OLD_CAPTION, NEW_CAPTION, "caption")
                xml_text, replace_sentence_status = replace_idempotent(
                    xml_text, OLD_SENTENCE, NEW_SENTENCE, "sentence"
                )
                data = xml_text.encode("utf-8")
            else:
                data = zin.read(item.filename)
            zout.writestr(item, data)

    if not replaced_image:
        raise FileNotFoundError(f"Cannot find {DOCX_IMAGE_ENTRY} in base docx.")

    written_docx = output_docx
    if same_output:
        try:
            temp_output.replace(output_docx)
        except PermissionError:
            # If output is locked (opened in Word), write a deterministic fallback file.
            fallback_docx = output_docx.with_name(output_docx.stem + "__refreshed.docx")
            if fallback_docx.exists():
                fallback_docx.unlink()
            temp_output.replace(fallback_docx)
            written_docx = fallback_docx

    return replace_caption_status, replace_sentence_status, written_docx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore leaf wordcloud image from historical output and create leaf_v1 docx."
    )
    parser.add_argument("--base-docx", type=str, default=DEFAULT_BASE_DOCX)
    parser.add_argument("--leaf-source-image", type=str, default=DEFAULT_LEAF_SOURCE_IMAGE)
    parser.add_argument("--output-image", type=str, default=DEFAULT_OUTPUT_IMAGE)
    parser.add_argument("--output-docx", type=str, default=DEFAULT_OUTPUT_DOCX)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_docx = Path(args.base_docx)
    leaf_source_image = Path(args.leaf_source_image)
    output_image = Path(args.output_image)
    output_docx = Path(args.output_docx)

    if not base_docx.exists():
        raise FileNotFoundError(f"Base DOCX not found: {base_docx}")
    if not leaf_source_image.exists():
        raise FileNotFoundError(f"Leaf source image not found: {leaf_source_image}")

    src_hash, out_hash = copy_leaf_image(source=leaf_source_image, output=output_image)
    cap_status, sent_status, written_docx = build_leaf_docx(
        base_docx=base_docx,
        output_docx=output_docx,
        output_image=output_image,
    )

    print(f"base_docx: {base_docx}")
    print(f"leaf_source_image: {leaf_source_image}")
    print(f"output_image: {output_image}")
    print(f"output_docx: {written_docx}")
    print(f"leaf_source_sha256: {src_hash}")
    print(f"output_image_sha256: {out_hash}")
    print(f"replace_status_caption: {cap_status}")
    print(f"replace_status_sentence: {sent_status}")
    print(f"replaced_entry_image: {DOCX_IMAGE_ENTRY}")
    print(f"replaced_entry_xml: {DOCX_XML_ENTRY}")


if __name__ == "__main__":
    main()
