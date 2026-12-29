import logfire
from typing import List, Dict, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.ingestion.models import DocumentElement, Chunk


class MultimodalChunker:
    """
    Structure-aware multimodal chunker.
    Keeps tables, images, charts, and diagrams intact as discrete single chunks.
    Groups and merges short text fragments on the same page/slide to prevent micro-chunks,
    then splits large text blocks using RecursiveCharacterTextSplitter.
    """
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.max_char_size = self.chunk_size * 4  # ~200 tokens approx 800 chars
        self.overlap_char_size = self.chunk_overlap * 4  # ~80 tokens approx 320 chars
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_char_size,
            chunk_overlap=self.overlap_char_size,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def create_chunks(self, elements: List[DocumentElement], source_path: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        normalized_path = source_path.replace("\\", "/")

        with logfire.span("✂️ Multimodal Chunking", total_elements=len(elements)):
            # Group elements by (page_number, slide_number) while separating multimodal objects
            current_page_texts: List[str] = []
            current_page_meta: Dict = {}
            current_page_key: Tuple = (None, None)

            def flush_text_accumulator():
                nonlocal current_page_texts, current_page_meta, current_page_key
                if not current_page_texts:
                    return

                combined_text = "\n".join(current_page_texts).strip()
                if not combined_text:
                    current_page_texts = []
                    return

                p_num, s_num = current_page_key
                doc_id = current_page_meta.get("document_id", "DOC")
                doc_name = current_page_meta.get("document_name", "Unknown")
                doc_short = doc_id[:8]
                page_str = f"P{p_num:03d}" if p_num else f"S{s_num:03d}" if s_num else "P001"

                # Split combined text if exceeding max_char_size
                if len(combined_text) <= self.max_char_size:
                    split_parts = [combined_text]
                else:
                    split_parts = self.splitter.split_text(combined_text)

                for split_idx, part in enumerate(split_parts):
                    clean_part = part.strip()
                    if not clean_part or (len(clean_part) < 20 and len(clean_part.split()) < 3):
                        continue

                    chunk_id = f"{doc_short}-{page_str}-T{len(chunks):03d}-{split_idx:02d}"
                    c = Chunk(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        document_name=doc_name,
                        content_type="text",
                        text=clean_part,
                        page_number=p_num,
                        slide_number=s_num,
                        section=current_page_meta.get("section"),
                        subsection=current_page_meta.get("subsection"),
                        source_path=normalized_path,
                        source_status="technical_corpus",
                        parent_element_id=current_page_meta.get("element_id"),
                        table_data=None,
                        metadata=current_page_meta.get("metadata", {})
                    )
                    chunks.append(c)

                current_page_texts = []
                current_page_meta = {}

            for elem_idx, elem in enumerate(elements):
                # 1. Dedicated Multimodal Objects: Tables, Images, Charts, Diagrams (kept intact)
                if elem.content_type in ("table", "image", "chart", "diagram", "figure"):
                    flush_text_accumulator()

                    doc_short = elem.document_id[:8]
                    page_str = f"P{elem.page_number:03d}" if elem.page_number else f"S{elem.slide_number:03d}" if elem.slide_number else "P001"
                    prefix = "TBL" if elem.content_type == "table" else "IMG"
                    chunk_id = f"{doc_short}-{page_str}-{prefix}{elem_idx:03d}"

                    c = Chunk(
                        chunk_id=chunk_id,
                        document_id=elem.document_id,
                        document_name=elem.document_name,
                        content_type=elem.content_type,
                        text=elem.text,
                        page_number=elem.page_number,
                        slide_number=elem.slide_number,
                        section=elem.section,
                        subsection=elem.subsection,
                        source_path=normalized_path,
                        source_status="technical_corpus",
                        parent_element_id=elem.element_id,
                        visual_reference=elem.image_path,
                        table_data=elem.table_data,
                        metadata=elem.metadata
                    )
                    chunks.append(c)

                # 2. Text Elements: Group by page and accumulate into meaningful context blocks
                else:
                    raw_text = elem.text.strip() if elem.text else ""
                    if not raw_text:
                        continue

                    page_key = (elem.page_number, elem.slide_number)
                    if page_key != current_page_key and current_page_texts:
                        flush_text_accumulator()

                    current_page_key = page_key
                    current_page_texts.append(raw_text)
                    current_page_meta = {
                        "document_id": elem.document_id,
                        "document_name": elem.document_name,
                        "section": elem.section or current_page_meta.get("section"),
                        "subsection": elem.subsection or current_page_meta.get("subsection"),
                        "element_id": elem.element_id,
                        "metadata": elem.metadata or {}
                    }

                    # If accumulator exceeds target chunk size, flush
                    total_len = sum(len(t) for t in current_page_texts)
                    if total_len >= self.max_char_size:
                        flush_text_accumulator()

            # Flush any remaining text elements
            flush_text_accumulator()

            logfire.info(f"✅ Chunking complete: Generated {len(chunks)} high-quality multimodal chunks.")
            return chunks
