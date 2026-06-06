import os
import re
import json
import hashlib
import numpy as np
from pymilvus import MilvusClient, DataType
from dataclasses import dataclass
from typing import List
from tqdm import tqdm
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser.text.sentence import CHUNKING_REGEX
from llama_index.core.node_parser.text.utils import split_by_regex, split_by_sentence_tokenizer
from lib.tool import TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS

# Max total characters for (titles + body) per chunk (roughly aligned with BGE-M3 limit)
MAX_CHUNK_CHARS = 8000
# Target overlap ratio between adjacent chunks (body text only)
OVERLAP_RATIO = 0.15

@dataclass
class ParagraphEmbeddingData:
    source_file: str
    chunk_index: int
    h1_title: str            
    h2_title: str 
    content: str
    hash: str

class Paragraph2Vec:
    def __init__(self,
                model_path: str,
                input_dir: str,
                db_path: str = "VectorDatabase",
                batch_size: int = 64,
                collection_name: str = "Paragraph2Vec",
                save_json_backup: bool = True):

        self.batch_size = batch_size   
        self.input_dir = input_dir
        self.save_json_backup = save_json_backup
        self.db_path = os.path.join(db_path, "Paragraph2Vec.db")
        self.collection_name = collection_name

        # Same SentenceSplitter settings as ContextText2Vec / MRAGIndexer (256-token units before merge).
        self._sentence_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=0)
        
        # Initialize TextEmbedder
        self.embedding_model = TextEmbedder(model_path)

    def get_md_files(self) -> List[str]:
        md_files = []
        if not os.path.exists(self.input_dir):
            return []
            
        for filename in os.listdir(self.input_dir):
            if filename.endswith('.md'):
                md_files.append(filename)

        if not md_files:
            return []
        
        # Sort markdown files in a stable numeric order, e.g. arxiv_0, arxiv_1, ...
        def _sort_key(name: str):
            base = os.path.splitext(name)[0]
            m = re.search(r"(\d+)", base)
            idx = int(m.group(1)) if m else -1
            prefix = re.sub(r"\d+", "", base)
            return (prefix, idx, name)

        return sorted(md_files, key=_sort_key)

    def extract_chunks_from_markdown(self, file_path: str, filename: str) -> List[ParagraphEmbeddingData]:
        """
        Split markdown into paragraph-level chunks with a sentence-aware sliding window
        when (titles + paragraph) exceeds MAX_CHUNK_CHARS.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                # Remove image links
                content = re.sub(r"!\[.*?\]\(.*?\)", "", content)
                if not content:
                    return []
        except Exception:
            return []

        def _split_into_sentences(text: str) -> List[str]:
            """
            LlamaIndex SentenceSplitter (same settings as ContextText2Vec): _split(256),
            then Punkt, then CHUNKING_REGEX when the body is still a single unit.
            """
            if not text:
                return []

            sp = self._sentence_splitter
            splits = sp._split(text, chunk_size=sp.chunk_size)
            out = [s.text.strip() for s in splits if s.text.strip()]
            if len(out) > 1:
                return out

            if len(out) == 1:
                t = out[0]
                st = split_by_sentence_tokenizer()(t)
                if len(st) > 1:
                    return [x.strip() for x in st if x.strip()]
                rx_pat = sp.secondary_chunking_regex or CHUNKING_REGEX
                if rx_pat:
                    finer = [x.strip() for x in split_by_regex(rx_pat)(t) if x.strip()]
                    if len(finer) > 1:
                        return finer

            return out

        def _split_body_with_window(title_ctx: str, body: str) -> List[str]:
            """
            Apply sentence-aware sliding window to body when title_ctx + body exceeds MAX_CHUNK_CHARS.
            """
            full_len = len(title_ctx) + len(body)
            if full_len <= MAX_CHUNK_CHARS:
                return [body]

            available_len = MAX_CHUNK_CHARS - len(title_ctx)
            if available_len < 2000:
                available_len = 2000

            sentences = _split_into_sentences(body)
            if not sentences:
                return [body]

            sent_lens = [len(s) for s in sentences]
            n = len(sentences)
            chunks: List[str] = []
            start_idx = 0

            while start_idx < n:
                cur_len = 0
                end_idx = start_idx
                # Grow window
                while end_idx < n:
                    if cur_len + sent_lens[end_idx] <= available_len or cur_len == 0:
                        cur_len += sent_lens[end_idx]
                        end_idx += 1
                    else:
                        break

                if end_idx == start_idx:
                    end_idx = start_idx + 1
                    cur_len = sent_lens[start_idx]

                chunk_text = "".join(sentences[start_idx:end_idx]).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                if end_idx >= n:
                    break

                target_overlap = int(cur_len * OVERLAP_RATIO)
                if target_overlap <= 0:
                    target_overlap = 1

                overlap_len = 0
                new_start = end_idx - 1
                while new_start > start_idx and overlap_len < target_overlap:
                    overlap_len += sent_lens[new_start]
                    new_start -= 1

                start_idx = max(new_start + 1, 0)

            return chunks

        lines = content.split("\n")
        embedding_chunks: List[ParagraphEmbeddingData] = []
        chunk_index = 0

        current_h1 = ""
        current_h2 = ""

        paragraph_buffer: List[str] = []

        def _flush_paragraph():
            nonlocal chunk_index, paragraph_buffer
            if not paragraph_buffer:
                return
            paragraph_text = "\n".join(paragraph_buffer).strip()
            if not paragraph_text:
                paragraph_buffer = []
                return

            title_ctx = "\n".join([t for t in [current_h1, current_h2] if t])
            body_parts = _split_body_with_window(title_ctx, paragraph_text)

            for part in body_parts:
                chunk_index += 1
                # Build final content as "titles + body": e.g. "# H1\n## H2\n<body>"
                title_lines = []
                if current_h1:
                    title_lines.append(f"# {current_h1}")
                if current_h2:
                    title_lines.append(f"## {current_h2}")
                if title_lines:
                    content = "\n".join(title_lines + [part])
                else:
                    content = part

                content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                embedding_chunks.append(
                    ParagraphEmbeddingData(
                        source_file=filename,
                        h1_title=current_h1,
                        h2_title=current_h2,
                        content=content,
                        hash=content_hash,
                        chunk_index=chunk_index,
                    )
                )

            paragraph_buffer = []

        for line in lines:
            stripped = line.strip()

            is_header = stripped.startswith("# ") or stripped.startswith("## ")

            # flush paragraph when encountering blank line or a new header
            if (stripped == "" or is_header) and paragraph_buffer:
                _flush_paragraph()

            # update current headers (must be after flushing the previous paragraph)
            if stripped.startswith("# "):
                current_h1 = stripped[2:].strip()
                current_h2 = ""
            elif stripped.startswith("## "):
                current_h2 = stripped[3:].strip()

            # normal content line (### and deeper headings stay in the paragraph like ContextText2Vec)
            elif stripped != "":
                paragraph_buffer.append(line)

        # flush remaining buffer at EOF
        if paragraph_buffer:
            _flush_paragraph()

        return embedding_chunks

    def process_chunk(self, chunk_data: ParagraphEmbeddingData):
        if self.embedding_model is None:
            return None
        try:
            embedding = self.embedding_model.get_vector(chunk_data.content)
            return np.array(embedding, dtype=np.float32)
        except Exception:
            return None

    def save_chunks_to_json(self, all_chunk_data: List[ParagraphEmbeddingData]):
        # Save JSON backup to disk
        json_output_path = os.path.join(os.path.dirname(self.db_path), "Paragraph2Vec.json")
        os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
        
        chunk_json_data = []
        for chunk_data in all_chunk_data:
            chunk_json_data.append({
                "source_file": chunk_data.source_file,
                "chunk_index": chunk_data.chunk_index,  
                "h1_title": chunk_data.h1_title,
                "h2_title": chunk_data.h2_title,
                "content": chunk_data.content,
                "hash": chunk_data.hash,
                "type": "text"
            })
        
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)

    def run(self, force_reset: bool = False):
        md_files = self.get_md_files()
        if not md_files:
            print(f"[Paragraph2Vec] No markdown files found under {self.input_dir}")
            return

        all_chunk_data = []
        for filename in tqdm(md_files, desc="Paragraph2Vec: splitting markdown"):
            input_path = os.path.join(self.input_dir, filename)
            chunk = self.extract_chunks_from_markdown(file_path=input_path, filename=filename)
            all_chunk_data.extend(chunk)

        print(f"[Paragraph2Vec] total raw chunks: {len(all_chunk_data)}")
        # Deduplication
        seen_hashes = set()
        unique_chunks = []
        duplicate_count = 0
        
        for chunk in all_chunk_data:
            if chunk.hash not in seen_hashes:
                seen_hashes.add(chunk.hash)
                unique_chunks.append(chunk)
            else:
                duplicate_count += 1
        
        all_chunk_data = unique_chunks
        print(f"[Paragraph2Vec] unique chunks after in-run dedup: {len(all_chunk_data)}, removed duplicates: {duplicate_count}")
        # 3. Initialize Milvus
        client = MilvusClient(self.db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS)

        # Optional: drop and rebuild collection for a clean reindex
        if force_reset and client.has_collection(self.collection_name):
            client.drop_collection(self.collection_name)

        # Check whether the collection needs to be created
        if not client.has_collection(self.collection_name):
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("source_file", DataType.VARCHAR, max_length=512)
            schema.add_field("content", DataType.VARCHAR, max_length=8192)
            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

            index_params = client.prepare_index_params()
            index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
            index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")

            client.create_collection(collection_name=self.collection_name, schema=schema, index_params=index_params)

        # 4. Incremental check against existing collection:
        #    After we have all chunks for this run, query Milvus by primary key (id = hash)
        #    and only keep chunks that are not yet indexed.
        def _filter_existing_hashes(chunks: List[ParagraphEmbeddingData]) -> List[ParagraphEmbeddingData]:
            if not chunks:
                return []
            all_hashes = [c.hash for c in chunks]
            existing_ids = set()
            batch_size = 512
            for i in range(0, len(all_hashes), batch_size):
                sub_hashes = all_hashes[i:i + batch_size]
                filter_expr = "id in [" + ",".join(f'"{h}"' for h in sub_hashes) + "]"
                try:
                    results = client.query(
                        collection_name=self.collection_name,
                        filter=filter_expr,
                        output_fields=["id"],
                    )
                    for r in results:
                        _id = r.get("id")
                        if _id is not None:
                            existing_ids.add(_id)
                except Exception:
                    # If any query fails, stop filtering and fall back to inserting all remaining chunks.
                    break

            if not existing_ids:
                return chunks
            return [c for c in chunks if c.hash not in existing_ids]

        all_chunk_data = _filter_existing_hashes(all_chunk_data)
        print(f"[Paragraph2Vec] new chunks to index after DB check: {len(all_chunk_data)}")

        # 5. Batch embedding and insertion
        total_chunks = len(all_chunk_data)
        if total_chunks == 0:
            print("[Paragraph2Vec] No chunks to index, exiting.")
            client.close()
            return

        print(f"[Paragraph2Vec] start embedding and inserting, total chunks: {total_chunks}, batch_size: {self.batch_size}")
        for i in tqdm(range(0, total_chunks, self.batch_size), desc="Paragraph2Vec: embedding & inserting"):
            batch_chunks = all_chunk_data[i : i + self.batch_size]
            batch_contents = [chunk.content for chunk in batch_chunks]
            
            # Batch embedding
            embeddings = self.embedding_model.get_vector(batch_contents, return_sparse=True)
            dense_vecs = embeddings['dense_vecs']
            sparse_vecs = embeddings['lexical_weights']

            # Ensure embeddings is a list of lists or numpy array
            if hasattr(dense_vecs, 'tolist'):
                dense_vecs = dense_vecs.tolist()
            
            data_to_insert = []
            for j, chunk in enumerate(batch_chunks):
                
                entry = {
                    "id": chunk.hash,
                    "dense": dense_vecs[j],
                    "sparse": sparse_vecs[j],
                    "source_file": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "h1_title": chunk.h1_title or "",
                    "h2_title": chunk.h2_title or "",
                    "content": chunk.content,
                    "type": "text"
                }
                
                data_to_insert.append(entry)
            
            if data_to_insert:
                client.insert(collection_name=self.collection_name, data=data_to_insert)
        
        client.close()
        
        if self.save_json_backup:
            self.save_chunks_to_json(all_chunk_data)